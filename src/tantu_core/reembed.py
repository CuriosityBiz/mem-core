"""Re-embed maintenance run — batch re-embed memories with a new provider.

Re-embeds all memories in a store using a new :class:`EmbeddingProvider`,
rewrites their vectors, and updates :attr:`~tantu_core.types.Memory.embedding_model_id`.
Content, hashes, provenance, and non-embedding fields are untouched.

Batches of texts are passed to :meth:`EmbeddingProvider.embed` in a single
call per batch (provider-internal fixed-size batching enforced by the
provider, not by this module).  Progress is reported via a callback
after each batch.  A smoke-eval hook is called at the end so the
orchestrator can run real-model smoke tests — this is a pass-through
only, not a gate.

**Workflow:**

1. Load all memories from the store (one :meth:`RelationalStore.list_memories` call).
2. Validate model consistency — if ``embedding_model_id`` differs across
   memories, raise :class:`ValueError` (mixed stores must be re-embedded
   per-model batch first).
3. Check dimension change: compare old blob dim (first memory's embedding
   length) against new provider's ``dim()``.
4. If dimension changed, call :attr:`VectorReindexer.recreate_for_dim` first.
5. Batch-embed all texts → one :meth:`EmbeddingProvider.embed` call per batch.
6. For each memory: :meth:`RelationalStore.update_embedding` +
   :attr:`VectorReindexer.index_memory`.
7. Progress callback invoked per batch (index, total).
8. Smoke-eval hook invoked with new model id (pass-through).

EmbeddingProvider port
----------------------
The new provider is responsible for producing embeddings that match
its declared ``dim()``.  Vectors are normalized inside the store and
index adapters (same as the write path).

VectorReindexer port
--------------------
A narrow local protocol satisfied by
:class:`~tantu_core.adapters.sqlite_vec_index.SqliteVecIndex`
and
:class:`~tantu_core.adapters.exact_scan_index.ExactScanIndex`
(with a no-op :meth:`recreate_for_dim`).  The concrete store
handles embedding updates; the reindexer handles vec0 table
rebuilds.

No LLM in write path · verbatim text is source of truth · offline by
default.
"""

from __future__ import annotations

import typing
from collections.abc import Callable
from dataclasses import dataclass

from tantu_core.ports import EmbeddingProvider
from tantu_core.types import Memory

if typing.TYPE_CHECKING:
    from tantu_core.adapters.relational_store import RelationalStore

# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReEmbedResult:
    """Result of a re-embed run.

    Attributes:
        reembedded: Number of memories successfully re-embedded.
        old_model_id: The embedding model id found in the store
            (all memories must share the same value).
        new_model_id: The model id of the new provider.
        dim_changed: Whether the embedding dimension changed
            (old dim ≠ new provider dim).
    """

    reembedded: int
    old_model_id: str
    new_model_id: str
    dim_changed: bool


# ---------------------------------------------------------------------------
# Narrow local protocol (core-pure: no engine imports)
# ---------------------------------------------------------------------------


class VectorReindexer(typing.Protocol):
    """Narrow protocol for vector index operations needed by re-embed.

    Satisfied by :class:`~tantu_core.adapters.sqlite_vec_index.SqliteVecIndex`
    (full implementation) and
    :class:`~tantu_core.adapters.exact_scan_index.ExactScanIndex`
    (``index_memory`` writes nothing, ``recreate_for_dim`` is a no-op).

    Methods:
        index_memory: Index a single memory's embedding.
        recreate_for_dim: Rebuild the index table for a new dimension.
    """

    async def index_memory(
        self,
        memory_id: str,
        embedding: list[float],
    ) -> None:
        """Index a single memory's embedding.

        Args:
            memory_id: The memory's identifier.
            embedding: Dense vector to index.
        """
        ...

    async def recreate_for_dim(self, dim: int) -> None:
        """Rebuild the index for a new embedding dimension.

        Args:
            dim: New embedding dimension.
        """
        ...


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def run(
    store: RelationalStore,
    vec_index: VectorReindexer | None,
    new_provider: EmbeddingProvider,
    *,
    batch_size: int | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    smoke_eval: Callable[[str], object] | None = None,
) -> ReEmbedResult:
    """Re-embed all memories with a new embedding provider.

    Loads all memories, validates model consistency, optionally rebuilds
    the vector index table for a dimension change, then batch-embeds all
    texts and rewrites vectors one memory at a time.

    Content, hashes, provenance, and non-embedding fields are untouched.

    Args:
        store: Concrete :class:`~tantu_core.adapters.relational_store.RelationalStore`
            holding the memories to re-embed.  Requires
            :meth:`~tantu_core.adapters.relational_store.RelationalStore.list_memories`
            and
            :meth:`~tantu_core.adapters.relational_store.RelationalStore.update_embedding`.
        vec_index: Vector index for post-update indexing. ``None`` →
            vector indexing is skipped (store still updated).
        new_provider: New embedding provider — all texts embedded with
            this provider's model.
        batch_size: Number of texts per :meth:`EmbeddingProvider.embed`
            call. ``None`` → full list in ONE call (provider handles
            internal batching).
        on_progress: Callback ``(batch_index, total_batches)`` invoked
            after each batch completes. ``None`` → no callback.
        smoke_eval: Callback ``new_model_id -> object`` invoked after
            the run completes.  Pass-through for orchestrator smoke
            tests — not a gate. ``None`` → no smoke test.

    Returns:
        :class:`ReEmbedResult` with summary statistics.

    Raises:
        ValueError: If memories have mixed ``embedding_model_id`` values.
        ValueError: If ``update_embedding`` finds 0 rows for any memory.
    """
    # -- Step 1: Load all memories -----------------------------------------
    memories: list[Memory] = await store.list_memories()

    if not memories:
        new_model_id = await new_provider.model_id()
        new_dim = await new_provider.dim()
        return ReEmbedResult(
            reembedded=0,
            old_model_id="",
            new_model_id=new_model_id,
            dim_changed=False,
        )

    # -- Step 2: Validate model consistency ----------------------------------
    model_ids = {m.embedding_model_id for m in memories}
    if len(model_ids) > 1:
        raise ValueError(
            f"mixed embedding_model_id — run a full re-embed per model "
            f"batch first (found: {sorted(model_ids)})"
        )
    old_model_id: str = memories[0].embedding_model_id

    # -- Step 3: Determine dimension change ----------------------------------
    new_dim = await new_provider.dim()
    old_dim = len(memories[0].embedding)
    dim_changed = new_dim != old_dim

    # -- Step 4: Rebuild vector table if dim changed -------------------------
    if dim_changed and vec_index is not None:
        await vec_index.recreate_for_dim(new_dim)

    # -- Step 5: Batch-embed all texts ---------------------------------------
    texts = [m.content for m in memories]

    if batch_size is not None:
        batches: list[list[str]] = [
            texts[i : i + batch_size] for i in range(0, len(texts), batch_size)
        ]
    else:
        batches = [texts]  # all in one call

    new_model_id = await new_provider.model_id()

    # -- Step 6: Embed + update each memory ----------------------------------
    reembedded = 0
    for batch_idx, batch_texts in enumerate(batches):
        # Embed this batch (ONE call, provider handles internal batching).
        embeddings = await new_provider.embed(batch_texts)

        # Find which memories correspond to this batch.
        start = batch_idx * (batch_size if batch_size else len(texts))
        end = start + len(batch_texts)

        for i, (mem, emb) in enumerate(zip(memories[start:end], embeddings)):
            # Update the store's embedding blob.
            await store.update_embedding(mem.memory_id, emb, new_model_id)
            # Index in vector store.
            if vec_index is not None:
                await vec_index.index_memory(mem.memory_id, emb)
            reembedded += 1

        # Progress callback.
        if on_progress is not None:
            on_progress(batch_idx + 1, len(batches))

    # -- Step 7: Smoke-eval hook (pass-through) ------------------------------
    if smoke_eval is not None:
        smoke_eval(new_model_id)

    return ReEmbedResult(
        reembedded=reembedded,
        old_model_id=old_model_id,
        new_model_id=new_model_id,
        dim_changed=dim_changed,
    )


# ---------------------------------------------------------------------------
# Helper: derive embedding dimension from a Memory's embedding BLOB length
# ---------------------------------------------------------------------------


def _blob_dim(blob_bytes: bytes) -> int:
    """Derive embedding dimension from a serialized float32 BLOB.

    Each float32 is 4 bytes.  Dimension = len(blob) // 4.

    Args:
        blob_bytes: Serialized embedding BLOB.

    Returns:
        Embedding dimension.
    """
    return len(blob_bytes) // 4
