"""Re-embed maintenance run — batch re-embed memories with a new provider.

Re-embeds all memories in a store using a new :class:`EmbeddingProvider`,
rewrites their vectors (into the shared Lance table — the vector store of
record since single-copy embeddings, plan §10), and updates
:attr:`~mem_core.types.Memory.embedding_model_id` in the canonical store.
Content, hashes, provenance, and non-embedding fields are untouched.

Batches of texts are passed to :meth:`EmbeddingProvider.embed` in a single
call per batch (provider-internal fixed-size batching enforced by the
provider, not by this module).  Progress is reported via a callback
after each batch.  A smoke-eval hook is called at the end so the
orchestrator can run real-model smoke tests — this is a pass-through
only, not a gate.

**Workflow:**

1. Load all memories from the store (one :meth:`RelationalStore.list_memories` call).
2. Validate model consistency — a uniform store is re-embedded in full;
   a two-model store is accepted only as an interrupted run of this same
   provider (one of the two ids matches the new provider's model id),
   and then only rows still at the old model are re-embedded so the run
   converges batch-by-batch.  Refused otherwise: a two-model store where
   neither id matches the new provider (a foreign pair — e.g. the
   provider changed between the interrupted run and this one) or three
   or more distinct ids raise ``ValueError``.
3. Check dimension change: compare the OLD vector width — read from the
   shared Lance table's schema (SQLite stores no blobs any more, plan
   §10) — against the new provider's ``dim()``.
4. If dimension changed, call :attr:`VectorReindexer.recreate_for_dim` first.
5. Batch-embed all texts → one :meth:`EmbeddingProvider.embed` call per batch.
6. For each memory still at the old model id:
   :attr:`VectorReindexer.index_memory` (the vector write — the ONLY
   vector write under single-copy embeddings) FIRST, then
   :meth:`RelationalStore.update_embedding_model` (metadata) committed
   atomically.  The vector-first order keeps the model id from ever
   running ahead of the stored vector (plan §10.4).
6b. Heal pass (plan §10.4): EVERY row already at the new model id is
   re-embedded from its intact content — a converted row's stored
   vector cannot be proven to be the active model's output (Lance
   records no per-vector model provenance), so vectors left stale by a
   pre-L5b interrupted run are repaired alongside missing ones.
7. Progress callback invoked per batch (index, total).
8. Smoke-eval hook invoked with new model id (pass-through).

EmbeddingProvider port
----------------------
The new provider is responsible for producing embeddings that match
its declared ``dim()``.  Vectors are normalized inside the index adapters
(same as the write path).

VectorReindexer port
--------------------
A narrow local protocol satisfied by
:class:`~mem_core.vector.sqlite_vec_index.SqliteVecIndex` and
:class:`~mem_core.vector.lancedb_index.LanceDBIndex`: the vector writes
(``index_memory``), the dimension-transition rebuild (``recreate_for_dim``),
the stored-dim probe (``stored_dim`` — the table schema is the dim record
now), and the vector-id reader (``vector_ids``).

No LLM in write path · verbatim text is source of truth · offline by
default.
"""

from __future__ import annotations

import typing
from collections.abc import Callable
from dataclasses import dataclass

from mem_core.ports import EmbeddingProvider
from mem_core.types import Memory

if typing.TYPE_CHECKING:
    from mem_core.storage.relational_store import RelationalStore

# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReEmbedResult:
    """Result of a re-embed run.

    Attributes:
        reembedded: Number of memories successfully re-embedded in the
            batch pass (rows still at the old model id).
        old_model_id: The embedding model id found in the store
            (all memories must share the same value).
        new_model_id: The model id of the new provider.
        dim_changed: Whether the embedding dimension changed
            (old dim ≠ new provider dim).
        healed: Number of rows the heal pass re-embedded — every row
            already at the new model id (a converted row's stored vector
            cannot be proven to be the active model's output, plan
            §10.4).  Not counted in :attr:`reembedded`.
    """

    reembedded: int
    old_model_id: str
    new_model_id: str
    dim_changed: bool
    healed: int = 0


# ---------------------------------------------------------------------------
# Narrow local protocol (core-pure: no engine imports)
# ---------------------------------------------------------------------------


class VectorReindexer(typing.Protocol):
    """Narrow protocol for vector index operations needed by re-embed.

    Satisfied by :class:`~mem_core.vector.sqlite_vec_index.SqliteVecIndex`
    (vec0 mirror over the shared Lance table) and
    :class:`~mem_core.vector.lancedb_index.LanceDBIndex` (the table
    itself).

    Methods:
        index_memory: Index a single memory's embedding (the vector write).
        recreate_for_dim: Rebuild the index for a new dimension.
        stored_dim: The vector width the store currently carries.
        vector_ids: Ids that currently carry a vector (heal probe).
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

    async def stored_dim(self) -> int | None:
        """Return the vector width the store currently carries.

        Single-copy embeddings (plan §10): the shared Lance table's
        schema is the authoritative dim record — SQLite stores no blobs.
        ``None`` when no vector store exists yet.
        """
        ...

    async def vector_ids(self) -> set[str]:
        """Return the memory ids that currently carry a vector.

        Diagnostic reader.  The heal pass (plan §10.4) no longer probes
        it: under single-copy embeddings a converted row's stored vector
        cannot be proven to be the active model's output, so the heal
        re-embeds every converted row.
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
    the vector store for a dimension change, then batch-embeds all texts
    and writes vectors one memory at a time.  Rows already converted by
    an interrupted run are re-embedded by the heal pass (Step 6b) —
    their stored vectors cannot be proven to be the active model's
    output — so the vector store matches the store.

    Content, hashes, provenance, and non-embedding fields are untouched.

    Args:
        store: Concrete :class:`~mem_core.storage.relational_store.RelationalStore`
            holding the memories to re-embed.  Requires
            :meth:`~mem_core.storage.relational_store.RelationalStore.list_memories`
            and
            :meth:`~mem_core.storage.relational_store.RelationalStore.update_embedding_model`.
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
        ValueError: If memories have three or more distinct
            ``embedding_model_id`` values.
        ValueError: If ``update_embedding_model`` finds 0 rows for any memory.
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

    # Determine the new model id first — needed for resume logic below.
    new_model_id = await new_provider.model_id()

    # Resume semantics: a two-model store is accepted only when it was
    # left by an interrupted run of this same provider — exactly two
    # ids, one of which IS the new provider's id.  A foreign pair (the
    # provider changed between the interrupted run and this one) and
    # three or more distinct ids are both refused: silently picking the
    # first memory's model would re-embed the wrong rows and misreport
    # old_model_id.
    if len(model_ids) > 2 or (len(model_ids) == 2 and new_model_id not in model_ids):
        raise ValueError(
            f"foreign embedding_model_id values — expected uniform, or "
            f"an interrupted resume of this provider (two models, one "
            f"matching the new provider), found: {sorted(model_ids)}"
        )

    # Determine which model is "old" (needs re-embedding).
    if len(model_ids) == 2:
        # Two models present and one matches the new provider: rows at
        # the new provider's id were already converted by the
        # interrupted run; the other id is the old one.
        old_model_id: str = next(m for m in model_ids if m != new_model_id)
    else:
        old_model_id = memories[0].embedding_model_id

    # Filter to rows still at the OLD model (resume semantics) and keep
    # the already-converted rows separately: their model id advanced, but
    # the crash may have left their vector missing from the table, emptied
    # it (a dimension change recreated the vector store via
    # ``recreate_for_dim``), or — under the pre-L5b ordering that
    # committed metadata BEFORE the vector — left a STALE vector in
    # place.  The heal pass (Step 6b) re-embeds exactly those rows.
    converged: list[Memory] = []
    if len(model_ids) == 2:
        converged = [m for m in memories if m.embedding_model_id == new_model_id]
        memories = [m for m in memories if m.embedding_model_id == old_model_id]

    # -- Step 3: Determine dimension change ----------------------------------
    # Single-copy embeddings (plan §10): the store carries no vectors —
    # the OLD dim is the width the shared vector table currently holds
    # (the Lance schema is the authoritative record).  No index (or no
    # table yet) → nothing to compare → no rebuild decision.
    # Caveat: a ``:memory:`` standalone vec0 index has no Lance side, so
    # its stored_dim() is None and a dim change is NOT detected there —
    # that mode is an eval/test convenience, not a rollback config (see
    # SqliteVecIndex.stored_dim).  File-backed stores always carry the
    # Lance schema as the dim record.
    new_dim = await new_provider.dim()
    old_dim = await vec_index.stored_dim() if vec_index is not None else None
    dim_changed = vec_index is not None and old_dim is not None and new_dim != old_dim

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

    # new_model_id already computed at Step 2

    # -- Step 6: Embed + update each memory ----------------------------------
    reembedded = 0
    for batch_idx, batch_texts in enumerate(batches):
        # Embed this batch (ONE call, provider handles internal batching).
        embeddings = await new_provider.embed(batch_texts)

        # Find which memories correspond to this batch.
        start = batch_idx * (batch_size if batch_size else len(texts))
        end = start + len(batch_texts)

        # Vector write FIRST, model-id commit second (single-copy
        # embeddings, plan §10.4).  ``index_memory`` uses its own
        # connections — nesting it inside ``tx()`` would cause SQLite
        # lock contention — and the ordering matters: a crash between
        # the two leaves the vector AHEAD of the model id (row still at
        # the old model, next run re-embeds it — harmless), never the
        # other way around (a new-model-id row with a stale vector
        # would silently serve the old model's coordinates).
        for i, (mem, emb) in enumerate(zip(memories[start:end], embeddings)):
            if vec_index is not None:
                await vec_index.index_memory(mem.memory_id, emb)

        # Then commit the model-id atomically: ``tx()`` wraps all
        # ``update_embedding_model`` calls in a single transaction so a
        # crash during the batch rolls back cleanly (no dim-mixed
        # state).
        with store.tx():
            for mem, emb in zip(memories[start:end], embeddings):
                await store.update_embedding_model(mem.memory_id, new_model_id)
                reembedded += 1

        # Progress callback.
        if on_progress is not None:
            on_progress(batch_idx + 1, len(batches))

    # -- Step 6b: Heal rows already converted by an interrupted run -------
    # These rows were committed by a previous run of this provider (their
    # model id advanced).  EVERY converted row is re-embedded: its stored
    # vector cannot be proven to be the active model's output.  Lance
    # records no per-vector model provenance, and LanceDB cannot update
    # table metadata in place (see
    # ``lancedb_index.LanceDBIndex._update_fingerprint_meta``), so a
    # vector left STALE by a pre-L5b interrupted run — the old ordering
    # committed the model id BEFORE the vector write, so a crash there
    # kept the previous era's vector under an advanced model id — is
    # indistinguishable from a fresh one by metadata alone.  Re-embedding
    # the whole converted set subsumes the vector-missing case (a lost
    # table, or one emptied by ``recreate_for_dim``) and repairs stale
    # rows.  Content is intact, so re-embedding is deterministic under
    # the same provider.  The heal count is reported separately (not part
    # of ``reembedded``, which counts the batch pass).
    healed = 0
    if vec_index is not None and converged:
        heal_targets = list(converged)
        step = batch_size if batch_size is not None else len(heal_targets) or 1
        for start in range(0, len(heal_targets), step):
            batch = heal_targets[start : start + step]
            heal_embeddings = await new_provider.embed([m.content for m in batch])
            for mem, emb in zip(batch, heal_embeddings, strict=True):
                await vec_index.index_memory(mem.memory_id, emb)
                healed += 1

    # -- Step 7: Smoke-eval hook (pass-through) ------------------------------
    if smoke_eval is not None:
        smoke_eval(new_model_id)

    return ReEmbedResult(
        reembedded=reembedded,
        old_model_id=old_model_id,
        new_model_id=new_model_id,
        dim_changed=dim_changed,
        healed=healed,
    )
