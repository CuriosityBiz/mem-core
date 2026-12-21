"""Ports — the Protocol layer for mem_core.

Every engine is behind one of these Protocols.  Concrete adapters are
optional extras picked at runtime.  This module carries **zero** engine
imports — it is the embeddable library's contract surface.

Design source: design.md §6 (port list with signatures).
All port methods are ``async def`` (asyncio-first — sync engines wrap
via ``asyncio.to_thread``).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol, runtime_checkable

from mem_core.types import (
    ExplanationRecord,
    Hit,
    Memory,
    Scope,
    VerbatimRecord,
)

# ---------------------------------------------------------------------------
# 1. EmbeddingProvider
# ---------------------------------------------------------------------------


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Embedding model interface — one model pinned per run.

    Methods:
        embed: Produce dense vectors for document texts.
        embed_query: Produce vectors for query texts (model query prompt
            applied where the model requires one).
        model_id: Canonical identifier of the underlying model.
        dim: Dimensionality of produced vectors.
        window_tokens: Token window size for the model.
    """

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Produce dense vectors for *texts*.

        Args:
            texts: Input texts to embed.

        Returns:
            List of vectors, same length as *texts*, each of length
            ``dim()``.  Vectors are **not** guaranteed to be normalized.
        """
        ...

    async def embed_query(self, texts: list[str]) -> list[list[float]]:
        """Produce vectors for *texts* as QUERIES.

        Applies the model's query prompt where the model requires one.

        Args:
            texts: Query texts.

        Returns:
            List of vectors, same conventions as :meth:`embed`.
        """
        ...

    async def model_id(self) -> str:
        """Return the canonical model identifier."""
        ...

    async def dim(self) -> int:
        """Return the output dimension of the model."""
        ...

    async def window_tokens(self) -> int:
        """Return the tokenizer window size in tokens."""
        ...


# ---------------------------------------------------------------------------
# 2. MemoryStore
# ---------------------------------------------------------------------------


@runtime_checkable
class MemoryStore(Protocol):
    """Relational memory store — project-scoped, idempotent writes.

    Wraps a single SQLite database with vec0, FTS5, and the schema
    from migration-1.

    Methods:
        append: Insert a memory with idempotency guarantee.
        search_vectors: Vector KNN search, project-scoped.
        search_lexical: Lexical (BM25) search, project-scoped.
        find_memory: Look up a single memory by id.
        upsert_room: Compatibility method — exists, drives nothing.
    """

    async def append(self, memory: Memory) -> str:
        """Insert a memory with idempotency guarantee.

        Uses ``ON CONFLICT(idempotency_key) DO NOTHING`` so that
        replaying the same memory is a no-op that returns the existing
        memory id.

        Args:
            memory: Memory record (``memory_id`` may be absent/empty).

        Returns:
            The ``memory_id`` (generated or existing).
        """
        ...

    async def search_vectors(
        self,
        query_embedding: list[float],
        *,
        k: int = 10,
        scope: Scope | None = None,
    ) -> list[Hit]:
        """Search memories by vector similarity.

        Args:
            query_embedding: Dense query vector.
            k: Maximum number of results.
            scope: Optional project/topic scoping.

        Returns:
            Ranked hits (highest score first).
        """
        ...

    async def search_lexical(
        self,
        query: str,
        *,
        k: int = 10,
        scope: Scope | None = None,
    ) -> list[Hit]:
        """Search memories by BM25 lexical match.

        Args:
            query: Free-text query for FTS5.
            k: Maximum number of results.
            scope: Optional project/topic scoping.

        Returns:
            Ranked hits (highest score first).
        """
        ...

    async def find_memory(self, memory_id: str) -> Memory | None:
        """Look up a single memory by id.

        Args:
            memory_id: The memory identifier.

        Returns:
            The ``Memory`` record, or ``None`` if not found.
        """
        ...

    async def upsert_room(self, room_id: str, name: str) -> str:
        """Compatibility room upsert — exists per design.md §6, drives nothing.

        Args:
            room_id: Room identifier.
            name: Room display name.

        Returns:
            The ``room_id`` (unchanged).
        """
        ...


# ---------------------------------------------------------------------------
# 3. LexicalIndex
# ---------------------------------------------------------------------------


@runtime_checkable
class LexicalIndex(Protocol):
    """Lexical search index interface (FTS5 today).

    Decoupled from the store so that alternative indexing backends
    can swap in without touching store code.

    Methods:
        search: BM25 match, project-scoped.
    """

    async def search(
        self,
        query: str,
        *,
        k: int = 10,
        scope: Scope | None = None,
    ) -> list[Hit]:
        """Search by BM25 lexical match.

        Args:
            query: Free-text query.
            k: Maximum results.
            scope: Optional project/topic scoping.

        Returns:
            Ranked hits (highest BM25 score first).
        """
        ...


# ---------------------------------------------------------------------------
# 4. VectorIndex
# ---------------------------------------------------------------------------


@runtime_checkable
class VectorIndex(Protocol):
    """Vector search index interface.

    Landed backends (plan 2026-12-19 §5/§10/§11): ``sqlite_vec`` is the
    default engine (owner decision 2026-12-20), and under single-copy
    embeddings its vec0 table DERIVES from the shared Lance table;
    LanceDB (flat search, optional IVF_PQ) is the opt-in retrieval
    backend — both therefore need the ``lancedb`` extra.  The pre-L5
    ``exact_scan`` fallback is RETIRED (its scorer read the dropped
    embedding BLOB column).

    Decoupled from the store so that alternative index backends
    can swap in.

    Methods:
        search: KNN similarity, project-scoped.
    """

    async def search(
        self,
        query_embedding: list[float],
        *,
        k: int = 10,
        scope: Scope | None = None,
    ) -> list[Hit]:
        """Search by vector similarity (KNN).

        Args:
            query_embedding: Dense query vector.
            k: Maximum results.
            scope: Optional project/topic scoping.

        Returns:
            Ranked hits (highest similarity first).
        """
        ...


# ---------------------------------------------------------------------------
# 4b. VectorStorage  (plan 2026-12-22)
# ---------------------------------------------------------------------------

#: One stored vector: ``(memory_id, project, topic_id, vector)``.  Scope
#: values are ``""`` when the store carries none; the vector is the
#: unit-length ``list[float]`` convention both stores keep.
VectorRow = tuple[str, str, str, list[float]]


@runtime_checkable
class VectorStorage(Protocol):
    """Vector store of record — where the stored vectors live.

    Separate from :class:`VectorIndex`: the index is the ENGINE that
    answers a search, the storage is the STORE that owns the copy never
    rebuilt from something else (plan 2026-12-21 §0; port promotion plan
    2026-12-22).  Adapters: ``Vec0Storage`` (vec0 ``memories_vec``),
    ``LanceStorage`` (the shared Lance table).

    Copy discipline (plan 2026-12-21 §3.4): a store switch copies FIRST
    and never overwrites.  ``write_vectors`` default inserts only the ids
    the store does not carry — the store of record wins.  A width
    mismatch on rows that must be written refuses with the re-embed
    contract; a source whose ids the store already carries writes
    nothing.  Every write is ONE transaction on the store's own
    connection.

    Methods:
        has_vectors: Whether the store carries at least one vector.
        declared_dim: The width record of the store schema (None: no table).
        read_vectors: Read ``(dim, rows)``; ``(0, [])`` when no table.
        write_vectors: Insert missing vectors; ``replace_all`` rebuilds.
        vector_ids: Ids that currently carry a vector.
        recreate_for_dim: Empty the store and re-declare it at a width.
        has_scope_columns: Whether scope columns exist (vec0 only).
    """

    async def has_vectors(self) -> bool:
        """Return True when the store carries at least one vector."""
        ...

    async def declared_dim(self) -> int | None:
        """Return the declared vector width, or None when no table exists."""
        ...

    async def read_vectors(self) -> tuple[int, list[VectorRow]]:
        """Read every stored vector once.

        Returns:
            ``(dim, rows)`` — the declared width (0 when no table) and
            one ``(memory_id, project, topic_id, vector)`` per row.
        """
        ...

    async def write_vectors(
        self,
        rows: Iterable[VectorRow],
        *,
        replace_all: bool = False,
    ) -> int:
        """Write vectors; never overwrite an id that already carries one.

        Args:
            rows: ``(memory_id, project, topic_id, vector)`` rows.
            replace_all: Rebuild the whole table from *rows* in one
                transaction (mirror derivation).  Refused by stores whose
                republish is engine-owned.

        Returns:
            The number of vectors written.

        Raises:
            VectorIndexError: A row that must be written has a width
                different from the store's declared width.
        """
        ...

    async def vector_ids(self) -> set[str]:
        """Return the memory ids that currently carry a vector."""
        ...

    async def recreate_for_dim(self, dim: int) -> None:
        """Empty the store and re-declare it at *dim* (re-embed path)."""
        ...

    async def has_scope_columns(self) -> bool:
        """Return True when the store carries scope columns."""
        ...


# ---------------------------------------------------------------------------
# 5. FusionPolicy
# ---------------------------------------------------------------------------


@runtime_checkable
class FusionPolicy(Protocol):
    """Rank fusion policy interface (RRF today).

    Combines ranked sub-lists from different retrieval legs into a single
    fused ranking.  Never silently re-weights — always rank-based.

    Methods:
        fuse: Combine leg lists into a fused ranking.
    """

    async def fuse(
        self,
        *lists: list[Hit],
        k: int = 10,
    ) -> ExplanationRecord:
        """Fuse ranked lists using a rank-based policy.

        Args:
            *lists: Ranked result lists, each ordered best-first.
            k: Maximum results in the fused output.

        Returns:
            Fused ranking with explanation record.
        """
        ...


# ---------------------------------------------------------------------------
# 6. QueryPreProcessor
# ---------------------------------------------------------------------------


@runtime_checkable
class QueryPreProcessor(Protocol):
    """Query pre-processing interface.

    Applies per-model query prefixes and any other normalization before
    the query reaches the embedding provider.

    Methods:
        process: Apply prefix (and other processing) to query texts.
    """

    async def process(self, texts: list[str]) -> list[str]:
        """Apply pre-processing (e.g. query prefix) to query texts.

        Args:
            texts: Raw query texts.

        Returns:
            Processed query texts (prefix applied where needed).
        """
        ...


# ---------------------------------------------------------------------------
# 7. Reranker  (optional — absent by default; cut Phase 0)
# ---------------------------------------------------------------------------


@runtime_checkable
class Reranker(Protocol):
    """Cross-encoder reranker interface.

    **Optional:** this port exists but no default adapter ships in this
    plan (cut, Phase 0).  A caller that requires a reranker must provide
    one explicitly.

    Methods:
        rerank: Score documents against a query.
        model_id: Canonical identifier of the underlying model.
    """

    async def rerank(self, query: str, docs: list[str]) -> list[float]:
        """Score *docs* against *query*.

        Args:
            query: The query text.
            docs: Documents to score (order is significant).

        Returns:
            List of float scores, one per document, in the same order
            as *docs*.  Higher scores indicate better relevance.
        """
        ...

    async def model_id(self) -> str:
        """Return the canonical model identifier."""
        ...


# ---------------------------------------------------------------------------
# 8. SessionSource
# ---------------------------------------------------------------------------


@runtime_checkable
class SessionSource(Protocol):
    """Input adapter interface — normalizes sessions into verbatim records.

    Sources are adapters because input formats churn faster than the store
    does (design.md §6).  The pi exporter is the first; anything that
    normalizes to the exporter shape plugs into the same write path.

    Yields:
        ``VerbatimRecord`` instances — content is byte-identical to
        source turns, never modified.
    """

    async def records(self) -> list[VerbatimRecord]:
        """Yield verbatim, normalized records from the session source.

        Returns:
            List of verbatim records with provenance.
        """
        ...


# ---------------------------------------------------------------------------
# 9. Classifier
# ---------------------------------------------------------------------------


@runtime_checkable
class Classifier(Protocol):
    """Topic classifier interface — refinement, never strands.

    Provenance-derived assignment is the default (always on, design.md
    §11).  The classifier **refines** — it can adjust category/sub-category
    but never stranding a memory without a topic.  No LLM by default.

    Methods:
        classify: Assign or refine topic/category/subcategory.
    """

    async def classify(
        self,
        *,
        content: str,
        project: str | None = None,
        topic: str | None = None,
    ) -> dict[str, str | None]:
        """Classify content into topic taxonomy.

        The provenance-derived topic stands as the floor — this method
        can only refine (category, subcategory) and **must not** return
        a missing topic.

        Args:
            content: The text to classify.
            project: Optional project context.
            topic: Optional existing topic (from provenance).

        Returns:
            Dict with keys ``topic``, ``category``, ``subcategory``.
            Topic is never None.
        """
        ...


# ---------------------------------------------------------------------------
# 10. Exchange
# ---------------------------------------------------------------------------


@runtime_checkable
class Exchange(Protocol):
    """Export/import/sync interface (design.md §12).

    Adapters behind this face: file (reference), git, S3.
    The canonical format is ``mem-core-export/1`` NDJSON.

    Methods:
        export: Stream memories (and optional topics/strands) out.
        import_: Stream memories in, merge by content-derived key.
        sync: Sync between this store and a remote/exchange (stub).
    """

    async def export(
        self,
        store: MemoryStore,
        *,
        with_vectors: bool = False,
        exported_at: str | None = None,
    ) -> bytes:
        """Export store contents to the mem-core-export format.

        Vectors excluded by default (model-specific, heavy).  Export
        is a snapshot stream; import is a merge — never a live database
        file.

        Args:
            store: The store to export from.
            with_vectors: If True, include embedding vectors.
            exported_at: Fixed timestamp for deterministic output.
                ``None`` → generates fresh UTC timestamp.

        Returns:
            NDJSON bytes (sorted by content hash, one record per line).
        """
        ...

    async def import_(
        self,
        data: bytes,
        store: MemoryStore,
        *,
        require_matching_model: bool = True,
        exported_at: str | None = None,
    ) -> dict[str, int]:
        """Import memories, merging by content-derived idempotency key.

        Re-importing or cross-store import cannot duplicate a memory
        (``ON CONFLICT DO NOTHING``).

        Args:
            data: NDJSON bytes in mem-core-export format.
            store: The store to import into.
            require_matching_model: If True, raise on model/dim mismatch
                (triggers re-embed requirement).
            exported_at: Placeholder for protocol alignment.

        Returns:
            Dict with ``topics``, ``memories``, ``memories_skipped``,
            ``strands`` counts.
        """
        ...

    async def sync(
        self,
        store: MemoryStore,
        *,
        direction: str = "push",
    ) -> dict[str, int]:
        """Sync store with a remote/exchange.

        Args:
            store: The store to sync.
            direction: ``"push"`` (local → remote) or ``"pull"`` (remote → local).

        Returns:
            Dict with sync operation counts.
        """
        ...
