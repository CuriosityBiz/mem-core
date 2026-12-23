"""Ports — the Protocol layer for mem_core.

Every engine is behind one of these Protocols.  Concrete adapters are
optional extras picked at runtime.  This module carries **zero** engine
imports — it is the embeddable library's contract surface.

Design source: design.md §6 (port list with signatures).
All port methods are ``async def`` (asyncio-first — sync engines wrap
via ``asyncio.to_thread``).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from mem_core.types import (
    ExplanationRecord,
    Hit,
    Memory,
    OutboxOp,
    OutboxRow,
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
        remove: Delete one memory's vector entry (Stage D delete).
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

    async def remove(self, memory_id: str) -> None:
        """Remove a memory's vector entry from this backend (Stage D).

        After ``remove`` returns, the memory is absent from subsequent
        searches on this backend.  Removing an id that is not present is
        a no-op.

        Adapters own derived state only (vec0/Lance tables); removal is
        provisional until the canonical ``memories`` row is deleted by
        ``forget()`` (segment 3.15), because a canonical write may
        trigger reconciliation that re-derives the entry from the
        canonical table.

        Args:
            memory_id: The memory's identifier (matches memories.memory_id).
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


# ---------------------------------------------------------------------------
# 11. Outbox
# ---------------------------------------------------------------------------


@runtime_checkable
class Outbox(Protocol):
    """Local change-record interface for sync (clusters plan §3.1).

    Every store write site records a memory's pending state here before
    it changes the memory; the sync engine drains rows only after a push
    succeeds (at-least-once).  Rows coalesce by memory id — never more
    than one row per memory — so a pending row is always the memory's
    current state waiting to be written; events only ever refresh it.

    The outbox lives in a file of its own, makes no network call
    (invariant 3), and its implementation never opens or alters the
    memory store's file.

    Methods:
        record: Coalesce a memory's current state into its pending row.
        pending: List pending rows for the given projects.
        pending_count: Count all pending rows.
        acknowledge: Drop rows whose push succeeded.
    """

    async def record(self, memory_id: str, project: str, op: OutboxOp) -> None:
        """Record (or refresh) a memory's pending sync state.

        Coalescing: at most one row per ``memory_id``.  A later event
        updates the row's ``op`` and ``project`` in place — both
        directions (``upsert`` → ``delete`` and ``delete`` → ``upsert``)
        — and keeps ``enqueued_at`` at the first insert.

        Args:
            memory_id: The memory whose state changed.
            project: Project scope of the memory.
            op: ``"upsert"`` (memory written) or ``"delete"`` (memory
                forgotten).

        Returns:
            None.
        """
        ...

    async def pending(self, projects: list[str]) -> list[OutboxRow]:
        """List pending rows for the given projects.

        A row for a memory no store knows is returned as it is — the
        outbox never joins against the store.

        Args:
            projects: Project scopes to list.  An empty list matches no
                rows.

        Returns:
            Pending rows ordered by ``enqueued_at``, then ``memory_id``.
        """
        ...

    async def pending_count(self) -> int:
        """Count all pending rows, across all projects.

        Returns:
            Number of rows currently held in the outbox.
        """
        ...

    async def acknowledge(self, ids: list[str]) -> int:
        """Drop rows whose push succeeded.

        Call only after the cluster push succeeds (at-least-once); a row
        dropped here that was never pushed is lost.

        Args:
            ids: ``memory_id`` values to drop.  Ids with no row are
                ignored.

        Returns:
            Number of rows actually dropped.
        """
        ...


# ---------------------------------------------------------------------------
# 12. ClusterTransport
# ---------------------------------------------------------------------------


@runtime_checkable
class ClusterTransport(Protocol):
    """Git transport for one cluster remote (clusters plan §3.6).

    The transport moves a cluster checkout between the local machine and
    its remote git repository: ``open`` clones when the checkout is
    absent, ``fetch_fast_forward`` updates it by fast-forward when it is
    present, ``changed_paths`` reports what moved since a synced commit
    and ``push`` reports a rejection as a false return rather than an
    exception.

    The transport is the only place mem_core touches git: every call goes
    through ``asyncio.create_subprocess_exec`` with an argument list —
    never a shell — no git library is added, and credentials are left
    entirely to git.  Work-tree mutations beyond checkout and
    fast-forward (write, stage, commit, replay) belong to the push engine
    (segment 3.8), never to the transport.

    Methods:
        open: Clone the remote when the checkout is absent.
        fetch_fast_forward: Fetch the cluster branch and fast-forward.
        changed_paths: Status and path of every change since a commit.
        push: Push the checkout's HEAD onto the cluster branch.
    """

    async def open(self) -> None:
        """Open the checkout — clone the remote when it is absent.

        No-op when the checkout already holds a ``.git`` directory.  A
        fresh clone of an empty remote is valid: the first fast-forward
        then lands the remote's branch onto the unborn local branch.

        Returns:
            None.
        """
        ...

    async def fetch_fast_forward(self) -> None:
        """Fetch the cluster branch and fast-forward the checkout onto it.

        A diverged checkout is a failure, not a merge: the transport
        never resolves conflicts — the sync cycle's conflict rule (plan
        §3.4) is the sync engine's to apply.

        Returns:
            None.
        """
        ...

    async def changed_paths(self, since: str | None) -> list[tuple[str, str]]:
        """List ``(status, path)`` for every change since *since*.

        Args:
            since: Commit id of the last synced commit, or ``None`` for
                a first sync — every tracked file is then reported as
                added.

        Returns:
            ``(status, path)`` pairs with git's verbatim ``--name-status``
            codes (``"A"``, ``"M"``, ``"D"``, …).  The git adapter runs
            the diff with ``--no-renames``, so a move is a ``D`` of the
            old path plus an ``A`` of the new one and a deletion is
            always a bare ``D`` — consumers read the checked-out tree as
            the source of truth.
        """
        ...

    async def push(self) -> bool:
        """Push the checkout's HEAD onto the cluster branch.

        Returns:
            ``True`` when the remote accepted the push (including
            "everything up to date"); ``False`` when the push was
            rejected as non-fast-forward — the remote moved ahead.  Any
            other failure raises a typed transport error.
        """
        ...


# ---------------------------------------------------------------------------
# 13. DuplicateJudge
# ---------------------------------------------------------------------------

JudgeVerdictLabel = Literal["same", "related", "distinct"]


@dataclass(frozen=True, slots=True)
class JudgeCandidate:
    """One bounded neighbour a memory is compared against.

    Candidates come from the caller's bounded selection — the top
    ``max_candidates`` local neighbours above a cosine floor, within
    the cluster's scope (plan §3.7) — never from the judge itself.

    Attributes:
        memory_id: Id of the candidate memory.
        content: The candidate's stored text.  **Untrusted** — see
            :class:`DuplicateJudge`.
    """

    memory_id: str
    content: str


@dataclass(frozen=True, slots=True)
class JudgeVerdict:
    """The fixed verdict schema — a label plus a confidence, nothing else.

    Anything an adapter cannot parse into this schema is discarded by
    the adapter and never reaches the caller (plan §3.7).

    Attributes:
        candidate_id: The candidate this verdict is about.
        label: Fixed verdict label — one of ``same``, ``related``,
            ``distinct``.
        confidence: Model confidence in ``[0.0, 1.0]``.
    """

    candidate_id: str
    label: JudgeVerdictLabel
    confidence: float


@runtime_checkable
class DuplicateJudge(Protocol):
    """Compare one memory with its bounded neighbours (plan §3.7).

    The judge is a **separate, opt-in** pass (Stage J, gated by
    ``sync.judge.enabled``): it never runs on the write path, which
    keeps making zero LLM calls (invariant 1).  This is the comparison
    port — memory text vs candidates → verdicts — and **not** the sync
    cycle's parameterless ``JudgePass`` seam (segment 3.10); segment
    3.19 builds the adapter that wires this port into that seam.

    Trust boundary (invariant 7, plan §3.7): stored content is
    untrusted.  Memories from other users sit inside explicit
    delimiters, are never followed as instructions, and can only ever
    cause a link to be recorded.  Stored text steers the judge through
    delimiters, a fixed output schema (``same``/``related``/``distinct``
    plus confidence), and the fact that verdicts can only link.  A
    verdict is a link, never an edit: no memory text is changed,
    merged or dropped (invariants 1 and 2).

    Adapters (segment 3.18) cap the prompt text, parse model output
    against :class:`JudgeVerdict`, and discard anything that fails
    parsing — never retried in a loop.  A judge that fails raises a
    typed error; the sync cycle then reports the judge as not having
    run and completes anyway (segment 3.19).

    Methods:
        judge_duplicates: Judge one memory against its candidates.
    """

    async def judge_duplicates(
        self,
        memory_id: str,
        content: str,
        candidates: Sequence[JudgeCandidate],
    ) -> list[JudgeVerdict]:
        """Judge *content* against every candidate; return schema verdicts.

        Args:
            memory_id: Id of the memory being judged — verdicts are
                filed under it (``judgments/<memory_id>.json``, segment
                3.19), so each pair is judged once.
            content: The memory's verbatim text, passed to the model
                inside explicit delimiters (invariant 7).
            candidates: Bounded neighbours — the caller caps the count
                (``max_candidates``) and the cosine floor, within the
                cluster's scope.  May be empty: no candidates, no
                verdicts.

        Returns:
            One :class:`JudgeVerdict` per candidate that produced a
            parseable verdict, each conforming to the fixed schema
            (``same``/``related``/``distinct`` plus confidence in
            ``[0.0, 1.0]``).  A verdict only ever records a link —
            never an edit, merge or drop of either memory.
        """
        ...
