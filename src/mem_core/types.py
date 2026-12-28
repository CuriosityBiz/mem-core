"""Record types for mem_core.

Dataclasses carrying the shapes used by every port — the contract between
store, index, fusion, ingest, and export layers.

Design sources: design.md §9 (write path record), §11 (topic taxonomy),
§12 (exchange envelope); eval/_store/types.py (shapes ported and adapted).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal


@dataclass(frozen=True, slots=True)
class Provenance:
    """Immutable provenance anchor for a verbatim memory record.

    Carries the source-of-truth metadata — never modified, never executed.

    Attributes:
        source_uri: Where this text came from (file path, session id, url…).
        span: Position within the source (e.g. ``"line 42-67"``).
        observed_at: ISO-8601 timestamp of first observation.
    """

    source_uri: str | None
    span: str | None
    observed_at: str | None


@dataclass(frozen=True, slots=True)
class Memory:
    """A single stored memory unit — verbatim content + metadata.

    Fields ported from ``eval._store.types.Memory`` with Phase 0 spatial
    columns dropped (``temporal_rank``, ``centroid_distance``) and project-
    scoped taxonomy added per PLAN.md schema.

    ``room_id`` stays as a compatibility column (design.md §11) — it
    drives nothing in the hybrid baseline.

    Attributes:
        memory_id: Content-derived idempotency key (also used as identifier).
        project: Project scope this memory belongs to.
        topic_id: FK to the topics table — every memory must have one.
        content: The verbatim text. Source of truth — never modified.
        embedding: Dense vector, or ``None`` when the record came from a
            store that holds no vectors.  Single-copy embeddings (plan
            2026-12-19 §10, L5b): stored vectors live ONLY in the Lance
            table — ``RelationalStore`` readers return ``None`` here, and
            ``append`` ignores the field (the write path feeds it to the
            vector index via ``index_memory`` instead).  Callers that need
            the stored vector read it from the vector index.
        idempotency_key: Content-derived hash for idempotent appends.
        importance: Numeric importance score (default 1.0).
        event_from: When this event occurred (ISO-8601, None = unknown).
        event_to: Optional end of event (None = open-ended).
        expired_at: Optional expiration timestamp (None = not expired).
        created_at: When the record was first stored (ISO-8601).
        source_uri: Provenance — source location.
        span: Provenance — position within source.
        observed_at: Provenance — when first observed.
        embedding_model_id: Which model produced this embedding.
        category: Creator-supplied category (raw value, ``None`` when unset).
        subcategory: Creator-supplied sub-category (raw value, ``None`` when
            unset).
        room_id: Compatibility column only — drives no logic.
    """

    memory_id: str
    project: str
    topic_id: str
    content: str
    embedding: list[float] | None
    idempotency_key: str
    embedding_model_id: str
    importance: float = 1.0
    event_from: str | None = None
    event_to: str | None = None
    expired_at: str | None = None
    created_at: str = field(default_factory=lambda: _utc_now_iso())
    source_uri: str | None = None
    span: str | None = None
    observed_at: str | None = None
    category: str | None = None
    subcategory: str | None = None
    room_id: str = ""


@dataclass(frozen=True, slots=True)
class Hit:
    """A search result hit.

    Attributes:
        memory_id: Matching memory identifier.
        score: Similarity score (higher = better).  For vector search
            this is ``1 - L2_distance`` on unit-normalized vectors
            (monotonically related to cosine similarity).  For lexical
            search this is negated BM25 rank.
        rank: Position within the result set (1-based).
    """

    memory_id: str
    score: float
    rank: int


@dataclass(frozen=True, slots=True)
class ExplanationRecord:
    """Explanation of a fusion result — retrieval explains itself.

    Carries the embedder identifier, both sub-list result sets with their
    individual ranks, and the fused final order (design.md §3).

    Attributes:
        embedder_id: Identifier of the embedding model used.
        vector_leg: Hits from the vector search leg.
        lexical_leg: Hits from the lexical (FTS5) search leg.
        vector_ranks: Map of memory_id → best vector rank
            (1-based, missing = not retrieved).
        lexical_ranks: Map of memory_id → best lexical rank
            (1-based, missing = not retrieved).
        fused_order: List of memory_ids in fused (RRF) descending order.
        event_time_predicate: Temporal predicate string applied by
            ``as_of`` (None when ``as_of`` was not provided).
        transaction_time_predicate: Temporal predicate string applied
            by ``as_known_at`` (None when ``as_known_at`` was not
            provided).
    """

    embedder_id: str
    vector_leg: list[Hit]
    lexical_leg: list[Hit]
    vector_ranks: dict[str, int]
    lexical_ranks: dict[str, int]
    fused_order: list[str]
    event_time_predicate: str | None = None
    transaction_time_predicate: str | None = None


@dataclass(frozen=True, slots=True)
class Scope:
    """Search scoping constraints — project/topic scoped (design.md §11).

    Replaces the old room-scope (Phase 0 spatial, cut). All fields are
    optional; a fully-unscoped query passes ``Scope()`` (no filters).

    Attributes:
        project: Filter to a single project. None = cross-project.
        topic: Filter to a specific topic. None = no topic filter.
    """

    project: str | None = None
    topic: str | None = None


@dataclass(frozen=True, slots=True)
class VerbatimRecord:
    """A verbatim output record from a SessionSource adapter.

    Yields normalized, unmodified text with provenance — the first stage
    of the write path. Content is byte-identical to source turns.

    Attributes:
        id: Stable record identifier.
        content: The verbatim text. Never modified.
        provenance: Source metadata.
        role: Conversation role (``'user'``/``'assistant'``) when the source
            provides it.
        category: Creator-supplied category, passed through raw; ``None``
            when the creator provides none.
        subcategory: Creator-supplied sub-category, passed through raw;
            ``None`` when the creator provides none.
    """

    id: str
    content: str
    provenance: Provenance
    role: str | None = None
    category: str | None = None
    subcategory: str | None = None


# Sync-outbox operation kinds (clusters plan §3.1).  Named alias so the
# Outbox port, the SQLite implementation and OutboxRow share one type.
OutboxOp = Literal["upsert", "delete", "page-upsert", "page-delete"]


@dataclass(frozen=True, slots=True)
class OutboxRow:
    """One pending row in a sync outbox — a memory's state awaiting push.

    Rows coalesce by ``memory_id``: the outbox never holds more than one
    row per memory, so a pending row is always the memory's current state
    waiting to be written; events only ever refresh it.  ``enqueued_at``
    is the first-insert timestamp and never changes; ``updated_at`` moves
    with every refresh.

    Attributes:
        memory_id: The memory this row describes.
        project: Project scope of the memory.
        op: Pending operation — ``"upsert"`` or ``"delete"``.
        enqueued_at: ISO-8601 timestamp of the first event (never changes).
        updated_at: ISO-8601 timestamp of the latest event (moves).
    """

    memory_id: str
    project: str
    op: OutboxOp
    enqueued_at: str
    updated_at: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()
