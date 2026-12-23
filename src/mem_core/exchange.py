"""Exchange — mem-core-export/1 NDJSON format + port functions.

Canonical exchange format for mem_core: one JSON header line followed
by sorted NDJSON records (topics, memories, strands).  Vectors excluded
by default (model-specific, heavy; derivable via re-embed).

Format specification
--------------------
Header line (JSON object):
    {"format": "mem-core-export/1",
     "mem_core_version": "0.1.0",
     "exported_at": "<ISO-8601 UTC>",
     "embedding": {"model_id": "mixedbread-ai/mxbai-embed-large-v1",
                   "dim": 1024, "window": 512},
     "counts": {"memories": N, "strands": M}}

Topic line:
    {"type": "topic", "topic_id": "...", "name": "...",
     "category": "...|null", "subcategory": "...|null"}

Memory line:
    {"type": "memory", "key": "<sha256 hex>", "content": "...",
     "provenance": {"source_uri": "...", "span": "...",
                    "observed_at": "..."},
     "event_from": "...", "event_to": "..."|null,
     "expired_at": "..."|null,  # deprecated: will be removed in a future format version
     "topic": "topic_id_string", "category": "..."|omitted,
     "subcategory": "..."|omitted, "importance": 1.0,
     "project": "project_name"}
    ``category`` and ``subcategory`` are OPTIONAL creator-supplied fields
    (plan v3 row 3): emitted only when set, omitted entirely when unset —
    exports of category-free stores stay byte-identical.  Importers
    default both to ``None``, so files without them import exactly as
    before and older readers ignore the unknown keys (the same
    non-breaking pattern as the strand ``weight`` field — mem-core-
    export/1 stays at version /1).
    Legacy files may carry "embedding": [float, ...] on memory lines —
    it is IGNORED and never written anywhere (single-copy embeddings,
    plan §10 L5b: the store keeps no vectors).  New exports never emit
    the field.

Strand line:
    {"type": "strand", "from": "<memory_id>", "to": "<memory_id>",
     "strand_type": "near|caused|supersedes",
     "weight": <float>}   (optional; default 1.0 when omitted)
    (strand_id omitted — deterministic from from+to+type).

    ``weight`` is a NON-BREAKING optional field: readers of older files
    default to 1.0 (exactly the pre-field behaviour) and older readers
    ignore the unknown key.  Because the field is optional with a
    backward-compatible default, mem-core-export/1 stays at version /1 —
    bumping to /2 would needlessly break interop for both directions.

Line ordering: header first; remaining lines sorted by
``(type, sort_key)`` where sort_key is topic_id for topics,
key for memories, and (from, to) for strands.  This guarantees
byte-identical output for unchanged store state (when exported_at
is fixed).

JSON encoding: ``json.dumps(obj, ensure_ascii=False, separators=(",", ":"))``
— compact, UTF-8 safe, no pretty-printing.

Exception hierarchy
-------------------
``ExchangeError`` — base for all exchange failures.
``ExchangeFormatError`` — malformed NDJSON, missing header, bad fields,
    or a memory ``key`` that does not match ``sha256(content)``
    (exchange data is untrusted input — keys are verified, never
    trusted).
``ExchangeModelMismatchError`` — header embedding info differs from active
    config preset (signals re-embed requirement).
``ExchangeLoopError`` — export/import called from inside a running
    event loop (they are sync-only; async callers must offload via
    ``asyncio.to_thread``).

Design source: design.md §12.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

from mem_core import __version__
from mem_core import config as _config
from mem_core.types import Memory

# ---------------------------------------------------------------------------
# Narrow structural protocol — used by exchange functions
# ---------------------------------------------------------------------------


class ExchangeStore(Protocol):
    """Structural protocol for stores used by exchange export/import.

    RelationalStore satisfies this structurally.  The protocol is
    intentionally narrow: only the methods needed by the exchange
    functions are declared, decoupling the exchange logic from the
    broader MemoryStore port contract.

    Required methods:
        append: Insert a memory.
        upsert_topic: Insert/update a topic.
        add_strand: Insert a strand.
        list_memories: Return all memories.
        list_topics: Return all topics.
        list_strands: Return all strands.
        list_occurrences: Return all occurrences.
        counts: Row counts for memories/topics/strands.
    """

    async def append(self, memory: Memory) -> str:
        """Insert a memory with idempotency guarantee."""
        ...

    async def upsert_topic(
        self,
        topic_id: str,
        project: str,
        name: str,
        category: str | None = None,
        subcategory: str | None = None,
    ) -> None:
        """Insert or update a topic."""
        ...

    async def add_strand(
        self,
        strand_id: str,
        source_id: str,
        target_id: str,
        link_type: str,
        weight: float = 1.0,
    ) -> None:
        """Insert a strand."""
        ...

    async def list_memories(self) -> list[Memory]:
        """Return all memories."""
        ...

    async def list_topics(
        self,
    ) -> list[tuple[str, str, str, str | None, str | None]]:
        """Return all topics with project.

        Returns a 5-tuple per topic: ``(
            topic_id, name, project, category, subcategory
        )``.
        """
        ...

    async def list_strands(self) -> list[tuple[str, str, str, float]]:
        """Return all strands."""
        ...

    def list_occurrences(self) -> list[tuple[str, str, str | None, str | None]]:
        """Return all occurrences as 4-tuples:
        ``(memory_id, project, source_uri, observed_at)``."""
        ...

    async def add_occurrence(
        self,
        memory_id: str,
        project: str,
        source_uri: str | None,
        observed_at: str | None,
    ) -> None:
        """Insert an occurrence with idempotent guard."""
        ...

    def counts(self) -> dict[str, int]:
        """Return row counts for memories, topics, strands."""
        ...


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ExchangeError(Exception):
    """Base exception for all exchange failures.

    Subclasses specialize for format errors and model mismatches.
    """


class ExchangeFormatError(ExchangeError):
    """Malformed exchange data — bad NDJSON, missing header, bad fields.

    Raised when the export data cannot be parsed into the expected
    mem-core-export/1 structure.
    """


class ExchangeModelMismatchError(ExchangeError):
    """Imported model info does not match active config preset.

    Raised when the header's ``embedding`` block (model_id, dim, window)
    differs from the active preset in configuration.  This signals that
    the memories must be re-embedded under the current model.

    Attributes:
        header_model: The model_id from the import header.
        header_dim: The dim from the import header.
        header_window: The window from the import header.
        preset_model: The model_id from the active config preset.
        preset_dim: The dim from the active config preset.
        preset_window: The window from the active config preset.
    """

    def __init__(
        self,
        header_model: str,
        header_dim: int,
        header_window: int,
        preset_model: str,
        preset_dim: int,
        preset_window: int,
    ) -> None:
        self.header_model = header_model
        self.header_dim = header_dim
        self.header_window = header_window
        self.preset_model = preset_model
        self.preset_dim = preset_dim
        self.preset_window = preset_window
        super().__init__(
            f"Model/dim/window mismatch: header has model_id={header_model!r}, "
            f"dim={header_dim}, window={header_window}; "
            f"active preset has model_id={preset_model!r}, "
            f"dim={preset_dim}, window={preset_window}. "
            f"Re-embed required."
        )


class ExchangeLoopError(ExchangeError):
    """Exchange function invoked from inside a running event loop.

    ``export``/``import_`` are intentionally synchronous.  The previous
    thread-pool shim drove the shared sqlite3.Connection from ad-hoc
    worker threads on fresh event loops — interleaved writes and loop
    churn for any async caller.  There is no async caller today (MCP
    does not call exchange; the CLI calls it synchronously), so
    offloading is the async caller's job::

        await asyncio.to_thread(export, store)
        await asyncio.to_thread(import_, data, store)
    """


# ---------------------------------------------------------------------------
# Format dataclasses (frozen, slot-allocated for memory efficiency)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TopicData:
    """Export/import record for a topic entry.

    Attributes:
        topic_id: Unique topic identifier (PK of topics table).
        name: Display name of the topic.
        project: Project this topic belongs to (design.md §12 extension).
        category: Optional topic category.
        subcategory: Optional topic sub-category.
    """

    topic_id: str
    name: str
    project: str
    category: str | None
    subcategory: str | None


@dataclass(frozen=True, slots=True)
class StrandData:
    """Export/import record for a strand entry.

    strand_id is computed deterministically as
    ``sha256(f"{from}:{to}:{strand_type}".encode()).hexdigest()``
    so it does not need to be stored in the export.

    Attributes:
        from_: Source memory_id (content hash).
        to: Target memory_id (content hash).
        strand_type: Link type — ``"near"``, ``"caused"``, or ``"supersedes"``.
    weight: Link weight (default 1.0).  Optional in the format: old files
        without the field import at 1.0; new files always carry it so
        non-default weights survive export→import round trips.
    """

    from_: str
    to: str
    strand_type: str
    weight: float = 1.0

    @property
    def strand_id(self) -> str:
        """Deterministic strand identifier from from+to+type."""
        return hashlib.sha256(
            f"{self.from_}:{self.to}:{self.strand_type}".encode()
        ).hexdigest()

    def to_dict(self) -> dict[str, str | float]:
        """Convert to dict for JSON serialization (strands use 'from', not 'from_').

        ``weight`` is always emitted (default 1.0) — an explicit field
        keeps exports self-describing, while import still defaults 1.0
        for files that omit it.
        """
        return {
            "type": "strand",
            "from": self.from_,
            "to": self.to,
            "strand_type": self.strand_type,
            "weight": self.weight,
        }


@dataclass(frozen=True, slots=True)
class MemoryData:
    """Export/import record for a memory entry.

    ``key`` maps to the format spec field ``"key"`` — it carries the
    content-derived sha256 hex digest which serves as memory_id,
    idempotency_key, and import merge key.

    Attributes:
        key: Content-derived sha256 hex digest (memory_id / idempotency_key).
        content: Verbatim memory content (source of truth).
        provenance: Dict with source_uri, span, observed_at.
        event_from: When this event occurred (ISO-8601, None = unknown).
        event_to: Optional end of event (None = open-ended).
        expired_at: Optional expiration timestamp (None = not expired).
        topic: Topic id this memory belongs to.
        category: Optional creator-supplied category (``None`` when
            unset).  Optional format field (plan v3 row 3): emitted only
            when set — ``build_memory_record`` omits unset ones so
            category-free exports stay byte-identical; ``import_``
            defaults it to ``None``.
        subcategory: Optional creator-supplied sub-category (``None``
            when unset) — same optional-field rules as ``category``.
        importance: Numeric importance score (default 1.0).
        project: Project scope for the memory.
        embedding: LEGACY optional embedding vector (older files).  Read
            and ignored — never stored (single-copy embeddings, plan §10
            L5b); new exports never emit it.
    """

    key: str
    content: str
    provenance: dict[str, str | None]
    event_from: str | None
    event_to: str | None
    expired_at: str | None
    topic: str
    importance: float
    project: str
    embedding: list[float] | None = None
    category: str | None = None
    subcategory: str | None = None


@dataclass(frozen=True, slots=True)
class OccurrenceData:
    """Export/import record for an occurrence entry.

    Records a (memory_id, project, source_uri, observed_at) tuple
    — one row per observation of deduplicated content.

    Attributes:
        memory_id: Content-derived sha256 hex digest (FK → memories).
        project: Project scope of this observation.
        source_uri: Source of this observation (nullable).
        observed_at: When first observed (nullable, ISO-8601).
    """

    memory_id: str
    project: str
    source_uri: str | None
    observed_at: str | None


# ---------------------------------------------------------------------------
# Sorting key helper
# ---------------------------------------------------------------------------


def _sort_key(record: dict[str, Any]) -> tuple[str, ...]:
    """Return a sort key for a single NDJSON record dict.

    Lines are sorted by ``(type, sort_key)`` for byte-stable ordering.

    Args:
        record: Parsed JSON dict with a ``"type"`` field.

    Returns:
        Sort key tuple — (type_name, identifier).
    """
    record_type = record.get("type", "")
    if record_type == "topic":
        return (record_type, record.get("topic_id", ""))
    if record_type == "memory":
        return (record_type, record.get("key", ""))
    if record_type == "strand":
        return (record_type, record.get("from", ""), record.get("to", ""))
    if record_type == "occurrence":
        return (record_type, record.get("memory_id", ""), record.get("project", ""))
    return (record_type, "")


# ---------------------------------------------------------------------------
# Record builders (shared by snapshot export and the cluster codec)
# ---------------------------------------------------------------------------


def build_topic_record(
    topic_id: str,
    name: str,
    project: str,
    category: str | None,
    subcategory: str | None,
) -> dict[str, Any]:
    """Build one ``topic`` NDJSON record dict from a store topic row.

    Args:
        topic_id: Unique topic identifier.
        name: Display name of the topic.
        project: Project this topic belongs to.
        category: Optional topic category.
        subcategory: Optional topic sub-category.

    Returns:
        Record dict with ``"type": "topic"`` plus the TopicData fields.
    """
    topic_data = TopicData(
        topic_id=topic_id,
        name=name,
        project=project,
        category=category,
        subcategory=subcategory,
    )
    d = dataclasses.asdict(topic_data)
    d["type"] = "topic"
    return d


def build_memory_record(mem: Memory, *, with_vectors: bool = False) -> dict[str, Any]:
    """Build one ``memory`` NDJSON record dict from a store Memory row.

    ``embedding`` is present only when ``with_vectors``.  ``category``
    and ``subcategory`` are emitted only when set (non-``None``): unset
    values are omitted entirely, so a category-free memory produces the
    legacy record shape and exports of category-free stores stay
    byte-identical (plan v3 row 3).

    Args:
        mem: Store memory row to build the record from.
        with_vectors: If True, include the embedding vector.

    Returns:
        Record dict with ``"type": "memory"`` plus the MemoryData fields.
    """
    provenance: dict[str, str | None] = {
        "source_uri": mem.source_uri,
        "span": mem.span,
        "observed_at": mem.observed_at,
    }
    mem_data = MemoryData(
        key=mem.memory_id,
        content=mem.content,
        provenance=provenance,
        event_from=mem.event_from,
        event_to=mem.event_to,
        expired_at=mem.expired_at,
        topic=mem.topic_id,
        importance=mem.importance,
        project=mem.project,
        embedding=mem.embedding if with_vectors else None,
        category=mem.category,
        subcategory=mem.subcategory,
    )
    d = dataclasses.asdict(mem_data)
    d["type"] = "memory"
    if not with_vectors:
        d.pop("embedding", None)
    # Byte-compat (plan v3 row 3): unset category/subcategory are omitted,
    # not emitted as null — a category-free memory exports the legacy bytes.
    if d["category"] is None:
        del d["category"]
    if d["subcategory"] is None:
        del d["subcategory"]
    return d


def build_strand_record(
    source_id: str, target_id: str, link_type: str, weight: float
) -> dict[str, Any]:
    """Build one ``strand`` NDJSON record dict from a store strand row.

    Uses ``StrandData.to_dict()`` semantics (``from``/``to`` keys, ``weight``
    always emitted).

    Args:
        source_id: Source memory_id.
        target_id: Target memory_id.
        link_type: Link type (``"near"``, ``"caused"``, ``"supersedes"``).
        weight: Link weight.

    Returns:
        Record dict with ``"type": "strand"``.
    """
    strand = StrandData(
        from_=source_id, to=target_id, strand_type=link_type, weight=weight
    )
    return strand.to_dict()


def build_occurrence_record(
    memory_id: str, project: str, source_uri: str | None, observed_at: str | None
) -> dict[str, Any]:
    """Build one ``occurrence`` NDJSON record dict from a store row.

    Args:
        memory_id: Content-derived sha256 hex digest.
        project: Project scope of this observation.
        source_uri: Source of this observation (nullable).
        observed_at: When first observed (nullable, ISO-8601).

    Returns:
        Record dict (``"type": "occurrence"`` + OccurrenceData fields).
    """
    occ_data = OccurrenceData(
        memory_id=memory_id,
        project=project,
        source_uri=source_uri,
        observed_at=observed_at,
    )
    d = dataclasses.asdict(occ_data)
    d["type"] = "occurrence"
    return d


# ---------------------------------------------------------------------------
# Core export / import functions
# ---------------------------------------------------------------------------


def export(
    store: ExchangeStore,
    *,
    with_vectors: bool = False,
    exported_at: str | None = None,
) -> bytes:
    """Export store contents to the mem-core-export/1 NDJSON format.

    Serialises all topics, memories, and strands into a single byte
    buffer: one JSON header line followed by sorted NDJSON records.

    # Header fields:
        - ``format``: Always ``"mem-core-export/1"``.
        - ``mem_core_version``: Package version from mem_core.__version__.
        - ``exported_at``: ISO-8601 UTC timestamp (auto-generated if None).
        - ``embedding``: The STORE's actual embedding model — the
          memories' common ``embedding_model_id`` and vector length, or
          the active config preset when the store is empty.  ``window``
          is not stored per memory, so it always comes from the active
          config preset.
        - ``counts``: Row counts for memories, strands, and occurrences.

    Memory lines omit ``embedding`` (the only mode since single-copy
    embeddings, plan §10 L5b — ``with_vectors=True`` raises a typed
    :class:`ExchangeError`: the store carries no vectors any more).

    Line ordering: header first, then all remaining lines sorted by
    ``(type, sort_key)`` — topics by topic_id, memories by key, strands
    by (from, to).  This guarantees byte-identical output for unchanged
    store state when exported_at is fixed.

    Args:
        store: Memory store to export from.
        with_vectors: RETIRED under single-copy embeddings (plan §10,
            L5b): ``True`` raises :class:`ExchangeError` — the store
            carries no vectors.  Kept in the signature for caller
            compatibility.
        exported_at: Fixed timestamp string for deterministic output.
            ``None`` → generates fresh UTC timestamp.

    Returns:
        NDJSON bytes (UTF-8 encoded).

    Raises:
        ExchangeError: If store methods fail or data is inconsistent
            (including a store whose memories carry mixed
            ``embedding_model_id`` values — run re-embed first).
        ExchangeLoopError: If called from inside a running event loop.
    """
    settings = _config.get_settings()
    preset = settings.active

    if with_vectors:
        # Single-copy embeddings (plan §10, L5b): the store carries no
        # vectors any more — they live only in the Lance table.  Exporting
        # a file that claims vectors it cannot supply would misdescribe
        # the store, so this is a typed refusal, not a silent empty field.
        raise ExchangeError(
            "with_vectors=True is not supported under single-copy "
            "embeddings (plan 2026-12-19 §10): stored vectors live only "
            "in the Lance table, and the canonical store keeps no "
            "embedding blobs.  Export without vectors; vectors travel "
            "with the Lance directory, and a fresh install re-embeds."
        )

    if exported_at is None:
        exported_at = datetime.now(UTC).isoformat()

    # Fetch all data from store (bulk readers — sanctioned per 1.17/2.3).
    topics: list[tuple[str, str, str, str | None, str | None]] = asyncio_run(
        store.list_topics()
    )
    memories: list[Memory] = asyncio_run(store.list_memories())
    strands: list[tuple[str, str, str, float]] = asyncio_run(store.list_strands())
    occurrences: list[tuple[str, str, str | None, str | None]] = (
        store.list_occurrences()
    )

    # Header model/dim describe the STORE's embeddings, never the active
    # config preset: a store re-embedded under a different model must
    # export that model's coordinates, otherwise the importer's
    # require_matching_model check is vacuous whenever exporter and
    # importer happen to share config.  Uniformity is enforced (same
    # discipline as reembed step 2) — a mixed-model store refuses to
    # export rather than silently describe only one of its models.
    # Single-copy embeddings (plan §10, L5b): the store carries no
    # vectors, so the header DIM comes from the active preset (the
    # configured model's coordinates); the stored vectors' real width
    # lives in the Lance table metadata.
    if memories:
        model_ids = {m.embedding_model_id for m in memories}
        if len(model_ids) != 1:
            raise ExchangeError(
                "store embedding_model_id values are not uniform: "
                f"{sorted(model_ids)} — run re-embed before exporting"
            )
        header_model_id = next(iter(model_ids))
        header_dim = preset.dim
    else:
        # Empty store: nothing on disk to describe — fall back to config.
        header_model_id = preset.model_id
        header_dim = preset.dim

    # Build header.
    header = {
        "format": "mem-core-export/1",
        "mem_core_version": __version__,
        "exported_at": exported_at,
        "embedding": {
            # window is not stored per memory — config preset is the only
            # available source (documented in the format spec above).
            "model_id": header_model_id,
            "dim": header_dim,
            "window": preset.window_tokens,
        },
        "counts": {
            "memories": len(memories),
            "strands": len(strands),
            "occurrences": len(occurrences),
        },
    }

    # Collect non-header records as dicts.
    records: list[dict[str, Any]] = []

    # Topics — include project field (design.md §12 extension).
    for topic_id, name, project, category, subcategory in topics:
        records.append(
            build_topic_record(topic_id, name, project, category, subcategory)
        )

    # Memories.
    for mem in memories:
        records.append(build_memory_record(mem, with_vectors=with_vectors))

    # Strands — weight now round-trips (format-optional field).
    for source_id, target_id, link_type, weight in strands:
        records.append(build_strand_record(source_id, target_id, link_type, weight))

    # Occurrences — (memory_id, project, source_uri, observed_at).
    for memory_id, project, source_uri, observed_at in occurrences:
        records.append(
            build_occurrence_record(memory_id, project, source_uri, observed_at)
        )

    # Sort records by (type, sort_key).
    records.sort(key=_sort_key)

    # Serialize header first, then sorted records.
    parts: list[str] = [json.dumps(header, ensure_ascii=False, separators=(",", ":"))]
    for rec in records:
        parts.append(json.dumps(rec, ensure_ascii=False, separators=(",", ":")))

    return ("\n".join(parts) + "\n").encode("utf-8")


def import_(
    data: bytes,
    store: ExchangeStore,
    *,
    require_matching_model: bool = True,
    exported_at: str | None = None,
) -> dict[str, int]:
    """Import memories from mem-core-export/1 NDJSON bytes into the store.

    Merge semantics — never duplicates:
    - Topics: upsert (insert or update by topic_id).
    - Memories: insert with ON CONFLICT(idempotency_key) DO NOTHING.
      Duplicate keys are skipped (counted in ``memories_skipped``).
    - Strands: inserted (INSERT OR IGNORE equivalent via key collision),
      with the format's optional ``weight`` field (default 1.0 when the
      file omits it — mem-core-export/1 files predating the field).

    Key validation: exchange data is untrusted input.  Every memory
    record's ``key`` is recomputed as ``sha256(content)`` (the exact
    recipe :meth:`mem_core.storer.Storer._content_hash` uses) and the
    import refuses any mismatch — a crafted file cannot break the
    content-derived-id invariant or plant duplicate-looking identities.
    Validation runs before any store mutation, so a rejected file
    leaves the store untouched.

    Memory category/sub-category: optional record fields (plan v3 row 3)
    pass through verbatim into the appended :class:`~mem_core.types.Memory`;
    records without them import with ``None`` (exactly the pre-field
    behaviour).

    Vector leg: exchange never wires a VectorIndex, and under
    single-copy embeddings (plan §10, L5b) the store carries no vectors
    at all — a file's legacy ``embedding`` field is never written
    anywhere.  Imported memories stay invisible to the vector leg until
    the next re-embed run re-embeds them from their intact content.
    The result carries ``"vector_leg_blind": 1`` so callers cannot
    mistake lexical-only recall for full hybrid coverage.

    Model validation: when ``require_matching_model=True`` (default),
    the header's embedding info is compared against the active config
    preset.  A mismatch (model_id, dim, or window_tokens differing)
    raises :class:`ExchangeModelMismatchError`.  Set to ``False`` to skip
    validation (e.g. when planning re-embed separately).

    Args:
        data: NDJSON bytes in mem-core-export/1 format.
        store: The :class:`ExchangeStore`-conforming store to import into.
        require_matching_model: If True, raise on model/dim mismatch.
        exported_at: Optional fixed timestamp (not used in import logic;
            stored alongside other params for protocol alignment).

    Returns:
        Dict with counts:
            - ``"topics"``: Total unique topics processed.
            - ``"memories"``: New memories inserted.
            - ``"memories_skipped"``: Duplicates (already existed).
            - ``"strands"``: Total strands processed.
            - ``"vector_leg_blind"``: Always 1 — imported memories are
              not indexed into vec0; the vector search leg requires a
              re-embed run before it sees this data.

    Raises:
        ExchangeFormatError: If NDJSON is malformed or header is invalid,
            or if a memory ``key`` does not match ``sha256(content)``.
        ExchangeModelMismatchError: If model/dim/window mismatch and
            ``require_matching_model=True``.
        ExchangeLoopError: If called from inside a running event loop.
    """
    # Parse NDJSON — header must be first line.
    try:
        decoded = data.decode("utf-8")
        stripped = decoded.strip()
        if not stripped:
            raise ExchangeFormatError("Empty exchange data")
        lines = stripped.split("\n")
        header = json.loads(lines[0])
    except json.JSONDecodeError as exc:
        raise ExchangeFormatError(f"Failed to parse header line: {exc}") from exc

    # Validate header format.
    if header.get("format") != "mem-core-export/1":
        raise ExchangeFormatError(
            f"Unsupported format: {header.get('format')!r}"
            # 'mem-core-export/1' is the only accepted value
            f" (expected 'mem-core-export/1')"
        )

    header_embedding = header.get("embedding", {})
    header_model = header_embedding.get("model_id", "")
    header_dim = header_embedding.get("dim", 0)
    header_window = header_embedding.get("window", 0)

    # Model/dim/window check against active preset.
    if require_matching_model:
        try:
            settings = _config.get_settings()
            preset = settings.active
            if (
                header_model != preset.model_id
                or header_dim != preset.dim
                or header_window != preset.window_tokens
            ):
                raise ExchangeModelMismatchError(
                    header_model=header_model,
                    header_dim=header_dim,
                    header_window=header_window,
                    preset_model=preset.model_id,
                    preset_dim=preset.dim,
                    preset_window=preset.window_tokens,
                )
        except ExchangeModelMismatchError:
            # Re-raise model mismatch directly.
            raise
        except (FileNotFoundError, OSError) as exc:
            raise ExchangeError(
                f"cannot verify import model compatibility (settings unreadable): {exc}"
            ) from exc
        except Exception as exc:
            raise ExchangeFormatError(
                f"Failed to validate model against config: {exc}"
            ) from exc

    # Parse remaining lines.
    records: list[dict[str, Any]] = []
    for i, line in enumerate(lines[1:], start=2):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            records.append(json.loads(stripped))
        except json.JSONDecodeError as exc:
            raise ExchangeFormatError(f"Malformed NDJSON on line {i}: {exc}") from exc

    # Classify records by type.
    topic_records = [r for r in records if r.get("type") == "topic"]
    memory_records = [r for r in records if r.get("type") == "memory"]
    strand_records = [r for r in records if r.get("type") == "strand"]
    occurrence_records = [r for r in records if r.get("type") == "occurrence"]

    # Count totals before import (for return value).
    n_topics = len(topic_records)
    n_strands = len(strand_records)
    n_occurrences = len(occurrence_records)

    # Untrusted-input key validation BEFORE any store mutation: every
    # memory key must equal sha256(content), recomputed with the exact
    # recipe Storer._content_hash uses.  A crafted file with a wrong
    # key would otherwise break the content-derived-id invariant and
    # plant identities no Storer write could ever produce.  Checking
    # the whole file first means a rejected import leaves the store
    # fully untouched (no partial topics/memories/strands).
    for i, rec in enumerate(memory_records):
        content = rec.get("content", "")
        expected = hashlib.sha256(content.encode("utf-8")).hexdigest()
        if rec.get("key", "") != expected:
            raise ExchangeFormatError(
                f"memory key {rec.get('key', '')!r} does not match "
                f"sha256(content) ({expected}) — refusing import "
                "(keys are content-derived, never trusted)"
            )

    # Upsert topics first (FK prerequisite for memories).
    for rec in topic_records:
        asyncio_run(
            store.upsert_topic(
                topic_id=rec["topic_id"],
                project=rec.get("project", ""),
                name=rec["name"],
                category=rec.get("category"),
                subcategory=rec.get("subcategory"),
            )
        )

    # Import memories with dedup counting.
    n_memories = 0
    n_memories_skipped = 0

    # Count via the protocol's counts() — typed, no duck-typing.
    mem_before: int = store.counts()["memories"]

    for rec in memory_records:
        topic = rec.get("topic", "")
        key = rec.get("key", "")
        content = rec.get("content", "")
        provenance = rec.get("provenance", {})
        event_from = rec.get("event_from") or rec.get("valid_from", "") or None
        event_to = rec.get("event_to") or rec.get("valid_to")
        expired_at = rec.get("expired_at")
        importance = rec.get("importance", 1.0)
        project = rec.get("project", "default")
        observed_at = (
            provenance.get("observed_at") if isinstance(provenance, dict) else None
        )
        source_uri = (
            provenance.get("source_uri") if isinstance(provenance, dict) else None
        )
        span = provenance.get("span") if isinstance(provenance, dict) else None
        # Optional creator-supplied fields (plan v3 row 3): absent in
        # pre-field files → None, exactly the pre-field behaviour.
        category = rec.get("category")
        subcategory = rec.get("subcategory")

        # Single-copy embeddings (plan §10, L5b): the store carries no
        # vectors — any ``embedding`` field in the file is metadata only
        # and is NOT written anywhere (there is no blob column, and this
        # flow never wires a vector index).  The model id is still taken
        # from the header so a later re-embed knows the source model.
        memory = Memory(
            memory_id=key,
            project=project,
            topic_id=topic,
            content=content,
            embedding=None,
            idempotency_key=key,
            embedding_model_id=header_model,
            importance=importance,
            event_from=event_from,
            event_to=event_to,
            expired_at=expired_at,
            source_uri=source_uri,
            span=span,
            observed_at=observed_at,
            category=category,
            subcategory=subcategory,
        )

        asyncio_run(store.append(memory))

    # Count after import — diff gives actual new inserts.
    mem_after: int = store.counts()["memories"]
    n_memories = mem_after - mem_before
    n_memories_skipped = len(memory_records) - n_memories

    # Import strands (INSERT OR IGNORE via key collision).
    for rec in strand_records:
        source_id = rec["from"]
        target_id = rec["to"]
        link_type = rec.get("strand_type", "near")
        weight = rec.get("weight", 1.0)
        strand_id = hashlib.sha256(
            f"{source_id}:{target_id}:{link_type}".encode()
        ).hexdigest()
        asyncio_run(
            store.add_strand(
                strand_id=strand_id,
                source_id=source_id,
                target_id=target_id,
                link_type=link_type,
                weight=weight,
            )
        )

    # Import occurrences (INSERT OR IGNORE via unique index).
    for rec in occurrence_records:
        memory_id = rec.get("memory_id", "")
        project = rec.get("project", "")
        source_uri = rec.get("source_uri")
        observed_at = rec.get("observed_at")
        asyncio_run(
            store.add_occurrence(
                memory_id=memory_id,
                project=project,
                source_uri=source_uri,
                observed_at=observed_at,
            )
        )

    # Imported memories carry NO vectors — this flow never wires a
    # VectorIndex, and the store keeps no blobs (plan §10 L5b), so the
    # vector search leg is blind until the next re-embed run re-embeds
    # them from their intact content.  Surfacing that state prevents
    # callers from mistaking lexical-only recall for full hybrid
    # coverage over the imported data.
    return {
        "topics": n_topics,
        "memories": n_memories,
        "memories_skipped": n_memories_skipped,
        "strands": n_strands,
        "occurrences": n_occurrences,
        "vector_leg_blind": 1,
    }


def sync(store: ExchangeStore, *, direction: str = "push") -> dict[str, int]:
    """Sync store with a remote/exchange.

    Stub — raises NotImplementedError.  Git/S3 adapters are Phase 2
    catalogue work, not this segment.

    Args:
        store: The store to sync.
        direction: ``"push"`` (local → remote) or ``"pull"`` (remote → local).

    Returns:
        Dict with sync operation counts (unreachable — always raises).

    Raises:
        NotImplementedError: Always — sync is deferred to Phase 2.
    """
    raise NotImplementedError(
        "sync() is a stub — git/S3 adapters are Phase 2 catalogue work "
        "(design.md §12).  Use export/import for manual exchange."
    )


# ---------------------------------------------------------------------------
# Async helper (for calling async methods in sync contexts)
# ---------------------------------------------------------------------------


def asyncio_run(coro: Any) -> Any:
    """Run an async coroutine on a fresh event loop — sync contexts only.

    Used by export/import to call async store methods (bulk readers,
    append, upsert) from the sync function body.

    Args:
        coro: Coroutine to execute.

    Returns:
        The coroutine's return value.

    Raises:
        ExchangeLoopError: If a live running event loop is detected.
            Exchange functions are sync-only; async callers must
            offload via ``asyncio.to_thread``.  The previous
            ThreadPoolExecutor shim (fresh pool + fresh loop per store
            call, driving the shared sqlite3.Connection from yet
            another thread) was removed — it risked interleaved writes
            and loop churn for any async caller.
    """
    import asyncio as _asyncio

    try:
        _asyncio.get_running_loop()
    except RuntimeError:
        # No running loop — safe to spin a fresh one for the coroutine.
        return _asyncio.run(coro)
    raise ExchangeLoopError(
        "exchange import/export are synchronous and cannot run inside a "
        "live event loop; async callers must offload via "
        "asyncio.to_thread (export, store) / asyncio.to_thread(import_, ...)"
    )
