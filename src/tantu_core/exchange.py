"""Exchange — tantu-export/1 NDJSON format + port functions.

Canonical exchange format for tantu_core: one JSON header line followed
by sorted NDJSON records (topics, memories, strands).  Vectors excluded
by default (model-specific, heavy; derivable via re-embed).

Format specification
--------------------
Header line (JSON object):
    {"format": "tantu-export/1",
     "tantu_version": "0.1.0",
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
     "valid_from": "...", "valid_to": "..."|null,
     "topic": "topic_id_string", "importance": 1.0,
     "project": "project_name"}
    + optional "embedding": [float, ...] when with_vectors=True.

Strand line:
    {"type": "strand", "from": "<memory_id>", "to": "<memory_id>",
     "strand_type": "near|caused|supersedes"}
    (strand_id omitted — deterministic from from+to+type).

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
``ExchangeFormatError`` — malformed NDJSON, missing header, bad fields.
``ExchangeModelMismatchError`` — header embedding info differs from active
    config preset (signals re-embed requirement).

Design source: design.md §12.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

from tantu_core import __version__
from tantu_core import config as _config
from tantu_core.types import Memory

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
    tantu-export/1 structure.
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
    """

    from_: str
    to: str
    strand_type: str

    @property
    def strand_id(self) -> str:
        """Deterministic strand identifier from from+to+type."""
        return hashlib.sha256(
            f"{self.from_}:{self.to}:{self.strand_type}".encode()
        ).hexdigest()

    def to_dict(self) -> dict[str, str]:
        """Convert to dict for JSON serialization (strands use 'from', not 'from_')."""
        return {
            "type": "strand",
            "from": self.from_,
            "to": self.to,
            "strand_type": self.strand_type,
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
        valid_from: When this memory became valid (ISO-8601).
        valid_to: Optional end of validity (None = still valid).
        topic: Topic id this memory belongs to.
        importance: Numeric importance score (default 1.0).
        project: Project scope for the memory.
        embedding: Optional embedding vector (only present with with_vectors=True).
    """

    key: str
    content: str
    provenance: dict[str, str | None]
    valid_from: str
    valid_to: str | None
    topic: str
    importance: float
    project: str
    embedding: list[float] | None = None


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
    return (record_type, "")


# ---------------------------------------------------------------------------
# Core export / import functions
# ---------------------------------------------------------------------------


def export(
    store: ExchangeStore,
    *,
    with_vectors: bool = False,
    exported_at: str | None = None,
) -> bytes:
    """Export store contents to the tantu-export/1 NDJSON format.

    Serialises all topics, memories, and strands into a single byte
    buffer: one JSON header line followed by sorted NDJSON records.

    Header fields:
        - ``format``: Always ``"tantu-export/1"``.
        - ``tantu_version``: Package version from tantu_core.__version__.
        - ``exported_at``: ISO-8601 UTC timestamp (auto-generated if None).
        - ``embedding``: Active preset model_id, dim, window_tokens.
        - ``counts``: Row counts for memories and strands.

    Memory lines omit ``embedding`` by default; include with
    ``with_vectors=True``.

    Line ordering: header first, then all remaining lines sorted by
    ``(type, sort_key)`` — topics by topic_id, memories by key, strands
    by (from, to).  This guarantees byte-identical output for unchanged
    store state when exported_at is fixed.

    Args:
        store: Memory store to export from.
        with_vectors: If True, include embedding vectors in memory lines.
        exported_at: Fixed timestamp string for deterministic output.
            ``None`` → generates fresh UTC timestamp.

    Returns:
        NDJSON bytes (UTF-8 encoded).

    Raises:
        ExchangeError: If store methods fail or data is inconsistent.
    """
    settings = _config.get_settings()
    preset = settings.active

    if exported_at is None:
        exported_at = datetime.now(UTC).isoformat()

    # Fetch all data from store (bulk readers — sanctioned per 1.17).
    topics: list[tuple[str, str, str, str | None, str | None]] = asyncio_run(
        store.list_topics()
    )
    memories: list[Memory] = asyncio_run(store.list_memories())
    strands: list[tuple[str, str, str, float]] = asyncio_run(store.list_strands())

    # Build header.
    header = {
        "format": "tantu-export/1",
        "tantu_version": __version__,
        "exported_at": exported_at,
        "embedding": {
            "model_id": preset.model_id,
            "dim": preset.dim,
            "window": preset.window_tokens,
        },
        "counts": {
            "memories": len(memories),
            "strands": len(strands),
        },
    }

    # Collect non-header records as dicts.
    records: list[dict[str, Any]] = []

    # Topics — include project field (design.md §12 extension).
    for topic_id, name, project, category, subcategory in topics:
        topic_data = TopicData(
            topic_id=topic_id,
            name=name,
            project=project,
            category=category,
            subcategory=subcategory,
        )
        d = dataclasses.asdict(topic_data)
        d["type"] = "topic"
        records.append(d)

    # Memories.
    for mem in memories:
        provenance: dict[str, str | None] = {
            "source_uri": mem.source_uri,
            "span": mem.span,
            "observed_at": mem.observed_at,
        }
        mem_data = MemoryData(
            key=mem.memory_id,
            content=mem.content,
            provenance=provenance,
            valid_from=mem.valid_from,
            valid_to=mem.valid_to,
            topic=mem.topic_id,
            importance=mem.importance,
            project=mem.project,
            embedding=mem.embedding if with_vectors else None,
        )
        d = dataclasses.asdict(mem_data)
        d["type"] = "memory"
        if not with_vectors:
            d.pop("embedding", None)
        records.append(d)

    # Strands.
    for source_id, target_id, link_type, _weight in strands:
        strand = StrandData(from_=source_id, to=target_id, strand_type=link_type)
        d = strand.to_dict()
        records.append(d)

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
    """Import memories from tantu-export/1 NDJSON bytes into the store.

    Merge semantics — never duplicates:
    - Topics: upsert (insert or update by topic_id).
    - Memories: insert with ON CONFLICT(idempotency_key) DO NOTHING.
      Duplicate keys are skipped (counted in ``memories_skipped``).
    - Strands: inserted (INSERT OR IGNORE equivalent via key collision).

    Model validation: when ``require_matching_model=True`` (default),
    the header's embedding info is compared against the active config
    preset.  A mismatch (model_id, dim, or window_tokens differing)
    raises :class:`ExchangeModelMismatchError`.  Set to ``False`` to skip
    validation (e.g. when planning re-embed separately).

    Args:
        data: NDJSON bytes in tantu-export/1 format.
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

    Raises:
        ExchangeFormatError: If NDJSON is malformed or header is invalid.
        ExchangeModelMismatchError: If model/dim/window mismatch and
            ``require_matching_model=True``.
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
    if header.get("format") != "tantu-export/1":
        raise ExchangeFormatError(
            f"Unsupported format: {header.get('format')!r} (expected 'tantu-export/1')"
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

    # Count totals before import (for return value).
    n_topics = len(topic_records)
    n_strands = len(strand_records)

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
        valid_from = rec.get("valid_from", "")
        valid_to = rec.get("valid_to")
        importance = rec.get("importance", 1.0)
        project = rec.get("project", "default")
        embedding_raw = rec.get("embedding")
        observed_at = (
            provenance.get("observed_at") if isinstance(provenance, dict) else None
        )
        source_uri = (
            provenance.get("source_uri") if isinstance(provenance, dict) else None
        )
        span = provenance.get("span") if isinstance(provenance, dict) else None

        # Zero vectors of the header dim with header model_id —
        # preserves dim consistency for any attached index and lets
        # 1.18's re-embed pass know exactly what model was used.
        if embedding_raw is not None:
            vector = embedding_raw
            model_id = header_model
        else:
            vector = [0.0] * header_dim
            model_id = header_model

        # Build Memory with required fields.
        memory = Memory(
            memory_id=key,
            project=project,
            topic_id=topic,
            content=content,
            embedding=vector,
            idempotency_key=key,
            embedding_model_id=model_id,
            importance=importance,
            valid_from=valid_from,
            valid_to=valid_to,
            source_uri=source_uri,
            span=span,
            observed_at=observed_at,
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

    return {
        "topics": n_topics,
        "memories": n_memories,
        "memories_skipped": n_memories_skipped,
        "strands": n_strands,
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
    """Run an async coroutine in a fresh event loop.

    Used by export/import to call async store methods (bulk readers,
    append, upsert) from the sync function body.

    Args:
        coro: Coroutine to execute.

    Returns:
        The coroutine's return value.

    Raises:
        RuntimeError: If no event loop is available.
    """
    import asyncio as _asyncio

    try:
        loop = _asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        # We're inside an async context — use create_task pattern.
        # This shouldn't happen in normal usage, but handle gracefully.
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor() as pool:
            future = pool.submit(_asyncio.run, coro)
            return future.result()
    return _asyncio.run(coro)
