"""tantu_cli.mcp — MCP server (fastmcp) for the tantu memory system.

Exposes four thin tools over tantu_core:

* ``tantu_status`` — memory store statistics (counts + path).
* ``tantu_recall`` — hybrid retrieval (vector + lexical → RRF fusion).
* ``tantu_save`` — ingest a single piece of content.
* ``tantu_fetch`` — retrieve full content by memory id.

All tools accept optional ``db`` (default "tantu.db"),
``provider`` (default "config", "fake" or "config"), and
``project`` (default varies by tool — see each tool's docstring) parameters.

Tool bodies are thin: argument handling + core calls + string formatting.
No math, SQL, or hashing in tool bodies.

Process-level store cache
-------------------------
A small LRU cache (max 8 entries) stores (store, vec_idx, lex_idx) tuples
keyed by ``(db_path, dim)`` to avoid rebuilding vector indexes on every
MCP tool call.  Cache entries are not closed after use — ``close()`` on
cached objects is a no-op to keep them reusable across calls in the
long-lived MCP server process.  The cache is process-local (fine for
pytest workers) and invalidated when ``cache_clear()`` is called.
"""

from __future__ import annotations

import asyncio
import threading
from datetime import UTC, datetime
from typing import Any

from fastmcp import FastMCP

from tantu_cli.cli import _build_provider, _build_store
from tantu_core.config import RetrievalConfig, get_settings
from tantu_core.fusion.rrf_fusion import RRFFusionPolicy
from tantu_core.lexical.fts5_index import FTS5Index
from tantu_core.search import LocalSearch
from tantu_core.storage.relational_store import (
    HistoryEntry,
    RelationalStore,
    SupersedesHistory,
)
from tantu_core.storer import Storer
from tantu_core.types import Provenance, Scope, VerbatimRecord
from tantu_core.vector.sqlite_vec_index import SqliteVecIndex

try:
    from tantu_core.vector.lancedb_index import LanceDBIndex
except ImportError:  # pragma: no cover
    LanceDBIndex = None  # type: ignore[assignment,misc]

# ---------------------------------------------------------------------------
# Process-level store cache (one dict + lock per-process)
# ---------------------------------------------------------------------------

# Max 8 store tuples keyed by (db_path, dim).  Cache entries stay open
# across tool calls so the long-lived MCP process avoids rebuilding
# vector indexes on every call.  close() on cached objects is a no-op.
_store_cache: dict[tuple[str, int], tuple[Any, Any, Any]] = {}
_store_cache_lock: threading.Lock = threading.Lock()
_STORE_CACHE_MAX = 8


def cache_clear() -> None:
    """Drain the store cache.  Call from a test's teardown only."""
    with _store_cache_lock:
        _store_cache.clear()


def _cache_build_store(
    db_path: str, dim: int
) -> tuple[RelationalStore, SqliteVecIndex | LanceDBIndex, FTS5Index]:
    """Return (store, vec_idx, lex_idx) with a small per-process cache.

    Keyed by ``(db_path, dim)``.  Cached tuples are kept open across
    calls so the MCP server avoids rebuilding vector indexes on every
    tool invocation.  Cache eviction is LRU-by-replacement (oldest
    entry discarded when cap is hit).  Close on cached objects is a
    no-op (``_cache_key`` marker set below).

    For use from synchronous contexts.  Callers running in an event
    loop should use ``_cache_build_store_async`` instead.
    """
    key: tuple[str, int] = (db_path, dim)
    with _store_cache_lock:
        cached = _store_cache.get(key)
        if cached is not None:
            # Mark objects as cached so callers skip close().
            for obj in cached:
                if obj is not None:
                    setattr(obj, "_cache_key", key)
            return cached

    # Cache miss — build fresh (called from thread, not event loop).
    return _build_store(db_path, dim)


async def _cache_build_store_async(
    db_path: str, dim: int
) -> tuple[RelationalStore, SqliteVecIndex | LanceDBIndex, FTS5Index]:
    """Async wrapper around ``_cache_build_store`` for use inside event loops."""
    key: tuple[str, int] = (db_path, dim)
    with _store_cache_lock:
        cached = _store_cache.get(key)
        if cached is not None:
            for obj in cached:
                if obj is not None:
                    setattr(obj, "_cache_key", key)
            return cached

    # Cache miss — run blocking I/O in a thread.
    store, vec_idx, lex_idx = await asyncio.to_thread(_build_store, db_path, dim)
    result: tuple[
        RelationalStore, SqliteVecIndex | LanceDBIndex, FTS5Index
    ] = (store, vec_idx, lex_idx)
    with _store_cache_lock:
        if len(_store_cache) >= _STORE_CACHE_MAX:
            _store_cache.pop(next(iter(_store_cache)), None)
        _store_cache[key] = result
        for obj in result:
            if obj is not None:
                setattr(obj, "_cache_key", key)
    return result

mcp = FastMCP(name="tantu")


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@mcp.tool()
async def tantu_status(
    db: str = "tantu.db",
) -> str:
    """Show memory store statistics.

    Prints row counts for memories/topics/strands, the database path,
    and the store type.
    """
    try:
        store = RelationalStore(db)
        try:
            counts = store.counts()
        finally:
            store.close()
        lines = [
            f"memories: {counts['memories']}",
            f"topics: {counts['topics']}",
            f"strands: {counts['strands']}",
            f"db: {db}",
            "store: RelationalStore",
        ]
        return "\n".join(lines)
    except Exception as exc:
        return f"error: {exc}"


@mcp.tool()
async def tantu_recall(
    query: str = "",
    db: str = "tantu.db",
    provider: str = "config",
    project: str = "",
    k: int | None = None,
    as_of: str | None = None,
    as_known_at: str | None = None,
) -> str:
    """Search the tantu memory store for relevant memories.

    Hybrid retrieval: vector + lexical (BM25) → RRF fusion → top-k hits.

    Args:
        query: Search query text.
        db: Path to the SQLite database file (default: "tantu.db").
        provider: Embedding provider — "config" (real ST) or "fake"
            (offline deterministic).
        project: Project scope for search filtering. Default ""
            (global/unscoped — searches all projects).
        k: Number of results to return (default from config).
        as_of: Event-time filter — keep memories whose event window
            (event_from/event_to) contains this ISO-8601 timestamp.
        as_known_at: Transaction-time filter — keep memories known at
            this ISO-8601 timestamp (created_at/expired_at).
    """
    try:
        if not query.strip():
            return "No query provided"
        provider_instance = _build_provider(provider)
        dim = await provider_instance.dim()
        store, vec_idx, lex_idx = await _cache_build_store_async(db, dim)
        try:
            fusion = RRFFusionPolicy()
            scope = Scope(project=project) if project else None
            search = LocalSearch(
                provider=provider_instance,
                store=store,
                fusion=fusion,
                embedder_id=await provider_instance.model_id(),
                scope=scope,
            )
            hits, explanation = await search.search(
                query, k=k, scope=scope, as_of=as_of, as_known_at=as_known_at
            )

            if not hits:
                return "No hits"

            lines = []
            for i, hit in enumerate(hits, start=1):
                lines.append(f"{i}. {hit.memory_id} score={hit.score:.4f}")
            if explanation.event_time_predicate:
                lines.append(
                    f"event_time_predicate: {explanation.event_time_predicate}"
                )
            if explanation.transaction_time_predicate:
                lines.append(
                    f"transaction_time_predicate: "
                    f"{explanation.transaction_time_predicate}"
                )
            return "\n".join(lines)
        finally:
            if vec_idx is not None and not getattr(vec_idx, "_cache_key", None):
                vec_idx.close()
            if lex_idx is not None and not getattr(lex_idx, "_cache_key", None):
                lex_idx.close()
            if not getattr(store, "_cache_key", None):
                store.close()
    except Exception as exc:
        return f"error: {exc}"


@mcp.tool()
async def tantu_save(
    content: str,
    source_uri: str | None = None,
    db: str = "tantu.db",
    provider: str = "config",
    project: str = "default",
) -> str:
    """Ingest a single piece of content into the tantu memory store.

    Wraps the content in a single VerbatimRecord (source_uri defaults
    to ``"mcp://save"``), chunks it, embeds it, and stores it.
    Returns all memory ids (newline-joined), one per chunk.

    Args:
        content: The text content to save.
        source_uri: Provenance URI (default ``"mcp://save"``).
        db: Path to the SQLite database file (default: "tantu.db").
        provider: Embedding provider — "config" (real ST) or "fake"
            (offline deterministic).
        project: Project scope (default: "default").

    Returns:
        Newline-joined memory ids, one per chunk produced by the
        chunker.  A single content block typically produces one chunk,
        yielding one memory id.
    """
    try:
        if not content.strip():
            return "error: empty content"

        source_uri = source_uri or "mcp://save"
        provider_instance = _build_provider(provider)
        dim = await provider_instance.dim()
        store, vec_idx, lex_idx = await _cache_build_store_async(db, dim)
        try:
            # Build a single VerbatimRecord from the content.
            # Memory id is deterministic; a single content block
            # produces one chunk → one memory id.
            record = VerbatimRecord(
                id="mcp:save:0",
                content=content,
                provenance=Provenance(
                    source_uri=source_uri, span=None, observed_at=None
                ),
                role="assistant",
            )
            records = [record]
            storer = Storer(
                records,
                store,
                provider_instance,
                project=project,
                vector_index=vec_idx,
            )
            ids = await storer.ingest()
            if not ids:
                return "error: no memory ids returned"
            return "\n".join(ids)
        finally:
            if vec_idx is not None and not getattr(vec_idx, "_cache_key", None):
                vec_idx.close()
            if lex_idx is not None and not getattr(lex_idx, "_cache_key", None):
                lex_idx.close()
            if not getattr(store, "_cache_key", None):
                store.close()
    except Exception as exc:
        return f"error: {exc}"


_CONTENT_TRUNCATED = "\n[content truncated, use fetch_max_chars to adjust]"
_HISTORY_SIZE_MARKER = "[history truncated: response character limit]"
_HISTORY_ENTRY_MARKER = "[history truncated: 128-entry limit]"


def _fetch_content(content: str, max_chars: int | None) -> str:
    if max_chars is not None and len(content) > max_chars:
        return content[:max_chars] + _CONTENT_TRUNCATED
    return content


def _format_history_entry(entry: HistoryEntry, max_chars: int | None) -> str:
    memory = entry.memory
    event_from = memory.event_from if memory.event_from is not None else "null"
    return "\n".join(
        (
            f"memory_id: {memory.memory_id}",
            f"link_type: {'self' if entry.strand_id is None else 'supersedes'}",
            f"direction: {entry.direction}",
            f"strand_id: {entry.strand_id if entry.strand_id is not None else 'null'}",
            f"event_from: {event_from}",
            f"event_to: {memory.event_to if memory.event_to is not None else 'null'}",
            f"created_at: {memory.created_at}",
            "content:",
            _fetch_content(memory.content, max_chars),
        )
    )


def _history_date_key(value: str | None) -> tuple[int, str]:
    if value is None:
        return 2, ""
    try:
        timestamp = datetime.fromisoformat(value)
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=UTC)
        return 0, timestamp.astimezone(UTC).isoformat()
    except ValueError, OverflowError:
        # Imported timestamps may be unparseable. Keep their order deterministic.
        return 1, value


def _format_history(history: SupersedesHistory, config: RetrievalConfig) -> str:
    markers = []
    if history.truncated:
        markers.append(_HISTORY_ENTRY_MARKER)
    if history.dangling_count:
        markers.append(f"[dangling supersedes links: {history.dangling_count}]")
    # Reserve space for the size marker even before deciding which blocks fit.
    marker_reserve = sum(len(marker) + 2 for marker in (*markers, _HISTORY_SIZE_MARKER))
    remaining = config.fetch_history_max_chars - marker_reserve

    anchor, *neighbors = history.entries
    anchor_block = _format_history_entry(anchor, config.fetch_max_chars)
    omitted = len(anchor_block) > remaining
    selected = [(anchor, anchor_block[:remaining])]
    remaining -= len(selected[0][1])

    for entry in neighbors:
        block = _format_history_entry(entry, config.fetch_max_chars)
        if len(block) + 2 <= remaining:
            selected.append((entry, block))
            remaining -= len(block) + 2
        else:
            omitted = True
    selected.sort(
        key=lambda pair: (
            _history_date_key(pair[0].memory.event_from),
            _history_date_key(pair[0].memory.created_at),
            pair[0].memory.memory_id,
        )
    )
    blocks = [block for _, block in selected]
    for strand_id, neighbor_id in history.dangling:
        marker = (
            f"[dangling supersedes link: strand_id={strand_id},"
            f" memory_id={neighbor_id}]"
        )
        if len(marker) + 2 <= remaining:
            blocks.append(marker)
            remaining -= len(marker) + 2
        else:
            omitted = True
    if omitted or history.dangling_count > len(history.dangling):
        markers.append(_HISTORY_SIZE_MARKER)
    return "\n\n".join([*blocks, *markers])


@mcp.tool()
async def tantu_fetch(
    memory_id: str,
    db: str = "tantu.db",
    history: bool = False,
) -> str:
    """Fetch full content for a single memory by id.

    Returns the verbatim content stored for *memory_id*.  If
    ``fetch_max_chars`` is set in settings and the content exceeds
    that limit, the output is truncated with a marker.

    Args:
        memory_id: The memory identifier to fetch.
        db: Path to the SQLite database file (default: "tantu.db").
        history: Include connected supersedes history in both directions.
            Entries are ordered by event time, with unknown dates last.
            The requested memory is always included. The response is bounded
            by 128 memories and the configured ``fetch_history_max_chars``.
    """
    store: RelationalStore | None = None
    try:
        store = RelationalStore(db)
        if history:
            result = await store.find_supersedes_history(memory_id)
            if result is None:
                return f"error: unknown memory id: {memory_id}"
            return _format_history(result, get_settings().retrieval)
        memory = await store.find_memory(memory_id)
        if memory is None:
            return f"error: unknown memory id: {memory_id}"
        return _fetch_content(memory.content, get_settings().retrieval.fetch_max_chars)
    except Exception as exc:
        return f"error: {exc}"
    finally:
        if store is not None:
            store.close()
