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
"""

from __future__ import annotations

from fastmcp import FastMCP

from tantu_cli.cli import _build_provider, _build_store
from tantu_core.config import get_settings
from tantu_core.fusion.rrf_fusion import RRFFusionPolicy
from tantu_core.search import LocalSearch
from tantu_core.storage.relational_store import RelationalStore
from tantu_core.storer import Storer
from tantu_core.types import Provenance, Scope, VerbatimRecord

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
        store, vec_idx, lex_idx = _build_store(db, dim)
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
            if vec_idx is not None:
                vec_idx.close()
            if lex_idx is not None:
                lex_idx.close()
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
        store, vec_idx, lex_idx = _build_store(db, dim)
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
            if vec_idx is not None:
                vec_idx.close()
            if lex_idx is not None:
                lex_idx.close()
            store.close()
    except Exception as exc:
        return f"error: {exc}"


@mcp.tool()
async def tantu_fetch(
    memory_id: str,
    db: str = "tantu.db",
) -> str:
    """Fetch full content for a single memory by id.

    Returns the verbatim content stored for *memory_id*.  If
    ``fetch_max_chars`` is set in settings and the content exceeds
    that limit, the output is truncated with a marker.

    Args:
        memory_id: The memory identifier to fetch.
        db: Path to the SQLite database file (default: "tantu.db").

    Returns:
        The verbatim content of the memory, or a truncation marker
        if ``fetch_max_chars`` is set and content exceeds the limit.
    """
    store: RelationalStore | None = None
    try:
        store = RelationalStore(db)
        memory = await store.find_memory(memory_id)
        if memory is None:
            return f"error: unknown memory id: {memory_id}"
        content = memory.content
        max_chars = get_settings().retrieval.fetch_max_chars
        if max_chars is not None and len(content) > max_chars:
            content = (
                content[:max_chars]
                + "\n[content truncated, use fetch_max_chars to adjust]"
            )
        return content
    except Exception as exc:
        return f"error: {exc}"
    finally:
        if store is not None:
            store.close()
