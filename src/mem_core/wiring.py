"""Adapter wiring for the mem-core functional API.

Thin construction helpers shared by every transport (typer CLI,
external MCP servers, test harnesses).  No business logic: each
function builds a fully-wired core adapter and returns it.

The MCP server lives in its own repository (``loci``) and
calls into mem-core exclusively through this functional API.
"""

from __future__ import annotations

import logging
from pathlib import Path

from mem_core.config import get_settings
from mem_core.embedding.factory import build_embedding_provider
from mem_core.embedding.fake_provider import FakeEmbedder
from mem_core.lexical.fts5_index import FTS5Index
from mem_core.ports import EmbeddingProvider
from mem_core.storage.outbox_sqlite import SQLiteOutbox
from mem_core.storage.relational_store import RelationalStore
from mem_core.vector.factory import build_vector_index
from mem_core.vector.sqlite_vec_index import SqliteVecIndex

try:
    from mem_core.vector.lancedb_index import LanceDBIndex
except ImportError:  # pragma: no cover
    LanceDBIndex = None  # type: ignore[assignment,misc]

_LOG = logging.getLogger(__name__)


def build_store(
    db_path: str | Path,
    dim: int,
) -> tuple[RelationalStore, SqliteVecIndex | LanceDBIndex, FTS5Index]:
    """Build a fully-wired RelationalStore with vector + lexical indexes.

    Creates the sync outbox first (a SQLite database of its own at
    ``<db_path>.outbox.db``, beside the store file) and injects it into
    the store.  If the outbox cannot be opened, the failure is logged
    and the store is built without one — the outbox never blocks a save
    (plan §3.1).  Then creates the store (applies migrations) and the
    indexes so that FTS5 triggers can reference tables that already
    exist.  After construction, the indexes are attached to the store
    so that ``search_vectors``/``search_lexical`` delegate correctly.

    Args:
        db_path: Path to the SQLite database file.
        dim: Embedding dimension (must match the vector index).

    Returns:
        ``(store, vec_idx, lex_idx)`` — caller should close indexes.
    """
    path_str = str(db_path)
    outbox_path = f"{path_str}.outbox.db"
    outbox: SQLiteOutbox | None = None
    try:
        outbox = SQLiteOutbox(outbox_path)
    except Exception:
        # The outbox never blocks a save (plan §3.1): if its file cannot
        # be opened, log and continue without one.  Log the path only —
        # never memory content.
        _LOG.warning(
            "could not open sync outbox at %s; continuing without outbox",
            outbox_path,
        )
    store = RelationalStore(path_str, outbox=outbox)
    try:
        vec_idx = build_vector_index(path_str, dim=dim)
    except Exception:
        store.close()
        raise
    try:
        lex_idx = FTS5Index(path_str)
    except Exception:
        vec_idx.close()
        store.close()
        raise
    store._vector_index = vec_idx
    store._lexical_index = lex_idx
    return store, vec_idx, lex_idx


def build_provider(name: str) -> EmbeddingProvider:
    """Build the active embedding provider.

    Args:
        name: ``"config"`` → factory dispatch on active preset's
            ``engine`` field; ``"fake"`` → FakeEmbedder
            (deterministic, offline).

    Returns:
        An EmbeddingProvider instance.

    Raises:
        ValueError: If *name* is neither ``"config"`` nor ``"fake"``
            (validated here so every entrypoint — CLI, MCP or any
            other transport — gets the same check instead of silently
            mapping unknown names to the config engine).
    """
    if name not in ("config", "fake"):
        raise ValueError(f"Unknown provider: '{name}'. Use 'config' or 'fake'.")
    if name == "fake":
        return FakeEmbedder()
    settings = get_settings()
    return build_embedding_provider(settings.active)
