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
from typing import TYPE_CHECKING

from mem_core.config import get_settings
from mem_core.embedding.factory import build_embedding_provider
from mem_core.embedding.fake_provider import FakeEmbedder
from mem_core.lexical.fts5_index import FTS5Index
from mem_core.ports import EmbeddingProvider
from mem_core.storage.outbox_sqlite import SQLiteOutbox
from mem_core.storage.relational_store import RelationalStore
from mem_core.vector.factory import build_vector_index
from mem_core.vector.sqlite_vec_index import SqliteVecIndex

if TYPE_CHECKING:
    from mem_core.lexical.lancedb_lexical import LanceLexicalIndex

try:
    from mem_core.vector.lancedb_index import LanceDBIndex
except ImportError:  # pragma: no cover
    LanceDBIndex = None  # type: ignore[assignment,misc]

_LOG = logging.getLogger(__name__)


def build_store(
    db_path: str | Path,
    dim: int,
) -> tuple[
    RelationalStore,
    SqliteVecIndex | LanceDBIndex,
    FTS5Index | LanceLexicalIndex,
]:
    """Build a fully-wired RelationalStore with vector + lexical indexes.

    Creates the sync outbox first (a SQLite database of its own at
    ``<db_path>.outbox.db``, beside the store file) and injects it into
    the store.  If the outbox cannot be opened, the failure is logged
    and the store is built without one — the outbox never blocks a save
    (plan §3.1).  Then creates the store (applies migrations) and the
    indexes so that FTS5 triggers can reference tables that already
    exist.  After construction, the indexes are attached to the store
    so that ``search_vectors``/``search_lexical`` delegate correctly.

    The lexical adapter follows ``lexical_index.backend`` (plan
    2026-12-19, L3/L5; default restored 2026-12-20, plan §11): the
    shipped default ``"fts5"`` constructs the SQLite FTS5 adapter; the
    opt-in ``"lancedb"`` reuses the SAME Lance table the vector adapter
    opened (see :func:`_build_lexical_index`).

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
        lex_idx = _build_lexical_index(path_str, vec_idx)
    except Exception:
        vec_idx.close()
        store.close()
        raise
    store._vector_index = vec_idx
    store._lexical_index = lex_idx
    return store, vec_idx, lex_idx


def _build_lexical_index(
    path_str: str,
    vec_idx: SqliteVecIndex | LanceDBIndex,
) -> FTS5Index | LanceLexicalIndex:
    """Build the configured lexical adapter (plan 2026-12-19, L3/L5).

    ``lexical_index.backend`` selects the engine.  The shipped default
    ``"fts5"`` (plan §11) constructs ``FTS5Index(path_str)`` — exactly
    what :func:`build_store` built before the key existed (zero drift:
    same objects, same kwargs, same laziness).  The opt-in ``"lancedb"``
    (plan §5 L5) builds the native-FTS adapter over the SAME Lance table
    the vector adapter opened — one table holds both legs (plan §1.1) —
    reading the resolved index path and table name from the constructed
    vector adapter, and registers the FTS-index recreate hook so an
    overwrite republish rebuilds it (plan §3.4).

    Lance lexical requires Lance vector; the cross-check lives in
    :class:`~mem_core.config.Settings` (typed config error), so the
    vector adapter reaching this point with the lexical backend set to
    ``"lancedb"`` is always a LanceDBIndex.

    Raises:
        LexicalBackendUnavailableError: Lance lexical selected but the
            optional ``lancedb`` extra is missing (raised by the adapter).
    """
    if get_settings().lexical_index.backend != "lancedb":
        return FTS5Index(path_str)

    # Local imports keep the optional engine off the default import path
    # (same laziness pattern as the vector factory); the isinstance gives
    # mypy the narrowing against the real class.
    from mem_core.lexical.lancedb_lexical import LanceLexicalIndex
    from mem_core.vector.lancedb_index import LanceDBIndex

    if not isinstance(vec_idx, LanceDBIndex):  # pragma: no cover
        raise ValueError(
            "lexical_index.backend='lancedb' requires a LanceDB vector index"
        )
    lex_idx = LanceLexicalIndex(vec_idx.index_path, table_name=vec_idx.table_name)
    vec_idx.add_overwrite_hook(lex_idx.on_table_overwritten)
    return lex_idx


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
