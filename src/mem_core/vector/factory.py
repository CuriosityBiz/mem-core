"""Construct the configured vector index and recover it from canonical SQLite.

The factory is a synchronous startup operation. Async transports should run
it with ``asyncio.to_thread``.

Store x engine (plan 2026-12-21): the ``store`` axis decides WHERE the
stored vectors live.  Under the shipped default ``store="sqlite"`` the
vec0 ``memories_vec`` table IS the store of record — vectors are written
to it directly, search reads it, and NEITHER engine needs the ``lancedb``
extra: the all-sqlite cell runs with the extra completely absent.  Under
``store="lance"`` (single-copy embeddings, plan 2026-12-19 §10, L5b)
stored vectors live in the Lance table and BOTH engines require the
``lancedb`` extra — the ``lancedb`` engine searches the table directly,
and the ``sqlite_vec`` engine DERIVES its vec0 mirror from the same table
(plan §10.3).  Selecting a Lance path without the extra raises the
explicit :class:`~mem_core.vector.errors.VectorBackendUnavailableError`
(missing-dependency pattern, ``test_lancedb_recovery.py``).

The retired ``exact_scan`` backend (plan §10.3 decision): the exact-scan
cosine scorer read ``memories.embedding`` BLOBs, which no longer exist; its
"exact scan over the same vectors" guarantee only held against SQLite
copies.  It is retired — the vec0 table takes the exact-scan role, and
Lance flat search remains the bit-identity reference.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from mem_core.config import VectorIndexConfig, get_settings
from mem_core.ports import VectorStorage
from mem_core.vector.sqlite_vec_index import SqliteVecIndex

if TYPE_CHECKING:
    from mem_core.vector.lancedb_index import LanceDBIndex


def build_vector_index(
    db_path: str | Path,
    *,
    dim: int,
    config: VectorIndexConfig | None = None,
    synchronize: bool = True,
) -> SqliteVecIndex | LanceDBIndex:
    """Build a complete index from the selected startup configuration.

    ``synchronize=False`` is reserved for the re-embed maintenance path,
    which deliberately replaces stored embedding dimensions. Normal callers
    reconcile before use — under ``store="lance"`` the ``sqlite_vec``
    engine's vec0 mirror is derived from the shared Lance table, under
    ``store="sqlite"`` vec0 IS the store and reconciliation keeps it.
    Missing optional dependencies and recovery errors propagate
    explicitly on the Lance paths (plan §10.3); the all-sqlite default
    needs no extra.
    """
    selected = config if config is not None else get_settings().vector_index
    if selected.backend == "lancedb" and selected.store == "sqlite":
        # Defense in depth: the Settings validator rejects this combo
        # (plan 2026-12-21 §2.2 — cells G/H are designed and deferred);
        # a hand-built VectorIndexConfig bypasses pydantic, so the
        # factory refuses too instead of silently writing vectors to
        # Lance under a sqlite-store config.
        raise ValueError(
            "store='sqlite' with vector_index.backend='lancedb' is not "
            "supported yet; use store='lance'."
        )
    if selected.backend == "lancedb":
        # The optional engine and its heavy dependencies stay off the default
        # import path. Its module only imports LanceDB at construction time.
        from mem_core.vector.lancedb_index import LanceDBIndex
        from mem_core.vector.sqlite_vec_index import vec0_has_rows
        from mem_core.vector.vec0_storage import Vec0Storage

        # Copy-first on the Lance-engine cells (plan 2026-12-21 §3.4,
        # fix round): a database that ran the all-sqlite cell (or the
        # sqlite_vec engine) left its vectors in the vec0 mirror — feed
        # that mirror to the Lance side on first startup so an E→B/D
        # switch does not publish an EMPTY table (every stored vector
        # would lose recall until a model-calling re-embed).  The M3
        # reader + union machinery in LanceDBIndex._snapshot (the
        # ``vec0_db_path`` block: iter_vec0_vectors fills the ids the
        # table does not carry yet, never overwriting Lance rows) then
        # publishes them with no model call.  Standalone deployments (no
        # vec0 table or no rows) keep the no-source behavior.
        # The feed is the vec0 STORAGE object itself (plan 2026-12-22 §3):
        # probed with vec0_has_rows (the port's has_vectors), handed to
        # the engine, and closed by it.  No table is created on a
        # database that has none.
        vec0_source: VectorStorage | None = None
        if str(db_path) != ":memory:" and vec0_has_rows(db_path):
            vec0_source = Vec0Storage(db_path, dim=dim, create=False)
        return LanceDBIndex(
            db_path,
            dim=dim,
            lancedb_path=selected.lancedb_path or None,
            table_name=selected.lancedb_table,
            ann=selected.lancedb_ann,
            nprobes=selected.lancedb_nprobes,
            synchronize=synchronize,
            compact_fragments=selected.lancedb_compact_fragments,
            feed=vec0_source,
        )

    # Default engine.  Under store="lance" the vec0 mirror derives from
    # the shared Lance table, so this path builds the Lance side too —
    # and needs the extra (plan §10.3); SqliteVecIndex raises
    # VectorBackendUnavailableError from the composed LanceDBIndex when
    # it is missing.  Under store="sqlite" (the shipped default) vec0 IS
    # the store of record — no Lance side, no extra (plan 2026-12-21
    # §3.2).
    index = SqliteVecIndex(
        str(db_path),
        dim=dim,
        store=selected.store,
        lancedb_path=selected.lancedb_path or None,
        table_name=selected.lancedb_table,
        compact_fragments=selected.lancedb_compact_fragments,
    )
    try:
        if synchronize:
            index.synchronize()
    except Exception:
        index.close()
        raise
    return index
