"""sqlite-vec VectorIndex adapter for mem_core.

Implements the :class:`~mem_core.ports.VectorIndex` port using
sqlite-vec's vec0 extension (0.1.9).

**Store x engine (plan 2026-12-21):** the ``store`` axis decides WHERE
stored vectors live; this adapter serves both stores from one class.

* ``store="sqlite"`` (the shipped default — the ALL-SQLITE cell, plan
  §M2): the vec0 ``memories_vec`` table IS the vector store of record.
  ``index_memory`` writes vec0 directly, ``search`` reads it, and the
  module loads and runs with the ``lancedb`` extra COMPLETELY ABSENT —
  no Lance side is composed.  ``synchronize`` has no derivation source
  (a no-op that keeps vec0), ``stored_dim`` / ``vector_ids`` read vec0,
  and ``rebuild_for_scope`` repopulates from the existing vec0 rows.
  The vec0 table also carries the dimension contract (the dim guard,
  plan §3.2).  ``:memory:`` databases always run in this mode —
  LanceDB requires a file-backed database, so cell E is the ``:memory:``
  branch of this adapter made file-backed (plan §6).
* ``store="lance"`` (single-copy embeddings, plan 2026-12-19 §10,
  segment L5b): the shared Lance table is the vector store of record
  and vec0 is a DERIVED MIRROR of it.  ``index_memory`` double-writes:
  the vector goes to the Lance table first (via the composed
  :class:`~mem_core.vector.lancedb_index.LanceDBIndex`, which owns the
  table lifecycle), then to vec0 — Lance staying complete is what makes
  the derivation lossless.  ``synchronize`` reconciles vec0 FROM the
  Lance table
  (:func:`~mem_core.vector.lancedb_index.iter_lance_vectors`) whenever
  the two differ; ``stored_dim`` / ``vector_ids`` delegate to the Lance
  side.  This path composes a :class:`LanceDBIndex` and requires the
  ``lancedb`` extra (explicit
  :class:`~mem_core.vector.errors.VectorBackendUnavailableError` when
  missing).  The Lance modules are imported LAZILY (the ``wiring.py``
  pattern) so THIS module loads without the extra — a source-scan test
  pins the absence of module-level Lance imports.

The vec0 virtual table mirrors the ``memories`` table's ``memory_id``
column as a ``TEXT PRIMARY KEY`` column.  The ``embedding`` column
holds float32 BLOBs serialized via :func:`sqlite_vec.serialize_float32`.

**Text PK verified from installed source:** vec0 0.1.9 enforces
``TEXT`` columns as primary keys — confirmed at runtime by declaring
``memory_id TEXT PRIMARY KEY`` in the vec0 table definition, which
generates a UNIQUE constraint that ``INSERT OR REPLACE`` (with
IntegrityError fallback to DELETE+INSERT) handles correctly.

**Scope columns:** ``project TEXT`` and ``topic_id TEXT`` are stored
in the vec0 virtual table so that scope filters are applied *inside*
vec0's KNN match — before the ``k`` limit — ensuring scoped results
are not starved by unrelated-project embeddings that happen to be
nearer to the query vector.

Score convention: ``1.0 - distance`` (vec0 returns L2 distance).
Since stored embeddings are L2-normalized, ``1 - ‖a-b‖²`` is
monotonically related to cosine similarity, yielding identical
rankings to the Lance flat scan over the same vectors.

**Scope pushdown (1.26+):** ``project TEXT`` and ``topic_id TEXT``
columns are stored in vec0 so scope filters are applied *before*
the k limit.  When these columns are absent (pre-1.26 tables), a JOIN
through ``memories`` provides backward-compatible scope filtering.

Usage
-----
>>> import asyncio
>>> from mem_core.vector.sqlite_vec_index import SqliteVecIndex
>>> index = SqliteVecIndex(":memory:", dim=384)
>>> try:
...     await index.index_memory("mem-1", [0.1] * 384)
...     hits = await index.search([0.1] * 384, k=10)
... finally:
...     index.close()
"""

from __future__ import annotations

import asyncio
import re
import sqlite3
import struct
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import sqlite_vec  # type: ignore[import-untyped]

from mem_core.ports import VectorIndex
from mem_core.types import Hit, Scope
from mem_core.vector.errors import VectorIndexError

if TYPE_CHECKING:
    # Lazy at runtime (the wiring.py pattern): the Lance side is imported
    # inside the store="lance" code paths only, so this module — and the
    # all-sqlite default — loads with the lancedb extra completely absent.
    from mem_core.vector.lancedb_index import LanceDBIndex


# ---------------------------------------------------------------------------
# Helper: load vec0 extension
# ---------------------------------------------------------------------------


def _load_vec0(conn: sqlite3.Connection) -> None:
    """Load the sqlite-vec extension into *conn*.

    Enables load_extension temporarily, loads vec0, then disables to
    prevent arbitrary extension loading.

    Args:
        conn: SQLite connection.
    """
    conn.enable_load_extension(True)
    try:
        conn.load_extension(sqlite_vec.loadable_path())
    finally:
        conn.enable_load_extension(False)


def _parse_vec0_dim(schema_sql: str) -> int | None:
    """Extract the declared ``float[dim]`` width from a vec0 schema."""
    match = re.search(r"float\s*\[\s*(\d+)\s*\]", schema_sql, re.IGNORECASE)
    return int(match.group(1)) if match else None


# ---------------------------------------------------------------------------
# Concrete adapter
# ---------------------------------------------------------------------------


class SqliteVecIndex(VectorIndex):
    """sqlite-vec vec0 adapter — store-aware vector index.

    Uses vec0 for KNN similarity search. Scores are ``1.0 - distance``,
    matching cosine similarity rankings for normalized vectors.

    Store x engine (plan 2026-12-21): ``store="sqlite"`` (the shipped
    default) makes the vec0 table the store of record — no Lance side is
    composed and the ``lancedb`` extra is not needed.  ``store="lance"``
    (single-copy embeddings, plan 2026-12-19 §10, L5b) composes a
    :class:`LanceDBIndex` over the shared Lance table: ``index_memory``
    double-writes (Lance first, then vec0) and ``synchronize``
    reconciles vec0 from the Lance table.  ``:memory:`` databases always
    run vec0-only as the store of record (LanceDB requires a
    file-backed database).

    The constructor opens its own connection (not shared with
    :class:`~mem_core.storage.relational_store.RelationalStore`);
    it points to the same database file and shares the vec0 virtual
    table with whatever wrote it.

    Args:
        db_path: Database file path. ``None`` or ``":memory:"`` for
            ephemeral in-memory databases (vec0-only store of record).
        dim: Embedding dimension (must match the vec0 table declaration
            and the store's schema).
        store: Vector store of record — ``"lance"`` composes the Lance
            side on file-backed databases (extra required, plan
            2026-12-19 §10.3); ``"sqlite"`` keeps vec0 as the store
            (no extra needed, plan 2026-12-21 §3.2).  ``:memory:``
            forces the ``"sqlite"`` behavior regardless.  The factory
            always passes the configured value; the constructor default
            preserves the direct-construction semantics of the
            file-backed Lance-mirror path.
        lancedb_path: LanceDB directory; default derives
            ``db_path + '.lancedb'`` (same resolution as the factory).
        table_name: Shared Lance table name (factory config).

    Usage:
        >>> idx = SqliteVecIndex("mem-core.db", dim=384)
        >>> await idx.index_memory("mem-1", [0.1] * 384)
        >>> hits = await idx.search(query, k=10)
        >>> idx.close()
    """

    _conn: sqlite3.Connection
    _dim: int
    _store: Literal["lance", "sqlite"]
    _lance: LanceDBIndex | None

    def __init__(
        self,
        db_path: str | None = None,
        *,
        dim: int = 384,
        store: Literal["lance", "sqlite"] = "lance",
        lancedb_path: str | None = None,
        table_name: str = "memories",
        # Matches lancedb_index.DEFAULT_COMPACT_FRAGMENTS — inlined
        # because that constant lives behind the lazy Lance import (this
        # module must load without the lancedb extra).
        compact_fragments: int = 100,
    ) -> None:
        """Create a vec0 index backed by *db_path*.

        Opens a fresh SQLite connection with WAL mode, busy timeout,
        FK enforcement, and the vec0 extension loaded.  Under
        ``store="lance"`` on a file-backed database the composed Lance
        side is built too — which raises
        :class:`~mem_core.vector.errors.VectorBackendUnavailableError`
        when the ``lancedb`` extra is missing (single-copy embeddings,
        plan 2026-12-19 §10.3).  Under ``store="sqlite"`` (and for any
        ``:memory:`` path) no Lance side exists and no extra is needed.

        Args:
            db_path: Database file path, or ``None`` for in-memory.
            dim: Embedding dimension for the vec0 table.
            store: Vector store of record (``"lance"`` | ``"sqlite"``).
            lancedb_path: LanceDB directory override (store="lance" only).
            table_name: Shared Lance table name (store="lance" only).
        """
        path_str: str | None = str(db_path) if db_path is not None else None
        self._conn = sqlite3.connect(path_str or ":memory:", check_same_thread=False)
        self._conn.execute("PRAGMA busy_timeout = 5000")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA foreign_keys = ON")
        _load_vec0(self._conn)
        self._dim = dim
        # LanceDB requires a file-backed database: an in-memory adapter
        # always runs with vec0 as the store of record, whatever the
        # caller asked for (plan 2026-12-21 §3.2 — cell E is the
        # :memory: branch made file-backed).
        file_backed = path_str is not None and path_str not in ("", ":memory:")
        self._store: Literal["lance", "sqlite"] = (
            "lance" if file_backed and store == "lance" else "sqlite"
        )
        self._ensure_schema()
        self._scope_cols_available = self._check_scope_columns()
        self._last_data_version = int(
            self._conn.execute("PRAGMA data_version").fetchone()[0]
        )
        # Lance side: store="lance" on a file-backed path only.  The
        # import is lazy (the wiring.py pattern) so the all-sqlite cell
        # runs with the lancedb extra completely absent.  Under
        # store="lance" the composed side is the vector store of record
        # (plan 2026-12-19 §10.3); synchronize=False here — this
        # adapter's synchronize() orchestrates the Lance reconcile +
        # vec0 derivation as one sequence (and the factory calls it).
        self._lance: LanceDBIndex | None = None
        if self._store == "lance":
            from mem_core.vector.lancedb_index import LanceDBIndex

            # store="lance" implies a file-backed path: the constructor
            # forces the sqlite store for :memory:/absent paths above.
            assert path_str is not None
            self._lance = LanceDBIndex(
                path_str,
                dim=dim,
                lancedb_path=lancedb_path,
                table_name=table_name,
                # The vec0 → Lance publish source (plan 2026-12-21
                # §3.3/§3.4): rows the Lance table does not carry yet
                # are published from vec0 on switch — copy-first; a
                # config switch never deletes a vector (the first
                # startup after a sqlite → lance switch, an ingest taken
                # on the vec0 store, and lost-table recovery all carry
                # the stored vectors; re-embed only for dim changes).
                vec0_db_path=path_str,
                synchronize=False,
                compact_fragments=compact_fragments,
            )
        self._db_path = path_str or ":memory:"
        self._lancedb_path = lancedb_path
        self._table_name = table_name

    def _vec0_declared_dim(self) -> int | None:
        """Return the vec0 table's declared ``float[dim]`` width, or None.

        The declared width IS the dim record of the vec0 table — the
        analog of the Lance table schema under ``store="lance"``.
        """
        row = self._conn.execute(
            "SELECT sql FROM sqlite_master WHERE name = 'memories_vec'"
        ).fetchone()
        if row is None or not row[0]:
            return None
        return _parse_vec0_dim(row[0])

    def _reconcile_vec0_dim(self) -> None:
        """Enforce the dim contract when vec0 IS the store of record.

        Under ``store="sqlite"`` the vec0 table carries the dimension
        record (plan 2026-12-21 §3.2 dim guard): an EMPTY table whose
        declared width differs adopts the requested width (drop +
        recreate — rolling back an empty store), while a POPULATED
        mismatch refuses with the same "dimensions differ" contract as
        :class:`LanceDBIndex` — a mixed-width table must never become
        successful recall.  Runs at ``synchronize`` (the no-source
        branch), mirroring where the Lance side checks its schema: the
        re-embed maintenance path builds with ``synchronize=False`` and
        changes the width via ``recreate_for_dim`` on purpose.
        """
        declared = self._vec0_declared_dim()
        if declared is None or declared == self._dim:
            return
        count = self._conn.execute("SELECT COUNT(*) FROM memories_vec").fetchone()[0]
        if count:
            raise VectorIndexError(
                f"memories_vec dimensions differ: the store carries "
                f"{declared}-dim vectors; opening with dim={self._dim} "
                "would mix widths — under store='sqlite' vec0 is the "
                "store of record; re-embed to change the width"
            )
        self._conn.execute("DROP TABLE memories_vec")
        self._ensure_schema()
        self._scope_cols_available = True  # newly created table always has scope cols

    def _check_scope_columns(self) -> bool:
        """Check whether vec0 table has scope columns (project, topic_id).

        Returns True if both columns exist, enabling scope pushdown into
        vec0's MATCH (scope filters applied before k limit).  Returns
        False for old-style vec0 tables without these columns.

        Returns:
            True if scope columns are available in the vec0 table.
        """
        cols = [
            row[1]
            for row in self._conn.execute("PRAGMA table_info(memories_vec)").fetchall()
        ]
        return "project" in cols and "topic_id" in cols

    def _ensure_schema(self) -> None:
        """Create the vec0 virtual table if it doesn't exist.

        Uses ``CREATE VIRTUAL TABLE IF NOT EXISTS`` so repeated calls
        are harmless (idempotent).

        The vec0 table declares:

        * ``memory_id TEXT PRIMARY KEY`` — mirrors the memories table's
          primary key, enforcing UNIQUE via the TEXT PK constraint.
        * ``embedding float[{dim}]`` — serialized embedding vector.
        * ``project TEXT`` — project scope (pushed into vec0 so scope
          filters apply before the k limit).
        * ``topic_id TEXT`` — topic FK (also pushed into vec0).
        """
        self._conn.execute(
            f"""\
            CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec
            USING vec0 (
                memory_id   TEXT PRIMARY KEY,
                embedding   float[{self._dim}],
                project     TEXT,
                topic_id    TEXT
            )
            """
        )

    def close(self) -> None:
        """Close the underlying SQLite connection and the Lance side."""
        if self._lance is not None:
            self._lance.close()
            self._lance = None
        self._conn.close()

    @property
    def index_path(self) -> str:
        """The composed Lance side's index directory (cell C's table source).

        ``store="lance"`` composes the Lance side at construction, and the
        Lance lexical adapter (cell C: Lance FTS over the ``sqlite_vec``
        engine) reads the resolved path and table name from here — the
        same surface
        :class:`~mem_core.vector.lancedb_index.LanceDBIndex` exposes
        (plan 2026-12-21 §M4).  ``store="sqlite"`` keeps no Lance table:
        the config matrix rejects Lance lexical there at load, and this
        property is the defense-in-depth refusal.
        """
        self._require_lance_side()
        assert self._lance is not None  # mypy narrowing; guarded above
        return self._lance.index_path

    @property
    def table_name(self) -> str:
        """The composed Lance side's table name (cell C's table source)."""
        self._require_lance_side()
        assert self._lance is not None  # mypy narrowing; guarded above
        return self._lance.table_name

    def add_overwrite_hook(self, hook: Callable[[Any], None]) -> None:
        """Register a hook on the composed Lance side's overwrite hooks.

        Cell C registers the Lance lexical adapter's FTS-index recreate
        hook here (plan 2026-12-21 §3.4/§M4); the hook fires when the
        composed Lance side overwrites the table.
        """
        self._require_lance_side()
        assert self._lance is not None  # mypy narrowing; guarded above
        self._lance.add_overwrite_hook(hook)

    def _require_lance_side(self) -> None:
        """Typed refusal for cells that keep no Lance table.

        Reachable only from hand-built configs that bypass the pydantic
        matrix validator: the factory refuses ``store='sqlite'`` with the
        Lance engine at build, and config load refuses Lance lexical
        against ``store='sqlite'`` at load.
        """
        if self._lance is None:
            raise VectorIndexError(
                "a Lance table is required — under store='sqlite' the "
                "sqlite_vec engine keeps none; select store='lance' or "
                "the fts5 lexical backend (plan 2026-12-21 §1.3)"
            )

    def synchronize(self) -> None:
        """Reconcile the vec0 table with the store of record.

        Store x engine (plan 2026-12-21 §3.2):

        * ``store="lance"`` — single-copy embeddings (plan 2026-12-19
          §10.3): the Lance table is the vector store of record, so vec0
          is reconciled FROM it — never from SQLite (which holds no
          embedding BLOBs since L5b).  A corrupt or empty vec0 is
          reconciled back from Lance; rows Lance does not carry are
          dropped from vec0 (the mirror follows the source of record).
          Sequence: (1) the composed Lance adapter reconciles its table
          against canonical SQLite content (its own transaction); (2)
          the Lance rows are read once; (3) under one BEGIN IMMEDIATE
          the vec0 table is compared and atomically replaced when it
          differs.  Steps 1-2 run OUTSIDE this adapter's write
          transaction — the Lance side holds its own connection/
          transaction on the same database file, and nesting them would
          deadlock.
        * ``store="sqlite"`` — vec0 IS the store of record: the
          reconciliation keeps the vec0 table, refreshes the staleness
          marker, and migrates any Lance-only rows home — a database
          that ran a Lance-engine cell (or ``store="lance"``) left
          vectors ONLY in the Lance table; the switch back copies them
          into vec0 before serving, copy-first, so a switch never loses
          vectors in EITHER direction (plan 2026-12-21 §3.4, fix round;
          the inverse of the ``iter_vec0_vectors`` feed above).  Existing
          vec0 rows are never overwritten or dropped — the store of
          record wins.  (``:memory:`` databases always run in this cell
          and skip the migration — LanceDB requires a file-backed
          database.)

        This startup operation also makes switching back from another
        vector engine safe after re-embedding.
        """
        if self._store != "lance":
            # vec0 is the store of record (store="sqlite", or :memory:
            # standalone) — no vector source to derive from, but the
            # vec0 table carries the dim contract (plan 2026-12-21
            # §3.2 dim guard): reconcile the declared width exactly
            # where the Lance side reconciles its schema — at
            # synchronize, NOT at open (the re-embed maintenance path
            # builds with synchronize=False and then calls
            # recreate_for_dim to change the width on purpose).
            self._reconcile_vec0_dim()
            # Copy-first home for Lance-only rows (plan 2026-12-21
            # §3.4, fix round): a database that ran a Lance-engine cell
            # left vectors ONLY in the Lance table; the switch back to
            # the all-sqlite store migrates them home before serving, so
            # a switch never loses vectors in EITHER direction.
            self._copy_lance_rows_home()
            self._last_data_version = int(
                self._conn.execute("PRAGMA data_version").fetchone()[0]
            )
            return

        # Lazy Lance imports keep this module loadable — and the
        # all-sqlite cell runnable — with the lancedb extra absent.
        from mem_core.vector.lancedb_index import iter_lance_vectors

        # store="lance" composes the Lance side in the constructor.
        assert self._lance is not None
        # (1) Lance reconcile (own guard/transaction — must NOT nest
        #     inside the vec0 write transaction below).
        self._lance._synchronize()
        # (2) Read the derivation source once.
        _dim, lance_rows = iter_lance_vectors(
            self._db_path,
            lancedb_path=self._lancedb_path,
            table_name=self._table_name,
        )
        # Stored vectors are unit-length by convention; the mirror stores
        # the same float32 bytes the Lance side carries.
        expected = [
            (memory_id, sqlite_vec.serialize_float32(vector), project, topic_id)
            for memory_id, project, topic_id, vector in lance_rows
        ]
        # Lance row order is insertion/fragment order, NOT lexical; the
        # vec0 comparison below fetches ORDER BY memory_id.  Sort both
        # sides by memory_id (unique TEXT PK — a total order) so a row
        # that landed out of lexicographic order (merge_insert fast path)
        # does not make the lists compare unequal forever and fire a full
        # rebuild on every start.
        expected.sort(key=lambda row: row[0])

        self._conn.execute("BEGIN IMMEDIATE")
        try:
            current_data_version = int(
                self._conn.execute("PRAGMA data_version").fetchone()[0]
            )
            indexed = (
                self._conn.execute(
                    "SELECT memory_id, embedding, project, topic_id "
                    "FROM memories_vec ORDER BY memory_id"
                ).fetchall()
                if self._scope_cols_available
                else None
            )
            same_dim = self._vec0_declared_dim() == self._dim
            if indexed != expected or not same_dim:
                self._conn.execute("DROP TABLE memories_vec")
                self._ensure_schema()
                self._conn.executemany(
                    "INSERT INTO memories_vec "
                    "(memory_id, embedding, project, topic_id) VALUES (?, ?, ?, ?)",
                    expected,
                )
                self._scope_cols_available = True
            # Update the staleness marker after a successful reconcile.
            self._last_data_version = current_data_version
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    def _copy_lance_rows_home(self) -> None:
        """Migrate Lance-only rows into vec0 on ``store="sqlite"`` startup.

        Rows ingested under a Lance-engine cell (or ``store="lance"``)
        live ONLY in the Lance table; under ``store="sqlite"`` vec0 IS
        the store of record, so the switch back must copy them home
        before serving — copy-first, so a store switch never loses
        vectors in EITHER direction (plan 2026-12-21 §3.4, fix round).
        This is the inverse of the M3 vec0 feed: the same reader pair
        (``iter_lance_vectors`` here, ``iter_vec0_vectors`` on the
        Lance side) mirrored in the homegoing direction.

        Discipline (the M3 union-fill rules, mirrored): vec0 rows are
        never overwritten or dropped — the store of record wins; only
        ids missing from vec0 are inserted, under ONE BEGIN IMMEDIATE
        with rollback on failure (the M2 rebuild pattern).  A width
        mismatch refuses typed — the re-embed contract, exactly like
        the M3 feed.  Standalone all-sqlite databases (no Lance table)
        are a cheap no-op: the derived Lance directory is checked
        before the reader runs, so the optional engine is never
        imported or touched.
        """
        if self._db_path == ":memory:":
            # LanceDB requires a file-backed database; :memory: never
            # carries a Lance table (and the reader would resolve the
            # literal path against the cwd).
            return
        source = Path(self._db_path).expanduser().resolve()
        index_path = (
            str(self._lancedb_path) if self._lancedb_path else f"{source}.lancedb"
        )
        if not Path(index_path).expanduser().exists():
            # No Lance table for this db — the standalone all-sqlite
            # case; nothing to migrate home.
            return

        # Lazy import — the all-sqlite default must not import Lance
        # (and the directory guard above keeps the import off the
        # standalone path entirely).
        from mem_core.vector.lancedb_index import iter_lance_vectors

        lance_dim, lance_rows = iter_lance_vectors(
            self._db_path,
            lancedb_path=self._lancedb_path,
            table_name=self._table_name,
        )
        if not lance_rows:
            return
        if lance_dim != self._dim:
            raise VectorIndexError(
                f"the Lance table carries {lance_dim}-dim vectors but the "
                f"vec0 store is declared {self._dim}-dim; the lance->sqlite "
                "store switch cannot copy mismatched widths — complete "
                "mem-core re-embed first (plan 2026-12-21 §3.4)."
            )

        self._conn.execute("BEGIN IMMEDIATE")
        try:
            # Ids vec0 already carries — the store of record wins; only
            # missing ids are copied (setdefault discipline, the M3
            # union-fill rule).
            have = {
                row[0]
                for row in self._conn.execute("SELECT memory_id FROM memories_vec")
            }
            missing = [
                (memory_id, sqlite_vec.serialize_float32(vector), project, topic_id)
                for memory_id, project, topic_id, vector in lance_rows
                if memory_id not in have
            ]
            if missing:
                if self._scope_cols_available:
                    # INSERT OR IGNORE — never overwrite a vec0 row the
                    # store of record already carries.
                    self._conn.executemany(
                        "INSERT OR IGNORE INTO memories_vec "
                        "(memory_id, embedding, project, topic_id) "
                        "VALUES (?, ?, ?, ?)",
                        missing,
                    )
                else:
                    self._conn.executemany(
                        "INSERT OR IGNORE INTO memories_vec "
                        "(memory_id, embedding) VALUES (?, ?)",
                        [(mid, blob) for mid, blob, *_rest in missing],
                    )
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    # -- Port: search -----------------------------------------------------

    async def search(
        self,
        query_embedding: list[float],
        *,
        k: int = 10,
        scope: Scope | None = None,
    ) -> list[Hit]:
        """KNN search via vec0 MATCH (runs off the event loop).

        The sync vec0 KNN scan is executed via :func:`asyncio.to_thread`
        (same pattern as :class:`RelationalStore`), so the query never
        blocks the event loop.

        Scope columns (``project``, ``topic_id``) are stored directly in
        the vec0 virtual table so that scope filters are pushed into
        vec0's MATCH — applied *before* the ``k`` limit — ensuring scoped
        results are not starved by unrelated-project embeddings that
        happen to be nearer to the query vector.

        Args:
            query_embedding: Dense query vector (will be normalized).
            k: Maximum number of results.
            scope: Optional project/topic scoping.

        Returns:
            Ranked hits (highest score first, 1-indexed).
        """
        return await asyncio.to_thread(self._search, query_embedding, k, scope)

    def _search(
        self,
        query_embedding: list[float],
        k: int,
        scope: Scope | None,
    ) -> list[Hit]:
        """Sync KNN search implementation (called via ``to_thread``)."""
        from mem_core.storage.relational_store import (
            normalize_embedding,
        )

        query_blob = sqlite_vec.serialize_float32(normalize_embedding(query_embedding))

        scope_project = scope.project if scope else None
        scope_topic = scope.topic if scope else None
        has_scope = self._scope_cols_available  # cached from _check_scope_columns

        if has_scope:
            # Scope columns stored in vec0 — filter inside MATCH.
            scope_clauses: list[str] = []
            scope_params: list[str] = []
            if scope_project is not None:
                scope_clauses.append("mv.project = ?")
                scope_params.append(scope_project)
            if scope_topic is not None:
                scope_clauses.append("mv.topic_id = ?")
                scope_params.append(scope_topic)
            scope_filter = (
                (" AND " + " AND ".join(scope_clauses)) if scope_clauses else ""
            )
            params: list[Any] = [query_blob, k, *scope_params]

            rows = self._conn.execute(
                f"""\
                SELECT mv.memory_id, 1.0 - mv.distance AS score
                FROM memories_vec mv
                WHERE mv.embedding MATCH ?
                  AND mv.k = ?{scope_filter}
                ORDER BY mv.distance ASC
                """,
                params,
            ).fetchall()
        elif scope_project is not None or scope_topic is not None:
            # Old-style vec0 without scope columns — fall back to JOIN
            # through memories table for scope filtering.
            scope_clauses2: list[str] = []
            scope_params2: list[str] = []
            if scope_project is not None:
                scope_clauses2.append("m.project = ?")
                scope_params2.append(scope_project)
            if scope_topic is not None:
                scope_clauses2.append("m.topic_id = ?")
                scope_params2.append(scope_topic)
            scope_filter = " AND " + " AND ".join(scope_clauses2)

            rows = self._conn.execute(
                """\
                SELECT mv.memory_id, 1.0 - mv.distance AS score
                FROM memories_vec mv
                JOIN memories m ON m.memory_id = mv.memory_id
                WHERE mv.embedding MATCH ?
                  AND mv.k = ?
                  """
                + scope_filter,
                (query_blob, k, *tuple(scope_params2)),
            ).fetchall()
        else:
            # Unscoped — no scope filter needed.
            rows = self._conn.execute(
                """\
                SELECT mv.memory_id, 1.0 - mv.distance AS score
                FROM memories_vec mv
                WHERE mv.embedding MATCH ?
                  AND mv.k = ?
                ORDER BY mv.distance ASC
                """,
                (query_blob, k),
            ).fetchall()

        return [
            Hit(memory_id=str(row[0]), score=float(row[1]), rank=i + 1)
            for i, row in enumerate(rows)
        ]

    # -- Concrete: index_memory ------------------------------------------

    async def index_memory(
        self,
        memory_id: str,
        embedding: list[float],
        *,
        project: str | None = None,
        topic_id: str | None = None,
    ) -> None:
        """Index a single memory's embedding (store first, then vec0).

        The sync work runs via :func:`asyncio.to_thread` (same
        pattern as :class:`RelationalStore` write methods), so indexing
        never blocks the event loop.

        Store x engine (plan 2026-12-21 §3.2): under ``store="lance"``
        (single-copy embeddings, plan 2026-12-19 §10.3) on a file-backed
        database the vector is written to the shared Lance table FIRST
        (the vector store of record — :meth:`LanceDBIndex.index_memory`
        validates, normalizes, and merge-inserts it), then mirrored
        into vec0.  Lance-first ordering keeps the derivation
        lossless: a crash between the two writes leaves vec0 behind,
        and the next ``synchronize`` heals it from Lance.  Under
        ``store="sqlite"`` — and in ``:memory:`` mode — vec0 IS the
        store of record and the write below is the canonical write.

        Normalizes the embedding and serializes it to a float32 BLOB
        before inserting. Uses ``INSERT OR REPLACE`` on the declared
        ``TEXT PRIMARY KEY``; on vec0's ``OperationalError`` fallback
        does DELETE+INSERT for true idempotent replacement.

        The ``project`` and ``topic_id`` columns are populated so that
        scope filters can be applied inside vec0's KNN match.

        Args:
            memory_id: The memory's identifier (matches memories.memory_id).
            embedding: Dense vector to index.
            project: Project scope (pushed into vec0 for scoped search).
            topic_id: Topic FK (pushed into vec0 for scoped search).
        """
        await asyncio.to_thread(
            self._index_memory, memory_id, embedding, project, topic_id
        )

    def _index_memory(
        self,
        memory_id: str,
        embedding: list[float],
        project: str | None,
        topic_id: str | None,
    ) -> None:
        """Sync index_memory implementation (called via ``to_thread``)."""
        from mem_core.storage.relational_store import (
            normalize_embedding,
        )

        # Store check, not `self._lance is None` (plan 2026-12-21 §5):
        # the STORE decides authority.  Lance first under store="lance":
        # the vector store of record must stay complete, or the vec0
        # derivation (synchronize) would drop this row.  Under
        # store="sqlite" vec0 IS the store of record — the write below
        # is the canonical write, nothing precedes it.
        if self._store == "lance":
            # store="lance" composes the Lance side in the constructor.
            assert self._lance is not None
            self._lance._index_memory(memory_id, embedding)

        normalized = normalize_embedding(embedding)
        blob = sqlite_vec.serialize_float32(normalized)
        has_scope = self._scope_cols_available  # cached from _check_scope_columns

        if has_scope:
            # New vec0 with scope columns — 4-column INSERT.
            # When project/topic_id are not provided, look them up from
            # the memories table so scope pushdown filters work correctly
            # even when index_memory was called without scope params.
            proj_val = project
            topic_val = topic_id
            if proj_val is None or topic_val is None:
                try:
                    row = self._conn.execute(
                        "SELECT project, topic_id FROM memories WHERE memory_id = ?",
                        (memory_id,),
                    ).fetchone()
                    if row:
                        proj_val = row[0] if proj_val is None else proj_val
                        topic_val = row[1] if topic_val is None else topic_val
                except sqlite3.OperationalError:
                    # memories table not available (standalone vec0) —
                    # fall through with original values.
                    pass
                # else: memory not in memories table yet — fall through

            # Empty string for None to satisfy vec0 TEXT column constraints.
            proj_val = proj_val or ""
            topic_val = topic_val or ""
            try:
                self._conn.execute(
                    """\
                    INSERT OR REPLACE INTO memories_vec
                        (memory_id, embedding, project, topic_id)
                    VALUES (?, ?, ?, ?)
                    """,
                    (memory_id, blob, proj_val, topic_val),
                )
            except sqlite3.OperationalError:
                # vec0's INSERT OR REPLACE does not suppress UNIQUE violations
                # on TEXT PRIMARY KEY; fall back to explicit DELETE+INSERT.
                self._conn.execute(
                    "DELETE FROM memories_vec WHERE memory_id = ?",
                    (memory_id,),
                )
                self._conn.execute(
                    """\
                    INSERT INTO memories_vec (memory_id, embedding, project, topic_id)
                    VALUES (?, ?, ?, ?)
                    """,
                    (memory_id, blob, proj_val, topic_val),
                )
        else:
            # Old-style vec0 without scope columns — 2-column INSERT.
            try:
                self._conn.execute(
                    """\
                    INSERT OR REPLACE INTO memories_vec (memory_id, embedding)
                    VALUES (?, ?)
                    """,
                    (memory_id, blob),
                )
            except sqlite3.OperationalError:
                # vec0's INSERT OR REPLACE does not suppress UNIQUE violations
                # on TEXT PRIMARY KEY; fall back to explicit DELETE+INSERT.
                self._conn.execute(
                    "DELETE FROM memories_vec WHERE memory_id = ?",
                    (memory_id,),
                )
                self._conn.execute(
                    """\
                    INSERT INTO memories_vec (memory_id, embedding)
                    VALUES (?, ?)
                    """,
                    (memory_id, blob),
                )
        self._conn.commit()

    async def indexed(self) -> int:
        """Return the number of indexed memories.

        Counting the rows in the vec0 virtual table.  The sync COUNT
        runs via :func:`asyncio.to_thread` (same pattern as
        ``_search_sync`` / ``_index_memory_sync``) so it never blocks
        the event loop.

        Returns:
            Number of indexed vector records.
        """
        return await asyncio.to_thread(self._indexed)

    def _indexed(self) -> int:
        """Sync COUNT implementation (called via ``to_thread``)."""
        count = self._conn.execute("SELECT COUNT(*) FROM memories_vec").fetchone()
        return int(count[0]) if count else 0

    # -- Concrete: re-embed support (store-aware, plan §10.4 / 2026-12-21 §3.2)

    async def stored_dim(self) -> int | None:
        """Return the vector width the store of record carries.

        ``store="lance"``: delegates to the composed Lance adapter (the
        table schema is the dim record).  ``store="sqlite"``: the vec0
        table IS the store of record (plan 2026-12-21 §3.2 dim guard),
        so this returns the vec0 table's declared width — the re-embed
        dim check (``storer._check_embedding_compat``) works on this
        cell exactly as it does on the Lance store.  ``None`` only when
        the vec0 table carries no parseable declaration (unreachable
        after ``_ensure_schema``).
        """
        if self._store == "sqlite":
            return await asyncio.to_thread(self._vec0_declared_dim)
        # store="lance" composes the Lance side in the constructor.
        assert self._lance is not None
        return await self._lance.stored_dim()

    async def vector_ids(self) -> set[str]:
        """Return the memory ids that currently carry a vector.

        ``store="lance"``: the ids in the shared Lance table (the
        derivation source of record).  ``store="sqlite"``: the vec0 ids
        (vec0 IS the store of record, plan 2026-12-21 §3.2).  Used by
        the re-embed heal pass (plan §10.4).
        """
        if self._store == "sqlite":
            return await asyncio.to_thread(self._vector_ids_sync)
        # store="lance" composes the Lance side in the constructor.
        assert self._lance is not None
        return await self._lance.vector_ids()

    def _vector_ids_sync(self) -> set[str]:
        """Sync vec0 id reader (the store of record under store='sqlite')."""
        rows = self._conn.execute("SELECT memory_id FROM memories_vec").fetchall()
        return {str(row[0]) for row in rows}

    # -- Concrete: recreate_for_dim --------------------------------------

    async def recreate_for_dim(self, dim: int) -> None:
        """Rebuild the vector store for a new embedding dimension.

        Store-aware (plan §10.4 / 2026-12-21 §3.2): under
        ``store="lance"`` the shared Lance table is recreated first (via
        the composed adapter — it becomes empty and the re-embed run
        regenerates every vector), then the vec0 table is dropped and
        recreated at the new dimension.  Under ``store="sqlite"`` the
        vec0 drop below IS the store recreation.  All previously indexed
        vectors are lost — re-indexing is the caller's responsibility
        (the re-embed flow does exactly that).

        This is a fast, in-place table recreation — no connection
        swap, no disk move.

        Args:
            dim: New embedding dimension for the vec0 table.
        """
        if self._store == "lance":
            # store="lance" composes the Lance side in the constructor.
            assert self._lance is not None
            await self._lance.recreate_for_dim(dim)
        self._conn.execute("DROP TABLE IF EXISTS memories_vec")
        self._dim = dim
        self._ensure_schema()
        self._scope_cols_available = True  # newly created table always has scope cols
        self._conn.commit()

    async def rebuild_for_scope(self) -> int:
        """Upgrade the vec0 table to include scope columns (project, topic_id).

        Drops the existing ``memories_vec`` table (if any), recreates it
        with ``project TEXT`` and ``topic_id TEXT`` metadata columns, and
        repopulates it FROM the store of record, so that scope filters
        can be applied inside vec0's KNN match:

        * ``store="lance"`` — repopulates FROM the shared Lance table
          (single-copy embeddings, plan 2026-12-19 §10.3:
          ``INSERT … SELECT`` from ``memories`` is not possible — the
          store holds no vectors).
        * ``store="sqlite"`` — copies the existing vec0 rows: vec0 IS
          the store of record in this cell (plan 2026-12-21 §3.2).
          Rows from a pre-1.26 table without scope columns come back
          with empty scope values.

        This is the single-call upgrade path for a pre-1.26 database:
        after calling this, scoped searches return results correct
        under the scope pushdown semantics (k applied after scope).

        Returns:
            Number of rows repopulated into the new vec0 table.
        """
        if self._store == "sqlite":
            # Copy from the existing vec0 rows BEFORE the drop — vec0 is
            # the store of record in this cell (plan 2026-12-21 §3.2:
            # copy from the existing vec0 rows instead of raising).  An
            # old-shape table (no scope columns) carries memory_id +
            # embedding only; scope values come back empty.
            #
            # The whole read + drop + rebuild + copy runs under ONE
            # BEGIN IMMEDIATE — the transaction shape synchronize()
            # already uses (no plan section prescribes it; §3.5 is the
            # per-cell test list): vec0 IS the store of record here
            # (plan 2026-12-21 §3.2), so the DROP must never commit on
            # its own.  A crash between the DROP and the copy rolls the
            # table back instead of losing the store.
            columns = (
                "memory_id, embedding, project, topic_id"
                if self._scope_cols_available
                else "memory_id, embedding"
            )
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                rows = self._conn.execute(
                    f"SELECT {columns} FROM memories_vec"
                ).fetchall()
                self._conn.execute("DROP TABLE IF EXISTS memories_vec")
                self._ensure_schema()
                for row in rows:
                    project = row[2] if len(row) > 2 else ""
                    topic = row[3] if len(row) > 3 else ""
                    self._conn.execute(
                        "INSERT OR REPLACE INTO memories_vec "
                        "(memory_id, embedding, project, topic_id) "
                        "VALUES (?, ?, ?, ?)",
                        (row[0], row[1], project or "", topic or ""),
                    )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            # Only after a successful commit: a rolled-back rebuild must
            # not claim the new shape.
            self._scope_cols_available = True
            return len(rows)

        # store="lance": repopulate from the shared Lance table (the
        # derivation source of record).  Lazy import — the module loads
        # without the lancedb extra.
        from mem_core.vector.lancedb_index import iter_lance_vectors

        # store="lance" composes the Lance side in the constructor.
        assert self._lance is not None
        # Drop old vec0 table.
        self._conn.execute("DROP TABLE IF EXISTS memories_vec")

        # Recreate with scope columns (same dimension as current).
        self._ensure_schema()

        # Repopulate from the Lance table (the derivation source).
        _dim, lance_rows = iter_lance_vectors(
            self._db_path,
            lancedb_path=self._lancedb_path,
            table_name=self._table_name,
        )
        count = 0
        for memory_id, project, topic_id, vector in lance_rows:
            blob = sqlite_vec.serialize_float32(vector)
            self._conn.execute(
                "INSERT OR REPLACE INTO memories_vec "
                "(memory_id, embedding, project, topic_id) VALUES (?, ?, ?, ?)",
                (memory_id, blob, project or "", topic_id or ""),
            )
            count += 1
        self._scope_cols_available = True
        self._conn.commit()
        return count


# ---------------------------------------------------------------------------
# Store-switch reader: vec0 → Lance (plan 2026-12-21 §3.3)
# ---------------------------------------------------------------------------


def vec0_has_rows(db_path: str | Path) -> bool:
    """Whether *db_path* carries a non-empty vec0 ``memories_vec`` table.

    The factory uses this to decide the Lance side's copy-first feed
    (plan 2026-12-21 §3.4, fix round): a database that ran the
    all-sqlite cell (or the ``sqlite_vec`` engine) left its vectors in
    vec0, and the Lance-engine cells must read that mirror as the
    source on startup.  Standalone Lance deployments (no vec0 table or
    no rows) keep the no-source behavior.  A missing db file is the
    standalone case (False); an extension-load failure is NOT swallowed
    — reporting "no rows" would silently drop the E→B feed (the bug
    class this probe exists for), and a broken vec0 extension breaks
    the sqlite_vec engine itself.
    """
    source = Path(db_path).expanduser().resolve()
    if not source.exists():
        return False
    conn = sqlite3.connect(str(source), check_same_thread=False)
    try:
        # vec0 is a virtual table — the probe needs the extension loaded
        # (the same loader iter_vec0_vectors uses).
        _load_vec0(conn)
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memories_vec'"
        ).fetchone()
        if exists is None:
            return False
        return conn.execute("SELECT 1 FROM memories_vec LIMIT 1").fetchone() is not None
    finally:
        conn.close()


def iter_vec0_vectors(
    db_path: str | Path,
) -> tuple[int, list[tuple[str, str, str, list[float]]]]:
    """Read ``(dim, rows)`` from the vec0 table one canonical db owns.

    The vec0 → Lance reader — the mirror image of
    :func:`~mem_core.vector.lancedb_index.iter_lance_vectors`, returning
    the SAME tuple shape.  Under ``store="sqlite"`` the vec0
    ``memories_vec`` table IS the store of record; this reader lets the
    Lance side PUBLISH from a vec0 store — copy-first: rows not yet
    known to the target store are published from the source on switch
    (plan 2026-12-21 §3.4 — a config switch never deletes a vector;
    re-embed only for dim changes).  No model call: the vectors already
    exist.

    Opens a private connection (the vec0 extension loads on it; a WAL
    reader never blocks the guarded writer) and widens the stored
    little-endian float32 blobs to ``list[float]`` — the stored
    convention the Lance table uses as well.  An old-shape table
    without scope columns reports empty scope values; a missing table
    yields ``(0, [])``.

    Args:
        db_path: Canonical SQLite database path.

    Returns:
        ``(dim, rows)`` — the vec0 table's declared vector width (its
        ``float[dim]`` schema; 0 when the table is missing) and one
        tuple per row: ``(memory_id, project, topic_id, vector)``.

    Raises:
        sqlite3.Error: the path is not a readable SQLite database.
    """
    source = Path(db_path).expanduser().resolve()
    conn = sqlite3.connect(str(source), check_same_thread=False)
    try:
        _load_vec0(conn)
        schema_row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE name = 'memories_vec'"
        ).fetchone()
        if schema_row is None or not schema_row[0]:
            return 0, []
        dim = _parse_vec0_dim(schema_row[0]) or 0
        columns = [row[1] for row in conn.execute("PRAGMA table_info(memories_vec)")]
        has_scope = "project" in columns and "topic_id" in columns
        select = (
            "SELECT memory_id, embedding, project, topic_id FROM memories_vec"
            if has_scope
            else "SELECT memory_id, embedding FROM memories_vec"
        )
        rows: list[tuple[str, str, str, list[float]]] = []
        for row in conn.execute(select):
            blob = row[1]
            if blob is None:
                # vec0 never stores a NULL vector; defensive skip keeps
                # the reader aligned with iter_lance_vectors' NULL rule.
                continue
            vector = list(struct.unpack(f"<{len(blob) // 4}f", bytes(blob)))
            project = str(row[2]) if has_scope and row[2] is not None else ""
            topic = str(row[3]) if has_scope and row[3] is not None else ""
            rows.append((str(row[0]), project, topic, vector))
        return dim, rows
    finally:
        conn.close()
