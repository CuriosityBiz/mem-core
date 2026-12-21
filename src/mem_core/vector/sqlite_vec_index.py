"""sqlite-vec VectorIndex adapter for mem_core.

Implements the :class:`~mem_core.ports.VectorIndex` port using
sqlite-vec's vec0 extension (0.1.9).

**Single-copy embeddings (plan 2026-12-19 §10, segment L5b):** SQLite
holds NO embedding BLOBs any more — the Lance table is the vector store
of record.  This adapter is the **default** vector engine (owner decision
2026-12-20, plan §11), and its vec0 table is a DERIVED MIRROR of that
Lance table:

* ``index_memory`` double-writes: the vector goes to the Lance table
  first (via the composed :class:`~mem_core.vector.lancedb_index.
  LanceDBIndex`, which owns the table lifecycle), then to vec0.  Lance
  staying complete is what makes the derivation lossless.
* ``synchronize`` reconciles vec0 FROM the Lance table
  (:func:`~mem_core.vector.lancedb_index.iter_lance_vectors`) whenever
  the two differ — a corrupt or empty vec0 is reconciled back from
  Lance.  The canonical ``memories`` table is no longer a vector source.
* Consequence (plan §10.3): the default engine requires the ``lancedb``
  extra — constructing this adapter on a file-backed database builds
  the Lance side, which raises the explicit
  :class:`~mem_core.vector.errors.VectorBackendUnavailableError` when
  the extra is missing.

**``:memory:`` standalone mode:** LanceDB requires a file-backed
database, so an in-memory adapter has no Lance side.  It runs vec0-only
(``index_memory`` writes vec0, ``synchronize`` has no derivation source
and is a no-op, ``rebuild_for_scope`` raises a typed error) — a test /
eval convenience, NOT a production configuration.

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
import typing
from typing import Any

import sqlite_vec  # type: ignore[import-untyped]

from mem_core.ports import VectorIndex
from mem_core.types import Hit, Scope
from mem_core.vector.errors import VectorIndexError
from mem_core.vector.lancedb_index import (
    DEFAULT_COMPACT_FRAGMENTS,
    LanceDBIndex,
    iter_lance_vectors,
)

if typing.TYPE_CHECKING:
    pass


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


# ---------------------------------------------------------------------------
# Concrete adapter
# ---------------------------------------------------------------------------


class SqliteVecIndex(VectorIndex):
    """sqlite-vec vec0 adapter — derived mirror of the shared Lance table.

    Uses vec0 for KNN similarity search. Scores are ``1.0 - distance``,
    matching cosine similarity rankings for normalized vectors.

    Single-copy embeddings (plan §10, L5b): on a file-backed database
    this adapter composes a :class:`LanceDBIndex` over the SAME Lance
    table the default backend uses.  ``index_memory`` double-writes
    (Lance first, then vec0); ``synchronize`` reconciles vec0 from the
    Lance table.  ``:memory:`` databases have no Lance side and run
    vec0-only (module docstring).

    The constructor opens its own connection (not shared with
    :class:`~mem_core.storage.relational_store.RelationalStore`);
    it points to the same database file and shares the vec0 virtual
    table with whatever wrote it.

    Args:
        db_path: Database file path. ``None`` or ``":memory:"`` for
            ephemeral in-memory databases (Lance-free standalone mode).
        dim: Embedding dimension (must match the vec0 table declaration
            and the Lance table schema).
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
    _lance: LanceDBIndex | None

    def __init__(
        self,
        db_path: str | None = None,
        *,
        dim: int = 384,
        lancedb_path: str | None = None,
        table_name: str = "memories",
        compact_fragments: int = DEFAULT_COMPACT_FRAGMENTS,
    ) -> None:
        """Create a vec0 index backed by *db_path*.

        Opens a fresh SQLite connection with WAL mode, busy timeout,
        FK enforcement, and the vec0 extension loaded.  File-backed
        databases also build the composed Lance side — which raises
        :class:`~mem_core.vector.errors.VectorBackendUnavailableError`
        when the ``lancedb`` extra is missing (the default engine derives
        its vectors from Lance, plan §10.3).

        Args:
            db_path: Database file path, or ``None`` for in-memory.
            dim: Embedding dimension for the vec0 table.
            lancedb_path: LanceDB directory override (file-backed only).
            table_name: Shared Lance table name (file-backed only).
        """
        path_str: str | None = str(db_path) if db_path is not None else None
        self._conn = sqlite3.connect(path_str or ":memory:", check_same_thread=False)
        self._conn.execute("PRAGMA busy_timeout = 5000")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA foreign_keys = ON")
        _load_vec0(self._conn)
        self._dim = dim
        self._ensure_schema()
        self._scope_cols_available = self._check_scope_columns()
        self._last_data_version = int(
            self._conn.execute("PRAGMA data_version").fetchone()[0]
        )
        # Lance side: file-backed only.  synchronize=False here — this
        # adapter's synchronize() orchestrates the Lance reconcile +
        # vec0 derivation as one sequence (and the factory calls it).
        # A ``:memory:`` (or absent) path is Lance-free standalone mode.
        self._lance: LanceDBIndex | None = None
        if path_str is not None and path_str not in ("", ":memory:"):
            self._lance = LanceDBIndex(
                path_str,
                dim=dim,
                lancedb_path=lancedb_path,
                table_name=table_name,
                synchronize=False,
                compact_fragments=compact_fragments,
            )
        self._db_path = path_str or ":memory:"
        self._lancedb_path = lancedb_path
        self._table_name = table_name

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

    def synchronize(self) -> None:
        """Reconcile the derived vec0 table with the shared Lance table.

        Single-copy embeddings (plan §10.3): the Lance table is the
        vector store of record, so vec0 is reconciled FROM it — never
        from SQLite (which holds no embedding BLOBs since L5b).  A
        corrupt or empty vec0 is reconciled back from Lance; rows Lance
        does not carry are dropped from vec0 (the mirror follows the
        source of record).

        Sequence: (1) the composed Lance adapter reconciles its table
        against canonical SQLite content (its own transaction); (2) the
        Lance rows are read once; (3) under one BEGIN IMMEDIATE the
        vec0 table is compared and atomically replaced when it differs.
        Steps 1-2 run OUTSIDE this adapter's write transaction — the
        Lance side holds its own connection/transaction on the same
        database file, and nesting them would deadlock.

        ``:memory:`` standalone mode has no Lance side: nothing to
        derive from, so this is a no-op that keeps the vec0 table.

        This startup operation also makes switching back from another
        vector engine safe after re-embedding.
        """
        if self._lance is None:
            # Standalone :memory: mode — no vector source to derive from.
            self._last_data_version = int(
                self._conn.execute("PRAGMA data_version").fetchone()[0]
            )
            return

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
            table_sql = self._conn.execute(
                "SELECT sql FROM sqlite_master WHERE name = 'memories_vec'"
            ).fetchone()[0]
            dimension = re.search(r"float\s*\[\s*(\d+)\s*\]", table_sql, re.IGNORECASE)
            same_dim = dimension is not None and int(dimension[1]) == self._dim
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
        """Index a single memory's embedding (Lance first, then vec0).

        The sync work runs via :func:`asyncio.to_thread` (same
        pattern as :class:`RelationalStore` write methods), so indexing
        never blocks the event loop.

        Single-copy embeddings (plan §10.3): on a file-backed database
        the vector is written to the shared Lance table FIRST (the
        vector store of record — :meth:`LanceDBIndex.index_memory`
        validates, normalizes, and merge-inserts it), then mirrored
        into vec0.  Lance-first ordering keeps the derivation
        lossless: a crash between the two writes leaves vec0 behind,
        and the next ``synchronize`` heals it from Lance.  ``:memory:``
        standalone mode writes vec0 only.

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

        # Lance first: the vector store of record must stay complete, or
        # the vec0 derivation (synchronize) would drop this row.
        if self._lance is not None:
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

    # -- Concrete: remove -------------------------------------------------

    async def remove(self, memory_id: str) -> None:
        """Remove a memory's row from the vec0 table (Stage D delete).

        Deletes the row keyed by ``memory_id``; removing an id that is
        not present is a no-op (zero rows).  The sync DELETE runs via
        :func:`asyncio.to_thread`, the same statement already used by
        the ``INSERT OR REPLACE`` fallback in :meth:`_index_memory`.

        **Provisional until segment 3.15:** the vec0 table is derived
        from the canonical ``memories`` table, and ``synchronize()``
        rebuilds it from canonical rows whenever the indexed count and
        the canonical row count disagree.  A removed entry is
        re-derived at the next ``synchronize()`` (startup reconcile)
        while the canonical row still exists; removal becomes durable
        once ``forget()`` deletes the canonical row first.

        Args:
            memory_id: The memory's identifier (matches memories.memory_id).
        """
        await asyncio.to_thread(self._remove, memory_id)

    def _remove(self, memory_id: str) -> None:
        """Sync remove implementation (called via ``to_thread``)."""
        self._conn.execute(
            "DELETE FROM memories_vec WHERE memory_id = ?",
            (memory_id,),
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

    # -- Concrete: re-embed support (single-copy, plan §10.4) --------------

    async def stored_dim(self) -> int | None:
        """Return the vector width the shared Lance table carries.

        Delegates to the composed Lance adapter (the vector store of
        record); ``None`` in ``:memory:`` standalone mode (no table).

        Honesty note: in ``:memory:`` standalone mode there is NO dim
        record to probe (LanceDB requires a file-backed database), so a
        re-embed run there cannot detect a dimension change — it keeps
        the table at the original width and a dim mismatch surfaces at
        the vec0 write instead.  That mode is an eval/test convenience,
        NOT a production configuration (module docstring); file-backed
        deployments always have the Lance schema as the dim record.
        """
        if self._lance is None:
            return None
        return await self._lance.stored_dim()

    async def vector_ids(self) -> set[str]:
        """Return the memory ids that currently carry a vector.

        File-backed: the ids in the shared Lance table (the derivation
        source of record).  ``:memory:`` standalone: the vec0 ids.
        Used by the re-embed heal pass (plan §10.4).
        """
        if self._lance is not None:
            return await self._lance.vector_ids()
        return await asyncio.to_thread(self._vector_ids_sync)

    def _vector_ids_sync(self) -> set[str]:
        """Sync vec0 id reader (standalone mode)."""
        rows = self._conn.execute("SELECT memory_id FROM memories_vec").fetchall()
        return {str(row[0]) for row in rows}

    # -- Concrete: recreate_for_dim --------------------------------------

    async def recreate_for_dim(self, dim: int) -> None:
        """Rebuild the vector store for a new embedding dimension.

        Single-copy embeddings (plan §10.4): the shared Lance table is
        recreated first (via the composed adapter — it becomes empty and
        the re-embed run regenerates every vector), then the vec0 mirror
        table is dropped and recreated at the new dimension.  All
        previously indexed vectors are lost — re-indexing is the
        caller's responsibility (the re-embed flow does exactly that).

        This is a fast, in-place table recreation — no connection
        swap, no disk move.

        Args:
            dim: New embedding dimension for the vec0 table.
        """
        if self._lance is not None:
            await self._lance.recreate_for_dim(dim)
        self._conn.execute("DROP TABLE IF EXISTS memories_vec")
        self._dim = dim
        self._ensure_schema()
        self._scope_cols_available = True  # newly created table always has scope cols
        self._conn.commit()

    async def rebuild_for_scope(self) -> int:
        """Upgrade vec0 table to include scope columns (project, topic_id).

        Drops the existing ``memories_vec`` table (if any), recreates
        it with ``project TEXT`` and ``topic_id TEXT`` metadata columns,
        and repopulates it FROM the shared Lance table (single-copy
        embeddings — plan §10.3: ``INSERT … SELECT`` from ``memories``
        is no longer possible, the store holds no vectors), so that
        scope filters can be applied inside vec0's KNN match.

        This is the single-call upgrade path for a pre-1.26 database:
        after calling this, scoped searches return results correct
        under the scope pushdown semantics (k applied after scope).

        Returns:
            Number of rows repopulated into the new vec0 table.

        Raises:
            VectorIndexError: In ``:memory:`` standalone mode — there is
                no Lance side to derive vectors from.
        """
        if self._lance is None:
            raise VectorIndexError(
                "rebuild_for_scope needs the shared Lance table (the "
                "vector source since single-copy embeddings, plan §10.3); "
                "an in-memory vec0 has none"
            )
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
