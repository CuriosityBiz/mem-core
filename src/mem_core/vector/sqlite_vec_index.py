"""sqlite-vec VectorIndex adapter for mem_core.

Implements the :class:`~mem_core.ports.VectorIndex` port using
sqlite-vec's vec0 extension (0.1.9).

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
rankings to the exact-scan fallback.

**Scope pushdown (1.26+):** ``project TEXT`` and ``topic_id TEXT``
columns are stored in vec0 so scope filters are applied *before* the
k limit.  When these columns are absent (pre-1.26 tables), a JOIN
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
    """sqlite-vec vec0 adapter for vector search.

    Uses vec0 for KNN similarity search. Scores are ``1.0 - distance``,
    matching cosine similarity rankings for normalized vectors.

    The constructor opens its own connection (not shared with
    :class:`~mem_core.storage.relational_store.RelationalStore`);
    it points to the same database file and shares the vec0 virtual
    table with whatever wrote it.

    Args:
        db_path: Database file path. ``None`` or ``":memory:"`` for
            ephemeral in-memory databases.
        dim: Embedding dimension (must match the vec0 table declaration).

    Usage:
        >>> idx = SqliteVecIndex("mem-core.db", dim=384)
        >>> await idx.index_memory("mem-1", [0.1] * 384)
        >>> hits = await idx.search(query, k=10)
        >>> idx.close()
    """

    _conn: sqlite3.Connection
    _dim: int

    def __init__(self, db_path: str | None = None, *, dim: int = 384) -> None:
        """Create a vec0 index backed by *db_path*.

        Opens a fresh SQLite connection with WAL mode, busy timeout,
        FK enforcement, and the vec0 extension loaded.

        Args:
            db_path: Database file path, or ``None`` for in-memory.
            dim: Embedding dimension for the vec0 table.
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
        self._last_memory_count: int = 0
        self._last_vec_count: int = 0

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
        """Close the underlying SQLite connection."""
        self._conn.close()

    def synchronize(self) -> None:
        """Reconcile the derived vec0 table with committed canonical memories.

        This startup operation also makes switching back from another vector
        engine safe after re-embedding. A SQLite write transaction protects
        the snapshot and atomic replacement from concurrent ingesters. The
        unchanged case does not rewrite the index.

        Fast path: checks ``PRAGMA data_version`` plus row counts on
        both tables (no write tx).  If nothing could have changed the
        derived state, returns immediately.
        """
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            # --- cheap staleness probe (already under BEGIN IMMEDIATE)
            current_data_version = int(
                self._conn.execute("PRAGMA data_version").fetchone()[0]
            )
            mem_count = int(
                self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            )
            try:
                row = self._conn.execute("SELECT COUNT(*) FROM memories_vec").fetchone()
                vec_count = int(row[0])
            except sqlite3.OperationalError:
                vec_count = -1  # table doesn't exist → rebuild needed

            if (
                current_data_version == self._last_data_version
                and mem_count == self._last_memory_count
                and vec_count == self._last_vec_count
                and mem_count > 0  # avoid zero-count false positive
            ):
                self._conn.commit()
                return  # Fast path: nothing changed.

            rows = self._conn.execute(
                "SELECT memory_id, embedding, project, topic_id "
                "FROM memories ORDER BY memory_id"
            ).fetchall()
            if any(len(row[1]) != self._dim * 4 for row in rows):
                raise VectorIndexError(
                    "Stored embedding dimensions differ from the selected provider. "
                    "Select the original provider or run mem-core re-embed first."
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
            if indexed != rows or not same_dim:
                self._conn.execute("DROP TABLE memories_vec")
                self._ensure_schema()
                self._conn.executemany(
                    "INSERT INTO memories_vec "
                    "(memory_id, embedding, project, topic_id) VALUES (?, ?, ?, ?)",
                    rows,
                )
                self._scope_cols_available = True
            # Update staleness markers after a successful reconcile.
            self._last_data_version = current_data_version
            self._last_memory_count = mem_count
            self._last_vec_count = int(
                self._conn.execute("SELECT COUNT(*) FROM memories_vec").fetchone()[0]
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
        """Index a single memory's embedding in the vec0 table.

        The sync vec0 upsert runs via :func:`asyncio.to_thread` (same
        pattern as :class:`RelationalStore` write methods), so indexing
        never blocks the event loop.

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

    # -- Concrete: recreate_for_dim --------------------------------------

    async def recreate_for_dim(self, dim: int) -> None:
        """Rebuild the vec0 table for a new embedding dimension.

        Drops the existing ``memories_vec`` table (if any), updates
        the internal dimension, and recreates the vec0 virtual table
        with the new dimension.  All previously indexed vectors are
        lost — re-indexing is the caller's responsibility.

        This is a fast, in-place table recreation — no connection
        swap, no disk move.

        Args:
            dim: New embedding dimension for the vec0 table.
        """
        self._conn.execute("DROP TABLE IF EXISTS memories_vec")
        self._dim = dim
        self._ensure_schema()
        self._scope_cols_available = True  # newly created table always has scope cols
        self._conn.commit()

    async def rebuild_for_scope(self) -> int:
        """Upgrade vec0 table to include scope columns (project, topic_id).

        Drops the existing ``memories_vec`` table (if any), recreates
        it with ``project TEXT`` and ``topic_id TEXT`` metadata columns,
        and repopulates it from the ``memories`` table so that scope
        filters can be applied inside vec0's KNN match.

        This is the single-call upgrade path for a pre-1.26 database:
        after calling this, scoped searches return results correct
        under the scope pushdown semantics (k applied after scope).

        Returns:
            Number of rows repopulated into the new vec0 table.
        """
        # Drop old vec0 table.
        self._conn.execute("DROP TABLE IF EXISTS memories_vec")

        # Recreate with scope columns (same dimension as current).
        self._ensure_schema()

        # Repopulate from memories table (relational schema guarantees
        # project and topic_id columns exist there).
        cursor = self._conn.execute(
            """\
            INSERT OR REPLACE INTO memories_vec
                (memory_id, embedding, project, topic_id)
            SELECT memory_id, embedding, project, topic_id
            FROM memories
            """
        )
        count = cursor.rowcount
        self._scope_cols_available = True
        self._conn.commit()
        return count
