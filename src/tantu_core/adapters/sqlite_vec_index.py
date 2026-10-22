"""sqlite-vec VectorIndex adapter for tantu_core.

Implements the :class:`~tantu_core.ports.VectorIndex` port using
sqlite-vec's vec0 extension (0.1.9).

The vec0 virtual table mirrors the ``memories`` table's ``memory_id``
column as a ``TEXT PRIMARY KEY`` column.  The ``embedding`` column
holds float32 BLOBs serialized via :func:`sqlite_vec.serialize_float32`.

**Text PK verified from installed source:** vec0 0.1.9 enforces
``TEXT`` columns as primary keys — confirmed at runtime by declaring
``memory_id TEXT PRIMARY KEY`` in the vec0 table definition, which
generates a UNIQUE constraint that ``INSERT OR REPLACE`` (with
IntegrityError fallback to DELETE+INSERT) handles correctly.

Score convention: ``1.0 - distance`` (vec0 returns L2 distance).
Since stored embeddings are L2-normalized, ``1 - ‖a-b‖²`` is
monotonically related to cosine similarity, yielding identical
rankings to the exact-scan fallback.

Scope pushdown: ``WHERE project = ?`` and optionally
``AND topic_id = ?`` are pushed into the vec0 search query via a
join to ``memories``.

Usage
-----
>>> import asyncio
>>> from tantu_core.adapters.sqlite_vec_index import SqliteVecIndex
>>> index = SqliteVecIndex(":memory:", dim=384)
>>> try:
...     await index.index_memory("mem-1", [0.1] * 384)
...     hits = await index.search([0.1] * 384, k=10)
... finally:
...     index.close()
"""

from __future__ import annotations

import sqlite3
import typing

import sqlite_vec  # type: ignore[import-untyped]

from tantu_core.ports import VectorIndex
from tantu_core.types import Hit, Scope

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
    :class:`~tantu_core.adapters.relational_store.RelationalStore`);
    it points to the same database file and shares the vec0 virtual
    table with whatever wrote it.

    Args:
        db_path: Database file path. ``None`` or ``":memory:"`` for
            ephemeral in-memory databases.
        dim: Embedding dimension (must match the vec0 table declaration).

    Usage:
        >>> idx = SqliteVecIndex("tantu.db", dim=384)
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

    def _ensure_schema(self) -> None:
        """Create the vec0 virtual table if it doesn't exist.

        Uses ``CREATE VIRTUAL TABLE IF NOT EXISTS`` so repeated calls
        are harmless (idempotent).

        The vec0 table declares:

        * ``memory_id TEXT PRIMARY KEY`` — mirrors the memories table's
          primary key, enforcing UNIQUE via the TEXT PK constraint.
        * ``embedding float[{dim}]`` — serialized embedding vector.
        """
        self._conn.execute(
            f"""\
            CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec
            USING vec0 (
                memory_id   TEXT PRIMARY KEY,
                embedding   float[{self._dim}]
            )
            """
        )

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    # -- Port: search -----------------------------------------------------

    async def search(
        self,
        query_embedding: list[float],
        *,
        k: int = 10,
        scope: Scope | None = None,
    ) -> list[Hit]:
        """KNN search via vec0 MATCH.

        Pushes ``project`` and ``topic`` from *scope* into the query
        by joining ``memories_vec`` → ``memories`` and filtering on
        the relational columns.

        Args:
            query_embedding: Dense query vector (will be normalized).
            k: Maximum number of results.
            scope: Optional project/topic scoping.

        Returns:
            Ranked hits (highest score first, 1-indexed).
        """
        from tantu_core.adapters.relational_store import (
            normalize_embedding,
        )

        query_blob = sqlite_vec.serialize_float32(normalize_embedding(query_embedding))

        scope_project = scope.project if scope else None
        scope_topic = scope.topic if scope else None

        if scope_project is not None and scope_topic is not None:
            rows = self._conn.execute(
                """\
                SELECT mv.memory_id, 1.0 - mv.distance AS score
                FROM memories_vec mv
                JOIN memories m ON m.memory_id = mv.memory_id
                WHERE mv.embedding MATCH ?
                  AND mv.k = ?
                  AND m.project = ?
                  AND m.topic_id = ?
                ORDER BY mv.distance ASC
                """,
                (query_blob, k, scope_project, scope_topic),
            ).fetchall()
        elif scope_project is not None:
            rows = self._conn.execute(
                """\
                SELECT mv.memory_id, 1.0 - mv.distance AS score
                FROM memories_vec mv
                JOIN memories m ON m.memory_id = mv.memory_id
                WHERE mv.embedding MATCH ?
                  AND mv.k = ?
                  AND m.project = ?
                ORDER BY mv.distance ASC
                """,
                (query_blob, k, scope_project),
            ).fetchall()
        elif scope_topic is not None:
            rows = self._conn.execute(
                """\
                SELECT mv.memory_id, 1.0 - mv.distance AS score
                FROM memories_vec mv
                JOIN memories m ON m.memory_id = mv.memory_id
                WHERE mv.embedding MATCH ?
                  AND mv.k = ?
                  AND m.topic_id = ?
                ORDER BY mv.distance ASC
                """,
                (query_blob, k, scope_topic),
            ).fetchall()
        else:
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
    ) -> None:
        """Index a single memory's embedding in the vec0 table.

        Normalizes the embedding and serializes it to a float32 BLOB
        before inserting. Uses ``INSERT OR REPLACE`` on the declared
        ``TEXT PRIMARY KEY``; on vec0's ``OperationalError`` fallback
        does DELETE+INSERT for true idempotent replacement.

        Args:
            memory_id: The memory's identifier (matches memories.memory_id).
            embedding: Dense vector to index.
        """
        from tantu_core.adapters.relational_store import (
            normalize_embedding,
        )

        normalized = normalize_embedding(embedding)
        blob = sqlite_vec.serialize_float32(normalized)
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

        Counting the rows in the vec0 virtual table.

        Returns:
            Number of indexed vector records.
        """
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
        self._conn.commit()
