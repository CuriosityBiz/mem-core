"""Shared SQLite store for eval harness — rooms, memories, vector + lexical search.

Minimal Phase-0 schema: ``memories``, ``rooms`` only (strands/tunnels at layers 6/7+).
FTS5 contentless with external content = ``memories`` (no double storage).
sqlite-vec vec0 for KNN; pure-SQL exact-scan fallback permanently tested.
Connection layer sets WAL + busy_timeout; each migration is idempotent
(IF NOT EXISTS).

No tantu_core imports — standalone eval module.
"""

from __future__ import annotations

import re
import sqlite3
import struct
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from eval._store.connection import open_connection as _open_connection
from eval._store.schema import init_schema as _init_schema
from eval._store.types import (
    EMBEDDING_DIM,
    Hit,
    Memory,
    Room,
    Scope,
    _cosine_similarity,
    normalize_embedding,
    serialize_embedding,
)

__all__ = [
    "EMBEDDING_DIM",
    "Hit",
    "Memory",
    "MemoryStore",
    "Room",
    "Scope",
    "_cosine_similarity",
    "fts5_escape",
    "normalize_embedding",
    "open_connection",
    "serialize_embedding",
]

# Public aliases — keep API at eval.store level
open_connection = _open_connection


class MemoryStore:
    """SQLite-backed store for rooms, memories, vector and lexical search.

    Wraps a single SQLite database with vec0, FTS5, and a pure-SQL
    exact-scan fallback.  The constructor opens the connection; callers
    should call :meth:`close` when done (or use the class as a context
    manager).

    Args:
        db_path: Database file path, or ``None`` for in-memory.
        dim: Embedding dimension (default ``EMBEDDING_DIM``).
    """

    _conn: sqlite3.Connection

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        dim: int = EMBEDDING_DIM,
    ) -> None:
        db_path_str: str | None = None
        if db_path is not None:
            db_path_str = str(db_path)
        self._conn = open_connection(db_path_str)
        self._dim = dim
        _init_schema(self._conn, dim=dim)
        self._in_tx = False  # guard: skip method-level commits inside tx()

    # -- Context manager --------------------------------------------------

    def __enter__(self) -> MemoryStore:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    # -- Lifecycle --------------------------------------------------------

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    @contextmanager
    def tx(self) -> Generator[MemoryStore]:  # type: ignore[misc]
        """Transaction context manager.

        Groups statements in a single explicit transaction.  Commits
        on success, rolls back on exception.  While active, individual
        methods (``append_memory``, ``upsert_room``) skip their own
        commits so the outer transaction controls the boundary.

        Yields:
            The store instance (for chaining).
        """
        self._in_tx = True
        self._conn.execute("BEGIN")
        try:
            yield self
            self._conn.commit()
        except Exception:
            try:
                self._conn.rollback()
            except sqlite3.ProgrammingError:
                pass  # no active transaction
            raise
        finally:
            self._in_tx = False

    # -- Room operations --------------------------------------------------

    def upsert_room(self, room: Room) -> str:
        """Insert or update a room.

        Args:
            room: Room record.

        Returns:
            The ``room_id``.
        """
        centroid_blob: bytes | None = (
            serialize_embedding(room["centroid"])
            if room["centroid"] is not None
            else None
        )
        self._conn.execute(
            """\
        INSERT INTO rooms (
            room_id, name, centroid,
            entry_memory_id, visit_count, last_visited
        )
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(room_id) DO UPDATE SET
            name              = excluded.name,
            centroid          = excluded.centroid,
            entry_memory_id   = excluded.entry_memory_id,
            visit_count       = excluded.visit_count,
            last_visited      = excluded.last_visited
        """,
            (
                room["room_id"],
                room["name"],
                centroid_blob,
                room["entry_memory_id"],
                room["visit_count"],
                room["last_visited"],
            ),
        )
        if not self._in_tx:
            self._conn.commit()
        return room["room_id"]

    def rooms_of(self) -> list[Room]:
        """Return all rooms in the store.

        Returns:
            List of room records (empty list if none exist).
        """
        rows = self._conn.execute(
            """\
        SELECT room_id, name, centroid,
               entry_memory_id, visit_count, last_visited
        FROM rooms
        """
        ).fetchall()
        return [
            Room(
                room_id=row[0],
                name=row[1],
                centroid=self._deserialize_centroid(row[2]),
                entry_memory_id=row[3],
                visit_count=row[4],
                last_visited=row[5],
            )
            for row in rows
        ]

    def _deserialize_centroid(self, blob: bytes | None) -> list[float] | None:
        if blob is None:
            return None
        dim = len(blob) // 4
        return list(struct.unpack(f"<{dim}f", blob))

    # -- Memory operations ------------------------------------------------

    def append_memory(self, mem: Memory) -> str:
        """Insert a memory with idempotency guarantee.

        Uses ``ON CONFLICT(idempotency_key) DO NOTHING`` so that replaying
        the same memory is a no-op that returns the existing memory id.

        The memory's embedding is serialized into both the ``memories``
        table (for exact-scan fallback) and the ``memories_vec`` vec0
        table (for KNN search).

        Args:
            mem: Memory record (``memory_id`` may be absent/empty — it is
                 auto-generated).

        Returns:
            The ``memory_id`` (generated or existing).
        """
        embedding_blob = serialize_embedding(normalize_embedding(mem["embedding"]))

        cursor = self._conn.execute(
            """\
        INSERT INTO memories (
            room_id, content, embedding, idempotency_key,
            temporal_rank, centroid_distance, importance,
            valid_from, valid_to, created_at,
            source_uri, span, observed_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(idempotency_key) DO NOTHING
        """,
            (
                mem["room_id"],
                mem["content"],
                embedding_blob,
                mem["idempotency_key"],
                mem["temporal_rank"],
                mem["centroid_distance"],
                mem["importance"],
                mem["valid_from"],
                mem["valid_to"],
                mem["created_at"],
                mem["source_uri"],
                mem["span"],
                mem["observed_at"],
            ),
        )

        if cursor.rowcount > 0:
            # New row inserted — also insert into vec0.
            memory_id: int | None = cursor.lastrowid
            if memory_id is None:
                raise RuntimeError("insert succeeded but lastrowid is None")
            self._conn.execute(
                """\
                INSERT INTO memories_vec
                    (memory_id, room_id, embedding)
                    VALUES (?, ?, ?)
                """,
                (memory_id, mem["room_id"], embedding_blob),
            )
            if not self._in_tx:
                self._conn.commit()
            return str(memory_id)

        # Conflict on idempotency_key — return the existing memory_id.
        existing = self._conn.execute(
            "SELECT rowid FROM memories WHERE idempotency_key = ?",
            (mem["idempotency_key"],),
        ).fetchone()
        if existing is None:
            raise RuntimeError(
                f"idempotency_key conflict but row not found: {mem['idempotency_key']}"
            )
        return str(existing[0])

    def find_memory(self, memory_id: str) -> Memory | None:
        """Look up a single memory by id.

        Args:
            memory_id: The memory identifier.

        Returns:
            The ``Memory`` record, or ``None`` if not found.
        """
        row = self._conn.execute(
            """\
        SELECT rowid, room_id, content, embedding, idempotency_key,
               temporal_rank, centroid_distance, importance,
               valid_from, valid_to, created_at,
               source_uri, span, observed_at
        FROM memories WHERE rowid = ?
        """,
            (memory_id,),
        ).fetchone()

        if row is None:
            return None

        return Memory(
            memory_id=str(row[0]),
            room_id=row[1],
            content=row[2],
            embedding=list(struct.unpack(f"<{self._dim}f", row[3])),
            idempotency_key=row[4],
            temporal_rank=row[5],
            centroid_distance=row[6],
            importance=row[7],
            valid_from=row[8],
            valid_to=row[9],
            created_at=row[10],
            source_uri=row[11],
            span=row[12],
            observed_at=row[13],
        )

    # -- Vector search ----------------------------------------------------

    def search_vectors(
        self,
        query_embedding: list[float],
        *,
        k: int = 10,
        scope: Scope | None = None,
    ) -> list[Hit]:
        """Search memories by vector similarity using sqlite-vec KNN.

        Pushes ``room_id`` into the WHERE clause when the scope restricts
        to a single room.  Results are scored as ``1 - distance`` so that
        higher is better (matching the cosine-similarity convention of
        the exact-scan fallback).

        Args:
            query_embedding: Dense query vector.
            k: Maximum number of results.
            scope: Optional scoping (``room_id`` filter).

        Returns:
            Ranked hits (highest score first).
        """
        import sqlite_vec  # type: ignore[import-untyped]

        query_blob = sqlite_vec.serialize_float32(normalize_embedding(query_embedding))
        room_id: str | None = scope["room_id"] if scope else None

        if room_id is not None:
            rows = self._conn.execute(
                """\
            SELECT mv.memory_id, 1.0 - mv.distance AS score
            FROM memories_vec mv
            WHERE mv.embedding MATCH ?
              AND mv.k = ?
              AND mv.room_id = ?
            ORDER BY mv.distance ASC
            """,
                (query_blob, k, room_id),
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
            Hit(memory_id=str(row[0]), score=row[1], rank=i + 1)
            for i, row in enumerate(rows)
        ]

    def search_vectors_exact_scan(
        self,
        query_embedding: list[float],
        *,
        k: int = 10,
        scope: Scope | None = None,
    ) -> list[Hit]:
        """Search memories by vector similarity using pure-SQL exact scan.

        Computes cosine similarity in SQL via the registered
        ``cosine_similarity`` function.  This fallback is O(N) and
        permanently tested against vec0 to ensure identical results.

        Args:
            query_embedding: Dense query vector.
            k: Maximum number of results.
            scope: Optional scoping (``room_id`` filter).

        Returns:
            Ranked hits (highest cosine similarity first).
        """
        query_blob = serialize_embedding(query_embedding)
        room_id: str | None = scope["room_id"] if scope else None

        if room_id is not None:
            rows = self._conn.execute(
                """\
            SELECT rowid, cosine_similarity(embedding, ?) AS score
            FROM memories
            WHERE room_id = ?
              AND cosine_similarity(embedding, ?) IS NOT NULL
            ORDER BY score DESC
            LIMIT ?
            """,
                (query_blob, room_id, query_blob, k),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """\
            SELECT rowid, cosine_similarity(embedding, ?) AS score
            FROM memories
            WHERE cosine_similarity(embedding, ?) IS NOT NULL
            ORDER BY score DESC
            LIMIT ?
            """,
                (query_blob, query_blob, k),
            ).fetchall()

        return [
            Hit(memory_id=str(row[0]), score=row[1], rank=i + 1)
            for i, row in enumerate(rows)
        ]

    def upsert_vector(
        self, memory_id: str, room_id: str, embedding: list[float]
    ) -> None:
        """Insert or update a vector in the vec0 index.

        Args:
            memory_id: Row id in the memories table.
            room_id: Owning room.
            embedding: Dense vector.
        """
        import sqlite_vec  # type: ignore[import-untyped]

        blob = sqlite_vec.serialize_float32(normalize_embedding(embedding))
        self._conn.execute(
            """\
            INSERT OR REPLACE INTO memories_vec
                (memory_id, room_id, embedding)
                VALUES (?, ?, ?)
            """,
            (int(memory_id), room_id, blob),
        )
        if not self._in_tx:
            self._conn.commit()

    def remove_vector(self, memory_id: str) -> None:
        """Remove a vector from the vec0 index.

        Args:
            memory_id: Row id in the memories table.
        """
        self._conn.execute(
            "DELETE FROM memories_vec WHERE memory_id = ?",
            (int(memory_id),),
        )
        if not self._in_tx:
            self._conn.commit()

    # -- Lexical search ---------------------------------------------------

    def search_lexical(
        self,
        query: str,
        *,
        k: int = 10,
        scope: Scope | None = None,
    ) -> list[Hit]:
        """Search memories by BM25 lexical match.

        Uses FTS5 ``MATCH`` against the contentless ``memories_fts``
        virtual table, joined to ``memories`` for room-scoping.
        Raw queries are first rewritten through :func:`fts5_escape`, so
        natural-language questions (``?``, hyphens, quotes, parentheses)
        cannot be misparsed as FTS5 query syntax.

        FTS5 ``rank`` is a negative BM25 score (lower = worse), so we
        negate it for the "higher is better" convention.

        Args:
            query: Free-text query for FTS5.
            k: Maximum number of results.
            scope: Optional scoping (``room_id`` filter).

        Returns:
            Ranked hits (highest score first).
        """
        room_id: str | None = scope["room_id"] if scope else None

        match_query = fts5_escape(query)
        if not match_query:
            return []

        if room_id is not None:
            rows = self._conn.execute(
                """\
            SELECT fts.rowid, -fts.rank AS score
            FROM memories_fts fts
            JOIN memories m ON m.rowid = fts.rowid
            WHERE fts.content MATCH ?
              AND m.room_id = ?
            ORDER BY fts.rank ASC
            LIMIT ?
            """,
                (match_query, room_id, k),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """\
            SELECT rowid, -rank AS score
            FROM memories_fts
            WHERE content MATCH ?
            ORDER BY rank ASC
            LIMIT ?
            """,
                (match_query, k),
            ).fetchall()

        return [
            Hit(memory_id=str(row[0]), score=row[1], rank=i + 1)
            for i, row in enumerate(rows)
        ]

    # -- Utility ----------------------------------------------------------

    def memory_count(self, *, room_id: str | None = None) -> int:
        """Return the number of memories (optionally scoped to a room).

        Args:
            room_id: If set, count only memories in this room.

        Returns:
            Memory count.
        """
        if room_id is not None:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM memories WHERE room_id = ?",
                (room_id,),
            ).fetchone()
            return int(row[0]) if row else 0
        return int(self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])

    @property
    def conn(self) -> sqlite3.Connection:
        """The underlying :class:`sqlite3.Connection` (for advanced use)."""
        return self._conn


def fts5_escape(query: str) -> str:
    """Rewrite free-text into a safe FTS5 ``MATCH`` expression.

    Natural-language questions routinely contain characters that FTS5's
    query grammar treats as syntax: ``?`` is an illegal bare token,
    hyphens start column filters or prefix markers, quotes and
    parentheses break the expression.  Feeding raw question text to
    ``MATCH`` therefore raises ``fts5 syntax error`` or ``no such
    column`` (see PARKED 0.8).

    The fix used here is lossless for the default ``unicode61``
    tokenizer and preserves BM25 semantics: extract the word tokens
    and wrap each one in double quotes (quoted string matching),
    joined by `` OR `` (disjunction).  Any character the tokenizer
    would discard (punctuation) is dropped, so a quoted token can
    never re-introduce query syntax.

    OR is chosen over the default implicit AND because these queries
    are natural-language *questions* ("Where is the API key stored?"):
    function words like "where"/"is" would otherwise make almost any
    question match nothing.  With OR, BM25's idf weighting naturally
    downweights ubiquitous tokens and ranks documents containing many
    distinctive query tokens first.

    Args:
        query: Arbitrary user text.

    Returns:
        A safe ``MATCH`` string, e.g.
        ``"where" OR "is" OR "the" OR "api" OR "key"``.
        Empty string when *query* contains no word tokens (callers
        should short-circuit and return no hits).
    """
    tokens = re.findall(r"\w+", query)
    return " OR ".join(f'"{token}"' for token in tokens)
