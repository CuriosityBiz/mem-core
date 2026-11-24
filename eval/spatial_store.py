"""Eval-specific memory store with vec0 + FTS5 + exact-scan support.

Mirrors tantu_core.storage.RelationalStore for eval layers that need
full-scope vector + lexical search, but is a standalone class with its
own SQLite schema, room handling, and idempotent ingestion.

This module is eval-only — it does not import tantu_core storage or
embedding modules. The embedding provider is passed in and used directly.
The one tantu_core import is the :func:`fts5_escape` helper, so raw
natural-language queries cannot crash FTS5 ``MATCH`` (same behaviour as
the tantu_core FTS5Index adapter).
"""

from __future__ import annotations

import contextlib
import math
import sqlite3
import struct
from collections.abc import Generator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import sqlite_vec  # type: ignore[import-untyped]

from tantu_core.lexical.fts5_index import fts5_escape

__all__ = [
    "Hit",
    "Memory",
    "MemoryStore",
    "Room",
    "Scope",
    "_normalize_embedding",
    "serialize_embedding",
]


@dataclass
class Hit:
    """A single search hit with ranking information."""

    memory_id: str
    score: float
    rank: int


@dataclass
class Room:
    """A room (project/topic cluster) with optional centroid."""

    room_id: str
    name: str
    centroid: list[float] | None = None
    entry_memory_id: str | None = None
    visit_count: int = 0
    last_visited: str | None = None


@dataclass
class Memory:
    """A single memory unit."""

    memory_id: str
    room_id: str
    content: str
    embedding: list[float]
    idempotency_key: str
    temporal_rank: float = 0.0
    centroid_distance: float = 0.0
    importance: float = 0.0
    valid_from: str | None = None
    valid_to: str | None = None
    created_at: str | None = None
    source_uri: str | None = None
    span: str | None = None
    observed_at: str | None = None


@dataclass
class Scope:
    """Search scoping constraints."""

    project: str | None = None
    topic_id: str | None = None
    room_id: str | None = None


def _normalize_embedding(emb: list[float]) -> list[float]:
    """L2-normalise emb and return the result."""
    norm = math.sqrt(sum(v * v for v in emb))
    if norm < 1e-12:
        raise ValueError("Cannot normalise a near-zero embedding")
    return [v / norm for v in emb]


def serialize_embedding(emb: list[float]) -> bytes:
    """Serialize a list[float] to a SQLite BLOB (native float format)."""
    import struct

    return struct.pack(f"{len(emb)}f", *emb)


_INIT_SCHEMA = """\
CREATE TABLE IF NOT EXISTS topics (
    topic_id   TEXT    PRIMARY KEY,
    project    TEXT    NOT NULL,
    name       TEXT    NOT NULL
);
CREATE TABLE IF NOT EXISTS rooms (
    room_id            TEXT    PRIMARY KEY,
    name               TEXT    NOT NULL,
    project            TEXT,
    centroid           BLOB,
    entry_memory_id    TEXT,
    visit_count        INTEGER NOT NULL DEFAULT 0,
    last_visited       TEXT
);
CREATE TABLE IF NOT EXISTS memories (
    memory_id          TEXT    PRIMARY KEY,
    project            TEXT,
    topic_id           TEXT,
    room_id            TEXT,
    content            TEXT    NOT NULL,
    embedding          BLOB    NOT NULL,
    idempotency_key    TEXT    NOT NULL UNIQUE,
    embedding_model_id TEXT,
    source_uri         TEXT,
    span               TEXT,
    observed_at        TEXT,
    importance         REAL    NOT NULL DEFAULT 0.0,
    temporal_rank      REAL    NOT NULL DEFAULT 0.0,
    centroid_distance  REAL    NOT NULL DEFAULT 0.0,
    valid_from         TEXT    NOT NULL,
    valid_to           TEXT,
    created_at         TEXT    NOT NULL DEFAULT (datetime('now')),
    category           TEXT,
    sub_category       TEXT
);
CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec
    USING vec0(
        embedding float[{dim}],
        memory_id text,
        room_id text
    );
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts
    USING fts5(
        content,
        content='memories',
        content_rowid='rowid'
    )
"""


def _scope_project(scope: Scope) -> str | None:
    if scope is None:
        return None
    if isinstance(scope, dict):
        return scope.get("project")
    return getattr(scope, "project", None)


def _scope_topic(scope: Scope) -> str | None:
    if scope is None:
        return None
    if isinstance(scope, dict):
        return scope.get("topic_id")
    return getattr(scope, "topic_id", None)


def _scope_room(scope: Scope) -> str | None:
    if scope is None:
        return None
    if isinstance(scope, dict):
        return scope.get("room_id")
    return getattr(scope, "room_id", None)


class MemoryStore:
    """Eval-friendly memory store backed by SQLite + vec0 + FTS5."""

    def __init__(self, dim: int = 384) -> None:
        self._dim = dim
        self._conn = sqlite3.connect(":memory:")
        self._conn.enable_load_extension(True)
        sqlite_vec.load(self._conn)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=5000")

        # Register cosine_similarity UDF
        def _cosine_similarity(a_blob: bytes, b_blob: bytes) -> float | None:
            if not a_blob or not b_blob or len(a_blob) != len(b_blob):
                return None
            dim = len(a_blob) // 4
            a = struct.unpack(f"{dim}f", a_blob)
            b = struct.unpack(f"{dim}f", b_blob)
            dot: float = sum(x * y for x, y in zip(a, b))
            norm_a = math.sqrt(sum(x * x for x in a))
            norm_b = math.sqrt(sum(y * y for y in b))
            if norm_a < 1e-12 or norm_b < 1e-12:
                return 0.0
            return dot / (norm_a * norm_b)

        import struct

        self._conn.create_function("cosine_similarity", 2, _cosine_similarity)

        self._conn.executescript(_INIT_SCHEMA.format(dim=dim))

    # -- Room operations --------------------------------------------------

    def upsert_room(self, room: Room) -> str:
        self._conn.execute(
            "INSERT INTO rooms (room_id, name, project, "
            "centroid, entry_memory_id, visit_count, last_visited) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(room_id) DO UPDATE SET "
            "name=excluded.name, "
            "centroid=excluded.centroid, "
            "entry_memory_id=excluded.entry_memory_id, "
            "visit_count=excluded.visit_count, "
            "last_visited=excluded.last_visited",
            (
                room.room_id,
                room.name,
                room.name,
                (
                    sqlite_vec.serialize_float32(_normalize_embedding(room.centroid))
                    if room.centroid
                    else None
                ),
                room.entry_memory_id,
                room.visit_count,
                room.last_visited,
            ),
        )
        self._conn.commit()
        return room.room_id

    @contextlib.contextmanager
    def tx(self) -> Generator[MemoryStore]:
        """Transaction context manager for batched writes."""
        self._conn.execute("BEGIN")
        try:
            yield self
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    # -- Memory operations ------------------------------------------------

    def append_memory(
        self, memory: Memory, *, embedding: list[float] | None = None
    ) -> str:
        """Append a memory with idempotency guarantee."""
        emb_blob = sqlite_vec.serialize_float32(
            _normalize_embedding(embedding if embedding else memory.embedding)
        )

        self._conn.execute(
            "INSERT INTO memories (memory_id, project, topic_id, room_id, "
            "content, embedding, idempotency_key, embedding_model_id, source_uri, "
            "span, observed_at, importance, temporal_rank, centroid_distance, "
            "valid_from, valid_to, created_at, category, sub_category) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(idempotency_key) DO NOTHING",
            (
                memory.memory_id,
                None,
                None,
                getattr(memory, "room_id", None),
                memory.content,
                emb_blob,
                memory.idempotency_key,
                None,
                getattr(memory, "source_uri", None),
                getattr(memory, "span", None),
                getattr(memory, "observed_at", None),
                getattr(memory, "importance", 0.0),
                getattr(memory, "temporal_rank", 0.0),
                getattr(memory, "centroid_distance", 0.0),
                getattr(memory, "valid_from", None) or datetime.now(UTC).isoformat(),
                getattr(memory, "valid_to", None),
                getattr(memory, "created_at", None) or datetime.now(UTC).isoformat(),
                None,
                None,
            ),
        )

        self._conn.execute(
            "INSERT INTO memories_vec (memory_id, room_id, embedding) VALUES (?, ?, ?)",
            (memory.memory_id, memory.room_id or "", emb_blob),
        )
        self._conn.commit()

        # Rebuild FTS5 contentless index to sync with content table changes
        self._conn.execute("INSERT INTO memories_fts(memories_fts) VALUES('rebuild')")

        return memory.memory_id

    # -- Liveness ---------------------------------------------------------

    @property
    def conn(self) -> sqlite3.Connection:
        """Raw SQLite connection for advanced queries."""
        return self._conn

    def dim(self) -> int:
        return self._dim

    def memory_count(self, *, room_id: str | None = None) -> int:
        """Return the number of memories (optionally scoped to a room)."""
        if room_id is not None:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM memories WHERE room_id = ?",
                (room_id,),
            ).fetchone()
            return int(row[0]) if row else 0
        row = self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()
        return int(row[0]) if row else 0

    def find_memory(self, memory_id: str) -> Memory | None:
        """Look up a single memory by id."""
        row = self._conn.execute(
            "SELECT rowid, room_id, content, embedding, idempotency_key, "
            "temporal_rank, centroid_distance, importance, valid_from, "
            "valid_to, created_at, source_uri, span, observed_at "
            "FROM memories WHERE memory_id = ?",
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

    def rooms_of(self) -> list[Room]:
        """Return all rooms in the store."""
        rows = self._conn.execute(
            "SELECT room_id, name, centroid, entry_memory_id, "
            "visit_count, last_visited FROM rooms"
        ).fetchall()
        return [
            Room(
                room_id=str(row[0]),
                name=row[1],
                centroid=(
                    list(struct.unpack(f"<{self._dim}f", row[2])) if row[2] else None
                ),
                entry_memory_id=row[3],
                visit_count=row[4],
                last_visited=row[5],
            )
            for row in rows
        ]

    def __enter__(self) -> MemoryStore:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def close(self) -> None:
        self._conn.close()

    # -- Search -----------------------------------------------------------

    def search_vectors(
        self,
        query_embedding: list[float],
        *,
        k: int = 10,
        scope: Scope | None = None,
    ) -> list[Hit]:
        """Vector KNN search via sqlite-vec vec0 table."""
        vec_blob = sqlite_vec.serialize_float32(_normalize_embedding(query_embedding))

        base = (
            "SELECT mv.memory_id, 1.0 - mv.distance AS score "
            "FROM memories_vec mv "
            "JOIN memories m ON mv.memory_id = m.memory_id "
            "WHERE mv.embedding MATCH ? AND mv.k = ?"
        )
        params: list[object] = [vec_blob, k * 16]

        if scope is not None:
            if _scope_project(scope):
                base += " AND m.project = ?"
                params.append(_scope_project(scope))
            if _scope_topic(scope):
                base += " AND m.topic_id = ?"
                params.append(_scope_topic(scope))
            if _scope_room(scope):
                base += " AND m.room_id = ?"
                params.append(_scope_room(scope))

        base += " ORDER BY mv.distance ASC LIMIT ?"
        params.append(k)

        rows = self._conn.execute(base, params).fetchall()
        return [
            Hit(memory_id=str(row[0]), score=float(row[1]), rank=i + 1)
            for i, row in enumerate(rows)
        ]

    def search_vectors_exact_scan(
        self,
        query_embedding: list[float],
        *,
        k: int = 10,
        scope: Scope | None = None,
    ) -> list[Hit]:
        """Exact-scan cosine similarity (no vec0)."""
        query_blob = sqlite_vec.serialize_float32(_normalize_embedding(query_embedding))

        base = (
            "SELECT memory_id, cosine_similarity(embedding, ?) AS score "
            "FROM memories "
            "WHERE cosine_similarity(embedding, ?) IS NOT NULL"
        )
        params: list[object] = [query_blob, query_blob]

        if scope is not None:
            if _scope_project(scope):
                base += " AND project = ?"
                params.append(_scope_project(scope))
            if _scope_topic(scope):
                base += " AND topic_id = ?"
                params.append(_scope_topic(scope))
            if _scope_room(scope):
                base += " AND room_id = ?"
                params.append(_scope_room(scope))

        base += " ORDER BY score DESC LIMIT ?"
        params.append(k)

        rows = self._conn.execute(base, params).fetchall()
        return [
            Hit(memory_id=str(row[0]), score=float(row[1]), rank=i + 1)
            for i, row in enumerate(rows)
        ]

    def search_lexical(
        self,
        query: str,
        *,
        k: int = 10,
        scope: Scope | None = None,
    ) -> list[Hit]:
        """Lexical (BM25) search via FTS5.

        Raw queries are first rewritten through :func:`fts5_escape` so
        natural-language questions (``?``, hyphens, quotes, commas,
        parentheses) cannot be misparsed as FTS5 query syntax — a raw
        ``MATCH`` raises ``fts5: syntax error`` on such input. A query
        with no word tokens matches nothing (empty result, no error).

        FTS5 ``rank`` is a negative BM25 score (lower = better), so the
        returned score negates it for the higher-is-better convention
        and rows are ordered best-first.

        Args:
            query: Free-text query for FTS5.
            k: Maximum number of results.
            scope: Optional scoping (project/topic/room filters).

        Returns:
            Ranked hits (highest BM25 relevance first).
        """
        match_query = fts5_escape(query)
        if not match_query:
            return []

        base = (
            "SELECT m.memory_id, -f.rank AS score "
            "FROM memories_fts f "
            "JOIN memories m ON m.rowid = f.rowid "
            "WHERE f.content MATCH ?"
        )
        params: list[object] = [match_query]

        if scope is not None:
            if _scope_project(scope):
                base += " AND m.project = ?"
                params.append(_scope_project(scope))
            if _scope_topic(scope):
                base += " AND m.topic_id = ?"
                params.append(_scope_topic(scope))
            if _scope_room(scope):
                base += " AND m.room_id = ?"
                params.append(_scope_room(scope))

        base += " ORDER BY f.rank ASC LIMIT ?"
        params.append(k)

        rows = self._conn.execute(base, params).fetchall()
        return [
            Hit(memory_id=str(row[0]), score=float(row[1]), rank=i + 1)
            for i, row in enumerate(rows)
        ]
