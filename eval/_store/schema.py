"""Schema definition for the eval store."""

from __future__ import annotations

import sqlite3

from eval._store.types import EMBEDDING_DIM

_SCHEMA_001: str = """\
-- rooms: conceptual clusters of related memories.
CREATE TABLE IF NOT EXISTS rooms (
    room_id            TEXT    PRIMARY KEY,
    name               TEXT    NOT NULL,
    project            TEXT,
    centroid           BLOB,
    entry_memory_id    TEXT,
    visit_count        INTEGER NOT NULL DEFAULT 0,
    last_visited       TEXT,
    created_at         TEXT    NOT NULL DEFAULT (datetime('now'))
);

-- memories: verbatim text with provenance and embedding.
-- idempotency_key is UNIQUE — ON CONFLICT(idempotency_key) DO NOTHING
-- returns the existing rowid (memory_id) on replay.
CREATE TABLE IF NOT EXISTS memories (
    memory_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    room_id            TEXT    NOT NULL REFERENCES rooms(room_id),
    project            TEXT,
    content            TEXT    NOT NULL,
    embedding          BLOB    NOT NULL,
    idempotency_key    TEXT    NOT NULL UNIQUE,
    temporal_rank      REAL    NOT NULL DEFAULT 0.0,
    centroid_distance  REAL    NOT NULL DEFAULT 0.0,
    importance         REAL    NOT NULL DEFAULT 0.0,
    valid_from         TEXT    NOT NULL,
    valid_to           TEXT,
    created_at         TEXT    NOT NULL DEFAULT (datetime('now')),
    source_uri         TEXT,
    span               TEXT,
    observed_at        TEXT
);

-- vec0: vector index for KNN search.  Uses L2 distance (vec0 default).
-- Embeddings are normalized to unit length on write, so L2 on unit
-- vectors is equivalent to cosine similarity (‖a-b‖² = 2-2cos(θ)).
-- This matches the exact-scan fallback which uses cosine similarity.
-- rowid mirrors memories.id.
CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec
    USING vec0 (
        memory_id   INTEGER,
        room_id     TEXT,
        embedding   float[{DIM}]
    );

-- FTS5 contentless: external content = memories.content.
-- Triggers (below) keep this in sync within the same transaction.
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts
    USING fts5(
        content,
        content='memories',
        content_rowid='rowid'
    );

-- Trigger: INSERT — sync FTS5 on new memory.
CREATE TRIGGER IF NOT EXISTS memories_fts_ai
    AFTER INSERT ON memories
BEGIN
    INSERT INTO memories_fts(rowid, content)
    VALUES (new.rowid, new.content);
END;

-- Trigger: UPDATE — sync FTS5 when memory content changes.
CREATE TRIGGER IF NOT EXISTS memories_fts_au
    AFTER UPDATE ON memories
BEGIN
    UPDATE memories_fts SET content = new.content
    WHERE rowid = new.rowid;
END;

-- Trigger: DELETE — remove from FTS5 when memory is deleted.
CREATE TRIGGER IF NOT EXISTS memories_fts_ad
    AFTER DELETE ON memories
BEGIN
    DELETE FROM memories_fts WHERE rowid = old.rowid;
END;
"""


def init_schema(conn: sqlite3.Connection, *, dim: int = EMBEDDING_DIM) -> None:
    """Create Phase-0 schema (migration 001) in *conn*.

    Uses ``executescript`` which handles its own implicit transactions.
    Tables are ``IF NOT EXISTS`` so repeated calls are harmless
    (idempotent).

    Args:
        conn: Open SQLite connection (vec0 must already be loaded).
        dim: Embedding dimension for vec0 table.
    """
    conn.executescript(_SCHEMA_001.replace("{DIM}", str(dim)))
