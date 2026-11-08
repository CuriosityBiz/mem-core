-- Migration 001 — initial relational schema for tantu_core.
--
-- Tables:
--   topics     — project-scoped topic taxonomy (leaf topic = unique per project).
--   memories   — verbatim content with provenance, embedding, and validity window.
--   strands    — directed edges between memories (near / caused / supersedes).
--
-- Prerequisites: WAL mode, busy_timeout, and foreign_keys are set by the
-- migration runner before this script executes.

-- ── topics ────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS topics (
    topic_id   TEXT    PRIMARY KEY,
    project    TEXT    NOT NULL,
    name       TEXT    NOT NULL,
    category   TEXT,
    sub_category  TEXT,
    created_at TEXT    NOT NULL DEFAULT (datetime('now'))
);

-- ── memories ──────────────────────────────────────────────────────────────
-- idempotency_key is UNIQUE — ON CONFLICT(idempotency_key) DO NOTHING
-- returns the existing memory_id on replay (content-derived key).
CREATE TABLE IF NOT EXISTS memories (
    memory_id            TEXT    PRIMARY KEY,
    project              TEXT    NOT NULL,
    topic_id             TEXT    NOT NULL REFERENCES topics(topic_id),
    content              TEXT    NOT NULL,
    embedding            BLOB    NOT NULL,
    idempotency_key      TEXT    NOT NULL UNIQUE,
    embedding_model_id   TEXT    NOT NULL,
    source_uri           TEXT,
    span                 TEXT,
    observed_at          TEXT,
    importance           REAL    NOT NULL DEFAULT 1.0,
    valid_from           TEXT    NOT NULL,
    valid_to             TEXT,
    created_at           TEXT    NOT NULL DEFAULT (datetime('now')),
    category             TEXT,
    sub_category         TEXT,
    room_id              TEXT    NOT NULL DEFAULT ''
);

-- ── strands ───────────────────────────────────────────────────────────────
-- Directed edges between memories. link_type is one of:
--   near       — semantically close / topical neighbors
--   caused     — causal / temporal ordering (A caused B)
--   supersedes — A replaces B (version history)
CREATE TABLE IF NOT EXISTS strands (
    strand_id  TEXT    PRIMARY KEY,
    source_id  TEXT    NOT NULL REFERENCES memories(memory_id),
    target_id  TEXT    NOT NULL REFERENCES memories(memory_id),
    link_type  TEXT    NOT NULL
        CHECK (link_type IN ('near', 'caused', 'supersedes')),
    weight     REAL    NOT NULL DEFAULT 1.0,
    created_at TEXT    NOT NULL DEFAULT (datetime('now'))
);
