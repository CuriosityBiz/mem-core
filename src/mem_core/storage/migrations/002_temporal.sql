-- Migration 002 — Temporal schema: rename event_from/to from valid_from/to,
--               add expired_at, make event_from NULL-able.
--
-- Spec:
--   * event_from ← valid_from  (renamed to NULL-able; existing rows backfilled NULL)
--   * event_to   ← valid_to   (renamed, nullable, values preserved)
--   * expired_at ← new column (NULL for all existing rows)
--
-- FTS5 ownership design: This migration drops FTS5 triggers and the
-- memories_fts virtual table but does NOT recreate them.  Ownership
-- stays entirely with _ensure_fts5_schema() in fts5_index.py, which
-- recreates the table and seeds it with existing rows on first attach
-- after the table is missing.  This eliminates the dual-ownership
-- problem (two independent paths creating memories_fts) and guarantees
-- that rebuilt memories rows are present in the FTS index immediately
-- on next connect — _ensure_fts5_schema's seed step SELECTs ALL rows
-- from memories, so no data is lost.
--
-- Atomic table-rebuild procedure (classic SQLite pattern):
--   1. Turn OFF foreign keys BEFORE BEGIN (SQLite PRAGMA foreign_keys
--      is a no-op inside a transaction; the migration runner sets it
--      ON before executescript, so we must turn it off again).
--   2. BEGIN IMMEDIATE — makes this a single-transaction swap.
--   3. Drop old FTS5 triggers and table (no FK children — they reference
--      memories but are not referenced by any table).
--   4. Create memories_new, copy data, swap tables.
--   5. COMMIT — the entire rebuild is one atomic unit.
--   6. Restore foreign_keys = ON (after COMMIT so it takes effect).
--
-- Failure safety: If any step fails mid-transaction, SQLite auto-rolls
-- back the BEGIN/COMMIT block.  The original memories table and all its
-- data (including strands references) are fully preserved.  The ledger
-- runner only records the migration after a successful COMMIT, so a
-- failed migration never corrupts state.

-- ── 0. Turn off foreign keys ──────────────────────────────────────────────
--     MUST be before BEGIN — PRAGMA foreign_keys is a no-op inside a
--     transaction.  The runner sets foreign_keys=ON before executescript,
--     so we must turn it off again here.
PRAGMA foreign_keys = OFF;

-- ── 1. Begin atomic transaction ───────────────────────────────────────────
BEGIN IMMEDIATE;

-- ── 2. Drop FTS5 triggers and virtual table ───────────────────────────────
--     Dropped here but NOT recreated — ownership stays with
--     _ensure_fts5_schema() in fts5_index.py which will recreate + seed
--     the table on next connect (seed step SELECTs ALL existing rows).
DROP TRIGGER IF EXISTS memories_fts_ad;
DROP TRIGGER IF EXISTS memories_fts_au;
DROP TRIGGER IF EXISTS memories_fts_ai;
DROP TABLE IF EXISTS memories_fts;

-- ── 3. Drop any prior attempt of the temp table ───────────────────────────
DROP TABLE IF EXISTS memories_new;

-- ── 4. Create new table with renamed / new columns ─────────────────────────
CREATE TABLE memories_new (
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
    event_from           TEXT,        -- renamed from valid_from, NULL-able
    event_to             TEXT,        -- renamed from valid_to (nullable)
    created_at           TEXT    NOT NULL DEFAULT (datetime('now')),
    category             TEXT,
    sub_category         TEXT,
    room_id              TEXT    NOT NULL DEFAULT '',
    expired_at           TEXT         -- new column
);

-- ── 5. Copy data ───────────────────────────────────────────────────────────
--     * event_from = NULL (backfill unknown, not old valid_from values)
--     * event_to   = valid_to    (preserve old validity end dates)
--     * expired_at = NULL       (new column)
INSERT INTO memories_new
    (memory_id, project, topic_id, content, embedding,
     idempotency_key, embedding_model_id, source_uri, span, observed_at,
     importance, event_from, event_to, created_at,
     category, sub_category, room_id, expired_at)
SELECT memory_id, project, topic_id, content, embedding,
       idempotency_key, embedding_model_id, source_uri, span, observed_at,
       importance, NULL, valid_to, created_at,
       category, sub_category, room_id, NULL
FROM memories;

-- ── 6. Swap tables ─────────────────────────────────────────────────────────
--     With FK off, this succeeds even if strands references exist.
DROP TABLE memories;
ALTER TABLE memories_new RENAME TO memories;

-- ── 7. Commit the atomic swap ─────────────────────────────────────────────
COMMIT;

-- ── 8. Restore foreign keys ───────────────────────────────────────────────
--     Must be after COMMIT — PRAGMA is a no-op inside a transaction.
PRAGMA foreign_keys = ON;
