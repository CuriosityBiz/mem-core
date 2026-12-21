-- Migration 005 — single-copy embeddings (plan 2026-12-19 §10, segment L5b).
--
-- Owner decision: stored embeddings live ONLY in Lance.  The canonical
-- ``memories`` table keeps no ``embedding`` BLOB any more; the Lance table
-- (``<db>.lancedb``, owned by LanceDBIndex) is the vector store of record,
-- and the sqlite-vec default engine derives its vec0 table FROM Lance.
--
-- What this migration does:
--   * Rebuilds ``memories`` WITHOUT the ``embedding`` column (SQLite cannot
--     drop a NOT NULL column in place).  Same atomic table-rebuild pattern
--     as migration 002: foreign keys off, BEGIN IMMEDIATE, create/copy/
--     swap/commit, foreign keys back on.
--   * Drops the FTS5 triggers and ``memories_fts`` virtual table before the
--     rebuild (same ownership design as 002): the triggers reference the
--     old ``memories`` table, and ``_ensure_fts5_schema()`` in
--     fts5_index.py recreates + reseeds them on the next connect (its seed
--     step SELECTs ALL rows from memories, so no data is lost).
--   * Drops the legacy ``memories_vec`` vec0 table if present (single-copy
--     doctrine): the default engine's vec0 mirror is DERIVED from the
--     Lance table and recreated on the next open, so a blob-era vec0 table
--     left on disk would be a stale, orphaned copy of the vectors.
--
-- Compatibility cost (plan §10.1, accepted by the owner):
--   * An old database upgraded in place LOSES its stored embedding blobs —
--     the vectors are not copied anywhere by this (pure-SQL) migration.
--     Under the L7 default a pre-upgrade install has NO Lance table (the
--     L5-era rule "upgrade must run after a Lance table exists" is
--     obsolete), so migration 005 simply drops the stored blobs; the
--     vectors are regenerated ONLY by an explicit ``mem-core re-embed``
--     run afterwards (a model call — not automatic, not free).  Until
--     then recall is lexical-only.
--   * ``embedding_model_id`` STAYS (cheap; the ingest compatibility guard
--     and the exchange header read it).
--   * Fresh installs run migrations 001→005 in order and end without the
--     column; 001/002 stay untouched as historical migrations.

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

-- ── 2b. Drop the legacy vec0 mirror (single-copy doctrine) ────────────────
--     The blob-era sqlite-vec table held copies of the embedding blobs.
--     Under single-copy embeddings the vec0 table is a DERIVED mirror of
--     the Lance table and SqliteVecIndex._ensure_schema() recreates it on
--     the next open — a leftover here would be a stale orphan copy.
--     Fresh installs never create it (001-004 have no vec0 table), so the
--     IF EXISTS keeps this a no-op there.
DROP TABLE IF EXISTS memories_vec;

-- ── 3. Drop any prior attempt of the temp table ───────────────────────────
DROP TABLE IF EXISTS memories_new;

-- ── 4. Create new table WITHOUT the embedding column ──────────────────────
CREATE TABLE memories_new (
    memory_id            TEXT    PRIMARY KEY,
    project              TEXT    NOT NULL,
    topic_id             TEXT    NOT NULL REFERENCES topics(topic_id),
    content              TEXT    NOT NULL,
    idempotency_key      TEXT    NOT NULL UNIQUE,
    embedding_model_id   TEXT    NOT NULL,
    source_uri           TEXT,
    span                 TEXT,
    observed_at          TEXT,
    importance           REAL    NOT NULL DEFAULT 1.0,
    event_from           TEXT,
    event_to             TEXT,
    created_at           TEXT    NOT NULL DEFAULT (datetime('now')),
    category             TEXT,
    sub_category         TEXT,
    room_id              TEXT    NOT NULL DEFAULT '',
    expired_at           TEXT
);

-- ── 5. Copy data (every column except the dropped BLOB) ───────────────────
INSERT INTO memories_new
    (memory_id, project, topic_id, content,
     idempotency_key, embedding_model_id, source_uri, span, observed_at,
     importance, event_from, event_to, created_at,
     category, sub_category, room_id, expired_at)
SELECT memory_id, project, topic_id, content,
       idempotency_key, embedding_model_id, source_uri, span, observed_at,
       importance, event_from, event_to, created_at,
       category, sub_category, room_id, expired_at
FROM memories;

-- ── 6. Swap tables ─────────────────────────────────────────────────────────
--     With FK off, this succeeds even if strands/occurrences reference
--     memories.
DROP TABLE memories;
ALTER TABLE memories_new RENAME TO memories;

-- ── 7. Commit the atomic swap ─────────────────────────────────────────────
COMMIT;

-- ── 8. Restore foreign keys ───────────────────────────────────────────────
--     Must be after COMMIT — PRAGMA is a no-op inside a transaction.
PRAGMA foreign_keys = ON;