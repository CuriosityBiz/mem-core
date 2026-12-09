-- Migration 003 — Occurrences table.
--
-- Records (memory_id, project, source_uri, observed_at) per occurrence.
-- Content is deduplicated (one row per idempotency_key in memories);
-- occurrences track how the same content was observed across different
-- sources, projects, or times.
--
-- Column design:
--   memory_id     — FK to memories(memory_id), ON DELETE CASCADE.
--   project       — project scope of this observation.
--   source_uri    — source of this observation (nullable).
--   observed_at   — when first observed (nullable, event-ish).
--
-- Unique index uses COALESCE to NULL-safe equality: SQLite treats
-- DISTINCT NULL != NULL, so COALESCE gives deterministic replay
-- idempotency for identical (memory_id, project, '', '').

CREATE TABLE IF NOT EXISTS occurrences (
    memory_id    TEXT    NOT NULL REFERENCES memories(memory_id) ON DELETE CASCADE,
    project      TEXT    NOT NULL,
    source_uri   TEXT,
    observed_at  TEXT
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_occurrences
    ON occurrences (
        memory_id,
        project,
        COALESCE(source_uri, ''),
        COALESCE(observed_at, '')
    );
