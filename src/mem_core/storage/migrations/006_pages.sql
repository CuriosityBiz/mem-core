-- Migration 006 — pages table + staleness index (wiki-layer plan §2.2,
-- addendum §12.3, 2026-12-26).
--
-- What this migration does:
--   * Creates the ``pages`` table — the wiki-compiled record kind beside
--     ``memories``: one row per page, keyed by its slug (option A of plan
--     §2.1).  Pages are never embedded and never in ``memories_fts``.
--   * Carries the three routing columns of addendum §12.3
--     (``routed_ids``, ``routed_projects``, ``routed_at``) in this same
--     migration — the addendum supersedes the §2.2 schema before any
--     database carried the first version, so no database ever saw a
--     pages table without them.
--   * Creates ``idx_memories_project_created`` on
--     ``memories(project, created_at)`` — the index both staleness tests
--     of §12.3 read (measured 0.013 ms with that index on a 15,000-row
--     table).
--
-- Design notes (plan §2.2, §12.3, §12.4, §12.5):
--   * NO foreign key from ``pages`` to ``memories``: an atom can be
--     forgotten while a page still cites it; lint reports the dangling
--     citation and the page goes stale (the second §12.3 test).  The
--     reverse chip lookup reads ``pages.atom_ids`` directly (§12.4 A),
--     so nothing has to be kept fresh when an atom is forgotten.
--   * ``page_key`` is a ``layout.slugify`` slug: at most 60 characters
--     (the layout segment cap) and never ``"index"`` (the generated
--     catalog owns that key).  ``PageStore.upsert_page`` enforces the
--     tighter 30-character chip budget of §12.5 on top.
--   * ``atom_ids``, ``scope_terms``, ``routed_ids`` and
--     ``routed_projects`` hold JSON arrays (JSON1 ships with SQLite
--     3.51.2); ``atom_ids`` is the sorted list of FULL memory ids the
--     page cites, ``routed_ids`` the atoms routed at the last routing
--     pass, ``routed_projects`` their distinct projects.
--   * ``atoms_hash`` is the fingerprint of the CITED atoms: sha256 of
--     the newline-joined sorted cited ids (§12.3 keeps it distinct from
--     the routed set — they differ whenever a page cites a subset).
--   * ``routed_at`` is compared against ``memories.created_at`` by the
--     first §12.3 staleness test; write it in the same format
--     (SQLite ``datetime('now')``, UTC) for a correct comparison.
--   * ``body`` is markdown without the Sources section and is NULL until
--     first compiled; ``imported`` is 1 when a row was read back from a
--     cluster (§8); ``compiler`` is ``"wiki-compile/1"`` plus the model
--     id.

CREATE TABLE IF NOT EXISTS pages (
    -- slug: layout.slugify, at most 60 characters, never "index"
    page_key        TEXT PRIMARY KEY,
    -- home project: the project of most cited atoms
    project         TEXT NOT NULL,
    title           TEXT NOT NULL,
    -- one line, at most 240 characters
    summary         TEXT NOT NULL DEFAULT '',
    -- markdown without Sources; NULL until first compiled
    body            TEXT,
    -- JSON array of full memory ids, sorted
    atom_ids        TEXT NOT NULL DEFAULT '[]',
    -- sha256 of the newline-joined sorted cited atom ids
    atoms_hash      TEXT NOT NULL DEFAULT '',
    -- JSON array: the routing query for this page (routing nouns)
    scope_terms     TEXT NOT NULL DEFAULT '[]',
    -- "wiki-compile/1" plus the model id
    compiler        TEXT NOT NULL DEFAULT '',
    -- NULL until first compiled
    compiled_at     TEXT,
    -- 1 when read back from a cluster (§8)
    imported        INTEGER NOT NULL DEFAULT 0,
    -- addendum §12.3: atoms routed at the last routing pass
    routed_ids      TEXT NOT NULL DEFAULT '[]',
    -- addendum §12.3: distinct projects of the routed atoms
    routed_projects TEXT NOT NULL DEFAULT '[]',
    -- addendum §12.3: time of the last routing (compared against
    -- memories.created_at by the staleness test; advance it to clear
    -- the first staleness test — see §12.3)
    routed_at       TEXT
);

-- The index both §12.3 staleness tests read:
--   EXISTS(memories newer than routed_at in any routed_projects)
CREATE INDEX IF NOT EXISTS idx_memories_project_created
    ON memories(project, created_at);