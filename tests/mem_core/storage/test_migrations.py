"""Tests for the migration runner and migration-1 schema.

Gates verified here:

1. **Schema shape** — ``.schema`` shows ``topics``, ``memories``, ``strands``
   with expected columns (no vec0, no FTS5, no rooms, no triggers).
2. **Pragmas** — ``journal_mode = wal``, ``foreign_keys = on``, ``busy_timeout`` set.
3. **UNIQUE(idempotency_key)** — enforced at schema level.
4. **embedding_model_id** column present on ``memories``.
5. **room_id** compat column present (drives nothing).
6. **Duplicate insert is a no-op** — idempotent via ``ON CONFLICT``.
7. **Re-run safe** — calling ``apply_migrations`` twice on the same DB is
   a no-op (second call returns empty list).
8. **FK enforced** — inserting a memory referencing a missing topic fails.
9. **OS file lock** — ``.migration.lock`` is created and serialises
   concurrent ``apply_migrations`` calls on file-based DBs.
10. **Concurrent second-apply is safe** — after one process applies 002,
    a second process calling ``apply_migrations`` against the same file
    sees 002 as already recorded and returns a no-op (zero failures).
11. **Single-copy migration (005)** — a pre-L5b DB (blob era) migrates to
    the single-copy schema: the ``embedding`` column is dropped, the legacy
    ``memories_vec`` vec0 table is dropped (single-copy doctrine — the
    mirror derives from Lance and is recreated on the next open), rows
    survive, and the store opens and works afterwards with NO model call
    (the migration is pure SQL; ``RelationalStore`` takes no embedder).
"""

from __future__ import annotations

import asyncio
import multiprocessing
import shutil
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from mem_core.storage import migrations
from mem_core.storage.migrations import _MIGRATIONS_TABLE, apply_migrations
from mem_core.storage.relational_store import _FIND_STRANDS_FOR, RelationalStore
from mem_core.types import Memory

# ── helpers ───────────────────────────────────────────────────────────────


def _open_test_conn() -> sqlite3.Connection:
    """Open a fresh in-memory SQLite connection with FKs off by default.

    FK enforcement is checked *after* migrations apply the pragma.

    Returns:
        Fresh in-memory connection.
    """
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    return conn


# ── pragmas ───────────────────────────────────────────────────────────────


def test_journal_mode_is_wal() -> None:
    """journal_mode must be WAL on a file-based connection after migrations."""
    import os

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    try:
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        apply_migrations(conn)
        result = conn.execute("PRAGMA journal_mode").fetchone()
        assert result[0] == "wal", f"expected 'wal', got {result[0]}"
        conn.close()
    finally:
        for ext in ("", "-wal", "-shm"):
            p = path + ext
            if os.path.exists(p):
                os.unlink(p)


def test_busy_timeout_set() -> None:
    """busy_timeout must be non-zero after migrations apply."""
    conn = _open_test_conn()
    try:
        apply_migrations(conn)
        result = conn.execute("PRAGMA busy_timeout").fetchone()
        assert result[0] is not None and result[0] > 0
    finally:
        conn.close()


def test_foreign_keys_enabled() -> None:
    """foreign_keys pragma must be ON after migrations apply."""
    conn = _open_test_conn()
    try:
        apply_migrations(conn)
        result = conn.execute("PRAGMA foreign_keys").fetchone()
        assert result[0] == 1
    finally:
        conn.close()


# ── FK enforcement ───────────────────────────────────────────────────────


def test_fk_enforces_topics_reference() -> None:
    """Inserting a memory with a non-existent topic_id must fail."""
    conn = _open_test_conn()
    try:
        apply_migrations(conn)
        # FK pragma is ON from apply_migrations.
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO memories
                    (memory_id, project, topic_id, content,
                     idempotency_key, embedding_model_id, event_from)
                VALUES
                    ('mem-missing-topic', 'proj', 'no-such-topic',
                     'hello', 'idem-key', 'model', NULL)
                """
            )
    finally:
        conn.close()


def test_fk_allows_valid_topics_reference() -> None:
    """Inserting a memory with an existing topic_id must succeed."""
    conn = _open_test_conn()
    try:
        apply_migrations(conn)
        conn.execute(
            """
            INSERT INTO topics (topic_id, project, name)
            VALUES ('t1', 'proj', 'Test Topic')
            """
        )
        conn.execute(
            """
            INSERT INTO memories
                (memory_id, project, topic_id, content,
                 idempotency_key, embedding_model_id, event_from)
            VALUES
                ('mem-1', 'proj', 't1', 'hello',
                 'idem-key', 'model', NULL)
            """
        )
    finally:
        conn.close()


# ── schema shape ─────────────────────────────────────────────────────────


def test_schema_has_topics() -> None:
    """.schema output must contain a topics table."""
    conn = _open_test_conn()
    try:
        apply_migrations(conn)
        tables = {
            row[1]
            for row in conn.execute(
                "SELECT type, name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert "topics" in tables
    finally:
        conn.close()


def test_schema_has_memories() -> None:
    """.schema output must contain a memories table."""
    conn = _open_test_conn()
    try:
        apply_migrations(conn)
        tables = {
            row[1]
            for row in conn.execute(
                "SELECT type, name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert "memories" in tables
    finally:
        conn.close()


def test_schema_has_strands() -> None:
    """.schema output must contain a strands table."""
    conn = _open_test_conn()
    try:
        apply_migrations(conn)
        tables = {
            row[1]
            for row in conn.execute(
                "SELECT type, name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert "strands" in tables
    finally:
        conn.close()


def test_schema_no_vec0() -> None:
    """.schema must NOT contain a vec0 virtual table."""
    conn = _open_test_conn()
    try:
        apply_migrations(conn)
        tables = {
            row[1]
            for row in conn.execute(
                "SELECT type, name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert "memories_vec" not in tables
    finally:
        conn.close()


def test_schema_no_fts5() -> None:
    """No FTS5 table after migrations — FTS5 is owned by _ensure_fts5_schema
    in fts5_index.py, not by the migration scripts.

    Migration 002 drops the FTS5 triggers and virtual table but does NOT
    recreate them; ownership stays with _ensure_fts5_schema() which
    recreates + seeds on first attach (eliminating dual-ownership).
    """
    conn = _open_test_conn()
    try:
        apply_migrations(conn)
        tables = {
            row[1]
            for row in conn.execute(
                "SELECT type, name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        # FTS5 is NOT created by migrations — owned by _ensure_fts5_schema()
        assert "memories_fts" not in tables, (
            "FTS5 should not exist after migrations; it is created on attach"
        )
    finally:
        conn.close()


def test_schema_no_rooms() -> None:
    """.schema must NOT contain a rooms table."""
    conn = _open_test_conn()
    try:
        apply_migrations(conn)
        tables = {
            row[1]
            for row in conn.execute(
                "SELECT type, name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert "rooms" not in tables
    finally:
        conn.close()


def test_schema_no_triggers() -> None:
    """No FTS5 triggers after migrations — triggers are owned by
    _ensure_fts5_schema in fts5_index.py, not by the migration scripts.

    Migration 002 drops the FTS5 triggers but does NOT recreate them;
    ownership stays with _ensure_fts5_schema() which recreates them on
    first attach (eliminating dual-ownership).
    """
    conn = _open_test_conn()
    try:
        apply_migrations(conn)
        triggers = {
            row[1]
            for row in conn.execute(
                "SELECT type, name FROM sqlite_master WHERE type='trigger'"
            ).fetchall()
        }
        # No triggers from migrations — FTS5 triggers are created by
        # _ensure_fts5_schema() on attach, not by the migration.
        assert triggers == set(), (
            f"Expected no triggers after migrations; got {triggers}"
        )
    finally:
        conn.close()


def test_topics_columns() -> None:
    """topics table must have the expected columns."""
    conn = _open_test_conn()
    try:
        apply_migrations(conn)
        cols = {row[1] for row in conn.execute("PRAGMA table_info(topics)").fetchall()}
        expected = {
            "topic_id",
            "project",
            "name",
            "category",
            "sub_category",
            "created_at",
        }
        assert expected.issubset(cols), f"missing: {expected - cols}"
    finally:
        conn.close()


def test_memories_columns() -> None:
    """memories table columns include
    embedding_model_id, room_id, and temporal columns.

    Single-copy embeddings (plan §10, L5b): migration 005 rebuilds the
    table WITHOUT the ``embedding`` blob column — the store carries no
    vectors; the Lance table is the vector store of record.
    """
    conn = _open_test_conn()
    try:
        apply_migrations(conn)
        cols = {
            row[1] for row in conn.execute("PRAGMA table_info(memories)").fetchall()
        }
        expected = {
            "memory_id",
            "project",
            "topic_id",
            "content",
            "idempotency_key",
            "embedding_model_id",
            "source_uri",
            "span",
            "observed_at",
            "importance",
            "event_from",  # renamed from valid_from (2.1)
            "event_to",  # renamed from valid_to (2.1)
            "created_at",
            "category",
            "sub_category",
            "room_id",
            "expired_at",  # new column (2.1)
        }
        assert expected.issubset(cols), f"missing: {expected - cols}"
        assert "embedding" not in cols, (
            "migration 005 must drop the embedding blob column "
            "(single-copy embeddings, plan §10)"
        )
    finally:
        conn.close()


def test_pre_l5b_db_migrates_to_single_copy(tmp_path: Path) -> None:
    """A pre-L5b DB (blob era) opens under 005 — no model call, data intact.

    Single-copy embeddings (plan §10, L5b): simulate an old database by
    applying only migrations 001-004 and seeding a memory WITH its
    embedding blob AND the legacy ``memories_vec`` vec0 table the blob-era
    sqlite-vec backend left in the canonical DB, then run the real runner.
    Migration 005 rebuilds ``memories`` without the blob column and drops
    the legacy vec0 table (the mirror derives from Lance and is recreated
    on the next open); the row survives, the store opens and works
    afterwards, and NO model call happens anywhere — the migration is pure
    SQL and ``RelationalStore`` takes no embedder.
    """
    import sqlite_vec

    db_path = str(tmp_path / "old.db")
    conn = sqlite3.connect(db_path)
    try:
        # Phase 1 — old schema: only 001-004 applied, blob column present.
        orig_discover = migrations._discover_migrations
        with patch.object(
            migrations,
            "_discover_migrations",
            lambda: [name for name in orig_discover() if name < "005"],
        ):
            applied = apply_migrations(conn)
        assert len(applied) == 4, f"expected 001-004, got {applied}"
        cols = {row[1] for row in conn.execute("PRAGMA table_info(memories)")}
        assert "embedding" in cols
        conn.execute(
            "INSERT INTO topics (topic_id, project, name) VALUES ('t1', 'p', 'T')"
        )
        conn.execute(
            """
            INSERT INTO memories
                (memory_id, project, topic_id, content, embedding,
                 idempotency_key, embedding_model_id)
            VALUES ('old-1', 'p', 't1', 'legacy row', X'00010203',
                    'idem-old', 'fake')
            """
        )
        # The blob-era sqlite-vec backend left a vec0 mirror table in the
        # canonical DB (sqlite-vec is a core dependency — always loadable).
        conn.enable_load_extension(True)
        try:
            conn.load_extension(sqlite_vec.loadable_path())
        finally:
            conn.enable_load_extension(False)
        conn.execute(
            "CREATE VIRTUAL TABLE memories_vec USING vec0("
            "  memory_id TEXT PRIMARY KEY, embedding float[1])"
        )
        conn.commit()

        # Phase 2 — the real runner now sees 005 (and 006, the pages
        # table of the wiki layer) outstanding.
        executed = apply_migrations(conn)
        assert executed == ["005_drop_embedding.sql", "006_pages.sql"], (
            f"expected 005 and 006 to run, got {executed}"
        )
        cols = {row[1] for row in conn.execute("PRAGMA table_info(memories)")}
        assert "embedding" not in cols
        # Single-copy doctrine: 005 also drops the legacy vec0 mirror so no
        # stale blob-era copy survives on disk (it derives from Lance and
        # SqliteVecIndex._ensure_schema recreates it on the next open).
        tables = {
            row[1]
            for row in conn.execute(
                "SELECT type, name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert "memories_vec" not in tables, (
            "migration 005 must drop the legacy memories_vec table"
        )
        rows = conn.execute(
            "SELECT memory_id, content, embedding_model_id FROM memories"
        ).fetchall()
        assert rows == [("old-1", "legacy row", "fake")], (
            "the pre-existing row must survive the table rebuild"
        )
    finally:
        conn.close()

    # Phase 3 — the store opens the migrated DB and works.  No model call:
    # RelationalStore takes no embedder and the migration was pure SQL.
    with closing(RelationalStore(db_path)) as store:
        found = asyncio.run(store.find_memory("old-1"))
        assert found is not None
        assert found.content == "legacy row"
        assert found.embedding is None, (
            "single copy: the store carries no vectors to read back"
        )
        assert asyncio.run(store.embedding_state()) == "fake"
        # Fresh writes need no embedding blob.
        new_id = asyncio.run(
            store.append(
                Memory(
                    memory_id="new-1",
                    project="p",
                    topic_id="t1",
                    content="new row",
                    embedding=None,
                    idempotency_key="idem-new",
                    embedding_model_id="fake",
                )
            )
        )
        assert new_id == "new-1"
        assert store.counts()["memories"] == 2


def test_strands_columns() -> None:
    """strands table must have the expected columns."""
    conn = _open_test_conn()
    try:
        apply_migrations(conn)
        cols = {row[1] for row in conn.execute("PRAGMA table_info(strands)").fetchall()}
        expected = {
            "strand_id",
            "source_id",
            "target_id",
            "link_type",
            "weight",
            "created_at",
        }
        assert expected.issubset(cols), f"missing: {expected - cols}"
    finally:
        conn.close()


# ── idempotency ───────────────────────────────────────────────────────────


def test_duplicate_insert_is_noop() -> None:
    """INSERT with a duplicate idempotency_key must be a no-op.

    Memory id is content-derived (same hash → same id), so a replay
    sends the same memory_id and idempotency_key.
    """
    conn = _open_test_conn()
    try:
        apply_migrations(conn)
        # Insert a topic first (FK constraint).
        conn.execute(
            "INSERT INTO topics (topic_id, project, name) VALUES ('t1', 'proj', 'Test')"
        )
        # First insert.
        conn.execute(
            """
            INSERT INTO memories
                (memory_id, project, topic_id, content,
                 idempotency_key, embedding_model_id, event_from)
            VALUES
                ('mem-1', 'proj', 't1', 'hello',
                 'idem-key', 'model', NULL)
            """
        )
        # Replay — same memory_id and idempotency_key → no-op (ON CONFLICT DO NOTHING).
        conn.execute(
            """
            INSERT OR IGNORE INTO memories
                (memory_id, project, topic_id, content,
                 idempotency_key, embedding_model_id, event_from)
            VALUES
                ('mem-1', 'proj', 't1', 'hello',
                 'idem-key', 'model', NULL)
            """
        )
        conn.commit()
        count = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        assert count == 1
    finally:
        conn.close()


def test_unique_idempotency_key_enforced() -> None:
    """UNIQUE(idempotency_key) constraint must be in the schema.

    SQLite creates an implicit UNIQUE index for each UNIQUE column
    constraint.  We verify it exists via index_list + index_info.
    """
    conn = _open_test_conn()
    try:
        apply_migrations(conn)
        for idx_row in conn.execute("PRAGMA index_list(memories)").fetchall():
            idx_name = idx_row[1]
            unique_flag = idx_row[2]
            cols = {
                c[2] for c in conn.execute(f"PRAGMA index_info({idx_name})").fetchall()
            }
            if "idempotency_key" in cols and unique_flag:
                return
        pytest.fail("no UNIQUE index on idempotency_key")
    finally:
        conn.close()


def test_migration_rerun_safe() -> None:
    """Calling apply_migrations twice returns empty list on second call."""
    conn = _open_test_conn()
    try:
        first_run = apply_migrations(conn)
        assert len(first_run) > 0, "first run should execute migrations"
        second_run = apply_migrations(conn)
        assert second_run == [], f"second run should be empty, got {second_run}"
    finally:
        conn.close()


def test_schema_after_rerun() -> None:
    """Schema is unchanged after re-running migrations."""
    conn = _open_test_conn()
    try:
        apply_migrations(conn)
        tables_first = {
            row[1]
            for row in conn.execute(
                "SELECT type, name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        apply_migrations(conn)
        tables_second = {
            row[1]
            for row in conn.execute(
                "SELECT type, name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert tables_first == tables_second
    finally:
        conn.close()


def test_strand_link_type_check() -> None:
    """strands link_type must be one of near/caused/supersedes."""
    conn = _open_test_conn()
    try:
        apply_migrations(conn)
        conn.execute(
            "INSERT INTO topics (topic_id, project, name) VALUES ('t1', 'proj', 'Test')"
        )
        mem_cols = (
            "memory_id, project, topic_id, content, "
            "idempotency_key, "
            "embedding_model_id, event_from"
        )
        conn.execute(
            f"INSERT INTO memories ({mem_cols}) "
            "VALUES ('m1', 'proj', 't1', 'a', "
            "'k1', 'm', NULL)"
        )
        conn.execute(
            f"INSERT INTO memories ({mem_cols}) "
            "VALUES ('m2', 'proj', 't1', 'b', "
            "'k2', 'm', NULL)"
        )
        # Valid link type — must succeed.
        conn.execute(
            """
            INSERT INTO strands (strand_id, source_id, target_id, link_type, weight)
            VALUES ('s1', 'm1', 'm2', 'near', 1.0)
            """
        )
        # Invalid link type — must fail.
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO strands (strand_id, source_id, target_id, link_type, weight)
                VALUES ('s2', 'm1', 'm2', 'broken', 1.0)
                """
            )
    finally:
        conn.close()


def test_embedding_model_id_not_null() -> None:
    """embedding_model_id must be NOT NULL in the memories schema."""
    conn = _open_test_conn()
    try:
        apply_migrations(conn)
        cols = conn.execute("PRAGMA table_info(memories)").fetchall()
        col_map = {c[1]: c for c in cols}
        not_null_ok = col_map["embedding_model_id"][3]  # nullable column (3=notnull)
        assert not_null_ok == 1, "embedding_model_id must be NOT NULL"
    finally:
        conn.close()


def test_room_id_exists() -> None:
    """room_id column exists on memories (compat, drives nothing)."""
    conn = _open_test_conn()
    try:
        apply_migrations(conn)
        cols = {
            row[1] for row in conn.execute("PRAGMA table_info(memories)").fetchall()
        }
        assert "room_id" in cols
    finally:
        conn.close()


# ── migration failure injection ───────────────────────────────────────────


def test_failed_migration_not_recorded(tmp_path: Path) -> None:
    """Failed migration is NOT recorded in _migrations after crash-inject.

    Monkey-patches ``_discover_migrations`` to return a list of real
    migration files with the last one replaced by bad SQL.  Calls
    ``apply_migrations`` — it must raise on the bad migration and
    must NOT record it in ``_migrations``.
    """
    import mem_core.storage.migrations as mig_mod

    src_dir = tmp_path / "src_migrations"
    src_dir.mkdir()

    # Copy the real migration SQL files to tmp_path.
    real_dir = (
        Path(__file__).resolve().parent.parent.parent.parent
        / "src"
        / "mem_core"
        / "storage"
        / "migrations"
    )
    for sql_file in sorted(real_dir.glob("*.sql")):
        shutil.copy2(sql_file, src_dir)

    # Replace the last migration file with bad SQL.
    files_list = sorted(src_dir.glob("*.sql"))
    assert len(files_list) > 0, "no migration files to corrupt"
    bad_file = files_list[-1]
    bad_file.write_bytes(b"INVALID SQL THAT WILL NEVER PARSE;")
    bad_file_name = bad_file.name

    # Patch _discover_migrations to return our temp files.
    orig_discover = mig_mod._discover_migrations

    def _fake_discover() -> list[str]:
        return sorted(f.name for f in sorted(src_dir.glob("*.sql")))

    # Patch importlib.resources.files to serve our bad file's content.
    import importlib.resources

    real_files_fn = importlib.resources.files

    class _TmpDirTraversable:
        def __init__(self, d: Path) -> None:
            self._dir = d
            self._key = ""  # last joinpath key

        def iterdir(self) -> list[_TmpDirTraversable]:
            return [self]

        def joinpath(self, key: str) -> _TmpDirTraversable:
            self._key = key
            return self

        def is_file(self) -> bool:
            return True

        def read_bytes(self) -> bytes:
            # Return the actual file matching the requested key.
            return (self._dir / self._key).read_bytes()

    def fake_files(pkg: str) -> importlib.resources.abc.Traversable:
        if pkg == "mem_core.storage.migrations":
            return _TmpDirTraversable(src_dir)  # type: ignore[return-value]
        return real_files_fn(pkg)

    importlib.resources.files = fake_files  # type: ignore[assignment]

    orig_discover = mig_mod._discover_migrations
    try:
        mig_mod._discover_migrations = _fake_discover

        conn = _open_test_conn()
        try:
            # Run migrations — should raise on the bad last migration.
            with pytest.raises(sqlite3.OperationalError):
                mig_mod.apply_migrations(conn)

            # Check _migrations table: the bad migration should NOT be
            # recorded (INSERT happens AFTER executescript now).
            migrated = set(
                row[0]
                for row in conn.execute(
                    f"SELECT file_name FROM {_MIGRATIONS_TABLE}"
                ).fetchall()
            )
            assert bad_file_name not in migrated, (
                f"bad migration {bad_file_name} was recorded in _migrations"
            )
        finally:
            conn.close()
    finally:
        importlib.resources.files = real_files_fn
        mig_mod._discover_migrations = orig_discover


def test_good_rerun_after_failure(tmp_path: Path) -> None:
    """A subsequent good re-run works after a failed migration.

    After the bad migration is NOT recorded, we should be able to
    re-run with only good migration files and have them apply.
    """
    import mem_core.storage.migrations as mig_mod

    src_dir = tmp_path / "src_migrations"
    src_dir.mkdir()

    real_dir = (
        Path(__file__).resolve().parent.parent.parent.parent
        / "src"
        / "mem_core"
        / "storage"
        / "migrations"
    )
    for sql_file in sorted(real_dir.glob("*.sql")):
        shutil.copy2(sql_file, src_dir)

    # Replace the last migration file with bad SQL.
    files_list = sorted(src_dir.glob("*.sql"))
    assert len(files_list) > 0, "no migration files to corrupt"
    bad_file = files_list[-1]
    bad_file.write_bytes(b"INVALID SQL THAT WILL NEVER PARSE;")
    bad_file_name = bad_file.name

    def _fake_discover() -> list[str]:
        return sorted(f.name for f in sorted(src_dir.glob("*.sql")))

    import importlib.resources

    real_files_fn = importlib.resources.files

    # Patch _discover_migrations.
    orig_discover = mig_mod._discover_migrations

    class _TmpDirTraversable:
        def __init__(self, d: Path) -> None:
            self._dir = d
            self._key = ""  # last joinpath key

        def iterdir(self) -> list[_TmpDirTraversable]:
            return [self]

        def joinpath(self, key: str) -> _TmpDirTraversable:
            self._key = key
            return self

        def is_file(self) -> bool:
            return True

        def read_bytes(self) -> bytes:
            # Return the actual file matching the requested key.
            return (self._dir / self._key).read_bytes()

    def fake_files(pkg: str) -> importlib.resources.abc.Traversable:
        if pkg == "mem_core.storage.migrations":
            return _TmpDirTraversable(src_dir)  # type: ignore[return-value]
        return real_files_fn(pkg)

    importlib.resources.files = fake_files  # type: ignore[assignment]
    mig_mod._discover_migrations = _fake_discover

    try:
        conn = _open_test_conn()
        try:
            # With bad SQL present, apply_migrations must raise.
            with pytest.raises(sqlite3.OperationalError):
                mig_mod.apply_migrations(conn)

            # The bad file is NOT recorded in _migrations.
            migrated = set(
                row[0]
                for row in conn.execute(
                    f"SELECT file_name FROM {_MIGRATIONS_TABLE}"
                ).fetchall()
            )
            assert bad_file_name not in migrated

            # Now fix the file with real SQL.
            real_sql = (real_dir / bad_file_name).read_bytes()
            bad_file.write_bytes(real_sql)

            # Re-run — should succeed and record all migrations.
            executed = mig_mod.apply_migrations(conn)
            assert len(executed) > 0, "good migrations should have been applied"

            # Verify the _migrations table has all files.
            migrated = set(
                row[0]
                for row in conn.execute(
                    f"SELECT file_name FROM {_MIGRATIONS_TABLE}"
                ).fetchall()
            )
            expected_files = set(f.name for f in sorted(src_dir.glob("*.sql")))
            assert migrated == expected_files, (
                f"expected {expected_files}, got {migrated}"
            )
        finally:
            conn.close()
    finally:
        importlib.resources.files = real_files_fn
        mig_mod._discover_migrations = orig_discover


# ── concurrency lock ──────────────────────────────────────────────────────


def test_migration_lock_file_exists(tmp_path: Path) -> None:
    """Applying migrations on a file DB creates a .migration.lock sidecar."""
    db = tmp_path / "test.lockfile.db"
    conn = sqlite3.connect(str(db))
    try:
        apply_migrations(conn)
    finally:
        conn.close()
    assert (tmp_path / "test.lockfile.db.migration.lock").exists()


def test_migration_rerun_safe_with_lock_file(tmp_path: Path) -> None:
    """Re-running after migration applies is a no-op — lock file stays."""
    db = tmp_path / "test.rerun.db"
    conn = sqlite3.connect(str(db))
    try:
        first = apply_migrations(conn)
        assert len(first) > 0
        second = apply_migrations(conn)
        assert second == []
    finally:
        conn.close()


def _concurrent_migration_target(
    db_path: str,
    result_queue: multiprocessing.Queue[dict[str, object]],
) -> None:
    """Worker subprocess: open a fresh connection and call apply_migrations."""
    errors: list[str] = []
    try:
        conn = sqlite3.connect(db_path)
        apply_migrations(conn)
        conn.close()
    except Exception as exc:
        errors.append(str(exc))
    result_queue.put({"ok": len(errors) == 0, "errors": errors})


def test_concurrent_applications_are_safe(tmp_path: Path) -> None:
    """Two processes opening the same DB → second sees 002 as applied.

    This is the deterministic regression test for the check-then-apply race
    (reviewer r2 finding: MEDIUM blocking).
    """
    db = tmp_path / "test.concurrent.db"
    # Pre-seed: one connection applies 002 so the second process finds it
    # already recorded.
    c0 = sqlite3.connect(str(db))
    apply_migrations(c0)
    c0.close()

    # Now open two fresh processes against the same file simultaneously.
    queue: multiprocessing.Queue[dict[str, object]] = multiprocessing.Queue()
    processes = []
    for _ in range(2):
        p = multiprocessing.Process(
            target=_concurrent_migration_target,
            args=(str(db), queue),
        )
        p.start()
        processes.append(p)

    for p in processes:
        p.join(timeout=15)
        assert p.exitcode == 0, f"subprocess exited {p.exitcode}"

    results = [queue.get(timeout=5) for _ in range(2)]
    for r in results:
        assert r["ok"], f"subprocess failed: {r['errors']}"


# ── Migration 2.3: occurrences table ──────────────────────────────────────


def test_occurrences_table_exists() -> None:
    """Migration 003 creates the occurrences table."""
    conn = _open_test_conn()
    try:
        apply_migrations(conn)
        tables = {
            row[1]
            for row in conn.execute(
                "SELECT type, name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert "occurrences" in tables
    finally:
        conn.close()


def test_occurrences_columns() -> None:
    """occurrences table has the expected columns."""
    conn = _open_test_conn()
    try:
        apply_migrations(conn)
        cols = {
            row[1] for row in conn.execute("PRAGMA table_info(occurrences)").fetchall()
        }
        expected = {"memory_id", "project", "source_uri", "observed_at"}
        assert expected.issubset(cols), f"missing: {expected - cols}"
    finally:
        conn.close()


def test_occurrences_fk_to_memories() -> None:
    """occurrences.memory_id has FK → memories(memory_id)."""
    conn = _open_test_conn()
    try:
        apply_migrations(conn)
        # Insert a memory.
        conn.execute(
            "INSERT INTO topics (topic_id, project, name) VALUES ('t1', 'p', 'T')"
        )
        conn.execute(
            """
            INSERT INTO memories
                (memory_id, project, topic_id, content,
                 idempotency_key, embedding_model_id, event_from)
            VALUES
                ('mem-1', 'p', 't1', 'hello',
                 'idem-1', 'model', NULL)
            """
        )
        # FK violation: memory_id not in memories.
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO occurrences (memory_id, project)
                VALUES ('nonexistent', 'p')
                """
            )
    finally:
        conn.close()


def test_occurrences_unique_index_coalesce_nulls() -> None:
    """UNIQUE index with COALESCE makes NULL source_uri/observed_at idempotent.

    Same memory_id + project + NULL source_uri + NULL observed_at
    must be a no-op (no duplicate rows).
    """
    conn = _open_test_conn()
    try:
        apply_migrations(conn)
        conn.execute(
            "INSERT INTO topics (topic_id, project, name) VALUES ('t1', 'p', 'T')"
        )
        conn.execute(
            """
            INSERT INTO memories
                (memory_id, project, topic_id, content,
                 idempotency_key, embedding_model_id, event_from)
            VALUES
                ('mem-1', 'p', 't1', 'hello', 'idem-1', 'model', NULL)
            """
        )
        # First occurrence: NULLs.
        conn.execute(
            "INSERT INTO occurrences (memory_id, project, source_uri, observed_at)"
            " VALUES ('mem-1', 'p', NULL, NULL)"
        )
        # Replay: same NULLs → no-op.
        conn.execute(
            "INSERT OR IGNORE INTO occurrences"
            " (memory_id, project, source_uri, observed_at)"
            " VALUES ('mem-1', 'p', NULL, NULL)"
        )
        conn.commit()
        count = conn.execute("SELECT COUNT(*) FROM occurrences").fetchone()[0]
        assert count == 1
    finally:
        conn.close()


def test_occurrences_different_source_uri_distinct() -> None:
    """Same memory_id + project but different source_uri → distinct rows."""
    conn = _open_test_conn()
    try:
        apply_migrations(conn)
        conn.execute(
            "INSERT INTO topics (topic_id, project, name) VALUES ('t1', 'p', 'T')"
        )
        conn.execute(
            """
            INSERT INTO memories
                (memory_id, project, topic_id, content,
                 idempotency_key, embedding_model_id, event_from)
            VALUES
                ('mem-1', 'p', 't1', 'hello', 'idem-1', 'model', NULL)
            """
        )
        conn.execute(
            "INSERT INTO occurrences (memory_id, project, source_uri, observed_at)"
            " VALUES ('mem-1', 'p', 'uri-a', '2024-01-01')"
        )
        conn.execute(
            "INSERT INTO occurrences (memory_id, project, source_uri, observed_at)"
            " VALUES ('mem-1', 'p', 'uri-b', '2024-02-01')"
        )
        count = conn.execute("SELECT COUNT(*) FROM occurrences").fetchone()[0]
        assert count == 2
    finally:
        conn.close()


def test_occurrences_no_time_default() -> None:
    """occurrences table has no DEFAULT for observed_at (no auto-write)."""
    conn = _open_test_conn()
    try:
        apply_migrations(conn)
        cols = conn.execute("PRAGMA table_info(occurrences)").fetchall()
        col_map = {c[1]: c for c in cols}
        assert "observed_at" in col_map
        # dflt_value at index 4 must be None
        assert col_map["observed_at"][4] is None, (
            "observed_at must not have a DEFAULT value"
        )
    finally:
        conn.close()


def test_migrations_order_001_002_003() -> None:
    """Ledger ordering: 001 < 002 < 003 in _migrations table."""
    conn = _open_test_conn()
    try:
        apply_migrations(conn)
        rows = conn.execute("SELECT file_name FROM _migrations ORDER BY id").fetchall()
        filenames = [r[0] for r in rows]
        assert "001_init.sql" in filenames
        assert "002_temporal.sql" in filenames
        assert "003_occurrences.sql" in filenames
        idx_001 = filenames.index("001_init.sql")
        idx_002 = filenames.index("002_temporal.sql")
        idx_003 = filenames.index("003_occurrences.sql")
        assert idx_001 < idx_002 < idx_003
    finally:
        conn.close()


def test_occurrences_pre_phase_fixture() -> None:
    """Pre-2.3 fixture: DB with only 001+002, then 003 applies on open.

    Simulates opening an existing DB built with migrations 001+002 only,
    then adding 003. The occurrences table must not exist until 003 runs,
    and must exist after.
    """
    import importlib.resources as ir
    from importlib.resources.abc import Traversable

    import mem_core.storage.migrations as mig_mod
    from mem_core.storage.migrations import apply_migrations

    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = ON")

    _orig_files = ir.files

    real_dir = (
        Path(__file__).resolve().parent.parent.parent.parent
        / "src"
        / "mem_core"
        / "storage"
        / "migrations"
    )

    class _Only001002(Traversable):
        def __init__(self) -> None:
            self._key = ""

        def iterdir(self) -> list[Traversable]:  # type: ignore[return]
            return [self]

        def joinpath(self, key: str) -> Traversable:
            self._key = key
            return self

        def is_file(self) -> bool:
            return True

        def is_dir(self) -> bool:
            return False

        @property
        def name(self) -> str:
            return self._key

        def open(self, mode="r", **kwargs) -> any:  # type: ignore[return]
            return (real_dir / self._key).open(mode, **kwargs)

        def read_bytes(self) -> bytes:
            return (real_dir / self._key).read_bytes()

    orig = ir.files
    orig_discover = mig_mod._discover_migrations
    try:
        _trav = _Only001002()
        ir.files = lambda pkg: (
            _trav if pkg == "mem_core.storage.migrations" else orig(pkg)
        )
        mig_mod._discover_migrations = lambda: ["001_init.sql", "002_temporal.sql"]

        apply_migrations(conn)
        migrated = set(
            row[0]
            for row in conn.execute("SELECT file_name FROM _migrations").fetchall()
        )
        assert "003_occurrences.sql" not in migrated

        # occurrences table must NOT exist yet.
        tables = {
            row[1]
            for row in conn.execute(
                "SELECT type, name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert "occurrences" not in tables

        # Restore patches so the second apply_migrations discovers real files.
        ir.files = orig  # type: ignore[assignment]
        mig_mod._discover_migrations = orig_discover

        # Second apply → 003 runs.
        executed = apply_migrations(conn)
        assert "003_occurrences.sql" in executed

        # occurrences table must exist now.
        tables = {
            row[1]
            for row in conn.execute(
                "SELECT type, name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert "occurrences" in tables
    finally:
        ir.files = orig  # type: ignore[assignment]
        mig_mod._discover_migrations = orig_discover
        conn.close()


def test_strand_lookup_indexes_upgrade_existing_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "before-strand-indexes.db"
    with closing(sqlite3.connect(db_path)) as conn:
        discover = migrations._discover_migrations
        with monkeypatch.context() as patch:
            patch.setattr(
                migrations,
                "_discover_migrations",
                lambda: [name for name in discover() if name < "004"],
            )
            assert len(apply_migrations(conn)) == 3
        assert [row[1] for row in conn.execute("PRAGMA index_list(strands)")] == [
            "sqlite_autoindex_strands_1"
        ]

        with conn:
            conn.execute(
                "INSERT INTO topics (topic_id, project, name) VALUES ('t1', 'p', 'T')"
            )
            # The blob column still exists at this point (only 001-003
            # applied) and is NOT NULL — this upgrade-path test writes a
            # blob-era row; opening the store below applies 004+005, which
            # rebuilds the table without the column (plan §10, L5b).
            conn.executemany(
                """
                INSERT INTO memories
                    (memory_id, project, topic_id, content, embedding,
                     idempotency_key, embedding_model_id)
                VALUES (?, 'p', 't1', 'version', X'00000000', ?, 'fake')
                """,
                [("anchor", "anchor"), ("older", "older")],
            )
            conn.execute(
                "INSERT INTO strands (strand_id, source_id, target_id, link_type)"
                " VALUES ('revision', 'anchor', 'older', 'supersedes')"
            )

    with closing(RelationalStore(str(db_path))) as store:
        assert list(store._find_strands_for("anchor", "supersedes")) == [
            ("revision", "anchor", "older")
        ]
        assert list(store._find_strands_for("older", "supersedes")) == [
            ("revision", "anchor", "older")
        ]
        plan = store._conn.execute(
            "EXPLAIN QUERY PLAN " + _FIND_STRANDS_FOR,
            ("anchor", "supersedes", "anchor", "supersedes", "anchor"),
        )
        details = [row[3] for row in plan]
        for column in ("source", "target"):
            assert any(
                f"SEARCH strands USING COVERING INDEX idx_strands_{column}_type"
                f" ({column}_id=? AND link_type=?)" in detail
                for detail in details
            ), details
        assert all(
            "SCAN strands" not in detail and "TEMP B-TREE" not in detail
            for detail in details
        ), details
        assert apply_migrations(store._conn) == []


# ── win32 migration lock backend tests ────────────────────────────────────


def _make_monotonic_backwards():
    """Return a sequence [t0, t1, t2, ...] consumed on each call.

    Useful for faking time in deadline tests.
    """
    i = [0]
    base = [1000.0]

    def _next():
        t = base[0] + i[0] * 0.06  # 60 ms per call, > 50 ms sleep
        i[0] += 1
        return t

    return _next


def test_win32_lock_backend_selects_msvcrt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Monkeypatching _MIGRATION_LOCK_BACKEND to 'win32' activates msvcrt path.

    Verifies os.lseek is called and msvcrt.locking is invoked with
    the correct arguments (LK_LOCK, region=1).
    """
    fake_ms = MagicMock()
    fake_ms.LK_LOCK = 0

    with patch("mem_core.storage.migrations.msvcrt", fake_ms, create=True):
        with monkeypatch.context() as mp_ctx:
            mp_ctx.setattr(migrations, "_MIGRATION_LOCK_BACKEND", "win32")

            lock_fd = []
            lseek_calls = []

            def fake_lseek(fd, offset, whence):
                lseek_calls.append((fd, offset, whence))
                return 0

            def fake_locking(fd, mode, size):
                lock_fd.append(fd)
                assert mode == fake_ms.LK_LOCK
                assert size == 1

            with patch("os.lseek", fake_lseek):
                with patch.object(fake_ms, "locking", fake_locking):
                    migrations._lock_migration_file(42)

            # Exactly one lseek before the single successful locking call.
            assert len(lseek_calls) == 1
            assert lseek_calls[0] == (42, 0, 0)
            assert lock_fd[0] == 42


def test_win32_lock_reseeks_before_each_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each retry of the win32 lock re-seeks to offset 0 before locking.

    msvcrt.locking advances the file pointer, so we must re-seek on every
    attempt.  The test forces OSError on the first two attempts, then
    succeeds on the third.
    """
    fake_ms = MagicMock()
    fake_ms.LK_LOCK = 0

    with patch("mem_core.storage.migrations.msvcrt", fake_ms, create=True):
        with monkeypatch.context() as mp_ctx:
            mp_ctx.setattr(migrations, "_MIGRATION_LOCK_BACKEND", "win32")

            attempt = [0]
            lseek_count = [0]

            def fake_lseek(fd, offset, whence):
                lseek_count[0] += 1
                return 0

            def fake_locking(fd, mode, size):
                attempt[0] += 1
                if attempt[0] <= 2:
                    raise OSError("lock contention")
                # Third attempt succeeds.

            with patch("os.lseek", fake_lseek):
                with patch.object(fake_ms, "locking", fake_locking):
                    # time.sleep must be a no-op — patch the module's
                    # time.sleep via the builtin __import__ trick is fragile;
                    # instead, replace sleep in the time module after import.
                    import time as _time_module

                    _orig_sleep = _time_module.sleep
                    _time_module.sleep = lambda s: None
                    try:
                        migrations._lock_migration_file(42)
                    finally:
                        _time_module.sleep = _orig_sleep

            # Three lseek calls: one before each of the three locking attempts.
            assert lseek_count[0] == 3


def test_win32_lock_deadline_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Win32 lock raises OSError when total elapsed time exceeds the deadline.

    Fakes time.monotonic() to advance past _WIN_LOCK_TIMEOUT_SECONDS,
    confirming the deadline is respected.
    """
    fake_ms = MagicMock()
    fake_ms.LK_LOCK = 0
    fake_time = _make_monotonic_backwards()

    with patch("mem_core.storage.migrations.msvcrt", fake_ms, create=True):
        with monkeypatch.context() as mp_ctx:
            mp_ctx.setattr(migrations, "_MIGRATION_LOCK_BACKEND", "win32")

            def fake_locking(fd, mode, size):
                raise OSError("lock contention")

            with patch("os.lseek", lambda fd, offset, whence: 0):
                with patch.object(fake_ms, "locking", fake_locking):
                    import time as _time_module

                    _orig_mono = _time_module.monotonic
                    _orig_sleep = _time_module.sleep
                    try:
                        _time_module.monotonic = fake_time
                        _time_module.sleep = lambda s: None
                        with pytest.raises(OSError, match="timed out"):
                            migrations._lock_migration_file(42)
                    finally:
                        _time_module.monotonic = _orig_mono
                        _time_module.sleep = _orig_sleep


def test_win32_unlock_uses_lk_unlck_and_reseek(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unlock via win32 backend re-seeks to 0 then calls msvcrt.locking(LK_UNLCK)."""
    fake_ms = MagicMock()
    fake_ms.LK_UNLCK = 2

    with patch("mem_core.storage.migrations.msvcrt", fake_ms, create=True):
        with monkeypatch.context() as mp_ctx:
            mp_ctx.setattr(migrations, "_MIGRATION_LOCK_BACKEND", "win32")

            lseek_calls = []
            locking_calls = []

            def fake_lseek(fd, offset, whence):
                lseek_calls.append((fd, offset, whence))
                return 0

            def fake_locking(fd, mode, size):
                locking_calls.append((fd, mode, size))

            with patch("os.lseek", fake_lseek):
                with patch.object(fake_ms, "locking", fake_locking):
                    migrations._unlock_migration_file(42)

            assert len(lseek_calls) == 1
            assert lseek_calls[0] == (42, 0, 0)
            assert len(locking_calls) == 1
            assert locking_calls[0] == (42, fake_ms.LK_UNLCK, 1)


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="uses the real fcntl module, unavailable on Windows",
)
def test_posix_lock_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    """POSIX flock path is untouched: no msvcrt calls, no retry loop.

    Verify that with backend='posix' the function calls fcntl.flock
    exactly once and returns.
    """
    import fcntl

    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(migrations, "_MIGRATION_LOCK_BACKEND", "posix")

        flock_calls = []
        fake_lock_ex = 1
        fake_lock_un = 2

        def fake_flock(fd, flag):
            flock_calls.append((fd, flag))

        with patch.object(fcntl, "flock", fake_flock):
            with patch.object(fcntl, "LOCK_EX", fake_lock_ex):
                with patch.object(fcntl, "LOCK_UN", fake_lock_un):
                    migrations._lock_migration_file(42)

        assert len(flock_calls) == 1
        assert flock_calls[0] == (42, fake_lock_ex)


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="uses the real fcntl module, unavailable on Windows",
)
def test_posix_unlock_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    """POSIX unlock is untouched: fcntl.flock(LOCK_UN) once."""
    import fcntl

    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(migrations, "_MIGRATION_LOCK_BACKEND", "posix")

        flock_calls = []
        fake_lock_un = 2

        def fake_flock(fd, flag):
            flock_calls.append((fd, flag))

        with patch.object(fcntl, "flock", fake_flock):
            with patch.object(fcntl, "LOCK_UN", fake_lock_un):
                migrations._unlock_migration_file(42)

        assert len(flock_calls) == 1
        assert flock_calls[0] == (42, fake_lock_un)
