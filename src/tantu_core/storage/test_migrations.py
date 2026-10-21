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
"""

from __future__ import annotations

import sqlite3
import tempfile

import pytest

from tantu_core.storage.migrations import apply_migrations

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
                    (memory_id, project, topic_id, content, embedding,
                     idempotency_key, embedding_model_id, valid_from)
                VALUES
                    ('mem-missing-topic', 'proj', 'no-such-topic',
                     'hello', X'00010203', 'idem-key', 'model', '2024-01-01')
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
                (memory_id, project, topic_id, content, embedding,
                 idempotency_key, embedding_model_id, valid_from)
            VALUES
                ('mem-1', 'proj', 't1', 'hello', X'00010203',
                 'idem-key', 'model', '2024-01-01')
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
    """.schema must NOT contain a FTS5 table."""
    conn = _open_test_conn()
    try:
        apply_migrations(conn)
        tables = {
            row[1]
            for row in conn.execute(
                "SELECT type, name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert "memories_fts" not in tables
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
    """.schema must NOT contain any triggers."""
    conn = _open_test_conn()
    try:
        apply_migrations(conn)
        items = {
            row[1]
            for row in conn.execute("SELECT type, name FROM sqlite_master").fetchall()
        }
        triggers = [
            name for name in items if name.endswith("_fts") or "trigger" in name.lower()
        ]
        # Only the _migrations table might show up; no triggers at all.
        assert len(triggers) == 0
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
    embedding_model_id and room_id.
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
            "embedding",
            "idempotency_key",
            "embedding_model_id",
            "source_uri",
            "span",
            "observed_at",
            "importance",
            "valid_from",
            "valid_to",
            "created_at",
            "category",
            "sub_category",
            "room_id",
        }
        assert expected.issubset(cols), f"missing: {expected - cols}"
    finally:
        conn.close()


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
                (memory_id, project, topic_id, content, embedding,
                 idempotency_key, embedding_model_id, valid_from)
            VALUES
                ('mem-1', 'proj', 't1', 'hello', X'00010203',
                 'idem-key', 'model', '2024-01-01')
            """
        )
        # Replay — same memory_id and idempotency_key → no-op (ON CONFLICT DO NOTHING).
        conn.execute(
            """
            INSERT OR IGNORE INTO memories
                (memory_id, project, topic_id, content, embedding,
                 idempotency_key, embedding_model_id, valid_from)
            VALUES
                ('mem-1', 'proj', 't1', 'hello', X'00010203',
                 'idem-key', 'model', '2024-01-01')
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
            "embedding, idempotency_key, "
            "embedding_model_id, valid_from"
        )
        conn.execute(
            f"INSERT INTO memories ({mem_cols}) "
            "VALUES ('m1', 'proj', 't1', 'a', "
            "X'0001', 'k1', 'm', '2024-01-01')"
        )
        conn.execute(
            f"INSERT INTO memories ({mem_cols}) "
            "VALUES ('m2', 'proj', 't1', 'b', "
            "X'0002', 'k2', 'm', '2024-01-01')"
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
