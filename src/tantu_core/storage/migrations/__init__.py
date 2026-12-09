"""Numbered migration runner and SQL migration scripts for tantu_core storage.

Numbered migration runner with WAL, busy_timeout, and FK enforcement.
Applies ``.sql`` migration scripts from this package directory in numeric
order, tracking applied migrations in a ``_migrations`` sidecar table.

Pragmas applied at connect time:

* ``journal_mode = WAL`` — concurrent readers don't block writers.
* ``busy_timeout = 5000`` — 5-second wait on lock contention.
* ``foreign_keys = ON`` — referential integrity enforced.

Idempotency: each migration file is executed at most once.  Running the
runner a second time against the same database is a no-op (all migrations
already applied).  Re-running the *same* migration is safe when the SQL
uses ``CREATE TABLE IF NOT EXISTS`` (the default for our scripts).

Usage
-----
>>> import sqlite3
>>> conn = sqlite3.connect("tantu.db")
>>> apply_migrations(conn)
>>> conn.close()

Public API
----------
``apply_migrations(conn)`` — the only exported function.
"""

from __future__ import annotations

import importlib.resources
import os
import sqlite3
import sys
from importlib.resources.abc import Traversable
from typing import Final

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

# Migration file extension (used for discovery).
_SQL_EXT: Final[str] = ".sql"

# The sidecar table that tracks which migrations have been applied.
_MIGRATIONS_TABLE: Final[str] = "_migrations"


# ── helpers ───────────────────────────────────────────────────────────────


def _discover_migrations() -> list[str]:
    """Return sorted migration file names from this package directory.

    Discovers ``.sql`` files in the ``tantu_core.storage.migrations``
    package directory, filters by extension, and sorts alphabetically
    (numeric prefix ensures correct order).

    Returns:
        File names sorted for execution order (e.g. ``["001_init.sql"]``).
    """
    migrations_pkg: Traversable = importlib.resources.files(
        "tantu_core.storage.migrations"
    )
    return sorted(
        entry.name
        for entry in migrations_pkg.iterdir()
        if entry.is_file() and entry.name.endswith(_SQL_EXT)
    )


def _ensure_migrations_table(conn: sqlite3.Connection) -> None:
    """Create the ``_migrations`` sidecar table if it doesn't exist.

    Args:
        conn: Open SQLite connection.
    """
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {_MIGRATIONS_TABLE} (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            file_name  TEXT    NOT NULL UNIQUE,
            applied_at TEXT    NOT NULL DEFAULT (datetime('now'))
        )
        """
    )


# ── public ────────────────────────────────────────────────────────────────


def _get_db_path(conn: sqlite3.Connection) -> str | None:
    """Return the file path of the connection's database, or None."""
    try:
        row = conn.execute("PRAGMA database_list").fetchone()
        # row = (seq, db-name, path) — path is None for :memory:
        return row[2] if row and row[2] else None
    except sqlite3.Error:
        return None


def _lock_migration_file(fd: int) -> None:
    """Acquire the same sidecar lock on POSIX and Windows."""
    if sys.platform == "win32":
        os.lseek(fd, 0, os.SEEK_SET)
        # LK_LOCK retries contention for up to ten seconds before raising.
        # Locking past EOF is supported; no mutable sentinel is required.
        msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
    else:
        fcntl.flock(fd, fcntl.LOCK_EX)


def _unlock_migration_file(fd: int) -> None:
    if sys.platform == "win32":
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)


def apply_migrations(conn: sqlite3.Connection) -> list[str]:
    """Run all outstanding migrations and return their file names.

    Applies the three storage pragmas before executing any SQL.  Only runs
    migrations whose file name is not yet recorded in ``_migrations``.

    Concurrency safety: an OS file lock serialises concurrent
    processes opening the same database file — preventing a check-then-apply
    race where two processes both discover a migration unapplied and the
    loser re-executes it against an already-migrated schema.

    Args:
        conn: Open SQLite connection (any database — file or ``:memory:``).

    Returns:
        List of migration file names that were actually executed
        (empty list if all migrations already applied).

    Raises:
        sqlite3.Error: If any migration fails to execute.
    """
    # ── acquire OS-level serialization lock (file DBs only) ─────────────
    db_path = _get_db_path(conn)
    lock_fd: int | None = None
    if db_path:
        lock_path = db_path + ".migration.lock"
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            _lock_migration_file(lock_fd)
        except BaseException:
            os.close(lock_fd)
            raise

    try:
        # ── set storage conveniences (pragmas) ──────────────────────────
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA foreign_keys = ON")

        # ── ensure sidecar table exists ────────────────────────────────
        _ensure_migrations_table(conn)

        # ── discover and run ───────────────────────────────────────────
        migrations = _discover_migrations()
        applied_files = set(
            row[0]
            for row in conn.execute(
                f"SELECT file_name FROM {_MIGRATIONS_TABLE}"
            ).fetchall()
        )
        executed: list[str] = []

        for file_name in migrations:
            if file_name in applied_files:
                continue

            # Read migration SQL from package resources.
            raw: bytes = (
                importlib.resources.files("tantu_core.storage.migrations")
                .joinpath(file_name)
                .read_bytes()
            )
            sql: str = raw.decode("utf-8")

            # Execute migration SQL first.  ``executescript`` auto-commits
            # anything pending, so a failed migration cannot be undone —
            # but we only record the migration *after* a successful script,
            # ensuring a failure is never recorded as applied.
            conn.executescript(sql)

            # Record the migration only if the script succeeded.
            conn.execute(
                f"INSERT OR IGNORE INTO {_MIGRATIONS_TABLE} (file_name) VALUES (?)",
                (file_name,),
            )
            conn.commit()
            executed.append(file_name)
            applied_files.add(file_name)

        return executed
    finally:
        # ── release lock (non-blocking: best-effort) ───────────────────
        if lock_fd is not None:
            try:
                _unlock_migration_file(lock_fd)
            finally:
                os.close(lock_fd)
