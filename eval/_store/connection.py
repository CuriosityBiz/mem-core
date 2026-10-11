"""Connection helpers for the eval store."""

from __future__ import annotations

import sqlite3

from eval._store.types import _cosine_similarity


def _set_pragmas(conn: sqlite3.Connection) -> None:
    """Configure WAL mode and busy timeout on a fresh connection.

    WAL is required for read/write concurrency; busy_timeout prevents
    ``SQLITE_BUSY`` failures under concurrent writers.
    """
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")


def _load_extensions(conn: sqlite3.Connection) -> None:
    """Load the sqlite-vec extension (vec0) into *conn*.

    Extension is loaded once per connection and then disabled to prevent
    accidental re-loading of arbitrary extensions.
    """
    import sqlite_vec  # type: ignore[import-untyped]

    conn.enable_load_extension(True)
    conn.load_extension(sqlite_vec.loadable_path())
    conn.enable_load_extension(False)


def open_connection(db_path: str | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with WAL, busy_timeout, and vec0 loaded.

    Args:
        db_path: Database file path.  ``None`` or ``":memory:"`` for
                 in-memory databases (default).

    Returns:
        Configured :class:`sqlite3.Connection` ready for DDL/DML.
    """
    conn = sqlite3.connect(db_path or ":memory:")
    _set_pragmas(conn)
    _load_extensions(conn)
    # Register cosine-similarity function for exact-scan fallback.
    conn.create_function("cosine_similarity", 2, _cosine_similarity)
    conn.execute("PRAGMA foreign_keys=ON")
    return conn
