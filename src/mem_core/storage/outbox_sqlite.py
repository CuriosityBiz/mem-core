"""SQLite-backed sync outbox adapter for mem_core.

Implements the :class:`~mem_core.ports.Outbox` port over a SQLite
database **of its own** — the outbox never opens or alters the memory
store's file, and no store table joins the outbox schema.  The
conventional path is ``<store>.outbox.db`` beside the store file, but
this adapter only takes the path it is given (wiring lives in
:mod:`mem_core.wiring`, segment 3.1.1).

Schema: one table, ``sync_outbox(memory_id PK, project, op, enqueued_at,
updated_at)``, created idempotently at init — the outbox is not part of
the store's migration runner (its own database, its own schema).
``record`` coalesces by ``memory_id`` (``ON CONFLICT(memory_id) DO
UPDATE`` keeping ``enqueued_at``), so a pending row is always the
memory's current state waiting to be written; events only ever refresh
it.

Concurrency: WAL mode + 5-second busy_timeout as for the store (pragma
order: busy_timeout first).  Every record commits before returning, so
committed rows survive a killed process and the reopen.  No LLM, no
network (invariant 3); failures propagate as typed errors — the
never-blocks-a-save policy is the call site's (segment 3.1.1), not
this adapter's.

Usage:
    >>> from mem_core.storage.outbox_sqlite import SQLiteOutbox
    >>> outbox = SQLiteOutbox("/tmp/mem-core.outbox.db")  # doctest: +SKIP
    >>> try:
    ...     await outbox.record("mem-1", "proj", "upsert")  # doctest: +SKIP
    ...     rows = await outbox.pending(["proj"])  # doctest: +SKIP
    ... finally:
    ...     outbox.close()
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from mem_core.types import OutboxOp, OutboxRow

_LOG = logging.getLogger(__name__)

_SCHEMA = """\
CREATE TABLE IF NOT EXISTS sync_outbox (
    memory_id   TEXT PRIMARY KEY,
    project     TEXT NOT NULL,
    op          TEXT NOT NULL,
    enqueued_at TEXT NOT NULL,
    updated_at  TEXT NOT NULL
)
"""

_RECORD_SQL = """\
INSERT INTO sync_outbox (memory_id, project, op, enqueued_at, updated_at)
VALUES (?, ?, ?, ?, ?)
ON CONFLICT(memory_id) DO UPDATE SET
    project = excluded.project,
    op = excluded.op,
    updated_at = excluded.updated_at
"""


def _utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()


def _open_outbox_connection(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite connection with outbox conveniences.

    Pragma order matters — ``busy_timeout`` before ``journal_mode``,
    as for the store (work-status 1.5 fix round):

    * ``busy_timeout = 5000`` — 5-second wait on lock contention.
    * ``journal_mode = WAL`` — concurrent readers don't block writers.

    Args:
        db_path: Outbox database file path (the file is created on
            first write; the store's file is never touched).

    Returns:
        A configured :class:`sqlite3.Connection`.
    """
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


class OutboxError(Exception):
    """Base error for :class:`SQLiteOutbox` adapter failures.

    Raising typed errors (not bare ``RuntimeError``) lets the CLI
    translate storage failures into user-facing messages without
    inspecting exception strings, per the mem_core error-hierarchy
    convention (AGENT.md: exception hierarchies live in mem_core).
    """


class SQLiteOutbox:
    """SQLite outbox implementing the :class:`~mem_core.ports.Outbox` port.

    Wraps a single SQLite database file of its own holding one table,
    ``sync_outbox``.  Rows coalesce by ``memory_id``: ``record`` refreshes
    the memory's pending state in place (latest event wins, ``enqueued_at``
    stays first-insert), so the outbox never holds more than one row per
    memory.

    Concurrency: WAL mode + 5-second busy_timeout handles contention from
    multiple writer processes, as for the store.  All async port methods
    delegate to sync sqlite3 via :func:`asyncio.to_thread`.

    Args:
        db_path: Path to the outbox database file (conventionally
            ``<store>.outbox.db``).  The memory store's file is never
            opened or altered by this adapter.
    """

    _conn: sqlite3.Connection

    def __init__(self, db_path: str | Path) -> None:
        self._conn = _open_outbox_connection(db_path)
        self._conn.execute(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        """Close the underlying SQLite connection.

        Attempts a WAL checkpoint first; a failing checkpoint is logged
        at DEBUG and swallowed only when it is a
        :class:`sqlite3.OperationalError` (locked/corrupt DB — harmless
        before close).  Any other exception propagates.
        """
        if self._conn:
            try:
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.OperationalError as exc:
                # checkpoint can fail on locked/corrupt DB; harmless
                # right before close — log, never crash the caller.
                _LOG.debug("wal_checkpoint(TRUNCATE) failed on close: %s", exc)
            self._conn.close()

    # -- Port: record ------------------------------------------------------

    async def record(self, memory_id: str, project: str, op: OutboxOp) -> None:
        """Record (or refresh) a memory's pending sync state.

        Coalescing: ``ON CONFLICT(memory_id) DO UPDATE`` refreshes
        ``project``, ``op`` and ``updated_at`` and keeps ``enqueued_at``
        at the first insert.  Latest event wins in both directions
        (``upsert`` → ``delete`` and ``delete`` → ``upsert``).

        Args:
            memory_id: The memory whose state changed.
            project: Project scope of the memory.
            op: ``"upsert"`` (memory written) or ``"delete"`` (memory
                forgotten).

        Returns:
            None.
        """
        await asyncio.to_thread(self._record, memory_id, project, op)

    def _record(self, memory_id: str, project: str, op: OutboxOp) -> None:
        """Sync record implementation — one committed upsert-or-refresh."""
        now = _utc_now_iso()
        self._conn.execute(
            _RECORD_SQL,
            (memory_id, project, op, now, now),
        )
        self._conn.commit()

    # -- Port: pending -----------------------------------------------------

    async def pending(self, projects: list[str]) -> list[OutboxRow]:
        """List pending rows for the given projects.

        An empty *projects* list matches no rows.  Rows for memories no
        store knows are returned as they are — the outbox never joins
        against the store.

        Args:
            projects: Project scopes to list.

        Returns:
            Pending rows ordered by ``enqueued_at``, then ``memory_id``.
        """
        return await asyncio.to_thread(self._pending, projects)

    def _pending(self, projects: list[str]) -> list[OutboxRow]:
        """Sync pending implementation."""
        if not projects:
            return []
        placeholders = ",".join("?" for _ in projects)
        rows = self._conn.execute(
            "SELECT memory_id, project, op, enqueued_at, updated_at "
            f"FROM sync_outbox WHERE project IN ({placeholders}) "
            "ORDER BY enqueued_at, memory_id",
            tuple(projects),
        ).fetchall()
        return [
            OutboxRow(
                memory_id=row[0],
                project=row[1],
                op=cast(OutboxOp, row[2]),
                enqueued_at=row[3],
                updated_at=row[4],
            )
            for row in rows
        ]

    # -- Port: pending_count -----------------------------------------------

    async def pending_count(self) -> int:
        """Count all pending rows, across all projects.

        Returns:
            Number of rows currently held in the outbox.
        """
        return await asyncio.to_thread(self._pending_count)

    def _pending_count(self) -> int:
        """Sync pending_count implementation."""
        row = self._conn.execute("SELECT COUNT(*) FROM sync_outbox").fetchone()
        return int(row[0])

    # -- Port: acknowledge -------------------------------------------------

    async def acknowledge(self, ids: list[str]) -> int:
        """Drop rows whose push succeeded.

        Args:
            ids: ``memory_id`` values to drop.  Ids with no row are
                ignored.

        Returns:
            Number of rows actually dropped.
        """
        return await asyncio.to_thread(self._acknowledge, ids)

    def _acknowledge(self, ids: list[str]) -> int:
        """Sync acknowledge implementation — one committed DELETE."""
        if not ids:
            return 0
        placeholders = ",".join("?" for _ in ids)
        cursor = self._conn.execute(
            f"DELETE FROM sync_outbox WHERE memory_id IN ({placeholders})",
            tuple(ids),
        )
        self._conn.commit()
        return cursor.rowcount
