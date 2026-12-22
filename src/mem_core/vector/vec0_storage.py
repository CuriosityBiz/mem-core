"""Vec0Storage — the ``VectorStorage`` adapter over the vec0 table.

The vec0 ``memories_vec`` table (``memory_id TEXT PRIMARY KEY, embedding
float[dim], project TEXT, topic_id TEXT``) is the vector STORE under
``store="sqlite"`` (plan 2026-12-21 §3.2) and the derived MIRROR under
``store="lance"``.  This adapter owns every read and write of that table
that crosses a store boundary (plan 2026-12-22 §2); the
:class:`~mem_core.vector.sqlite_vec_index.SqliteVecIndex` ENGINE keeps
the search path and the mirror policy.

Discipline (the port contract, ``ports.py`` VectorStorage):

* ``write_vectors`` default inserts only the ids the table does not
  carry — the store of record wins, an existing row is never overwritten
  or dropped (``INSERT OR IGNORE``).
* ``replace_all=True`` rebuilds the table from the given rows — the
  mirror derivation and the scope-column upgrade.
* Either way ONE ``BEGIN IMMEDIATE`` with rollback on failure; a width
  mismatch on rows that must be written refuses typed.

Lance-free by construction: this module imports no Lance module.
"""

from __future__ import annotations

import re
import sqlite3
import struct
from collections.abc import Iterable
from pathlib import Path

import sqlite_vec  # type: ignore[import-untyped]

from mem_core.ports import VectorRow
from mem_core.vector.errors import VectorIndexError

# ---------------------------------------------------------------------------
# Helpers: vec0 extension and schema
# ---------------------------------------------------------------------------


def load_vec0(conn: sqlite3.Connection) -> None:
    """Load the sqlite-vec extension into *conn*.

    Enables load_extension temporarily, loads vec0, then disables to
    prevent arbitrary extension loading.

    Args:
        conn: SQLite connection.
    """
    conn.enable_load_extension(True)
    try:
        conn.load_extension(sqlite_vec.loadable_path())
    finally:
        conn.enable_load_extension(False)


def parse_vec0_dim(schema_sql: str) -> int | None:
    """Extract the declared ``float[dim]`` width from a vec0 schema."""
    match = re.search(r"float\s*\[\s*(\d+)\s*\]", schema_sql, re.IGNORECASE)
    return int(match.group(1)) if match else None


def _scope_columns(conn: sqlite3.Connection) -> bool:
    cols = [
        row[1] for row in conn.execute("PRAGMA table_info(memories_vec)").fetchall()
    ]
    return "project" in cols and "topic_id" in cols


class Vec0Storage:
    """``VectorStorage`` over a vec0 ``memories_vec`` table.

    Two construction modes:

    * bound (``conn`` given): the adapter shares a caller's open
      connection — the engine's.  Writes run on that connection, under
      the engine's transaction discipline.
    * standalone (``db_path``): a private connection is opened per
      call.  With ``create=False`` NO table is created — a reader over a
      database that may hold no vec0 table (the copy-first feed).

    Port methods are ``async`` (house convention, ``ports.py``); each
    has a ``*_sync`` twin with the same body for adapter code that
    already runs inside ``asyncio.to_thread``.

    Args:
        db_path: Database path. ``None`` or ``":memory:"`` for an
            ephemeral database (only with ``create=True``).
        dim: Declared vector width of the table.
        create: Create the table at construction when missing.
        conn: An existing connection with the vec0 extension loaded.
    """

    _conn: sqlite3.Connection

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        dim: int = 384,
        create: bool = True,
        conn: sqlite3.Connection | None = None,
    ) -> None:
        self._dim = dim
        if conn is not None:
            self._conn = conn
            self._owns_conn = False
            self._db_path: str | None = None
            # Loading is idempotent: the engine loads it too, a raw
            # caller's connection gets it here.
            load_vec0(self._conn)
        else:
            path_str = str(db_path) if db_path is not None else None
            if not create and not path_str:
                raise ValueError("a read-only Vec0Storage needs a file-backed db_path")
            self._conn = sqlite3.connect(
                path_str or ":memory:", check_same_thread=False
            )
            self._owns_conn = True
            self._db_path = path_str or ":memory:"
            if create:
                self._conn.execute("PRAGMA busy_timeout = 5000")
                self._conn.execute("PRAGMA journal_mode = WAL")
            load_vec0(self._conn)
        if create:
            self.ensure_schema()
        self._has_scope_columns = _scope_columns(self._conn)

    # -- identity --------------------------------------------------------

    @property
    def conn(self) -> sqlite3.Connection:
        """The connection writes run on (the engine's when bound)."""
        return self._conn

    @conn.setter
    def conn(self, value: sqlite3.Connection) -> None:
        self._conn = value

    @property
    def dim(self) -> int:
        """The declared width new tables are created with."""
        return self._dim

    @property
    def db_path(self) -> str | None:
        """The standalone database path (None when bound to a connection)."""
        return self._db_path

    # -- schema -----------------------------------------------------------

    def ensure_schema(self) -> None:
        """Create the vec0 virtual table if it doesn't exist.

        Uses ``CREATE VIRTUAL TABLE IF NOT EXISTS`` so repeated calls
        are harmless (idempotent).  ``memory_id TEXT PRIMARY KEY``
        enforces one row per memory; ``project`` and ``topic_id`` are
        stored beside the vector so scope filters apply before the k
        limit.
        """
        self._conn.execute(
            f"""\
            CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec
            USING vec0 (
                memory_id   TEXT PRIMARY KEY,
                embedding   float[{self._dim}],
                project     TEXT,
                topic_id    TEXT
            )
            """
        )

    def table_exists(self) -> bool:
        """Whether a ``memories_vec`` table exists."""
        row = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memories_vec'"
        ).fetchone()
        return row is not None

    def declared_dim_sync(self) -> int | None:
        """The table's declared ``float[dim]`` width, or None without a table.

        The declared width IS the dim record of the vec0 table — the
        analog of the Lance table schema under ``store="lance"``.
        """
        row = self._conn.execute(
            "SELECT sql FROM sqlite_master WHERE name = 'memories_vec'"
        ).fetchone()
        if row is None or not row[0]:
            return None
        return parse_vec0_dim(row[0])

    async def declared_dim(self) -> int | None:
        """Port method; see :meth:`declared_dim_sync`."""
        return self.declared_dim_sync()

    def has_scope_columns_sync(self) -> bool:
        """Whether the table has the ``project``/``topic_id`` columns.

        One owner for the flag (plan 2026-12-22 §5): every path that
        recreates the table resets it here, so an engine reading it can
        never see a stale copy.
        """
        return self._has_scope_columns

    async def has_scope_columns(self) -> bool:
        """Port method; see :meth:`has_scope_columns_sync`."""
        return self._has_scope_columns

    def set_scope_columns(self, value: bool) -> None:
        """Force the flag (engine test seam; ``False`` marks an old-shape table)."""
        self._has_scope_columns = value

    def row_count_sync(self) -> int:
        """Number of rows in the table."""
        count = self._conn.execute("SELECT COUNT(*) FROM memories_vec").fetchone()
        return int(count[0]) if count else 0

    # -- port: has_vectors ------------------------------------------------

    def has_vectors_sync(self) -> bool:
        """Whether the table carries at least one vector.

        Standalone on a path: a missing file is False (the standalone
        case); a missing table is False.  An extension-load failure is
        NOT swallowed — reporting "no rows" would silently drop a
        copy-first feed.
        """
        if (
            self._db_path is not None
            and self._owns_conn
            and not Path(self._db_path).exists()
        ):
            return False
        if not self.table_exists():
            return False
        return (
            self._conn.execute("SELECT 1 FROM memories_vec LIMIT 1").fetchone()
            is not None
        )

    async def has_vectors(self) -> bool:
        """Port method; see :meth:`has_vectors_sync`."""
        return self.has_vectors_sync()

    # -- port: read -------------------------------------------------------

    def read_vectors_sync(self) -> tuple[int, list[VectorRow]]:
        """Read ``(dim, rows)`` once.

        Widens the stored little-endian float32 blobs to ``list[float]``
        — the stored convention the Lance table uses as well.  An
        old-shape table without scope columns reports empty scope
        values; a missing table yields ``(0, [])``.
        """
        declared = self.declared_dim_sync()
        if declared is None:
            return 0, []
        has_scope = self._has_scope_columns
        select = (
            "SELECT memory_id, embedding, project, topic_id FROM memories_vec"
            if has_scope
            else "SELECT memory_id, embedding FROM memories_vec"
        )
        rows: list[VectorRow] = []
        for row in self._conn.execute(select):
            blob = row[1]
            if blob is None:
                # vec0 never stores a NULL vector; defensive skip keeps
                # this reader aligned with the Lance reader's NULL rule.
                continue
            vector = list(struct.unpack(f"<{len(blob) // 4}f", bytes(blob)))
            project = str(row[2]) if has_scope and row[2] is not None else ""
            topic = str(row[3]) if has_scope and row[3] is not None else ""
            rows.append((str(row[0]), project, topic, vector))
        return declared, rows

    async def read_vectors(self) -> tuple[int, list[VectorRow]]:
        """Port method; see :meth:`read_vectors_sync`."""
        return self.read_vectors_sync()

    def vector_ids_sync(self) -> set[str]:
        """The ids that currently carry a vector."""
        rows = self._conn.execute("SELECT memory_id FROM memories_vec").fetchall()
        return {str(row[0]) for row in rows}

    async def vector_ids(self) -> set[str]:
        """Port method; see :meth:`vector_ids_sync`."""
        return self.vector_ids_sync()

    # -- port: write ------------------------------------------------------

    def _width_refusal(
        self, memory_id: str, width: int, declared: int
    ) -> VectorIndexError:
        return VectorIndexError(
            f"the vec0 store carries {declared}-dim vectors but a "
            f"{width}-dim vector for {memory_id!r} must be written; the "
            "store switch cannot copy mismatched widths — complete "
            "mem-core re-embed first (plan 2026-12-21 §3.4)."
        )

    def write_vectors_sync(
        self,
        rows: Iterable[VectorRow],
        *,
        replace_all: bool = False,
    ) -> int:
        """Write vectors; never overwrite an id that already carries one.

        Default (insert-missing): only ids missing from the table are
        inserted, under ONE ``BEGIN IMMEDIATE`` with rollback on
        failure.  ``replace_all=True`` drops and recreates the table
        from *rows* in that same transaction — used for mirror
        derivation and the scope-column upgrade, where the caller has
        already decided the table must follow *rows* exactly.

        A row that must be written at a width other than the declared
        one refuses typed before any write; rows whose id the table
        already carries are skipped before the check (a stale source
        publishes nothing and raises nothing).

        Args:
            rows: ``(memory_id, project, topic_id, vector)`` rows.
            replace_all: Rebuild the whole table from *rows*.

        Returns:
            The number of vectors written.

        Raises:
            VectorIndexError: A row that must be written has a width
                other than the declared one.
        """
        materialized = list(rows)
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            has_scope = self._has_scope_columns
            if replace_all:
                have: set[str] = set()
            else:
                have = self.vector_ids_sync()
            pending = (
                list(materialized)
                if replace_all
                else [row for row in materialized if row[0] not in have]
            )
            if pending:
                # A rebuild re-declares the table at ``dim``: the width
                # record it is checked against is the NEW declaration,
                # not the stale one being replaced.
                declared = self._dim if replace_all else self.declared_dim_sync()
                for memory_id, _project, _topic, vector in pending:
                    if declared is not None and len(vector) != declared:
                        raise self._width_refusal(memory_id, len(vector), declared)
            if replace_all:
                self._conn.execute("DROP TABLE IF EXISTS memories_vec")
                self.ensure_schema()
                has_scope = True
            if not pending:
                # Nothing to write: still commit (the caller's
                # transaction boundary is this call).
                self._conn.commit()
                return 0
            if has_scope:
                self._conn.executemany(
                    # OR IGNORE is the never-overwrite rule itself; a
                    # replace_all writes into the fresh table it just
                    # created, where there is nothing to ignore.
                    "INSERT OR IGNORE INTO memories_vec "
                    "(memory_id, embedding, project, topic_id) "
                    "VALUES (?, ?, ?, ?)",
                    [
                        (
                            memory_id,
                            sqlite_vec.serialize_float32(vector),
                            project or "",
                            topic or "",
                        )
                        for memory_id, project, topic, vector in pending
                    ],
                )
            else:
                self._conn.executemany(
                    "INSERT OR IGNORE INTO memories_vec "
                    "(memory_id, embedding) VALUES (?, ?)",
                    [
                        (memory_id, sqlite_vec.serialize_float32(vector))
                        for memory_id, _project, _topic, vector in pending
                    ],
                )
            self._conn.commit()
            # Only after a successful commit: a rolled-back rebuild must
            # not claim the new shape.
            self._has_scope_columns = _scope_columns(self._conn)
            return len(pending)
        except Exception:
            self._conn.rollback()
            raise

    async def write_vectors(
        self,
        rows: Iterable[VectorRow],
        *,
        replace_all: bool = False,
    ) -> int:
        """Port method; see :meth:`write_vectors_sync`."""
        return self.write_vectors_sync(rows, replace_all=replace_all)

    # -- port: recreate ---------------------------------------------------

    def recreate_for_dim_sync(self, dim: int) -> None:
        """Empty the table and re-declare it at *dim*.

        All previously indexed vectors are lost — re-indexing is the
        caller's responsibility (the re-embed flow does exactly that).
        """
        self._conn.execute("DROP TABLE IF EXISTS memories_vec")
        self._dim = dim
        self.ensure_schema()
        self._has_scope_columns = True
        self._conn.commit()

    async def recreate_for_dim(self, dim: int) -> None:
        """Port method; see :meth:`recreate_for_dim_sync`."""
        self.recreate_for_dim_sync(dim)

    # -- lifecycle --------------------------------------------------------

    def close(self) -> None:
        """Close the connection when this adapter owns it."""
        if self._owns_conn:
            self._conn.close()
