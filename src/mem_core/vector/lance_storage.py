"""LanceStorage — the ``VectorStorage`` adapter over the shared Lance table.

The shared Lance table (``memory_id, project, topic_id, content,
vector``) is the vector STORE under ``store="lance"`` (plan 2026-12-19
§10, L5b).  This adapter owns the table handles, the canonical write
guard, and every read and write of the table that crosses a store
boundary (plan 2026-12-22 §3);
:class:`~mem_core.vector.lancedb_index.LanceDBIndex` keeps the search
path, the snapshot/fingerprint republish and the ANN code.

Discipline (the port contract, ``ports.py`` VectorStorage):

* ``write_vectors`` default inserts only the ids the table does not
  carry and NEVER overwrites a stored vector; a row that carries no
  vector (a content-only row, NULL vector) receives one.  Content and
  scope come from canonical SQLite, so only canonical rows publish.
* ``replace_all=True`` is refused: a full Lance republish is
  engine-owned (``LanceDBIndex._replace``).
* Writes run under ONE write guard: the RLock plus SQLite ``BEGIN
  IMMEDIATE`` with rollback on failure.

The optional engine is imported inside the methods that touch it (the
``iter_lance_vectors`` pattern), so importing this module needs no
``lancedb`` extra.
"""

from __future__ import annotations

import contextlib
import hashlib
import sqlite3
import struct
import threading
from collections.abc import Callable, Generator, Iterable
from datetime import timedelta
from pathlib import Path
from typing import Any

from mem_core.ports import VectorRow
from mem_core.vector.errors import VectorBackendUnavailableError, VectorIndexError

CANONICAL_SOURCE_KEY = b"mem-core.canonical_source"


def _require_lancedb() -> tuple[Any, Any]:
    """Import LanceDB and pyarrow, or raise the typed unavailable error."""
    try:
        import lancedb  # type: ignore[import-untyped]
        import pyarrow as pa  # type: ignore[import-untyped]

        return lancedb, pa
    except ImportError as exc:
        raise VectorBackendUnavailableError(
            "LanceDB was selected but its optional dependencies are unavailable. "
            "Install mem-core[lancedb] (or uv sync --extra lancedb)."
        ) from exc


class LanceStorage:
    """``VectorStorage`` over the shared Lance table.

    The engine binds ``rebuild_empty`` — its hook that publishes an
    empty table at a width (``LanceDBIndex._replace`` owns the table
    schema).  A standalone instance (the copy-first source on a
    ``store="sqlite"`` database, the ``iter_lance_vectors`` shim) has
    no hook: it reads, and inserts missing vectors into an existing
    table, but never creates or recreates a table.

    Port methods are ``async`` (house convention, ``ports.py``); each
    has a ``*_sync`` twin with the same body for adapter code that
    already runs inside ``asyncio.to_thread``.

    Args:
        db_path: Canonical SQLite database path (source-key binding).
        dim: Declared vector width new tables are created with.
        lancedb_path: LanceDB directory; default ``db_path + '.lancedb'``.
        table_name: Shared table name.
    """

    def __init__(
        self,
        db_path: str | Path,
        *,
        dim: int = 384,
        lancedb_path: str | Path | None = None,
        table_name: str = "memories",
    ) -> None:
        lancedb, _pa = _require_lancedb()
        source = Path(db_path).expanduser().resolve()
        index_path = str(lancedb_path) if lancedb_path else f"{source}.lancedb"
        self._dim = dim
        self._table_name = table_name
        self._index_path = index_path
        self._source_id = (
            hashlib.sha256(str(source).encode("utf-8")).hexdigest().encode()
        )
        self._lock = threading.RLock()
        self._closed = False
        self._in_guard = False  # track recursive guard entry
        self._db: Any = lancedb.connect(
            str(Path(index_path).expanduser().resolve()),
            read_consistency_interval=timedelta(0),
        )
        self._table: Any = None
        self._conn = sqlite3.connect(str(source), check_same_thread=False)
        self._conn.execute("PRAGMA busy_timeout = 5000")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._rebuild_empty: Callable[[int], None] | None = None

    # -- identity --------------------------------------------------------

    @property
    def conn(self) -> sqlite3.Connection:
        """The canonical SQLite connection (write guard, content reads)."""
        return self._conn

    @property
    def db(self) -> Any:
        """The LanceDB connection."""
        return self._db

    @property
    def table(self) -> Any:
        """The current table handle (None when the table does not exist)."""
        return self._table

    @table.setter
    def table(self, value: Any) -> None:
        self._table = value

    @property
    def lock(self) -> threading.RLock:
        """The per-instance RLock that serializes canonical writes."""
        return self._lock

    @property
    def dim(self) -> int:
        """The declared width new tables are created with."""
        return self._dim

    @property
    def index_path(self) -> str:
        """Local directory of the shared LanceDB index."""
        return self._index_path

    @property
    def table_name(self) -> str:
        """Name of the shared LanceDB table bound to the canonical database."""
        return self._table_name

    @property
    def in_guard(self) -> bool:
        """Whether a write guard transaction is open on this instance."""
        return self._in_guard

    def bind_rebuild_empty(self, hook: Callable[[int], None]) -> None:
        """Give the storage the engine's empty-table publish (schema owner)."""
        self._rebuild_empty = hook

    # -- write guard and handles -----------------------------------------

    @contextlib.contextmanager
    def guard(self) -> Generator[None]:
        """Serialize against canonical writes and keep failures transactional.

        Re-entrant: a call made while this instance's guard is already
        open joins that transaction (the lock is an RLock; SQLite must
        not see a nested ``BEGIN IMMEDIATE``).
        """
        with self._lock:
            if self._closed:
                raise VectorIndexError("LanceDB index is closed")
            if self._in_guard:
                yield
                return
            self._in_guard = True
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                yield
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            finally:
                self._in_guard = False

    def open_existing(self) -> None:
        """Open the latest table version and refuse cross-database reuse."""
        # Probe table existence structurally instead of string-matching
        # lancedb's error message, which can change upstream.
        if not self._db.table_exists([self._table_name]):
            self._table = None
            return
        self._table = self._db.open_table(self._table_name)
        metadata = self._table.schema.metadata or {}
        if metadata.get(CANONICAL_SOURCE_KEY) != self._source_id:
            raise VectorIndexError(
                "This LanceDB table is not owned by the selected canonical database. "
                "Choose a separate lancedb_path or lancedb_table."
            )

    def table_exists(self) -> bool:
        """Whether the shared table exists."""
        return bool(self._db.table_exists([self._table_name]))

    def _declared_width(self) -> int:
        """The open table's vector width (caller holds the lock)."""
        return int(self._table.schema.field("vector").type.list_size)

    def _ids_with_vectors(self) -> set[str]:
        """Ids carrying a non-NULL vector (caller holds the lock)."""
        if self._table is None or self._table.count_rows() == 0:
            return set()
        return {
            str(row["memory_id"])
            for row in self._table.to_arrow().to_pylist()
            if row["vector"] is not None
        }

    # -- port: has_vectors / declared_dim --------------------------------

    def has_vectors_sync(self) -> bool:
        """Whether the table carries at least one vector."""
        with self._lock:
            if self._closed:
                return False
            self.open_existing()
            return bool(self._ids_with_vectors())

    async def has_vectors(self) -> bool:
        """Port method; see :meth:`has_vectors_sync`."""
        return self.has_vectors_sync()

    def declared_dim_sync(self) -> int | None:
        """The table schema's vector width, or None without a table.

        The table schema IS the stored-dim record (single-copy
        embeddings, plan 2026-12-19 §10).
        """
        with self._lock:
            if self._closed:
                return None
            self.open_existing()
            if self._table is None:
                return None
            return self._declared_width()

    async def declared_dim(self) -> int | None:
        """Port method; see :meth:`declared_dim_sync`."""
        return self.declared_dim_sync()

    # -- port: read -------------------------------------------------------

    def vector_ids_sync(self) -> set[str]:
        """The ids that currently carry a vector.

        Content-only rows (NULL vector) are NOT returned: the re-embed
        heal pass must see them as missing so it regenerates their
        vectors.
        """
        with self._lock:
            if self._closed:
                return set()
            self.open_existing()
            return self._ids_with_vectors()

    async def vector_ids(self) -> set[str]:
        """Port method; see :meth:`vector_ids_sync`."""
        return self.vector_ids_sync()

    def read_vectors_sync(self) -> tuple[int, list[VectorRow]]:
        """Read ``(dim, rows)`` once.

        Opens the SAME table the engine owns, checks the canonical
        source key, and reads ``memory_id, project, topic_id, vector``.
        Content-only rows (NULL vector) are skipped; a missing table
        yields ``(0, [])``.
        """
        with self._lock:
            if self._closed:
                return 0, []
            self.open_existing()
            if self._table is None:
                return 0, []
            dim = self._declared_width()
            rows: list[VectorRow] = [
                (
                    str(row["memory_id"]),
                    str(row["project"]),
                    str(row["topic_id"]),
                    list(row["vector"]),
                )
                for row in self._table.to_arrow().to_pylist()
                if row["vector"] is not None
            ]
            return dim, rows

    async def read_vectors(self) -> tuple[int, list[VectorRow]]:
        """Port method; see :meth:`read_vectors_sync`."""
        return self.read_vectors_sync()

    # -- port: write ------------------------------------------------------

    def write_vectors_sync(
        self,
        rows: Iterable[VectorRow],
        *,
        replace_all: bool = False,
    ) -> int:
        """Insert the vectors the table does not carry; never overwrite.

        Content-only rows (NULL vector) receive their vector: those
        rows carry nothing to overwrite.  An id without a canonical
        ``memories`` row is skipped — the table holds canonical rows
        only, as the engine's republish does.

        Args:
            rows: ``(memory_id, project, topic_id, vector)`` rows.
            replace_all: Refused — a full Lance republish is engine-owned.

        Returns:
            The number of vectors written.

        Raises:
            VectorIndexError: ``replace_all`` is requested, or a row
                that must be written has a width other than the table's
                declared one.
        """
        if replace_all:
            raise VectorIndexError(
                "LanceStorage.write_vectors(replace_all=True) is refused: the "
                "full Lance republish is owned by LanceDBIndex._replace."
            )
        materialized = list(rows)
        _lancedb, pa = _require_lancedb()
        with self.guard():
            self.open_existing()
            if self._table is None:
                # The engine publishes the empty table (schema owner); a
                # standalone storage cannot create one.
                if self._rebuild_empty is None or not materialized:
                    return 0
                self._rebuild_empty(self._dim)
                self.open_existing()
            declared = self._declared_width()
            have = self._ids_with_vectors()
            data_rows: list[dict[str, Any]] = []
            for memory_id, _project, _topic, vector in materialized:
                if memory_id in have:
                    continue  # the store of record wins
                if len(vector) != declared:
                    raise VectorIndexError(
                        f"the Lance store carries {declared}-dim vectors but a "
                        f"{len(vector)}-dim vector for {memory_id!r} must be "
                        "published; the store switch cannot copy mismatched "
                        "widths — complete mem-core re-embed first "
                        "(plan 2026-12-21 §3.4)."
                    )
                canonical = self._conn.execute(
                    "SELECT content, project, topic_id FROM memories "
                    "WHERE memory_id = ?",
                    (memory_id,),
                ).fetchone()
                if canonical is None:
                    continue  # no canonical row: never published
                data_rows.append(
                    {
                        "memory_id": memory_id,
                        "project": canonical[1],
                        "topic_id": canonical[2],
                        "content": canonical[0],
                        # Round-trip through float32: the stored vector is
                        # exactly the value the search path computes
                        # against (the engine's index_memory convention).
                        "vector": list(
                            struct.unpack(
                                f"<{declared}f",
                                struct.pack(f"<{declared}f", *vector),
                            )
                        ),
                    }
                )
            if not data_rows:
                return 0
            data = pa.Table.from_pylist(data_rows, schema=self._table.schema)
            # ONE merge call (reviewer: the delete-then-insert fill left a
            # two-version window where a crash dropped the content-only
            # row until the next startup).  Matched rows are exactly the
            # content-only ones — every id carrying a vector was filtered
            # out above — and the update clause is conditioned on
            # ``target.vector IS NULL`` so a stored vector is never
            # overwritten even if the filter and the table ever disagree.
            # lancedb 0.42.1: ``when_matched_update_all(self, *, where:
            # Optional[str] = None)``, ``where`` is SQL over the target
            # row with a ``target.`` prefix (site-packages/lancedb/merge.py
            # :43-65).
            (
                self._table.merge_insert("memory_id")
                .when_matched_update_all(where="target.vector IS NULL")
                .when_not_matched_insert_all()
                .execute(data)
            )
            return len(data_rows)

    async def write_vectors(
        self,
        rows: Iterable[VectorRow],
        *,
        replace_all: bool = False,
    ) -> int:
        """Port method; see :meth:`write_vectors_sync`."""
        return self.write_vectors_sync(rows, replace_all=replace_all)

    # -- port: recreate --------------------------------------------------

    def recreate_for_dim_sync(self, dim: int) -> None:
        """Replace the table with an empty one declared at *dim*.

        The Lance table IS the vector store: recreating it empties it,
        and the re-embed run regenerates every vector from canonical
        content.  Canonical content and metadata are untouched.  Needs
        the engine's empty-table publish (schema owner).
        """
        with self.guard():
            self.open_existing()
            if self._rebuild_empty is None:
                raise VectorIndexError(
                    "LanceStorage.recreate_for_dim needs the engine's "
                    "empty-table publish (bind_rebuild_empty)."
                )
            self._dim = dim
            self._rebuild_empty(dim)

    async def recreate_for_dim(self, dim: int) -> None:
        """Port method; see :meth:`recreate_for_dim_sync`."""
        self.recreate_for_dim_sync(dim)

    async def has_scope_columns(self) -> bool:
        """Lance rows always carry their scope columns."""
        return True

    # -- lifecycle --------------------------------------------------------

    def close(self) -> None:
        """Release the canonical SQLite connection and the LanceDB handle."""
        with self._lock:
            if not self._closed:
                self._table = None
                try:
                    self._db.close()
                finally:
                    self._db = None
                    self._conn.close()
                    self._closed = True
