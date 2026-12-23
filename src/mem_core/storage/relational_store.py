"""SQLite-backed relational store adapter for mem_core.

Implements the :class:`~mem_core.ports.MemoryStore` port over a single
SQLite database.  Uses the migration-1 schema (topics / memories /
strands).  Search methods delegate to injected index adapters; CRUD
operations are fully implemented here.

No LLM in write path · verbatim text is source of truth · offline by
default.

Single-copy embeddings (plan 2026-12-19 §10, L5b): this store holds NO
embedding vectors.  Stored vectors live only in the Lance table; the
``memories`` table keeps ``embedding_model_id`` (metadata) and the
verbatim ``content``.  ``append`` ignores the ``Memory.embedding`` field;
readers return ``embedding=None``.  The write path feeds vectors to the
vector index through ``index_memory`` (see :mod:`mem_core.storer`).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import sqlite3
import typing
from collections import deque
from collections.abc import Generator
from pathlib import Path
from typing import Literal, NamedTuple

from mem_core.storage.migrations import apply_migrations
from mem_core.types import Hit, Memory, OutboxOp, Scope

if typing.TYPE_CHECKING:
    from mem_core.ports import LexicalIndex, Outbox, VectorIndex

_LOG = logging.getLogger(__name__)

_HISTORY_MAX_ENTRIES = 128
_FIND_STRANDS_FOR = """\
SELECT strand_id, source_id, target_id FROM strands
WHERE source_id = ? AND link_type = ?
UNION ALL
SELECT strand_id, source_id, target_id FROM strands
WHERE target_id = ? AND link_type = ? AND source_id <> ?
ORDER BY strand_id
"""


class HistoryEntry(NamedTuple):
    memory: Memory
    direction: Literal["anchor", "predecessor", "successor"]
    strand_id: str | None


class SupersedesHistory(NamedTuple):
    entries: list[HistoryEntry]
    dangling: list[tuple[str, str]]
    dangling_count: int
    truncated: bool


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def normalize_embedding(embedding: list[float]) -> list[float]:
    """Normalize an embedding to unit length (L2 normalization).

    Stored embeddings are normalized so that vec0 L2 distance on unit
    vectors is equivalent to cosine similarity:
    ``‖a - b‖² = 2 - 2·cos(θ)``.
    This keeps vec0, Lance flat search, and any cosine scorer ranking
    identically on the same vectors.

    Zero vectors are returned as-is (division by zero guard).

    Args:
        embedding: Dense vector (any magnitude).

    Returns:
        Unit-length vector with the same direction.
    """
    norm = math.sqrt(sum(v * v for v in embedding))
    if norm == 0.0:
        return embedding
    return [v / norm for v in embedding]


def _open_store_connection(
    db_path: str | None = None,
) -> sqlite3.Connection:
    """Open a new SQLite connection with storage conveniences.

    Applies these pragmas at connect time:

    * ``journal_mode = WAL`` — concurrent readers don't block writers.
    * ``busy_timeout = 5000`` — 5-second wait on lock contention.
    * ``foreign_keys = ON`` — referential integrity enforced.

    Args:
        db_path: Database file path, or ``None`` for in-memory.

    Returns:
        A configured :class:`sqlite3.Connection`.
    """
    conn = sqlite3.connect(db_path or ":memory:", check_same_thread=False)
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


# ---------------------------------------------------------------------------
# Error hierarchy
# ---------------------------------------------------------------------------


class RelationalStoreError(Exception):
    """Base error for :class:`RelationalStore` adapter failures.

    Raising typed errors (not bare ``RuntimeError``) lets the CLI
    translate storage failures into user-facing messages without
    inspecting exception strings, per the mem_core error-hierarchy
    convention (AGENT.md: exception hierarchies live in mem_core).
    """


class TransactionReentrancyError(RelationalStoreError):
    """Raised when ``tx()`` is entered while another transaction is open.

    Transactions are single-owner: exactly one ``tx()`` context may be
    active per store instance at a time.  While it is open, any second
    (re-entrant or concurrent) ``tx()`` entry raises this error instead
    of silently folding the inner caller's writes into the outer
    transaction and skipping its own commit.
    """


# ---------------------------------------------------------------------------
# RelationalStore
# ---------------------------------------------------------------------------


class RelationalStore:
    """SQLite-backed relational store implementing the :class:`MemoryStore` port.

    Wraps a single SQLite database with the migration-1 schema
    (topics / memories / strands).  Vector and lexical search delegate
    to injected index adapters; CRUD operations are fully implemented
    here with idempotent writes via ``ON CONFLICT(idempotency_key)``.

    Single-copy embeddings (plan §10, L5b): no embedding vectors are
    stored here — the Lance table holds them.  ``append`` ignores
    ``Memory.embedding``; readers return ``embedding=None``; vector
    updates go through the vector index (``index_memory``) plus
    :meth:`update_embedding_model` for the metadata column.

    Concurrency: WAL mode + 5-second busy_timeout handles contention
    from multiple writer processes.  All async port methods delegate
    to sync sqlite3 via :func:`asyncio.to_thread`.

    Args:
        db_path: Database file path, or ``None`` for in-memory.
        vector_index: Vector search adapter (``None`` → ``search_vectors``
            raises :class:`RuntimeError`).
        lexical_index: Lexical search adapter (``None`` →
            ``search_lexical`` raises :class:`RuntimeError`).

    Usage:
        >>> from mem_core.storage.relational_store import RelationalStore
        >>> store = RelationalStore(":memory:")
        >>> try:
        ...     await store.append(memory)
        ...     mem = await store.find_memory("mem-1")
        ... finally:
        ...     store.close()
    """

    _conn: sqlite3.Connection
    _vector_index: VectorIndex | None
    _lexical_index: LexicalIndex | None
    _outbox: Outbox | None
    _in_tx: bool

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        vector_index: VectorIndex | None = None,
        lexical_index: LexicalIndex | None = None,
        outbox: Outbox | None = None,
    ) -> None:
        path_str: str | None = str(db_path) if db_path is not None else None
        self._conn = _open_store_connection(path_str)
        apply_migrations(self._conn)
        self._vector_index = vector_index
        self._lexical_index = lexical_index
        self._outbox = outbox
        self._in_tx = False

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

    @contextlib.contextmanager
    def tx(
        self,
    ) -> Generator[RelationalStore]:
        """Transaction context manager (single-owner).

        Groups statements in a single explicit transaction.  Commits
        on success, rolls back on exception.  While active, individual
        methods (``append``, ``upsert_topic``, ``upsert_room``) skip
        their own commits so the outer transaction controls the
        boundary — the transaction owner calls ``commit`` via the
        context manager itself.

        Transactions are **single-owner**: entering ``tx()`` while a
        transaction is already open on this store instance (re-entrant
        nesting or a concurrent caller sharing the instance) raises
        :class:`TransactionReentrancyError` instead of silently folding
        the second caller's statements into the first owner's boundary
        and skipping its own commit.  Nothing in mem_core nests
        ``tx()`` — callers that need grouped writes must wait for the
        open transaction to finish first.

        Yields:
            The store instance (for chaining).

        Raises:
            TransactionReentrancyError: If a transaction is already
                open on this store instance.
        """
        if self._in_tx:
            raise TransactionReentrancyError(
                "tx() re-entry detected: this RelationalStore already has an "
                "open transaction, and transactions are single-owner.  The "
                "pending transaction must commit or roll back before this "
                "caller may open its own."
            )
        self._in_tx = True
        self._conn.execute("BEGIN")
        try:
            yield self
            self._conn.commit()
        except Exception:
            try:
                self._conn.rollback()
            except sqlite3.ProgrammingError:
                pass  # no active transaction
            raise
        finally:
            self._in_tx = False

    # -- Outbox call sites (clusters plan §3.1.1) ----------------------------

    async def _record_outbox(self, memory_id: str, project: str, op: OutboxOp) -> None:
        """Record a pending sync event; upsert failures never block.

        The outbox is optional: with no outbox injected this is a no-op
        and store behavior is unchanged.  A failing :meth:`Outbox.record`
        is logged with the memory id only — never memory content — and
        the caller proceeds with the memory write regardless.  A stray
        or missing outbox row is allowed by plan §3.1; an unrecorded
        memory write never is.

        The exception is ``op="delete"`` (review fix): the delete row IS
        the forget intent.  Swallowing its failure leaves the memory
        gone locally while its cluster file stays forever — no tombstone,
        no propagation, other members keep the content.  Delete-record
        failures therefore PROPAGATE, before any store mutation: the
        memory survives to be forgotten again once the outbox is
        healthy.

        Args:
            memory_id: The memory whose state changed.
            project: Project scope of the memory.
            op: ``"upsert"`` (memory written) or ``"delete"`` (forgotten).
        """
        if self._outbox is None:
            return
        try:
            await self._outbox.record(memory_id, project, op)
        except Exception:
            if op == "delete":
                # The delete row is the forget intent — fail closed
                # (review fix); the store is untouched at this point
                # (the record runs before any removal).
                raise
            _LOG.warning(
                "outbox record failed for memory_id=%s; memory write continues",
                memory_id,
                exc_info=True,
            )

    # -- Port: append -----------------------------------------------------

    async def append(self, memory: Memory) -> str:
        """Insert a memory with idempotency guarantee.

        Uses ``ON CONFLICT(idempotency_key) DO NOTHING`` so that
        replaying the same memory is a no-op that returns the existing
        memory id.

        Single-copy embeddings (plan §10, L5b): the ``embedding`` field
        of *memory* is NOT stored — vectors live only in the Lance table,
        and the write path indexes them via ``index_memory``.  The field
        is accepted (callers build a full :class:`~mem_core.types.Memory`
        record) and ignored.

        Args:
            memory: Memory record (``memory_id`` may be absent/empty).

        Returns:
            The ``memory_id`` (generated or existing).
        """
        # Record before the write — covers both the new-row branch and the
        # replay/conflict branch of :meth:`_append` (stray-row-allowed per
        # plan §3.1; a memory write with no record is what must never happen).
        await self._record_outbox(memory.memory_id, memory.project, "upsert")
        return await asyncio.to_thread(self._append, memory)

    def _append(self, memory: Memory) -> str:
        """Sync append implementation."""
        cursor = self._conn.execute(
            """\
            INSERT INTO memories (
                memory_id, project, topic_id, content,
                idempotency_key, embedding_model_id,
                source_uri, span, observed_at,
                importance, event_from, event_to,
                created_at, category, sub_category, room_id, expired_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(idempotency_key) DO NOTHING
            """,
            (
                memory.memory_id,
                memory.project,
                memory.topic_id,
                memory.content,
                memory.idempotency_key,
                memory.embedding_model_id,
                memory.source_uri,
                memory.span,
                memory.observed_at,
                memory.importance,
                memory.event_from,
                memory.event_to,  # event_to — pass memory's value
                memory.created_at,
                memory.category,
                memory.subcategory,
                memory.room_id,
                memory.expired_at,  # expired_at — pass memory's value
            ),
        )

        if cursor.rowcount > 0:
            # Track occurrence in the same transaction as the memory INSERT.
            self._conn.execute(
                """\
                INSERT OR IGNORE INTO occurrences
                    (memory_id, project, source_uri, observed_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    memory.memory_id,
                    memory.project,
                    memory.source_uri,
                    memory.observed_at,
                ),
            )
            if not self._in_tx:
                self._conn.commit()
            return memory.memory_id

        # Conflict on idempotency_key — return existing memory_id.
        #
        # The INSERT ... DO NOTHING still opened an implicit transaction
        # (Python sqlite3 auto-BEGINs on INSERT), even though no row was
        # written.  Leaving it open pins the WAL write lock until the
        # next commit or close, so any write from a *different*
        # connection (e.g. the vec index's index_memory) blocks until
        # its busy timeout expires and fails with "database is locked".
        #
        # End the no-op transaction with a commit (not a rollback): this
        # method runs no statement before the INSERT (ensure_topic is a
        # separate top-level call), so the transaction contains only the
        # no-op insert — commit discards nothing, and commit matches the
        # convention used by every other write method in this file.  A
        # rollback would also be state-safe here but loses nothing and
        # reads as if it might undo unrelated work, which it can't.
        # Inside tx() (_in_tx) the outer owner controls the boundary and
        # its exit-commit closes this transaction — skip our own.
        #
        # Occurrence INSERT runs on the conflict path too, **before** the
        # commit guard, in the same transaction as the memory INSERT.
        self._conn.execute(
            """\
            INSERT OR IGNORE INTO occurrences
                (memory_id, project, source_uri, observed_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                memory.memory_id,
                memory.project,
                memory.source_uri,
                memory.observed_at,
            ),
        )
        if not self._in_tx:
            self._conn.commit()

        existing = self._conn.execute(
            "SELECT memory_id FROM memories WHERE idempotency_key = ?",
            (memory.idempotency_key,),
        ).fetchone()
        if existing is None:
            raise RuntimeError(
                f"idempotency_key conflict but row not found: {memory.idempotency_key}"
            )
        return str(existing[0])

    # -- Port: search_vectors (delegate) ----------------------------------

    async def search_vectors(
        self,
        query_embedding: list[float],
        *,
        k: int = 10,
        scope: Scope | None = None,
    ) -> list[Hit]:
        """Vector KNN search — delegates to injected adapter.

        Raises :class:`RuntimeError` if no ``vector_index`` was
        injected at construction.

        Args:
            query_embedding: Dense query vector.
            k: Maximum number of results.
            scope: Optional project/topic scoping.

        Returns:
            Ranked hits (highest score first).

        Raises:
            RuntimeError: If ``vector_index`` is ``None``.
        """
        if self._vector_index is None:
            raise RuntimeError(
                "vector_index adapter not set; pass a VectorIndex to the constructor"
            )
        return await self._vector_index.search(query_embedding, k=k, scope=scope)

    # -- Port: search_lexical (delegate) ----------------------------------

    async def search_lexical(
        self,
        query: str,
        *,
        k: int = 10,
        scope: Scope | None = None,
    ) -> list[Hit]:
        """Lexical (BM25) search — delegates to injected adapter.

        Raises :class:`RuntimeError` if no ``lexical_index`` was
        injected at construction.

        Args:
            query: Free-text query for FTS5.
            k: Maximum number of results.
            scope: Optional project/topic scoping.

        Returns:
            Ranked hits (highest score first).

        Raises:
            RuntimeError: If ``lexical_index`` is ``None``.
        """
        if self._lexical_index is None:
            raise RuntimeError(
                "lexical_index adapter not set; pass a LexicalIndex to the constructor"
            )
        return await self._lexical_index.search(query, k=k, scope=scope)

    # -- Port: find_memory ------------------------------------------------

    async def find_memory(self, memory_id: str) -> Memory | None:
        """Look up a single memory by id.

        Args:
            memory_id: The memory identifier.

        Returns:
            The ``Memory`` record, or ``None`` if not found.
        """
        return await asyncio.to_thread(self._find_memory, memory_id)

    def _find_memory(self, memory_id: str) -> Memory | None:
        """Sync find_memory implementation."""
        row = self._conn.execute(
            """\
            SELECT memory_id, project, topic_id, content,
                   idempotency_key, embedding_model_id, source_uri,
                   span, observed_at, importance, event_from, event_to,
                   created_at, category, sub_category, room_id, expired_at
            FROM memories
            WHERE memory_id = ?
            """,
            (memory_id,),
        ).fetchone()

        if row is None:
            return None

        return Memory(
            memory_id=row[0],
            project=row[1],
            topic_id=row[2],
            content=row[3],
            embedding=None,  # single-copy embeddings: vectors live in Lance
            idempotency_key=row[4],
            embedding_model_id=row[5],
            source_uri=row[6],
            span=row[7],
            observed_at=row[8],
            importance=row[9],
            event_from=row[10] if row[10] is not None else None,  # DB NULL → None
            event_to=row[11],  # event_to
            created_at=row[12],
            category=row[13],
            subcategory=row[14],
            room_id=row[15],
            expired_at=row[16] if row[16] is not None else None,
        )

    # -- Port: upsert_room -----------------------------------------------

    async def upsert_room(self, room_id: str, name: str) -> str:
        """Compatibility room upsert — no-op, returns room_id unchanged.

        Exists per design.md compat contract; drives nothing in the
        migration-1 schema.

        Args:
            room_id: Room identifier.
            name: Room display name (ignored).

        Returns:
            The ``room_id`` (unchanged).
        """
        return room_id

    # -- Extra: upsert_topic (sanctioned per spec) -------------------------

    async def upsert_topic(
        self,
        topic_id: str,
        project: str,
        name: str,
        category: str | None = None,
        subcategory: str | None = None,
    ) -> None:
        """Insert or update a topic.

        Args:
            topic_id: Topic identifier.
            project: Project this topic belongs to.
            name: Topic display name.
            category: Optional topic category.
            subcategory: Optional topic sub-category.
        """
        await asyncio.to_thread(
            self._upsert_topic, topic_id, project, name, category, subcategory
        )

    def _upsert_topic(
        self,
        topic_id: str,
        project: str,
        name: str,
        category: str | None,
        subcategory: str | None,
    ) -> None:
        """Sync topic upsert implementation."""
        self._conn.execute(
            """\
            INSERT INTO topics (topic_id, project, name, category, sub_category)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(topic_id) DO UPDATE SET
                project      = excluded.project,
                name         = excluded.name,
                category     = excluded.category,
                sub_category = excluded.sub_category
            """,
            (topic_id, project, name, category, subcategory),
        )
        if not self._in_tx:
            self._conn.commit()

    # -- Extra: counts (sanctioned per 1.15 spec) -------------------------

    def counts(self) -> dict[str, int]:
        """Return row counts for the core tables.

        Convenience method for the CLI status command — performs
        ``COUNT(*)`` queries against ``memories``, ``topics``,
        ``strands``, and ``occurrences``.

        Returns:
            ``{"memories": N, "topics": N, "strands": N, "occurrences": N}``.
        """
        mem_count = self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        topic_count = self._conn.execute("SELECT COUNT(*) FROM topics").fetchone()[0]
        strand_count = self._conn.execute("SELECT COUNT(*) FROM strands").fetchone()[0]
        occ_count = (
            self._conn.execute("SELECT COUNT(*) FROM occurrences").fetchone()[0]
            if self._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name='occurrences'"
            ).fetchone()
            else 0
        )
        return {
            "memories": mem_count,
            "topics": topic_count,
            "strands": strand_count,
            "occurrences": occ_count,
        }

    # -- Extra: add_strand (sanctioned per 1.17) --------------------------

    async def add_strand(
        self,
        strand_id: str,
        source_id: str,
        target_id: str,
        link_type: str,
        weight: float = 1.0,
    ) -> None:
        """Insert a strand with idempotent guard.

        Uses ``INSERT OR IGNORE`` on ``strand_id`` so that replaying
        the same strand is a no-op.

        Args:
            strand_id: Unique strand identifier (PK).
            source_id: Source memory_id (FK → memories).
            target_id: Target memory_id (FK → memories).
            link_type: One of ``"near"``, ``"caused"``, ``"supersedes"``.
            weight: Edge weight (default 1.0).
        """
        await asyncio.to_thread(
            self._add_strand, strand_id, source_id, target_id, link_type, weight
        )

    async def find_strands_for(
        self, memory_id: str, link_type: str
    ) -> list[tuple[str, str, str]]:
        """Return (strand_id, source_id, target_id) for typed incident strands."""
        return await asyncio.to_thread(
            lambda: list(self._find_strands_for(memory_id, link_type))
        )

    def _find_strands_for(
        self, memory_id: str, link_type: str
    ) -> Generator[tuple[str, str, str]]:
        cursor = self._conn.execute(
            _FIND_STRANDS_FOR, (memory_id, link_type, memory_id, link_type, memory_id)
        )
        with contextlib.closing(cursor):
            yield from cursor

    async def find_supersedes_history(self, memory_id: str) -> SupersedesHistory | None:
        """Walk both directions in BFS order, taking incident edges by strand ID."""
        return await asyncio.to_thread(self._find_supersedes_history, memory_id)

    def _find_supersedes_history(self, memory_id: str) -> SupersedesHistory | None:
        anchor = self._find_memory(memory_id)
        if anchor is None:
            return None
        entries = [HistoryEntry(anchor, "anchor", None)]
        dangling: list[tuple[str, str]] = []
        dangling_count = 0
        seen = {memory_id}
        queue = deque([memory_id])
        while queue:
            current_id = queue.popleft()
            with contextlib.closing(
                self._find_strands_for(current_id, "supersedes")
            ) as strands:
                for strand_id, source_id, target_id in strands:
                    outgoing = source_id == current_id
                    neighbor_id = target_id if outgoing else source_id
                    if neighbor_id in seen:
                        continue
                    memory = self._find_memory(neighbor_id)
                    if memory is None:
                        dangling_count += 1
                        if len(dangling) < _HISTORY_MAX_ENTRIES:
                            dangling.append((strand_id, neighbor_id))
                    elif len(entries) == _HISTORY_MAX_ENTRIES:
                        return SupersedesHistory(
                            entries, dangling, dangling_count, True
                        )
                    else:
                        entries.append(
                            HistoryEntry(
                                memory,
                                "predecessor" if outgoing else "successor",
                                strand_id,
                            )
                        )
                        seen.add(neighbor_id)
                        queue.append(neighbor_id)
        return SupersedesHistory(entries, dangling, dangling_count, False)

    def _add_strand(
        self,
        strand_id: str,
        source_id: str,
        target_id: str,
        link_type: str,
        weight: float,
    ) -> None:
        """Sync add_strand implementation."""
        self._conn.execute(
            """\
            INSERT OR IGNORE INTO strands (strand_id, source_id, target_id,
                                          link_type, weight)
            VALUES (?, ?, ?, ?, ?)
            """,
            (strand_id, source_id, target_id, link_type, weight),
        )
        if not self._in_tx:
            self._conn.commit()

    # -- Extra: add_occurrence (sanctioned per 2.3) -------------------------

    async def add_occurrence(
        self,
        memory_id: str,
        project: str,
        source_uri: str | None,
        observed_at: str | None,
    ) -> None:
        """Insert an occurrence with idempotent guard.

        Uses ``INSERT OR IGNORE`` on the unique index so that
        replaying the same occurrence is a no-op.

        Args:
            memory_id: Content-derived memory identifier (FK → memories).
            project: Project scope.
            source_uri: Source of this observation.
            observed_at: When first observed.
        """
        await self._record_outbox(memory_id, project, "upsert")
        await asyncio.to_thread(
            self._add_occurrence, memory_id, project, source_uri, observed_at
        )

    def _add_occurrence(
        self,
        memory_id: str,
        project: str,
        source_uri: str | None,
        observed_at: str | None,
    ) -> None:
        """Sync add_occurrence implementation."""
        self._conn.execute(
            """\
            INSERT OR IGNORE INTO occurrences
                (memory_id, project, source_uri, observed_at)
            VALUES (?, ?, ?, ?)
            """,
            (memory_id, project, source_uri, observed_at),
        )
        if not self._in_tx:
            self._conn.commit()

    # -- Extra: bulk readers (sanctioned per 1.17) -------------------------

    async def list_memories(self) -> list[Memory]:
        """Return all memories in the store.

        Bulk reader — sanctioned for exchange export.  Loads all
        memories from the database.  Single-copy embeddings (plan §10,
        L5b): every record carries ``embedding=None`` — stored vectors
        live only in the Lance table.

        Returns:
            List of :class:`Memory` records.
        """
        return await asyncio.to_thread(self._list_memories)

    def _list_memories(self) -> list[Memory]:
        """Sync list_memories implementation."""
        rows = self._conn.execute(
            """\
            SELECT memory_id, project, topic_id, content,
                   idempotency_key, embedding_model_id, source_uri,
                   span, observed_at, importance, event_from, event_to,
                   created_at, category, sub_category, room_id, expired_at
            FROM memories
            """
        ).fetchall()

        result: list[Memory] = []
        for row in rows:
            result.append(
                Memory(
                    memory_id=row[0],
                    project=row[1],
                    topic_id=row[2],
                    content=row[3],
                    embedding=None,  # single-copy embeddings: vectors live in Lance
                    idempotency_key=row[4],
                    embedding_model_id=row[5],
                    source_uri=row[6],
                    span=row[7],
                    observed_at=row[8],
                    importance=row[9],
                    # event_from — DB NULL → None
                    event_from=(row[10] if row[10] is not None else None),
                    event_to=row[11],  # event_to
                    created_at=row[12],
                    category=row[13],
                    subcategory=row[14],
                    room_id=row[15],
                    expired_at=row[16] if row[16] is not None else None,
                )
            )
        return result

    async def list_topics(self) -> list[tuple[str, str, str, str | None, str | None]]:
        """Return all topics with project.

        Bulk reader — sanctioned for exchange export.  Each topic is
        returned as a 5-tuple ``(topic_id, name, project, category, subcategory)``.

        Returns:
            List of topic tuples.
        """
        return await asyncio.to_thread(self._list_topics)

    def _list_topics(self) -> list[tuple[str, str, str, str | None, str | None]]:
        """Sync list_topics implementation."""
        rows = self._conn.execute(
            "SELECT topic_id, name, project, category, sub_category FROM topics"
        ).fetchall()
        return [(row[0], row[1], row[2], row[3], row[4]) for row in rows]

    async def list_strands(self) -> list[tuple[str, str, str, float]]:
        """Return all strands in the store.

        Bulk reader — sanctioned for exchange export.  Each strand is
        returned as a tuple ``(source_id, target_id, link_type, weight)``.

        Returns:
            List of strand tuples.
        """
        return await asyncio.to_thread(self._list_strands)

    def _list_strands(self) -> list[tuple[str, str, str, float]]:
        """Sync list_strands implementation."""
        rows = self._conn.execute(
            "SELECT source_id, target_id, link_type, weight FROM strands"
        ).fetchall()
        return [(row[0], row[1], row[2], row[3]) for row in rows]

    # -- Extra: list_occurrences (sanctioned per 2.3) ----------------------

    def list_occurrences(
        self,
    ) -> list[tuple[str, str, str | None, str | None]]:
        """Return all occurrences in the store.

        Bulk reader — sanctioned for exchange export.  Each occurrence
        is returned as a 4-tuple ``(memory_id, project, source_uri, observed_at)``.

        Returns:
            List of occurrence tuples.
        """
        rows = self._conn.execute(
            "SELECT memory_id, project, source_uri, observed_at FROM occurrences"
        ).fetchall()
        return [(row[0], row[1], row[2], row[3]) for row in rows]

    # -- Extra: embedding_state (sanctioned per wave-B guard) --------------

    async def embedding_state(self) -> str | None:
        """Return the embedding model id of the store's first memory.

        Lightweight compatibility probe for the write-path guard.  Single-copy
        embeddings (plan §10, L5b): the store holds no vectors, so only the
        ``embedding_model_id`` metadata column is read here — the embedding
        dimension lives in the Lance table metadata (and is enforced by the
        vector index at open/index time), not in SQLite.

        Returns:
            The ``embedding_model_id`` of the first memory, or ``None``
            when the store holds no memories.
        """
        return await asyncio.to_thread(self._embedding_state)

    def _embedding_state(self) -> str | None:
        """Sync embedding_state implementation."""
        row = self._conn.execute(
            """\
            SELECT embedding_model_id
            FROM memories
            LIMIT 1
            """
        ).fetchone()
        if row is None:
            return None
        return str(row[0])

    # -- Extra: update_embedding_model ------------------------------------

    async def update_embedding_model(
        self,
        memory_id: str,
        embedding_model_id: str,
    ) -> None:
        """Update a memory's embedding model identifier (metadata only).

        Unlike :meth:`append`, this does NOT use idempotency-key
        locking — it targets a specific ``memory_id`` with an
        ``UPDATE`` statement.  Raises :class:`ValueError` if the
        target row does not exist (data integrity guard).

        Single-copy embeddings (plan §10, L5b): there is no vector to
        write here — the re-embed flow writes vectors through the vector
        index (``index_memory``) and records the model id with this
        method (successor of ``update_embedding``, §10.4).

        Args:
            memory_id: The memory to update.
            embedding_model_id: Which model produced the current embedding.

        Raises:
            ValueError: If no row matches *memory_id*.
        """
        # The outbox record needs the memory's project, which this method
        # does not take as a parameter — look it up before the write.  A
        # missing row records nothing; the UPDATE below raises ValueError
        # exactly as before.
        project = await asyncio.to_thread(self._project_of, memory_id)
        if project is not None:
            await self._record_outbox(memory_id, project, "upsert")
        await asyncio.to_thread(
            self._update_embedding_model, memory_id, embedding_model_id
        )

    def _project_of(self, memory_id: str) -> str | None:
        """Return the project of a memory row, or ``None`` if absent."""
        row = self._conn.execute(
            "SELECT project FROM memories WHERE memory_id = ?", (memory_id,)
        ).fetchone()
        return str(row[0]) if row is not None else None

    def _update_embedding_model(
        self,
        memory_id: str,
        embedding_model_id: str,
    ) -> None:
        """Sync update_embedding_model implementation."""
        cursor = self._conn.execute(
            """\
            UPDATE memories
            SET embedding_model_id = ?
            WHERE memory_id = ?
            """,
            (embedding_model_id, memory_id),
        )
        if not self._in_tx:
            self._conn.commit()
        if cursor.rowcount == 0:
            raise ValueError(
                f"update_embedding_model: memory_id '{memory_id}' not found in store"
            )

    # -- Extra: forget (plan §3.8 / segment 3.15) --------------------------

    async def forget(self, memory_id: str) -> None:
        """Permanently delete a memory and everything derived from it.

        Ordering (plan §3.8 and §3.1.1):

        1. The outbox ``"delete"`` row is recorded **before anything is
           removed** — and the delete row IS the forget intent (review
           fix): a failing record PROPAGATES before any removal, so the
           memory is never gone locally while its cluster file stays
           forever.  Recording coalesces with a pending ``"upsert"`` row
           for the same id (one row per id, op refreshed in place).
        2. The injected vector adapter's
           :meth:`~mem_core.ports.VectorIndex.remove` runs next —
           removal precedes the store delete.  For vec0/Lance the
           derived entry is provisional until the canonical row goes in
           step 3 (a reconcile would otherwise re-derive it); for
           exact-scan the adapter's remove IS the canonical delete on
           its own connection, making step 3 a no-op for that id.
           With no vector adapter injected there is no vector entry to
           remove — the step is skipped silently (a bare store has no
           derived vector state).
        3. One store transaction deletes dependent strand rows first
           (``strands`` reference ``memories`` without ``ON DELETE``),
           then the ``memories`` row; ``occurrences`` cascade by FK
           (``ON DELETE CASCADE``).  The FTS5 ``memories_fts_ad``
           trigger cleans the full-text entry automatically on the row
           delete — no explicit FTS code (and nothing to clean when the
           FTS schema was never created).

        An unknown ``memory_id`` is a **silent no-op**: there is no
        project to record, nothing to remove, and absence is the goal
        state — no error, no outbox row, no vector work.

        A forget that fails after step 1 (e.g. the vector adapter
        raises) propagates its exception **before** any store mutation;
        the store is left unchanged.  The outbox lives in a separate
        database file and cannot join the store transaction, so a
        failed forget may leave a ``"delete"`` row beside a memory
        the store still holds — an interrupted forget.  The next push
        treats that row as the delete intent (it removes the cluster
        file when the cluster index holds one) and completes the
        forget then — its cycle calls :meth:`forget` again on the
        still-stored copy before anything is applied
        (:func:`mem_core.sync.push._complete_forgets`), so the
        backfill of a later push never exports the deleted memory
        again.

        Args:
            memory_id: The memory to delete.  Unknown ids are ignored.
        """
        # The outbox record needs the memory's project — look it up
        # before removing anything (same pattern as update_embedding).
        project = await asyncio.to_thread(self._project_of, memory_id)
        if project is None:
            return  # unknown id: silent no-op (absence is the goal state)
        await self._record_outbox(memory_id, project, "delete")
        if self._vector_index is not None:
            # remove() is on the VectorIndex port (segment 3.14); a
            # failing remove propagates before any store mutation.
            await self._vector_index.remove(memory_id)
        await asyncio.to_thread(self._forget, memory_id)

    def _forget(self, memory_id: str) -> None:
        """Sync forget implementation: strands first, then the memory row.

        Runs inside :meth:`tx` — one transaction, commit on exit,
        rollback on raise.  Raw statements need no per-statement
        commits (the ``_in_tx`` guard applies to the sanctioned
        methods only).

        Args:
            memory_id: The memory to delete.
        """
        with self.tx():
            self._conn.execute(
                "DELETE FROM strands WHERE source_id = ? OR target_id = ?",
                (memory_id, memory_id),
            )
            self._conn.execute("DELETE FROM memories WHERE memory_id = ?", (memory_id,))
        # occurrences cascade via the FK (ON DELETE CASCADE, migration 003);
        # the FTS5 delete trigger fires on the memories-row delete.
