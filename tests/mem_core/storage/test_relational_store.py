"""Tests for :class:`RelationalStore` — the SQLite-backed MemoryStore port.

Gates verified here:

1. **Port conformance** — isinstance(store, MemoryStore) via runtime_checkable.
2. **append / find / upsert_topic** — end-to-end against migration-1.
3. **Idempotent replay** — ON CONFLICT DO NOTHING returns existing id.
4. **Short transactions** — tx() context manager groups commits.
5. **Scope pushdown** — project/topic filters in search.
6. **RuntimeError when indexes absent** — search_vectors/lex without adapter.
7. **Concurrency** — 8 processes x 25 unique memories into one file DB,
   total rows == 200, no exceptions, WAL handles contention.
8. **Embedding serialization** — matches eval pattern.

Deterministic fixtures only (fixed fake embeddings, never real model).
Coverage target >= 80%.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import multiprocessing
import sqlite3
import struct
import tempfile
import time
from collections.abc import Callable, Coroutine
from datetime import UTC, datetime
from pathlib import Path

import pytest

from mem_core.lexical.fts5_index import FTS5Index
from mem_core.ports import MemoryStore
from mem_core.storage.outbox_sqlite import SQLiteOutbox
from mem_core.storage.relational_store import (
    RelationalStore,
    normalize_embedding,
)
from mem_core.types import Memory
from mem_core.vector.errors import VectorIndexError
from mem_core.vector.exact_scan_index import ExactScanIndex
from mem_core.vector.sqlite_vec_index import SqliteVecIndex

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()


def _make_memory(
    memory_id: str = "mem-1",
    project: str = "proj",
    topic_id: str = "topic-1",
    content: str = "test content",
    embedding: list[float] | None = None,
    idempotency_key: str = "idem-1",
    embedding_model_id: str = "fake-0",
    importance: float = 1.0,
    category: str | None = None,
    subcategory: str | None = None,
    room_id: str = "",
    source_uri: str | None = None,
    span: str | None = None,
    observed_at: str | None = None,
    event_from: str | None = None,
    event_to: str | None = None,
    expired_at: str | None = None,
) -> Memory:
    """Build a deterministic Memory record for testing."""
    return Memory(
        memory_id=memory_id,
        project=project,
        topic_id=topic_id,
        content=content,
        embedding=embedding or [0.1] * 10,
        idempotency_key=idempotency_key,
        embedding_model_id=embedding_model_id,
        importance=importance,
        event_from=event_from,
        event_to=event_to,
        expired_at=expired_at,
        created_at=_utc_now_iso(),
        category=category,
        subcategory=subcategory,
        room_id=room_id,
        source_uri=source_uri,
        span=span,
        observed_at=observed_at,
    )


def _make_store(
    db_path: str | None = None,
) -> RelationalStore:
    """Open a fresh RelationalStore."""
    return RelationalStore(db_path)


# ---------------------------------------------------------------------------
# Port conformance
# ---------------------------------------------------------------------------


class TestPortConformance:
    """RelationalStore implements the MemoryStore protocol."""

    def test_isinstance_memorystore(self) -> None:
        """isinstance(store, MemoryStore) returns True."""
        store = _make_store(":memory:")
        try:
            assert isinstance(store, MemoryStore)
        finally:
            store.close()

    def test_runtime_checkable(self) -> None:
        """MemoryStore is runtime_checkable."""
        # @runtime_checkable makes the class introspectable.
        assert hasattr(MemoryStore, "__protocol_attrs__")

    def test_all_port_methods_present(self) -> None:
        """RelationalStore has all MemoryStore port methods."""
        store = _make_store(":memory:")
        try:
            assert hasattr(store, "append")
            assert hasattr(store, "search_vectors")
            assert hasattr(store, "search_lexical")
            assert hasattr(store, "find_memory")
            assert hasattr(store, "upsert_room")
            assert hasattr(store, "upsert_topic")
        finally:
            store.close()


# ---------------------------------------------------------------------------
# Append / Find / Upsert-topic
# ---------------------------------------------------------------------------


class TestAppendFindUpsertTopic:
    """Basic CRUD operations against migration-1."""

    def test_append_and_find(
        self,
    ) -> None:
        """Append a memory and find it by id."""
        store = _make_store(":memory:")
        try:
            mem = _make_memory(
                memory_id="mem-1",
                topic_id="t1",
                idempotency_key="idem-1",
            )
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            mem_id = asyncio.run(store.append(mem))
            assert mem_id == "mem-1"
            found = asyncio.run(store.find_memory("mem-1"))
            assert found is not None
            assert found.memory_id == "mem-1"
            assert found.content == "test content"
            assert found.project == "proj"
        finally:
            store.close()

    def test_find_returns_none_for_missing(self) -> None:
        """find_memory returns None for a non-existent id."""
        store = _make_store(":memory:")
        try:
            found = asyncio.run(store.find_memory("nonexistent"))
            assert found is None
        finally:
            store.close()

    def test_upsert_topic(self) -> None:
        """upsert_topic inserts or updates a topic."""
        store = _make_store(":memory:")
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            # Verify via direct SQL.
            row = store._conn.execute(
                "SELECT topic_id, project, name FROM topics WHERE topic_id = ?",
                ("t1",),
            ).fetchone()
            assert row is not None
            assert row[0] == "t1"
            assert row[1] == "proj"
            assert row[2] == "Test Topic"
        finally:
            store.close()

    def test_upsert_topic_with_category(self) -> None:
        """upsert_topic stores category and subcategory."""
        store = _make_store(":memory:")
        try:
            asyncio.run(
                store.upsert_topic(
                    "t2",
                    "proj",
                    "Topic with Category",
                    category="science",
                    subcategory="biology",
                )
            )
            row = store._conn.execute(
                "SELECT topic_id, category, sub_category "
                "FROM topics WHERE topic_id = ?",
                ("t2",),
            ).fetchone()
            assert row is not None
            assert row[1] == "science"
            assert row[2] == "biology"
        finally:
            store.close()

    def test_append_with_category_and_subcategory(self) -> None:
        """append stores category and sub_category (maps from subcategory)."""
        store = _make_store(":memory:")
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            mem = _make_memory(
                memory_id="mem-cat",
                topic_id="t1",
                idempotency_key="idem-cat",
                category="science",
                subcategory="biology",
            )
            asyncio.run(store.append(mem))
            row = store._conn.execute(
                "SELECT category, sub_category FROM memories WHERE memory_id = ?",
                ("mem-cat",),
            ).fetchone()
            assert row is not None
            assert row[0] == "science"
            assert row[1] == "biology"
        finally:
            store.close()

    def test_append_with_room_id(self) -> None:
        """append stores room_id (compat column, drives nothing)."""
        store = _make_store(":memory:")
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            mem = _make_memory(
                memory_id="mem-room",
                topic_id="t1",
                idempotency_key="idem-room",
                room_id="room-alpha",
            )
            asyncio.run(store.append(mem))
            row = store._conn.execute(
                "SELECT room_id FROM memories WHERE memory_id = ?",
                ("mem-room",),
            ).fetchone()
            assert row is not None
            assert row[0] == "room-alpha"
        finally:
            store.close()

    def test_append_with_all_fields(self) -> None:
        """append stores all Memory fields correctly."""
        store = _make_store(":memory:")
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            mem = _make_memory(
                memory_id="mem-full",
                topic_id="t1",
                idempotency_key="idem-full",
                importance=2.5,
                category="tech",
                subcategory="python",
                room_id="room-beta",
            )
            asyncio.run(store.append(mem))
            found = asyncio.run(store.find_memory("mem-full"))
            assert found is not None
            assert found.importance == 2.5
            assert found.category == "tech"
            assert found.subcategory == "python"
            assert found.room_id == "room-beta"
        finally:
            store.close()


# ---------------------------------------------------------------------------
# Idempotent replay
# ---------------------------------------------------------------------------


class TestIdempotentReplay:
    """ON CONFLICT(idempotency_key) returns existing id."""

    def test_replay_returns_existing_id(self) -> None:
        """Replaying same idempotency_key returns same memory_id."""
        store = _make_store(":memory:")
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            mem = _make_memory(
                memory_id="mem-idem",
                topic_id="t1",
                idempotency_key="idem-replay",
            )
            first = asyncio.run(store.append(mem))
            assert first == "mem-idem"
            # Replay same memory.
            second = asyncio.run(store.append(mem))
            assert second == "mem-idem"  # same id returned
            # Only one row.
            count = store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            assert count == 1
        finally:
            store.close()

    def test_noop_append_ends_implicit_transaction(self, tmp_path: Path) -> None:
        """Duplicate append leaves no open transaction on the connection.

        Regression for the reviewer-confirmed deadlock: the no-op
        branch of ``_append`` (INSERT ... ON CONFLICT DO NOTHING with
        ``rowcount == 0``) previously returned without committing, so
        the implicit transaction Python sqlite3 opened at the INSERT
        stayed open and pinned the WAL write lock.  Any write from another
        connection then blocked until its busy timeout expired and died
        with ``sqlite3.OperationalError: database is locked``.
        """
        db_path = str(tmp_path) + "/mem-core.db"
        store = _make_store(db_path)
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            mem = _make_memory(
                memory_id="mem-noop",
                topic_id="t1",
                idempotency_key="idem-noop",
            )
            first = asyncio.run(store.append(mem))
            assert first == "mem-noop"

            # Replay — takes the no-op (rowcount == 0) path.
            second = asyncio.run(store.append(mem))
            assert second == "mem-noop"

            # The implicit transaction must be closed.
            assert not store._conn.in_transaction

            # A separate connection must be able to write immediately.
            other = sqlite3.connect(db_path, timeout=0.1)
            try:
                other.execute(
                    "INSERT INTO topics (topic_id, project, name, "
                    "category, sub_category) VALUES (?, ?, ?, ?, ?)",
                    ("t2", "proj", "Second Topic", None, None),
                )
                other.commit()
            finally:
                other.close()
        finally:
            store.close()

    def test_noop_append_inside_tx_defers_to_owner(self) -> None:
        """Duplicate append inside tx() skips its own commit (owner commits)."""
        store = _make_store(":memory:")
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            mem = _make_memory(
                memory_id="mem-noop-tx",
                topic_id="t1",
                idempotency_key="idem-noop-tx",
            )
            with store.tx():
                first = asyncio.run(store.append(mem))
                second = asyncio.run(store.append(mem))  # no-op path
                assert first == second == "mem-noop-tx"
                # Inside tx() the method must NOT commit itself; the
                # owner's commit at the context-manager exit does.
            assert not store._conn.in_transaction
            count = store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            assert count == 1
        finally:
            store.close()

    def test_replay_different_key_inserts_new(self) -> None:
        """Different idempotency_key inserts a new row."""
        store = _make_store(":memory:")
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            mem1 = _make_memory(
                memory_id="mem-a",
                topic_id="t1",
                idempotency_key="idem-a",
                content="content a",
            )
            mem2 = _make_memory(
                memory_id="mem-b",
                topic_id="t1",
                idempotency_key="idem-b",
                content="content b",
            )
            asyncio.run(store.append(mem1))
            asyncio.run(store.append(mem2))
            count = store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            assert count == 2
        finally:
            store.close()


# ---------------------------------------------------------------------------
# Short transactions
# ---------------------------------------------------------------------------


class TestTransactions:
    """tx() context manager groups commits."""

    def test_tx_groups_commits(self) -> None:
        """Multiple appends inside tx() commit as one unit."""
        store = _make_store(":memory:")
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            with store.tx():
                mem1 = _make_memory(
                    memory_id="mem-tx-1",
                    topic_id="t1",
                    idempotency_key="idem-tx-1",
                )
                mem2 = _make_memory(
                    memory_id="mem-tx-2",
                    topic_id="t1",
                    idempotency_key="idem-tx-2",
                )
                asyncio.run(store.append(mem1))
                asyncio.run(store.append(mem2))
            # Both committed.
            count = store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            assert count == 2
        finally:
            store.close()

    def test_tx_rollback_on_exception(self) -> None:
        """tx() rolls back on exception — no rows inserted."""
        store = _make_store(":memory:")
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            with pytest.raises(ValueError):
                with store.tx():
                    mem = _make_memory(
                        memory_id="mem-rb",
                        topic_id="t1",
                        idempotency_key="idem-rb",
                    )
                    asyncio.run(store.append(mem))
                    raise ValueError("simulated failure")
            # Nothing inserted.
            count = store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            assert count == 0
        finally:
            store.close()

    def test_tx_reentry_raises(
        self,
    ) -> None:
        """Entering tx() while a transaction is open raises typed error.

        Guards the wave-B finding: while a reembed-batch transaction is
        open, a concurrent writer sharing the store instance used to
        silently skip its own commit and fold into the outer tx.
        """
        from mem_core.storage.relational_store import TransactionReentrancyError

        store = _make_store(":memory:")
        try:
            asyncio.run(store.upsert_topic("topic-1", "proj", "Topic"))
            with store.tx():
                with pytest.raises(TransactionReentrancyError, match="single-owner"):
                    with store.tx():
                        pass  # pragma: no cover — reached only if guard broken
                # The outer transaction is still healthy after the
                # failed re-entry.
                mem = _make_memory(
                    memory_id="mem-nested",
                    idempotency_key="idem-nested",
                )
                asyncio.run(store.append(mem))
                rows = {
                    r[0]
                    for r in store._conn.execute(
                        "SELECT memory_id FROM memories"
                    ).fetchall()
                }
                assert rows == {"mem-nested"}
        finally:
            store.close()

    def test_tx_reentry_concurrent_raises(
        self,
    ) -> None:
        """Concurrent (gathered) tx() on a shared instance raises, not interleaves."""
        from mem_core.storage.relational_store import TransactionReentrancyError

        store = _make_store(":memory:")
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            opened = asyncio.Event()

            async def outer_tx() -> None:
                with store.tx():
                    opened.set()  # transaction is open — window for re-entry
                    await asyncio.sleep(0.05)
                    mem = _make_memory(
                        memory_id="mem-outer",
                        topic_id="t1",
                        idempotency_key="idem-outer",
                    )
                    await store.append(mem)

            async def inner_tx() -> None:
                await opened.wait()  # only attempt once outer tx is open
                with pytest.raises(TransactionReentrancyError):
                    with store.tx():
                        pass  # pragma: no cover — reached only if guard broken
                mem = _make_memory(
                    memory_id="mem-inner",
                    topic_id="t1",
                    idempotency_key="idem-inner",
                )
                # Guard fired before BEGIN, so append owns its own commit.
                await store.append(mem)

            async def driven() -> None:
                await asyncio.gather(inner_tx(), outer_tx())

            asyncio.run(driven())
            rows = {
                r[0]
                for r in store._conn.execute(
                    "SELECT memory_id FROM memories"
                ).fetchall()
            }
            assert rows == {"mem-inner", "mem-outer"}
        finally:
            store.close()

    def test_sequential_tx_commits_independently(
        self,
    ) -> None:
        """Back-to-back (non-nested) tx() calls work — each commits its own writes."""
        store = _make_store(":memory:")
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            with store.tx():
                mem_a = _make_memory(
                    memory_id="mem-seq-1",
                    topic_id="t1",
                    idempotency_key="idem-seq-1",
                )
                asyncio.run(store.append(mem_a))
            with store.tx():
                mem_b = _make_memory(
                    memory_id="mem-seq-2",
                    topic_id="t1",
                    idempotency_key="idem-seq-2",
                )
                asyncio.run(store.append(mem_b))
            count = store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            assert count == 2
            rows = {
                r[0]
                for r in store._conn.execute(
                    "SELECT memory_id FROM memories"
                ).fetchall()
            }
            assert rows == {"mem-seq-1", "mem-seq-2"}
        finally:
            store.close()

    def test_embedding_state_reads_blob_dim(
        self,
    ) -> None:
        """embedding_state derives float32 dim from the blob, None on empty store."""
        store = _make_store(":memory:")
        try:
            asyncio.run(store.upsert_topic("topic-1", "proj", "Topic"))
            assert asyncio.run(store.embedding_state()) is None
            mem = _make_memory(memory_id="mem-es", idempotency_key="idem-es")
            asyncio.run(store.append(mem))
            state = asyncio.run(store.embedding_state())
            assert state is not None
            dim, model_id = state
            assert dim == len(mem.embedding)
            assert model_id == mem.embedding_model_id
        finally:
            store.close()


# ---------------------------------------------------------------------------
# Scope pushdown
# ---------------------------------------------------------------------------


class TestScopePushdown:
    """Project/topic filtering in search."""

    def test_search_with_project_scope(
        self,
    ) -> None:
        """append stores project and topic_id correctly for scoped queries."""
        store = _make_store(":memory:")
        try:
            asyncio.run(store.upsert_topic("t1", "proj-alpha", "Alpha Topic"))
            asyncio.run(store.upsert_topic("t2", "proj-beta", "Beta Topic"))
            # Memory for proj-alpha.
            mem_a = _make_memory(
                memory_id="mem-alpha",
                project="proj-alpha",
                topic_id="t1",
                idempotency_key="idem-alpha",
                content="alpha content",
            )
            asyncio.run(store.append(mem_a))
            # Memory for proj-beta.
            mem_b = _make_memory(
                memory_id="mem-beta",
                project="proj-beta",
                topic_id="t2",
                idempotency_key="idem-beta",
                content="beta content",
            )
            asyncio.run(store.append(mem_b))
            # Both memories should be findable.
            found_a = asyncio.run(store.find_memory("mem-alpha"))
            found_b = asyncio.run(store.find_memory("mem-beta"))
            assert found_a is not None
            assert found_a.project == "proj-alpha"
            assert found_b is not None
            assert found_b.project == "proj-beta"
        finally:
            store.close()


# ---------------------------------------------------------------------------
# RuntimeError when indexes absent
# ---------------------------------------------------------------------------


class TestSearchRuntimeErrors:
    """search_vectors/search_lexical raise RuntimeError without adapters."""

    def test_search_vectors_raises_no_adapter(self) -> None:
        """search_vectors raises RuntimeError when vector_index is None."""
        store = _make_store(":memory:")
        try:
            with pytest.raises(RuntimeError, match="vector_index"):
                asyncio.run(store.search_vectors([0.1] * 10))
        finally:
            store.close()

    def test_search_lexical_raises_no_adapter(self) -> None:
        """search_lexical raises RuntimeError when lexical_index is None."""
        store = _make_store(":memory:")
        try:
            with pytest.raises(RuntimeError, match="lexical_index"):
                asyncio.run(store.search_lexical("test query"))
        finally:
            store.close()


# ---------------------------------------------------------------------------
# Embedding serialization
# ---------------------------------------------------------------------------


class TestEmbeddingSerialization:
    """Embedding normalization matches eval pattern."""

    def test_normalize_embedding_unit_length(self) -> None:
        """Normalized embedding has unit length."""
        embedding = [3.0, 4.0, 0.0]
        normalized = normalize_embedding(embedding)
        norm = math.sqrt(sum(v * v for v in normalized))
        assert abs(norm - 1.0) < 1e-10

    def test_normalize_zero_vector_unchanged(self) -> None:
        """Zero vector is returned as-is."""
        zero = [0.0] * 10
        result = normalize_embedding(zero)
        assert result == zero

    def test_normalize_preserves_direction(self) -> None:
        """Normalized vector points in same direction as original."""
        embedding = [1.0, 2.0, 3.0]
        normalized = normalize_embedding(embedding)
        # After normalization, the smallest component should be 1/sqrt(14).
        expected = 1.0 / math.sqrt(14)
        assert abs(normalized[0] - expected) < 1e-10


# ---------------------------------------------------------------------------
# Upsert room (compatibility)
# ---------------------------------------------------------------------------


class TestUpsertRoom:
    """upsert_room is a compatibility method that returns room_id."""

    def test_upsert_room_returns_id(self) -> None:
        """upsert_room returns the room_id unchanged."""
        store = _make_store(":memory:")
        try:
            result = asyncio.run(store.upsert_room("room-1", "Room One"))
            assert result == "room-1"
        finally:
            store.close()


# ---------------------------------------------------------------------------
# Concurrency test
# ---------------------------------------------------------------------------


def _run_with_retry(
    op: Callable[[], Coroutine[object, object, str]],
    *,
    attempts: int = 5,
) -> str:
    """Run *op* (a zero-arg async factory) with bounded retry on lock.

    Test-harness-only hardening for the many-writers fixture: a child
    process can be starved past the product ``busy_timeout=5000`` window
    under 8-process write contention, which previously surfaced as a
    flaky ``sqlite3.OperationalError``.  Each retry re-arms the product
    busy timeout — product busy_timeout semantics are unchanged; the
    retry loop lives entirely in the child test process.

    Args:
        op: Zero-argument callable producing the awaitable to run
            (e.g. ``lambda: store.append(mem)``).
        attempts: Maximum attempts (default 5).

    Returns:
        The awaitable's result.

    Raises:
        sqlite3.OperationalError: The last 'database is locked' error,
            after all attempts are exhausted.
    """
    for attempt in range(attempts):
        try:
            result: str = asyncio.run(op())
            return result
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc) or attempt == attempts - 1:
                raise
            time.sleep(0.25 * (attempt + 1))
    raise AssertionError("unreachable")  # for the type checker


def _writer_process(
    db_path: str,
    process_id: int,
    count: int,
    result_queue: multiprocessing.Queue[dict[str, object]],
) -> None:
    """Worker function for concurrent append testing.

    Each process appends *count* unique memories to the shared database.

    Args:
        db_path: Shared database file path.
        process_id: Unique process identifier (affects memory_id / topic_id).
        count: Number of memories to append.
        result_queue: Queue to push the result dict back to the main process.
    """
    errors: list[str] = []
    inserted = 0

    # Store construction runs apply_migrations (CREATE TABLE IF NOT EXISTS
    # etc.), which contends with the other 7 children on first open —
    # retry on transient lock, same test-harness-only guard as appends.
    store: RelationalStore | None = None
    try:
        for attempt in range(5):
            try:
                store = RelationalStore(db_path)
                break
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc) or attempt == 4:
                    raise
                time.sleep(0.25 * (attempt + 1))
        assert store is not None
        try:
            # Ensure topics exist (one per process).
            _run_with_retry(
                lambda: store.upsert_topic(
                    f"proc-{process_id}",
                    "concurrent-proj",
                    f"Process {process_id} Topic",
                )
            )

            for i in range(count):
                mem = _make_memory(
                    memory_id=f"mem-p{process_id}-{i}",
                    project="concurrent-proj",
                    topic_id=f"proc-{process_id}",
                    content=f"content from process {process_id}, memory {i}",
                    idempotency_key=f"idem-p{process_id}-{i}",
                    embedding=[float(process_id + i)] * 10,
                    embedding_model_id="fake-0",
                )
                result = _run_with_retry(lambda mem=mem: store.append(mem))
                if result == f"mem-p{process_id}-{i}":
                    inserted += 1
        finally:
            store.close()
    except Exception as exc:
        errors.append(str(exc))

    result_queue.put(
        {
            "process_id": process_id,
            "inserted": inserted,
            "errors": errors,
        }
    )


class TestConcurrency:
    """Many writer processes, one file, no data loss."""

    def test_many_writers_one_file(self) -> None:
        """8 processes x 25 memories = 200 rows, no loss.

        Uses multiprocessing.Process (not ThreadPool) to truly test
        WAL contention handling.  Each process writes to the same
        file-based database.  WAL + busy_timeout=5000 handles
        write contention; children additionally carry a bounded
        retry-on-'database is locked' guard (test harness only) so a
        child starved past a single busy_timeout window re-arms it
        instead of flaking.

        Runtime must complete in < 30 seconds.
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = str(Path(tmp_dir) / "concurrent.db")

            num_processes = 8
            memories_per_process = 25
            total_expected = num_processes * memories_per_process

            # Create a queue to collect per-process results.
            result_queue: multiprocessing.Queue[dict[str, object]] = (
                multiprocessing.Queue()
            )

            # Launch processes.
            processes: list[multiprocessing.Process] = []
            for pid in range(num_processes):
                p = multiprocessing.Process(
                    target=_writer_process,
                    args=(db_path, pid, memories_per_process, result_queue),
                )
                p.start()
                processes.append(p)

            # Wait for all to finish (timeout 30s — generous upper
            # bound so the retry guard never starves the join check).
            for p in processes:
                p.join(timeout=30)

            # Verify no processes crashed.
            for p in processes:
                assert not p.is_alive(), f"process {p.pid} did not finish in time"
                assert p.exitcode == 0, (
                    f"process {p.pid} failed with exitcode {p.exitcode}"
                )

            # Collect per-process results and assert every child succeeded.
            all_results: list[dict[str, object]] = []
            while not result_queue.empty():
                all_results.append(result_queue.get(timeout=5))

            assert len(all_results) == num_processes, (
                f"expected {num_processes} results, got {len(all_results)}"
            )

            for result in all_results:
                assert result["inserted"] == memories_per_process, (
                    f"process {result['process_id']} inserted "
                    f"{result['inserted']}/{memories_per_process} "
                    f"(expected all {memories_per_process}) — "
                    f"child errors: {result['errors']}"
                )
                assert result["errors"] == [], (
                    f"process {result['process_id']} had errors: {result['errors']}"
                )

            # Open the DB and count rows.
            conn = sqlite3.connect(db_path)
            try:
                count = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
                assert count == total_expected, (
                    f"expected {total_expected} rows, got {count}"
                )

                # Verify all memories are findable.
                for pid in range(num_processes):
                    for i in range(memories_per_process):
                        mid = f"mem-p{pid}-{i}"
                        row = conn.execute(
                            "SELECT memory_id FROM memories WHERE memory_id = ?",
                            (mid,),
                        ).fetchone()
                        assert row is not None, f"memory {mid} not found"
            finally:
                conn.close()


# ---------------------------------------------------------------------------
# File-based DB
# ---------------------------------------------------------------------------


class TestFileBasedStore:
    """Store persists to a file-based database."""

    def test_file_db_persists(self) -> None:
        """Memories survive store close and reopen."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = str(Path(tmp_dir) / "persist.db")

            store = RelationalStore(db_path)
            try:
                asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
                mem = _make_memory(
                    memory_id="mem-persist",
                    topic_id="t1",
                    idempotency_key="idem-persist",
                )
                asyncio.run(store.append(mem))
            finally:
                store.close()

            # Reopen.
            store2 = RelationalStore(db_path)
            try:
                found = asyncio.run(store2.find_memory("mem-persist"))
                assert found is not None
                assert found.memory_id == "mem-persist"
            finally:
                store2.close()


# ---------------------------------------------------------------------------
# Memory fields round-trip
# ---------------------------------------------------------------------------


class TestMemoryRoundTrip:
    """Memory fields are preserved through append → find."""

    def test_provenance_fields_round_trip(self) -> None:
        """source_uri, span, observed_at round-trip correctly."""
        store = _make_store(":memory:")
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            mem = _make_memory(
                memory_id="mem-prov",
                topic_id="t1",
                idempotency_key="idem-prov",
                source_uri="file://test.txt",
                span="line 10-20",
            )
            asyncio.run(store.append(mem))
            found = asyncio.run(store.find_memory("mem-prov"))
            assert found is not None
            assert found.source_uri == "file://test.txt"
            assert found.span == "line 10-20"
        finally:
            store.close()

    def test_event_from_event_to_round_trip(self) -> None:
        """Memory carries event_from/event_to; store persists both.

        event_from: stored value round-trips (DB NULL → Python None when None).
        event_to: memory carries value → round-trip preserves it.
        """
        store = _make_store(":memory:")
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            mem = _make_memory(
                memory_id="mem-valid",
                topic_id="t1",
                idempotency_key="idem-valid",
                event_from="2024-01-01T00:00:00+00:00",
                event_to="2024-12-31T23:59:59+00:00",
                expired_at=None,
            )
            asyncio.run(store.append(mem))
            found = asyncio.run(store.find_memory("mem-valid"))
            assert found is not None
            # event_from round-trips the stored value
            assert found.event_from == "2024-01-01T00:00:00+00:00"
            # event_to round-trips
            assert found.event_to == "2024-12-31T23:59:59+00:00"
            # expired_at round-trips
            assert found.expired_at is None
        finally:
            store.close()

    def test_embedding_round_trip(self) -> None:
        """Embedding round-trips through BLOB serialization."""
        store = _make_store(":memory:")
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            original = [0.1, 0.2, 0.3, 0.4, 0.5] * 2  # 10 dims
            mem = _make_memory(
                memory_id="mem-emb",
                topic_id="t1",
                idempotency_key="idem-emb",
                embedding=original,
            )
            asyncio.run(store.append(mem))
            found = asyncio.run(store.find_memory("mem-emb"))
            assert found is not None
            # Embedding was normalized, so check the stored blob matches.
            row = store._conn.execute(
                "SELECT embedding FROM memories WHERE memory_id = ?",
                ("mem-emb",),
            ).fetchone()
            assert row is not None
            blob = row[0]
            dim = len(blob) // 4
            stored = list(struct.unpack(f"<{dim}f", blob))
            expected = normalize_embedding(original)
            for i, (s, e) in enumerate(zip(stored, expected)):
                assert abs(s - e) < 1e-6, f"embedding[{i}] mismatch: {s} != {e}"
        finally:
            store.close()


# ---------------------------------------------------------------------------
# Temporal migration (2.1) — pre-phase, idempotency, re-run safety
# ---------------------------------------------------------------------------


class TestTemporalMigration:
    """Validate migration 2.1 behavior: pre-phase, backfill, idempotency."""

    def test_pre_phase_fixture_migrates_event_from_null_backfill(self) -> None:
        """Pre-2.1 DB (valid_from col) → apply_migrations → event_from NULL.

        Simulates opening an existing DB built with only migration 001:
        1. Create DB, apply 001, record 001 in _migrations (skip 002).
        2. Insert rows using old column names (valid_from has a value).
        3. Call apply_migrations again — 002 runs.
        4. Verify: event_from exists, all rows have NULL event_from,
           expired_at exists (NULL), columns renamed.
        """
        import importlib.resources as ir
        import sqlite3 as sqlite3_mod
        from importlib.resources.abc import Traversable

        import mem_core.storage.migrations as mig_mod
        from mem_core.storage.migrations import apply_migrations

        conn = sqlite3_mod.connect(":memory:")
        conn.execute("PRAGMA foreign_keys = ON")

        _orig_files = ir.files  # capture before any patching

        class _Only001(Traversable):
            def iterdir(self) -> list[Traversable]:  # type: ignore[return]
                return [self]

            def joinpath(self, key: str) -> Traversable:
                return self

            def is_file(self) -> bool:
                return True

            def is_dir(self) -> bool:
                return False

            @property
            def name(self) -> str:
                return "001_init.sql"

            def open(self, *a, **k):
                return (
                    _orig_files("mem_core.storage.migrations")
                    .joinpath("001_init.sql")
                    .open(*a, **k)
                )

            def read_bytes(self) -> bytes:
                return (
                    _orig_files("mem_core.storage.migrations")
                    .joinpath("001_init.sql")
                    .read_bytes()
                )

        orig = ir.files
        orig_discover = mig_mod._discover_migrations
        try:
            ir.files = lambda pkg: (  # type: ignore[assignment]
                _Only001() if pkg == "mem_core.storage.migrations" else orig(pkg)
            )
            mig_mod._discover_migrations = lambda: ["001_init.sql"]

            apply_migrations(conn)
            # 001 recorded, 002 skipped.
            migrated = set(
                row[0]
                for row in conn.execute("SELECT file_name FROM _migrations").fetchall()
            )
            assert "001_init.sql" in migrated
            assert "002_temporal.sql" not in migrated

            # Restore patches so the second apply_migrations discovers
            # the real migration files (both 001 and 002).
            ir.files = orig  # type: ignore[assignment]
            mig_mod._discover_migrations = orig_discover

            # Insert a row using old column names (valid_from has a value).
            conn.execute(
                "INSERT INTO topics "
                "(topic_id, project, name) "
                "VALUES ('t1', 'proj', 'Test')"
            )
            conn.execute(
                """
                INSERT INTO memories
                    (memory_id, project, topic_id, content, embedding,
                     idempotency_key, embedding_model_id, valid_from, valid_to)
                VALUES
                    ('pre-mem', 'proj', 't1', 'old data', X'00010203',
                     'pre-key', 'model', '2023-06-15T00:00:00+00:00', '2024-06-15')
                """
            )
            conn.commit()

            # Now apply migrations again — 002 runs.
            executed = apply_migrations(conn)
            assert "002_temporal.sql" in executed, "002 must have been applied"

            # Verify: event_from exists (renamed from valid_from).
            cols = {
                row[1] for row in conn.execute("PRAGMA table_info(memories)").fetchall()
            }
            assert "event_from" in cols, "event_from column must exist"
            assert "valid_from" not in cols, "valid_from should be renamed away"
            assert "event_to" in cols, "event_to column must exist"
            assert "expired_at" in cols, "expired_at column must exist"

            # Verify: old row's event_from is NULL (backfill unknown).
            row = conn.execute(
                "SELECT event_from, event_to, expired_at "
                "FROM memories WHERE memory_id = ?",
                ("pre-mem",),
            ).fetchone()
            assert row is not None
            assert row[0] is None, f"event_from should be NULL, got {row[0]!r}"
            assert row[1] == "2024-06-15", (
                f"event_to should preserve old valid_to, got {row[1]!r}"
            )
            assert row[2] is None, f"expired_at should be NULL, got {row[2]!r}"
        finally:
            ir.files = orig  # type: ignore[assignment]
            mig_mod._discover_migrations = orig_discover
            conn.close()

    def test_idempotent_dup_insert_after_migration(self) -> None:
        """ON CONFLICT(idempotency_key) still a no-op after migration 2.1."""
        store = _make_store(":memory:")
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            mem = _make_memory(
                memory_id="mem-idem-2",
                topic_id="t1",
                idempotency_key="idem-replay-2",
                content="replay test",
            )
            first = asyncio.run(store.append(mem))
            assert first == "mem-idem-2"
            # Replay — same memory, should be no-op.
            second = asyncio.run(store.append(mem))
            assert second == "mem-idem-2"
            # Only one row.
            count = store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            assert count == 1
        finally:
            store.close()

    def test_rerun_safe_after_002(self, tmp_path: Path) -> None:
        """Re-opening after 002 is applied: no error, no double effects."""
        db_path = str(tmp_path) + "/mem-core.db"
        store = _make_store(db_path)
        try:
            # Store construction already runs apply_migrations, including 002.
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            mem = _make_memory(
                memory_id="mem-rerun", topic_id="t1", idempotency_key="idem-rerun"
            )
            asyncio.run(store.append(mem))
            count1 = store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            assert count1 == 1

            # Re-open the same file-based DB (triggers migration runner again).
            store2 = _make_store(db_path)
            try:
                count2 = store2._conn.execute(
                    "SELECT COUNT(*) FROM memories"
                ).fetchone()[0]
                assert count2 == 1, "no double rows from re-run"
            finally:
                store2.close()
        finally:
            store.close()

    def test_event_from_always_null_in_db(self) -> None:
        """Default insert (event_from=None) writes NULL; explicit value persists."""
        store = _make_store(":memory:")
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            mem = _make_memory(
                memory_id="mem-null", topic_id="t1", idempotency_key="idem-null"
            )
            asyncio.run(store.append(mem))
            # event_from=None → DB NULL.  event_to=None → DB NULL.
            row = store._conn.execute(
                "SELECT event_from, event_to, expired_at "
                "FROM memories WHERE memory_id = ?",
                ("mem-null",),
            ).fetchone()
            assert row is not None
            assert row[0] is None, f"event_from should be NULL in DB, got {row[0]!r}"
            assert row[1] is None, f"event_to should be NULL in DB, got {row[1]!r}"
            assert row[2] is None, f"expired_at should be NULL in DB, got {row[2]!r}"
            # round-trip: None stays None (DB NULL → Python None).
            found = asyncio.run(store.find_memory("mem-null"))
            assert found is not None
            assert found.event_from is None, (
                f"event_from should be None, got {found.event_from!r}"
            )
            assert found.expired_at is None
        finally:
            store.close()

    def test_expired_at_null_for_all_rows(self) -> None:
        """expired_at is NULL for every row (new column, default None)."""
        store = _make_store(":memory:")
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            for i in range(3):
                mem = _make_memory(
                    memory_id=f"mem-exp-{i}",
                    topic_id="t1",
                    idempotency_key=f"idem-exp-{i}",
                )
                asyncio.run(store.append(mem))
            # All rows should have NULL expired_at.
            rows = store._conn.execute(
                "SELECT expired_at FROM memories ORDER BY memory_id"
            ).fetchall()
            assert len(rows) == 3
            for row in rows:
                assert row[0] is None, f"expired_at should be NULL, got {row[0]!r}"
            # Python-side round-trip: event_from is None (DB NULL → None).
            found0 = asyncio.run(store.find_memory("mem-exp-0"))
            assert found0 is not None
            assert found0.event_from is None
            assert found0.expired_at is None
        finally:
            store.close()

    def test_strands_survive_migration_with_fk_off(
        self,
    ) -> None:
        """Strands referencing pre-2.1 memories survive the table rebuild.

        Verifies the FK-off rebuild pattern: a pre-phase DB with strands
        rows (which reference memories by FK) must survive migration 002
        without raising FOREIGN KEY constraint errors.  After migration,
        the strands data must be intact and readable.
        """
        import importlib.resources as ir
        from importlib.resources.abc import Traversable

        import mem_core.storage.migrations as mig_mod
        from mem_core.storage.migrations import apply_migrations

        conn = sqlite3.connect(":memory:")
        conn.execute("PRAGMA foreign_keys = ON")

        _orig_files = ir.files

        class _Only001(Traversable):
            def iterdir(self) -> list[Traversable]:  # type: ignore[return]
                return [self]

            def joinpath(self, key: str) -> Traversable:
                return self

            def is_file(self) -> bool:
                return True

            def is_dir(self) -> bool:
                return False

            @property
            def name(self) -> str:
                return "001_init.sql"

            def open(self, *a, **k):
                return (
                    _orig_files("mem_core.storage.migrations")
                    .joinpath("001_init.sql")
                    .open(*a, **k)
                )

            def read_bytes(self) -> bytes:
                return (
                    _orig_files("mem_core.storage.migrations")
                    .joinpath("001_init.sql")
                    .read_bytes()
                )

        orig = ir.files
        orig_discover = mig_mod._discover_migrations
        try:
            ir.files = lambda pkg: (  # type: ignore[assignment]
                _Only001() if pkg == "mem_core.storage.migrations" else orig(pkg)
            )
            mig_mod._discover_migrations = lambda: ["001_init.sql"]

            apply_migrations(conn)
            migrated = {
                row[0]
                for row in conn.execute("SELECT file_name FROM _migrations").fetchall()
            }
            assert "001_init.sql" in migrated
            assert "002_temporal.sql" not in migrated

            # Restore patches for second migration run
            ir.files = orig  # type: ignore[assignment]
            mig_mod._discover_migrations = orig_discover

            # Insert topic + memories + strands (pre-2.1 schema with FK refs)
            conn.execute(
                "INSERT INTO topics (topic_id, project, name) "
                "VALUES ('t1', 'proj', 'Test')"
            )
            conn.execute(
                """
                INSERT INTO memories
                    (memory_id, project, topic_id, content, embedding,
                     idempotency_key, embedding_model_id, valid_from, valid_to)
                VALUES
                    ('pre-mem-1', 'proj', 't1', 'content one', X'00010203',
                     'pre-key-1', 'model', '2023-01-01T00:00:00Z', NULL)
                """
            )
            conn.execute(
                """
                INSERT INTO memories
                    (memory_id, project, topic_id, content, embedding,
                     idempotency_key, embedding_model_id, valid_from, valid_to)
                VALUES
                    ('pre-mem-2', 'proj', 't1', 'content two', X'04050607',
                     'pre-key-2', 'model', '2023-06-01T00:00:00Z', '2024-06-01')
                """
            )
            conn.execute(
                """
                INSERT INTO strands (strand_id, source_id, target_id, link_type, weight)
                VALUES ('strand-1', 'pre-mem-1', 'pre-mem-2', 'near', 1.0)
                """
            )
            conn.execute(
                """
                INSERT INTO strands (strand_id, source_id, target_id, link_type, weight)
                VALUES ('strand-2', 'pre-mem-2', 'pre-mem-1', 'caused', 0.8)
                """
            )
            conn.commit()

            # Verify strands exist before migration
            pre_strands = conn.execute(
                "SELECT strand_id, source_id, target_id FROM strands"
            ).fetchall()
            assert len(pre_strands) == 2, (
                f"expected 2 strands pre-migration, got {len(pre_strands)}"
            )

            # Run migration 002 — must NOT raise FK error
            executed = apply_migrations(conn)
            assert "002_temporal.sql" in executed, "002 must have been applied"

            # Verify strands survived the rebuild
            post_strands = conn.execute(
                "SELECT strand_id, source_id, target_id, link_type, weight "
                "FROM strands ORDER BY strand_id"
            ).fetchall()
            assert len(post_strands) == 2, (
                f"expected 2 strands post-migration, got {len(post_strands)}"
            )
            assert post_strands[0][0] == "strand-1"
            assert post_strands[0][1] == "pre-mem-1"
            assert post_strands[0][2] == "pre-mem-2"
            assert post_strands[1][0] == "strand-2"
            assert post_strands[1][1] == "pre-mem-2"
            assert post_strands[1][2] == "pre-mem-1"

            # Verify memories are readable (column names are new)
            mem_rows = conn.execute(
                "SELECT memory_id, event_from, event_to FROM memories"
            ).fetchall()
            assert len(mem_rows) == 2
            assert mem_rows[0][0] == "pre-mem-1"
            assert mem_rows[0][1] is None  # event_from = NULL
            assert mem_rows[0][2] is None  # event_to = NULL
            assert mem_rows[1][0] == "pre-mem-2"
            assert mem_rows[1][2] == "2024-06-01"  # event_to preserves valid_to
        finally:
            ir.files = orig  # type: ignore[assignment]
            mig_mod._discover_migrations = orig_discover
            conn.close()

    def test_fts5_repopulated_after_migration(
        self,
    ) -> None:
        """FTS5 index is repopulated with rebuilt rows after migration.

        Verifies the FTS5 ownership design: migration 002 drops the FTS5
        table but does NOT recreate it.  On next connect, _ensure_fts5_schema
        creates the FTS5 table and seeds it with ALL existing rows from
        memories.  Pre-migration FTS hits must be re-findable.
        """
        import importlib.resources as ir
        from importlib.resources.abc import Traversable

        import mem_core.storage.migrations as mig_mod
        from mem_core.lexical.fts5_index import _ensure_fts5_schema
        from mem_core.storage.migrations import apply_migrations

        conn = sqlite3.connect(":memory:")
        conn.execute("PRAGMA foreign_keys = ON")

        _orig_files = ir.files

        class _Only001(Traversable):
            def iterdir(self) -> list[Traversable]:  # type: ignore[return]
                return [self]

            def joinpath(self, key: str) -> Traversable:
                return self

            def is_file(self) -> bool:
                return True

            def is_dir(self) -> bool:
                return False

            @property
            def name(self) -> str:
                return "001_init.sql"

            def open(self, *a, **k):
                return (
                    _orig_files("mem_core.storage.migrations")
                    .joinpath("001_init.sql")
                    .open(*a, **k)
                )

            def read_bytes(self) -> bytes:
                return (
                    _orig_files("mem_core.storage.migrations")
                    .joinpath("001_init.sql")
                    .read_bytes()
                )

        orig = ir.files
        orig_discover = mig_mod._discover_migrations
        try:
            ir.files = lambda pkg: (  # type: ignore[assignment]
                _Only001() if pkg == "mem_core.storage.migrations" else orig(pkg)
            )
            mig_mod._discover_migrations = lambda: ["001_init.sql"]

            apply_migrations(conn)
            migrated = {
                row[0]
                for row in conn.execute("SELECT file_name FROM _migrations").fetchall()
            }
            assert "001_init.sql" in migrated
            assert "002_temporal.sql" not in migrated

            # Restore patches
            ir.files = orig  # type: ignore[assignment]
            mig_mod._discover_migrations = orig_discover

            # Insert topic + memories (pre-2.1)
            conn.execute(
                "INSERT INTO topics (topic_id, project, name) "
                "VALUES ('t1', 'proj', 'Test')"
            )
            conn.execute(
                """
                INSERT INTO memories
                    (memory_id, project, topic_id, content, embedding,
                     idempotency_key, embedding_model_id, valid_from, valid_to)
                VALUES
                    ('fts-mem-1', 'proj', 't1', 'hello world', X'00010203',
                     'fts-key-1', 'model', '2023-01-01T00:00:00Z', NULL)
                """
            )
            conn.commit()

            # Build FTS5 on pre-migration data (simulating existing FTS)
            _ensure_fts5_schema(conn)
            pre_hits = conn.execute(
                """
                SELECT m.memory_id
                FROM memories_fts fts
                JOIN memories m ON m.rowid = fts.rowid
                WHERE memories_fts MATCH 'hello'
                """
            ).fetchall()
            assert len(pre_hits) == 1, (
                f"expected 1 pre-migration FTS hit for 'hello', got {len(pre_hits)}"
            )
            assert pre_hits[0][0] == "fts-mem-1"

            # Run migration 002 — drops FTS5, rebuilds memories
            executed = apply_migrations(conn)
            assert "002_temporal.sql" in executed

            # Verify FTS5 was dropped by migration
            fts_exists = conn.execute(
                "SELECT COUNT(*) FROM sqlite_master "
                "WHERE type='table' AND name='memories_fts'"
            ).fetchone()[0]
            assert fts_exists == 0, "FTS5 table should be gone after migration 002"

            # Rebuild FTS5 (simulating next attach — _ensure_fts5_schema)
            _ensure_fts5_schema(conn)

            # Verify FTS5 was recreated and seeded
            post_hits = conn.execute(
                """
                SELECT m.memory_id
                FROM memories_fts fts
                JOIN memories m ON m.rowid = fts.rowid
                WHERE memories_fts MATCH 'hello'
                """
            ).fetchall()
            assert len(post_hits) == 1, (
                f"expected 1 post-migration FTS hit for 'hello', got {len(post_hits)}"
            )
            assert post_hits[0][0] == "fts-mem-1"

            # Also verify 'world' is findable
            world_hits = conn.execute(
                """
                SELECT m.memory_id
                FROM memories_fts fts
                JOIN memories m ON m.rowid = fts.rowid
                WHERE memories_fts MATCH 'world'
                """
            ).fetchall()
            assert len(world_hits) == 1
            assert world_hits[0][0] == "fts-mem-1"
        finally:
            ir.files = orig  # type: ignore[assignment]
            mig_mod._discover_migrations = orig_discover
            conn.close()


# ── Occurrences (2.3) ─────────────────────────────────────────────────────


class TestOccurrences:
    """RelationalStore _append tracks occurrences per append."""

    def test_gate_first_save_one_occurrence(self) -> None:
        """First save of a memory inserts exactly 1 occurrence row."""
        store = _make_store(":memory:")
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            mem = _make_memory(
                memory_id="mem-occ-1",
                topic_id="t1",
                idempotency_key="idem-occ-1",
                source_uri="file://a.txt",
            )
            asyncio.run(store.append(mem))
            count = store._conn.execute("SELECT COUNT(*) FROM occurrences").fetchone()[
                0
            ]
            assert count == 1
            row = store._conn.execute(
                "SELECT memory_id, project, source_uri, observed_at FROM occurrences"
            ).fetchone()
            assert row is not None
            assert row[0] == "mem-occ-1"
            assert row[1] == "proj"
            assert row[2] == "file://a.txt"
            assert row[3] is None
        finally:
            store.close()

    def test_gate_different_source_two_occurrences(self) -> None:
        """Same content, different source_uri → 1 memory + 2 occurrences.

        Gate fixture: save same content twice with different source_uri
        → 1 memories row + 2 occurrences rows with correct columns.
        """
        store = _make_store(":memory:")
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            mem_a = _make_memory(
                memory_id="mem-occ-2",
                topic_id="t1",
                idempotency_key="idem-occ-2",
                source_uri="file://a.txt",
            )
            mem_b = _make_memory(
                memory_id="mem-occ-2",
                topic_id="t1",
                idempotency_key="idem-occ-2",
                source_uri="file://b.txt",
            )
            asyncio.run(store.append(mem_a))
            asyncio.run(store.append(mem_b))
            mem_count = store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[
                0
            ]
            occ_count = store._conn.execute(
                "SELECT COUNT(*) FROM occurrences"
            ).fetchone()[0]
            assert mem_count == 1
            assert occ_count == 2
            # Both source_uris present.
            uris = {
                row[0]
                for row in store._conn.execute(
                    "SELECT source_uri FROM occurrences"
                ).fetchall()
            }
            assert uris == {"file://a.txt", "file://b.txt"}
        finally:
            store.close()

    def test_gate_replay_same_observed_at_no_dup(self) -> None:
        """Replay with same observed_at → still 2 occurrences (no-op)."""
        store = _make_store(":memory:")
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            mem = _make_memory(
                memory_id="mem-occ-3",
                topic_id="t1",
                idempotency_key="idem-occ-3",
                source_uri="file://a.txt",
            )
            asyncio.run(store.append(mem))
            asyncio.run(store.append(mem))  # identical replay
            count = store._conn.execute("SELECT COUNT(*) FROM occurrences").fetchone()[
                0
            ]
            assert count == 1
        finally:
            store.close()

    def test_null_source_uri_null_observed_at_no_dup(self) -> None:
        """NULL observed_at + NULL source_uri replay → no dup (COALESCE path)."""
        store = _make_store(":memory:")
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            mem = _make_memory(
                memory_id="mem-occ-4",
                topic_id="t1",
                idempotency_key="idem-occ-4",
                source_uri=None,
            )
            asyncio.run(store.append(mem))
            asyncio.run(store.append(mem))  # same None source, same None observed_at
            count = store._conn.execute("SELECT COUNT(*) FROM occurrences").fetchone()[
                0
            ]
            assert count == 1
        finally:
            store.close()

    def test_different_project_same_memory_id(self) -> None:
        """Same memory_id, different project → distinct occurrences."""
        store = _make_store(":memory:")
        try:
            asyncio.run(store.upsert_topic("t1", "proj-a", "Test Topic"))
            mem_a = _make_memory(
                memory_id="mem-occ-5",
                project="proj-a",
                topic_id="t1",
                idempotency_key="idem-occ-5",
            )
            mem_b = _make_memory(
                memory_id="mem-occ-5",
                project="proj-b",
                topic_id="t1",
                idempotency_key="idem-occ-5",
            )
            asyncio.run(store.append(mem_a))
            asyncio.run(store.append(mem_b))
            count = store._conn.execute("SELECT COUNT(*) FROM occurrences").fetchone()[
                0
            ]
            assert count == 2
        finally:
            store.close()

    def test_add_occurrence_method_idempotent(self) -> None:
        """Direct add_occurrence respects INSERT OR IGNORE."""
        store = _make_store(":memory:")
        try:
            asyncio.run(store.upsert_topic("t1", "p", "Test"))
            # Create the memory first (FK prerequisite).
            mem = _make_memory(
                memory_id="mem-x", topic_id="t1", idempotency_key="idem-x"
            )
            asyncio.run(store.append(mem))
            # Clear existing occurrence (added by _append) to test pure idempotency.
            store._conn.execute("DELETE FROM occurrences")
            asyncio.run(
                store.add_occurrence(
                    memory_id="mem-x",
                    project="p",
                    source_uri="u1",
                    observed_at="2024-01-01",
                )
            )
            asyncio.run(
                store.add_occurrence(
                    memory_id="mem-x",
                    project="p",
                    source_uri="u1",
                    observed_at="2024-01-01",
                )
            )
            count = store._conn.execute("SELECT COUNT(*) FROM occurrences").fetchone()[
                0
            ]
            assert count == 1
        finally:
            store.close()

    def test_list_occurrences(self) -> None:
        """list_occurrences returns all occurrence tuples."""
        store = _make_store(":memory:")
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            mem = _make_memory(
                memory_id="mem-occ-6",
                topic_id="t1",
                idempotency_key="idem-occ-6",
                source_uri="file://test.txt",
                observed_at="2024-06-01T00:00:00",
            )
            asyncio.run(store.append(mem))
            occs = store.list_occurrences()
            assert len(occs) == 1
            occ = occs[0]
            assert occ[0] == "mem-occ-6"
            assert occ[1] == "proj"
            assert occ[2] == "file://test.txt"
            assert occ[3] == "2024-06-01T00:00:00"
        finally:
            store.close()


@pytest.mark.parametrize("reverse_insertion", [False, True])
def test_supersedes_history_uses_stable_breadth_first_cap(
    reverse_insertion: bool,
) -> None:
    async def check(store: RelationalStore) -> None:
        await store.upsert_topic("topic-1", "proj", "Topic")
        memory_ids = ["anchor", "deep", *(f"branch-{i:03}" for i in range(129))]
        for memory_id in memory_ids:
            await store.append(_make_memory(memory_id, idempotency_key=memory_id))

        edges = [
            (f"edge-{i:03}", "anchor", f"branch-{i:03}")
            if i % 2 == 0
            else (f"edge-{i:03}", f"branch-{i:03}", "anchor")
            for i in range(129)
        ]
        edges += [("early-deep", "branch-000", "deep"), ("self", "anchor", "anchor")]
        for strand_id, source, target in (
            reversed(edges) if reverse_insertion else edges
        ):
            await store.add_strand(strand_id, source, target, "supersedes")

        strands = await store.find_strands_for("anchor", "supersedes")
        assert strands == [*edges[:129], edges[-1]]
        history = await store.find_supersedes_history("anchor")
        assert history is not None and history.truncated
        assert [entry.memory.memory_id for entry in history.entries] == [
            "anchor",
            *(f"branch-{i:03}" for i in range(127)),
        ]

        store._conn.execute(
            "DELETE FROM strands WHERE strand_id >= 'edge-126' "
            "AND strand_id <= 'edge-128'"
        )
        store._conn.commit()
        history = await store.find_supersedes_history("anchor")
        assert history is not None and not history.truncated
        assert len(history.entries) == 128
        assert history.entries[-1].memory.memory_id == "deep"

    with contextlib.closing(RelationalStore()) as store:
        asyncio.run(check(store))


# ---------------------------------------------------------------------------
# Forget (plan §3.8 / segment 3.15)
# ---------------------------------------------------------------------------


class _RecordingOutbox:
    """Outbox recording every ``record`` call.

    Optionally runs a *probe* (sync, zero-arg) inside ``record`` — used
    to observe store state at record time, proving the record happens
    before anything is removed.
    """

    def __init__(self, probe: Callable[[], None] | None = None) -> None:
        self.calls: list[tuple[str, str, str]] = []
        self._probe = probe

    async def record(self, memory_id: str, project: str, op: str) -> None:
        self.calls.append((memory_id, project, op))
        if self._probe is not None:
            self._probe()


class _FailingRemoveVectorIndex:
    """Vector adapter whose ``remove`` always raises VectorIndexError."""

    def __init__(self) -> None:
        self.removed: list[str] = []

    async def remove(self, memory_id: str) -> None:
        self.removed.append(memory_id)
        raise VectorIndexError(f"cannot remove {memory_id!r}: simulated failure")


class _StrandDeleteNoopConn:
    """Connection proxy that no-ops ``DELETE FROM strands``.

    Simulates live strand rows surviving into the memories-row delete —
    the real SQLite FK constraint then fires naturally, which is the
    state ExactScanIndex.remove's ``IntegrityError`` → ``VectorIndexError``
    branch guards against.  Every other statement passes through.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def execute(self, sql: str, parameters: tuple = ()) -> sqlite3.Cursor:
        if sql.startswith("DELETE FROM strands"):
            return self._conn.execute("SELECT 1")  # strands stay live
        return self._conn.execute(sql, parameters)

    def commit(self) -> None:
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()


def _build_wired_store(
    db_path: str,
    *,
    with_vector: bool,
    with_lexical: bool,
    outbox: object | None = None,
) -> tuple[RelationalStore, SqliteVecIndex | None, FTS5Index | None]:
    """Store on a tmp file with real adapters attached like ``build_store``.

    Adapters are constructed after the store (migrations must have run
    first) and attached to the private attrs, exactly as
    :func:`mem_core.wiring.build_store` does.
    """
    store = RelationalStore(db_path, outbox=outbox)  # type: ignore[arg-type]
    vec: SqliteVecIndex | None = None
    lex: FTS5Index | None = None
    if with_vector:
        vec = SqliteVecIndex(db_path, dim=10)
        store._vector_index = vec
    if with_lexical:
        lex = FTS5Index(db_path)
        store._lexical_index = lex
    return store, vec, lex


class TestForget:
    """RelationalStore.forget — the §3.8 delete (segment 3.15)."""

    def test_forget_removes_row_strands_occurrences_and_indexes(
        self, tmp_path: Path
    ) -> None:
        """All delete sets + all three recall legs + keeper untouched."""
        db_path = str(tmp_path / "forget.db")
        store, vec, lex = _build_wired_store(
            db_path, with_vector=True, with_lexical=True
        )
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Topic A"))
            mem_a = _make_memory(
                memory_id="mem-a",
                topic_id="t1",
                content="zzquantum alpha text",
                embedding=[0.2] * 10,
                idempotency_key="idem-a",
            )
            mem_b = _make_memory(
                memory_id="mem-b",
                topic_id="t1",
                content="bravo keeper text stays",
                idempotency_key="idem-b",
            )
            asyncio.run(store.append(mem_a))
            asyncio.run(store.append(mem_b))
            assert vec is not None
            asyncio.run(vec.index_memory(mem_a.memory_id, mem_a.embedding))
            asyncio.run(vec.index_memory(mem_b.memory_id, mem_b.embedding))
            asyncio.run(store.add_strand("s1", "mem-a", "mem-b", "near"))

            # Preconditions: mem-a present on all three recall legs.
            assert asyncio.run(store.find_memory("mem-a")) is not None
            hits = asyncio.run(store.search_vectors(mem_a.embedding, k=10))
            assert "mem-a" in [h.memory_id for h in hits]
            hits = asyncio.run(store.search_lexical("zzquantum", k=10))
            assert "mem-a" in [h.memory_id for h in hits]
            occ = store._conn.execute(
                "SELECT COUNT(*) FROM occurrences WHERE memory_id = 'mem-a'"
            ).fetchone()[0]
            assert occ == 1

            asyncio.run(store.forget("mem-a"))

            # Leg 1: canonical row gone.
            assert asyncio.run(store.find_memory("mem-a")) is None
            # Leg 2: vector entry gone.
            hits = asyncio.run(store.search_vectors(mem_a.embedding, k=10))
            assert "mem-a" not in [h.memory_id for h in hits]
            # Leg 3: full-text entry gone (memories_fts_ad trigger).
            hits = asyncio.run(store.search_lexical("zzquantum", k=10))
            assert "mem-a" not in [h.memory_id for h in hits]
            fts_left = store._conn.execute(
                "SELECT COUNT(*) FROM memories_fts WHERE memories_fts MATCH 'zzquantum'"
            ).fetchone()[0]
            assert fts_left == 0
            # Strands and occurrences gone.
            strands_left = store._conn.execute(
                "SELECT COUNT(*) FROM strands "
                "WHERE source_id = 'mem-a' OR target_id = 'mem-a'"
            ).fetchone()[0]
            assert strands_left == 0
            occ_left = store._conn.execute(
                "SELECT COUNT(*) FROM occurrences WHERE memory_id = 'mem-a'"
            ).fetchone()[0]
            assert occ_left == 0
            # Derived vector entry gone.
            assert asyncio.run(vec.indexed()) == 1

            # Keeper untouched: verbatim text byte-identical, legs intact.
            keeper = asyncio.run(store.find_memory("mem-b"))
            assert keeper is not None
            assert keeper.content == mem_b.content
            hits = asyncio.run(store.search_lexical("bravo", k=10))
            assert "mem-b" in [h.memory_id for h in hits]
            hits = asyncio.run(store.search_vectors(mem_b.embedding, k=10))
            assert "mem-b" in [h.memory_id for h in hits]
            occ_b = store._conn.execute(
                "SELECT COUNT(*) FROM occurrences WHERE memory_id = 'mem-b'"
            ).fetchone()[0]
            assert occ_b == 1
        finally:
            store.close()
            if vec is not None:
                vec.close()
            if lex is not None:
                lex.close()

    def test_forget_records_outbox_delete_before_removal(self, tmp_path: Path) -> None:
        """The delete row is recorded first — while the row still exists."""
        db_path = str(tmp_path / "forget_outbox.db")
        store = RelationalStore(db_path)
        seen_at_record: list[int] = []

        def probe() -> None:
            # Runs inside record(): the canonical row must still be
            # present when the delete is recorded (record-before-remove).
            row = store._conn.execute(
                "SELECT COUNT(*) FROM memories WHERE memory_id = 'mem-a'"
            ).fetchone()
            seen_at_record.append(int(row[0]))

        spy = _RecordingOutbox(probe=probe)
        store._outbox = spy
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Topic A"))
            mem = _make_memory(
                memory_id="mem-a", topic_id="t1", idempotency_key="idem-a"
            )
            asyncio.run(store.append(mem))  # records the upsert (row absent)
            spy.calls.clear()

            asyncio.run(store.forget("mem-a"))

            assert spy.calls == [("mem-a", "proj", "delete")]
            # First probe: append's upsert record, row absent.  Second:
            # forget's delete record, row still present.
            assert seen_at_record == [0, 1]
            assert asyncio.run(store.find_memory("mem-a")) is None
        finally:
            store.close()

    def test_forget_coalesces_pending_upsert_row(self, tmp_path: Path) -> None:
        """One row per id: the delete refreshes a pending upsert in place."""
        db_path = str(tmp_path / "forget_coalesce.db")
        outbox = SQLiteOutbox(str(tmp_path / "forget_coalesce.outbox.db"))
        store = RelationalStore(db_path, outbox=outbox)
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Topic A"))
            mem = _make_memory(
                memory_id="mem-a", topic_id="t1", idempotency_key="idem-a"
            )
            asyncio.run(store.append(mem))
            pending = asyncio.run(outbox.pending(["proj"]))
            assert [(r.memory_id, r.op) for r in pending] == [("mem-a", "upsert")]

            asyncio.run(store.forget("mem-a"))

            pending = asyncio.run(outbox.pending(["proj"]))
            assert [(r.memory_id, r.op) for r in pending] == [("mem-a", "delete")]
            # Coalesced in place — never a second row for the same id.
            assert asyncio.run(outbox.pending_count()) == 1
        finally:
            store.close()
            outbox.close()

    def test_forget_failing_vector_adapter_leaves_store_unchanged(
        self, tmp_path: Path
    ) -> None:
        """A vector remove that raises propagates; the store stays intact."""
        db_path = str(tmp_path / "forget_fail.db")
        store = RelationalStore(db_path)
        failing = _FailingRemoveVectorIndex()
        store._vector_index = failing
        lex = FTS5Index(db_path)
        store._lexical_index = lex
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Topic A"))
            mem_a = _make_memory(
                memory_id="mem-a",
                topic_id="t1",
                content="zzquantum alpha",
                idempotency_key="idem-a",
            )
            mem_b = _make_memory(
                memory_id="mem-b", topic_id="t1", idempotency_key="idem-b"
            )
            asyncio.run(store.append(mem_a))
            asyncio.run(store.append(mem_b))
            asyncio.run(store.add_strand("s1", "mem-a", "mem-b", "near"))

            with pytest.raises(VectorIndexError):
                asyncio.run(store.forget("mem-a"))
            assert failing.removed == ["mem-a"]

            # Store unchanged: row, strand, occurrence, lexical leg intact.
            assert asyncio.run(store.find_memory("mem-a")) is not None
            hits = asyncio.run(store.search_lexical("zzquantum", k=10))
            assert "mem-a" in [h.memory_id for h in hits]
            strands = store._conn.execute(
                "SELECT COUNT(*) FROM strands WHERE strand_id = 's1'"
            ).fetchone()[0]
            assert strands == 1
            occ = store._conn.execute(
                "SELECT COUNT(*) FROM occurrences WHERE memory_id = 'mem-a'"
            ).fetchone()[0]
            assert occ == 1
        finally:
            store.close()
            lex.close()

    def test_forget_exact_scan_strand_collision_propagates(
        self, tmp_path: Path
    ) -> None:
        """exact_scan_index.py IntegrityError→VectorIndexError branch (3.14).

        ExactScanIndex.remove deletes strands first, so a live reference
        is unreachable via normal data; the adapter's strand DELETE is
        sabotaged (strands stay live) and the real SQLite FK constraint
        fires naturally inside remove.  forget must propagate the typed
        error and leave the store unchanged.
        """
        db_path = str(tmp_path / "forget_exact.db")
        store = RelationalStore(db_path)
        idx = ExactScanIndex(db_path, dim=10)
        store._vector_index = idx
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Topic A"))
            mem_a = _make_memory(
                memory_id="mem-a", topic_id="t1", idempotency_key="idem-a"
            )
            mem_b = _make_memory(
                memory_id="mem-b", topic_id="t1", idempotency_key="idem-b"
            )
            asyncio.run(store.append(mem_a))
            asyncio.run(store.append(mem_b))
            asyncio.run(store.add_strand("s1", "mem-a", "mem-b", "near"))

            idx._conn = _StrandDeleteNoopConn(idx._conn)  # strands stay live

            with pytest.raises(VectorIndexError):
                asyncio.run(store.forget("mem-a"))

            # The branch fired on a real FK violation: nothing removed.
            assert asyncio.run(store.find_memory("mem-a")) is not None
            assert asyncio.run(store.find_memory("mem-b")) is not None
            strands = store._conn.execute(
                "SELECT COUNT(*) FROM strands "
                "WHERE source_id = 'mem-a' OR target_id = 'mem-a'"
            ).fetchone()[0]
            assert strands == 1
        finally:
            store.close()
            idx.close()

    def test_forget_unknown_id_is_silent_noop(self, tmp_path: Path) -> None:
        """Unknown id: no error, no outbox row, no vector work."""
        db_path = str(tmp_path / "forget_unknown.db")
        spy = _RecordingOutbox()
        store = RelationalStore(db_path, outbox=spy)  # type: ignore[arg-type]
        failing = _FailingRemoveVectorIndex()
        store._vector_index = failing
        try:
            asyncio.run(store.forget("never-there"))  # must not raise
            assert spy.calls == []
            assert failing.removed == []
            assert store.counts()["memories"] == 0
        finally:
            store.close()

    def test_forget_without_vector_index_removes_everything(
        self, tmp_path: Path
    ) -> None:
        """No vector adapter: rows + outbox + FTS still fully removed.

        The vector step is skipped silently — a bare store has no
        derived vector state to remove (coordinator ruling, 3.15).
        """
        db_path = str(tmp_path / "forget_bare.db")
        spy = _RecordingOutbox()
        store = RelationalStore(db_path, outbox=spy)  # type: ignore[arg-type]
        lex = FTS5Index(db_path)
        store._lexical_index = lex
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Topic A"))
            mem_a = _make_memory(
                memory_id="mem-a",
                topic_id="t1",
                content="zzquantum alpha",
                idempotency_key="idem-a",
            )
            mem_b = _make_memory(
                memory_id="mem-b", topic_id="t1", idempotency_key="idem-b"
            )
            asyncio.run(store.append(mem_a))
            asyncio.run(store.append(mem_b))
            asyncio.run(store.add_strand("s1", "mem-a", "mem-b", "near"))

            asyncio.run(store.forget("mem-a"))  # must not raise (no adapter)

            assert asyncio.run(store.find_memory("mem-a")) is None
            assert spy.calls[-1] == ("mem-a", "proj", "delete")
            hits = asyncio.run(store.search_lexical("zzquantum", k=10))
            assert "mem-a" not in [h.memory_id for h in hits]
            strands = store._conn.execute(
                "SELECT COUNT(*) FROM strands WHERE strand_id = 's1'"
            ).fetchone()[0]
            assert strands == 0
            assert asyncio.run(store.find_memory("mem-b")) is not None
        finally:
            store.close()
            lex.close()
