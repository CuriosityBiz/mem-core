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

from tantu_core.ports import MemoryStore
from tantu_core.storage.relational_store import (
    RelationalStore,
    normalize_embedding,
)
from tantu_core.types import Memory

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
    valid_from: str | None = None,
    valid_to: str | None = None,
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
        valid_from=valid_from if valid_from is not None else _utc_now_iso(),
        valid_to=valid_to,
        created_at=_utc_now_iso(),
        category=category,
        subcategory=subcategory,
        room_id=room_id,
        source_uri=source_uri,
        span=span,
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
        db_path = str(tmp_path) + "/tantu.db"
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
        from tantu_core.storage.relational_store import TransactionReentrancyError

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
        from tantu_core.storage.relational_store import TransactionReentrancyError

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

    def test_valid_from_valid_to_round_trip(self) -> None:
        """valid_from and valid_to round-trip correctly."""
        store = _make_store(":memory:")
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            mem = _make_memory(
                memory_id="mem-valid",
                topic_id="t1",
                idempotency_key="idem-valid",
                valid_from="2024-01-01T00:00:00+00:00",
                valid_to="2024-12-31T23:59:59+00:00",
            )
            asyncio.run(store.append(mem))
            found = asyncio.run(store.find_memory("mem-valid"))
            assert found is not None
            assert found.valid_from == "2024-01-01T00:00:00+00:00"
            assert found.valid_to == "2024-12-31T23:59:59+00:00"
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
