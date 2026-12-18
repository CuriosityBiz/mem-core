"""Tests for :class:`SQLiteOutbox` — the SQLite-backed Outbox port.

Gates verified here:

1. **Port conformance** — isinstance(outbox, Outbox) via runtime_checkable.
2. **Schema idempotency** — CREATE TABLE IF NOT EXISTS at init; reopen is
   a no-op; only ``sync_outbox`` exists (no ``_migrations`` sidecar).
3. **Store-file isolation** — the outbox never opens or alters the store
   file (byte-identical, no WAL/SHM sidecars beside it).
4. **Coalescing** — one row per memory under any event order (hypothesis
   property); latest event wins both directions; ``enqueued_at`` stays
   first-insert, ``updated_at`` moves with the latest event.
5. **pending / pending_count / acknowledge** — named behavior, incl.
   rows for memories no store knows returned as they are.
6. **Concurrency** — 8 processes x 25 records into one file, no row loss
   (WAL + busy_timeout, as for the store).
7. **Killed process** — rows committed before a hard exit survive the
   reopen.

Deterministic fixtures only (no LLM, no network).  Coverage target >= 80%.
"""

from __future__ import annotations

import asyncio
import multiprocessing
import os
import sqlite3
import tempfile
import time
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any, cast
from unittest import mock

from hypothesis import given, settings
from hypothesis import strategies as st

from mem_core.ports import Outbox
from mem_core.storage import outbox_sqlite
from mem_core.storage.outbox_sqlite import SQLiteOutbox
from mem_core.types import OutboxOp

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _FakeClock:
    """Deterministic monotonic clock for coalesce timestamp assertions.

    Each call returns the next ``tNNNNNN`` string, so a test knows
    exactly which timestamp each ``record`` call stamped.
    """

    def __init__(self) -> None:
        self.n = 0

    def __call__(self) -> str:
        self.n += 1
        return f"t{self.n:06d}"


def _run_with_retry(
    op: Callable[[], Coroutine[Any, Any, Any]],
    *,
    attempts: int = 5,
) -> Any:
    """Run *op* (a zero-arg async factory) with bounded retry on lock.

    Test-harness-only hardening for the many-writers fixture: a child
    process can be starved past the product ``busy_timeout=5000`` window
    under 8-process write contention, which previously surfaced as a
    flaky ``sqlite3.OperationalError`` (work-status 1.5 fix round).
    Each retry re-arms the product busy timeout — product semantics are
    unchanged; the retry loop lives entirely in the child test process.

    Args:
        op: Zero-argument callable producing the awaitable to run
            (e.g. ``lambda: outbox.record(...)``).
        attempts: Maximum attempts (default 5).

    Returns:
        The awaitable's result.

    Raises:
        sqlite3.OperationalError: The last 'database is locked' error,
            after all attempts are exhausted.
    """
    for attempt in range(attempts):
        try:
            return asyncio.run(op())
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
    """Worker function for concurrent record testing.

    Each process records *count* unique rows into the shared outbox
    file.  Module-level (top-level) so multiprocessing spawn on Windows
    can pickle it.

    Args:
        db_path: Shared outbox database file path.
        process_id: Unique process identifier (affects memory_id).
        count: Number of rows to record.
        result_queue: Queue to push the result dict back to the main
            process.
    """
    errors: list[str] = []
    recorded = 0

    # Schema init (CREATE TABLE IF NOT EXISTS) contends with the other 7
    # children on first open — retry on transient lock, same
    # test-harness-only guard as the records themselves.
    outbox: SQLiteOutbox | None = None
    try:
        for attempt in range(5):
            try:
                outbox = SQLiteOutbox(db_path)
                break
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc) or attempt == 4:
                    raise
                time.sleep(0.25 * (attempt + 1))
        assert outbox is not None
        try:
            for i in range(count):
                memory_id = f"mem-p{process_id}-{i}"
                _run_with_retry(
                    lambda memory_id=memory_id: outbox.record(
                        memory_id, "concurrent-proj", "upsert"
                    )
                )
                recorded += 1
        finally:
            outbox.close()
    except Exception as exc:
        errors.append(str(exc))

    result_queue.put(
        {
            "process_id": process_id,
            "recorded": recorded,
            "errors": errors,
        }
    )


def _suicide_process(db_path: str, count: int) -> None:
    """Worker: record rows, then hard-exit without close (crash sim).

    ``os._exit`` skips all cleanup — no close, no checkpoint, no atexit
    — so only committed rows can survive.  The parent reopens the file
    and counts.  Module-level for multiprocessing spawn safety.

    Args:
        db_path: Outbox database file path.
        count: Number of rows to record before dying.
    """
    outbox = SQLiteOutbox(db_path)
    for i in range(count):
        op: OutboxOp = "upsert" if i % 2 == 0 else "delete"
        asyncio.run(outbox.record(f"mem-kill-{i}", "kill-proj", op))
    os._exit(0)


# ---------------------------------------------------------------------------
# Port conformance
# ---------------------------------------------------------------------------


class TestPortConformance:
    """SQLiteOutbox implements the Outbox protocol."""

    def test_isinstance_outbox(self) -> None:
        """isinstance(outbox, Outbox) returns True."""
        outbox = SQLiteOutbox(":memory:")
        try:
            assert isinstance(outbox, Outbox)
        finally:
            outbox.close()

    def test_runtime_checkable(self) -> None:
        """Outbox is runtime_checkable."""
        # @runtime_checkable makes the class introspectable.
        assert hasattr(Outbox, "__protocol_attrs__")

    def test_all_port_methods_present(self) -> None:
        """SQLiteOutbox has all Outbox port methods."""
        outbox = SQLiteOutbox(":memory:")
        try:
            assert hasattr(outbox, "record")
            assert hasattr(outbox, "pending")
            assert hasattr(outbox, "pending_count")
            assert hasattr(outbox, "acknowledge")
        finally:
            outbox.close()


# ---------------------------------------------------------------------------
# Schema + store-file isolation
# ---------------------------------------------------------------------------


class TestSchemaAndIsolation:
    """The outbox owns its file; the store file is never touched."""

    def test_schema_idempotent_reopen(self) -> None:
        """Reopening the same file preserves rows; init is a no-op."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = str(Path(tmp_dir) / "outbox.db")
            outbox = SQLiteOutbox(path)
            try:
                _run_with_retry(lambda: outbox.record("mem-1", "proj", "upsert"))
            finally:
                outbox.close()

            # Reopen: schema already exists, rows survive.
            reopened = SQLiteOutbox(path)
            try:
                assert asyncio.run(reopened.pending_count()) == 1
                rows = asyncio.run(reopened.pending(["proj"]))
                assert len(rows) == 1
                assert rows[0].memory_id == "mem-1"
            finally:
                reopened.close()

    def test_only_sync_outbox_table_no_migrations_sidecar(self) -> None:
        """The outbox DB holds only sync_outbox — no migration sidecar."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = str(Path(tmp_dir) / "outbox.db")
            outbox = SQLiteOutbox(path)
            try:
                pass
            finally:
                outbox.close()

            conn = sqlite3.connect(path)
            try:
                names = {
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    )
                }
            finally:
                conn.close()
            assert names == {"sync_outbox"}

    def test_store_file_never_touched(self) -> None:
        """The store file stays byte-identical; no sidecars appear."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            store_path = Path(tmp_dir) / "store.db"
            sentinel = b"sentinel store bytes - do not touch"
            store_path.write_bytes(sentinel)
            outbox_path = Path(tmp_dir) / "store.outbox.db"

            outbox = SQLiteOutbox(outbox_path)
            try:
                for i in range(3):
                    _run_with_retry(
                        lambda i=i: outbox.record(f"mem-{i}", "proj", "upsert")
                    )
            finally:
                outbox.close()

            # Store file byte-identical, no WAL/SHM beside it.
            assert store_path.read_bytes() == sentinel
            assert not (Path(tmp_dir) / "store.db-wal").exists()
            assert not (Path(tmp_dir) / "store.db-shm").exists()
            # The outbox file is its own.
            assert outbox_path.exists()


# ---------------------------------------------------------------------------
# Record coalescing (named)
# ---------------------------------------------------------------------------


class TestRecordCoalesce:
    """record() keeps one row per memory; the latest event wins."""

    def test_single_record_roundtrip(self) -> None:
        """One record → one pending row with the recorded fields."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            outbox = SQLiteOutbox(Path(tmp_dir) / "outbox.db")
            try:
                _run_with_retry(lambda: outbox.record("mem-1", "proj-a", "upsert"))
                rows = asyncio.run(outbox.pending(["proj-a"]))
                assert len(rows) == 1
                assert rows[0].memory_id == "mem-1"
                assert rows[0].project == "proj-a"
                assert rows[0].op == "upsert"
                assert rows[0].enqueued_at
                assert rows[0].updated_at
                assert rows[0].enqueued_at <= rows[0].updated_at
            finally:
                outbox.close()

    def test_upsert_coalesce_keeps_enqueued_at(self, monkeypatch) -> None:
        """Two upserts on one id: one row, enqueued_at first, updated_at last."""
        clock = _FakeClock()
        monkeypatch.setattr(outbox_sqlite, "_utc_now_iso", clock)
        with tempfile.TemporaryDirectory() as tmp_dir:
            outbox = SQLiteOutbox(Path(tmp_dir) / "outbox.db")
            try:
                _run_with_retry(lambda: outbox.record("mem-1", "proj", "upsert"))
                _run_with_retry(lambda: outbox.record("mem-1", "proj", "upsert"))
                rows = asyncio.run(outbox.pending(["proj"]))
                assert len(rows) == 1
                assert rows[0].enqueued_at == "t000001"
                assert rows[0].updated_at == "t000002"
                assert asyncio.run(outbox.pending_count()) == 1
            finally:
                outbox.close()

    def test_delete_then_upsert_flips_back(self, monkeypatch) -> None:
        """Op flips both ways: upsert → delete → upsert ends upsert."""
        clock = _FakeClock()
        monkeypatch.setattr(outbox_sqlite, "_utc_now_iso", clock)
        with tempfile.TemporaryDirectory() as tmp_dir:
            outbox = SQLiteOutbox(Path(tmp_dir) / "outbox.db")
            try:
                _run_with_retry(lambda: outbox.record("mem-1", "proj", "upsert"))
                _run_with_retry(lambda: outbox.record("mem-1", "proj", "delete"))
                _run_with_retry(lambda: outbox.record("mem-1", "proj", "upsert"))
                rows = asyncio.run(outbox.pending(["proj"]))
                assert len(rows) == 1
                assert rows[0].op == "upsert"
                assert rows[0].enqueued_at == "t000001"
                assert rows[0].updated_at == "t000003"
            finally:
                outbox.close()

    def test_upsert_then_delete_ends_delete(self, monkeypatch) -> None:
        """Op flips the other way: upsert → delete ends delete."""
        clock = _FakeClock()
        monkeypatch.setattr(outbox_sqlite, "_utc_now_iso", clock)
        with tempfile.TemporaryDirectory() as tmp_dir:
            outbox = SQLiteOutbox(Path(tmp_dir) / "outbox.db")
            try:
                _run_with_retry(lambda: outbox.record("mem-1", "proj", "upsert"))
                _run_with_retry(lambda: outbox.record("mem-1", "proj", "delete"))
                rows = asyncio.run(outbox.pending(["proj"]))
                assert len(rows) == 1
                assert rows[0].op == "delete"
            finally:
                outbox.close()

    def test_project_moves_with_latest_event(self, monkeypatch) -> None:
        """Coalesce refreshes project to the latest event's value."""
        clock = _FakeClock()
        monkeypatch.setattr(outbox_sqlite, "_utc_now_iso", clock)
        with tempfile.TemporaryDirectory() as tmp_dir:
            outbox = SQLiteOutbox(Path(tmp_dir) / "outbox.db")
            try:
                _run_with_retry(lambda: outbox.record("mem-1", "proj-a", "upsert"))
                _run_with_retry(lambda: outbox.record("mem-1", "proj-b", "upsert"))
                assert asyncio.run(outbox.pending(["proj-a"])) == []
                rows = asyncio.run(outbox.pending(["proj-b"]))
                assert len(rows) == 1
                assert rows[0].project == "proj-b"
                assert asyncio.run(outbox.pending_count()) == 1
            finally:
                outbox.close()


# ---------------------------------------------------------------------------
# Record coalescing (hypothesis property)
# ---------------------------------------------------------------------------


_event_strategy = st.tuples(
    st.sampled_from(["m1", "m2", "m3", "m4"]),
    st.sampled_from(["proj-a", "proj-b", "proj-c"]),
    st.sampled_from(["upsert", "delete"]),
)
_events_strategy = st.lists(_event_strategy, min_size=1, max_size=30)


@given(events=_events_strategy)
@settings(max_examples=100)
def test_property_record_coalesces_to_one_row_per_memory(
    events: list[tuple[str, str, str]],
) -> None:
    """Any event order → exactly one row per memory id, latest event wins."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / "outbox.db"
        outbox = SQLiteOutbox(path)
        try:

            async def _record_all() -> None:
                for memory_id, project, op in events:
                    await outbox.record(memory_id, project, cast(OutboxOp, op))

            asyncio.run(_record_all())

            projects = sorted({project for _, project, _ in events})
            rows = asyncio.run(outbox.pending(projects))
            by_id = {row.memory_id: row for row in rows}
            expected_ids = {memory_id for memory_id, _, _ in events}

            # One row per memory — coalesce, never append.
            assert len(rows) == len(expected_ids)
            assert set(by_id) == expected_ids

            # Latest event wins, both directions.
            for memory_id in expected_ids:
                last = [e for e in events if e[0] == memory_id][-1]
                assert by_id[memory_id].op == last[2]
                assert by_id[memory_id].project == last[1]

            # Raw table count agrees.
            conn = sqlite3.connect(path)
            try:
                count = conn.execute("SELECT COUNT(*) FROM sync_outbox").fetchone()[0]
            finally:
                conn.close()
            assert count == len(expected_ids)
        finally:
            outbox.close()


@given(events=_events_strategy)
@settings(max_examples=100)
def test_property_coalesce_keeps_first_enqueued_and_last_updated(
    events: list[tuple[str, str, str]],
) -> None:
    """enqueued_at is the first event's stamp; updated_at the last's."""
    clock = _FakeClock()
    # Patch inside the body (not via a fixture): hypothesis re-runs the
    # body per example and function-scoped fixtures trip the
    # function_scoped_fixture health check.
    with mock.patch.object(outbox_sqlite, "_utc_now_iso", clock):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "outbox.db"
            outbox = SQLiteOutbox(path)
            try:

                async def _record_all() -> None:
                    for memory_id, project, op in events:
                        await outbox.record(memory_id, project, cast(OutboxOp, op))

                asyncio.run(_record_all())

                projects = sorted({project for _, project, _ in events})
                rows = asyncio.run(outbox.pending(projects))
                by_id = {row.memory_id: row for row in rows}

                for memory_id, row in by_id.items():
                    idxs = [i for i, e in enumerate(events) if e[0] == memory_id]
                    first_i, last_i = idxs[0], idxs[-1]
                    # record() stamps exactly one clock value per call, in
                    # event order: event i carries t{i+1:06d}.
                    assert row.enqueued_at == f"t{first_i + 1:06d}"
                    assert row.updated_at == f"t{last_i + 1:06d}"
            finally:
                outbox.close()


# ---------------------------------------------------------------------------
# pending / pending_count
# ---------------------------------------------------------------------------


class TestPending:
    """pending(projects) and pending_count() behave as named."""

    def test_pending_filters_by_project(self) -> None:
        """Only rows of the listed projects come back."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            outbox = SQLiteOutbox(Path(tmp_dir) / "outbox.db")
            try:
                _run_with_retry(lambda: outbox.record("mem-1", "proj-a", "upsert"))
                _run_with_retry(lambda: outbox.record("mem-2", "proj-b", "upsert"))
                rows = asyncio.run(outbox.pending(["proj-a"]))
                assert [r.memory_id for r in rows] == ["mem-1"]
            finally:
                outbox.close()

    def test_pending_multiple_projects(self) -> None:
        """Several projects in one call."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            outbox = SQLiteOutbox(Path(tmp_dir) / "outbox.db")
            try:
                _run_with_retry(lambda: outbox.record("mem-1", "proj-a", "upsert"))
                _run_with_retry(lambda: outbox.record("mem-2", "proj-b", "upsert"))
                _run_with_retry(lambda: outbox.record("mem-3", "proj-c", "upsert"))
                rows = asyncio.run(outbox.pending(["proj-a", "proj-c"]))
                assert {r.memory_id for r in rows} == {"mem-1", "mem-3"}
            finally:
                outbox.close()

    def test_pending_empty_projects_returns_empty(self) -> None:
        """An empty project list matches no rows."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            outbox = SQLiteOutbox(Path(tmp_dir) / "outbox.db")
            try:
                _run_with_retry(lambda: outbox.record("mem-1", "proj-a", "upsert"))
                assert asyncio.run(outbox.pending([])) == []
            finally:
                outbox.close()

    def test_pending_order_by_enqueued_then_id(self, monkeypatch) -> None:
        """Rows come back ordered by enqueued_at, then memory_id."""
        clock = _FakeClock()
        monkeypatch.setattr(outbox_sqlite, "_utc_now_iso", clock)
        with tempfile.TemporaryDirectory() as tmp_dir:
            outbox = SQLiteOutbox(Path(tmp_dir) / "outbox.db")
            try:
                # Same timestamp bucket via coalesce-free inserts is not
                # possible; use distinct stamps to pin enqueued order.
                _run_with_retry(lambda: outbox.record("mem-b", "proj", "upsert"))
                _run_with_retry(lambda: outbox.record("mem-a", "proj", "upsert"))
                rows = asyncio.run(outbox.pending(["proj"]))
                assert [r.memory_id for r in rows] == ["mem-b", "mem-a"]
            finally:
                outbox.close()

    def test_pending_unknown_memory_row_returned_as_is(self) -> None:
        """A row for a memory no store knows is returned as it is."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            outbox = SQLiteOutbox(Path(tmp_dir) / "outbox.db")
            try:
                _run_with_retry(
                    lambda: outbox.record("ghost-memory", "proj-x", "delete")
                )
                rows = asyncio.run(outbox.pending(["proj-x"]))
                assert len(rows) == 1
                row = rows[0]
                assert row.memory_id == "ghost-memory"
                assert row.project == "proj-x"
                assert row.op == "delete"
                assert row.enqueued_at
                assert row.updated_at
            finally:
                outbox.close()

    def test_pending_count_counts_all_projects(self) -> None:
        """pending_count spans every project in the file."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            outbox = SQLiteOutbox(Path(tmp_dir) / "outbox.db")
            try:
                assert asyncio.run(outbox.pending_count()) == 0
                _run_with_retry(lambda: outbox.record("mem-1", "proj-a", "upsert"))
                _run_with_retry(lambda: outbox.record("mem-2", "proj-b", "delete"))
                # Coalesced duplicate does not add a row.
                _run_with_retry(lambda: outbox.record("mem-1", "proj-a", "upsert"))
                assert asyncio.run(outbox.pending_count()) == 2
            finally:
                outbox.close()


# ---------------------------------------------------------------------------
# acknowledge
# ---------------------------------------------------------------------------


class TestAcknowledge:
    """acknowledge(ids) drops rows and behaves as named."""

    def test_acknowledge_drops_rows_and_returns_count(self) -> None:
        """Only the listed ids are dropped; the count reflects it."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            outbox = SQLiteOutbox(Path(tmp_dir) / "outbox.db")
            try:
                _run_with_retry(lambda: outbox.record("mem-1", "proj", "upsert"))
                _run_with_retry(lambda: outbox.record("mem-2", "proj", "upsert"))
                removed = _run_with_retry(lambda: outbox.acknowledge(["mem-1"]))
                assert removed == 1
                assert asyncio.run(outbox.pending_count()) == 1
                rows = asyncio.run(outbox.pending(["proj"]))
                assert [r.memory_id for r in rows] == ["mem-2"]
            finally:
                outbox.close()

    def test_acknowledge_unknown_ids_ignored(self) -> None:
        """Ids with no row are ignored; only real drops are counted."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            outbox = SQLiteOutbox(Path(tmp_dir) / "outbox.db")
            try:
                _run_with_retry(lambda: outbox.record("mem-1", "proj", "upsert"))
                removed = _run_with_retry(
                    lambda: outbox.acknowledge(["ghost", "mem-1", "phantom"])
                )
                assert removed == 1
                assert asyncio.run(outbox.pending_count()) == 0
            finally:
                outbox.close()

    def test_acknowledge_empty_returns_zero(self) -> None:
        """An empty id list drops nothing and raises nothing."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            outbox = SQLiteOutbox(Path(tmp_dir) / "outbox.db")
            try:
                assert asyncio.run(outbox.acknowledge([])) == 0
            finally:
                outbox.close()

    def test_acknowledge_then_record_again_fresh_enqueued(self, monkeypatch) -> None:
        """pushed → upsert: a later change after ack starts a new row."""
        clock = _FakeClock()
        monkeypatch.setattr(outbox_sqlite, "_utc_now_iso", clock)
        with tempfile.TemporaryDirectory() as tmp_dir:
            outbox = SQLiteOutbox(Path(tmp_dir) / "outbox.db")
            try:
                _run_with_retry(lambda: outbox.record("mem-1", "proj", "upsert"))
                _run_with_retry(lambda: outbox.acknowledge(["mem-1"]))
                _run_with_retry(lambda: outbox.record("mem-1", "proj", "upsert"))
                rows = asyncio.run(outbox.pending(["proj"]))
                assert len(rows) == 1
                # Fresh row: enqueued_at is the second record call's stamp
                # (acknowledge consumes no clock tick), not the first
                # row's.
                assert rows[0].enqueued_at == "t000002"
                assert rows[0].updated_at == "t000002"
            finally:
                outbox.close()


# ---------------------------------------------------------------------------
# Concurrency
# ---------------------------------------------------------------------------


class TestConcurrency:
    """Many writer processes, one file, no row loss."""

    def test_many_writers_one_file(self) -> None:
        """8 processes x 25 records = 200 rows, no loss.

        Uses multiprocessing.Process (not ThreadPool) to truly test WAL
        contention handling.  Each process records to the same file.
        WAL + busy_timeout=5000 handles write contention; children
        additionally carry a bounded retry-on-'database is locked'
        guard (test harness only) so a child starved past a single
        busy_timeout window re-arms it instead of flaking.

        Runtime must complete in < 30 seconds.
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = str(Path(tmp_dir) / "outbox.db")

            num_processes = 8
            records_per_process = 25
            total_expected = num_processes * records_per_process

            result_queue: multiprocessing.Queue[dict[str, object]] = (
                multiprocessing.Queue()
            )

            processes: list[multiprocessing.Process] = []
            for pid in range(num_processes):
                p = multiprocessing.Process(
                    target=_writer_process,
                    args=(db_path, pid, records_per_process, result_queue),
                )
                p.start()
                processes.append(p)

            for p in processes:
                p.join(timeout=30)

            for p in processes:
                assert not p.is_alive(), f"process {p.pid} did not finish in time"
                assert p.exitcode == 0, (
                    f"process {p.pid} failed with exitcode {p.exitcode}"
                )

            all_results: list[dict[str, object]] = []
            while not result_queue.empty():
                all_results.append(result_queue.get(timeout=5))

            assert len(all_results) == num_processes, (
                f"expected {num_processes} results, got {len(all_results)}"
            )

            for result in all_results:
                assert result["recorded"] == records_per_process, (
                    f"process {result['process_id']} recorded "
                    f"{result['recorded']}/{records_per_process} "
                    f"(expected all {records_per_process}) — "
                    f"child errors: {result['errors']}"
                )
                assert result["errors"] == [], (
                    f"process {result['process_id']} had errors: {result['errors']}"
                )

            # Open the DB raw and count rows — no adapter in the loop.
            conn = sqlite3.connect(db_path)
            try:
                count = conn.execute("SELECT COUNT(*) FROM sync_outbox").fetchone()[0]
                assert count == total_expected, (
                    f"expected {total_expected} rows, got {count}"
                )

                for pid in range(num_processes):
                    for i in range(records_per_process):
                        mid = f"mem-p{pid}-{i}"
                        row = conn.execute(
                            "SELECT memory_id FROM sync_outbox WHERE memory_id = ?",
                            (mid,),
                        ).fetchone()
                        assert row is not None, f"row {mid} lost"
            finally:
                conn.close()


# ---------------------------------------------------------------------------
# Killed process
# ---------------------------------------------------------------------------


class TestKilledProcess:
    """Rows survive a hard-exiting process and the reopen.

    No existing kill pattern in the repo — greenfield here.  The child
    records rows (each committed before the next) and then ``os._exit``s
    without close, so only committed rows can survive; the parent
    reopens and counts.
    """

    def test_committed_rows_survive_hard_exit(self) -> None:
        """Child records 10 rows, os._exit(0); reopen shows all 10."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = str(Path(tmp_dir) / "outbox.db")

            p = multiprocessing.Process(
                target=_suicide_process,
                args=(db_path, 10),
            )
            p.start()
            p.join(timeout=30)

            assert not p.is_alive(), "process did not finish in time"
            assert p.exitcode == 0, f"process failed with exitcode {p.exitcode}"

            # Reopen through the adapter.
            reopened = SQLiteOutbox(db_path)
            try:
                assert asyncio.run(reopened.pending_count()) == 10
                rows = asyncio.run(reopened.pending(["kill-proj"]))
                assert len(rows) == 10
                for i, row in enumerate(rows):
                    assert row.memory_id == f"mem-kill-{i}"
                    expected_op: OutboxOp = "upsert" if i % 2 == 0 else "delete"
                    assert row.op == expected_op
                    assert row.enqueued_at
                    assert row.updated_at
            finally:
                reopened.close()

            # Raw count agrees — no adapter in the loop.
            conn = sqlite3.connect(db_path)
            try:
                count = conn.execute("SELECT COUNT(*) FROM sync_outbox").fetchone()[0]
            finally:
                conn.close()
            assert count == 10
