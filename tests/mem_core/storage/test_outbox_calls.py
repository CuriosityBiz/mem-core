"""Tests for outbox call sites in :class:`RelationalStore` (plan §3.1.1).

Gates verified here:

1. **Record-before-write** — ``append`` records before the memory write
   on the new-row branch and on the replay branch; ``add_occurrence``
   and ``update_embedding`` record first too.
2. **Stray row, no memory** — a fault injected after the record and
   before the write leaves a stray outbox row and no memory, and the
   store stays usable.
3. **Failing record never blocks** — a failing ``record`` never blocks
   the memory write and is logged with the memory id and never the
   content.  The exception is ``op="delete"`` (review fix): the delete
   row IS the forget intent, so a failing delete record propagates
   before any store mutation — fail closed.
4. **build_store wiring** — ``build_store`` constructs the SQLite
   outbox beside the store file and injects it.
5. **No-outbox path** — a store built without an outbox behaves exactly
   as before (the rest of the existing suite is unchanged).

Deterministic fixtures only (no LLM, no network).  Coverage target >= 80%.
"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from mem_core.ports import Outbox
from mem_core.storage.outbox_sqlite import SQLiteOutbox
from mem_core.storage.relational_store import RelationalStore
from mem_core.types import Memory, OutboxOp
from mem_core.wiring import build_store

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()


def _make_memory(
    memory_id: str = "mem-1",
    project: str = "proj",
    topic_id: str = "t1",
    content: str = "test content",
    idempotency_key: str = "idem-1",
    embedding_model_id: str = "fake-0",
) -> Memory:
    """Build a deterministic Memory record for testing."""
    return Memory(
        memory_id=memory_id,
        project=project,
        topic_id=topic_id,
        content=content,
        embedding=[0.1] * 10,
        idempotency_key=idempotency_key,
        embedding_model_id=embedding_model_id,
        importance=1.0,
        created_at=_utc_now_iso(),
        category=None,
        subcategory=None,
        room_id="",
        source_uri=None,
        span=None,
        observed_at=None,
        event_from=None,
        event_to=None,
        expired_at=None,
    )


class _SpyOutbox:
    """Outbox implementation recording every ``record`` call.

    Optionally runs a *probe* (sync, zero-arg) synchronously inside
    ``record`` — used to observe store state at record time, proving
    the record happens before the memory write.
    """

    def __init__(self, probe=None) -> None:
        self.calls: list[tuple[str, str, OutboxOp]] = []
        self._probe = probe

    async def record(self, memory_id: str, project: str, op: OutboxOp) -> None:
        self.calls.append((memory_id, project, op))
        if self._probe is not None:
            self._probe()


class _FailingOutbox:
    """Outbox implementation whose ``record`` always raises."""

    async def record(self, memory_id: str, project: str, op: OutboxOp) -> None:
        raise RuntimeError("outbox down")


def _memory_count(store: RelationalStore, memory_id: str) -> int:
    """Sync probe: number of memory rows with *memory_id*."""
    row = store._conn.execute(
        "SELECT COUNT(*) FROM memories WHERE memory_id = ?", (memory_id,)
    ).fetchone()
    return int(row[0])


# ---------------------------------------------------------------------------
# 1. Record-before-write: append (new-row branch and replay branch)
# ---------------------------------------------------------------------------


class TestAppendRecordsBeforeWrite:
    """``append`` records before the memory write, both branches."""

    def test_new_row_records_while_memory_absent(self) -> None:
        """On the new-row branch, the record happens while the memory
        row is still absent — proving record-before-write."""
        store_holder: list[RelationalStore] = []

        def probe() -> None:
            # Runs synchronously inside record(), before _append is
            # dispatched: the memory row must not exist yet.
            assert _memory_count(store_holder[0], "mem-1") == 0

        store = RelationalStore(":memory:", outbox=_SpyOutbox(probe))
        store_holder.append(store)
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            mid = asyncio.run(store.append(_make_memory(topic_id="t1")))
            assert mid == "mem-1"
            assert asyncio.run(store.find_memory("mem-1")) is not None
        finally:
            store.close()

    def test_new_row_recorded_call(self) -> None:
        """A fresh append records one upsert with the memory's id and
        project."""
        spy = _SpyOutbox()
        store = RelationalStore(":memory:", outbox=spy)
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            asyncio.run(store.append(_make_memory(memory_id="mem-9", project="pX")))
        finally:
            store.close()
        assert spy.calls == [("mem-9", "pX", "upsert")]

    def test_replay_branch_records_too(self) -> None:
        """A replay (idempotency-key conflict) records before the write
        as well — the record precedes both branches of ``_append``."""
        spy = _SpyOutbox()
        store = RelationalStore(":memory:", outbox=spy)
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            mem = _make_memory(idempotency_key="k1")
            first = asyncio.run(store.append(mem))
            # Replay the same memory — conflict branch returns existing id.
            second = asyncio.run(store.append(mem))
            assert first == second == "mem-1"
        finally:
            store.close()
        # One record per append attempt, both before the write.
        assert spy.calls == [
            ("mem-1", "proj", "upsert"),
            ("mem-1", "proj", "upsert"),
        ]

    def test_record_happens_before_memory_write(self) -> None:
        """Ordering proof for both branches: the outbox record is
        observed before the memory write executes."""
        events: list[str] = []

        class _OrderSpy(_SpyOutbox):
            async def record(self, memory_id: str, project: str, op: OutboxOp) -> None:
                events.append("record")
                await super().record(memory_id, project, op)

        store = RelationalStore(":memory:", outbox=_OrderSpy())
        orig_append = store._append

        def instrumented_append(memory: Memory) -> str:
            events.append("write")
            return orig_append(memory)

        store._append = instrumented_append  # type: ignore[method-assign]
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            mem = _make_memory(idempotency_key="k1")
            asyncio.run(store.append(mem))
            # Replay the same memory — hits the conflict branch.
            asyncio.run(store.append(mem))
        finally:
            store.close()
        # New-row branch then replay branch — record always first.
        assert events == ["record", "write", "record", "write"]


# ---------------------------------------------------------------------------
# 2. Record-before-write: add_occurrence and update_embedding
# ---------------------------------------------------------------------------


class TestOccurrenceAndEmbeddingRecordFirst:
    """``add_occurrence`` and ``update_embedding`` record first too."""

    def test_add_occurrence_records_before_write(self) -> None:
        """The occurrence record happens while the occurrence row is
        still absent."""
        store_holder: list[RelationalStore] = []

        def probe() -> None:
            uris = [occ[2] for occ in store_holder[0].list_occurrences()]
            assert "src-a" not in uris

        spy = _SpyOutbox(probe)
        store = RelationalStore(":memory:", outbox=spy)
        store_holder.append(store)
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            asyncio.run(store.append(_make_memory(topic_id="t1")))
            spy.calls.clear()
            asyncio.run(store.add_occurrence("mem-1", "proj", "src-a", None))
            assert spy.calls == [("mem-1", "proj", "upsert")]
            # The occurrence itself was written.
            assert any(occ[2] == "src-a" for occ in store.list_occurrences())
        finally:
            store.close()

    def test_update_embedding_records_with_row_project(self) -> None:
        """``update_embedding_model`` has no project param — it SELECTs the
        row's project and records with it, before the write."""
        store_holder: list[RelationalStore] = []

        def probe() -> None:
            # At record time the embedding model id must still be old.
            row = (
                store_holder[0]
                ._conn.execute(
                    "SELECT embedding_model_id FROM memories WHERE memory_id = ?",
                    ("mem-1",),
                )
                .fetchone()
            )
            assert row is not None and row[0] == "fake-0"

        spy = _SpyOutbox(probe)
        store = RelationalStore(":memory:", outbox=spy)
        store_holder.append(store)
        try:
            asyncio.run(store.upsert_topic("t1", "proj-x", "Test Topic"))
            asyncio.run(store.append(_make_memory(topic_id="t1", project="proj-x")))
            spy.calls.clear()
            asyncio.run(store.update_embedding_model("mem-1", "fake-1"))
            assert spy.calls == [("mem-1", "proj-x", "upsert")]
            # The update applied.
            row = store._conn.execute(
                "SELECT embedding_model_id FROM memories WHERE memory_id = ?",
                ("mem-1",),
            ).fetchone()
            assert row is not None and row[0] == "fake-1"
        finally:
            store.close()

    def test_update_embedding_missing_row_records_nothing(self) -> None:
        """A missing target row records nothing and raises ValueError
        exactly as before."""
        spy = _SpyOutbox()
        store = RelationalStore(":memory:", outbox=spy)
        try:
            with pytest.raises(ValueError):
                asyncio.run(store.update_embedding_model("nope", "fake-1"))
        finally:
            store.close()
        assert spy.calls == []


# ---------------------------------------------------------------------------
# 3. Fault between record and write: stray row, no memory, usable store
# ---------------------------------------------------------------------------


class TestFaultBetweenRecordAndWrite:
    """A fault after the record and before the write leaves a stray row
    and no memory; the store stays usable."""

    def test_stray_row_no_memory_store_usable(self, tmp_path: Path) -> None:
        """FK violation (unknown topic) faults the write after the
        record: the outbox keeps a stray row, the memory is absent, and
        subsequent writes still work."""
        db_path = tmp_path / "store.db"
        outbox = SQLiteOutbox(f"{db_path}.outbox.db")
        store = RelationalStore(str(db_path), outbox=outbox)
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            # Healthy append first — one pending row.
            asyncio.run(store.append(_make_memory(memory_id="mem-ok", topic_id="t1")))
            assert asyncio.run(outbox.pending_count()) == 1

            # Fault: unknown topic_id → FK violation inside _append,
            # after the record already ran.  Distinct idempotency key
            # so the fault hits the new-row branch's memory INSERT.
            with pytest.raises(sqlite3.IntegrityError):
                asyncio.run(
                    store.append(
                        _make_memory(
                            memory_id="mem-bad",
                            topic_id="ghost-topic",
                            idempotency_key="k-bad",
                        )
                    )
                )

            # Stray row: the outbox holds a row for a memory no store
            # knows.
            rows = asyncio.run(outbox.pending(["proj"]))
            stray = [r for r in rows if r.memory_id == "mem-bad"]
            assert len(stray) == 1
            assert stray[0].op == "upsert"
            # No memory was written.
            assert asyncio.run(store.find_memory("mem-bad")) is None
            assert asyncio.run(store.find_memory("mem-ok")) is not None

            # The store stays usable: a healthy append still works.
            asyncio.run(
                store.append(
                    _make_memory(
                        memory_id="mem-ok2",
                        topic_id="t1",
                        idempotency_key="k-ok2",
                    )
                )
            )
            assert asyncio.run(store.find_memory("mem-ok2")) is not None
            assert asyncio.run(outbox.pending_count()) == 3
        finally:
            outbox.close()
            store.close()


# ---------------------------------------------------------------------------
# 4. Failing record never blocks the write; logged with id, never content
# ---------------------------------------------------------------------------


class TestFailingRecordNeverBlocks:
    """A failing ``record`` never blocks the memory write."""

    def test_append_survives_failing_record(self, caplog) -> None:
        """The memory is written despite the record failing; the log
        carries the memory id and never the content."""
        secret = "SECRET-CONTENT-MARKER-DO-NOT-LOG"
        store = RelationalStore(":memory:", outbox=_FailingOutbox())
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            with caplog.at_level(logging.WARNING):
                mid = asyncio.run(store.append(_make_memory(content=secret)))
            assert mid == "mem-1"
            found = asyncio.run(store.find_memory("mem-1"))
            assert found is not None
            assert found.content == secret
        finally:
            store.close()
        assert "mem-1" in caplog.text
        assert secret not in caplog.text

    def test_update_embedding_survives_failing_record(self, caplog) -> None:
        """The embedding update is applied despite the record failing."""
        secret = "SECRET-CONTENT-MARKER-DO-NOT-LOG"
        store = RelationalStore(":memory:", outbox=_FailingOutbox())
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            asyncio.run(store.append(_make_memory(content=secret)))
            with caplog.at_level(logging.WARNING):
                asyncio.run(store.update_embedding_model("mem-1", "fake-2"))
        finally:
            store.close()
        assert "mem-1" in caplog.text
        assert secret not in caplog.text

    def test_add_occurrence_survives_failing_record(self, caplog) -> None:
        """The occurrence insert is applied despite the record failing."""
        store = RelationalStore(":memory:", outbox=_FailingOutbox())
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            asyncio.run(store.append(_make_memory()))
            with caplog.at_level(logging.WARNING):
                asyncio.run(store.add_occurrence("mem-1", "proj", "src-x", None))
            assert any(occ[2] == "src-x" for occ in store.list_occurrences())
        finally:
            store.close()
        assert "mem-1" in caplog.text


class TestDeleteRecordFailsClosed:
    """Review fix: the delete row IS the forget intent.  A failing
    delete record propagates BEFORE any store mutation — swallowing it
    would leave the memory gone locally while its cluster file stays
    forever (no tombstone, no propagation, other members keep the
    content).  Upsert records keep the never-block convention."""

    def test_forget_propagates_failing_delete_record(self) -> None:
        """The forget raises and NOTHING is removed — the memory
        survives to be forgotten again once the outbox is healthy."""
        store = RelationalStore(":memory:", outbox=_FailingOutbox())
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            # The append's upsert record fails too — upserts keep the
            # never-block convention, so the memory is written.
            asyncio.run(store.append(_make_memory()))
            with pytest.raises(RuntimeError, match="outbox down"):
                asyncio.run(store.forget("mem-1"))
            # Fail closed: the row is still there.
            assert asyncio.run(store.find_memory("mem-1")) is not None
        finally:
            store.close()


# ---------------------------------------------------------------------------
# 5. build_store wiring
# ---------------------------------------------------------------------------


class TestBuildStoreWiring:
    """``build_store`` constructs the SQLite outbox beside the store
    file and injects it."""

    @pytest.fixture()
    def lance_installed(self) -> None:
        """House gate: build_store wires the vector leg onto the shared
        Lance table (single-copy embeddings, plan §10 L5b), so the
        lancedb extra is required for these wiring tests."""
        if importlib.util.find_spec("lancedb") is None:
            if os.environ.get("MEM_CORE_REQUIRE_LANCEDB") == "1":
                pytest.fail("LanceDB is required by this test job")
            pytest.skip("Install the lancedb extra to exercise build_store")

    def test_build_store_injects_outbox_beside_store(
        self, lance_installed: None, tmp_path: Path
    ) -> None:
        """The outbox file sits at ``<db_path>.outbox.db`` and the store
        uses it for its writes."""
        db_path = tmp_path / "store.db"
        store, vec_idx, lex_idx = build_store(db_path, 10)
        try:
            outbox = store._outbox
            assert isinstance(outbox, SQLiteOutbox)
            assert isinstance(outbox, Outbox)
            assert (tmp_path / "store.db.outbox.db").exists()
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            mid = asyncio.run(store.append(_make_memory(topic_id="t1")))
            assert isinstance(outbox, SQLiteOutbox)
            rows = asyncio.run(outbox.pending(["proj"]))
            assert [r.memory_id for r in rows] == [mid]
        finally:
            lex_idx.close()
            vec_idx.close()
            store.close()

    def test_build_store_keeps_three_tuple_return(
        self, lance_installed: None, tmp_path: Path
    ) -> None:
        """The 3-tuple return is unchanged for existing callers."""
        store, vec_idx, lex_idx = build_store(tmp_path / "s.db", 10)
        try:
            assert isinstance(store, RelationalStore)
        finally:
            lex_idx.close()
            vec_idx.close()
            store.close()


# ---------------------------------------------------------------------------
# 6. No-outbox path unchanged
# ---------------------------------------------------------------------------


class TestNoOutboxPath:
    """A store built without an outbox behaves exactly as before."""

    def test_store_without_outbox_records_nothing(self) -> None:
        """All three write sites work with no outbox injected."""
        store = RelationalStore(":memory:")
        try:
            assert store._outbox is None
            asyncio.run(store.upsert_topic("t1", "proj", "Test Topic"))
            mid = asyncio.run(store.append(_make_memory(topic_id="t1")))
            assert mid == "mem-1"
            asyncio.run(store.add_occurrence("mem-1", "proj", "src-a", None))
            asyncio.run(store.update_embedding_model("mem-1", "fake-3"))
            found = asyncio.run(store.find_memory("mem-1"))
            assert found is not None
            assert found.embedding_model_id == "fake-3"
        finally:
            store.close()
