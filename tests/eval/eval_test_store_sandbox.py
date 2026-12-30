"""Tests for :mod:`eval.usefulness.store_sandbox` — the B1 isolation seam.

Gate of segment B1 (plan §10, table row B1): the sandbox store copy, the
store fingerprint and the write guard.  Every fixture store here is a
throwaway seeded through ``mem_core`` itself (``RelationalStore``); the live
store is never read and nothing touches the network.

Covered:

* :func:`copy_live` copies through the SQLite backup API — including pages
  still in the WAL, which a plain file copy loses — keeps the file name,
  replaces a stale destination, refuses a self-copy, and copies the outbox.
* :func:`fingerprint` is deterministic, reports ``row_count`` and
  ``max_created_at``, and includes the WAL sidecar size.
* :func:`store_write_detected` catches a committed write, catches a write
  that only landed in the WAL (same database sha256), fails closed on a
  missing fingerprint, and accepts a mapped fingerprint read back from JSON.
* :func:`make_read_only` freezes the copy at ``0444``.
* The CLI prints JSON for ``fingerprint``/``copy``/``readonly`` and exits 2
  on a store error.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import sqlite3
import stat
from pathlib import Path

import pytest
from eval.usefulness.store_sandbox import (
    READ_ONLY_MODE,
    Fingerprint,
    copy_live,
    fingerprint,
    main,
    make_read_only,
    store_write_detected,
)

from mem_core.storage.relational_store import RelationalStore
from mem_core.types import Memory

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _memory(index: int, project: str = "mem-core") -> Memory:
    """Build a deterministic memory record for a throwaway store."""
    return Memory(
        memory_id=f"mem-{index}",
        project=project,
        topic_id="topic-1",
        content=f"[decision] fact {index} of the B1 fixture store",
        embedding=None,
        idempotency_key=f"idem-{index}",
        embedding_model_id="fake-0",
        created_at=f"2026-12-30T00:00:0{index}+00:00",
    )


def _seed(db_path: Path, count: int = 3) -> None:
    """Seed ``db_path`` with ``count`` memories through ``RelationalStore``."""
    store = RelationalStore(db_path)
    try:
        asyncio.run(store.upsert_topic("topic-1", "mem-core", "B1 fixture topic"))
        for index in range(count):
            asyncio.run(store.append(_memory(index)))
    finally:
        store.close()


def _row_count(db_path: Path) -> int:
    """Count ``memories`` rows through a plain read-write connection."""
    with sqlite3.connect(str(db_path)) as conn:
        row = conn.execute("SELECT COUNT(*) FROM memories").fetchone()
    return int(row[0]) if row is not None else -1


def _immutable_row_count(db_path: Path) -> int:
    """Count rows the way a bare file copy would see them (main file only)."""
    uri = f"{db_path.resolve().as_uri()}?mode=ro&immutable=1"
    with sqlite3.connect(uri, uri=True) as conn:
        try:
            row = conn.execute("SELECT COUNT(*) FROM memories").fetchone()
        except sqlite3.OperationalError:
            return 0
    return int(row[0]) if row is not None else 0


@pytest.fixture
def source_store(tmp_path: Path) -> Path:
    """A closed, checkpointed throwaway store with three memories."""
    db_path = tmp_path / "live" / "mem-core.db"
    db_path.parent.mkdir()
    _seed(db_path)
    return db_path


# ---------------------------------------------------------------------------
# copy_live
# ---------------------------------------------------------------------------


class TestCopyLive:
    """The sandbox copy is complete, independent and named for the server."""

    def test_copy_keeps_name_and_rows(self, source_store: Path, tmp_path: Path) -> None:
        """The copy lives in the sandbox dir under the source's own name."""
        dest_dir = tmp_path / "run" / "store"
        dest = copy_live(source_store, dest_dir)

        assert dest == dest_dir / "mem-core.db"
        assert dest.is_file()
        assert _row_count(dest) == 3
        assert fingerprint(dest).row_count == fingerprint(source_store).row_count
        assert fingerprint(dest).max_created_at == "2026-12-30T00:00:02+00:00"

    def test_copy_is_independent_of_the_source(
        self, source_store: Path, tmp_path: Path
    ) -> None:
        """Writing the copy never reaches the source store."""
        dest = copy_live(source_store, tmp_path / "store")
        before = fingerprint(source_store)

        store = RelationalStore(dest)
        try:
            asyncio.run(store.append(_memory(99)))
        finally:
            store.close()

        assert fingerprint(source_store) == before
        assert _row_count(dest) == 4
        assert not store_write_detected(before, fingerprint(source_store))

    def test_copy_carries_uncheckpointed_wal_pages(
        self, source_store: Path, tmp_path: Path
    ) -> None:
        """The backup API folds WAL-only commits into the copy's database file."""
        store = RelationalStore(source_store)
        try:
            asyncio.run(store.append(_memory(3)))
            # The writer connection stays open: no checkpoint has run, so the
            # fourth row lives only in mem-core.db-wal.
            live = fingerprint(source_store)
            assert live.row_count == 3, "the database file alone is stale"
            assert live.wal_bytes > 0

            dest = copy_live(source_store, tmp_path / "store")
        finally:
            store.close()

        copied = fingerprint(dest)
        assert copied.row_count == 4
        assert copied.wal_bytes == 0
        assert _row_count(dest) == 4

    def test_plain_file_copy_would_lose_the_wal(
        self, source_store: Path, tmp_path: Path
    ) -> None:
        """A shutil copy of the same source is stale — the reason for the API."""
        store = RelationalStore(source_store)
        try:
            asyncio.run(store.append(_memory(3)))
            naive = tmp_path / "naive" / "mem-core.db"
            naive.parent.mkdir()
            shutil.copyfile(source_store, naive)
            assert _immutable_row_count(naive) == 3

            dest = copy_live(source_store, tmp_path / "store")
        finally:
            store.close()

        assert _row_count(dest) == 4

    def test_copy_replaces_a_stale_destination(
        self, source_store: Path, tmp_path: Path
    ) -> None:
        """A second copy overwrites the first, sidecars included."""
        dest_dir = tmp_path / "store"
        first = copy_live(source_store, dest_dir)
        stale = _memory(42)
        store = RelationalStore(first)
        try:
            asyncio.run(store.append(stale))
        finally:
            store.close()
        assert _row_count(first) == 4

        second = copy_live(source_store, dest_dir)

        assert second == first
        assert _row_count(second) == 3

    def test_copy_replaces_a_frozen_destination(
        self, source_store: Path, tmp_path: Path
    ) -> None:
        """A destination already at 0444 is replaced, not left stale."""
        dest_dir = tmp_path / "store"
        frozen = make_read_only(copy_live(source_store, dest_dir))

        again = copy_live(source_store, dest_dir)

        assert again == frozen
        assert _row_count(again) == 3
        # The replacement is a fresh file; the caller re-freezes it.
        assert (make_read_only(again).stat().st_mode & stat.S_IWUSR) == 0

    def test_copy_refuses_to_overwrite_the_source(self, source_store: Path) -> None:
        """A destination that resolves to the source raises instead of clobbering."""
        with pytest.raises(ValueError, match="onto itself"):
            copy_live(source_store, source_store.parent)

    def test_copy_requires_an_existing_source(self, tmp_path: Path) -> None:
        """A missing store raises rather than producing an empty sandbox."""
        with pytest.raises(FileNotFoundError, match="store not found"):
            copy_live(tmp_path / "absent.db", tmp_path / "store")

    def test_copy_brings_the_outbox_beside_the_store(
        self, source_store: Path, tmp_path: Path
    ) -> None:
        """The sync outbox beside the store is copied through the same API."""
        outbox = source_store.with_name(source_store.name + ".outbox.db")
        with sqlite3.connect(str(outbox)) as conn:
            conn.execute("CREATE TABLE marker (id TEXT PRIMARY KEY)")
            conn.execute("INSERT INTO marker (id) VALUES ('kept')")
            conn.commit()

        dest = copy_live(source_store, tmp_path / "store")

        dest_outbox = dest.with_name(dest.name + ".outbox.db")
        assert dest_outbox.is_file()
        with sqlite3.connect(str(dest_outbox)) as conn:
            assert conn.execute("SELECT id FROM marker").fetchone() == ("kept",)


# ---------------------------------------------------------------------------
# fingerprint
# ---------------------------------------------------------------------------


class TestFingerprint:
    """The fingerprint is cheap, deterministic and covers the WAL sidecar."""

    def test_is_deterministic(self, source_store: Path) -> None:
        """Two calls on an unchanged store return equal fingerprints."""
        first = fingerprint(source_store)
        second = fingerprint(source_store)

        assert first == second
        assert isinstance(first, Fingerprint)
        assert len(first.sha256) == 64
        assert first.wal_bytes == 0

    def test_reports_rows_and_newest_created_at(self, source_store: Path) -> None:
        """Row count and max(created_at) come from the memories table."""
        printed = fingerprint(source_store)

        assert printed.row_count == 3
        assert printed.max_created_at == "2026-12-30T00:00:02+00:00"
        assert printed.to_dict() == {
            "sha256": printed.sha256,
            "row_count": 3,
            "max_created_at": "2026-12-30T00:00:02+00:00",
            "wal_bytes": 0,
        }

    def test_empty_store_reports_zero_rows(self, tmp_path: Path) -> None:
        """A store with no memories table fingerprints as an empty store."""
        empty = tmp_path / "empty.db"
        with sqlite3.connect(str(empty)) as conn:
            conn.execute("CREATE TABLE unrelated (id INTEGER)")
            conn.commit()

        printed = fingerprint(empty)

        assert printed.row_count == 0
        assert printed.max_created_at is None

    def test_requires_an_existing_store(self, tmp_path: Path) -> None:
        """A missing store raises rather than fingerprinting nothing."""
        with pytest.raises(FileNotFoundError, match="store not found"):
            fingerprint(tmp_path / "absent.db")

    def test_reads_a_frozen_copy(self, source_store: Path, tmp_path: Path) -> None:
        """A 0444 copy fingerprints without a write or a WAL sidecar."""
        frozen = make_read_only(copy_live(source_store, tmp_path / "store"))

        printed = fingerprint(frozen)

        assert printed.row_count == 3
        assert printed.wal_bytes == 0
        assert not frozen.with_name(frozen.name + "-wal").exists()


# ---------------------------------------------------------------------------
# store_write_detected — the integrity guard
# ---------------------------------------------------------------------------


class TestStoreWriteDetected:
    """The guard is what fails a run that touched its sandbox store."""

    def test_unchanged_store_is_clean(self, source_store: Path) -> None:
        """Reading the store leaves the fingerprint untouched."""
        before = fingerprint(source_store)
        assert fingerprint(source_store).row_count == 3

        assert store_write_detected(before, fingerprint(source_store)) is False

    def test_detects_a_committed_write(self, source_store: Path) -> None:
        """Demonstrated write detection: one appended memory flips the guard."""
        before = fingerprint(source_store)

        store = RelationalStore(source_store)
        try:
            asyncio.run(store.append(_memory(7)))
        finally:
            store.close()

        after = fingerprint(source_store)
        assert after.row_count == 4
        assert store_write_detected(before, after) is True

    def test_detects_a_wal_only_write(self, source_store: Path) -> None:
        """A write that never reached the database file is still caught."""
        before = fingerprint(source_store)

        store = RelationalStore(source_store)
        try:
            asyncio.run(store.append(_memory(8)))
            after = fingerprint(source_store)
            assert after.sha256 == before.sha256, "write landed in the WAL only"
            assert after.wal_bytes > 0
            assert store_write_detected(before, after) is True
        finally:
            store.close()

    def test_fails_closed_without_a_fingerprint(self, source_store: Path) -> None:
        """A missing fingerprint is never treated as an unchanged store."""
        printed = fingerprint(source_store)

        assert store_write_detected(None, printed) is True
        assert store_write_detected(printed, None) is True
        assert store_write_detected(None, None) is True

    def test_accepts_a_mapped_fingerprint(self, source_store: Path) -> None:
        """A fingerprint read back from run.json guards like a fresh one."""
        printed = fingerprint(source_store)
        mapped = json.loads(json.dumps(printed.to_dict()))

        assert store_write_detected(mapped, printed) is False
        assert store_write_detected(mapped, printed.to_dict()) is False
        changed = dict(mapped)
        changed["row_count"] = 4
        assert store_write_detected(mapped, changed) is True


# ---------------------------------------------------------------------------
# make_read_only
# ---------------------------------------------------------------------------


class TestMakeReadOnly:
    """The copy is frozen at 0444 while its directory stays writable."""

    def test_sets_mode_0444(self, source_store: Path, tmp_path: Path) -> None:
        """The file mode is exactly 0444 and the directory is still writable."""
        copy = copy_live(source_store, tmp_path / "store")

        frozen = make_read_only(copy)

        assert frozen == copy
        assert stat.S_IMODE(frozen.stat().st_mode) == READ_ONLY_MODE
        assert stat.S_IMODE(frozen.parent.stat().st_mode) & stat.S_IWUSR
        with pytest.raises(PermissionError):
            frozen.open("ab")

    def test_requires_an_existing_file(self, tmp_path: Path) -> None:
        """Freezing a missing copy raises."""
        with pytest.raises(FileNotFoundError):
            make_read_only(tmp_path / "absent.db")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


class TestCli:
    """The CLI is the seam a later `eval run` driver shells out to."""

    def test_fingerprint_prints_json(
        self, source_store: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """``fingerprint <db>`` prints the fingerprint mapping."""
        assert main(["fingerprint", str(source_store)]) == 0

        printed = json.loads(capsys.readouterr().out)
        assert printed["db"] == str(source_store)
        assert printed["fingerprint"]["row_count"] == 3
        assert printed["fingerprint"]["max_created_at"] == "2026-12-30T00:00:02+00:00"

    def test_copy_prints_dest_and_fingerprint(
        self, source_store: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """``copy --source --dest`` prints the sandbox path and its fingerprint."""
        dest_dir = tmp_path / "store"

        assert (
            main(["copy", "--source", str(source_store), "--dest", str(dest_dir)]) == 0
        )

        printed = json.loads(capsys.readouterr().out)
        assert printed["dest"] == str(dest_dir / "mem-core.db")
        assert printed["fingerprint"]["row_count"] == 3

    def test_readonly_prints_the_frozen_mode(
        self, source_store: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """``readonly <db>`` freezes the copy and reports mode 0444."""
        copy = copy_live(source_store, tmp_path / "store")

        assert main(["readonly", str(copy)]) == 0

        printed = json.loads(capsys.readouterr().out)
        assert printed == {"db": str(copy), "mode": "0444"}
        assert stat.S_IMODE(copy.stat().st_mode) == READ_ONLY_MODE

    def test_store_error_exits_2(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A missing store is a store error, not a traceback."""
        assert main(["fingerprint", str(tmp_path / "absent.db")]) == 2

        captured = capsys.readouterr()
        assert "store not found" in captured.err
        assert captured.out == ""
