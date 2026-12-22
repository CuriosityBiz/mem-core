"""Tests for mem_core.sync.cluster — the cluster file-system layer.

Segment 3.7 verify gate: bootstrap of ``cluster.json`` and
``.gitattributes`` (idempotent, skip-if-identical, unknown manifest
layout versions refused), the checkout scan (header recognition, never
by name; id → path index; malformed files reported and skipped), plan
application (write, replace, remove over memory files and occurrence
shards) with atomic replace, the namespace jail (absolute paths,
``..`` traversal, symlinks and anything outside the wings or
``occurrences/`` are refused before any write), the byte-identical-tree
hypothesis property, and the skip-rewrite rule (files that already hold
the planned bytes are not rewritten).
"""

import hashlib
import logging
import os
import sys
import tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mem_core.sync import codec, layout
from mem_core.sync.cluster import (
    GITATTRIBUTES_BYTES,
    MANIFEST_NAME,
    ClusterAction,
    ClusterFiles,
    MemoryFileChange,
    OccurrenceShardChange,
)
from mem_core.sync.errors import (
    ClusterError,
    ClusterFormatError,
    ClusterLayoutVersionError,
)

_surrogates_free = st.characters(exclude_categories=("Cs",))
_text = st.text(alphabet=_surrogates_free)
"""Text without lone surrogates — the codec's input contract."""


def _sha256_hex(text: str) -> str:
    """The id rule, pinned independently of the implementation."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_HEX_ID = _sha256_hex("a note")
"""A valid memory id: 64 lowercase hex characters (the sha256 id rule)."""


def _valid_record(content: str = "a note") -> dict:
    """A complete exchange memory record whose key satisfies the id rule."""
    return {
        "type": "memory",
        "key": _sha256_hex(content),
        "content": content,
        "provenance": {
            "source_uri": "notes.md",
            "span": None,
            "observed_at": "2026-12-18T00:00:00+00:00",
        },
        "event_from": None,
        "event_to": None,
        "expired_at": None,
        "topic": "claude",
        "importance": 1.0,
        "project": "memcore",
    }


@st.composite
def memory_records(draw: st.DrawFn) -> dict:
    """Exchange memory records with random content and provenance."""
    content = draw(_text)
    return {
        "type": "memory",
        "key": _sha256_hex(content),
        "content": content,
        "provenance": {
            "source_uri": draw(st.one_of(st.none(), _text)),
            "span": draw(st.one_of(st.none(), _text)),
            "observed_at": draw(st.one_of(st.none(), _text)),
        },
        "event_from": draw(st.one_of(st.none(), _text)),
        "event_to": draw(st.one_of(st.none(), _text)),
        "expired_at": draw(st.one_of(st.none(), _text)),
        "topic": draw(st.one_of(_text.filter(bool), st.just("claude"))),
        "importance": draw(st.floats(allow_nan=False, allow_infinity=False)),
        "project": draw(st.one_of(_text.filter(bool), st.just("memcore"))),
    }


def _canonical_path(record: dict, category: str | None = None) -> str:
    """The cluster path :func:`layout.memory_path` gives a record."""
    return layout.memory_path(
        project=record["project"],
        category=category,
        subcategory=None,
        topic=record["topic"],
        text=record["content"],
        memory_id=record["key"],
    )


def _tree_snapshot(root: Path) -> dict[str, bytes]:
    """Every file under ``root`` as path → bytes, for tree comparison."""
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _mtime_ns(root: Path, rel: str) -> int:
    return (root / rel).stat().st_mtime_ns


class TestBootstrap:
    """cluster.json and .gitattributes are written once and validated."""

    def test_writes_manifest_and_gitattributes(self, tmp_path: Path) -> None:
        files = ClusterFiles(tmp_path)
        files.bootstrap()
        assert (tmp_path / MANIFEST_NAME).read_bytes() == codec.encode_manifest()
        attributes = (tmp_path / ".gitattributes").read_bytes()
        assert attributes == GITATTRIBUTES_BYTES
        assert b"*.md -text\n" in attributes
        assert attributes.endswith(b"\n")

    def test_is_idempotent_and_preserves_mtimes(self, tmp_path: Path) -> None:
        files = ClusterFiles(tmp_path)
        files.bootstrap()
        before = {
            name: ((tmp_path / name).read_bytes(), (tmp_path / name).stat().st_mtime_ns)
            for name in (MANIFEST_NAME, ".gitattributes")
        }
        files.bootstrap()
        after = {
            name: ((tmp_path / name).read_bytes(), (tmp_path / name).stat().st_mtime_ns)
            for name in (MANIFEST_NAME, ".gitattributes")
        }
        assert before == after

    def test_unknown_manifest_layout_version_is_refused(self, tmp_path: Path) -> None:
        foreign = b'{"format": "mem-core-cluster/1", "layout_version": 99}\n'
        (tmp_path / MANIFEST_NAME).write_bytes(foreign)
        with pytest.raises(ClusterLayoutVersionError):
            ClusterFiles(tmp_path).bootstrap()
        assert (tmp_path / MANIFEST_NAME).read_bytes() == foreign
        assert not (tmp_path / ".gitattributes").exists()

    def test_foreign_manifest_is_refused(self, tmp_path: Path) -> None:
        (tmp_path / MANIFEST_NAME).write_bytes(
            b'{"format": "other/1", "layout_version": 1}\n'
        )
        with pytest.raises(ClusterFormatError):
            ClusterFiles(tmp_path).bootstrap()

    def test_missing_checkout_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ClusterError):
            ClusterFiles(tmp_path / "nope").bootstrap()


class TestScan:
    """The checkout scan indexes memories by header, never by name."""

    def test_indexes_memory_files_and_ignores_others(self, tmp_path: Path) -> None:
        record = _valid_record()
        rel = _canonical_path(record)
        target = tmp_path / rel
        target.parent.mkdir(parents=True)
        data = codec.encode_memory_file(record)
        target.write_bytes(data)
        (tmp_path / "README.md").write_bytes(b"# Team readme\n")
        notes = tmp_path / "notes"
        notes.mkdir()
        (notes / "welcome.md").write_bytes(b"hello\n")
        index = ClusterFiles(tmp_path).scan()
        assert index.by_id == {record["key"]: rel}
        assert index.skipped == ()

    def test_hand_edited_file_is_reported_and_skipped(self, tmp_path: Path) -> None:
        data = codec.encode_memory_file(_valid_record())
        (tmp_path / "wing").mkdir()
        (tmp_path / "wing" / "hand-edited.md").write_bytes(
            data.replace(b"a note", b"tampered text")
        )
        index = ClusterFiles(tmp_path).scan()
        assert index.by_id == {}
        assert index.skipped == ("wing/hand-edited.md",)

    def test_git_directory_is_pruned(self, tmp_path: Path) -> None:
        data = codec.encode_memory_file(_valid_record())
        git_dir = tmp_path / ".git"
        git_dir.mkdir()
        (git_dir / "hidden.md").write_bytes(data)
        index = ClusterFiles(tmp_path).scan()
        assert index.by_id == {}

    def test_unreadable_file_is_reported_and_skipped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "wing").mkdir()
        (tmp_path / "wing" / "file.md").write_bytes(
            codec.encode_memory_file(_valid_record())
        )
        real_read_bytes = Path.read_bytes

        def failing(self: Path) -> bytes:
            if self.name == "file.md":
                raise PermissionError("denied")
            return real_read_bytes(self)

        monkeypatch.setattr(Path, "read_bytes", failing)
        index = ClusterFiles(tmp_path).scan()
        assert index.by_id == {}
        assert index.skipped == ("wing/file.md",)

    def test_duplicate_ids_keep_the_latter_path(self, tmp_path: Path) -> None:
        data = codec.encode_memory_file(_valid_record())
        first = tmp_path / "aaa"
        second = tmp_path / "bbb"
        for directory in (first, second):
            directory.mkdir()
            (directory / "file.md").write_bytes(data)
        index = ClusterFiles(tmp_path).scan()
        assert index.by_id == {_sha256_hex("a note"): "bbb/file.md"}

    def test_logs_never_carry_content(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        secret = "SECRET-CONTENT-MUST-NOT-APPEAR-IN-LOGS"
        (tmp_path / "wing").mkdir()
        (tmp_path / "wing" / "tampered.md").write_bytes(
            codec.encode_memory_file(_valid_record()).replace(
                b"a note", secret.encode()
            )
        )
        with caplog.at_level(logging.INFO):
            ClusterFiles(tmp_path).scan()
        assert caplog.records, "expected a warning for the malformed file"
        assert secret not in caplog.text


class TestApplyPlan:
    """Write, replace and remove with atomic replace and skip-rewrite."""

    def test_write_creates_the_file(self, tmp_path: Path) -> None:
        record = _valid_record()
        rel = _canonical_path(record)
        files = ClusterFiles(tmp_path)
        result = files.apply_plan([MemoryFileChange(ClusterAction.WRITE, rel, record)])
        assert result.written == (rel,)
        assert result.skipped == ()
        assert (tmp_path / rel).read_bytes() == codec.encode_memory_file(record)

    def test_files_holding_the_planned_bytes_are_not_rewritten(
        self, tmp_path: Path
    ) -> None:
        record = _valid_record()
        rel = _canonical_path(record)
        files = ClusterFiles(tmp_path)
        plan = [MemoryFileChange(ClusterAction.WRITE, rel, record)]
        files.apply_plan(plan)
        before = _mtime_ns(tmp_path, rel)
        result = files.apply_plan(plan)
        assert result.written == ()
        assert result.skipped == (rel,)
        assert _mtime_ns(tmp_path, rel) == before

    def test_replace_overwrites_with_new_bytes(self, tmp_path: Path) -> None:
        old = _valid_record("old text")
        rel = _canonical_path(old)
        files = ClusterFiles(tmp_path)
        files.apply_plan([MemoryFileChange(ClusterAction.WRITE, rel, old)])
        new = _valid_record("new text")
        result = files.apply_plan([MemoryFileChange(ClusterAction.REPLACE, rel, new)])
        assert result.written == (rel,)
        assert (tmp_path / rel).read_bytes() == codec.encode_memory_file(new)

    def test_remove_deletes_and_is_idempotent(self, tmp_path: Path) -> None:
        record = _valid_record()
        rel = _canonical_path(record)
        files = ClusterFiles(tmp_path)
        files.apply_plan([MemoryFileChange(ClusterAction.WRITE, rel, record)])
        remove = [MemoryFileChange(ClusterAction.REMOVE, rel)]
        result = files.apply_plan(remove)
        assert result.removed == (rel,)
        assert not (tmp_path / rel).exists()
        result = files.apply_plan(remove)
        assert result.removed == ()
        assert result.skipped == (rel,)

    def test_occurrence_shard_assembly(self, tmp_path: Path) -> None:
        lines = [
            codec.encode_occurrence_line(_HEX_ID, "memcore", "notes.md", None),
            codec.encode_occurrence_line(
                _HEX_ID, "memcore", None, "2026-12-18T00:00:00+00:00"
            ),
        ]
        files = ClusterFiles(tmp_path)
        result = files.apply_plan(
            [OccurrenceShardChange(ClusterAction.WRITE, "alice", _HEX_ID, tuple(lines))]
        )
        rel = f"occurrences/alice/{_HEX_ID[:2]}.jsonl"
        assert result.written == (rel,)
        planned = ("\n".join(lines) + "\n").encode("utf-8")
        assert (tmp_path / rel).read_bytes() == planned
        assert rel == f"occurrences/alice/{codec.occurrence_shard_name(_HEX_ID)}"

    def test_occurrence_remove(self, tmp_path: Path) -> None:
        line = codec.encode_occurrence_line(_HEX_ID, "memcore", None, None)
        files = ClusterFiles(tmp_path)
        files.apply_plan(
            [OccurrenceShardChange(ClusterAction.WRITE, "alice", _HEX_ID, (line,))]
        )
        result = files.apply_plan(
            [OccurrenceShardChange(ClusterAction.REMOVE, "alice", _HEX_ID)]
        )
        assert result.removed == (f"occurrences/alice/{_HEX_ID[:2]}.jsonl",)
        assert not (tmp_path / "occurrences").exists() or not any(
            (tmp_path / "occurrences" / "alice").iterdir()
        )

    def test_missing_record_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ClusterFormatError):
            ClusterFiles(tmp_path).apply_plan(
                [
                    MemoryFileChange(
                        ClusterAction.WRITE, _canonical_path(_valid_record()), None
                    )
                ]
            )

    def test_empty_occurrence_lines_are_refused(self, tmp_path: Path) -> None:
        # A valid id and observer, so the empty-lines rule is what fires.
        with pytest.raises(ClusterFormatError):
            ClusterFiles(tmp_path).apply_plan(
                [OccurrenceShardChange(ClusterAction.WRITE, "alice", _HEX_ID, ())]
            )

    @pytest.mark.parametrize(
        "bad_id",
        [
            "",
            "3fabc",
            "0" * 63,
            "0" * 65,
            "AB" * 32,
            "g" * 64,
            "0" * 63 + "g",
        ],
    )
    def test_bad_memory_id_is_refused(self, tmp_path: Path, bad_id: str) -> None:
        line = codec.encode_occurrence_line(_HEX_ID, "memcore", None, None)
        with pytest.raises(ClusterFormatError):
            ClusterFiles(tmp_path).apply_plan(
                [OccurrenceShardChange(ClusterAction.WRITE, "alice", bad_id, (line,))]
            )
        assert _tree_snapshot(tmp_path) == {}

    @pytest.mark.parametrize(
        "bad_path",
        [
            "/wing/hall/room/drawer/file.md",
            "../wing/hall/room/drawer/file.md",
            "wing/hall/room/drawer/../../../escape.md",
            "wing/hall/room/drawer/./file.md",
            "wing//hall/room/drawer/file.md",
            "wing\\hall\\room\\drawer\\file.md",
            "C:/wing/hall/room/drawer/file.md",
            "README.md",
            "notes/team.md",
            "judgments/abc.json",
            "tombstones/abc.json",
            "wing/hall/room/drawer/file.txt",
            "wing/hall/room/drawer",
        ],
    )
    def test_paths_outside_the_namespace_are_refused(
        self, tmp_path: Path, bad_path: str
    ) -> None:
        record = _valid_record()
        good = _canonical_path(record)
        files = ClusterFiles(tmp_path)
        with pytest.raises(ClusterError):
            files.apply_plan(
                [
                    MemoryFileChange(ClusterAction.WRITE, good, record),
                    MemoryFileChange(ClusterAction.WRITE, bad_path, record),
                ]
            )
        assert _tree_snapshot(tmp_path) == {}

    @pytest.mark.parametrize(
        "observer",
        [
            "",
            "..",
            ".",
            "alice/bob",
            "alice\\bob",
            "a:b",
            "Alice",
            "a b",
            "alice.",
            "alice-",
            "alice--bob",
            "con",
            "a" * 61,
        ],
    )
    def test_bad_observer_is_refused(self, tmp_path: Path, observer: str) -> None:
        # A valid id, so the observer rule is what fires.
        line = codec.encode_occurrence_line(_HEX_ID, "memcore", None, None)
        with pytest.raises(ClusterError):
            ClusterFiles(tmp_path).apply_plan(
                [OccurrenceShardChange(ClusterAction.WRITE, observer, _HEX_ID, (line,))]
            )
        assert _tree_snapshot(tmp_path) == {}

    @pytest.mark.skipif(
        sys.platform == "win32", reason="symlinks need privileges on Windows"
    )
    def test_symlink_escape_is_refused(self, tmp_path: Path) -> None:
        outside = tmp_path.parent / "outside-checkout"
        outside.mkdir(exist_ok=True)
        checkout = tmp_path / "checkout"
        checkout.mkdir()
        (checkout / "link").symlink_to(outside, target_is_directory=True)
        record = _valid_record()
        with pytest.raises(ClusterError):
            ClusterFiles(checkout).apply_plan(
                [
                    MemoryFileChange(
                        ClusterAction.WRITE, "link/hall/room/drawer/file.md", record
                    )
                ]
            )
        assert _tree_snapshot(outside) == {}

    def test_unknown_change_kind_is_refused(self, tmp_path: Path) -> None:
        # The plan is untrusted input (invariant 7): anything that is not
        # a known change kind is refused before any write.
        with pytest.raises(ClusterFormatError):
            ClusterFiles(tmp_path).apply_plan([object()])  # type: ignore[list-item]
        assert _tree_snapshot(tmp_path) == {}

    def test_failed_replace_leaves_nothing_behind(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        record = _valid_record()
        rel = _canonical_path(record)

        def boom(src: str, dst: str) -> None:
            raise OSError("replace failed")

        monkeypatch.setattr(os, "replace", boom)
        with pytest.raises(OSError):
            ClusterFiles(tmp_path).apply_plan(
                [MemoryFileChange(ClusterAction.WRITE, rel, record)]
            )
        assert not (tmp_path / rel).exists()
        assert list(tmp_path.rglob(".cluster-tmp-*")) == []

    def test_atomic_replace_leaves_no_temp_files(self, tmp_path: Path) -> None:
        record = _valid_record()
        rel = _canonical_path(record)
        ClusterFiles(tmp_path).apply_plan(
            [MemoryFileChange(ClusterAction.WRITE, rel, record)]
        )
        leftovers = [p.name for p in tmp_path.rglob(".cluster-tmp-*")]
        assert leftovers == []

    def test_scan_never_indexes_temp_leftovers(self, tmp_path: Path) -> None:
        # A crash leftover in a drawer holds valid memory bytes, but it
        # never carries a .md name, so the index build skips it.
        record = _valid_record()
        drawer = _canonical_path(record).rsplit("/", 1)[0]
        target = tmp_path / drawer
        target.mkdir(parents=True)
        (target / ".cluster-tmp-abcdef").write_bytes(codec.encode_memory_file(record))
        index = ClusterFiles(tmp_path).scan()
        assert index.by_id == {}
        assert index.skipped == ()

    def test_apply_sweeps_temp_leftovers(self, tmp_path: Path) -> None:
        record = _valid_record()
        rel = _canonical_path(record)
        drawer = rel.rsplit("/", 1)[0]
        target = tmp_path / drawer
        target.mkdir(parents=True)
        leftover = target / ".cluster-tmp-abcdef"
        leftover.write_bytes(codec.encode_memory_file(_valid_record("stale")))
        result = ClusterFiles(tmp_path).apply_plan(
            [MemoryFileChange(ClusterAction.WRITE, rel, record)]
        )
        assert not leftover.exists()
        assert result.swept == (f"{drawer}/.cluster-tmp-abcdef",)
        assert result.written == (rel,)
        assert leftover.name not in result.skipped
        assert leftover.name not in result.removed
        assert list(tmp_path.rglob(".cluster-tmp-*")) == []

    def test_sweep_failure_is_not_fatal(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # An unsweepable leftover is logged and left alone; the plan
        # still applies.
        record = _valid_record()
        rel = _canonical_path(record)
        drawer = rel.rsplit("/", 1)[0]
        target = tmp_path / drawer
        target.mkdir(parents=True)
        leftover = target / ".cluster-tmp-abcdef"
        leftover.write_bytes(b"stale")
        real_unlink = Path.unlink

        def failing_unlink(self: Path, *args: object, **kwargs: object) -> None:
            if self.name.startswith(".cluster-tmp-"):
                raise PermissionError("denied")
            real_unlink(self, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(Path, "unlink", failing_unlink)
        result = ClusterFiles(tmp_path).apply_plan(
            [MemoryFileChange(ClusterAction.WRITE, rel, record)]
        )
        assert result.swept == ()
        assert result.written == (rel,)
        assert leftover.exists()


class TestDeterminism:
    """The same plan on the same starting tree gives a byte-identical tree."""

    @given(records=st.lists(memory_records(), min_size=1, max_size=4))
    @settings(max_examples=100)
    def test_same_plan_same_starting_tree(self, records: list[dict]) -> None:
        # One change per cluster path: the plan builder (3.8) never writes
        # two different records to one path, and the skip-rewrite claim
        # below only holds for such a plan.
        by_path: dict[str, dict] = {}
        for record in records:
            by_path[_canonical_path(record)] = record
        plan = tuple(
            MemoryFileChange(ClusterAction.WRITE, path, record)
            for path, record in by_path.items()
        )
        with (
            tempfile.TemporaryDirectory() as first,
            tempfile.TemporaryDirectory() as second,
        ):
            first_root, second_root = Path(first), Path(second)
            for root in (first_root, second_root):
                ClusterFiles(root).bootstrap()
            result_one = ClusterFiles(first_root).apply_plan(plan)
            result_two = ClusterFiles(second_root).apply_plan(plan)
            assert _tree_snapshot(first_root) == _tree_snapshot(second_root)
            assert result_one == result_two
            # Re-applying the same plan to the same tree: every change is
            # a skip, and the tree is byte-identical afterwards.
            before = _tree_snapshot(first_root)
            again = ClusterFiles(first_root).apply_plan(plan)
            assert again.written == ()
            assert again.removed == ()
            assert _tree_snapshot(first_root) == before

    @given(records=st.lists(memory_records(), min_size=1, max_size=3))
    @settings(max_examples=100)
    def test_occurrence_shards_are_deterministic(self, records: list[dict]) -> None:
        # One shard per shard path: the plan builder (3.8) never writes
        # two different records to one shard, and dedupe keeps the plan
        # conflict-free.
        by_shard: dict[str, dict] = {}
        for record in records:
            by_shard[record["key"][:2]] = record
        changes = tuple(
            OccurrenceShardChange(
                ClusterAction.WRITE,
                "alice",
                record["key"],
                (
                    codec.encode_occurrence_line(
                        record["key"], record["project"], None, None
                    ),
                    codec.encode_occurrence_line(
                        record["key"], record["project"], "notes.md", None
                    ),
                ),
            )
            for record in by_shard.values()
        )
        with (
            tempfile.TemporaryDirectory() as first,
            tempfile.TemporaryDirectory() as second,
        ):
            first_root, second_root = Path(first), Path(second)
            ClusterFiles(first_root).apply_plan(changes)
            ClusterFiles(second_root).apply_plan(changes)
            assert _tree_snapshot(first_root) == _tree_snapshot(second_root)
