"""Tests for :mod:`tantu_core.exchange` — NDJSON format + port functions.

Gates verified here:

1. **Round-trip** — export→import into empty store preserves topics+memories+strands.
2. **Re-import zero dupes** — importing same data twice yields identical counts
   with ``memories_skipped`` counting duplicates.
3. **Cross-store merge** — import into store with different data merges cleanly.
4. **Byte-identical double export** — fixed exported_at produces stable output.
5. **Model mismatch** — header with fake preset values raises
   ``ExchangeModelMismatchError``; ``require_matching_model=False`` skips it.
6. **Vectors excluded by default / included with with_vectors**.
7. **Malformed NDJSON** → ``ExchangeFormatError``.
8. **Sorted ordering check** — lines are correctly sorted.
9. **sync stub** — raises ``NotImplementedError``.

Deterministic fixtures only (fake embeddings, never real model).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import tempfile
from pathlib import Path

import pytest

from tantu_core.adapters.exchange_file import ExchangeFile
from tantu_core.adapters.relational_store import RelationalStore
from tantu_core.exchange import (
    ExchangeError,
    ExchangeFormatError,
    ExchangeModelMismatchError,
    MemoryData,
    StrandData,
    TopicData,
    export,
    import_,
    sync,
)
from tantu_core.types import Memory

# ---------------------------------------------------------------------------
# Test fixture helpers
# ---------------------------------------------------------------------------


def _make_memory(
    memory_id: str,
    content: str,
    topic_id: str = "t1",
    project: str = "test-proj",
    embedding: list[float] | None = None,
    embedding_model_id: str = "mxbai-test",
) -> Memory:
    """Build a deterministic Memory record for tests."""
    return Memory(
        memory_id=memory_id,
        project=project,
        topic_id=topic_id,
        content=content,
        embedding=embedding or [0.1] * 10,
        idempotency_key=memory_id,
        embedding_model_id=embedding_model_id,
        importance=1.0,
        source_uri="file:///test",
        span="0-0",
    )


def _make_fixture_store() -> RelationalStore:
    """Create a fixture store with topics, memories, and strands.

    Returns:
        A RelationalStore with:
            - 2 topics (t1, t2)
            - 3 memories (mem-1, mem-2, mem-3)
            - 2 strands (mem-1→mem-2, mem-2→mem-3)
    """
    store = RelationalStore(":memory:")

    asyncio.run(store.upsert_topic("t1", "test-proj", "Test Topic One"))
    asyncio.run(store.upsert_topic("t2", "test-proj", "Test Topic Two"))

    mem1 = _make_memory("mem-1", "content one", topic_id="t1")
    mem2 = _make_memory("mem-2", "content two", topic_id="t1")
    mem3 = _make_memory("mem-3", "content three", topic_id="t2")
    asyncio.run(store.append(mem1))
    asyncio.run(store.append(mem2))
    asyncio.run(store.append(mem3))

    strand_id_a = hashlib.sha256(b"mem-1:mem-2:near").hexdigest()
    strand_id_b = hashlib.sha256(b"mem-2:mem-3:caused").hexdigest()
    asyncio.run(store.add_strand(strand_id_a, "mem-1", "mem-2", "near"))
    asyncio.run(store.add_strand(strand_id_b, "mem-2", "mem-3", "caused"))

    return store


# ---------------------------------------------------------------------------
# Round-trip test
# ---------------------------------------------------------------------------


class TestRoundTrip:
    """Export→import preserves all data."""

    def test_round_trip_preserves_all_data(self) -> None:
        """Export fixture store, import into empty store, verify counts."""
        src = _make_fixture_store()
        exported = export(src)

        dst = RelationalStore(":memory:")
        result = import_(exported, dst)

        assert result["topics"] == 2
        assert result["memories"] == 3
        assert result["memories_skipped"] == 0
        assert result["strands"] == 2

        dst_counts = dst.counts()
        assert dst_counts["topics"] == 2
        assert dst_counts["memories"] == 3
        assert dst_counts["strands"] == 2

        found = asyncio.run(dst.find_memory("mem-1"))
        assert found is not None
        assert found.content == "content one"
        assert found.topic_id == "t1"
        assert found.project == "test-proj"

    def test_round_trip_with_vectors(self) -> None:
        """Export with_vectors=True includes embedding in memory lines."""
        src = _make_fixture_store()
        exported = export(src, with_vectors=True)

        lines = exported.decode("utf-8").strip().split("\n")
        memory_lines = [
            json.loads(line)
            for line in lines
            if json.loads(line).get("type") == "memory"
        ]

        assert len(memory_lines) == 3
        for mem_line in memory_lines:
            assert "embedding" in mem_line
            assert isinstance(mem_line["embedding"], list)
            assert len(mem_line["embedding"]) == 10


class TestRoundTripWithoutVectors:
    """Vectors are excluded from export by default."""

    def test_default_excludes_vectors(self) -> None:
        """Export without_vectors (default) omits embedding from memory lines."""
        src = _make_fixture_store()
        exported = export(src)

        lines = exported.decode("utf-8").strip().split("\n")
        memory_lines = [
            json.loads(line)
            for line in lines
            if json.loads(line).get("type") == "memory"
        ]

        assert len(memory_lines) == 3
        for mem_line in memory_lines:
            assert "embedding" not in mem_line


# ---------------------------------------------------------------------------
# Re-import zero duplicates
# ---------------------------------------------------------------------------


class TestReImport:
    """Re-importing same data yields zero new memories."""

    def test_reimport_zero_new_memories(self) -> None:
        """Import same data twice — second import skips all memories."""
        src = _make_fixture_store()
        exported = export(src)

        dst = RelationalStore(":memory:")
        result1 = import_(exported, dst)
        assert result1["memories"] == 3
        assert result1["memories_skipped"] == 0

        result2 = import_(exported, dst)
        assert result2["memories"] == 0
        assert result2["memories_skipped"] == 3

        dst_counts = dst.counts()
        assert dst_counts["memories"] == 3

    def test_reimport_preserves_strands(self) -> None:
        """Re-import does not duplicate strands."""
        src = _make_fixture_store()
        exported = export(src)

        dst = RelationalStore(":memory:")
        import_(exported, dst)
        import_(exported, dst)

        strand_count = dst.counts()["strands"]
        assert strand_count == 2


# ---------------------------------------------------------------------------
# Cross-store merge
# ---------------------------------------------------------------------------


class TestCrossStoreMerge:
    """Import into store with different data merges cleanly."""

    def test_cross_store_merge_no_dupes(self) -> None:
        """Import into store with different memories merges without duplication."""
        src = _make_fixture_store()
        exported = export(src)

        dst = RelationalStore(":memory:")
        asyncio.run(dst.upsert_topic("t3", "other-proj", "Other Topic"))
        asyncio.run(
            dst.append(_make_memory("mem-other", "other content", topic_id="t3"))
        )

        result = import_(exported, dst)
        assert result["memories"] == 3
        assert result["memories_skipped"] == 0

        dst_counts = dst.counts()
        assert dst_counts["memories"] == 4

        found = asyncio.run(dst.find_memory("mem-other"))
        assert found is not None
        assert found.content == "other content"

    def test_cross_store_import_skips_overlap(self) -> None:
        """If destination already has the same memory, it is skipped."""
        src = _make_fixture_store()

        dst = RelationalStore(":memory:")
        asyncio.run(dst.upsert_topic("t1", "test-proj", "Test Topic One"))
        asyncio.run(dst.append(_make_memory("mem-1", "content one")))
        asyncio.run(dst.append(_make_memory("mem-x", "extra content")))

        exported = export(src)
        result = import_(exported, dst)

        assert result["memories"] == 2
        assert result["memories_skipped"] == 1


# ---------------------------------------------------------------------------
# Byte-identical double export
# ---------------------------------------------------------------------------


class TestStableExport:
    """Fixed exported_at produces byte-identical output."""

    def test_byte_identical_fixed_timestamp(self) -> None:
        """Two exports with same exported_at produce identical bytes."""
        src = _make_fixture_store()
        fixed_ts = "2024-01-01T00:00:00+00:00"

        export1 = export(src, exported_at=fixed_ts)
        export2 = export(src, exported_at=fixed_ts)

        assert export1 == export2

    def test_different_timestamps_differ_only_in_header(self) -> None:
        """Different exported_at values differ only in the timestamp field."""
        src = _make_fixture_store()

        export1 = export(src, exported_at="2024-01-01T00:00:00+00:00")
        export2 = export(src, exported_at="2024-02-01T00:00:00+00:00")

        assert export1 != export2

        lines1 = export1.decode("utf-8").strip().split("\n")
        lines2 = export2.decode("utf-8").strip().split("\n")

        assert json.loads(lines1[0])["exported_at"] == "2024-01-01T00:00:00+00:00"
        assert json.loads(lines2[0])["exported_at"] == "2024-02-01T00:00:00+00:00"

        assert lines1[1:] == lines2[1:]


# ---------------------------------------------------------------------------
# Model mismatch
# ---------------------------------------------------------------------------


class TestModelMismatch:
    """Model/dim mismatch flags re-embed requirement."""

    def test_mismatch_raises(self) -> None:
        """Header with fake preset values raises ExchangeModelMismatchError."""
        src = _make_fixture_store()
        exported = export(src)
        lines = exported.decode("utf-8").strip().split("\n")
        header = json.loads(lines[0])
        header["embedding"] = {
            "model_id": "fake-preset",
            "dim": 384,
            "window": 256,
        }
        lines[0] = json.dumps(header, separators=(",", ":"))
        mismatched = ("\n".join(lines) + "\n").encode("utf-8")

        dst = RelationalStore(":memory:")
        with pytest.raises(
            ExchangeModelMismatchError, match="Model/dim/window mismatch"
        ):
            import_(mismatched, dst)

    def test_no_raise_with_false_flag(self) -> None:
        """require_matching_model=False skips mismatch check."""
        src = _make_fixture_store()
        exported = export(src)
        lines = exported.decode("utf-8").strip().split("\n")
        header = json.loads(lines[0])
        header["embedding"] = {
            "model_id": "fake-preset",
            "dim": 384,
            "window": 256,
        }
        lines[0] = json.dumps(header, separators=(",", ":"))
        mismatched = ("\n".join(lines) + "\n").encode("utf-8")

        dst = RelationalStore(":memory:")
        result = import_(mismatched, dst, require_matching_model=False)
        assert result["memories"] == 3
        assert result["memories_skipped"] == 0

    def test_match_no_raise(self) -> None:
        """Matching model info does not raise."""
        src = _make_fixture_store()
        exported = export(src)

        dst = RelationalStore(":memory:")
        result = import_(exported, dst)
        assert result["memories"] == 3


class TestSettingsUnreadable:
    """Settings file unreadable → raise, never silent import."""

    def test_settings_oerror_raises_with_require_matching_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When get_settings raises OSError and require_matching_model=True,
        import raises ExchangeError (never silently skips validation)."""
        from tantu_core import config as _config

        src = _make_fixture_store()
        exported = export(src)

        # Monkey-patch get_settings to raise OSError.
        monkeypatch.setattr(
            _config,
            "get_settings",
            lambda: (_ for _ in ()).throw(OSError("settings file unreadable")),
        )

        dst = RelationalStore(":memory:")
        with pytest.raises(
            ExchangeError, match="cannot verify import model compatibility"
        ):
            import_(exported, dst, require_matching_model=True)

        # restore for other tests
        _config._settings = None

    def test_settings_oerror_skip_with_false_flag(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """require_matching_model=False skips validation even when
        settings unreadable."""
        from tantu_core import config as _config

        src = _make_fixture_store()
        exported = export(src)

        monkeypatch.setattr(
            _config,
            "get_settings",
            lambda: (_ for _ in ()).throw(OSError("settings file unreadable")),
        )

        dst = RelationalStore(":memory:")
        result = import_(exported, dst, require_matching_model=False)
        assert result["memories"] == 3

        _config._settings = None


# ---------------------------------------------------------------------------
# Malformed NDJSON
# ---------------------------------------------------------------------------


class TestMalformedInput:
    """Malformed NDJSON raises ExchangeFormatError."""

    def test_empty_data(self) -> None:
        """Empty data raises ExchangeFormatError."""
        with pytest.raises(ExchangeFormatError, match="Empty"):
            import_(b"", RelationalStore(":memory:"))

    def test_invalid_json_header(self) -> None:
        """Invalid JSON in header line raises ExchangeFormatError."""
        with pytest.raises(ExchangeFormatError):
            import_(b"not json at all", RelationalStore(":memory:"))

    def test_bad_format_version(self) -> None:
        """Unsupported format version raises ExchangeFormatError."""
        bad = json.dumps({"format": "tantu-export/99"})
        with pytest.raises(ExchangeFormatError, match="Unsupported format"):
            import_(bad.encode(), RelationalStore(":memory:"))

    def test_malformed_body_line(self) -> None:
        """Invalid JSON in body line raises ExchangeFormatError."""
        good_header = json.dumps(
            {"format": "tantu-export/1", "embedding": {}, "counts": {}}
        )
        bad_body = "not json"
        mixed = (good_header + "\n" + bad_body + "\n").encode()
        with pytest.raises(ExchangeFormatError):
            import_(mixed, RelationalStore(":memory:"), require_matching_model=False)


# ---------------------------------------------------------------------------
# Sorted ordering
# ---------------------------------------------------------------------------


class TestSortOrdering:
    """Lines are sorted correctly: (type, sort_key)."""

    def test_sorted_by_type_then_key(self) -> None:
        """Export lines are sorted by (type, identifier) for stability."""
        src = _make_fixture_store()
        exported = export(src)
        lines = exported.decode("utf-8").strip().split("\n")

        header = json.loads(lines[0])
        assert header["format"] == "tantu-export/1"

        record_lines = lines[1:]
        records = [json.loads(line) for line in record_lines]

        for rec in records:
            assert "type" in rec

        types = [r["type"] for r in records]
        expected_sorted = sorted(types)
        assert types == expected_sorted, f"Lines not sorted: {types}"

    def test_memory_sorted_by_key(self) -> None:
        """Memory lines sorted by key field."""
        src = _make_fixture_store()
        exported = export(src)
        lines = exported.decode("utf-8").strip().split("\n")
        memory_lines = [
            json.loads(line)
            for line in lines
            if json.loads(line).get("type") == "memory"
        ]
        keys = [m["key"] for m in memory_lines]
        assert keys == sorted(keys)


# ---------------------------------------------------------------------------
# sync stub
# ---------------------------------------------------------------------------


class TestSyncStub:
    """sync() raises NotImplementedError."""

    def test_sync_raises_not_implemented(self) -> None:
        """sync() always raises NotImplementedError."""
        with pytest.raises(NotImplementedError, match="Phase 2"):
            sync(RelationalStore(":memory:"))


# ---------------------------------------------------------------------------
# Format dataclasses
# ---------------------------------------------------------------------------


class TestDataclasses:
    """Format dataclasses work correctly."""

    def test_topic_data(self) -> None:
        """TopicData serializes correctly."""
        import dataclasses

        td = TopicData(
            topic_id="t1",
            name="Test",
            project="proj",
            category="cat",
            subcategory="sub",
        )
        d = {
            "topic_id": "t1",
            "name": "Test",
            "project": "proj",
            "category": "cat",
            "subcategory": "sub",
        }
        assert dataclasses.asdict(td) == d

    def test_topic_data_none_fields(self) -> None:
        """TopicData handles None category/subcategory."""
        import dataclasses

        td = TopicData(
            topic_id="t1", name="Test", project="", category=None, subcategory=None
        )
        d = dataclasses.asdict(td)
        assert d["category"] is None
        assert d["subcategory"] is None

    def test_strand_data_id(self) -> None:
        """StrandData produces deterministic strand_id."""
        s1 = StrandData(from_="a", to="b", strand_type="near")
        s2 = StrandData(from_="a", to="b", strand_type="near")
        s3 = StrandData(from_="a", to="c", strand_type="near")
        assert s1.strand_id == s2.strand_id
        assert s1.strand_id != s3.strand_id

    def test_strand_data_to_dict(self) -> None:
        """StrandData.to_dict uses 'from' not 'from_'."""
        s = StrandData(from_="a", to="b", strand_type="near")
        d = s.to_dict()
        assert "from" in d
        assert "from_" not in d
        assert d["from"] == "a"
        assert d["to"] == "b"
        assert d["strand_type"] == "near"

    def test_memory_data_key_field(self) -> None:
        """MemoryData uses 'key' field for the content hash."""
        import dataclasses

        md = MemoryData(
            key="abc123",
            content="test",
            provenance={
                "source_uri": None,
                "span": None,
                "observed_at": None,
            },
            valid_from="2024-01-01",
            valid_to=None,
            topic="t1",
            importance=1.0,
            project="proj",
        )
        d = dataclasses.asdict(md)
        assert "key" in d
        assert d["key"] == "abc123"
        assert "memory_id" not in d


# ---------------------------------------------------------------------------
# ExchangeFile adapter
# ---------------------------------------------------------------------------


class TestExchangeFileAdapter:
    """File-based exchange adapter works end-to-end."""

    def test_export_import_via_file(self) -> None:
        """Export to file, import from file preserves all data."""
        src = _make_fixture_store()

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "export.ndjson"

            adapter = ExchangeFile(src)
            adapter.export(output_path=path)

            dst = RelationalStore(":memory:")
            adapter_dst = ExchangeFile(dst)
            result = adapter_dst.import_(input_path=path)

            assert result["topics"] == 2
            assert result["memories"] == 3
            assert result["strands"] == 2

    def test_export_returns_bytes_without_path(self) -> None:
        """Export without output_path returns bytes."""
        src = _make_fixture_store()
        adapter = ExchangeFile(src)
        result = adapter.export()
        assert isinstance(result, bytes)
        assert b"tantu-export/1" in result

    def test_import_from_bytes_returns_dict(self) -> None:
        """Core import returns dict with counts."""
        src = _make_fixture_store()
        exported = export(src)
        dst = RelationalStore(":memory:")
        result = import_(exported, dst)
        assert isinstance(result, dict)
        assert set(result.keys()) == {
            "topics",
            "memories",
            "memories_skipped",
            "strands",
        }
