"""Tests for :mod:`mem_core.exchange` — NDJSON format + port functions.

Gates verified here:

1. **Round-trip** — export→import into empty store preserves topics+memories+strands.
2. **Re-import zero dupes** — importing same data twice yields identical counts
   with ``memories_skipped`` counting duplicates.
3. **Cross-store merge** — import into store with different data merges cleanly.
4. **Byte-identical double export** — fixed exported_at produces stable output.
5. **Model mismatch** — header with fake preset values raises
   ``ExchangeModelMismatchError``; ``require_matching_model=False`` skips it.
6. **Vectors never exported** — single-copy embeddings: export carries no
   vectors and ``with_vectors=True`` is a typed refusal (ExchangeError).
7. **Malformed NDJSON** → ``ExchangeFormatError``.
8. **Sorted ordering check** — lines are correctly sorted.
9. **sync stub** — raises ``NotImplementedError``.
10. **Header derives from store** — a re-embedded store's export header
    reports the STORE's model/dim; empty store falls back to config;
    mixed-model stores refuse to export.
11. **Key validation** — crafted file with a key ≠ sha256(content) is
    rejected before any store mutation (no duplicate planting).
12. **Vector leg blind** — import result carries ``vector_leg_blind: 1``.
13. **Running-loop guard** — export/import from a live event loop raise
    ``ExchangeLoopError``.
14. **Strand weight round-trips** — non-default weight survives
    export→import; old files without ``weight`` import at 1.0.
15. **Memory category/sub-category** — optional record fields (plan v3
    row 3) round-trip through export→import; files without them import
    with ``None``; category-free fixtures export the legacy bytes.

Deterministic fixtures only (fake embeddings, never real model).
Fixture memories use the ACTIVE CONFIG PRESET's model_id/dim so that
store-derived export headers match the config preset and the default
``require_matching_model=True`` import path stays exercisable.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

import pytest

from mem_core import config as _config
from mem_core.exchange import (
    ExchangeError,
    ExchangeFormatError,
    ExchangeLoopError,
    ExchangeModelMismatchError,
    MemoryData,
    StrandData,
    TopicData,
    build_memory_record,
    build_occurrence_record,
    build_strand_record,
    build_topic_record,
    export,
    import_,
    sync,
)
from mem_core.storage.exchange_file import ExchangeFile
from mem_core.storage.relational_store import RelationalStore
from mem_core.types import Memory

# Fixture memories use the ACTIVE CONFIG PRESET's model_id/dim so that
# store-derived export headers match the config preset and the default
# ``require_matching_model=True`` import path stays exercisable.
_PRESET = _config.get_settings().active

# ---------------------------------------------------------------------------
# Test fixture helpers
# ---------------------------------------------------------------------------


def _content_hash(content: str) -> str:
    """sha256(content) — same recipe as ``Storer._content_hash``.

    Fixture memories carry content-derived ids (the Storer invariant:
    memory_id IS the digest), so imports pass the key validation.
    """
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _make_memory(
    content: str,
    *,
    memory_id: str | None = None,
    topic_id: str = "t1",
    project: str = "test-proj",
    embedding: list[float] | None = None,
    embedding_model_id: str | None = None,
    category: str | None = None,
    subcategory: str | None = None,
) -> Memory:
    """Build a deterministic Memory record for tests.

    ``memory_id`` defaults to ``sha256(content)`` (content-derived-id
    invariant); ``embedding`` defaults to ``[0.1] * preset.dim`` and
    ``embedding_model_id`` to the preset's model_id so that store-derived
    export headers match the config preset the import check compares
    against.
    """
    mid = memory_id if memory_id is not None else _content_hash(content)
    return Memory(
        memory_id=mid,
        project=project,
        topic_id=topic_id,
        content=content,
        embedding=embedding if embedding is not None else [0.1] * _PRESET.dim,
        idempotency_key=mid,
        embedding_model_id=(
            embedding_model_id if embedding_model_id is not None else _PRESET.model_id
        ),
        importance=1.0,
        source_uri="file:///test",
        span="0-0",
        category=category,
        subcategory=subcategory,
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

    mem1 = _make_memory("content one", topic_id="t1")
    mem2 = _make_memory("content two", topic_id="t1")
    mem3 = _make_memory("content three", topic_id="t2")
    asyncio.run(store.append(mem1))
    asyncio.run(store.append(mem2))
    asyncio.run(store.append(mem3))

    h1, h2, h3 = mem1.memory_id, mem2.memory_id, mem3.memory_id
    strand_id_a = hashlib.sha256(f"{h1}:{h2}:near".encode()).hexdigest()
    strand_id_b = hashlib.sha256(f"{h2}:{h3}:caused".encode()).hexdigest()
    asyncio.run(store.add_strand(strand_id_a, h1, h2, "near"))
    asyncio.run(store.add_strand(strand_id_b, h2, h3, "caused"))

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

        found = asyncio.run(dst.find_memory(_content_hash("content one")))
        assert found is not None
        assert found.content == "content one"
        assert found.topic_id == "t1"
        assert found.project == "test-proj"

    def test_round_trip_with_vectors_refused_single_copy(self) -> None:
        """with_vectors=True is a typed refusal; plain round-trip keeps content.

        Single-copy embeddings (plan §10, L5b): the store carries no
        vectors any more — they live only in the Lance table.  Exporting
        a file that claims vectors it cannot supply would misdescribe the
        store, so ``with_vectors=True`` raises ExchangeError.  A plain
        round-trip still preserves every memory's content.
        """
        src = _make_fixture_store()

        with pytest.raises(ExchangeError, match="single-copy"):
            export(src, with_vectors=True)

        exported = export(src)
        dst = RelationalStore(":memory:")
        import_(exported, dst, require_matching_model=False)
        lines = exported.decode("utf-8").strip().split("\n")
        memory_lines = [
            json.loads(line)
            for line in lines
            if json.loads(line).get("type") == "memory"
        ]
        assert len(memory_lines) == 3
        for mem_line in memory_lines:
            assert "embedding" not in mem_line
        # Content survives the round-trip (the store leg, not the vector leg).
        for mem_line in memory_lines:
            found = asyncio.run(dst.find_memory(mem_line["key"]))
            assert found is not None
            assert found.content == mem_line["content"]
            assert found.embedding is None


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
        asyncio.run(dst.append(_make_memory("other content", topic_id="t3")))

        result = import_(exported, dst)
        assert result["memories"] == 3
        assert result["memories_skipped"] == 0

        dst_counts = dst.counts()
        assert dst_counts["memories"] == 4

        found = asyncio.run(dst.find_memory(_content_hash("other content")))
        assert found is not None
        assert found.content == "other content"

    def test_cross_store_import_skips_overlap(self) -> None:
        """If destination already has the same memory, it is skipped."""
        src = _make_fixture_store()

        dst = RelationalStore(":memory:")
        asyncio.run(dst.upsert_topic("t1", "test-proj", "Test Topic One"))
        asyncio.run(dst.append(_make_memory("content one")))
        asyncio.run(dst.append(_make_memory("extra content")))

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
# Header derives from store (config only as empty-store fallback)
# ---------------------------------------------------------------------------


class TestHeaderDerivesFromStore:
    """Export header model/dim describe the STORE, not the config preset."""

    def test_reembedded_store_header_reports_store_model(self) -> None:
        """A store re-embedded to fake/384 exports a header claiming fake/384.

        The model_id comes from the store's uniform ``embedding_model_id``.
        The dim comes from the active preset — single-copy embeddings
        (plan §10, L5b) mean the store carries no vectors, so it cannot
        report a vector dim; the preset is the configured source.
        """
        store = RelationalStore(":memory:")
        asyncio.run(store.upsert_topic("t1", "p", "T"))
        asyncio.run(
            store.append(
                _make_memory(
                    "fake model content",
                    embedding=[0.2] * 384,
                    embedding_model_id="fake/384-model",
                )
            )
        )

        exported = export(store)
        header = json.loads(exported.decode("utf-8").split("\n")[0])
        assert header["embedding"]["model_id"] == "fake/384-model"
        assert header["embedding"]["dim"] == _PRESET.dim

    def test_empty_store_falls_back_to_config_preset(self) -> None:
        """Empty store has no memories to describe — config preset is used."""
        store = RelationalStore(":memory:")
        exported = export(store)
        header = json.loads(exported.decode("utf-8").split("\n")[0])
        assert header["embedding"]["model_id"] == _PRESET.model_id
        assert header["embedding"]["dim"] == _PRESET.dim
        assert header["embedding"]["window"] == _PRESET.window_tokens

    def test_mixed_model_store_refuses_export(self) -> None:
        """A store with mixed embedding_model_id values refuses to export."""
        store = RelationalStore(":memory:")
        asyncio.run(store.upsert_topic("t1", "p", "T"))
        asyncio.run(store.append(_make_memory("mixed content one")))
        asyncio.run(
            store.append(
                _make_memory(
                    "mixed content two",
                    embedding=[0.3] * 384,
                    embedding_model_id="fake/384-model",
                )
            )
        )
        with pytest.raises(ExchangeError, match="not uniform"):
            export(store)

    def test_reembedded_store_imports_its_own_export(self) -> None:
        """End-to-end: re-embedded store's export re-imports with matching check."""
        src = RelationalStore(":memory:")
        asyncio.run(src.upsert_topic("t1", "p", "T"))
        asyncio.run(
            src.append(
                _make_memory(
                    "fake model content",
                    embedding=[0.2] * 384,
                    embedding_model_id="fake/384-model",
                )
            )
        )
        exported = export(src)

        # Importer whose config preset differs from the store's model:
        # the header now tells the truth, so the mismatch IS caught.
        dst = RelationalStore(":memory:")
        with pytest.raises(ExchangeModelMismatchError):
            import_(exported, dst)
        # Explicit skip of the (now meaningful) check still merges.
        result = import_(exported, dst, require_matching_model=False)
        assert result["memories"] == 1


# ---------------------------------------------------------------------------
# Untrusted-input key validation
# ---------------------------------------------------------------------------


class TestKeyValidation:
    """Import refuses keys that are not sha256(content) — no planting."""

    def _rekey_memory(self, exported: bytes, content: str, new_key: str) -> bytes:
        """Rewrite the given memory record's key in an exported blob."""
        lines = exported.decode("utf-8").strip().split("\n")
        records = [json.loads(line) for line in lines[1:]]
        hit = False
        for rec in records:
            if rec.get("type") == "memory" and rec.get("content") == content:
                rec["key"] = new_key
                hit = True
        assert hit, f"memory with content {content!r} not found in export"
        lines[1:] = [json.dumps(rec, separators=(",", ":")) for rec in records]
        return ("\n".join(lines) + "\n").encode("utf-8")

    def test_wrong_key_rejected_without_planting(self) -> None:
        """Crafted file with key ≠ sha256(content) is refused, store untouched."""
        src = _make_fixture_store()
        exported = export(src)
        crafted = self._rekey_memory(exported, "content one", "f" * 64)

        dst = RelationalStore(":memory:")
        with pytest.raises(ExchangeFormatError, match="does not match"):
            import_(crafted, dst)

        counts = dst.counts()
        assert counts["memories"] == 0
        assert counts["topics"] == 0
        assert counts["strands"] == 0

    def test_correct_hash_key_accepted(self) -> None:
        """A key equal to sha256(content) (Storer recipe) imports cleanly."""
        content = "crafted content"
        key = _content_hash(content)
        header = {
            "format": "mem-core-export/1",
            "embedding": {
                "model_id": _PRESET.model_id,
                "dim": _PRESET.dim,
                "window": _PRESET.window_tokens,
            },
            "counts": {"memories": 1, "strands": 0},
        }
        topic = {
            "type": "topic",
            "topic_id": "t9",
            "name": "Crafted Topic",
            "project": "p",
        }
        memory_line = {
            "type": "memory",
            "key": key,
            "content": content,
            "provenance": {"source_uri": None, "span": None, "observed_at": None},
            "event_from": "2024-01-01T00:00:00+00:00",
            "event_to": None,
            "expired_at": None,
            "topic": "t9",
            "importance": 1.0,
            "project": "p",
        }
        blob = (
            "\n".join(
                json.dumps(obj, separators=(",", ":"))
                for obj in (header, topic, memory_line)
            )
            + "\n"
        ).encode("utf-8")

        dst = RelationalStore(":memory:")
        result = import_(blob, dst)
        assert result["memories"] == 1
        found = asyncio.run(dst.find_memory(key))
        assert found is not None
        assert found.content == content


# ---------------------------------------------------------------------------
# Vector leg blind after import
# ---------------------------------------------------------------------------


class TestVectorBlindState:
    """Import result surfaces that imported memories are not vec0-indexed."""

    def test_import_result_carries_vector_blind_flag(self) -> None:
        """``vector_leg_blind`` is 1 — vector leg stays blind until re-embed."""
        exported = export(_make_fixture_store())
        dst = RelationalStore(":memory:")
        result = import_(exported, dst)
        assert result["vector_leg_blind"] == 1


# ---------------------------------------------------------------------------
# Strand weight round-trip (non-breaking optional format field)
# ---------------------------------------------------------------------------


class TestStrandWeightRoundTrip:
    """Non-default strand weights survive export→import; old files default 1.0."""

    def test_weight_round_trips(self) -> None:
        """A 0.25-weight strand keeps its weight through export→import."""
        src = _make_fixture_store()
        h1 = _content_hash("content one")
        h3 = _content_hash("content three")
        sid = hashlib.sha256(f"{h3}:{h1}:supersedes".encode()).hexdigest()
        asyncio.run(src.add_strand(sid, h3, h1, "supersedes", 0.25))

        exported = export(src)
        strand_lines = [
            json.loads(line)
            for line in exported.decode("utf-8").strip().split("\n")[1:]
            if json.loads(line).get("type") == "strand"
        ]
        weights = {
            (r["from"], r["to"], r["strand_type"]): r["weight"] for r in strand_lines
        }
        assert weights[(h3, h1, "supersedes")] == 0.25
        assert weights[(h1, _content_hash("content two"), "near")] == 1.0

        dst = RelationalStore(":memory:")
        result = import_(exported, dst)
        assert result["strands"] == 3
        live = {
            (s_from, s_to, s_type): w
            for s_from, s_to, s_type, w in asyncio.run(dst.list_strands())
        }
        assert live[(h3, h1, "supersedes")] == 0.25

    def test_old_format_without_weight_imports_at_one(self) -> None:
        """Strand lines from pre-field files (no ``weight``) import at 1.0."""
        src = _make_fixture_store()
        exported = export(src)

        lines = exported.decode("utf-8").strip().split("\n")
        records = [json.loads(line) for line in lines[1:]]
        for rec in records:
            if rec.get("type") == "strand":
                rec.pop("weight", None)
        lines[1:] = [json.dumps(rec, separators=(",", ":")) for rec in records]
        old_format = ("\n".join(lines) + "\n").encode("utf-8")

        dst = RelationalStore(":memory:")
        result = import_(old_format, dst)
        assert result["strands"] == 2
        for _s_from, _s_to, _s_type, w in asyncio.run(dst.list_strands()):
            assert w == 1.0


# ---------------------------------------------------------------------------
# Memory category/sub-category (plan v3 row 3)
# ---------------------------------------------------------------------------


class TestMemoryCategoryRoundTrip:
    """category/sub-category survive export→import; absent fields import None."""

    def test_category_subcategory_round_trip(self) -> None:
        """Both fields survive export→import into a fresh store."""
        src = RelationalStore(":memory:")
        asyncio.run(src.upsert_topic("t1", "test-proj", "Topic One"))
        mem = _make_memory(
            "categorized content", topic_id="t1", category="cat", subcategory="sub"
        )
        asyncio.run(src.append(mem))

        exported = export(src, exported_at="fixed-ts")
        dst = RelationalStore(":memory:")
        result = import_(exported, dst)
        assert result["memories"] == 1
        imported = asyncio.run(dst.list_memories())
        assert len(imported) == 1
        assert imported[0].category == "cat"
        assert imported[0].subcategory == "sub"

    def test_partial_category_round_trip(self) -> None:
        """Set category + unset subcategory — subcategory imports as None."""
        src = RelationalStore(":memory:")
        asyncio.run(src.upsert_topic("t1", "test-proj", "Topic One"))
        asyncio.run(
            src.append(_make_memory("half content", topic_id="t1", category="cat"))
        )

        exported = export(src, exported_at="fixed-ts")
        dst = RelationalStore(":memory:")
        import_(exported, dst)
        imported = asyncio.run(dst.list_memories())
        assert imported[0].category == "cat"
        assert imported[0].subcategory is None

    def test_old_format_without_category_fields_imports_as_before(self) -> None:
        """Memory lines lacking the fields import with None (pre-field behaviour)."""
        src = _make_fixture_store()
        exported = export(src, exported_at="fixed-ts")

        lines = exported.decode("utf-8").strip().split("\n")
        records = [json.loads(line) for line in lines[1:]]
        for rec in records:
            if rec.get("type") == "memory":
                rec.pop("category", None)
                rec.pop("subcategory", None)
        lines[1:] = [json.dumps(rec, separators=(",", ":")) for rec in records]
        old_format = ("\n".join(lines) + "\n").encode("utf-8")

        dst = RelationalStore(":memory:")
        result = import_(old_format, dst)
        assert result["memories"] == 3
        for m in asyncio.run(dst.list_memories()):
            assert m.category is None
            assert m.subcategory is None

    def test_export_bytes_unchanged_for_category_free_fixture(self) -> None:
        """Byte-compat (plan v3 row 3): category-free fixture keeps legacy shape."""
        src = _make_fixture_store()
        exported = export(src, exported_at="2024-01-01T00:00:00+00:00")

        lines = exported.decode("utf-8").strip().split("\n")
        memory_recs = [
            json.loads(line)
            for line in lines[1:]
            if json.loads(line).get("type") == "memory"
        ]
        assert len(memory_recs) == 3
        for rec in memory_recs:
            assert set(rec) == {
                "type",
                "key",
                "content",
                "provenance",
                "event_from",
                "event_to",
                "expired_at",
                "topic",
                "importance",
                "project",
            }


# ---------------------------------------------------------------------------
# Running-loop guard
# ---------------------------------------------------------------------------


class TestLegacyKeyImport:
    """Back-compat: old NDJSON files with valid_from/valid_to still import."""

    def test_legacy_valid_from_valid_to_keys_import(self) -> None:
        """File with legacy valid_from/valid_to keys imports correctly."""
        header = {
            "format": "mem-core-export/1",
            "embedding": {
                "model_id": _PRESET.model_id,
                "dim": _PRESET.dim,
                "window": _PRESET.window_tokens,
            },
            "counts": {"memories": 1, "strands": 0},
        }
        topic = {
            "type": "topic",
            "topic_id": "t9",
            "name": "Legacy Topic",
            "project": "p",
        }
        memory_line = {
            "type": "memory",
            "key": "5842e8c261c6f246f2e1819da7ff4a214ba86853f4a7a42f26d7eddd48d2b98d",
            "content": "legacy content",
            "provenance": {
                "source_uri": "file:///legacy",
                "span": "0-0",
                "observed_at": None,
            },
            "valid_from": "2023-06-01T00:00:00+00:00",  # legacy key
            "valid_to": "2024-06-01",
            "topic": "t9",
            "importance": 1.0,
            "project": "p",
        }
        blob = (
            "\n".join(
                json.dumps(obj, separators=(",", ":"))
                for obj in (header, topic, memory_line)
            )
            + "\n"
        ).encode("utf-8")

        dst = RelationalStore(":memory:")
        result = import_(blob, dst, require_matching_model=False)
        assert result["memories"] == 1
        found = asyncio.run(
            dst.find_memory(
                "5842e8c261c6f246f2e1819da7ff4a214ba86853f4a7a42f26d7eddd48d2b98d"
            )
        )
        assert found is not None
        # Legacy valid_from → new event_from
        assert found.event_from == "2023-06-01T00:00:00+00:00"
        assert found.event_to == "2024-06-01"


class TestRunningLoopGuard:
    """export/import from a live running loop raise ExchangeLoopError."""

    def test_export_from_running_loop_raises(self) -> None:
        """export() inside a coroutine raises the typed loop error."""
        store = _make_fixture_store()

        async def call() -> bytes:
            return export(store)

        with pytest.raises(ExchangeLoopError, match=r"asyncio\.to_thread"):
            asyncio.run(call())

    def test_import_from_running_loop_raises(self) -> None:
        """import_() inside a coroutine raises the typed loop error."""
        exported = export(_make_fixture_store())

        async def call() -> dict[str, int]:
            return import_(exported, RelationalStore(":memory:"))

        with pytest.raises(ExchangeLoopError, match=r"asyncio\.to_thread"):
            asyncio.run(call())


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
        from mem_core import config as _config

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
        from mem_core import config as _config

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
        bad = json.dumps({"format": "mem-core-export/99"})
        with pytest.raises(ExchangeFormatError, match="Unsupported format"):
            import_(bad.encode(), RelationalStore(":memory:"))

    def test_malformed_body_line(self) -> None:
        """Invalid JSON in body line raises ExchangeFormatError."""
        good_header = json.dumps(
            {"format": "mem-core-export/1", "embedding": {}, "counts": {}}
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
        assert header["format"] == "mem-core-export/1"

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
        """StrandData.to_dict uses 'from' not 'from_', carries weight."""
        s = StrandData(from_="a", to="b", strand_type="near")
        d = s.to_dict()
        assert "from" in d
        assert "from_" not in d
        assert d["from"] == "a"
        assert d["to"] == "b"
        assert d["strand_type"] == "near"
        assert d["weight"] == 1.0

        s_half = StrandData(from_="a", to="b", strand_type="near", weight=0.5)
        assert s_half.to_dict()["weight"] == 0.5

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
            event_from="2024-01-01",
            event_to=None,
            expired_at=None,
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
        assert b"mem-core-export/1" in result

    def test_import_from_bytes_returns_dict(self) -> None:
        """Core import returns dict with counts + vector-blind flag."""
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
            "occurrences",
            "vector_leg_blind",
        }


# ── Occurrences export/import (2.3) ───────────────────────────────────────


class TestOccurrenceExportImport:
    """Export/import preserves occurrences."""

    def _make_store_with_multi_occurrence(self) -> RelationalStore:
        """Store with one memory that has 2 occurrences."""
        store = RelationalStore(":memory:")
        asyncio.run(store.upsert_topic("t1", "test-proj", "Test Topic"))

        # Two memories with same content hash but different source_uris
        content = "multi-occ content"
        mem_id = hashlib.sha256(content.encode("utf-8")).hexdigest()
        mem = Memory(
            memory_id=mem_id,
            project="test-proj",
            topic_id="t1",
            content=content,
            embedding=[0.1] * _PRESET.dim,
            idempotency_key=mem_id,
            embedding_model_id=_PRESET.model_id,
            importance=1.0,
            source_uri="file://source-a",
            span="0-0",
        )
        asyncio.run(store.append(mem))

        # Replay with a different source_uri → second occurrence
        mem2 = Memory(
            memory_id=mem_id,
            project="test-proj",
            topic_id="t1",
            content=content,
            embedding=[0.1] * _PRESET.dim,
            idempotency_key=mem_id,
            embedding_model_id=_PRESET.model_id,
            importance=1.0,
            source_uri="file://source-b",
            span="10-20",
        )
        asyncio.run(store.append(mem2))

        return store

    def test_export_import_preserves_occurrences(self) -> None:
        """Export a store with 2 occurrences → import → 2 rows, exact match."""
        src = self._make_store_with_multi_occurrence()
        exported = export(src)

        # Verify occurrences appear in export.
        lines = exported.decode("utf-8").strip().split("\n")
        occ_lines = [
            json.loads(line)
            for line in lines
            if json.loads(line).get("type") == "occurrence"
        ]
        assert len(occ_lines) == 2

        header = json.loads(lines[0])
        assert header["counts"]["occurrences"] == 2

        # Import into fresh store.
        dst = RelationalStore(":memory:")
        result = import_(exported, dst)
        assert result["occurrences"] == 2

        occ_rows = dst.list_occurrences()
        assert len(occ_rows) == 2
        uris = {row[2] for row in occ_rows}
        assert uris == {"file://source-a", "file://source-b"}

    def test_legacy_import_without_occurrences_section(self) -> None:
        """Import file without occ section — no errors, mem rows still add occs."""
        src = _make_fixture_store()
        exported = export(src)

        # Remove occurrences section from export lines.
        lines = exported.decode("utf-8").strip().split("\n")
        header = json.loads(lines[0])
        # Strip occurrence lines.
        records = [json.loads(line) for line in lines[1:]]
        records = [r for r in records if r.get("type") != "occurrence"]
        lines[1:] = [json.dumps(r, separators=(",", ":")) for r in records]
        # Update counts.
        header["counts"]["occurrences"] = 0
        lines[0] = json.dumps(header, separators=(",", ":"))
        legacy_data = ("\n".join(lines) + "\n").encode("utf-8")

        dst = RelationalStore(":memory:")
        result = import_(legacy_data, dst)
        assert result["occurrences"] == 0  # no explicit occurrence records in file
        # But memories still create occurrence rows via _append.
        occ_count = dst.list_occurrences()
        # 3 memories → 3 occurrences (each memory appends its own occurrence).
        assert len(occ_count) == 3

    def test_occurrence_duplicate_in_one_file_one_row(self) -> None:
        """Duplicate occurrence lines in one file → one DB row (ON CONFLICT).

        Note: the memory import via _append creates its own occurrence row
        (with source_uri/observed_at from the Memory's provenance fields).
        The explicit occurrence records in the file add/add up with those.
        This test verifies the dedup logic for the explicit occurrence lines.
        """
        header = {
            "format": "mem-core-export/1",
            "embedding": {
                "model_id": _PRESET.model_id,
                "dim": _PRESET.dim,
                "window": _PRESET.window_tokens,
            },
            "counts": {"memories": 1, "strands": 0, "occurrences": 2},
        }
        topic = {
            "type": "topic",
            "topic_id": "t1",
            "name": "Topic",
            "project": "p",
        }
        content = "test content for dup occ"
        key = hashlib.sha256(content.encode("utf-8")).hexdigest()
        memory = {
            "type": "memory",
            "key": key,
            "content": content,
            "provenance": {
                "source_uri": "mem-uri",
                "span": None,
                "observed_at": "2024-06-01",
            },
            "event_from": None,
            "event_to": None,
            "expired_at": None,
            "topic": "t1",
            "importance": 1.0,
            "project": "p",
        }
        occ1 = {
            "type": "occurrence",
            "memory_id": key,
            "project": "p",
            "source_uri": "uri-a",
            "observed_at": "2024-01-01",
        }
        occ2 = {
            "type": "occurrence",
            "memory_id": key,
            "project": "p",
            "source_uri": "uri-a",
            "observed_at": "2024-01-01",
        }

        blob = (
            "\n".join(
                json.dumps(obj, separators=(",", ":"))
                for obj in (header, topic, memory, occ1, occ2)
            )
            + "\n"
        ).encode("utf-8")

        dst = RelationalStore(":memory:")
        result = import_(blob, dst)
        assert result["memories"] == 1
        assert result["occurrences"] == 2  # counted from file
        # 1 from memory._append + 1 deduplicated explicit occurrence
        occ_count = dst.list_occurrences()
        assert len(occ_count) == 2


# ---------------------------------------------------------------------------
# Record builders (3.3)
# ---------------------------------------------------------------------------


class TestRecordBuilders:
    """Public per-record builders produce exactly what export emits."""

    def test_build_topic_record(self) -> None:
        """Topic builder returns the TopicData fields plus type."""
        rec = build_topic_record("t9", "Name", "proj", "cat", "sub")
        assert rec == {
            "type": "topic",
            "topic_id": "t9",
            "name": "Name",
            "project": "proj",
            "category": "cat",
            "subcategory": "sub",
        }

    def test_build_memory_record_default_excludes_embedding(self) -> None:
        """Default build omits the embedding key entirely."""
        mem = _make_memory("builder content")
        rec = build_memory_record(mem)
        assert "embedding" not in rec
        assert rec["type"] == "memory"
        assert rec["key"] == mem.memory_id
        assert rec["content"] == "builder content"
        assert rec["provenance"] == {
            "source_uri": "file:///test",
            "span": "0-0",
            "observed_at": None,
        }

    def test_build_memory_record_with_vectors(self) -> None:
        """with_vectors=True carries the embedding through."""
        mem = _make_memory("builder content")
        rec = build_memory_record(mem, with_vectors=True)
        assert rec["embedding"] == mem.embedding

    def test_build_memory_record_omits_unset_category_fields(self) -> None:
        """Unset category/subcategory are omitted, not emitted as null."""
        rec = build_memory_record(_make_memory("builder content"))
        assert "category" not in rec
        assert "subcategory" not in rec

    def test_build_memory_record_emits_category_when_set(self) -> None:
        """Set category/subcategory are emitted (plan v3 row 3)."""
        mem = _make_memory("builder content", category="cat", subcategory="sub")
        rec = build_memory_record(mem)
        assert rec["category"] == "cat"
        assert rec["subcategory"] == "sub"

    def test_build_memory_record_emits_only_set_category_field(self) -> None:
        """A set category with unset subcategory emits only ``category``."""
        mem = _make_memory("builder content", category="cat")
        rec = build_memory_record(mem)
        assert rec["category"] == "cat"
        assert "subcategory" not in rec

    def test_build_strand_record(self) -> None:
        """Strand builder uses to_dict semantics: from/to keys, weight."""
        rec = build_strand_record("src-id", "dst-id", "near", 0.5)
        assert rec == {
            "type": "strand",
            "from": "src-id",
            "to": "dst-id",
            "strand_type": "near",
            "weight": 0.5,
        }

    def test_build_occurrence_record(self) -> None:
        """Occurrence builder returns the OccurrenceData fields plus type."""
        rec = build_occurrence_record("mem-id", "proj", "uri", "2024-01-01")
        assert rec == {
            "type": "occurrence",
            "memory_id": "mem-id",
            "project": "proj",
            "source_uri": "uri",
            "observed_at": "2024-01-01",
        }

    def test_export_records_match_builders(self) -> None:
        """Every record export emits equals the builder for its row."""
        store = _make_fixture_store()
        # Single-copy embeddings (plan §10 L5b): export refuses
        # with_vectors=True — the record shape compared here is the
        # vector-less one every export now emits.
        exported = export(store, with_vectors=False, exported_at="fixed-ts")
        lines = exported.decode("utf-8").strip().split("\n")
        emitted = [json.loads(line) for line in lines[1:]]
        by_type: dict[str, list[dict[str, Any]]] = {}
        for rec in emitted:
            by_type.setdefault(rec["type"], []).append(rec)

        topics = asyncio.run(store.list_topics())
        expected_topics = sorted(
            (build_topic_record(*row) for row in topics),
            key=lambda r: r["topic_id"],
        )
        assert sorted(by_type["topic"], key=lambda r: r["topic_id"]) == expected_topics

        memories = asyncio.run(store.list_memories())
        expected_memories = sorted(
            (build_memory_record(m, with_vectors=False) for m in memories),
            key=lambda r: r["key"],
        )
        assert sorted(by_type["memory"], key=lambda r: r["key"]) == expected_memories

        strands = asyncio.run(store.list_strands())
        expected_strands = sorted(
            (build_strand_record(*row) for row in strands),
            key=lambda r: (r["from"], r["to"]),
        )
        assert sorted(by_type["strand"], key=lambda r: (r["from"], r["to"])) == (
            expected_strands
        )

        occurrences = store.list_occurrences()
        expected_occurrences = sorted(
            (build_occurrence_record(*row) for row in occurrences),
            key=lambda r: (r["memory_id"], r["project"]),
        )
        assert (
            sorted(by_type["occurrence"], key=lambda r: (r["memory_id"], r["project"]))
            == expected_occurrences
        )
