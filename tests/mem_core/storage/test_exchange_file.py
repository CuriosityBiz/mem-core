"""Tests for :mod:`mem_core.exchange_file` — file I/O adapter.

Gates verified here:

1. **export(output_path=)** — writes NDJSON file, returns None.
2. **import_(input_path=)** — reads NDJSON file, returns counts dict.
3. **export() without path** — returns bytes directly.
4. **FileNotFoundError** — missing input path raises FileNotFoundError.
5. **Invalid path** — directory path for output raises error.

Deterministic fixtures only (fake embeddings, never real model).
"""

import asyncio
import hashlib
import json
import tempfile
from pathlib import Path

import pytest

from mem_core import config as _config
from mem_core.exchange import export as _core_export
from mem_core.storage.exchange_file import ExchangeFile
from mem_core.storage.relational_store import RelationalStore
from mem_core.types import Memory

# Fixture memories use the ACTIVE CONFIG PRESET's model_id/dim so that
# store-derived export headers match the config preset the import check
# compares against (default ``require_matching_model=True`` path).
_PRESET = _config.get_settings().active


def _content_hash(content: str) -> str:
    """sha256(content) — same recipe as ``Storer._content_hash``."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _make_fixture_store() -> RelationalStore:
    """Create a fixture store with topics, memories, and strands.

    Memories carry content-derived ids (memory_id IS sha256(content) —
    the Storer invariant) and the preset embedding model/dim.
    """
    store = RelationalStore(":memory:")
    asyncio.run(store.upsert_topic("t1", "test-proj", "Test Topic"))
    asyncio.run(store.upsert_topic("t2", "test-proj", "Other Topic"))

    mem1 = Memory(
        memory_id=_content_hash("first memory"),
        project="test-proj",
        topic_id="t1",
        content="first memory",
        embedding=[0.1] * _PRESET.dim,
        idempotency_key=_content_hash("first memory"),
        embedding_model_id=_PRESET.model_id,
    )
    mem2 = Memory(
        memory_id=_content_hash("second memory"),
        project="test-proj",
        topic_id="t2",
        content="second memory",
        embedding=[0.2] * _PRESET.dim,
        idempotency_key=_content_hash("second memory"),
        embedding_model_id=_PRESET.model_id,
    )
    asyncio.run(store.append(mem1))
    asyncio.run(store.append(mem2))

    h1, h2 = mem1.memory_id, mem2.memory_id
    sid = hashlib.sha256(f"{h1}:{h2}:near".encode()).hexdigest()
    asyncio.run(store.add_strand(sid, h1, h2, "near"))

    return store


# ---------------------------------------------------------------------------
# File adapter tests
# ---------------------------------------------------------------------------


class TestExchangeFileExport:
    """Export via file adapter."""

    def test_export_to_file(self) -> None:
        """export(output_path=) writes file and returns None."""
        store = _make_fixture_store()
        adapter = ExchangeFile(store)

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "store.ndjson"
            result = adapter.export(output_path=path)

            assert result is None, "export(output_path=) should return None"
            assert path.exists(), "Export file should exist"

            content = path.read_bytes()
            assert b"mem-core-export/1" in content
            lines = content.decode("utf-8").strip().split("\n")
            header = json.loads(lines[0])
            assert header["format"] == "mem-core-export/1"

    def test_export_returns_bytes(self) -> None:
        """export() without output_path returns bytes."""
        store = _make_fixture_store()
        adapter = ExchangeFile(store)
        result = adapter.export()

        assert isinstance(result, bytes)
        assert b"mem-core-export/1" in result

    def test_export_with_vectors_refused_single_copy(self) -> None:
        """export(with_vectors=True) is a typed refusal under §10.

        Single-copy embeddings (plan §10, L5b): the store carries no
        vectors — they live only in the Lance table.  Exporting a file
        that claims vectors it cannot supply would misdescribe the
        store, so ``with_vectors=True`` raises a typed ExchangeError
        instead of emitting an empty field.  A plain export carries no
        ``embedding`` field at all.
        """
        from mem_core.exchange import ExchangeError

        store = _make_fixture_store()
        adapter = ExchangeFile(store)

        with pytest.raises(ExchangeError, match="single-copy"):
            adapter.export(with_vectors=True)

        result = adapter.export()
        assert isinstance(result, bytes)
        lines = result.decode("utf-8").strip().split("\n")
        memory_lines = [
            json.loads(line)
            for line in lines
            if json.loads(line).get("type") == "memory"
        ]
        assert memory_lines, "fixture should export at least one memory"
        for mem_line in memory_lines:
            assert "embedding" not in mem_line

    def test_export_to_invalid_path(self) -> None:
        """Export to a directory path raises an error."""
        store = _make_fixture_store()
        adapter = ExchangeFile(store)

        with tempfile.TemporaryDirectory() as tmp_dir:
            with pytest.raises((OSError, PermissionError)):
                adapter.export(output_path=tmp_dir)


class TestExchangeFileImport:
    """Import via file adapter."""

    def test_import_from_file(self) -> None:
        """import_(input_path=) reads file and imports data."""
        store = _make_fixture_store()
        exported = _core_export(store)

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "export.ndjson"
            path.write_bytes(exported)

            fresh = RelationalStore(":memory:")
            adapter = ExchangeFile(fresh)
            result = adapter.import_(input_path=path)

            assert isinstance(result, dict)
            assert result["memories"] == 2
            assert result["strands"] == 1
            assert result["topics"] == 2

    def test_import_missing_file(self) -> None:
        """Import from non-existent file raises FileNotFoundError."""
        store = _make_fixture_store()
        adapter = ExchangeFile(store)

        with pytest.raises(FileNotFoundError):
            adapter.import_(input_path="/nonexistent/path.ndjson")


class TestExchangeFileRoundTrip:
    """Full round-trip via file adapter."""

    def test_round_trip_via_file(self) -> None:
        """Export to file, import from file preserves data."""
        src = _make_fixture_store()

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "roundtrip.ndjson"

            adapter_src = ExchangeFile(src)
            adapter_src.export(output_path=path)

            dst = RelationalStore(":memory:")
            adapter_dst = ExchangeFile(dst)
            result = adapter_dst.import_(input_path=path)

            assert result["memories"] == 2
            assert result["strands"] == 1
            assert result["topics"] == 2

            found = asyncio.run(dst.find_memory(_content_hash("first memory")))
            assert found is not None
            assert found.content == "first memory"
