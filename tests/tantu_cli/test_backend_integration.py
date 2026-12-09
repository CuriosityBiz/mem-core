"""Real backend integration through YAML configuration, CLI and MCP tools.

Both engines execute the same public save/recall/fetch and maintenance flows.
Fake embeddings keep this suite offline without replacing either database.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client
from fastmcp.client.transports import FastMCPTransport
from typer.testing import CliRunner

from tantu_cli import app
from tantu_cli.cli import _build_store
from tantu_cli.mcp import mcp
from tantu_core import config
from tantu_core.config import VectorIndexConfig, load_settings
from tantu_core.embedding.fake_provider import FakeEmbedder
from tantu_core.reembed import run as reembed
from tantu_core.storage.relational_store import RelationalStore
from tantu_core.storer import Storer
from tantu_core.types import Provenance, VerbatimRecord
from tantu_core.vector.factory import build_vector_index


@pytest.fixture(params=["sqlite_vec", "lancedb"])
def configured_backend(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[str]:
    """Select a real backend by loading a standalone instance YAML file."""
    backend = str(request.param)
    if backend == "lancedb" and importlib.util.find_spec("lancedb") is None:
        if os.environ.get("TANTU_REQUIRE_LANCEDB") == "1":
            pytest.fail("The required LanceDB test environment lacks its extra")
        pytest.skip("Install the lancedb extra to test the real LanceDB backend")
    # Clear inherited selection so the YAML itself controls this test instance.
    for name in list(os.environ):
        if name.startswith("DYNACONF_VECTOR_INDEX"):
            monkeypatch.delenv(name)
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(
        "presets:\n"
        "  test:\n"
        "    model_id: fake\n"
        "    dim: 384\n"
        "    window_tokens: 512\n"
        "    query_prefix: ''\n"
        "active_preset: test\n"
        "batch_size: 32\n"
        "cache_dir: '~/.cache/tantu-test'\n"
        "fusion:\n"
        "  k: 61\n"
        "retrieval:\n"
        "  k: 3\n"
        "  fetch_max_chars: 2048\n"
        "window_policy: full\n"
        "chunk_cap: 8192\n"
        "source_topics: {}\n"
        "default_topic: uncategorized\n"
        "vector_index:\n"
        f"  backend: {backend}\n"
        "  lancedb_path: ''\n"
        "  lancedb_table: memories\n",
        encoding="utf-8",
    )
    settings = load_settings(settings_path)
    assert settings.vector_index.backend == backend
    monkeypatch.setattr(config, "_settings", settings)  # private, no public helper
    yield backend


def test_yaml_drives_adapter_initialization(
    tmp_path: Path, configured_backend: str
) -> None:
    """An instance's YAML selects the adapter used by the common CLI/MCP wiring."""
    store, vector, lexical = _build_store(tmp_path / "startup.db", 384)
    try:
        assert vector is not None
        expected = (
            "LanceDBIndex" if configured_backend == "lancedb" else "SqliteVecIndex"
        )
        assert type(vector).__name__ == expected
        assert store.counts()["memories"] == 0
    finally:
        if vector is not None:
            vector.close()
        if lexical is not None:
            lexical.close()
        store.close()


def test_cli_ingest_replay_recall_and_reembed(
    tmp_path: Path, configured_backend: str
) -> None:
    """Startup, ingest, duplicate replay, recall and dimension change all work."""
    runner = CliRunner()
    transcript = tmp_path / "conversation.jsonl"
    transcript.write_text(
        '{"session":{"id":"backend-parity"},"role":"user",'
        '"timestamp":1700000000000,"content":"Remember the telescope is blue."}\n',
        encoding="utf-8",
    )
    db = tmp_path / "cli.db"
    ingest_args = ["ingest", str(transcript), "--db", str(db), "--provider", "fake"]
    for _ in range(2):
        result = runner.invoke(app, ingest_args)
        assert result.exit_code == 0, result.output
    result = runner.invoke(app, ["status", "--db", str(db)])
    assert result.exit_code == 0, result.output
    assert "memories: 1" in result.output
    result = runner.invoke(
        app,
        ["recall", "telescope", "--db", str(db), "--provider", "fake", "--explain"],
    )
    assert result.exit_code == 0, result.output
    # Parse the recall output: "1. <memory_id> score=<score>"
    # Assert the saved memory's id appears in the first numbered line.
    output_lines = [
        ln for ln in result.output.strip().split("\n") if ln and not ln.startswith("(")
    ]
    first_line = output_lines[0] if output_lines else ""
    assert "fused_order:" in result.output
    # First line should be "<number>. <memory_id> score=<float>".
    # Extract the memory_id (64-char hex) and assert it appears in the
    # fused_order below.
    import re

    id_match = re.search(r"\d+\.\s+([0-9a-f]{64})\s+score=", first_line)
    assert id_match, f"Expected numbered recall line, got: {first_line!r}"
    recalled_id = id_match.group(1)
    assert recalled_id in result.output
    result = runner.invoke(
        app,
        ["re-embed", "--db", str(db), "--provider", "fake", "--dim", "16"],
    )
    assert result.exit_code == 0, result.output
    assert "re-embed complete" in result.output
    store = RelationalStore(db)
    try:
        memories = asyncio.run(store.list_memories())
        assert len(memories) == 1
        assert len(memories[0].embedding) == 16
        assert "Remember the telescope is blue." in memories[0].content
    finally:
        store.close()


def test_mcp_discovery_save_recall_fetch_and_duplicate(
    tmp_path: Path, configured_backend: str
) -> None:
    """The real MCP client completes setup and memory round trips on both DBs."""
    db = str(tmp_path / "mcp.db")
    original = "Verbatim memory: the lighthouse is violet. Café 東京."

    async def check() -> None:
        async with Client(FastMCPTransport(mcp)) as client:
            assert {tool.name for tool in await client.list_tools()} == {
                "tantu_save",
                "tantu_recall",
                "tantu_fetch",
                "tantu_status",
            }
            args = {
                "content": original,
                "db": db,
                "provider": "fake",
                "project": "alpha",
            }
            saved = await client.call_tool("tantu_save", args)
            assert saved.is_error is False
            memory_id = saved.content[0].text.strip()
            assert len(memory_id) == 64, saved.content
            repeated = await client.call_tool("tantu_save", args)
            assert repeated.content[0].text.strip() == memory_id
            recalled = await client.call_tool(
                "tantu_recall",
                {
                    "query": "lighthouse",
                    "db": db,
                    "provider": "fake",
                    "project": "alpha",
                },
            )
            assert recalled.is_error is False
            assert memory_id in recalled.content[0].text
            fetched = await client.call_tool(
                "tantu_fetch", {"memory_id": memory_id, "db": db}
            )
            assert fetched.is_error is False
            assert fetched.content[0].text == original
            status = await client.call_tool("tantu_status", {"db": db})
            assert "memories: 1" in status.content[0].text
            excluded = await client.call_tool(
                "tantu_recall",
                {
                    "query": "lighthouse",
                    "db": db,
                    "provider": "fake",
                    "project": "beta",
                },
            )
            assert excluded.content[0].text == "No hits"

    asyncio.run(check())


def test_mcp_errors_remain_actionable(tmp_path: Path, configured_backend: str) -> None:
    """Provider, missing-memory and blank-query errors survive backend selection."""
    db = str(tmp_path / "errors.db")

    async def check() -> None:
        async with Client(FastMCPTransport(mcp)) as client:
            invalid = await client.call_tool(
                "tantu_save", {"content": "one", "db": db, "provider": "invalid"}
            )
            assert "Unknown provider" in invalid.content[0].text
            missing = await client.call_tool(
                "tantu_fetch", {"memory_id": "missing", "db": db}
            )
            assert "unknown memory id" in missing.content[0].text
            blank = await client.call_tool(
                "tantu_recall", {"query": " ", "db": db, "provider": "fake"}
            )
            assert blank.content[0].text == "No query provided"

    asyncio.run(check())


def test_sqlite_lance_sqlite_switch_retains_new_and_reembedded_memories(
    tmp_path: Path,
) -> None:
    """Switching back heals a stale SQLite index after writes through LanceDB."""
    if importlib.util.find_spec("lancedb") is None:
        if os.environ.get("TANTU_REQUIRE_LANCEDB") == "1":
            pytest.fail("LanceDB is required for the rollout/rollback integration")
        pytest.skip("Install the lancedb extra")
    path = tmp_path / "switch.db"
    store = RelationalStore(path)
    initial = build_vector_index(
        path, dim=4, config=VectorIndexConfig(backend="sqlite_vec")
    )

    def records(text: str) -> list[VerbatimRecord]:
        return [
            VerbatimRecord(
                "record", text, Provenance("fixture://source", "0-0", None), "user"
            )
        ]

    async def ingest(index: Any, text: str, dim: int) -> list[str]:
        return await Storer(
            records(text), store, FakeEmbedder(dim=dim), vector_index=index
        ).ingest()

    try:
        old_ids = asyncio.run(ingest(initial, "The original mountain memory.", 4))
    finally:
        initial.close()
    lance = build_vector_index(path, dim=4, config=VectorIndexConfig(backend="lancedb"))
    try:
        assert asyncio.run(lance.indexed()) == 1
        new_ids = asyncio.run(ingest(lance, "A later ocean memory.", 4))
        asyncio.run(reembed(store, lance, FakeEmbedder(dim=6)))
        assert asyncio.run(lance.indexed()) == 2
    finally:
        lance.close()
    reverted = build_vector_index(
        path, dim=6, config=VectorIndexConfig(backend="sqlite_vec")
    )
    try:
        memories = asyncio.run(store.list_memories())
        assert {memory.memory_id for memory in memories} == set(old_ids + new_ids)
        assert asyncio.run(reverted.indexed()) == 2
        for memory in memories:
            assert len(memory.embedding) == 6
            hits = asyncio.run(reverted.search(memory.embedding, k=1))
            assert hits[0].memory_id == memory.memory_id
    finally:
        reverted.close()
        store.close()
