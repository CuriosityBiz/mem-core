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
from typer.testing import CliRunner

from mem_cli import app
from mem_cli.cli import _build_store
from mem_core import config
from mem_core.config import VectorIndexConfig, load_settings
from mem_core.embedding.fake_provider import FakeEmbedder
from mem_core.reembed import run as reembed
from mem_core.storage.relational_store import RelationalStore
from mem_core.storer import Storer
from mem_core.types import Provenance, VerbatimRecord
from mem_core.vector.factory import build_vector_index
from mem_core.vector.lancedb_index import iter_lance_vectors


@pytest.fixture(params=["sqlite_vec", "lancedb"])
def configured_backend(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[str]:
    """Select a real backend by loading a standalone instance YAML file."""
    backend = str(request.param)
    # Store="lance" (plan 2026-12-21): every file-backed store in this
    # fixture builds the Lance side — single-copy embeddings (plan §10,
    # L5b), cell A for the sqlite_vec engine (its vec0 mirror derives
    # from the Lance table), cell B for the lancedb engine — so BOTH
    # parameters need the extra.  Without it the construction raises
    # VectorBackendUnavailableError by design (plan §10.3); the
    # optional-engine contract skips here and hard-fails under
    # MEM_CORE_REQUIRE_LANCEDB=1.
    if importlib.util.find_spec("lancedb") is None:
        if os.environ.get("MEM_CORE_REQUIRE_LANCEDB") == "1":
            pytest.fail("The required LanceDB test environment lacks its extra")
        pytest.skip("Install the lancedb extra to exercise the single-copy vector path")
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
        "cache_dir: '~/.cache/mem-core-test'\n"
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
        "  store: lance\n"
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
        assert "Remember the telescope is blue." in memories[0].content
        # Single-copy embeddings (plan §10, L5b): the store carries no
        # vectors — the re-embedded dim-16 vector lives in the Lance table.
        dim, rows = iter_lance_vectors(db)
        assert dim == 16
        assert len(rows) == 1
        assert len(rows[0][3]) == 16
    finally:
        store.close()


def test_sqlite_lance_sqlite_switch_retains_new_and_reembedded_memories(
    tmp_path: Path,
) -> None:
    """Switching back heals a stale SQLite index after writes through LanceDB."""
    if importlib.util.find_spec("lancedb") is None:
        if os.environ.get("MEM_CORE_REQUIRE_LANCEDB") == "1":
            pytest.fail("LanceDB is required for the rollout/rollback integration")
        pytest.skip("Install the lancedb extra")
    path = tmp_path / "switch.db"
    store = RelationalStore(path)
    initial = build_vector_index(
        path, dim=4, config=VectorIndexConfig(store="lance", backend="sqlite_vec")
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
    lance = build_vector_index(
        path, dim=4, config=VectorIndexConfig(store="lance", backend="lancedb")
    )
    try:
        assert asyncio.run(lance.indexed()) == 1
        new_ids = asyncio.run(ingest(lance, "A later ocean memory.", 4))
        asyncio.run(reembed(store, lance, FakeEmbedder(dim=6)))
        assert asyncio.run(lance.indexed()) == 2
    finally:
        lance.close()
    reverted = build_vector_index(
        path, dim=6, config=VectorIndexConfig(store="lance", backend="sqlite_vec")
    )
    try:
        memories = asyncio.run(store.list_memories())
        assert {memory.memory_id for memory in memories} == set(old_ids + new_ids)
        assert asyncio.run(reverted.indexed()) == 2
        # Single-copy embeddings (plan §10, L5b): the store carries no
        # vectors — read the re-embedded dim-6 vectors from the Lance table
        # (the vector store of record the default sqlite_vec engine
        # derives from).
        dim, rows = iter_lance_vectors(path)
        assert dim == 6
        vec_by_id = {memory_id: vector for memory_id, _p, _t, vector in rows}
        for memory in memories:
            vector = vec_by_id[memory.memory_id]
            assert len(vector) == 6
            hits = asyncio.run(reverted.search(vector, k=1))
            assert hits[0].memory_id == memory.memory_id
    finally:
        reverted.close()
        store.close()
