"""Tests for the tantu MCP server.

In-process fastmcp Client over FastMCPTransport — exercises the four
tools: tantu_status, tantu_recall, tantu_save, tantu_fetch.

Verifies:
* Exactly 4 tools registered.
* tantu_status on a tmp db returns counts.
* tantu_save → tantu_recall round-trip (fake provider).
* tantu_fetch round-trip (save → fetch returns verbatim content).
* Graceful error responses (nonexistent db → "error: ..." string).
* No real model download (fake provider always in tests).
"""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from fastmcp import Client
from fastmcp.client.transports import FastMCPTransport

from tantu_cli.cli import _build_provider, _build_store
from tantu_cli.mcp import mcp
from tantu_core.config import get_settings
from tantu_core.storage.relational_store import RelationalStore
from tantu_core.types import Memory

# ---------------------------------------------------------------------------
# Fixture: tmp_path for database files
# ---------------------------------------------------------------------------


@pytest.fixture()
def tmp_db(tmp_path: Path) -> Path:
    """Return a path for a temporary database file."""
    return tmp_path / "tantu.db"


# ---------------------------------------------------------------------------
# Tool listing
# ---------------------------------------------------------------------------


def test_list_tools_exactly_four(tmp_db: Path) -> None:
    """Exactly four tools are registered: status, recall, save, fetch."""

    async def _check() -> None:
        async with Client(FastMCPTransport(mcp)) as client:
            tools = await client.list_tools()
            tool_names = {t.name for t in tools}
            assert tool_names == {
                "tantu_status",
                "tantu_recall",
                "tantu_save",
                "tantu_fetch",
            }

    asyncio.run(_check())


def test_fetch_round_trip(tmp_db: Path) -> None:
    """tantu_save then tantu_fetch: returns verbatim content."""

    async def _check() -> None:
        save_content = "How do I authenticate with the API?"
        async with Client(FastMCPTransport(mcp)) as client:
            # Save
            save_result = await client.call_tool(
                "tantu_save",
                {
                    "content": save_content,
                    "db": str(tmp_db),
                    "provider": "fake",
                    "project": "test",
                },
            )
            assert save_result.is_error is False, save_result.content
            saved_ids = [
                line.strip()
                for line in save_result.content[0].text.strip().split("\n")
                if line.strip()
            ]
            assert len(saved_ids) >= 1
            saved_id = saved_ids[0]

            # Fetch
            fetch_result = await client.call_tool(
                "tantu_fetch",
                {"memory_id": saved_id, "db": str(tmp_db)},
            )
            assert fetch_result.is_error is False
            text = fetch_result.content[0].text
            assert text == save_content

    asyncio.run(_check())


def test_fetch_via_recall_chain(tmp_db: Path) -> None:
    """tantu_save → tantu_recall → parse id → tantu_fetch: verbatim content."""

    async def _check() -> None:
        original = "You need to use an API key in the Authorization header."
        async with Client(FastMCPTransport(mcp)) as client:
            # Save
            save_result = await client.call_tool(
                "tantu_save",
                {
                    "content": original,
                    "db": str(tmp_db),
                    "provider": "fake",
                    "project": "test",
                },
            )
            assert save_result.is_error is False, save_result.content

            # Recall
            recall_result = await client.call_tool(
                "tantu_recall",
                {
                    "query": "authorization",
                    "db": str(tmp_db),
                    "provider": "fake",
                    "project": "test",
                },
            )
            assert recall_result.is_error is False
            recall_text = recall_result.content[0].text

            # Parse memory id from recall output: "1. {memory_id} score=..."
            first_line = recall_text.strip().split("\n")[0]
            prefix, _ = first_line.split(" score=")
            mem_id = prefix.split(". ", 1)[1]

            # Fetch
            fetch_result = await client.call_tool(
                "tantu_fetch",
                {"memory_id": mem_id, "db": str(tmp_db)},
            )
            assert fetch_result.is_error is False
            text = fetch_result.content[0].text
            assert text == original

    asyncio.run(_check())


def test_fetch_unknown_id(tmp_db: Path) -> None:
    """tantu_fetch with unknown memory_id returns an error string."""

    async def _check() -> None:
        async with Client(FastMCPTransport(mcp)) as client:
            result = await client.call_tool(
                "tantu_fetch",
                {"memory_id": "nonexistent-id-12345", "db": str(tmp_db)},
            )
            assert result.is_error is False
            text = result.content[0].text
            assert text.startswith("error: unknown memory id: nonexistent-id-12345")

    asyncio.run(_check())


def test_fetch_truncation(tmp_db: Path) -> None:
    """tantu_fetch truncates content when fetch_max_chars is set."""
    # Build long content exceeding 2048 chars.
    long_content = "A" * 3000

    async def _check() -> None:
        async with Client(FastMCPTransport(mcp)) as client:
            # Save long content
            save_result = await client.call_tool(
                "tantu_save",
                {
                    "content": long_content,
                    "db": str(tmp_db),
                    "provider": "fake",
                    "project": "test",
                },
            )
            assert save_result.is_error is False, save_result.content
            saved_ids = [
                line.strip()
                for line in save_result.content[0].text.strip().split("\n")
                if line.strip()
            ]
            assert len(saved_ids) >= 1
            saved_id = saved_ids[0]

            # Fetch with fetch_max_chars=2048 (from settings.yaml default)
            fetch_result = await client.call_tool(
                "tantu_fetch",
                {"memory_id": saved_id, "db": str(tmp_db)},
            )
            assert fetch_result.is_error is False
            text = fetch_result.content[0].text
            # Truncated: starts with first 2048 chars, ends with marker
            truncation_marker = "\n[content truncated, use fetch_max_chars to adjust]"
            assert text.startswith(long_content[:2048])
            assert text.endswith(truncation_marker)
            assert len(text) == 2048 + len(truncation_marker)

    asyncio.run(_check())


def test_fetch_no_truncation_when_none(
    tmp_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """tantu_fetch returns full content when fetch_max_chars is None."""
    long_content = "B" * 3000

    async def _check() -> None:
        async with Client(FastMCPTransport(mcp)) as client:
            # Save
            save_result = await client.call_tool(
                "tantu_save",
                {
                    "content": long_content,
                    "db": str(tmp_db),
                    "provider": "fake",
                    "project": "test",
                },
            )
            assert save_result.is_error is False, save_result.content
            saved_ids = [
                line.strip()
                for line in save_result.content[0].text.strip().split("\n")
                if line.strip()
            ]
            assert len(saved_ids) >= 1
            saved_id = saved_ids[0]

            # Fetch with fetch_max_chars=None → full content
            fetch_result = await client.call_tool(
                "tantu_fetch",
                {"memory_id": saved_id, "db": str(tmp_db)},
            )
            assert fetch_result.is_error is False
            text = fetch_result.content[0].text
            assert text == long_content
            assert "truncated" not in text

    # Patch get_settings to return a config with fetch_max_chars=None.
    from tantu_core.config import RetrievalConfig, Settings

    fake_settings = Settings(
        presets=get_settings().presets,
        active_preset=get_settings().active_preset,
        batch_size=get_settings().batch_size,
        cache_dir=get_settings().cache_dir,
        fusion=get_settings().fusion,
        retrieval=RetrievalConfig(k=3, fetch_max_chars=None),
        window_policy=get_settings().window_policy,
        chunk_cap=get_settings().chunk_cap,
        source_topics=get_settings().source_topics,
        default_topic=get_settings().default_topic,
    )

    monkeypatch.setattr("tantu_cli.mcp.get_settings", lambda: fake_settings)
    asyncio.run(_check())


def test_fetch_db_param(tmp_db: Path) -> None:
    """tantu_fetch against a custom db path works."""
    save_content = "Custom db test content"

    async def _check() -> None:
        async with Client(FastMCPTransport(mcp)) as client:
            # Save to custom db
            save_result = await client.call_tool(
                "tantu_save",
                {
                    "content": save_content,
                    "db": str(tmp_db),
                    "provider": "fake",
                    "project": "test",
                },
            )
            assert save_result.is_error is False, save_result.content
            saved_ids = [
                line.strip()
                for line in save_result.content[0].text.strip().split("\n")
                if line.strip()
            ]
            assert len(saved_ids) >= 1
            saved_id = saved_ids[0]

            # Fetch from the same custom db
            fetch_result = await client.call_tool(
                "tantu_fetch",
                {"memory_id": saved_id, "db": str(tmp_db)},
            )
            assert fetch_result.is_error is False
            text = fetch_result.content[0].text
            assert text == save_content

    asyncio.run(_check())


# ---------------------------------------------------------------------------
# tantu_status
# ---------------------------------------------------------------------------


def test_status_new_db(tmp_db: Path) -> None:
    """tantu_status on a fresh db reports zero counts."""

    async def _check() -> None:
        async with Client(FastMCPTransport(mcp)) as client:
            result = await client.call_tool("tantu_status", {"db": str(tmp_db)})
            assert result.is_error is False
            # Parse the text content
            text = result.content[0].text
            assert "memories: 0" in text
            assert "topics: 0" in text
            assert "strands: 0" in text
            assert str(tmp_db) in text
            assert "RelationalStore" in text

    asyncio.run(_check())


def test_status_after_ingest(tmp_db: Path) -> None:
    """tantu_status after tantu_save shows the saved memory."""

    async def _check() -> None:
        save_input = "How do I authenticate with the API?"
        async with Client(FastMCPTransport(mcp)) as client:
            # Save content
            save_result = await client.call_tool(
                "tantu_save",
                {
                    "content": save_input,
                    "db": str(tmp_db),
                    "provider": "fake",
                    "project": "test",
                },
            )
            assert save_result.is_error is False, save_result.content
            saved_ids = save_result.content[0].text.strip().split("\n")
            assert len(saved_ids) >= 1

            # Status should show at least 1 memory
            status_result = await client.call_tool("tantu_status", {"db": str(tmp_db)})
            assert status_result.is_error is False
            status_text = status_result.content[0].text
            mem_line = next(
                line
                for line in status_text.splitlines()
                if line.startswith("memories:")
            )
            mem_count = int(mem_line.split(":")[1].strip())
            assert mem_count >= 1

    asyncio.run(_check())


# ---------------------------------------------------------------------------
# tantu_recall
# ---------------------------------------------------------------------------


def test_recall_no_query(tmp_db: Path) -> None:
    """tantu_recall with empty query returns 'No query provided'."""

    async def _check() -> None:
        async with Client(FastMCPTransport(mcp)) as client:
            result = await client.call_tool(
                "tantu_recall",
                {"query": "", "db": str(tmp_db), "provider": "fake"},
            )
            assert result.is_error is False
            text = result.content[0].text
            assert "No query provided" in text

    asyncio.run(_check())


def test_recall_no_hits(tmp_db: Path) -> None:
    """tantu_recall on empty db returns 'No hits'."""

    async def _check() -> None:
        async with Client(FastMCPTransport(mcp)) as client:
            result = await client.call_tool(
                "tantu_recall",
                {"query": "hello", "db": str(tmp_db), "provider": "fake"},
            )
            assert result.is_error is False
            text = result.content[0].text
            assert "No hits" in text

    asyncio.run(_check())


def test_recall_round_trip(tmp_db: Path) -> None:
    """tantu_save then tantu_recall: the saved content appears in results."""

    async def _check() -> None:
        save_content = "You need to use an API key in the Authorization header."
        async with Client(FastMCPTransport(mcp)) as client:
            # Save
            save_result = await client.call_tool(
                "tantu_save",
                {
                    "content": save_content,
                    "db": str(tmp_db),
                    "provider": "fake",
                    "project": "test",
                },
            )
            assert save_result.is_error is False, save_result.content
            saved_ids = [
                line.strip()
                for line in save_result.content[0].text.strip().split("\n")
                if line.strip()
            ]
            assert len(saved_ids) >= 1, "Should have at least one memory id"
            saved_id = saved_ids[0]

            # Recall
            recall_result = await client.call_tool(
                "tantu_recall",
                {
                    "query": "authorization",
                    "db": str(tmp_db),
                    "provider": "fake",
                    "project": "test",
                },
            )
            assert recall_result.is_error is False
            recall_text = recall_result.content[0].text
            # The saved memory id should appear in the recall results
            assert saved_id in recall_text, (
                f"Saved id '{saved_id}' not found in recall output: {recall_text}"
            )

    asyncio.run(_check())


# ---------------------------------------------------------------------------
# Error handling — graceful, no tracebacks
# ---------------------------------------------------------------------------


def test_recall_nonexistent_db(tmp_db: Path) -> None:
    """tantu_recall on a nonexistent db creates it and returns 'No hits'.

    RelationalStore constructor creates the file and applies migrations,
    so a missing db is not an error — it's just empty.
    """

    async def _check() -> None:
        async with Client(FastMCPTransport(mcp)) as client:
            result = await client.call_tool(
                "tantu_recall",
                {
                    "query": "hello",
                    "db": str(tmp_db.parent / "nonexistent.db"),
                    "provider": "fake",
                },
            )
            # Graceful — tool creates the store and returns empty results.
            assert result.is_error is False
            text = result.content[0].text
            assert "No hits" in text

    asyncio.run(_check())


def test_save_nonexistent_db(tmp_db: Path) -> None:
    """tantu_save on a nonexistent db dir returns 'error: ...' string."""

    async def _check() -> None:
        async with Client(FastMCPTransport(mcp)) as client:
            result = await client.call_tool(
                "tantu_save",
                {
                    "content": "hello world",
                    "db": str(tmp_db.parent / "no_dir" / "db.sqlite"),
                    "provider": "fake",
                },
            )
            # Graceful error string
            assert result.is_error is False
            text = result.content[0].text
            assert text.startswith("error:")

    asyncio.run(_check())


def test_save_empty_content(tmp_db: Path) -> None:
    """tantu_save with empty content returns 'error: empty content'."""

    async def _check() -> None:
        async with Client(FastMCPTransport(mcp)) as client:
            result = await client.call_tool(
                "tantu_save",
                {
                    "content": "",
                    "db": str(tmp_db),
                    "provider": "fake",
                },
            )
            assert result.is_error is False
            text = result.content[0].text
            assert "empty content" in text

    asyncio.run(_check())


# ---------------------------------------------------------------------------
# Tool param defaults
# ---------------------------------------------------------------------------


def test_tool_default_params(tmp_db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Tools accept their default params (db="tantu.db", provider="config").

    tantu_status with no db param defaults to "tantu.db" (creates it
    if absent and returns zero counts — graceful).
    """
    # Isolate default tantu.db creation to tmp_path so it never
    # leaks into the repo root.
    monkeypatch.chdir(tmp_db.parent)

    async def _check() -> None:
        async with Client(FastMCPTransport(mcp)) as client:
            # tantu_status with no params — defaults to tantu.db
            result = await client.call_tool("tantu_status", {})
            assert result.is_error is False
            # tantu_status creates the db if it doesn't exist
            text = result.content[0].text
            assert "memories: 0" in text
            assert "RelationalStore" in text

    asyncio.run(_check())


# ---------------------------------------------------------------------------
# provider validation (N5)
# ---------------------------------------------------------------------------


def test_recall_invalid_provider(tmp_db: Path) -> None:
    """tantu_recall with an unknown provider returns a keyed error."""

    async def _check() -> None:
        async with Client(FastMCPTransport(mcp)) as client:
            result = await client.call_tool(
                "tantu_recall",
                {"query": "hello", "db": str(tmp_db), "provider": "bogus"},
            )
            text = result.content[0].text
            assert "Unknown provider: 'bogus'" in text
            assert "Use 'config' or 'fake'" in text

    asyncio.run(_check())


def test_save_invalid_provider(tmp_db: Path) -> None:
    """tantu_save with an unknown provider returns a keyed error."""

    async def _check() -> None:
        async with Client(FastMCPTransport(mcp)) as client:
            result = await client.call_tool(
                "tantu_save",
                {
                    "content": "hello",
                    "db": str(tmp_db),
                    "provider": "bogus",
                },
            )
            text = result.content[0].text
            assert "Unknown provider: 'bogus'" in text
            assert "Use 'config' or 'fake'" in text

    asyncio.run(_check())


# ---------------------------------------------------------------------------
# Project scoping — unscoped default (1.32)
# ---------------------------------------------------------------------------


def test_recall_unscoped_default(tmp_db: Path) -> None:
    """tantu_recall default (project="") searches all projects (regression guard).

    Saves memories in two projects (alpha, beta). Calling tantu_recall
    WITHOUT a project arg hits the "alpha" memory via unscoped default.
    Calling with explicit project="beta" excludes the alpha memory.
    """

    async def _check() -> None:
        async with Client(FastMCPTransport(mcp)) as client:
            # Save memory in project "alpha"
            save_alpha = await client.call_tool(
                "tantu_save",
                {
                    "content": "Alpha-only secret: the password is foobar.",
                    "db": str(tmp_db),
                    "provider": "fake",
                    "project": "alpha",
                },
            )
            assert save_alpha.is_error is False, save_alpha.content
            alpha_ids = [
                line.strip()
                for line in save_alpha.content[0].text.strip().split("\n")
                if line.strip()
            ]
            alpha_id = alpha_ids[0]

            # Save memory in project "beta"
            save_beta = await client.call_tool(
                "tantu_save",
                {
                    "content": "Beta-only secret: the password is bazqux.",
                    "db": str(tmp_db),
                    "provider": "fake",
                    "project": "beta",
                },
            )
            assert save_beta.is_error is False, save_beta.content
            beta_ids = [
                line.strip()
                for line in save_beta.content[0].text.strip().split("\n")
                if line.strip()
            ]
            beta_id = beta_ids[0]

            # Recall WITHOUT project arg → unscoped default → should hit BOTH
            recall_unscoped = await client.call_tool(
                "tantu_recall",
                {
                    "query": "password",
                    "db": str(tmp_db),
                    "provider": "fake",
                },
            )
            assert recall_unscoped.is_error is False
            unscoped_text = recall_unscoped.content[0].text
            assert alpha_id in unscoped_text, (
                f"Unscoped default missed alpha memory in: {unscoped_text}"
            )
            assert beta_id in unscoped_text, (
                f"Unscoped default missed beta memory in: {unscoped_text}"
            )

            # Recall with explicit project="beta" → should NOT hit alpha
            recall_beta = await client.call_tool(
                "tantu_recall",
                {
                    "query": "password",
                    "db": str(tmp_db),
                    "provider": "fake",
                    "project": "beta",
                },
            )
            assert recall_beta.is_error is False
            beta_text = recall_beta.content[0].text
            assert beta_id in beta_text, (
                f"Explicit project=beta missed beta memory in: {beta_text}"
            )
            assert alpha_id not in beta_text, (
                f"Explicit project=beta incorrectly matched alpha memory"
                f" in: {beta_text}"
            )

    asyncio.run(_check())


# ---------------------------------------------------------------------------
# Temporal recall — as_of / as_known_at threading
# ---------------------------------------------------------------------------


def test_recall_as_of(tmp_db: Path) -> None:
    """tantu_recall with as_of reaches the recall port: the temporal
    predicate is present in the output and filtering applies."""

    async def _check() -> None:
        content = "You need to use an API key in the Authorization header."
        async with Client(FastMCPTransport(mcp)) as client:
            # Save
            save_result = await client.call_tool(
                "tantu_save",
                {
                    "content": content,
                    "db": str(tmp_db),
                    "provider": "fake",
                    "project": "test",
                },
            )
            assert save_result.is_error is False, save_result.content
            mem_id = save_result.content[0].text.strip()

            # Patch the memory's event window via direct SQL (fixture isolation).
            store = RelationalStore(str(tmp_db))
            try:
                store._conn.execute(
                    "UPDATE memories SET event_from = ?, event_to = ?"
                    " WHERE memory_id = ?",
                    ("2024-01-01T00:00:00+00:00", "2024-06-01T00:00:00+00:00", mem_id),
                )
                store._conn.commit()
            finally:
                store.close()

            # Recall with as_of inside the window → hit + predicate line.
            inside = await client.call_tool(
                "tantu_recall",
                {
                    "query": "authorization",
                    "db": str(tmp_db),
                    "provider": "fake",
                    "as_of": "2024-03-01T00:00:00+00:00",
                },
            )
            assert inside.is_error is False, inside.content
            inside_text = inside.content[0].text
            assert mem_id in inside_text, f"expected hit inside window: {inside_text}"
            assert (
                "event_time_predicate: as_of=2024-03-01T00:00:00+00:00" in inside_text
            ), f"predicate missing: {inside_text}"

            # Recall with as_of outside the window → filtered out.
            outside = await client.call_tool(
                "tantu_recall",
                {
                    "query": "authorization",
                    "db": str(tmp_db),
                    "provider": "fake",
                    "as_of": "2024-09-01T00:00:00+00:00",
                },
            )
            assert outside.is_error is False, outside.content
            outside_text = outside.content[0].text
            assert mem_id not in outside_text, (
                f"expected patched memory filtered out: {outside_text}"
            )

            # No temporal args → memory still recalls (no behavior change).
            plain = await client.call_tool(
                "tantu_recall",
                {
                    "query": "authorization",
                    "db": str(tmp_db),
                    "provider": "fake",
                },
            )
            assert plain.is_error is False, plain.content
            plain_text = plain.content[0].text
            assert mem_id in plain_text, (
                f"plain recall lost memory after temporal calls: {plain_text}"
            )
            assert "predicate" not in plain_text, (
                f"plain recall must not emit predicate lines: {plain_text}"
            )

    asyncio.run(_check())


def test_history_recovers_original_outside_both_shortlists(tmp_db: Path) -> None:
    async def check() -> None:
        query = "deployment"
        provider = _build_provider("fake")
        (vector,) = await provider.embed_query([query])
        store, vec_idx, lex_idx = _build_store(tmp_db, len(vector))
        assert vec_idx is not None and lex_idx is not None
        original_content = "deployment " + "original procedure " * 60
        with closing(store), closing(vec_idx), closing(lex_idx):
            await store.upsert_topic("topic", "project", "Topic")
            for memory_id, content, embedding, event_from in (
                ("original", original_content, [-x for x in vector], None),
                (
                    "newer",
                    "deployment deployment deployment green",
                    vector,
                    "2026-07-01",
                ),
                ("decoy-1", "deployment decoy a a a", [1.0, *vector[1:]], "2026-07-02"),
                ("decoy-2", "deployment decoy b b b", [1.0, *vector[1:]], "2026-07-03"),
            ):
                await store.append(
                    Memory(
                        memory_id,
                        "project",
                        "topic",
                        content,
                        embedding,
                        memory_id,
                        "fake",
                        event_from=event_from,
                    )
                )
                await vec_idx.index_memory(memory_id, embedding)
            await store.add_strand("revision", "newer", "original", "supersedes")

            for hits in (
                await store.search_vectors(vector, k=4),
                await store.search_lexical(query, k=4),
            ):
                assert len(hits) == 4
                ids = [hit.memory_id for hit in hits]
                assert ids[0] == "newer"
                assert ids.index("original") >= 2  # recall with k=1 takes two per leg

        async with Client(FastMCPTransport(mcp)) as client:
            recall = await client.call_tool(
                "tantu_recall",
                {"query": query, "db": str(tmp_db), "provider": "fake", "k": 1},
            )
            assert "1. newer score=" in recall.content[0].text
            assert "original" not in recall.content[0].text
            fetch = await client.call_tool(
                "tantu_fetch",
                {"memory_id": "newer", "db": str(tmp_db), "history": True},
            )
            anchor, original = fetch.content[0].text.split("\n\n")
            assert "memory_id: newer\nlink_type: self\ndirection: anchor" in anchor
            assert original.startswith(
                "memory_id: original\nlink_type: supersedes\ndirection: predecessor\n"
                "strand_id: revision\nevent_from: null\nevent_to: null\ncreated_at: "
            )
            assert original.endswith(original_content)

    asyncio.run(check())


def test_history_cycle_dangling_and_chronological_order(tmp_db: Path) -> None:
    async def check() -> None:
        with closing(RelationalStore(str(tmp_db))) as store:
            await store.upsert_topic("topic", "project", "Topic")
            for memory_id, event_from, created_at in (
                ("anchor", "2026-07-01T03:00:00+04:00", "2026-07-03"),
                ("older", "2026-06-26", "2026-07-01"),
                ("successor-a", "2026-07-01", "2026-07-01"),
                ("successor-b", "2026-07-01", "2026-07-01"),
                ("unrelated", None, "2026-07-02"),
                ("successor-c", "2026-07-01", "2026-06-30"),
            ):
                await store.append(
                    Memory(
                        memory_id,
                        "project",
                        "topic",
                        "x" * 2100,
                        [1.0],
                        memory_id,
                        "fake",
                        event_from=event_from,
                        created_at=created_at,
                    )
                )
            for strand, source, target in (
                ("01-before", "anchor", "older"),
                ("02-after", "successor-b", "anchor"),
                ("03-after", "successor-a", "anchor"),
                ("04-after", "successor-c", "successor-a"),
                ("05-cycle", "older", "successor-b"),
                ("06-duplicate", "anchor", "older"),
            ):
                await store.add_strand(strand, source, target, "supersedes")
            await store.add_strand("ignored", "anchor", "unrelated", "near")

        with closing(sqlite3.connect(tmp_db)) as conn, conn:
            conn.execute(
                "INSERT INTO strands(strand_id, source_id, target_id, link_type)"
                " VALUES ('broken', 'older', 'missing', 'supersedes')"
            )

        async with Client(FastMCPTransport(mcp)) as client:
            result = await client.call_tool(
                "tantu_fetch",
                {"memory_id": "anchor", "db": str(tmp_db), "history": True},
            )
            output = result.content[0].text
            assert [
                line for line in output.splitlines() if line.startswith("memory_id:")
            ] == [
                f"memory_id: {memory_id}"
                for memory_id in (
                    "older",
                    "anchor",
                    "successor-c",
                    "successor-a",
                    "successor-b",
                )
            ]
            assert "direction: successor\nstrand_id: 02-after" in output
            assert (
                "[dangling supersedes link: strand_id=broken, memory_id=missing]"
                in output
            )
            assert (
                output.count("[content truncated, use fetch_max_chars to adjust]") == 5
            )
            assert "x" * 2049 not in output
            missing = await client.call_tool(
                "tantu_fetch",
                {"memory_id": "missing", "db": str(tmp_db), "history": True},
            )
            assert missing.content[0].text == "error: unknown memory id: missing"

    asyncio.run(check())


@pytest.mark.parametrize(
    ("anchor_content_length", "extra_versions"), [(256, 0), (3000, 127)]
)
def test_history_budget_includes_anchor_and_markers(
    tmp_db: Path,
    monkeypatch: pytest.MonkeyPatch,
    anchor_content_length: int,
    extra_versions: int,
) -> None:
    settings = get_settings()
    settings = settings.model_copy(
        update={
            "retrieval": settings.retrieval.model_copy(
                update={"fetch_max_chars": None, "fetch_history_max_chars": 2048}
            )
        }
    )
    monkeypatch.setattr("tantu_cli.mcp.get_settings", lambda: settings)

    async def check() -> None:
        with closing(RelationalStore(str(tmp_db))) as store:
            await store.upsert_topic("topic", "project", "Topic")
            for memory_id, content, date in (
                ("older", "o" * 1800, "2026-07-01"),
                ("anchor", "a" * anchor_content_length, None),
            ):
                await store.append(
                    Memory(
                        memory_id,
                        "project",
                        "topic",
                        content,
                        [1.0],
                        memory_id,
                        "fake",
                        event_from=date,
                    )
                )
            await store.add_strand("revision", "anchor", "older", "supersedes")
            for version in range(extra_versions):
                memory_id = f"version-{version}"
                await store.append(
                    Memory(
                        memory_id,
                        "project",
                        "topic",
                        "other version",
                        [1.0],
                        memory_id,
                        "fake",
                    )
                )
                await store.add_strand(memory_id, "anchor", memory_id, "supersedes")

        async with Client(FastMCPTransport(mcp)) as client:
            result = await client.call_tool(
                "tantu_fetch",
                {"memory_id": "anchor", "db": str(tmp_db), "history": True},
            )
            output = result.content[0].text
            assert len(output) <= 2048
            assert output.startswith(
                "memory_id: anchor\nlink_type: self\ndirection: anchor"
            )
            assert "memory_id: older" not in output
            assert output.endswith("[history truncated: response character limit]")
            assert ("[history truncated: 128-entry limit]" in output) == bool(
                extra_versions
            )

    asyncio.run(check())


# ---------------------------------------------------------------------------
# Cache eviction order (LRU move-to-end on hit)
# ---------------------------------------------------------------------------


def test_cache_eviction_order_lru(tmp_path: Path) -> None:
    """Cache eviction removes LEAST recently used, not FIFO.

    Fills the cache with 9 distinct (db, dim) keys (cap 8).
    Re-accesses key 1 (moving it to end/MRU). Inserts key 9.
    Key 1 survives; key 2 (never re-accessed) is evicted.
    """

    async def _check() -> None:
        from tantu_cli.mcp import (
            _cache_build_store_async,
            _store_cache,
            cache_clear,
        )

        provider = _build_provider("fake")
        dim = await provider.dim()

        cache_clear()
        try:
            # Create 9 distinct databases.
            db_paths = [str(tmp_path / f"test_{i}.db") for i in range(1, 10)]

            # Build keys 1..8 to fill the cache to capacity.
            for db_path in db_paths[:8]:
                await _cache_build_store_async(db_path, dim)

            # Cache is now full with keys 1..8.
            assert len(_store_cache) == 8

            # Verify key 1 (db_paths[0]) is at the head (oldest insertion).
            oldest_key = next(iter(_store_cache))
            assert db_paths[0] in oldest_key[0]

            # Re-access key 1 → moves to end (MRU). Now key 2 is at head.
            await _cache_build_store_async(db_paths[0], dim)
            oldest_key = next(iter(_store_cache))
            assert db_paths[1] in oldest_key[0], (
                f"Expected key 2 at head after re-access, got {oldest_key}"
            )

            # Insert key 9 → should evict key 2 (now LRU/head).
            await _cache_build_store_async(db_paths[8], dim)

            # Assert: key 1 survives (was re-accessed), key 2 is evicted.
            key1 = (db_paths[0], dim)
            key2 = (db_paths[1], dim)
            assert key1 in _store_cache, (
                f"Key 1 should survive (was re-accessed). Cache keys: "
                f"{[k[0] for k in _store_cache.keys()]}"
            )
            assert key2 not in _store_cache, (
                f"Key 2 should be evicted (LRU). Cache keys: "
                f"{[k[0] for k in _store_cache.keys()]}"
            )
        finally:
            cache_clear()

    asyncio.run(_check())
