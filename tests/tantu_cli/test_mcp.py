"""Tests for the tantu MCP server.

In-process fastmcp Client over FastMCPTransport — exercises the three
tools: tantu_status, tantu_recall, tantu_save.

Verifies:
* Exactly 3 tools registered.
* tantu_status on a tmp db returns counts.
* tantu_save → tantu_recall round-trip (fake provider).
* Graceful error responses (nonexistent db → "error: ..." string).
* No real model download (fake provider always in tests).
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastmcp import Client
from fastmcp.client.transports import FastMCPTransport

from tantu_cli.mcp import mcp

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


def test_list_tools_exactly_three(tmp_db: Path) -> None:
    """Exactly three tools are registered: status, recall, save."""

    async def _check() -> None:
        async with Client(FastMCPTransport(mcp)) as client:
            tools = await client.list_tools()
            tool_names = {t.name for t in tools}
            assert tool_names == {"tantu_status", "tantu_recall", "tantu_save"}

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
