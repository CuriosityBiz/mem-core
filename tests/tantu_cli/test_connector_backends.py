"""Bound MCP/A2A memory operations use the selected real vector backend."""

from __future__ import annotations

import asyncio
import importlib.util
import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client
from tests.tantu_cli.test_a2a_connector import _connected, _send
from tests.tantu_cli.test_backend_integration import (
    configured_backend as configured_backend,
)

from tantu_cli.connectors.config import ConnectorSettings
from tantu_cli.connectors.mcp_server import build_mcp_server
from tantu_core.types import Hit, Scope
from tantu_core.vector.lancedb_index import LanceDBIndex
from tantu_core.vector.sqlite_vec_index import SqliteVecIndex


@pytest.mark.parametrize("protocol", ["mcp", "a2a"])
def test_bound_connectors_use_configured_backend(
    tmp_path: Path,
    configured_backend: str,
    protocol: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real protocol clients save, recall and fetch through both vector engines."""
    if protocol == "a2a" and importlib.util.find_spec("a2a") is None:
        if os.environ.get("TANTU_REQUIRE_A2A") == "1":
            pytest.fail("The required A2A test environment lacks its extra")
        pytest.skip("Optional A2A SDK is not installed")

    settings = ConnectorSettings(
        db=str(tmp_path / "connector.db"),
        provider="fake",
        project="connector-project",
        allow_write=True,
        transport="http" if protocol == "a2a" else "stdio",
    )
    content = "Verbatim connector memory: violet lighthouse. Café 東京."
    searches: list[tuple[Scope | None, list[str]]] = []
    adapter = LanceDBIndex if configured_backend == "lancedb" else SqliteVecIndex
    real_search = adapter.search

    async def observed_search(
        self: Any,
        query_embedding: list[float],
        *,
        k: int = 10,
        scope: Scope | None = None,
    ) -> list[Hit]:
        # Delegate unchanged to the real engine; observe that recall reaches it
        # instead of succeeding solely through FTS or an unrelated fallback.
        hits = await real_search(self, query_embedding, k=k, scope=scope)
        searches.append((scope, [hit.memory_id for hit in hits]))
        return hits

    monkeypatch.setattr(adapter, "search", observed_search)

    async def round_trip(
        send: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    ) -> str:
        request = {
            "operation": "save",
            "content": content,
            "source_uri": "fixture://connector-backend",
        }
        saved = await send(request)
        assert await send(request) == saved
        memory_id = saved["memory_ids"][0]
        recalled = await send({"operation": "recall", "query": content, "k": 1})
        assert recalled["project"] == settings.project
        assert [hit["memory_id"] for hit in recalled["results"]] == [memory_id]
        assert recalled["explanation"]["fused_order"] == [memory_id]
        assert recalled["explanation"]["vector_leg"][0]["memory_id"] == memory_id
        fetched = await send({"operation": "fetch", "memory_id": memory_id})
        assert fetched["content"] == content
        assert fetched["project"] == settings.project
        assert fetched["source_uri"] == "fixture://connector-backend"
        assert (await send({"operation": "status"}))["memories"] == 1
        return str(memory_id)

    async def check() -> str:
        if protocol == "a2a":
            async with _connected(settings) as (_, client, _):
                return await round_trip(lambda request: _send(client, request))
        async with Client(build_mcp_server(settings)) as client:

            async def send(request: dict[str, Any]) -> dict[str, Any]:
                arguments = dict(request)
                operation = arguments.pop("operation")
                result = await client.call_tool(f"tantu_{operation}", arguments)
                assert not result.is_error
                assert isinstance(result.data, dict)
                return result.data

            return await round_trip(send)

    memory_id = asyncio.run(check())
    assert searches == [(Scope(project=settings.project), [memory_id])]
    lance_path = Path(settings.db + ".lancedb")
    if configured_backend == "lancedb":
        import lancedb

        assert lance_path.is_dir()
        connection = lancedb.connect(str(lance_path))
        try:
            rows = connection.open_table("memories").to_arrow().to_pylist()
            assert len(rows) == 1
            assert rows[0]["memory_id"] == memory_id
            assert rows[0]["project"] == settings.project
        finally:
            connection.close()
    else:
        assert not lance_path.exists()
