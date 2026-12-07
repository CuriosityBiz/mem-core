"""Opt-in, unmocked provider checks; default CI never makes model API calls.

Set TANTU_RUN_LIVE=1 and the documented provider-specific environment variables.
These tests use synthetic memory in a temporary database and fake embeddings;
they validate live tool calling, not semantic retrieval quality or chat products.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from uuid import uuid4

import pytest
from fastmcp import Client

from tantu_cli.connectors.config import ConnectorSettings
from tantu_cli.connectors.mcp_server import build_mcp_server
from tantu_cli.connectors.model_client import run_model_turn

pytestmark = pytest.mark.skipif(
    os.environ.get("TANTU_RUN_LIVE") != "1",
    reason="Live provider verification requires explicit TANTU_RUN_LIVE=1",
)


@pytest.mark.parametrize(
    "client_name,prefix,key_env,requires_key",
    [
        ("gemma4", "GEMMA", "GEMMA_API_KEY", False),
        ("qwen4", "QWEN", "QWEN_API_KEY", False),
        ("grok", "GROK", "XAI_API_KEY", True),
        ("claude", "CLAUDE", "ANTHROPIC_API_KEY", True),
    ],
)
def test_live_model_memory_round_trip(
    tmp_path: Path,
    client_name: str,
    prefix: str,
    key_env: str,
    requires_key: bool,
) -> None:
    """The configured real model must call save, recall and fetch successfully."""
    base_url = os.environ.get(f"{prefix}_BASE_URL", "")
    model = os.environ.get(f"{prefix}_MODEL_ID", "")
    api_key = os.environ.get(key_env, "")
    missing = []
    if not base_url:
        missing.append(f"{prefix}_BASE_URL")
    if not model:
        missing.append(f"{prefix}_MODEL_ID")
    if requires_key and not api_key:
        missing.append(key_env)
    if missing:
        pytest.skip("Live configuration missing: " + ", ".join(missing))

    settings = ConnectorSettings(
        db=str(tmp_path / "live-synthetic.db"),
        project="live-synthetic",
        provider="fake",
        allow_write=True,
    )
    marker = f"Synthetic connector verification {uuid4().hex}"

    async def check() -> None:
        async with Client(build_mcp_server(settings)) as client:
            result = await run_model_turn(
                client_name=client_name,
                base_url=base_url,
                model=model,
                api_key=api_key,
                prompt=(
                    "I authorize storing exactly this synthetic memory: "
                    f"{marker}\n"
                    "Call tantu_save with that exact text, then tantu_recall "
                    "with the same text, then tantu_fetch with the saved ID. "
                    "Use all three tools before answering with the fetched text."
                ),
                mcp_client=client,
            )
            successful = {
                call["name"] for call in result["tool_calls"] if not call["is_error"]
            }
            assert {"tantu_save", "tantu_recall", "tantu_fetch"} <= successful
            recalled = await client.call_tool("tantu_recall", {"query": marker})
            assert recalled.data["results"]
            fetched = await client.call_tool(
                "tantu_fetch",
                {"memory_id": recalled.data["results"][0]["memory_id"]},
            )
            assert fetched.data["content"] == marker

    asyncio.run(check())
