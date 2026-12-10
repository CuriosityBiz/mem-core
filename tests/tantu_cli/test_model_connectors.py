"""Model protocol tests against real initialized MCP/core with mocked HTTP only."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastmcp import Client, FastMCP

from tantu_cli.connectors.config import ConnectorSettings
from tantu_cli.connectors.mcp_server import build_mcp_server
from tantu_cli.connectors.model_client import ModelConnectorError, run_model_turn


def _server(tmp_path: Path, *, allow_write: bool = True) -> FastMCP:
    """Build the real project-bound MCP server with deterministic embeddings."""
    return build_mcp_server(
        ConnectorSettings(
            db=str(tmp_path / "models.db"),
            project="model-tests",
            provider="fake",
            allow_write=allow_write,
        )
    )


def _call(name: str, arguments: Any, call_id: str = "call-1") -> dict[str, Any]:
    """Create a provider function call, retaining deliberately malformed inputs."""
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _chat(*calls: dict[str, Any], text: str | None = None) -> dict[str, Any]:
    """Create one OpenAI-compatible completion response."""
    message: dict[str, Any] = {"role": "assistant", "content": text}
    if calls:
        message["tool_calls"] = list(calls)
    return {
        "choices": [
            {"message": message, "finish_reason": "tool_calls" if calls else "stop"}
        ]
    }


@pytest.mark.parametrize("provider", ["Gemma4", "Qwen4", "Grok"])
def test_compatible_models_save_recall_fetch_through_real_mcp(
    tmp_path: Path, provider: str
) -> None:
    """Each model protocol executes a complete real save/recall/fetch chain."""
    requests: list[dict[str, Any]] = []
    text = "The project launch is Tuesday."
    prompt = f"Remember this and retrieve it: {text}"
    server = _server(tmp_path)

    @server.tool()
    async def tantu_delete_everything() -> str:
        raise AssertionError("An unrecognized tool must never be exposed or dispatched")

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test-key"
        assert body["model"] == "configured/model-id"
        advertised = {tool["function"]["name"] for tool in body["tools"]}
        assert advertised == {
            "tantu_status",
            "tantu_save",
            "tantu_recall",
            "tantu_fetch",
        }
        assert body["messages"][1]["content"] == prompt
        if len(requests) == 1:
            return httpx.Response(
                200, json=_chat(_call("tantu_save", json.dumps({"content": text})))
            )
        result = json.loads(body["messages"][-1]["content"])
        if len(requests) == 2:
            assert result["project"] == "model-tests"
            assert len(result["memory_ids"]) == 1
            return httpx.Response(
                200,
                json=_chat(
                    _call("tantu_recall", json.dumps({"query": text}), "call-2")
                ),
            )
        if len(requests) == 3:
            memory_id = result["results"][0]["memory_id"]
            return httpx.Response(
                200,
                json=_chat(
                    _call("tantu_fetch", json.dumps({"memory_id": memory_id}), "call-3")
                ),
            )
        assert result["content"] == text
        return httpx.Response(200, json=_chat(text="The launch is Tuesday."))

    async def exercise() -> None:
        async with (
            Client(server) as mcp,
            httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http,
        ):
            output = await run_model_turn(
                client_name=provider,
                base_url="https://model.example/v1",
                model="configured/model-id",
                prompt=prompt,
                mcp_client=mcp,
                api_key="test-key",
                http_client=http,
            )
            assert output["text"] == "The launch is Tuesday."
            assert output["rounds"] == 4
            assert [call["name"] for call in output["tool_calls"]] == [
                "tantu_save",
                "tantu_recall",
                "tantu_fetch",
            ]
            assert output["capture"] is False
            assert output["captured_memory_ids"] == []
            assert not http.is_closed
            status = await mcp.call_tool("tantu_status", {})
            assert status.data["memories"] == 1

    asyncio.run(exercise())


def test_claude_protocol_preserves_blocks_and_explicit_capture(tmp_path: Path) -> None:
    """Claude tool results and verbatim user/assistant capture use real MCP."""
    requests: list[dict[str, Any]] = []
    original_blocks = [
        {
            "type": "thinking",
            "thinking": "test fixture",
            "signature": "opaque-test-signature",
        },
        {"type": "tool_use", "id": "toolu-1", "name": "tantu_status", "input": {}},
    ]
    prompt = "  Save this user turn exactly.\n第二行  "
    final = "  The assistant response.\nA second line.  "

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        assert request.url.path == "/v1/messages"
        assert request.headers["x-api-key"] == "claude-test-key"
        assert request.headers["anthropic-version"] == "2026-10-21"
        assert body["max_tokens"] == 2048
        assert body["messages"][0]["content"] == prompt
        assert all("input_schema" in tool for tool in body["tools"])
        if len(requests) == 1:
            return httpx.Response(
                200, json={"content": original_blocks, "stop_reason": "tool_use"}
            )
        assert body["messages"][-2] == {"role": "assistant", "content": original_blocks}
        result_block = body["messages"][-1]["content"][0]
        assert result_block["type"] == "tool_result"
        assert result_block["tool_use_id"] == "toolu-1"
        assert result_block["is_error"] is False
        assert json.loads(result_block["content"])["memories"] == 0
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": final}],
                "stop_reason": "end_turn",
            },
        )

    async def exercise() -> None:
        async with (
            Client(_server(tmp_path)) as mcp,
            httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http,
        ):
            result = await run_model_turn(
                client_name="Claude",
                base_url="https://api.anthropic.com",
                model="configured-claude",
                prompt=prompt,
                mcp_client=mcp,
                api_key="claude-test-key",
                capture=True,
                http_client=http,
            )
            assert result["text"] == final
            assert result["capture"] is True
            assert len(result["captured_memory_ids"]) == 2
            fetched = [
                (await mcp.call_tool("tantu_fetch", {"memory_id": memory_id})).data
                for memory_id in result["captured_memory_ids"]
            ]
            assert [row["content"] for row in fetched] == [prompt, final]
            assert fetched[0]["source_uri"].endswith("/user")
            assert fetched[1]["source_uri"].endswith("/assistant")
            assert fetched[0]["source_uri"].startswith(
                "model://claude/configured-claude/"
            )

    asyncio.run(exercise())


def test_capture_is_off_and_requires_write_capability_when_selected(
    tmp_path: Path,
) -> None:
    """Read-only servers support ordinary turns and reject capture before HTTP."""
    requests = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(200, json=_chat(text="Plain answer"))

    async def exercise() -> None:
        async with (
            Client(_server(tmp_path, allow_write=False)) as mcp,
            httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http,
        ):
            options = dict(
                client_name="gemma4",
                base_url="http://localhost:8000/v1",
                model="local-model",
                prompt="Hello",
                mcp_client=mcp,
                http_client=http,
            )
            result = await run_model_turn(**options)
            assert result["capture"] is False
            assert (await mcp.call_tool("tantu_status", {})).data["memories"] == 0
            with pytest.raises(ModelConnectorError, match="writes enabled"):
                await run_model_turn(**options, capture=True)
            assert requests == 1

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "arguments", ["[]", "null", "{", '{"k": NaN}', {"query": "bad encoding"}]
)
def test_malformed_tool_arguments_never_dispatch(
    tmp_path: Path, arguments: Any
) -> None:
    """Untrusted model syntax is parsed as a JSON object and never executed."""
    response = _chat(_call("tantu_save", arguments))

    async def exercise() -> None:
        async with (
            Client(_server(tmp_path)) as mcp,
            httpx.AsyncClient(
                transport=httpx.MockTransport(
                    lambda request: httpx.Response(200, json=response)
                )
            ) as http,
        ):
            with pytest.raises(ModelConnectorError, match="JSON"):
                await run_model_turn(
                    client_name="qwen4",
                    base_url="http://localhost:8000/v1",
                    model="qwen",
                    prompt="test",
                    mcp_client=mcp,
                    http_client=http,
                )
            assert (await mcp.call_tool("tantu_status", {})).data["memories"] == 0

    asyncio.run(exercise())


def test_unknown_tool_fails_whole_round_before_valid_save(tmp_path: Path) -> None:
    """No earlier tool in a malformed batch can cause a partial write."""
    response = _chat(
        _call("tantu_save", '{"content":"should not be saved"}', "one"),
        _call("tantu_delete_everything", "{}", "two"),
    )

    async def exercise() -> None:
        async with (
            Client(_server(tmp_path)) as mcp,
            httpx.AsyncClient(
                transport=httpx.MockTransport(
                    lambda request: httpx.Response(200, json=response)
                )
            ) as http,
        ):
            with pytest.raises(ModelConnectorError, match="unknown Tantu tool"):
                await run_model_turn(
                    client_name="grok",
                    base_url="https://api.x.ai/v1",
                    model="grok",
                    prompt="test",
                    mcp_client=mcp,
                    http_client=http,
                )
            assert (await mcp.call_tool("tantu_status", {})).data["memories"] == 0

    asyncio.run(exercise())


def test_replayed_call_id_reuses_result_and_repeated_save_deduplicates(
    tmp_path: Path,
) -> None:
    """Transport/model replay does not dispatch the same write twice."""
    responses = [
        _chat(_call("tantu_save", '{"content":"Remember Tuesday"}', "same")),
        _chat(_call("tantu_save", '{"content":"Remember Tuesday"}', "same")),
        _chat(text="Remembered"),
    ]

    async def exercise() -> None:
        async with (
            Client(_server(tmp_path)) as mcp,
            httpx.AsyncClient(
                transport=httpx.MockTransport(
                    lambda request: httpx.Response(200, json=responses.pop(0))
                )
            ) as http,
        ):
            result = await run_model_turn(
                client_name="qwen4",
                base_url="http://localhost:8000/v1",
                model="qwen",
                prompt="Remember Tuesday",
                mcp_client=mcp,
                http_client=http,
            )
            assert [call["cached"] for call in result["tool_calls"]] == [False, True]
            assert (await mcp.call_tool("tantu_status", {})).data["memories"] == 1

    asyncio.run(exercise())


@pytest.mark.parametrize("mode", ["duplicate-in-batch", "changed-replay"])
def test_invalid_duplicate_call_ids_fail(tmp_path: Path, mode: str) -> None:
    """Duplicate identities cannot ambiguously dispatch different operations."""
    calls = [
        _call("tantu_status", "{}", "same"),
        _call("tantu_recall", '{"query":"different"}', "same"),
    ]
    responses = (
        [_chat(*calls)]
        if mode == "duplicate-in-batch"
        else [_chat(calls[0]), _chat(calls[1])]
    )

    async def exercise() -> None:
        async with (
            Client(_server(tmp_path)) as mcp,
            httpx.AsyncClient(
                transport=httpx.MockTransport(
                    lambda request: httpx.Response(200, json=responses.pop(0))
                )
            ) as http,
        ):
            with pytest.raises(ModelConnectorError, match=r"duplicate|reused"):
                await run_model_turn(
                    client_name="gemma4",
                    base_url="http://localhost:8000/v1",
                    model="gemma",
                    prompt="test",
                    mcp_client=mcp,
                    http_client=http,
                )

    asyncio.run(exercise())


def test_mcp_validation_failure_returns_tool_error_to_claude(tmp_path: Path) -> None:
    """The model sees a failed MCP result and can produce an honest final answer."""
    requests = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        body = json.loads(request.content)
        if requests == 1:
            return httpx.Response(
                200,
                json={
                    "stop_reason": "tool_use",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "id",
                            "name": "tantu_fetch",
                            "input": {"memory_id": "missing"},
                        }
                    ],
                },
            )
        assert body["messages"][-1]["content"][0]["is_error"] is True
        return httpx.Response(
            200,
            json={
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "That memory was not found."}],
            },
        )

    async def exercise() -> None:
        async with (
            Client(_server(tmp_path)) as mcp,
            httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http,
        ):
            result = await run_model_turn(
                client_name="claude",
                base_url="https://api.anthropic.com/v1",
                model="claude",
                prompt="Fetch",
                mcp_client=mcp,
                http_client=http,
            )
            assert result["tool_calls"][0]["is_error"] is True
            assert result["text"] == "That memory was not found."

    asyncio.run(exercise())


def test_loop_bound_prevents_unending_model_calls(tmp_path: Path) -> None:
    """Repeated tool requests terminate at the caller's explicit round bound."""
    requests = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(
            200, json=_chat(_call("tantu_status", "{}", str(requests)))
        )

    async def exercise() -> None:
        async with (
            Client(_server(tmp_path)) as mcp,
            httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http,
        ):
            with pytest.raises(ModelConnectorError, match="max_rounds=2"):
                await run_model_turn(
                    client_name="grok",
                    base_url="https://api.x.ai",
                    model="grok",
                    prompt="test",
                    mcp_client=mcp,
                    http_client=http,
                    max_rounds=2,
                )
            assert requests == 2

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "failure", ["unauthorized", "timeout", "bad-json", "truncated", "redirect"]
)
def test_provider_failures_are_actionable_without_secrets(
    tmp_path: Path, failure: str
) -> None:
    """Provider bodies and API keys never become user-facing exception text."""
    secret = "sensitive-test-api-key"

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.x.ai"
        if failure == "unauthorized":
            return httpx.Response(401, json={"error": secret})
        if failure == "timeout":
            raise httpx.ReadTimeout(secret, request=request)
        if failure == "bad-json":
            return httpx.Response(200, text=secret)
        if failure == "redirect":
            return httpx.Response(
                302, headers={"location": "https://untrusted.example"}
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"role": "assistant", "content": "partial"},
                    }
                ]
            },
        )

    async def exercise() -> None:
        async with (
            Client(_server(tmp_path)) as mcp,
            httpx.AsyncClient(
                transport=httpx.MockTransport(respond), follow_redirects=True
            ) as http,
        ):
            with pytest.raises(ModelConnectorError) as caught:
                await run_model_turn(
                    client_name="grok",
                    base_url="https://api.x.ai/v1",
                    model="grok",
                    prompt="test",
                    mcp_client=mcp,
                    api_key=secret,
                    http_client=http,
                )
            assert secret not in str(caught.value)

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "provider,url",
    [
        ("chatgpt", "https://api.openai.com/v1"),
        ("unknown", "https://example.com"),
        ("grok", "https://key:secret@example.com/v1"),
        ("grok", "https://@example.com/v1"),
        ("grok", "https://:@example.com/v1"),
        ("grok", "https://example.com?api_key=secret"),
    ],
)
def test_bad_product_or_endpoint_fails_before_model_request(
    tmp_path: Path, provider: str, url: str
) -> None:
    """Consumer ChatGPT is not treated as an OpenAI API credential or endpoint."""

    async def exercise() -> None:
        async with Client(_server(tmp_path)) as mcp:
            with pytest.raises(ModelConnectorError):
                await run_model_turn(
                    client_name=provider,
                    base_url=url,
                    model="model",
                    prompt="test",
                    mcp_client=mcp,
                )

    asyncio.run(exercise())
