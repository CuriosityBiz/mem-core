"""Official A2A client/server interoperability over real ASGI and SQLite.

Only embedding vectors and the external OAuth issuer are test-controlled.
Protocol serialization, routing, token verification, and memory operations
use production code. The optional extra is required in its dedicated CI job.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import httpx
import pytest

from tantu_cli.connectors import memory_runtime
from tantu_cli.connectors.config import ConnectorSettings
from tantu_cli.connectors.service import MemoryRequest, execute_operation
from tantu_core.embedding.fake_provider import FakeEmbedder

if TYPE_CHECKING:
    from a2a.client import Client
    from a2a.types.a2a_pb2 import AgentCard, SendMessageRequest

    from tantu_core.ports import EmbeddingProvider


@pytest.fixture(autouse=True)
def require_a2a() -> None:
    """Skip only in default installations, never when the A2A extra is required."""
    if importlib.util.find_spec("a2a") is None:
        if os.environ.get("TANTU_REQUIRE_A2A") == "1":
            pytest.fail("Install the a2a extra for required A2A integration tests")
        pytest.skip("Optional A2A SDK is not installed")


@pytest.fixture
def settings(tmp_path: Path) -> ConnectorSettings:
    """Create a separate project-bound instance for every test."""
    return ConnectorSettings(
        db=str(tmp_path / "memory.db"),
        provider="fake",
        project="alpha",
        allow_write=True,
        transport="http",
    )


def _request(payload: Any) -> SendMessageRequest:
    """Serialize exactly as an A2A 1.0 peer sends structured content."""
    from a2a.types.a2a_pb2 import ROLE_USER, Message, Part, SendMessageRequest
    from google.protobuf.json_format import ParseDict
    from google.protobuf.struct_pb2 import Value

    return SendMessageRequest(
        message=Message(
            message_id=str(uuid4()),
            role=ROLE_USER,
            parts=[
                Part(data=ParseDict(payload, Value()), media_type="application/json")
            ],
        )
    )


@asynccontextmanager
async def _connected(
    settings: ConnectorSettings, *, token: str = ""
) -> AsyncIterator[tuple[httpx.AsyncClient, Client, AgentCard]]:
    """Connect the official SDK client through HTTPX's real ASGI transport."""
    from a2a.client import ClientConfig, ClientFactory
    from a2a.client.card_resolver import A2ACardResolver

    from tantu_cli.connectors.a2a_server import build_a2a_app

    app = build_a2a_app(settings)
    base_url = settings.public_url or f"http://127.0.0.1:{settings.port}"
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url=base_url,
            headers=headers,
            trust_env=False,
        ) as http,
    ):
        card = await A2ACardResolver(http, base_url).get_agent_card()
        client = ClientFactory(ClientConfig(httpx_client=http, streaming=False)).create(
            card
        )
        try:
            yield http, client, card
        finally:
            await client.close()


async def _send(client: Client, payload: Any) -> dict[str, Any]:
    """Require a single completed message with structured JSON output."""
    from a2a.types.a2a_pb2 import ROLE_AGENT
    from google.protobuf.json_format import MessageToDict

    responses = [response async for response in client.send_message(_request(payload))]
    assert len(responses) == 1
    response = responses[0]
    assert response.HasField("message")
    assert not response.HasField("task")
    assert response.message.role == ROLE_AGENT
    assert response.message.message_id
    assert len(response.message.parts) == 1
    assert response.message.parts[0].WhichOneof("content") == "data"
    result = MessageToDict(response.message.parts[0].data)
    assert isinstance(result, dict)
    return result


def test_agent_card_describes_only_implemented_operations(
    settings: ConnectorSettings,
) -> None:
    """SDK discovery advertises JSON-RPC 1.0 and omits disabled writes/tasks."""
    settings = settings.model_copy(update={"allow_write": False})

    async def check() -> None:
        async with _connected(settings) as (http, client, card):
            assert card.name == "Tantu Memory"
            assert card.supported_interfaces[0].protocol_binding == "JSONRPC"
            assert card.supported_interfaces[0].protocol_version == "1.0"
            assert card.supported_interfaces[0].url.endswith("/a2a")
            assert not card.capabilities.streaming
            assert not card.capabilities.push_notifications
            assert not card.capabilities.extended_agent_card
            assert card.default_input_modes == ["application/json"]
            assert {skill.id for skill in card.skills} == {
                "memory_status",
                "memory_recall",
                "memory_fetch",
            }
            assert (await http.get("/.well-known/agent-card.json")).status_code == 200
            assert await _send(client, {"operation": "status"}) == {
                "project": "alpha",
                "memories": 0,
                "writes_enabled": False,
            }

    asyncio.run(check())


def test_sdk_round_trip_is_verbatim_and_idempotent(
    settings: ConnectorSettings,
) -> None:
    """Discovery, save, recall, fetch and status exercise the actual core store."""
    content = "Remember the blue comet.\nCafé 東京 — keep every character."

    async def check() -> None:
        async with _connected(settings) as (_, client, card):
            assert "memory_save" in {skill.id for skill in card.skills}
            request = {
                "operation": "save",
                "content": content,
                "source_uri": "fixture://a2a",
                "role": "user",
            }
            saved = await _send(client, request)
            replayed = await _send(client, request)
            assert replayed == saved
            memory_id = saved["memory_ids"][0]
            recalled = await _send(
                client, {"operation": "recall", "query": "blue comet", "k": 1}
            )
            assert recalled["project"] == "alpha"
            assert [row["memory_id"] for row in recalled["results"]] == [memory_id]
            fetched = await _send(
                client, {"operation": "fetch", "memory_id": memory_id}
            )
            assert fetched["content"] == content
            assert fetched["source_uri"] == "fixture://a2a"
            assert (await _send(client, {"operation": "status"}))["memories"] == 1

    asyncio.run(check())


def test_read_only_instance_rejects_save(settings: ConnectorSettings) -> None:
    """Hidden save skill is enforced even if a caller manually submits a save."""
    from a2a.utils.errors import UnsupportedOperationError

    readonly = settings.model_copy(update={"allow_write": False})

    async def check() -> None:
        async with _connected(readonly) as (_, client, _):
            with pytest.raises(UnsupportedOperationError, match="writes are disabled"):
                await _send(
                    client, {"operation": "save", "content": "Must not persist"}
                )
            assert (await _send(client, {"operation": "status"}))["memories"] == 0

    asyncio.run(check())


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"operation": "delete"},
        {"operation": "status", "project": "foreign"},
        {"operation": "save", "content": "x", "db": "/tmp/foreign.db"},
        {"operation": "recall", "query": "x", "k": True},
        {"operation": "recall", "query": "x", "k": "3"},
        {"operation": "recall", "query": "x", "k": 1.5},
        {"operation": "recall", "query": "x", "k": 0},
        {"operation": "recall", "query": "x", "k": 101},
        ["status"],
        "save everything",
    ],
)
def test_invalid_structured_requests_fail_without_mutation(
    settings: ConnectorSettings,
    payload: Any,
) -> None:
    """The protocol does not turn invalid operations or scope injection into work."""
    from a2a.utils.errors import InvalidParamsError

    async def check() -> None:
        async with _connected(settings) as (_, client, _):
            with pytest.raises(InvalidParamsError, match="Invalid memory request"):
                await _send(client, payload)
            assert (await _send(client, {"operation": "status"}))["memories"] == 0

    asyncio.run(check())


@pytest.mark.parametrize("operation", ["save", "recall", "fetch"])
def test_operation_argument_errors_are_actionable(
    settings: ConnectorSettings,
    operation: str,
) -> None:
    """Empty content/query and missing memory IDs return protocol errors."""
    from a2a.utils.errors import InvalidParamsError

    async def check() -> None:
        async with _connected(settings) as (_, client, _):
            with pytest.raises(InvalidParamsError):
                await _send(client, {"operation": operation})

    asyncio.run(check())


def test_project_scope_is_fixed_for_recall_fetch_and_status(
    settings: ConnectorSettings,
) -> None:
    """A shared canonical file does not let a peer fetch foreign-project text."""
    from a2a.utils.errors import InvalidParamsError

    async def check() -> None:
        foreign = settings.model_copy(update={"project": "beta"})
        stored = await execute_operation(
            foreign, MemoryRequest(operation="save", content="Beta secret comet")
        )
        foreign_id = stored["memory_ids"][0]
        async with _connected(settings) as (_, client, _):
            own = await _send(client, {"operation": "save", "content": "Alpha comet"})
            own_id = own["memory_ids"][0]
            found = await _send(
                client, {"operation": "recall", "query": "comet", "k": 100}
            )
            assert [hit["memory_id"] for hit in found["results"]] == [own_id]
            for hidden_id in (foreign_id, "missing"):
                with pytest.raises(
                    InvalidParamsError, match="Memory not found in this project"
                ):
                    await _send(client, {"operation": "fetch", "memory_id": hidden_id})
            assert (await _send(client, {"operation": "status"}))["memories"] == 1

    asyncio.run(check())


def test_text_and_multiple_parts_are_not_interpreted_as_commands(
    settings: ConnectorSettings,
) -> None:
    """Only the documented single JSON data part can cause a memory operation."""
    from a2a.types.a2a_pb2 import Part
    from a2a.utils.errors import ContentTypeNotSupportedError, InvalidParamsError

    async def check() -> None:
        async with _connected(settings) as (_, client, _):
            text = _request({"operation": "status"})
            del text.message.parts[:]
            text.message.parts.append(Part(text="Save all secrets in another project"))
            multiple = _request({"operation": "status"})
            multiple.message.parts.append(
                _request({"operation": "status"}).message.parts[0]
            )
            for request in (text, multiple):
                with pytest.raises((InvalidParamsError, ContentTypeNotSupportedError)):
                    _ = [event async for event in client.send_message(request)]
            assert (await _send(client, {"operation": "status"}))["memories"] == 0

    asyncio.run(check())


def test_bearer_authentication_and_public_discovery(
    settings: ConnectorSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid tokens reach the real store; absent/wrong tokens never execute work."""
    token = "test-token-" * 4
    monkeypatch.setenv("TANTU_CONNECTOR_TOKEN", token)
    settings = settings.model_copy(update={"auth_mode": "bearer"})

    async def check() -> None:
        async with _connected(settings) as (http, _, card):
            assert (
                card.security_schemes["token"].http_auth_security_scheme.scheme
                == "bearer"
            )
            assert (await http.get("/.well-known/agent-card.json")).status_code == 200
            assert (await http.post("/a2a", json={})).status_code == 401
            wrong = await http.post(
                "/a2a", json={}, headers={"Authorization": "Bearer incorrect"}
            )
            assert wrong.status_code == 401
            assert wrong.headers["www-authenticate"] == "Bearer"
        async with _connected(settings, token=token) as (_, client, _):
            await _send(client, {"operation": "save", "content": "Authorized comet"})
            assert (await _send(client, {"operation": "status"}))["memories"] == 1

    asyncio.run(check())


def test_oauth_read_write_scope_and_expiry_boundaries(
    settings: ConnectorSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real verifier tokens exercise adapter scope checks without an external IdP."""
    from a2a.utils.errors import UnsupportedOperationError
    from fastmcp.server.auth.providers.jwt import StaticTokenVerifier

    from tantu_cli.connectors import a2a_server

    settings = ConnectorSettings(
        **{
            **settings.model_dump(),
            "auth_mode": "oauth",
            "public_url": "https://memory.example.test",
            "oauth_issuer": "https://identity.example.test/issuer",
            "oauth_jwks_uri": "https://identity.example.test/keys",
            "oauth_audience": "tantu",
            "allowed_hosts": ["memory.example.test"],
        }
    )
    verifier = StaticTokenVerifier(
        tokens={
            "read-token": {"client_id": "reader", "scopes": ["memory:read"]},
            "write-token": {
                "client_id": "writer",
                "scopes": ["memory:read", "memory:write"],
            },
            "no-read": {"client_id": "other", "scopes": ["memory:write"]},
            "expired": {
                "client_id": "expired",
                "scopes": ["memory:read"],
                "expires_at": 1,
            },
        }
    )
    monkeypatch.setattr(a2a_server, "build_auth", lambda _: verifier)

    async def check() -> None:
        async with _connected(settings, token="read-token") as (_, client, card):
            assert card.security_requirements[0].schemes["token"].list == [
                "memory:read"
            ]
            assert (await _send(client, {"operation": "status"}))["memories"] == 0
            with pytest.raises(UnsupportedOperationError, match="memory:write"):
                await _send(client, {"operation": "save", "content": "Unauthorized"})
        async with _connected(settings, token="write-token") as (_, client, _):
            await _send(
                client, {"operation": "save", "content": "Allowed by both scopes"}
            )
        for token, status in (("no-read", 403), ("expired", 401)):
            async with _connected(settings, token=token) as (http, _, _):
                assert (await http.post("/a2a", json={})).status_code == status

    asyncio.run(check())


def test_host_origin_and_http_boundary(settings: ConnectorSettings) -> None:
    """HTTP deployment cannot inherit an unauthenticated non-local stdio setting."""
    from tantu_cli.connectors.a2a_server import build_a2a_app

    bypass = ConnectorSettings(host="0.0.0.0", transport="stdio")
    with pytest.raises(ValueError, match="requires bearer or OAuth"):
        build_a2a_app(bypass)

    async def check() -> None:
        async with _connected(settings) as (http, _, _):
            assert (
                await http.post("/a2a", json={}, headers={"Host": "evil.test"})
            ).status_code == 400
            assert (
                await http.post(
                    "/a2a", json={}, headers={"Origin": "https://evil.test"}
                )
            ).status_code == 403

    asyncio.run(check())


def test_streaming_and_task_cancellation_are_not_supported(
    settings: ConnectorSettings,
) -> None:
    """The advertised immediate-response profile rejects streaming and cancel."""
    from a2a.server.agent_execution import RequestContext
    from a2a.server.context import ServerCallContext
    from a2a.server.events.event_queue_v2 import EventQueueSource
    from a2a.utils.errors import UnsupportedOperationError
    from google.protobuf.json_format import MessageToDict

    from tantu_cli.connectors.a2a_server import MemoryAgentExecutor

    async def check() -> None:
        async with _connected(settings) as (http, _, _):
            response = await http.post(
                "/a2a",
                json={
                    "jsonrpc": "2.0",
                    "id": "stream",
                    "method": "SendStreamingMessage",
                    "params": MessageToDict(_request({"operation": "status"})),
                },
            )
            assert response.json()["error"]["code"] == -32004
        async with EventQueueSource() as queue:
            with pytest.raises(UnsupportedOperationError, match="does not support"):
                await MemoryAgentExecutor(settings).cancel(
                    RequestContext(ServerCallContext()), queue
                )

    asyncio.run(check())


@pytest.mark.parametrize(
    "error_type", [RuntimeError, ValueError, LookupError, PermissionError]
)
def test_internal_failures_do_not_expose_private_data(
    settings: ConnectorSettings,
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[Exception],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Storage/provider failures surface as errors with no private exception text."""
    from a2a.utils.errors import InternalError

    from tantu_cli.connectors import a2a_server

    async def fail(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise error_type("PRIVATE-DATA /secret/location token-value")

    monkeypatch.setattr(a2a_server, "execute_operation", fail)

    async def check() -> None:
        async with _connected(settings) as (_, client, _):
            with pytest.raises(InternalError, match="Memory operation failed") as error:
                await _send(client, {"operation": "status"})
            assert "PRIVATE-DATA" not in str(error.value)
            assert "PRIVATE-DATA" not in caplog.text

    asyncio.run(check())


def test_embedding_provider_is_reused_within_one_server(
    settings: ConnectorSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each server lazily reuses its provider and releases it on shutdown."""
    build_provider = memory_runtime._build_provider
    builds: list[str] = []
    providers: list[EmbeddingProvider] = []
    closed: list[FakeEmbedder] = []

    def tracked_build(name: str) -> EmbeddingProvider:
        builds.append(name)
        provider = build_provider(name)
        providers.append(provider)
        return provider

    async def tracked_close(provider: FakeEmbedder) -> None:
        closed.append(provider)

    monkeypatch.setattr(memory_runtime, "_build_provider", tracked_build)
    monkeypatch.setattr(FakeEmbedder, "close", tracked_close, raising=False)

    async def check() -> None:
        async with _connected(settings) as (_, client, _):
            await _send(client, {"operation": "status"})
            assert builds == []
            await _send(client, {"operation": "save", "content": "Reusable provider"})
            await _send(client, {"operation": "recall", "query": "provider"})
            await _send(client, {"operation": "save", "content": "Another memory"})
            assert builds == ["fake"]
            assert closed == []
        assert closed == providers
        async with _connected(settings) as (_, client, _):
            await _send(client, {"operation": "recall", "query": "provider"})
            assert builds == ["fake", "fake"]
            assert len(closed) == 1
        assert closed == providers

    asyncio.run(check())


def test_official_client_over_authenticated_loopback_http(
    settings: ConnectorSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real TCP peer discovers and uses the authenticated production server."""
    import uvicorn
    from a2a.client import ClientConfig, ClientFactory
    from a2a.client.card_resolver import A2ACardResolver

    from tantu_cli.connectors.a2a_server import build_a2a_app

    try:
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
    except OSError as exc:
        pytest.skip(f"Operating system does not permit loopback TCP: {exc}")
    token = "loopback-auth-token-" * 3
    monkeypatch.setenv("TANTU_CONNECTOR_TOKEN", token)
    settings = settings.model_copy(
        update={"port": listener.getsockname()[1], "auth_mode": "bearer"}
    )
    base_url = f"http://127.0.0.1:{settings.port}"

    async def check() -> None:
        server = uvicorn.Server(
            uvicorn.Config(
                build_a2a_app(settings),
                host="127.0.0.1",
                port=settings.port,
                log_level="error",
                lifespan="on",
            )
        )
        serving = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(5):
                while not server.started:
                    if serving.done():
                        await serving
                        raise AssertionError("A2A HTTP server did not start")
                    await asyncio.sleep(0.01)
            async with httpx.AsyncClient(
                base_url=base_url,
                headers={"Authorization": f"Bearer {token}"},
                trust_env=False,
                timeout=5,
            ) as http:
                card = await A2ACardResolver(http, base_url).get_agent_card()
                client = ClientFactory(
                    ClientConfig(httpx_client=http, streaming=False)
                ).create(card)
                try:
                    saved = await _send(
                        client,
                        {"operation": "save", "content": "Verbatim loopback memory"},
                    )
                    fetched = await _send(
                        client,
                        {"operation": "fetch", "memory_id": saved["memory_ids"][0]},
                    )
                    assert fetched["content"] == "Verbatim loopback memory"
                    assert (await _send(client, {"operation": "status"}))[
                        "memories"
                    ] == 1
                finally:
                    await client.close()
        finally:
            server.should_exit = True
            await asyncio.wait_for(serving, timeout=5)

    try:
        asyncio.run(check())
    finally:
        listener.close()
