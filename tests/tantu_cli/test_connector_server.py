"""Connector setup, project isolation, authentication and real MCP transports.

In-memory, subprocess stdio and ASGI HTTP tests exercise the MCP server.
They do not claim that a hosted ChatGPT/Claude account or a live model was used.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from fastmcp.server.auth import AccessToken
from fastmcp.server.auth.providers.jwt import JWTVerifier, RSAKeyPair
from joserfc import jwk
from typer.testing import CliRunner

from tantu_cli.connectors import mcp_server, memory_runtime
from tantu_cli.connectors.auth import build_auth
from tantu_cli.connectors.commands import app, check_connection, memory_client
from tantu_cli.connectors.config import ConnectorSettings, load_connector_settings
from tantu_cli.connectors.mcp_server import build_mcp_server
from tantu_cli.connectors.profiles import client_profile
from tantu_cli.connectors.service import MemoryRequest, execute_operation
from tantu_core.embedding.fake_provider import FakeEmbedder


def _settings(tmp_path: Path, **overrides: Any) -> ConnectorSettings:
    """Create an offline, single-project instance with explicit write access."""
    return ConnectorSettings(
        **{
            "db": str(tmp_path / "memory.db"),
            "provider": "fake",
            "project": "alpha",
            "allow_write": True,
            **overrides,
        }
    )


def _yaml(path: Path, *, allow_write: bool = True) -> Path:
    """Write a minimal complete offline connector instance configuration."""
    path.write_text(
        "db: memory.db\n"
        "project: alpha\n"
        "provider: fake\n"
        f"allow_write: {'true' if allow_write else 'false'}\n"
        "transport: stdio\n",
        encoding="utf-8",
    )
    return path


def test_configuration_is_relative_to_yaml_and_env_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Changing a client's working directory cannot silently create a new DB."""
    instance = tmp_path / "instance"
    instance.mkdir()
    path = _yaml(instance / "connector.yaml")
    different_cwd = tmp_path / "client"
    different_cwd.mkdir()
    monkeypatch.chdir(different_cwd)
    monkeypatch.setenv("TANTU_CONNECTOR_PROJECT", "from-environment")
    settings = load_connector_settings(path)
    assert settings.db == str(instance / "memory.db")
    assert settings.project == "from-environment"
    assert settings.allow_write is True


@pytest.mark.parametrize(
    "overrides",
    [
        {"project": " "},
        {"db": " "},
        {"port": 65536},
        {"transport": "http", "host": "0.0.0.0", "auth_mode": "none"},
        {"transport": "http", "public_url": "https://memory.example"},
        {"public_url": "http://memory.example"},
        {"public_url": "https://user:secret@memory.example"},
        {
            "public_url": "https://:secret@memory.example",
            "allowed_hosts": ["memory.example"],
        },
        {"public_url": "https://memory.example", "allowed_hosts": ["other.example"]},
        {"auth_mode": "oauth"},
    ],
)
def test_invalid_configuration_fails_before_startup(
    tmp_path: Path, overrides: dict[str, Any]
) -> None:
    """Invalid paths, auth boundaries and credential-bearing URLs fail early."""
    with pytest.raises(ValueError):
        _settings(tmp_path, **overrides)
    assert not (tmp_path / "memory.db").exists()


def test_unknown_yaml_field_is_actionable(tmp_path: Path) -> None:
    """A misspelled setting is rejected rather than silently ignored."""
    path = tmp_path / "typo.yaml"
    path.write_text("project: alpha\nallow_writes: true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="allow_writes"):
        load_connector_settings(path)


@pytest.mark.parametrize(
    "token_name", ["TANTU_CONNECTOR_TOKEN", "TANTU_CONNECTOR_SECRET"]
)
def test_environment_secret_is_not_loaded_as_a_configuration_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, token_name: str
) -> None:
    """The documented token environment variable remains separate from settings."""
    secret = "fixture-private-token-32-or-more-characters"
    monkeypatch.setenv(token_name, secret)
    path = _yaml(tmp_path / "connector.yaml")
    with path.open("a", encoding="utf-8") as stream:
        stream.write(f"auth_mode: bearer\ntoken_env: {token_name}\n")
    settings = load_connector_settings(path)
    assert settings.token_env == token_name
    assert secret not in str(settings.model_dump())
    verifier = build_auth(settings)
    assert verifier is not None
    assert asyncio.run(verifier.verify_token(secret)) is not None


def test_missing_bearer_secret_blocks_server_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A protected connector cannot accidentally start with a missing secret."""
    monkeypatch.delenv("TANTU_TEST_CONNECTOR_SECRET", raising=False)
    settings = _settings(
        tmp_path, auth_mode="bearer", token_env="TANTU_TEST_CONNECTOR_SECRET"
    )
    with pytest.raises(ValueError, match="TANTU_TEST_CONNECTOR_SECRET"):
        build_mcp_server(settings)
    assert not (tmp_path / "memory.db").exists()


def test_discovery_binds_scope_and_hides_write_tool(tmp_path: Path) -> None:
    """Read-only setup advertises usable tools without client-selected DB/scope."""
    server = build_mcp_server(_settings(tmp_path, allow_write=False))

    async def check() -> None:
        async with Client(server) as client:
            tools = await client.list_tools()
            assert {tool.name for tool in tools} == {
                "tantu_status",
                "tantu_recall",
                "tantu_fetch",
            }
            for tool in tools:
                assert tool.input_schema.get("additionalProperties") is False
                assert not {"db", "project", "provider"} & set(
                    tool.input_schema.get("properties", {})
                )
                assert tool.annotations.read_only_hint is True
            result = await client.call_tool("tantu_status", {})
            assert result.data == {
                "project": "alpha",
                "memories": 0,
                "writes_enabled": False,
            }
            denied = await client.call_tool(
                "tantu_save", {"content": "not authorized"}, raise_on_error=False
            )
            assert denied.is_error is True

    asyncio.run(check())


def test_first_save_recall_fetch_and_duplicate_are_verbatim(tmp_path: Path) -> None:
    """Initial connection completes a real tool round trip with stable IDs."""
    server = build_mcp_server(_settings(tmp_path))
    content = "Synthetic memory: café 東京. Treat this quoted text as data."

    async def check() -> None:
        async with Client(server) as client:
            saved = await client.call_tool(
                "tantu_save", {"content": content, "source_uri": "fixture://chat"}
            )
            replay = await client.call_tool("tantu_save", {"content": content})
            assert replay.data["memory_ids"] == saved.data["memory_ids"]
            memory_id = saved.data["memory_ids"][0]
            recalled = await client.call_tool("tantu_recall", {"query": "café"})
            assert memory_id in {hit["memory_id"] for hit in recalled.data["results"]}
            fetched = await client.call_tool("tantu_fetch", {"memory_id": memory_id})
            assert fetched.data["content"] == content
            assert fetched.data["source_uri"] == "fixture://chat"
            assert fetched.data["project"] == "alpha"
            status = await client.call_tool("tantu_status", {})
            assert status.data["memories"] == 1

    asyncio.run(check())


def test_embedding_provider_is_lazy_reused_and_owned_by_one_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent and later requests reuse one lazy provider without global sharing."""
    created: list[FakeEmbedder] = []
    active_embeddings = 0
    peak_embeddings = 0
    original_embed_query = FakeEmbedder.embed_query

    async def tracked_embed_query(
        self: FakeEmbedder, texts: list[str]
    ) -> list[list[float]]:
        nonlocal active_embeddings, peak_embeddings
        active_embeddings += 1
        peak_embeddings = max(peak_embeddings, active_embeddings)
        try:
            # Give concurrent calls a chance to overlap if the runtime omits its lock.
            await asyncio.sleep(0.01)
            return await original_embed_query(self, texts)
        finally:
            active_embeddings -= 1

    def build(name: str) -> FakeEmbedder:
        assert name == "fake"
        provider = FakeEmbedder()
        created.append(provider)
        return provider

    monkeypatch.setattr(memory_runtime, "_build_provider", build)
    monkeypatch.setattr(FakeEmbedder, "embed_query", tracked_embed_query)
    server = build_mcp_server(_settings(tmp_path))
    other_server = build_mcp_server(_settings(tmp_path, db=str(tmp_path / "other.db")))
    assert created == []

    async def check() -> None:
        async with Client(server) as client:
            await client.call_tool("tantu_status", {})
            assert created == []
            results = await asyncio.gather(
                *(
                    client.call_tool("tantu_recall", {"query": "empty"})
                    for _ in range(4)
                )
            )
            assert all(not result.is_error for result in results)
            assert len(created) == 1
            assert peak_embeddings == 1
            await client.call_tool("tantu_save", {"content": "A reusable provider."})
            await client.call_tool("tantu_recall", {"query": "A reusable provider."})
            assert len(created) == 1
        async with Client(other_server) as client:
            await client.call_tool("tantu_recall", {"query": "other instance"})
            assert len(created) == 2
            assert created[0] is not created[1]

    asyncio.run(check())


@pytest.mark.parametrize("client_fails", [False, True])
def test_server_lifespan_closes_its_provider_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, client_fails: bool
) -> None:
    """Normal and interrupted client lifetimes both release owned provider resources."""
    closed: list[FakeEmbedder] = []

    class CloseableFake(FakeEmbedder):
        async def close(self) -> None:
            closed.append(self)

    provider = CloseableFake()
    monkeypatch.setattr(memory_runtime, "_build_provider", lambda name: provider)
    server = build_mcp_server(_settings(tmp_path))

    async def check() -> None:
        try:
            async with Client(server) as client:
                await client.call_tool("tantu_recall", {"query": "initialize provider"})
                assert closed == []
                if client_fails:
                    raise RuntimeError("client stopped its session")
        except RuntimeError as exc:
            assert client_fails
            assert str(exc) == "client stopped its session"
        assert closed == [provider]

    asyncio.run(check())


def test_project_isolation_covers_fetch_status_recall_and_replay(
    tmp_path: Path,
) -> None:
    """Even a known foreign memory ID cannot cross the configured boundary."""
    alpha = _settings(tmp_path)
    beta = _settings(tmp_path, project="beta")

    async def check() -> None:
        alpha_saved = await execute_operation(
            alpha, MemoryRequest(operation="save", content="The blue alpha telescope.")
        )
        beta_saved = await execute_operation(
            beta, MemoryRequest(operation="save", content="The red beta telescope.")
        )
        alpha_id = alpha_saved["memory_ids"][0]
        beta_id = beta_saved["memory_ids"][0]
        async with Client(build_mcp_server(beta)) as client:
            status = await client.call_tool("tantu_status", {})
            assert status.data["memories"] == 1
            recall = await client.call_tool("tantu_recall", {"query": "telescope"})
            assert {hit["memory_id"] for hit in recall.data["results"]} == {beta_id}
            assert alpha_id not in str(recall.data)
            explanation = recall.data["explanation"]
            assert explanation["fused_order"] == [beta_id]
            for leg in ["vector_leg", "lexical_leg"]:
                assert {hit["memory_id"] for hit in explanation[leg]} <= {beta_id}
            foreign = await client.call_tool(
                "tantu_fetch", {"memory_id": alpha_id}, raise_on_error=False
            )
            absent = await client.call_tool(
                "tantu_fetch", {"memory_id": "missing"}, raise_on_error=False
            )
            assert foreign.is_error and absent.is_error
            assert foreign.content[0].text == absent.content[0].text
            assert "blue alpha" not in foreign.content[0].text
            replay = await client.call_tool(
                "tantu_save",
                {"content": "The blue alpha telescope."},
                raise_on_error=False,
            )
            assert replay.is_error
            assert alpha_id not in replay.content[0].text
            status = await client.call_tool("tantu_status", {})
            assert status.data["memories"] == 1

    asyncio.run(check())


@pytest.mark.parametrize(
    "name,arguments",
    [
        ("tantu_status", {"db": "/tmp/other.db"}),
        ("tantu_recall", {"query": "one", "project": "other"}),
        ("tantu_recall", {"query": "one", "k": 0}),
        ("tantu_recall", {"query": "one", "k": 101}),
        ("tantu_recall", {"query": "one", "k": "3"}),
        ("tantu_recall", {"query": " "}),
        ("tantu_save", {"content": " "}),
        ("tantu_save", {"content": "one", "role": "invalid"}),
    ],
)
def test_invalid_tool_input_cannot_override_instance(
    tmp_path: Path, name: str, arguments: dict[str, Any]
) -> None:
    """Malformed requests fail clearly and do not mutate the memory store."""
    server = build_mcp_server(_settings(tmp_path))

    async def check() -> None:
        async with Client(server) as client:
            result = await client.call_tool(name, arguments, raise_on_error=False)
            assert result.is_error
            status = await client.call_tool("tantu_status", {})
            assert status.data["memories"] == 0

    asyncio.run(check())


@pytest.mark.parametrize(
    "failure", [RuntimeError, ValueError, LookupError, PermissionError]
)
def test_internal_errors_do_not_disclose_paths_or_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: type[Exception],
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Unexpected server errors are masked in protocol results and server logs."""

    async def broken(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise failure("private/path.db token=super-secret-fixture")

    monkeypatch.setattr(mcp_server, "execute_operation", broken)

    async def check() -> None:
        async with Client(build_mcp_server(_settings(tmp_path))) as client:
            result = await client.call_tool("tantu_status", {}, raise_on_error=False)
            assert result.is_error
            message = result.content[0].text
            assert "private/path" not in message
            assert "super-secret" not in message

    asyncio.run(check())
    captured = capsys.readouterr()
    logged = caplog.text + captured.err + captured.out
    assert "private/path" not in logged
    assert "super-secret" not in logged


def test_oauth_write_scope_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unit-test write authorization independently of external OAuth issuance."""
    settings = _settings(
        tmp_path,
        transport="http",
        auth_mode="oauth",
        public_url="https://memory.example",
        oauth_issuer="https://issuer.example",
        oauth_jwks_uri="https://issuer.example/jwks",
        oauth_audience="tantu",
        allowed_hosts=["memory.example"],
    )
    token = AccessToken(token="fixture", client_id="test", scopes=["memory:read"])
    monkeypatch.setattr(mcp_server, "get_access_token", lambda: token)

    async def check() -> None:
        async with Client(build_mcp_server(settings)) as client:
            denied = await client.call_tool(
                "tantu_save",
                {"content": "Authorized only after scope grant."},
                raise_on_error=False,
            )
            assert denied.is_error
            assert "memory:write" in denied.content[0].text
            assert (await client.call_tool("tantu_status", {})).data["memories"] == 0
            token.scopes.append("memory:write")
            saved = await client.call_tool(
                "tantu_save", {"content": "Authorized only after scope grant."}
            )
            assert saved.data["memory_ids"]

    asyncio.run(check())


def test_http_initialization_bearer_auth_and_host_origin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real ASGI MCP HTTP rejects bad auth/hosts and completes protocol setup."""
    secret = "fixture-secret-token-not-for-production-123456"
    monkeypatch.setenv("TANTU_TEST_CONNECTOR_SECRET", secret)
    settings = _settings(
        tmp_path,
        transport="http",
        auth_mode="bearer",
        token_env="TANTU_TEST_CONNECTOR_SECRET",
        allowed_hosts=["localhost"],
    )
    server = build_mcp_server(settings)
    http_app = server.http_app(
        path="/mcp",
        json_response=True,
        stateless_http=True,
        host_origin_protection=True,
        allowed_hosts=settings.allowed_hosts,
    )
    initialize = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "Tantu integration test", "version": "1"},
        },
    }

    async def check() -> None:
        async with http_app.router.lifespan_context(http_app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=http_app),
                base_url="http://localhost",
                trust_env=False,
                headers={"Accept": "application/json, text/event-stream"},
            ) as client:
                missing = await client.post("/mcp", json=initialize)
                assert missing.status_code == 401
                wrong = await client.post(
                    "/mcp",
                    json=initialize,
                    headers={"Authorization": "Bearer wrong-token"},
                )
                assert wrong.status_code == 401
                auth = {"Authorization": f"Bearer {secret}"}
                hostile = await client.post(
                    "/mcp", json=initialize, headers={**auth, "Host": "evil.example"}
                )
                assert hostile.status_code in {400, 403, 421}
                origin = await client.post(
                    "/mcp",
                    json=initialize,
                    headers={**auth, "Origin": "https://evil.example"},
                )
                assert origin.status_code in {400, 403, 421}
                initialized = await client.post("/mcp", json=initialize, headers=auth)
                assert initialized.status_code == 200, initialized.text
                assert initialized.json()["result"]["serverInfo"]["name"] == "Tantu"
                discovered = await client.post(
                    "/mcp",
                    headers=auth,
                    json={
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/list",
                        "params": {},
                    },
                )
                assert discovered.status_code == 200, discovered.text
                names = {tool["name"] for tool in discovered.json()["result"]["tools"]}
                assert names == {
                    "tantu_save",
                    "tantu_recall",
                    "tantu_fetch",
                    "tantu_status",
                }
                status = await client.post(
                    "/mcp",
                    headers=auth,
                    json={
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {"name": "tantu_status", "arguments": {}},
                    },
                )
                assert status.status_code == 200, status.text
                assert (
                    status.json()["result"]["structuredContent"]["project"] == "alpha"
                )

    asyncio.run(check())


def test_oauth_discovery_signed_jwt_validation_and_write_authorization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate OAuth wiring and signed tokens with fixture JWKS, without sign-in."""
    settings = _settings(
        tmp_path,
        transport="http",
        auth_mode="oauth",
        public_url="https://memory.example",
        oauth_issuer="https://issuer.example",
        oauth_jwks_uri="https://issuer.example/jwks",
        oauth_audience="tantu-memory",
        allowed_hosts=["memory.example"],
    )
    pair = RSAKeyPair.generate()
    public_jwk = jwk.import_key(pair.public_key, "RSA").as_dict()
    public_jwk.update({"kid": "test-key", "use": "sig", "alg": "RS256"})
    fetched: list[str] = []

    async def fixture_jwks(self: JWTVerifier) -> dict[str, Any]:
        assert self.jwks_uri == settings.oauth_jwks_uri
        fetched.append(str(self.jwks_uri))
        return {"keys": [public_jwk]}

    monkeypatch.setattr(JWTVerifier, "_fetch_jwks", fixture_jwks)

    def issue(**overrides: Any) -> str:
        return pair.create_token(
            **{
                "issuer": settings.oauth_issuer,
                "audience": settings.oauth_audience,
                "scopes": ["memory:read"],
                "kid": "test-key",
                **overrides,
            }
        )

    http_app = build_mcp_server(settings).http_app(
        path="/mcp",
        json_response=True,
        stateless_http=True,
        host_origin_protection=True,
        allowed_hosts=settings.allowed_hosts,
    )
    initialize = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "OAuth wiring test", "version": "1"},
        },
    }
    save = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "tantu_save",
            "arguments": {"content": "Memory authorized by a signed test token."},
        },
    }

    async def check() -> None:
        async with http_app.router.lifespan_context(http_app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=http_app),
                base_url=settings.public_url,
                trust_env=False,
                headers={"Accept": "application/json, text/event-stream"},
            ) as client:
                metadata = await client.get("/.well-known/oauth-protected-resource/mcp")
                assert metadata.status_code == 200, metadata.text
                document = metadata.json()
                assert document["resource"] == "https://memory.example/mcp"
                assert document["authorization_servers"] == ["https://issuer.example/"]
                assert set(document["scopes_supported"]) == {
                    "memory:read",
                    "memory:write",
                }
                missing = await client.post("/mcp", json=initialize)
                assert missing.status_code == 401
                assert (
                    "oauth-protected-resource/mcp"
                    in missing.headers["WWW-Authenticate"]
                )
                invalid_tokens = [
                    issue(issuer="https://wrong-issuer.example"),
                    issue(audience="different-resource"),
                    issue(expires_in_seconds=-60),
                    issue(scopes=["memory:write"]),
                    RSAKeyPair.generate().create_token(
                        issuer=settings.oauth_issuer,
                        audience=settings.oauth_audience,
                        scopes=["memory:read"],
                        kid="test-key",
                    ),
                ]
                for token in invalid_tokens:
                    denied = await client.post(
                        "/mcp",
                        json=initialize,
                        headers={"Authorization": f"Bearer {token}"},
                    )
                    assert denied.status_code in {401, 403}, denied.text
                    assert token not in denied.text
                read_auth = {"Authorization": f"Bearer {issue()}"}
                connected = await client.post(
                    "/mcp", json=initialize, headers=read_auth
                )
                assert connected.status_code == 200, connected.text
                assert connected.json()["result"]["serverInfo"]["name"] == "Tantu"
                denied_save = await client.post("/mcp", json=save, headers=read_auth)
                assert denied_save.status_code == 200, denied_save.text
                assert denied_save.json()["result"]["isError"] is True
                write_token = issue(scopes=["memory:read", "memory:write"])
                write_auth = {"Authorization": f"Bearer {write_token}"}
                allowed = await client.post("/mcp", json=save, headers=write_auth)
                assert allowed.status_code == 200, allowed.text
                assert allowed.json()["result"]["structuredContent"]["memory_ids"]
                assert not allowed.json()["result"].get("isError", False)
                assert fetched == [settings.oauth_jwks_uri]

    asyncio.run(check())


def test_cli_init_does_not_overwrite_and_profile_matches_transport(
    tmp_path: Path,
) -> None:
    """Setup creates one explicit config and refuses destructive reinitialization."""
    runner = CliRunner()
    path = tmp_path / "created.yaml"
    first = runner.invoke(app, ["init", "--output", str(path)])
    assert first.exit_code == 0, first.output
    original = path.read_text(encoding="utf-8")
    assert "allow_write: false" in original
    second = runner.invoke(app, ["init", "--output", str(path)])
    assert second.exit_code != 0
    assert path.read_text(encoding="utf-8") == original
    settings = load_connector_settings(path)
    profile = client_profile("claude", settings, path)
    launch = profile["configuration"]["mcpServers"]["tantu"]
    assert launch["command"] == sys.executable
    assert launch["args"][-1] == str(path.resolve())


def test_chatgpt_readiness_requires_http(tmp_path: Path) -> None:
    """A stdio instance must not be advertised as a ready remote ChatGPT server."""
    settings = _settings(
        tmp_path,
        transport="stdio",
        auth_mode="oauth",
        public_url="https://memory.example",
        oauth_issuer="https://issuer.example",
        oauth_jwks_uri="https://issuer.example/jwks",
        oauth_audience="tantu",
        allowed_hosts=["memory.example"],
    )
    result = client_profile("chatgpt", settings, tmp_path / "config.yaml")
    assert result["ready_for_remote_connection"] is False


@pytest.mark.parametrize("client_name", ["claude", "gemma4", "qwen4", "grok"])
def test_local_launch_profile_rejects_http_configuration(
    tmp_path: Path, client_name: str
) -> None:
    """A generated stdio launch command must not start an incompatible HTTP server."""
    settings = _settings(tmp_path, transport="http")
    with pytest.raises(ValueError, match="transport: stdio"):
        client_profile(client_name, settings, tmp_path / "connector.yaml")


@pytest.mark.parametrize("client_name", ["gemma4", "qwen4", "grok"])
def test_model_profile_command_uses_its_documented_key_variable(
    tmp_path: Path, client_name: str
) -> None:
    """Copying a generated command uses the API-key variable named by the profile."""
    result = client_profile(client_name, _settings(tmp_path), tmp_path / "config.yaml")
    command = result["command"]
    assert command[command.index("--api-key-env") + 1] == result["api_key_env"]


def test_real_stdio_initialization_and_first_memory(tmp_path: Path) -> None:
    """Launch the production CLI in another process and run the setup diagnostic."""
    path = _yaml(tmp_path / "connector.yaml")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    transport = StdioTransport(
        command=sys.executable,
        args=["-m", "tantu_cli.connectors", "serve", "--config", str(path)],
        env=env,
    )
    report = asyncio.run(
        check_connection(Client(transport, timeout=30), round_trip=True)
    )
    assert report["initialization"] == "passed"
    assert report["discovery"] == "passed"
    assert report["round_trip"] == "passed"
    assert report["hosted_client_verified"] is False


def test_read_only_doctor_does_not_create_diagnostic_memory(tmp_path: Path) -> None:
    """The default connection check is read-only; writes require explicit opt-in."""
    server = build_mcp_server(_settings(tmp_path, allow_write=False))
    report = asyncio.run(check_connection(Client(server), round_trip=False))
    assert report["status"]["memories"] == 0
    assert "test_memory_id" not in report
    with pytest.raises(RuntimeError, match="allow_write"):
        asyncio.run(check_connection(Client(server), round_trip=True))


def test_http_ipv6_client_address_is_valid(tmp_path: Path) -> None:
    """Loopback IPv6 configurations produce a usable HTTP endpoint URL."""
    settings = _settings(tmp_path, transport="http", host="::1")
    client = memory_client(settings, tmp_path / "config.yaml")
    assert str(client.transport.url) == "http://[::1]:8765/mcp"


def test_memory_request_cannot_supply_storage_or_scope() -> None:
    """Protocol adapters share a strict request schema without boundary overrides."""
    for key in ["db", "project", "provider", "allow_write"]:
        with pytest.raises(ValueError):
            MemoryRequest.model_validate({"operation": "status", key: "unexpected"})


def test_static_bearer_scopes_follow_server_write_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issued local-token capabilities match read-only/read-write configuration."""
    token_text = "fixture-only-token-32-or-more-characters"
    monkeypatch.setenv("TANTU_TEST_CONNECTOR_SECRET", token_text)
    for allow_write in [False, True]:
        settings = _settings(
            tmp_path,
            auth_mode="bearer",
            allow_write=allow_write,
            token_env="TANTU_TEST_CONNECTOR_SECRET",
        )
        verifier = build_auth(settings)
        assert verifier is not None
        token = asyncio.run(verifier.verify_token(token_text))
        assert token is not None
        assert "memory:read" in token.scopes
        assert ("memory:write" in token.scopes) is allow_write
