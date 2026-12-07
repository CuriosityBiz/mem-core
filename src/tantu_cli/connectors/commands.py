"""Connector initialization, serving, diagnostics and model examples."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

import typer
from fastmcp import Client
from fastmcp.client.transports import StdioTransport

from tantu_cli.connectors.config import ConnectorSettings, load_connector_settings
from tantu_cli.connectors.mcp_server import build_mcp_server
from tantu_cli.connectors.profiles import client_profile

app = typer.Typer(help="Configure and test shared memory connectors.")

TEMPLATE = """# Tantu connector instance. Paths are relative to this YAML file.
# One instance is one trust boundary; use separate DBs for separate tenants.
db: "tantu.db"
provider: "config"       # "fake" is only for offline wiring tests
project: "default"
allow_write: false       # explicitly enable authorized memory collection
transport: "stdio"       # stdio for local clients; http for remote MCP/A2A
host: "127.0.0.1"
port: 8765
public_url: ""           # HTTPS origin for a hosted OAuth endpoint
auth_mode: "none"        # none: loopback only; bearer: API; oauth: ChatGPT web
token_env: "TANTU_CONNECTOR_TOKEN" # secret value stays in the environment
oauth_issuer: ""
oauth_jwks_uri: ""
oauth_audience: ""
allowed_hosts: ["localhost", "127.0.0.1", "[::1]"]
"""


@app.command("init")
def initialize(
    output: Path = typer.Option(Path("tantu-connector.yaml"), "--output"),
) -> None:
    """Create a commented configuration without overwriting an existing file."""
    try:
        with output.open("x", encoding="utf-8") as stream:
            stream.write(TEMPLATE)
    except FileExistsError as exc:
        raise typer.BadParameter(
            "Configuration already exists; choose another path"
        ) from exc
    typer.echo(
        f"Created {output}. Review project/provider and explicitly enable writes."
    )


@app.command()
def profile(
    client: str = typer.Option(..., "--client"),
    config: Path = typer.Option(..., "--config", exists=True, dir_okay=False),
) -> None:
    """Print a client launch configuration or ChatGPT's connection steps."""
    settings = load_connector_settings(config)
    typer.echo(json.dumps(client_profile(client, settings, config), indent=2))


@app.command()
def serve(
    config: Path = typer.Option(..., "--config", exists=True, dir_okay=False),
    protocol: str = typer.Option("mcp", "--protocol"),
) -> None:
    """Start MCP or A2A with server-owned database, project and authentication."""
    settings = load_connector_settings(config)
    if protocol == "a2a":
        # A2A is an explicit optional transport, never imported on default CLI.
        try:
            import uvicorn

            from tantu_cli.connectors.a2a_server import build_a2a_app
        except ImportError as exc:
            raise typer.BadParameter(
                "Install the a2a extra: uv sync --extra a2a"
            ) from exc
        if settings.transport != "http":
            raise typer.BadParameter("A2A requires transport: http in the config")
        uvicorn.run(build_a2a_app(settings), host=settings.host, port=settings.port)
        return
    if protocol != "mcp":
        raise typer.BadParameter("protocol must be mcp or a2a")
    server = build_mcp_server(settings)
    if settings.transport == "stdio":
        server.run(transport="stdio", show_banner=False)
    else:
        import uvicorn

        uvicorn.run(
            server.http_app(
                path="/mcp",
                host_origin_protection=True,
                allowed_hosts=settings.allowed_hosts,
            ),
            host=settings.host,
            port=settings.port,
        )


def memory_client(settings: ConnectorSettings, config: Path) -> Client[Any]:
    """Construct the same transport used by a configured external client."""
    if settings.transport == "stdio":
        return Client(
            StdioTransport(
                command=sys.executable,
                args=[
                    "-m",
                    "tantu_cli.connectors",
                    "serve",
                    "--config",
                    str(config.resolve()),
                ],
                env=dict(os.environ),
            ),
            timeout=30,
        )
    host = f"[{settings.host}]" if ":" in settings.host else settings.host
    url = settings.public_url or f"http://{host}:{settings.port}"
    auth: str | None = None
    if settings.auth_mode == "bearer":
        auth = os.environ.get(settings.token_env)
        if not auth:
            raise ValueError(f"Set {settings.token_env} before connecting")
    elif settings.auth_mode == "oauth":
        auth = "oauth"
    return Client(f"{url.rstrip('/')}/mcp", auth=auth, timeout=30)


async def check_connection(
    client: Client[Any], *, round_trip: bool = False
) -> dict[str, Any]:
    """Verify initialization, discovery and optionally an explicit test write."""
    async with client:
        tools = {tool.name for tool in await client.list_tools()}
        required = {"tantu_status", "tantu_recall", "tantu_fetch"}
        if not required <= tools:
            raise RuntimeError(f"Missing memory tools: {sorted(required - tools)}")
        status = (await client.call_tool("tantu_status", {})).data
        result: dict[str, Any] = {
            "initialization": "passed",
            "discovery": "passed",
            "tools": sorted(tools),
            "status": status,
            "hosted_client_verified": False,
        }
        if round_trip:
            if "tantu_save" not in tools:
                raise RuntimeError("Test write requires allow_write: true")
            content = f"Tantu connector diagnostic {uuid4().hex}"
            saved = (
                await client.call_tool(
                    "tantu_save",
                    {
                        "content": content,
                        "source_uri": "tantu://diagnostic",
                        "role": "user",
                    },
                )
            ).data
            memory_id = saved["memory_ids"][0]
            replay = (await client.call_tool("tantu_save", {"content": content})).data
            fetched = (
                await client.call_tool("tantu_fetch", {"memory_id": memory_id})
            ).data
            recalled = (await client.call_tool("tantu_recall", {"query": content})).data
            if (
                replay["memory_ids"] != saved["memory_ids"]
                or fetched["content"] != content
            ):
                raise RuntimeError("Save/replay/fetch contract failed")
            if memory_id not in {hit["memory_id"] for hit in recalled["results"]}:
                raise RuntimeError("Saved diagnostic memory was not recalled")
            result["round_trip"] = "passed"
            result["test_memory_id"] = memory_id
        return result


@app.command()
def doctor(
    config: Path = typer.Option(..., "--config", exists=True, dir_okay=False),
    round_trip: bool = typer.Option(
        False, "--round-trip", help="Write a synthetic test memory"
    ),
) -> None:
    """Check a real connection; the optional write leaves one diagnostic memory."""
    try:
        settings = load_connector_settings(config)
        result = asyncio.run(
            check_connection(memory_client(settings, config), round_trip=round_trip)
        )
    except Exception as exc:
        typer.echo(
            f"Connection check failed ({type(exc).__name__}). Check the YAML, "
            "server process/URL, credentials and tool permissions.",
            err=True,
        )
        raise typer.Exit(1) from exc
    typer.echo(json.dumps(result, indent=2))


@app.command()
def chat(
    client: str = typer.Option(..., "--client"),
    config: Path = typer.Option(..., "--config", exists=True, dir_okay=False),
    base_url: str = typer.Option(..., "--base-url"),
    model: str = typer.Option(..., "--model"),
    prompt: str = typer.Option(..., "--prompt"),
    api_key_env: str = typer.Option("MODEL_API_KEY", "--api-key-env"),
    capture: bool = typer.Option(
        False, "--capture", help="Store this user and assistant turn"
    ),
) -> None:
    """Run a Gemma/Qwen/Grok/Claude model turn through the shared MCP tools."""
    from tantu_cli.connectors.model_client import run_model_turn

    settings = load_connector_settings(config)

    async def run() -> dict[str, Any]:
        async with memory_client(settings, config) as mcp_client:
            return await run_model_turn(
                client_name=client,
                base_url=base_url,
                model=model,
                prompt=prompt,
                mcp_client=mcp_client,
                api_key=os.environ.get(api_key_env, ""),
                capture=capture,
            )

    result = asyncio.run(run())
    typer.echo(result["text"])
