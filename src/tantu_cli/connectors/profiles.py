"""Client configuration examples with explicit hosted-product boundaries."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from tantu_cli.connectors.config import ConnectorSettings

CLIENTS = ("chatgpt", "claude", "gemma4", "qwen4", "grok")


def client_profile(
    client: str, settings: ConnectorSettings, config_path: Path
) -> dict[str, Any]:
    """Return a usable launch configuration or hosted connection checklist.

    ChatGPT's product flow is not represented as an OpenAI API call. Model
    examples use explicitly configured endpoints rather than guessed model IDs.
    """
    if client not in CLIENTS:
        raise ValueError(f"Unknown client; choose one of {', '.join(CLIENTS)}")
    config_path = config_path.expanduser().resolve()
    launcher = {
        "command": sys.executable,
        "args": ["-m", "tantu_cli.connectors", "serve", "--config", str(config_path)],
    }
    if client == "chatgpt":
        return {
            "client": "ChatGPT web custom MCP plugin",
            "server_url": f"{settings.public_url.rstrip('/')}/mcp"
            if settings.public_url
            else "Configure public_url or a Secure MCP Tunnel",
            "authentication": settings.auth_mode,
            "ready_for_remote_connection": bool(
                settings.transport == "http"
                and settings.public_url
                and settings.auth_mode == "oauth"
            ),
            "hosted_client_verified": False,
            "steps": [
                "Run the HTTP server with OAuth and verify its HTTPS /mcp endpoint, "
                "or configure an authorized Secure MCP Tunnel.",
                "On ChatGPT web open Plugins, choose +, then Add custom MCP server.",
                "Enter the endpoint (or tunnel), configure authentication, and "
                "complete the account's required risk acknowledgement and sign-in.",
                "Create and install the plugin; review its discovered tools.",
                "Start a chat, select @Tantu, check status, then explicitly save "
                "a synthetic memory and recall/fetch it if writes are permitted.",
            ],
            "limits": [
                "Account permissions determine availability and write access.",
                "Local checks do not verify ChatGPT sign-in or hosted tool use.",
                "Static bearer mode is for API clients; use supported OAuth for "
                "this authenticated ChatGPT web setup.",
            ],
            "documentation": "https://developers.openai.com/plugins/deploy/connect-chatgpt",
        }
    if settings.transport != "stdio":
        raise ValueError(
            "Local client launch profiles require transport: stdio; "
            "use the documented remote MCP/API setup for an HTTP instance"
        )
    if client == "claude":
        return {
            "client": "Claude Desktop (local stdio)",
            "configuration": {"mcpServers": {"tantu": launcher}},
            "note": "Use a stdio instance config. Claude API live testing is "
            "separate and requires ANTHROPIC_API_KEY.",
        }
    return {
        "client": client,
        "memory_connection": {"mcpServers": {"tantu": launcher}},
        "model_protocol": "OpenAI-compatible chat completions with tool calling",
        "required": [
            "A reachable model base URL",
            "The model ID exposed by that server",
        ],
        "api_key_env": "XAI_API_KEY" if client == "grok" else "MODEL_API_KEY",
        "command": [
            sys.executable,
            "-m",
            "tantu_cli.connectors",
            "chat",
            "--client",
            client,
            "--config",
            str(config_path),
            "--base-url",
            "YOUR_MODEL_BASE_URL",
            "--model",
            "YOUR_MODEL_ID",
            "--api-key-env",
            "XAI_API_KEY" if client == "grok" else "MODEL_API_KEY",
            "--prompt",
            "Recall relevant memories before answering.",
        ],
        "capture": "Add --capture to explicitly store user and assistant turns.",
        "note": "The host must serve the requested Gemma 4/Qwen 4/Grok model "
        "with its correct tool-call parser; weights alone are not an MCP client.",
    }
