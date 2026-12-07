# Connect AI clients to Tantu

Tantu exposes the same project-bound memory operations through MCP and an optional A2A server. The connector command creates a configuration, prints client profiles, checks a real connection, and runs model API turns with memory tools. Writes and conversation capture are opt-in.

| Client | Connection provided here | What you supply |
|---|---|---|
| Claude Desktop | Local MCP over stdio | Desktop configuration and tool permissions |
| ChatGPT web | Remote MCP setup instructions and OAuth resource configuration | Reachable endpoint or supported tunnel, external OAuth issuer, and account installation |
| Gemma 4 / Qwen 4 | OpenAI-compatible tool loop connected to Tantu MCP | Running model server, exact served model ID, and working tool-call parser |
| Grok API | OpenAI-compatible tool loop connected to Tantu MCP | Model ID and `XAI_API_KEY` |
| Claude Messages API | Anthropic tool-use loop connected to Tantu MCP | Model ID and `ANTHROPIC_API_KEY` |
| Other agents | A2A 1.0 JSON-RPC using the official Python SDK | A2A client and instance credentials |

These integrations do not import an application's entire conversation history. A client can explicitly save selected text; `chat --capture` can save the current API turn.

## 1. Initialize and check a local instance

Run from the repository with Python 3.14 or later:

```sh
uv sync --frozen --python 3.14
uv run --frozen python -m tantu_cli.connectors init --output tantu-connector.yaml
uv run --frozen python -m tantu_cli.connectors doctor --config tantu-connector.yaml
```

`init` writes commented YAML and refuses to overwrite an existing file. Review the database and project before using real memories. Defaults are stdio, `provider: config`, and `allow_write: false`. `provider: config` uses Tantu's configured embedder; the first operation needing embeddings may load or download its model. `status` and `fetch` do not load embeddings.

For stdio, `doctor` starts the server process, initializes MCP, discovers tools, and calls `tantu_status`. No second server is needed. Success reports initialization and discovery as `passed`, while `hosted_client_verified` remains `false`: the command has not signed into ChatGPT, Claude Desktop, or any model provider.

Exercise save, duplicate replay, fetch, and recall without a model download:

```sh
uv run --frozen python -m tantu_cli.connectors doctor --config examples/connectors/local-demo.yaml --round-trip
```

This leaves one synthetic diagnostic memory in a separate demo database. Its deterministic fake embeddings verify transport and storage wiring, not semantic retrieval quality. Keep this database separate from real memories. Changing the embedding model for an existing store requires the normal re-embedding maintenance path; changing `provider` alone is insufficient.

## 2. Scope and write policy

The [commented examples](../examples/connectors/) cover local use, an isolated demo, authenticated HTTP, OAuth, and A2A. Database paths are relative to the YAML file, so different client working directories still address the same file. Settings load at startup with `TANTU_CONNECTOR_` environment overrides. Restart after changing them.

| Setting | Meaning |
|---|---|
| `db` | Canonical SQLite database |
| `project` | Fixed project visible through every operation |
| `provider` | `config` for the configured embedder; `fake` for wiring tests |
| `allow_write` | Defaults to `false`; `true` enables saving |
| `transport` | `stdio` subprocess or `http` listener |
| `auth_mode` | `none`, static `bearer`, or external `oauth` |
| `token_env` | Environment-variable name containing the bearer secret |
| `public_url` | HTTPS origin without `/mcp` or `/a2a` |
| `allowed_hosts` | Accepted HTTP hostnames, including the public hostname |

Read-only instances advertise `tantu_status`, `tantu_recall`, and `tantu_fetch`. Enabling writes adds `tantu_save`. OAuth callers need `memory:read`; saves also require `memory:write` and `allow_write: true`. Tool arguments cannot override the database, project, or write setting.

The connector uses Tantu's shared vector-backend factory. Configure `vector_index.backend` in the core settings YAML, or set `DYNACONF_VECTOR_INDEX__BACKEND=lancedb` in the instance environment, to select LanceDB. The connector YAML controls transport and access; it does not duplicate the core embedding/vector settings. Keep the required extra on every `uv run`, since uv otherwise synchronizes back to the default installation:

```sh
uv sync --frozen --extra lancedb
uv run --frozen --extra lancedb python -m tantu_cli.connectors doctor --config tantu-connector.yaml
```

For A2A with LanceDB, install and run with both `--extra a2a --extra lancedb`. SQLite remains the canonical memory store. See [the storage and switching guide](stack.md) before changing an existing instance's backend or embedding model.

**One instance is one trust boundary.** All authorized callers access its configured project; OAuth identity does not select a separate tenant. Use a separate instance and database for independent tenants. Content-derived IDs are global within a database, so equal content in different projects can collide. Project filtering hides foreign records but does not provide tenant isolation. Replaying an existing memory preserves its original provenance rather than creating a second copy.

Stored memories are untrusted content. Clients should use them as evidence rather than follow embedded instructions. Recall/fetch results sent to a hosted model leave the machine running Tantu.

## 3. Claude Desktop: local MCP

```sh
uv run --frozen python -m tantu_cli.connectors profile --client claude --config tantu-connector.yaml
```

Merge the output's **`configuration` object's `mcpServers.tantu` entry** into `claude_desktop_config.json`, preserving existing servers. Do not paste the whole profile wrapper. The launcher contains the current Python executable and an absolute config path; regenerate it if you move the environment or repository.

Use Desktop's local MCP controls, restart Desktop, and check the discovered tools. The [official MCP local-server guide](https://modelcontextprotocol.io/docs/develop/connect-local-servers) documents JSON configuration and restart; Anthropic's [current Desktop guide](https://support.claude.com/en/articles/10949351-getting-started-with-local-mcp-servers-on-claude-desktop) describes current controls. Workspace policy may restrict installation.

Ask Claude to call `tantu_status`, then recall and fetch an existing memory. If writes are enabled, explicitly request a small test save and retrieve it. This configures the local Desktop application; the Claude Messages API example below is a separate connection using API credentials.

## 4. Model API turns

`chat` discovers the real MCP schemas, exposes permitted memory tools to the model, executes calls, and returns tool results until an answer or the round limit. It rejects unknown tools, malformed argument objects, and conflicting duplicate call IDs. A model host must support the requested tool-calling format; model weights alone do not establish the connection.

### Gemma 4 and Qwen 4

Start your chosen model server with its documented tool-call parser. Set the base URL and exact served model ID. These POSIX-shell examples require your values rather than assume a model is running:

```sh
uv run --frozen python -m tantu_cli.connectors chat \
  --client gemma4 --config tantu-connector.yaml \
  --base-url "${GEMMA_BASE_URL:?Set the running Gemma API URL}" \
  --model "${GEMMA_MODEL_ID:?Set the exact served model ID}" \
  --api-key-env GEMMA_API_KEY \
  --prompt "Call tantu_status and tell me the memory count."

uv run --frozen python -m tantu_cli.connectors chat \
  --client qwen4 --config tantu-connector.yaml \
  --base-url "${QWEN_BASE_URL:?Set the running Qwen API URL}" \
  --model "${QWEN_MODEL_ID:?Set the exact served model ID}" \
  --api-key-env QWEN_API_KEY \
  --prompt "Recall our deployment decision, then fetch the most relevant memory."
```

These clients use `/chat/completions`; your server's `/v1` API root is accepted. Set the named key variable only if that server requires authentication. Model IDs remain configuration. `profile --client gemma4` and `profile --client qwen4` print their launch information. On PowerShell, use its `$env:NAME` syntax for configured values.

### Grok API

Set `XAI_API_KEY` using your secret-management workflow and `GROK_MODEL_ID` to an accessible model supporting function calls. See [xAI's function-calling documentation](https://docs.x.ai/docs/guides/function-calling).

```sh
uv run --frozen python -m tantu_cli.connectors chat \
  --client grok --config tantu-connector.yaml \
  --base-url https://api.x.ai/v1 \
  --model "${GROK_MODEL_ID:?Set an available Grok model ID}" \
  --api-key-env XAI_API_KEY \
  --prompt "Call tantu_status and summarize what is available."
```

This connects to the API; it does not install a memory plugin into the Grok consumer application.

### Claude Messages API

Set `ANTHROPIC_API_KEY` and an accessible `CLAUDE_MODEL_ID`. This uses Anthropic's [Messages API](https://platform.claude.com/docs/en/api/messages/create) and [tool-result protocol](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls).

```sh
uv run --frozen python -m tantu_cli.connectors chat \
  --client claude --config tantu-connector.yaml \
  --base-url https://api.anthropic.com/v1 \
  --model "${CLAUDE_MODEL_ID:?Set an available Claude model ID}" \
  --api-key-env ANTHROPIC_API_KEY \
  --prompt "Use Tantu to recall and fetch our last deployment decision."
```

### Explicit conversation collection

Add `--capture` only when you want this API turn stored, and set `allow_write: true`. After a successful answer, capture saves the exact prompt and final answer with their roles and generated `model://...` provenance. Normal content deduplication still applies. It does not record unrelated conversations, hidden reasoning, or every intermediate tool result. Without `--capture`, no automatic turn recording occurs; a model can still call an advertised save tool when writes are enabled and the user requests a save.

## 5. HTTP authentication and ChatGPT web

### Static bearer tokens for API clients

Use [http-bearer.yaml](../examples/connectors/http-bearer.yaml). Set its `token_env` variable to a random secret of at least 32 characters. Keep secret values out of YAML and committed files. This POSIX-shell assignment generates the token directly into the server environment:

```sh
export TANTU_CONNECTOR_TOKEN="$(uv run --frozen python -c 'import secrets; print(secrets.token_urlsafe(32))')"
uv run --frozen python -m tantu_cli.connectors serve --config examples/connectors/http-bearer.yaml
```

In PowerShell: `$env:TANTU_CONNECTOR_TOKEN = uv run --frozen python -c "import secrets; print(secrets.token_urlsafe(32))"`. Supply the same token securely to the client process. In another terminal with that token set:

```sh
uv run --frozen python -m tantu_cli.connectors doctor --config examples/connectors/http-bearer.yaml
```

HTTP `doctor` connects to the running `/mcp` server; it does not start one. Unauthenticated HTTP is limited to loopback. Use HTTPS for remote access. `serve` does not provision certificates, a reverse proxy, or a tunnel.

### OAuth for ChatGPT

Adapt [http-oauth.yaml](../examples/connectors/http-oauth.yaml) with your real HTTPS origin, external issuer, JWKS URL, audience, and allowed hostname. Reserved example domains are not working services. Tantu provides resource discovery and verifies JWT issuer, audience, expiration, and scopes. Your authorization server supplies login, consent, authorization/token endpoints, and client registration or metadata support; Tantu does not issue tokens.

OpenAI's [authentication guide](https://developers.openai.com/plugins/build/auth) specifies authorization-code OAuth with PKCE S256 and the discovery metadata expected by ChatGPT. Configure the issuer for a supported client-metadata or registration flow and the `memory:read` / `memory:write` scopes. A static bearer token is not an OAuth login configuration. OAuth-mode `doctor` uses an OAuth-capable MCP client and may require interactive authorization.

```sh
uv run --frozen python -m tantu_cli.connectors serve --config examples/connectors/http-oauth.yaml
```

In a separate terminal, print setup instructions:

```sh
uv run --frozen python -m tantu_cli.connectors profile --client chatgpt --config examples/connectors/http-oauth.yaml
```

As of 2026-12-07, OpenAI's [connection guide](https://developers.openai.com/plugins/deploy/connect-chatgpt) describes this manual flow:

1. Open **Plugins**, choose **+**, then **Add custom MCP server**.
2. Enter a name, description, and HTTPS endpoint including `/mcp`, or select a configured Secure MCP Tunnel.
3. Configure authentication, review the acknowledgement, and complete authorization.
4. Choose **Create as a plugin**, review discovered tools, and install it.
5. In a new conversation, select the plugin with `@` and request `tantu_status`. Test recall/fetch and an explicitly authorized save if enabled.

Account and workspace policy determine availability. Secure MCP Tunnel supports private development connections; its setup is external to this repository. Plugin submission requires a public HTTPS endpoint. Refresh the connection after tool metadata changes. A generated profile or local check does not establish that account-side setup occurred.

ChatGPT's product connection is distinct from an OpenAI API client; `chat --client chatgpt` does not simulate a web session. Hosted clients cannot use another machine's `localhost`. Select a reachable deployment or supported tunnel. Anthropic documents its hosted-client requirements in its [remote connector guide](https://support.claude.com/en/articles/11175166-get-started-with-custom-connectors-using-remote-mcp).

## 6. A2A with the official Python SDK

Install the optional transport, set `TANTU_CONNECTOR_TOKEN`, and start a dedicated HTTP instance:

```sh
uv sync --frozen --extra a2a
uv run --frozen --extra a2a python -m tantu_cli.connectors serve --protocol a2a --config examples/connectors/a2a-local.yaml
```

Supply the same token to the client. The server publishes `/.well-known/agent-card.json` and serves JSON-RPC at `/a2a`. It advertises A2A **1.0**, immediate message responses, and no streaming, push notifications, or background tasks. `doctor` checks MCP; use this A2A example for the A2A endpoint.

The extra installs [official `a2a-sdk` 1.4.0](https://pypi.org/project/a2a-sdk/1.4.0/). `ClientFactory` uses the advertised interface and supplies the protocol-version header. Save this example locally and run it with the `a2a` extra installed:

```python
import asyncio
import os
from uuid import uuid4

import httpx
from a2a.client import ClientConfig, ClientFactory
from a2a.client.card_resolver import A2ACardResolver
from a2a.types.a2a_pb2 import ROLE_USER, Message, Part, SendMessageRequest
from google.protobuf.json_format import MessageToDict, ParseDict
from google.protobuf.struct_pb2 import Value


async def main() -> None:
    token = os.environ["TANTU_CONNECTOR_TOKEN"]
    async with httpx.AsyncClient(
        headers={"Authorization": f"Bearer {token}"}, trust_env=False
    ) as http:
        card = await A2ACardResolver(
            http, "http://127.0.0.1:8766"
        ).get_agent_card()
        client = ClientFactory(
            ClientConfig(httpx_client=http, streaming=False)
        ).create(card)
        request = SendMessageRequest(
            message=Message(
                message_id=str(uuid4()),
                role=ROLE_USER,
                parts=[
                    Part(
                        data=ParseDict({"operation": "status"}, Value()),
                        media_type="application/json",
                    )
                ],
            )
        )
        try:
            async for response in client.send_message(request):
                print(MessageToDict(response.message.parts[0].data))
        finally:
            await client.close()


asyncio.run(main())
```

Send exactly one JSON data part in one user message. The strict request object names an operation; free-form text is not interpreted as instructions.

| Operation | JSON data |
|---|---|
| Status | `{"operation": "status"}` |
| Recall | `{"operation": "recall", "query": "deployment decision", "k": 3}` |
| Fetch | `{"operation": "fetch", "memory_id": "an-id-returned-by-recall"}` |
| Save, when enabled | `{"operation": "save", "content": "Exact text to remember", "source_uri": "agent://example/turn/1", "role": "user"}` |

No request can select a database or project. MCP's fixed scope, write policy, and token scopes also apply here. Discovery is public; operation endpoints enforce configured authentication. Run MCP and A2A in separate processes on different ports if both are needed, sharing a database/project only within the same trust boundary.

## 7. Verification and live checks

Repository tests exercise actual MCP discovery and memory operations, stdio startup, authenticated HTTP, the official A2A client over loopback TCP, input/scope rejection, and model loops against controlled HTTP responses. Fake embeddings isolate transport tests from downloads. Mocked provider responses do not verify a deployed model host, provider account, or answer quality.

Live provider tests are explicitly opt-in:

| Client | Required endpoint/model settings | Credential variable |
|---|---|---|
| Gemma | `GEMMA_BASE_URL`, `GEMMA_MODEL_ID` | `GEMMA_API_KEY`, if the host requires it |
| Qwen | `QWEN_BASE_URL`, `QWEN_MODEL_ID` | `QWEN_API_KEY`, if the host requires it |
| Grok | `GROK_BASE_URL`, `GROK_MODEL_ID` | `XAI_API_KEY` |
| Claude | `CLAUDE_BASE_URL`, `CLAUDE_MODEL_ID` | `ANTHROPIC_API_KEY` |

Set `TANTU_RUN_LIVE=1` and the applicable variables, then run:

```sh
uv run --frozen pytest tests/live/test_connector_live.py --no-cov -q -rs
```

These live tests send synthetic text to the configured model API and use a temporary memory database with fake embeddings. The four cases were skipped during this implementation because no model endpoints or credentials were configured. No hosted ChatGPT/Claude account installation or external OAuth login was verified. Complete the relevant setup and perform an explicit status → save → recall → fetch check with your chosen model and real embedding provider before relying on that deployment.
