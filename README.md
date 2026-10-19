# Tantu

**A memory web for your AI tools. Local, open source, cross-platform.**

*Tantu* (तन्तु) is Sanskrit for thread or fibre. Tantu stores what you and your AI assistants discuss, weaves it into a web of rooms and strands, and retrieves it by walking that web rather than running a flat vector search.

> **Status: design stage / experimental.** Nothing here is built yet. See [PLAN.md](PLAN.md) for the roadmap and [AGENT.md](AGENT.md) for contributor and coding-agent guidelines.

---

## Why

AI assistants forget everything between sessions. Existing memory tools tend to fall into two camps:

- **Summarizing systems** let an LLM decide what to remember. The reasoning behind decisions gets thrown away.

- **Flat vector stores** put everything in one index. There is no sense of time, no structure, and no way to tell a current fact from a stale one.

Tantu keeps raw conversation text, organizes it spatially (inspired by the method of loci), and treats *navigation* as a first-class part of retrieval.

## Core ideas

| Concept | Meaning |
|---|---|
| **Room** | A cluster of related memories with a centroid embedding, an entry point and visit statistics. Rooms are living structures, not tags. |
| **Memory** | A verbatim chunk of conversation, stored with its embedding, position in its room and validity window. |
| **Strand** | A link between two memories inside a room (`near`, `caused`, `supersedes`). |
| **Tunnel** | A link between memories in different rooms, possibly in different projects. |
| **Walk** | The state of a session: current room, current position, and the trail of rooms visited. |
| **Scribe** | The write path. Routes new chunks to a room, links them to neighbours, and updates the room. |

### Retrieval is a walk, not a query

1. **Route.** Compare the query embedding against room centroids and pick the top few rooms (cheap: one dot product per room). Routing is a swappable strategy behind a `Router` port — centroid by default, with loci-prior, decision-model and composite variants ([docs/routing.md](docs/routing.md)).

2. **Search locally.** Run hybrid search (vector + full-text) inside those rooms only.

3. **Bias by position.** Boost memories near where the session currently is, favour recent ones, and let unused memories decay.

4. **Spread along strands.** Pull in adjacent memories so related context arrives together.

5. **Rerank** the final candidates with a cross-encoder, then load them in tiers to keep token cost low.

### Principles

- **Verbatim first.** No LLM is involved when a memory is written. Nothing is summarized away.

- **Local by default.** No cloud calls are required. Your data stays on your machine.

- **One install.** The CLI, the MCP server and the desktop app share the same core library.

- **Inspectable.** If the spatial features help, you should be able to see why. If they don't, you should be able to see that too.

## Language plan

Tantu starts as a **Python reference implementation**. The core logic — a measured hybrid-baseline retrieval pipeline (v2) over the same store and ports — is designed in [docs/DESIGN_V2.md](docs/DESIGN_V2.md) (post-Phase-0 retrieval design) with [docs/design.md](docs/design.md) retained as ports, domain model, and profile reference. Everything stays ports and adapters, so the eventual port to Rust (or another compiled language) is a mechanical translation of interfaces, not a redesign. Nothing in the design depends on Python-specific machinery.

When the port happens, the Rust crate catalogue lives in [docs/rust-stack.md](docs/rust-stack.md); until then the active catalogue of Python dependencies and their adoption rules is [docs/stack.md](docs/stack.md).

Why Python first:

- The Phase 0 evaluation harness was already going to be Python (embedding model comparison, benchmark runners, answer-model stratification all live in that ecosystem).

- The ports-and-adapters design means `tantu-core` is interface-shaped, not language-shaped. A later port writes adapters against the same traits.

- Python's startup cost per hook call (tens of ms vs a native binary's ~1ms) is a real cost that Phase 2 must measure; the daemon fallback in the design (long-lived MCP process holding warm embeddings) already answers it for the interactive paths.

## Honest caveat

Published analyses of similar systems suggest that most of their measured recall comes from storing text verbatim and using a good embedding model, not from the spatial structure. Tantu's navigation, trajectory and reinstatement ideas are **unproven**. The project's first milestone is a benchmark on real conversation history that decides which of them earn a place. Features that don't beat plain hybrid search will be cut.

An October 2026 ecosystem sweep (docs/research-scan.md, §10) sharpens the caveat: the spatial *vocabulary* — rooms, tunnels, single store, Rust + SQLite — is already shipped by others (mempal, MemPalace's Rust engine), and "retrieval as a walk" exists as a concept (M-flow). What remains unoccupied at personal scale is the *dynamics* — navigation priors, positional bias, spreading activation, decay, trajectory — and walk-step inspection of them. That is the bet Phase 0 must test.

## Planned architecture

```
tantu/
src/tantu_core/   Scribe, Walker, router, scoring, storage (no UI dependencies)
src/tantu_cli/    tantu save | recall | status | mcp  (used by hooks and MCP clients)
app/              Tauri desktop app (palace map, retrieval inspector)
ui/               frontend for the Tauri app
eval/             evaluation harness (imports tantu_core directly)
```

- **`src/tantu_core/`** — the domain logic. Everything downstream calls it; it calls nothing downstream (no UI, no transport deps).
- **`src/tantu_cli/`** — the `tantu` command plus the MCP server, thin wrappers over the core.
- **`app/` + `ui/`** — the Tauri shell and its frontend for the inspector (Phase 3).
- **`eval/`** — Phase 0 harness, now importing the real core instead of a parallel implementation.

**Storage:** one SQLite file (WAL mode) holding memories, rooms, strands, tunnels, trajectories and room-transition statistics. Full-text search uses FTS5. Vector search uses either an SQLite vector extension or an exact scan, which is sufficient at personal-memory scale. A LanceDB backend is an alternative to evaluate.

**Swappable parts:** every engine — embeddings, vector index, full-text search, graph store, routing, the rules that govern the walk, document miners, transports — sits behind a port in `tantu-core`, so the system can grow from a local library to a server profile without changing core logic. The catalogue of defaults, alternatives and the growth ladder is in [docs/stack.md](docs/stack.md).

**Design:** the measured retrieval design is [docs/DESIGN_V2.md](docs/DESIGN_V2.md); component, interface and profile diagrams (embedded and distributed) remain in [docs/design.md](docs/design.md) (retrieval layers superseded; store and profiles current).

**Embeddings:** an ONNX model run in-process via fastembed, downloaded and cached on first run. A local Ollama endpoint is a supported alternative.

**Interfaces:** CLI commands (for Claude Code hooks), an MCP server (stdio for local clients, Streamable HTTP for remote ones), and the Tauri app.

## Planned usage

```sh
tantu save  --project orion "Decided to move session auth to short-lived tokens because ..."
tantu recall "why did we change session auth?"
tantu status            # palace map and current walk
tantu mcp               # start the MCP server
```

MCP tools (planned): `tantu_status`, `tantu_enter`, `tantu_recall`, `tantu_save`, `tantu_walk_history`, `tantu_tunnel`.

## Phone access

Phone apps cannot reach `localhost`. Connecting Tantu to Claude or ChatGPT on a phone requires a remote MCP endpoint over HTTPS with OAuth, exposed through a tunnel from an always-on machine. Anything returned by a recall leaves your machine and enters that conversation, so the remote endpoint is designed as a separate security zone: read-mostly tools, a project allowlist, and its own credentials. See [PLAN.md](PLAN.md), Phase 5.

## Supported platforms (target)

Linux, macOS (Intel and Apple Silicon) and Windows. The Python reference implementation ships on all three via pip/uv; a compiled single-binary distribution is a later phase.

## Prior art and credits

Research notes with sources live in [docs/prior-art.md](docs/prior-art.md). A scan of the wider memory-systems landscape (papers and projects; two passes, October 2026) is in [docs/research-scan.md](docs/research-scan.md) — including surveys of shipping open-source systems (§10) and commercial platform memory (§11). The record of how each open design question was closed is in [docs/open-questions.md](docs/open-questions.md).

- MemPalace popularized the palace metaphor, verbatim storage and tiered loading for AI memory.

- ENGRAM and Cognee are useful references for typed memory and graph-based memory respectively. (Three unrelated "engrams" now exist: the DeepSeek "Engram" conditional-memory module, and the single-author EngramaBench benchmark — see the prior-art notes.)

- The method of loci itself is a classical Greek and Roman mnemonic technique.

## License

Apache-2.0 — see [LICENSE](LICENSE).