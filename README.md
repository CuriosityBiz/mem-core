# MemCore

**A memory web for your AI tools. Local, open source, cross-platform.**

*MemCore* stores what you and your AI assistants discuss — **verbatim** — links memories with typed **strands**, classifies every memory into a **topic taxonomy**, and recalls it with measured hybrid search (vector + full-text, rank fusion). The MCP server, **[loci](https://github.com/CuriosityBiz/loci)**, is named for the *method of loci* — a mnemonic walk through familiar places to find what you stored. The original spatial design ("retrieval as a walk") was built, benchmarked on real conversation history in Phase 0, and cut: it showed no gain over this baseline in any tested configuration. The evidence-driven design is [docs/design.md](docs/design.md).

> **Status: v0.1 — Phase 0 evaluation complete (2026-10-19); Phase 1 & Phase 2 landed (2026-12), MCP server lives in [loci](https://github.com/CuriosityBiz/loci).** See [PLAN.md](PLAN.md) for the roadmap and [AGENT.md](AGENT.md) for contributor and coding-agent guidelines.

---

## Why

- We are building ***persistent memory*** for agentic AI to develop a **reliable understanding of context**.
- Agents need to **avoid hallucinations** during their work, and we want them to **know exactly what they don't know**.

AI assistants forget everything between sessions. Existing memory tools tend to fall into two camps:

- **Summarizing systems** let an LLM decide what to remember. The reasoning behind decisions gets thrown away.

- **Flat vector stores** put everything in one index. There is no sense of time, no structure, and no way to tell a current fact from a stale one.

MemCore keeps raw conversation text verbatim, links memories with typed strands, files every memory under a topic (with optional category/sub-category), and treats *freshness* — knowing what you no longer know — as the frontier worth building.

## Core ideas

| Concept | Meaning |
|---|---|
| **Memory** | A verbatim chunk of conversation, stored with its embedding, provenance and validity window. |
| **Strand** | A typed link between two memories (`near`, `caused`, `supersedes`) — any scope, cross-project included. |
| **Topic** (product word: **spool**) | The required grouping: every memory belongs to a topic, derived from its source by default; **category** and **sub-category** optional. Organization, not routing. |
| **The loom** (code: `Storer`) | The write path. Chunks verbatim, assigns a topic, embeds, appends. No LLM involved. |
| **Export** (`Exchange` port) | Snapshots of memories — file, git remote, S3 — so memories can live wherever you keep things. |

*Historical vocabulary* — Room, Tunnel, Walk, Scribe — was the v1 spatial design, Phase-0-measured and cut; the record is preserved under [docs/archive/](docs/archive/). Retrieval is deliberately flat: auto-routing to topics showed no measurable gain (Phase 0); explicit topic scoping is just a filter.

### How recall works (measured in Phase 0)

1. **Two legs.** Vector kNN over normalized embeddings, plus FTS5 BM25 over the full verbatim text — the lexical leg sees what short-window embedders truncate.

2. **Rank fusion.** RRF over the two ranked lists; no score calibration between modalities.

3. **Explainable.** Every recall returns an explanation record: embedder id, both leg lists, the fused order. Explicit scope filters (project, topic, category) narrow on demand.

Auto-routing queries into topic clusters was tested across four placement families and a rooms-routed sweep — no gain anywhere, so retrieval is one flat index. Cut features (routing, positional bias, spreading activation, rerank) and their measurements are recorded in `eval/RESULTS.md`.

### Principles

- **Verbatim first.** No LLM is involved when a memory is written. Nothing is summarized away.

- **Local by default.** No cloud calls are required. Your data stays on your machine.

- **One install.** The CLI and the desktop app share the same core library; the MCP server is a separate thin package (`loci`) over the same functional API.

- **Inspectable.** If the spatial features help, you should be able to see why. If they don't, you should be able to see that too.

## Language plan

MemCore starts as a **Python reference implementation**. The measured design is [docs/design.md](docs/design.md), built on ports and adapters with [docs/archive/design.md](docs/archive/design.md) retained as the store-schema and profile reference (retrieval superseded). Everything stays ports and adapters, so the eventual port to Rust (or another compiled language) is a mechanical translation of interfaces, not a redesign. Nothing in the design depends on Python-specific machinery.

When the port happens, the Rust crate catalogue lives in [docs/rust-stack.md](docs/rust-stack.md); until then the active catalogue of Python dependencies and their adoption rules is [docs/stack.md](docs/stack.md).

Why Python first:

- The Phase 0 evaluation harness was already going to be Python (embedding model comparison, benchmark runners, answer-model stratification all live in that ecosystem).

- The ports-and-adapters design means `mem-core` is interface-shaped, not language-shaped. A later port writes adapters against the same traits.

- Python's startup cost per hook call (tens of ms vs a native binary's ~1ms) is a real cost that Phase 2 must measure; the daemon fallback in the design (long-lived MCP process holding warm embeddings) already answers it for the interactive paths.

## Phase 0: the verdict

The spatial thesis was the honest caveat here — and it was tested on 78 real sessions (229-chunk corpus, 68 QA pairs, paired bootstraps, six external review rounds; full record in `eval/RESULTS.md`). Verdicts: **hybrid vector+full-text fusion beats vector-only** (significant on MRR, borderline on recall; mechanism measured — for short-window embedders the lexical leg compensates for truncation, for long-window models the lift is genuine complementarity). **Routing showed no gain in any tested configuration.** Positional bias and trajectory are untestable statically; spreading was mildly dilutive; cross-encoder rerank reorders actively at zero net benefit and real cost. The embedding model remains **configuration, not a pin** — switching models is reconfig + re-embed, designed for upgrades as better models ship.

## Planned architecture

### Target repository architecture

The next architectural step is to separate the reusable memory library from
AI-facing protocol adapters. The diagram below describes the **target state**;
the repositories have not yet been renamed or split.

<p align="center">
  <img src="docs/memory-architecture.svg" alt="Target architecture: memory-connectors imports memory-core as a library" width="760" />
</p>

- **`memory-core`** (currently `mem-core`): owns storage, retrieval, embedding,
  temporal semantics, provenance, typed strands and the public memory API.
  It must not depend on MCP, A2A or client SDKs.
- **`memory-connectors`** (proposed): owns MCP/A2A servers, authentication,
  AI client adapters, onboarding and protocol interoperability tests.
  It consumes the versioned core library; the dependency is one-way.

**Migration sequence:** [PR #12](../../pull/12) introduces LanceDB as an
optional vector index while SQLite remains canonical. A subsequent
[full LanceDB integration](../../issues/15) will evaluate canonical storage,
full-text search, temporal parity and rollback. The repository rename and
protocol extraction are tracked in [issue #14](../../issues/14); existing
connector work in [PR #13](../../pull/13) is preserved as the extraction source.

### Existing layout and earlier roadmap

```
mem-core/
src/mem_core/   storer, recall, fusion, storage, sync (palaces), wiring (no UI/transport deps)
src/mem_cli/    mem-core ingest | recall | status | export | sync  (used by hooks)
app/              Tauri desktop app (topic & strand browser, retrieval inspector)
ui/               frontend for the Tauri app
eval/             evaluation harness (imports mem_core directly)
```

- **`src/mem_core/`** — the domain logic. Everything downstream calls it; it calls nothing downstream (no UI, no transport deps).
- **`src/mem_cli/`** — the `mem-core` command, a thin wrapper over the core.
- **MCP server** — split into its own repo (`loci`); a fastmcp wrapper calling the same `mem_core.wiring` functional API.
- **`app/` + `ui/`** — the Tauri shell and its frontend for the inspector (Phase 3).
- **`eval/`** — Phase 0 harness (landed); the evaluation machinery that decided the design.

**Storage:** one SQLite file (WAL mode) holds the canonical memories, embeddings, topics, and strands. Full-text search uses FTS5 over verbatim content. Vector search defaults to sqlite-vec with an exact-scan fallback; an optional first-party LanceDB adapter stores a derived vector index in a local directory. Export/sync runs through the `Exchange` port — canonical NDJSON envelopes to file, git, or S3 — never a live database file. Cross-machine sharing runs through **palaces** ([docs/design.md](docs/design.md) §13): a shared git repo of one Markdown file per memory — `mem-core sync <palace>` pulls, embeds and pushes with counts-only reports, and no LLM anywhere in the path.

**Swappable parts:** every engine — embeddings, vector index, full-text search, topic classifiers, document miners, transports — sits behind a port in `mem-core`, so the system can grow from a local library to a server profile without changing core logic. The catalogue of defaults, alternatives and the growth ladder is in [docs/stack.md](docs/stack.md).

**Design:** [docs/design.md](docs/design.md); the superseded original draft is [docs/archive/design.md](docs/archive/design.md).

**Embeddings:** an ONNX model run in-process via fastembed, downloaded and cached on first run. A local Ollama endpoint is a supported alternative.

**Interfaces:** CLI commands (for Claude Code hooks), an MCP server (stdio for local clients, Streamable HTTP for remote ones), and the Tauri app.

## Planned usage

```sh
mem-core save  --project orion "Decided to move session auth to short-lived tokens because ..."
mem-core recall "why did we change session auth?"
mem-core topics             # topic taxonomy browser
mem-core status             # store stats
mem-core export --to git     # memories to a git remote / S3 / file
mem-core sync team-otter           # one palace cycle: pull, judge (off), push — counts only
mem-core sync team-otter --dry-run # print the push plan, write nothing
mem-core sync-status team-otter    # the palace checkout's sync state
```

MCP tools `loci_status`, `loci_recall`, `loci_save`, `loci_fetch` (live) are served by the `loci` package over the same core; see that repo. Planned: `loci_topics`, `loci_export`.

### Scheduled sync

mem-core installs no scheduler of its own — any scheduler can run one cycle of `mem-core sync <palace>`. A crontab entry:

```cron
# every 15 minutes; use the full path to mem-core — cron's PATH is minimal
*/15 * * * * /usr/local/bin/mem-core sync team-otter
```

The Windows Task Scheduler equivalent:

```bat
schtasks /Create /SC MINUTE /MO 15 /TN "MemCore sync" /TR "mem-core sync team-otter"
```

Prefer one long-running process over a scheduler? `mem-core sync team-otter --loop --interval 15m --threshold 200` runs a cycle when the pending outbox count reaches the threshold or the interval elapses, until interrupted.

## Choose a vector backend

SQLite remains the default: a normal `uv sync` or `pip install mem-core-mem`
does not install LanceDB. To enable the optional backend in a checkout:

```sh
uv sync --frozen --extra lancedb
```

For an installed package, use `pip install 'mem-core-mem[lancedb]'`. Select the
backend in the instance's YAML settings before starting the instance:

```yaml
vector_index:
  # sqlite_vec keeps the default SQLite index; lancedb uses the optional local backend.
  backend: lancedb
  lancedb_path: ""  # Empty derives a sibling directory: <SQLite database path>.lancedb
  lancedb_table: memories
```

The default value of `backend` is `sqlite_vec`. An application embedding the
core can load its complete instance configuration with
`load_settings("instance-settings.yaml")`; CLI and MCP processes read the
bundled settings plus `DYNACONF_` environment overrides at startup. For example,
set `DYNACONF_VECTOR_INDEX__BACKEND=lancedb` in the process environment. Use
`uv run --extra lancedb mem-core ...` for commands in a checkout so uv retains the
optional dependency. A missing extra or an invalid backend is an explicit
configuration error.

LanceDB changes the vector index only. SQLite continues to own the verbatim
text, stored embeddings, metadata, strands, and FTS5 lexical search. The index
is reconciled from SQLite at startup and before LanceDB searches, so an
existing instance can switch backends without downloading an embedding model
or re-embedding its memories. Changing the embedding model still requires
the normal `re-embed` operation. Each instance needs its own local LanceDB
directory/table; an empty `lancedb_path` follows that instance's SQLite path.
Remote database URIs are not supported by this adapter.

The initial LanceDB adapter uses exact vector search with the same L2 score
convention and project/topic scoping as sqlite-vec. It does not yet introduce
an approximate index or a performance claim. Reconciliation reads canonical
vectors, which adds work for large stores; future incremental indexing can
address that cost without changing the backend selection.
Pinned as best-effort on local FS — not a supported multi-writer contract.

The default and LanceDB installations run the full test suite separately on
Linux, macOS (Apple Silicon), and Windows in CI. LanceDB 0.42.1 publishes
binary wheels for Linux x86-64/ARM64, Windows x86-64, and macOS Apple Silicon;
the optional backend on other platforms may require a source build. See
[the dependency catalogue](docs/stack.md#1-storage-and-vector-search) for
the version, license, and upstream support references.

Pass `history: true` to `mem_core_fetch` to follow `supersedes` links in both
directions from a memory. The response includes the requested memory and lists
versions in event-time order, with unknown dates last. The traversal takes up
to 128 memories in breadth-first order, breaking ties by strand ID.
`retrieval.fetch_max_chars` limits the content of each memory (2,048 characters
by default). `retrieval.fetch_history_max_chars` limits the full history
response to 16,384 characters by default, including metadata and markers.
The response marks omitted history and dangling links.

## Phone access

Phone apps cannot reach `localhost`. Connecting MemCore to Claude or ChatGPT on a phone requires a remote MCP endpoint over HTTPS with OAuth, exposed through a tunnel from an always-on machine. Anything returned by a recall leaves your machine and enters that conversation, so the remote endpoint is designed as a separate security zone: read-mostly tools, a project allowlist, and its own credentials. See [PLAN.md](PLAN.md), Phase 5.

## Supported platforms (target)

Linux, macOS (Intel and Apple Silicon) and Windows. The Python reference implementation ships on all three via pip/uv; a compiled single-binary distribution is a later phase.

## Prior art and credits

Research notes with sources live in [docs/archive/prior-art.md](docs/archive/prior-art.md). A scan of the wider memory-systems landscape (papers and projects; two passes, October 2026) is in [docs/archive/research-scan.md](docs/archive/research-scan.md) — including surveys of shipping open-source systems (§10) and commercial platform memory (§11). The record of how each open design question was closed is in [docs/archive/open-questions.md](docs/archive/open-questions.md).

- MemPalace popularized the palace metaphor, verbatim storage and tiered loading for AI memory.

- ENGRAM and Cognee are useful references for typed memory and graph-based memory respectively. (Three unrelated "engrams" now exist: the DeepSeek "Engram" conditional-memory module, and the single-author EngramaBench benchmark — see the prior-art notes.)

- The method of loci itself is a classical Greek and Roman mnemonic technique.

## License

Apache-2.0 — see [LICENSE](LICENSE).
