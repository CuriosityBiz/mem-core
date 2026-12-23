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
| **Memory** | A verbatim chunk of conversation, stored with its provenance and validity window (its vector lives in the derived Lance table — single-copy embeddings). |
| **Strand** | A typed link between two memories (`near`, `caused`, `supersedes`) — any scope, cross-project included. |
| **Topic** (product word: **spool**) | The required grouping: every memory belongs to a topic, derived from its source by default; **category** and **sub-category** optional. Organization, not routing. |
| **The loom** (code: `Storer`) | The write path. Chunks verbatim, assigns a topic, embeds, appends. No LLM involved. |
| **Export** (`Exchange` port) | Snapshots of memories — file, git remote, S3 — so memories can live wherever you keep things. |

*Historical vocabulary* — Room, Tunnel, Walk, Scribe — was the v1 spatial design, Phase-0-measured and cut; the record is preserved under [docs/archive/](docs/archive/). Retrieval is deliberately flat: auto-routing to topics showed no measurable gain (Phase 0); explicit topic scoping is just a filter.

### How recall works (measured in Phase 0)

*(Phase 0 — FTS5-era baseline: the retrieval engines still default to FTS5 + sqlite-vec; LanceDB is an opt-in backend — see "Choose a retrieval backend" below.)*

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

**Migration sequence:** [PR #12](../../pull/12) introduced LanceDB as an
optional vector index while SQLite remained canonical. The full integration
asked for in [issue #15](../../issues/15) landed as plan 2026-12-19
(segments L1–L6): LanceDB is now a complete, equal retrieval backend — vector
kNN plus native full-text — available as an opt-in (owner decision
2026-12-20, plan §11), while the default engines stay sqlite-vec + FTS5 and
SQLite stays canonical for text and metadata. The stored vectors live only in
the Lance table under either engine choice (single-copy embeddings, plan §10).
The repository rename and protocol extraction are tracked in
[issue #14](../../issues/14); existing connector work in
[PR #13](../../pull/13) is preserved as the extraction source.

### Existing layout and earlier roadmap

```
mem-core/
src/mem_core/   storer, recall, fusion, storage, sync (clusters), wiring (no UI/transport deps)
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

**Storage:** one SQLite file (WAL mode) holds the canonical memories, topics, and strands — and, under the shipped all-sqlite default, the stored vectors too (the vec0 `memories_vec` table is the store of record; plan 2026-12-21 §3.2). `vector_index.store: lance` instead stores the vectors in a Lance table (single-copy embeddings, plan 2026-12-19 §10) and the vec0 table becomes a derived mirror; a store switch is copy-first in BOTH directions — rows not yet known to the target store are published from the source on switch (the vec0 mirror feeds the Lance table on the Lance-engine cells; the Lance table feeds vec0 when switching back to the all-sqlite store), so a switch never deletes a vector in either direction; re-embed only for dim changes, no model call (plan 2026-12-21 §3.4). Retrieval engines default to sqlite-vec + FTS5 (plan §11); LanceDB native kNN + full-text BM25 is the opt-in engine (plan §5 L5). The `lancedb` extra is required only on the `store: lance` / Lance-engine paths — the all-sqlite default needs none. Export/sync runs through the `Exchange` port — canonical NDJSON envelopes to file, git, or S3 — never a live database file. Vectors do not travel in the envelope: a `with_vectors=True` export refuses with a typed `ExchangeError` (a fresh install re-embeds). Cross-machine sharing runs through **clusters** ([docs/design.md](docs/design.md) §13) — syncable groups of memories, one shared git repo per group (team, project, family) with one Markdown file per memory. The repo tree is cluster layout v2: `<topic>[/<category>[/<sub-category>]]/<memory_id>.md` — the file name is the memory id, a level appears only when the memory carries it — beside `strands/`, `occurrences/` and `judgments/`. `mem-core sync <cluster>` pulls, embeds and pushes with counts-only reports, and no LLM anywhere in the path; deletion is final with no tombstones — a memory file absent after a pull is the delete order, and git history is the undo.

**Swappable parts:** every engine — embeddings, vector index, full-text search, topic classifiers, document miners, transports — sits behind a port in `mem-core`, so the system can grow from a local library to a server profile without changing core logic. The catalogue of defaults, alternatives and the growth ladder is in [docs/stack.md](docs/stack.md).

**Design:** [docs/design.md](docs/design.md); the superseded original draft is [docs/archive/design.md](docs/archive/design.md).

**Embeddings:** sentence-transformers 6.1.0 run in-process (PyTorch; docs/design.md §5), models downloaded and cached on first run. A local Ollama endpoint is a supported alternative.

**Interfaces:** CLI commands (for Claude Code hooks), an MCP server (stdio for local clients, Streamable HTTP for remote ones), and the Tauri app.

## Planned usage

```sh
mem-core save  --project orion "Decided to move session auth to short-lived tokens because ..."
mem-core recall "why did we change session auth?"
mem-core topics             # topic taxonomy browser
mem-core status             # store stats
mem-core export --to git     # memories to a git remote / S3 / file
mem-core sync team-otter           # one cluster cycle: pull, judge (off), push — counts only
mem-core sync team-otter --dry-run # print the push plan, write nothing
mem-core sync-status team-otter    # the cluster checkout's sync state
```

MCP tools `loci_status`, `loci_recall`, `loci_save`, `loci_fetch` (live) are served by the `loci` package over the same core; see that repo. Planned: `loci_topics`, `loci_export`.

### Scheduled sync

mem-core installs no scheduler of its own — any scheduler can run one cycle of `mem-core sync <cluster>`. A crontab entry:

```cron
# every 15 minutes; use the full path to mem-core — cron's PATH is minimal
*/15 * * * * /usr/local/bin/mem-core sync team-otter
```

The Windows Task Scheduler equivalent:

```bat
schtasks /Create /SC MINUTE /MO 15 /TN "MemCore sync" /TR "mem-core sync team-otter"
```

Prefer one long-running process over a scheduler? `mem-core sync team-otter --loop --interval 15m --threshold 200` runs a cycle when the pending outbox count reaches the threshold or the interval elapses, until interrupted.

## Choose a retrieval backend

The default retrieval engines are **sqlite-vec + FTS5** (owner decision
2026-12-20, plan §11) — the original legs. LanceDB is the opt-in backend
(plan §5 L5): one local Lance table holds the vector kNN and the full-text
BM25 lexical leg. The `lancedb` extra is required only on the
`vector_index.store: lance` path — the Lance store and the Lance engine
(single-copy embeddings, plan §10); the shipped all-sqlite default
(`store: sqlite`) keeps the vectors in the vec0 table and needs no extra
(plan 2026-12-21 §3.2). For the Lance cell, install:

```sh
uv sync --extra lancedb
```

For an installed package, use `pip install 'mem-core-mem[lancedb]'`. A missing
extra is an explicit configuration error (`mem-core[lancedb]`), never a silent
fallback — under either engine choice.

The store key decides where vectors live: the default install is
all-sqlite (the vec0 table is the store of record — no extra needed);
opting into `vector_index.store: lance` lets you use the Lance engines on
both legs; switching stores never loses vectors (copy-first with a union
fill), but changing the embedding width needs `mem-core re-embed` first.
See [docs/stack.md](docs/stack.md) for the full matrix. CLI and MCP processes read the bundled
settings plus `DYNACONF_` environment overrides; in a checkout use
`uv run --extra lancedb mem-core ...` so uv retains the dependency.

### Opt in to LanceDB (both legs on one table)

To run both retrieval legs on the one Lance table, set **both** keys in the
instance YAML:

```yaml
vector_index:
  store: lance
  backend: lancedb
lexical_index:
  backend: lancedb
```

The CLI and MCP processes have no instance YAML — set the same pair as
environment variables instead:

```sh
DYNACONF_VECTOR_INDEX__STORE=lance \
DYNACONF_VECTOR_INDEX__BACKEND=lancedb \
DYNACONF_LEXICAL_INDEX__BACKEND=lancedb \
mem-core recall "..."
```

Both keys need the Lance store: `vector_index.store: lance` makes the Lance
table the store of record, and both legs read that one table. The coupling is
the store axis, not the engine pair — `lexical_index: lancedb` requires a
Lance table (`store: lance` or `vector_index.backend: lancedb`, validated at
config load, plan 2026-12-21 §1.3), so `sqlite_vec` vectors with Lance
lexical (cell C) is equally valid. The `sqlite_vec` + `fts5` pair is the
shipped default (plan §11); under the all-sqlite store no `lancedb` extra is
needed at all.

### How the Lance backend works

SQLite remains canonical: it owns the verbatim text, metadata, and strands.
The Lance table is the vector store of record — single-copy embeddings (plan
§10): it holds the only stored copy of every vector, plus the `content`
column the lexical leg indexes. It reconciles against SQLite at startup and
before searches (text and scope metadata; vectors are copied from the existing
Lance table, never from SQLite), so an existing instance switches backends
without downloading an embedding model or re-embedding its memories (changing
the embedding model still needs the normal `re-embed`). A lost Lance table
means the stored vectors are gone: `mem-core re-embed` regenerates them from
content. Each instance needs its own local Lance directory/table; an empty
`lancedb_path` follows that instance's SQLite path. Remote database URIs are
not supported.

**Upgrade note.** An existing pre-PR install loses its stored vectors at
migration 005: the Lance table did not exist before the upgrade, and the
migration drops the SQLite embedding blobs without copying them anywhere.
Run `mem-core re-embed` once after upgrading to regenerate them — until
then recall is lexical-only.

The vector leg uses exact flat search with the same L2 score convention and
project/topic scoping as sqlite-vec (an ANN index is a quality-gated opt-in,
off by default). The lexical leg is LanceDB's native full-text index,
configured toward FTS5's tokenizer defaults (no stemming, no stop-word
removal, ASCII folding on — measured top-k overlap with FTS5: Jaccard@5 0.958
on the parity fixture corpus, plan §3.2). Reconciliation re-reads canonical
text and metadata, which adds work for large stores. Pinned as best-effort on
local FS — not a supported multi-writer contract.

The default and Lance installations run the full test suite separately in
CI, currently Linux-only: the macOS and Windows jobs were disabled
2026-12-18 after a runner-image update broke an FTS5 reopen test on macos-15
(see the note in `.github/workflows/pr-tests.yml`) and return once that path
is re-verified there. LanceDB 0.42.1 publishes binary wheels for Linux
x86-64/ARM64, Windows x86-64, and macOS Apple Silicon; other platforms may
require a source build. See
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
