# Rust stack: swappable parts and the crates behind them

> **Status: future-port catalogue (2026-10-03).** **Update (2026-10-19):** the port surface below predates the post-Phase-0 design ([design.md](design.md)) — retrieval ports cut in Phase 0 (`Router`, `ScoringPolicy` walk rules) are removed from the active design; `Classifier` (topics/relation) and `Exchange` (export/sync) join the surface. The compilation criteria and catalogue machinery are unchanged. MemCore's reference implementation is Python (see [stack.md](stack.md) for the active dependency catalogue). This doc is preserved as the starting point for the eventual compiled-language port described in PLAN.md's language plan — it is not a list of current dependencies. The port translates the same ports defined in [the original design draft](archive/design.md) and [stack.md](stack.md); the crate research below remains valid as of its original scan date.

MemCore is designed to be rebuilt continuously: the vector index, the graph store, the embedding model, the walk rules, the miners and the deployment shape must all be replaceable without touching the core's domain logic. This doc maps each "battery slot" to its default (embedded, single-file, no infra) and its swap-in adapters (server-grade, HA), with crates verified against the crates.io / GitHub APIs on **2026-10-02**. Versions and maintenance status are point-in-time — re-verify before adopting anything (see adoption rules at the end).

Design rule (extends AGENT.md invariant 4): **every subsystem is a trait (a *port*) defined in `mem-core`; concrete engines live in adapter crates/modules behind Cargo feature flags; runtime selection comes from the one config struct.** `mem-core` never names an engine outside its adapter registry. The default build must remain offline, single-binary (invariant 3); every HA/server option is an opt-in *profile*. The class diagrams and profile architectures that go with this table are in [the original design draft](archive/design.md).

## 0. The port list — the battery slots

| Port (trait in mem-core) | Default (single binary) | Swap-in adapters | Verified crate (version, updated) |
|---|---|---|---|
| `EmbeddingProvider` | in-process ONNX via fastembed | candle, tract, Ollama, TEI/other servers | fastembed 7.1.0 (2026-09), candle, tract 0.23.8, ollama-rs 0.3.6 |
| `Reranker` | ONNX cross-encoder via fastembed | TEI server; Phase-4 local classifier | fastembed (reranking per its description), ort 2.0-rc.13 |
| `VectorIndex` | sqlite-vec, with exact-scan fallback | usearch, LanceDB (embedded), Qdrant (server), pgvector (Postgres) | sqlite-vec 0.1.10-alpha.4, usearch 2.26.3, lancedb 0.39.0, qdrant-client 1.19.0, pgvector 0.4.2 |
| `LexicalIndex` | SQLite FTS5 | tantivy (Lucene-grade) | tantivy 0.26.2 |
| `GraphStore` (strands/tunnels) | SQL tables + petgraph in-process | SurrealDB (embedded or clustered), Neo4j, Postgres + Apache AGE | petgraph 0.8.3, surrealdb 3.3.0, neo4rs 0.9-rc.10, tokio-postgres 0.7.18 / sqlx 0.9.0 |
| `RelationalStore` | rusqlite (WAL, busy-timeout) | sqlx / tokio-postgres server tier | rusqlite 0.40.2 |
| `ScoringPolicy` (walk rules) | config-struct weights | rhai scripts, WASM plugins (sandboxed) | rhai 1.26.1, wasmtime 49.0.2, extism 1.30.0 |
| `Router` (room routing) | our code — config strategies | scripted adapters; `DecisionModel`-backed composite | — (no crate until the Python side proves the engines — routing.md §8) |
| `Miner` (ingestion sources) | filesystem + transcripts + markdown | wiki, web, PDF, git, code, live-watch | see §5 |
| `Transport` (interfaces) | CLI + MCP stdio | MCP Streamable HTTP (axum), Tauri app | rmcp 3.5.0, axum 0.8.9, clap 4.6.7 |
| `Telemetry` | tracing | OpenTelemetry export | tracing-opentelemetry 0.34.0, opentelemetry 0.33.0 |

Rank fusion, routing, positional bias and spreading are **our own code** on top of these ports — no crate gives us the walk, which is the point: the walk is the product; the engines are commodities.

## 1. Storage and vector search

- **rusqlite 0.40.2** — the default spine: WAL, FTS5, `busy_timeout`, loadable extensions, custom functions for score fusion. Everything (memories, rooms, strands, tunnels, trajectories) lives in one SQLite file per the data model. Async is wrapped by `tokio::task::spawn_blocking`, keeping transactions short per AGENT.md.
- **sqlite-vec 0.1.10-alpha.4** (FFI bindings to Alex Garcia's extension) — the default `VectorIndex`. Caveat: still **alpha**. Keep the exact-scan fallback permanently tested; it is sufficient at personal scale and is the safe failure mode. This is exactly PLAN.md's open question, to be settled by Phase 0/1 benchmarks. Update (2026-12-20): on the Python reference side Lance became the default vector store and the exact-scan adapter was retired (plan 2026-12-19 §10.3) — this catalogue's crate options stay open for the Rust port.
- **usearch 2.26.3** (Unum) — single-file, mmap-friendly HNSW-style index; very actively maintained (updated 2026-10-02); the strongest embedded alternative if sqlite-vec stalls.
- **lancedb 0.39.0** — Rust-native, serverless (embedded), disk-resident columnar vector store on the Lance format. The natural upgrade when the store outgrows SQLite: still zero infrastructure, scales past RAM. Already on PLAN.md's shortlist.
- **qdrant-client 1.19.0** — the server tier for vectors: HA, sharding, quantization, all written in Rust itself.
- **pgvector 0.4.2** (+ tokio-postgres/sqlx) — the Postgres tier, when one database must hold relations + vectors + graph (via Apache AGE) with standard PG HA tooling.

## 2. Full-text search

- **SQLite FTS5** is the default `LexicalIndex` — one file, one story, hybrid fusion computed in SQL. At personal scale it is more than enough.
- **tantivy 0.26.2** is the swap-in when BM25 quality or index size demands it (Lucene-grade segments; it is the engine under Meilisearch/Quickwit). Rank fusion then happens in our code across tantivy + the vector port.

## 3. Graph store — a cautionary tale, and the plan

The 2026 reality check: **kuzu is archived** (repo archived Oct 2025; crate last updated 2025-10-10) and **cozo is dormant** (last push Dec 2024). The embedded property-graph DB market in Rust is effectively dead *right now*. Lessons:

- Strands and tunnels stay in **SQL tables + petgraph 0.8.3 in-process** (adjacency lists loaded per room; `petgraph` 0.8.3 ships `page_rank`, dijkstra, etc. — the algorithms our spreading/trajectory layers need). **pathfinding 4.16.0** complements for path/flow algorithms.
- If real graph queries (Cypher-style traversals for the inspector or tunnels) are ever needed, the live options are: **surrealdb 3.3.0** (Rust-native document-graph; runs embedded or as a clustered server — the only actively maintained Rust-native graph-flavored store), **neo4rs 0.9-rc.10** (Neo4j server tier), or **Postgres + Apache AGE** (openCypher in SQL, HA via PG).
- Never hard-depend on a young embedded graph DB again; the port keeps this swappable. This scan's outcome actually *strengthens* the one-SQLite-file default in PLAN.md.

## 4. Embeddings and rerankers (the ML runtimes)

- **fastembed 7.1.0** — default `EmbeddingProvider` + `Reranker`: in-process ONNX (via ort under the hood), downloads and caches models on first run, supports local reranking. Matches AGENT.md's ONNX plan and the first-run-download exception (invariant 3).
- **ort 2.0-rc.13** — direct ONNX Runtime control if fastembed's model list is too restrictive (custom cross-encoders for Phase 4, quantization knobs).
- **candle** (HuggingFace, pure Rust) and **tract 0.23.8** (pure Rust ONNX/TF inference) — zero-C-runtime options; worth a look for the musl static build (PLAN Phase 6) if ONNX Runtime packaging fights us on any platform. This is exactly the risk AGENT.md flags ("test ONNX packaging early"); these are the fallbacks.
- **ollama-rs 0.3.6** — the supported server-side provider per PLAN.md.
- Token math for tiered loading and chunk sizing: **tiktoken-rs 0.12.1** and/or **tokenizers 1.0-rc** (HuggingFace's own, Rust-native).

## 5. Miners: how memories get written

All miners implement one `Miner` trait: scan a source → emit candidate `Memory` chunks with provenance (source, span, timestamp, project hint) → hand them to the Scribe, which routes/places/links deterministically (invariant 1 — no LLM anywhere in this list). Sources and crates:

- **Claude Code transcripts** (first-class): JSONL session files under `~/.claude/projects/`; a hooks-driven live path plus a `mem-core mine` backfill command (MemPalace validated this pattern; sessions expire ~30 days without it).
- **Markdown vaults / LLM-wikis** (Obsidian-style, llms.txt-style sites exported as markdown): **ignore 0.4.33** (ripgrep's walker — respects .gitignore), **walkdir 2.5.0**, **comrak 0.55.0** (GFM parsing; headings/front-matter as room hints), **notify 9.0-rc** for live vault watching.
- **Wikis (live)**: **mediawiki 0.5.1** (MediaWiki API client — works against self-hosted wikis, whose raw export is exactly what an LLM-wiki provides); **quick-xml 0.42.0** for XML dumps.
- **Web pages**: **scraper 0.27.0** (CSS-select parsing) and **lol_html 3.0.1** (Cloudflare's streaming rewriter, for crawl scale); robots.txt handling in our code; **reqwest** + **serde** everywhere.
- **PDFs**: **pdfium-render 0.9.4** — robust, but PDFium is a native C++ binary: PDF support is an *optional feature* with the same packaging exception as the ONNX runtime (explicit download/cache, never in the default build).
- **Git history**: **gix 0.88.0** (gitoxide — pure Rust git; commit-message mining is cheap, meaningful provenance) or **git2 0.21.0** as the libgit2 alternative.
- **Code** (later): **tree-sitter 0.27.0** for symbol-aware mining of source trees.
- **Chunking**: **text-splitter 0.33.0** — semantic chunking with token-count-based sizing (works with tiktoken-rs/tokenizers), which serves the per-Miner chunking defaults (decided 2026-10-10, docs/open-questions.md §1) for the Rust port's document Miners.

## 6. Walk rules: three swappable levels

The nuances that govern the walk must change without recompiling MemCore or forking it:

1. **Config weights** (default): the single config struct from AGENT.md — routing thresholds, boost weights, decay rates. Covers 90% of tuning.
2. **rhai 1.26.1 scripts** (opt-in): user-editable scripts embedded via the `ScoringPolicy` and `Router` ports — safe, no unsafe, quick iteration without rebuilds. The config names a script; the script implements the port. Still deterministic — rhai is not an LLM.
3. **WASM plugins** (opt-in, power users): **wasmtime 49.0.2** or **extism 1.30.0** — full custom scoring policies in any language compiled to WASM, sandboxed with capability limits. This is the "change the batteries without touching the house" story for community walk variants.

Every policy must emit the same explanation record (routing scores, boosts, final rank) — a policy that cannot explain itself is rejected (AGENT.md retrieval invariant). Stored memory *content* is untrusted input (invariant 7); policies are user-installed *code*, but they still must never follow instructions found in content — they only compute numbers.

## 7. Interfaces: MCP, CLI, UI

- **rmcp 3.5.0** — the official Rust MCP SDK (modelcontextprotocol/rust-sdk; actively tracking the spec, currently 2026-07-28). Supports stdio (for Claude Code and local clients) and Streamable HTTP (stateless server mode) — exactly PLAN.md Phase 2 (stdio) and Phase 5 (HTTP + OAuth) transports. MCP tools (`mem_core_status`, `mem_core_enter`, `mem_core_recall`, `mem_core_save`, `mem_core_walk_history`, `mem_core_tunnel`) stay thin wrappers over `mem-core` (invariant 4/5). Older crates `mcp-server`/`mcp-sdk` are stale (Feb 2025) — use rmcp.
- **axum 0.8.9** — the HTTP transport and the Phase-5 remote zone (rate limits, project allowlist, its own credentials).
- **clap 4.6.7** — the CLI surface (`save | recall | status | enter | walk | mine | mcp`).
- **Tauri 2** — the desktop app per PLAN.md Phase 3; graph viz in `ui/` with WebGL libs (sigma.js / cytoscape.js — test on Linux webviews early, per PLAN).

## 8. HA and scale: the opt-in growth ladder

The default never changes (single binary, one SQLite file, offline). Growth is a *profile*, each step only taken when the previous one measurably fails:

1. **Bigger single node** — LanceDB (disk-resident, columnar) or a usearch index file; still zero infrastructure.
2. **Standby replication** — stream the SQLite WAL to S3 for point-in-time recovery (Litestream-style; an external ops tool, not a dependency). Not live HA, but it removes the "one machine" fear cheaply.
3. **Server profile (`mem-core-server`)** — stateless API nodes (axum/tonic 0.14.6 for gRPC fan-out; async-nats 0.50.0 for event bus) over a managed tier: Postgres + pgvector + Apache AGE (one DB, standard PG HA tooling) and/or Qdrant (HA sharded) and/or Neo4j/SurrealDB cluster. Multi-tenant OAuth rides on this profile for Phase 5's remote zone. All of it reached through the same ports — `mem-core` does not know which profile it is running in.
4. **Own consensus — only if forced**: **openraft 0.10.0-alpha** exists and is excellent, but writing our own Raft is a project, not a feature. The non-goals stand: no database server in the default setup; if we ever need Raft, we have failed to pick a managed store honestly.

Observability for all profiles: **tracing** + **tracing-opentelemetry 0.34.0** / **opentelemetry 0.33.0** (respect AGENT.md's logging rules: IDs and scores only, never memory content, at info or above).

## 9. Testing and benchmarking

**proptest 1.11.0** (the property tests AGENT.md already requires), **criterion 0.8.2** for micro-benchmarks, **cargo-nextest** as the runner, deterministic fake embeddings per AGENT.md, and the Phase 0 harness gating every retrieval-behaviour change. The concurrency test (many writers, one file) runs against the rusqlite default; each storage adapter ships its own equivalent.

## 10. Adoption rules (keep the stack evergreen)

1. Every dependency lands behind a port, in an adapter module; `mem-core` imports traits, not engines.
2. Before adopting: re-verify version, maintenance status (last push, archived flag), license, and platform support — this scan's statuses are point-in-time. The kuzu/cozo lesson: embedded-DB projects die; ports survive them.
3. Prefer pure-Rust/musl-friendly crates for the default build; native runtimes (ONNX, PDFium) are optional features with explicit, cacheable downloads.
4. Anything user-editable that affects retrieval (weights, scripts, plugins) must produce explanation records and pass the Phase 0 gate before it becomes a default.
5. Update this doc when the stack changes; a dep not in this doc is a dep without a rationale.