# Python stack: swappable parts and the packages behind them

The active dependency catalogue for the Python reference implementation, mirroring the port structure in [design.md](archive/design.md) §4. Every engine — embeddings, vector index, full-text search, graph store, walk rules, miners, transports — sits behind a port so the system can grow without touching core logic. The future compiled-language port is catalogued in [rust-stack.md](rust-stack.md).

**Design rule (extends AGENT.md invariant 4):** every subsystem is a port (a Protocol/ABC) defined in `tantu_core`; concrete engines live in adapter modules behind optional extras, selected at runtime from the one config object. `tantu_core` never names an engine outside its adapter registry. The default install must remain offline, single-store (invariant 3); every HA/server option is an opt-in profile. Versions below were verified against PyPI on **2026-10-03** — re-verify before adopting (adoption rules at the end).

**Code platform (AGENT.md conventions):** Python **3.14+** floor (validated 2026-10-10: onnxruntime/torch have no cp315 wheels, so 3.15 would block fastembed and sentence-transformers — bump when onnxruntime ships cp315 stable); **asyncio-first** core (`async def` port methods, sync engines wrapped with `asyncio.to_thread`); **coverage ≥80%** enforced in pytest config; imports at module top, lazy only for optional/heavy engines (function-level imports or `importlib.util.LazyLoader` — 3.15 has no native lazy-import feature); one class per file, ports module holds the interfaces, adapters live per-implementation.

## 0. The port list — the battery slots

| Port (Protocol in tantu_core) | Default (single store) | Swap-in adapters | Verified package (version, updated) |
|---|---|---|---|
| `EmbeddingProvider` | fastembed (ONNX in-process) | Ollama, TEI/other servers, sentence-transformers | fastembed 0.8.1 (2026-09-22) |
| `Reranker` | fastembed cross-encoder | TEI server; sentence-transformers CrossEncoder; Phase-4 local classifier | fastembed 0.8.1 |
| `VectorIndex` | sqlite-vec, with exact-scan fallback | FAISS/hnswlib/usearch (libraries), LanceDB (embedded), Qdrant/Milvus/Weaviate (server), pgvector (Postgres) | sqlite-vec 0.1.9 stable (0.1.10a4 alpha), lancedb 0.39.0 |
| `LexicalIndex` | SQLite FTS5 | tantivy (Lucene-grade) | tantivy 0.26.2 (official Python bindings) |
| `GraphStore` (strands/tunnels) | SQL tables + networkx in-process | Postgres + Apache AGE, Neo4j, SurrealDB | networkx 3.7 |
| `RelationalStore` | stdlib `sqlite3` (WAL, busy-timeout) | asyncpg / psycopg server tier | — (stdlib) |
| ~~`ScoringPolicy`~~ (walk rules) — **cut in Phase 0** | — | scripted-policy level survives for `FusionPolicy`/`Classifier` adapters | wasmtime 49.0.0 (unchanged when used) |
| ~~`Router` (room routing)~~ — **removed post-Phase-0**: measured, no gain (eval/RESULTS.md; archive/routing.md) | — | topic scoping is a scope filter, not a router | — |
| `Classifier` (topics & relation decisions — was `DecisionModel` for routing) | provenance-derived default (topics) | nearest-label embedding (same EmbeddingProvider), SetFit-class local models; candidate list + licences: archive/routing.md §4 (cc-by-nc entry excluded) | eval-gated before defaulting (design.md §11) |
| `Miner` (ingestion sources) | filesystem + transcripts + markdown | wiki, web, PDF, git, code, live-watch | see §5 |
| `Transport` (interfaces) | CLI + MCP stdio (**fastmcp**) | MCP Streamable HTTP (fastmcp native), Tauri app | fastmcp 2.x (asyncio-native — verify at adoption), typer 0.27.2 |
| `Telemetry` | structlog | OpenTelemetry export | structlog 26.1.0, opentelemetry-api 1.45.0 |

Rank fusion, routing, positional bias and spreading are **our own code** on top of these ports — no package gives us the walk, which is the point: the walk is the product; the engines are commodities.

## 1. Storage and vector search

- **stdlib `sqlite3`** — the default spine: WAL, FTS5, `busy_timeout`, loadable extensions (sqlite-vec), custom functions for score fusion. Everything (memories, rooms, strands, tunnels, trajectories) lives in one SQLite file per the data model. Keep transactions short per AGENT.md; the stdlib driver is synchronous — if async is ever needed at the server tier, that is a server-profile adapter concern, not a core one.
- **sqlite-vec 0.1.9** (Alex Garcia's extension, pip package) — the default `VectorIndex`. Caveat: 0.1.10 is still **alpha** (0.1.10a4). Keep the exact-scan fallback permanently tested; it is sufficient at personal scale and is the safe failure mode. This is PLAN.md's open question, to be settled by Phase 0/1 benchmarks.
- **lancedb 0.39.0** — embedded, disk-resident columnar vector store on the Lance format. The natural upgrade when the store outgrows SQLite: still zero infrastructure, scales past RAM. Already on PLAN.md's shortlist.
- **Qdrant / pgvector** (server tier, via their official Python clients) — the HA vector tier.
- **Candidate memo:** every `VectorIndex` option compared — search quality, `Scope` pushdown, write atomicity, maintenance status — plus the Phase 0/1 gates that decide between them: [vector-backend-comparison.md](archive/vector-backend-comparison.md).
- **tantivy 0.26.2** — official Python bindings (the engine under Meilisearch/Quickwit); the LexicalIndex swap-in when BM25 quality demands it.

## 2. Graph algorithms

- **networkx 3.7** — pure-Python graph algorithms: pagerank, spreading-activation walks over loaded adjacency, shortest paths. The GraphStore port loads a room's strands/tunnels from SQL tables and runs algorithms in-process. Same caveat as the Rust scan: embedded graph *databases* are dead ends (kuzu archived, cozo dormant — verified 2026-10-02); SQL tables + in-process algorithms is both default and fallback.
- If graph algorithms ever become a latency bottleneck at scale, the port stays the same and the algorithm library can be swapped (e.g. GraphBLAS-backed) — the port is the contract, not the library.

## 3. Embeddings and rerankers (the ML runtimes)

- **fastembed 0.8.1** — default `EmbeddingProvider` + `Reranker`: in-process ONNX, downloads and caches models on first run, supports local cross-encoder reranking. Matches AGENT.md's ONNX plan and the first-run-download exception (invariant 3). *3.15 note: blocked by onnxruntime wheels — see the platform paragraph above; fine on the 3.14 floor.*
- **sentence-transformers 6.1.0** — the heavier full-featured alternative embedding provider (torch-based); opt-in extra, not default — it drags in PyTorch. Beyond alternative embeddings it is the fine-tuning, SetFit and CrossEncoder escape hatch (a `Reranker` swap-in and the Phase 4 classifier-experiment path), always behind the port, never a hard dependency.
- **Ollama (via its HTTP API)** — the supported server-side provider per PLAN.md.
- Token math for tiered loading and chunk sizing: **tiktoken 0.14.0**.
- **Embedding shortlist** (Phase 0 compares 2–3; all in fastembed's registry, all Apache-2.0, ONNX; registry verified 2026-10-10 — re-check before adoption per §8 rule 2):
  1. `sentence-transformers/all-MiniLM-L6-v2` — 384d, 0.09 GB, ~42 NDCG@10 (BEIR). The floor and the control: it is the model behind MemPalace's audited results, so it anchors the room-separation comparison.
  2. `snowflake/snowflake-arctic-embed-m` — 768d, 0.43 GB, ~58 NDCG@10. SOTA-for-size at release (arXiv 2405.05374). Note: arctic v2.0 models are **not** in fastembed's registry — v1 family only.
  3. `mixedbread-ai/mxbai-embed-large-v1` — 1024d, ~0.7 GB, MTEB 64.68 (matches OpenAI `text-embedding-3-large` at 64.58).
  - Reserves: `BAAI/bge-small-en-v1.5` (384d, 0.067 GB, ~52 — stronger cheap floor if MiniLM separates rooms too weakly), `snowflake-arctic-embed-l` (1024d, ~1.3 GB, ~62) if mxbai disappoints.
  - The decider is **room separation** (Phase 0 layer-4 gate), not leaderboard MTEB. MemDelta protocol: model comparison is its own experiment; one model pinned per layer run.
  - Reranker coupling: registry cross-encoders are `BAAI/bge-reranker-base`, jina-reranker-v1-tiny/turbo, jina-reranker-v2-multilingual — no mxbai-family reranker exists; pick per quality, tokenizer family is secondary.

## 4. Configuration and validation

- **pydantic 2.13.5** — the typed config object, with JSON schema generated for tooling (archive/design.md §6). One config object, loaded via **dynaconf**: YAML files + env merge.
- **dynaconf (latest 3.x — verify at adoption)** — the settings loader: YAML + env merge, layered per profile. All tunables, model ids/dimensions and the model-cache directory live here; HF/fastembed models download once into the configured cache and are never re-downloaded.
- **platformdirs 4.12.3** — cross-platform data locations (AGENT.md invariant 6: no hard-coded paths).

## 5. Miners: how memories get written

All miners implement one `Miner` port: scan a source → emit candidate `Memory` chunks with provenance (source, span, timestamp, project hint) → hand them to the Scribe, which routes/places/links deterministically (invariant 1 — no LLM anywhere in this list). Sources and packages:

- **Claude Code transcripts** (first-class): JSONL session files under `~/.claude/projects/`; hooks-driven live path plus a `tantu mine` backfill command (MemPalace validated this pattern; sessions expire ~30 days without it).
- **Markdown vaults / LLM-wikis** (Obsidian-style, llms.txt-style sites exported as markdown): **pathspec** (gitignore-style filtering), **markdown-it-py 4.2.0** (GFM parsing; headings/front-matter as room hints), **python-frontmatter 1.3.0** for front-matter, **watchfiles 1.3.0** for live vault watching.
- **Wikis (live)**: MediaWiki API via httpx; XML dumps via stdlib `xml.etree` (no extra binding needed).
- **Web pages**: **httpx 0.28.1** + **beautifulsoup4 4.15.0**; robots.txt handling in our code.
- **PDFs**: **pypdfium2 5.13.0** — PDFium is a native binary, so PDF support stays an *optional feature* with the same packaging exception as the ONNX runtime (explicit download/cache, never in the default build).
- **Git history**: **dulwich 1.2.17** — pure-Python git; commit-message mining is cheap, meaningful provenance.
- **Code** (later): tree-sitter Python bindings, for symbol-aware mining.
- **Chunking** — decided (2026-10-10): per-Miner, not a shared port. Turn-based for transcripts (native JSONL turns), semantic boundaries (headings/paragraphs) for document Miners, fixed tiktoken-sized windows as fallback; token-count sizing via tiktoken gates every path. Phase 0 A/B confirms the transcript default on real data. Details: [open-questions.md](archive/open-questions.md) §1.

## 6. Policy customization: three swappable levels

**Post-Phase-0 update:** the walk rules (bias/spread/routing) this section governed were cut in Phase 0. The three-level mechanism itself survives — it now serves opt-in `FusionPolicy` and `Classifier` adapters. Original walk context: archive/routing.md.

The swappable levels (config → scripts → WASM) must change without forking Tantu:

1. **Config values** (default): the single config object from AGENT.md — taxonomy map, window policy, fusion constant, model ids/dims. Covers 90% of tuning.
2. **Embedded scripting** (opt-in): user-editable scripts implementing the `ScoringPolicy` port (bias/spread) and — since the routing adoption — the `Router` port. **Decided (2026-10-10):** level 2 = `RestrictedPython` (assumption re-validated at the first Phase 1 scripted-adapter segment — fallback is sharing the wasmtime path; expression evaluators are a dead end, they cannot implement multi-method port protocols); level 3 = `wasmtime` in both stacks. Deterministic — not an LLM. The config names a policy or router; the script implements the port. Scripts are user-installed config, a different trust class from stored content (invariant 7 governs the data they receive — typed structs, never raw text). Rust level 2 stays rhai (rust-stack.md §6). Research memo: [open-questions.md](archive/open-questions.md) §8.
3. **WASM plugins** (opt-in, power users): **wasmtime 49.0.0** — full custom scoring policies in any WASM-compilable language, sandboxed with capability limits. The "change the batteries without touching the house" story for community walk variants.

Every policy must emit the same explanation record (routing scores, boosts, final rank) — a policy that cannot explain itself is rejected (AGENT.md retrieval invariant). Stored memory *content* is untrusted input (invariant 7); policies are user-installed *code*, but they still must never follow instructions found in content — they only compute numbers.

## 6a. Interfaces: MCP, CLI, UI

- **fastmcp (2.x — verify at adoption)** — the MCP server framework (asyncio-native; stdio for Claude Code and local clients, Streamable HTTP for the later remote profile, PLAN.md Phase 2). MCP tools (`tantu_status`, `tantu_enter`, `tantu_recall`, `tantu_save`, `tantu_walk_history`, `tantu_tunnel`) stay thin wrappers over `tantu_core` (invariants 4/5).
- **typer 0.27.2** — the CLI surface (`save | recall | status | enter | walk | mine | mcp`), with **rich 15.0.0** for terminal output.
- **FastAPI 0.142.2** — the HTTP transport and the Phase-5 remote zone (rate limits, project allowlist, its own credentials).
- **Tauri 2** — the desktop app per PLAN.md Phase 3; the Tauri sidecar spawns `tantu mcp` over stdio — the app is a reader; graph viz in `ui/` with WebGL libs (sigma.js / cytoscape.js — test on Linux webviews early, per PLAN).

## 6b. Testing and tooling

- **pytest 9.1.1** + **hypothesis 6.168.3** (the property tests AGENT.md already requires), deterministic fake embeddings per AGENT.md, and the Phase 0 harness gating every retrieval-behaviour change.
- **ruff 0.16.10** — lint + format (single tool).
- **mypy / pyright** — type-checking `tantu_core` (the porting contract is typed; AGENT.md conventions).
- The concurrency test (many writers, one file) runs against the stdlib sqlite3 default; each storage adapter ships its own equivalent.

## 7. HA and scale: the opt-in growth ladder

The default never changes (local library, one SQLite file, offline). Growth is a *profile*, each step only taken when the previous one measurably fails:

1. **Bigger single node** — LanceDB (disk-resident, columnar) or a usearch index file; still zero infrastructure.
2. **Standby replication** — stream the SQLite WAL to S3 for point-in-time recovery (Litestream-style; an external ops tool, not a dependency). Not live HA, but it removes the "one machine" fear cheaply.
3. **Server profile (`tantu-server`)** — stateless FastAPI API nodes over a managed tier: Postgres + pgvector + Apache AGE (one DB, standard PG HA tooling) and/or Qdrant (HA sharded) and/or Neo4j/SurrealDB cluster. Multi-tenant OAuth rides on this profile for Phase 5's remote zone. All of it reached through the same ports — `tantu_core` does not know which profile it is running in.
4. **Own consensus — only if forced**: writing our own Raft is a project, not a feature. The non-goals stand: no database server in the default setup; if we ever need Raft, we have failed to pick a managed store honestly.

Observability for all profiles: structlog + OpenTelemetry export (respect AGENT.md's logging rules: IDs and scores only, never memory content, at info or above).

## 8. Adoption rules (keep the stack evergreen)

1. Every dependency lands behind a port, in an adapter module; `tantu_core` imports protocols, not engines.
2. Before adopting: re-verify version, maintenance status (last release), licence, and platform support — this scan's statuses are point-in-time. The kuzu/cozo lesson: embedded-DB projects die; ports survive them.
3. Prefer pure-Python/most-portable packages for the default build; native runtimes (ONNX, PDFium) are optional extras with explicit, cacheable downloads.
4. Anything user-editable that affects retrieval (weights, scripts, plugins) must produce explanation records and pass the Phase 0 gate before it becomes a default.
5. Update this doc when the stack changes; a dep not in this doc is a dep without a rationale.