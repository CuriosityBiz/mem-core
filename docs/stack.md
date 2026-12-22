# Python stack: swappable parts and the packages behind them

The active dependency catalogue for the Python reference implementation, mirroring the port structure in [design.md](design.md) §6. Every engine — embeddings, vector index, full-text search, graph store, walk rules, miners, transports — sits behind a port so the system can grow without touching core logic. The future compiled-language port is catalogued in [rust-stack.md](rust-stack.md).

**Design rule (extends AGENT.md invariant 4):** every subsystem is a port (a Protocol/ABC) defined in `mem_core`; concrete engines live in adapter modules behind optional extras, selected at runtime from the one config object. `mem_core` never names an engine outside its adapter registry. The default install must remain offline, single-process, embedded stores (SQLite + sibling Lance directory) (invariant 3); every HA/server option is an opt-in profile. Versions below were verified against PyPI on **2026-10-03** — re-verify before adopting (adoption rules at the end). The embedding-engine rows were re-verified at the **0.19 swap, 2026-10-20** (sentence-transformers 6.1.0 + torch 2.14.1 resolve and install on the 3.14 floor).

**Code platform (AGENT.md conventions):** Python **3.14+** floor (torch/sentence-transformers ship cp314 wheels — verified by the 0.19 install, 2026-10-20; cp315 remains unverified, so the floor stands until checked at the next bump); **asyncio-first** core (`async def` port methods, sync engines wrapped with `asyncio.to_thread`); **coverage ≥80%** enforced in pytest config; imports at module top, lazy only for optional/heavy engines (function-level imports or `importlib.util.LazyLoader` — 3.15 has no native lazy-import feature); one class per file, ports module holds the interfaces, adapters live per-implementation.

**LanceDB adoption (2026-12-07; opt-in backend for both legs — default restoration 2026-12-20, plan §11):**
the `lancedb` extra pins LanceDB **0.42.1**, released 2026-11-30, under
**Apache-2.0**. It implements both retrieval legs — the vector port (flat
exact search; ANN a quality-gated opt-in) and the lexical port (native FTS) —
on one shared Lance table. The default engines are sqlite-vec + FTS5 (owner
decision 2026-12-20); the single-copy amendment (plan §10) makes the extra
a requirement of every engine choice — the Lance table stays the vector store
of record. SQLite stays canonical for verbatim text and metadata. Upstream
version and platform evidence:
[PyPI release](https://pypi.org/project/lancedb/0.42.1/),
[license](https://github.com/lancedb/lancedb/blob/main/LICENSE), and
[Python API](https://lancedb.github.io/lancedb/python/python/).

## 0. The port list — the battery slots

Every engine sits behind a Protocol in `mem_core/ports.py`; concrete adapters live in adapter modules, selected at runtime from config.  This table lists all 12 ports with their adapters and variant back-ends.

| # | Port (Protocol) | Adapter file | Variant back-ends | Factory | Default |
|---|---|---|---|---|---|
| 1 | `EmbeddingProvider` | `embedding/sentence_transformers_provider.py`, `embedding/openai_provider.py` | `sentence_transformers` (torch in-process), `openai` (httpx, /v1/embeddings), Ollama shim, TEI server | `build_embedding_provider(preset)` | `sentence_transformers` (preset.engine default) |
| 2 | `MemoryStore` | `storage/relational_store.py` | stdlib sqlite3 (WAL, FTS5, sqlite-vec) | — (direct construction) | sqlite3 |
| 3 | `LexicalIndex` | `lexical/lancedb_lexical.py`, `lexical/fts5_index.py` | SQLite FTS5 (default), Lance native FTS (opt-in) | — (direct construction) | `fts5` |
| 4 | `VectorIndex` | `vector/lancedb_index.py`, `vector/sqlite_vec_index.py` | sqlite-vec (default — the vec0 table is the store of record under `store: sqlite`, a derived mirror under `store: lance`), LanceDB flat (opt-in) | `build_vector_index(db_path, dim=..., config=...)` | `sqlite_vec` |
| 5 | `FusionPolicy` | `fusion/rrf_fusion.py` | RRF, custom weighted fusion | — (direct construction) | RRF |
| 6 | `QueryPreProcessor` | *(inline in providers)* | query prefix from preset | — (no separate adapter yet) | prefix from preset |
| 7 | `Reranker` | `rank/openai_reranker.py` | `openai` (httpx, /v1/rerank) | `build_reranker(model_id, engine="openai")` | — (optional, cut Phase 0) |
| 8 | `SessionSource` | `source/source_pi.py` | Pi (Claude Code transcripts), filesystem, wiki, web | — (direct construction) | PiSessionSource |
| 9 | `Classifier` | *(pending — eval-gated)* | provenance-derived default, SetFit, nearest-label | — (direct construction) | provenance-derived |
| 10 | `Exchange` | `exchange.py` | file (NDJSON), git, S3 (future) | — (direct construction) | file NDJSON |
| 11 | `Outbox` | `storage/outbox_sqlite.py` | local change-record rows, coalesced by memory id (no network call — invariant 3) | — (direct construction) | SQLite outbox |
| 12 | `ClusterTransport` | `sync/git_cluster.py` | stdlib `git` via `asyncio.create_subprocess_exec` — no git library, no shell, credentials left to git | — (direct construction) | subprocess git |

| Port (Protocol in mem_core) | Default (single store) | Swap-in adapters | Verified package (version, updated) |
|---|---|---|---|
| `EmbeddingProvider` | sentence-transformers (PyTorch in-process) | Ollama, TEI/other servers, fastembed (ONNX) | sentence-transformers 6.1.0, torch 2.14.1 (0.19 swap, 2026-10-20) |
| `Reranker` (optional — cut in Phase 0, port retained) | sentence-transformers CrossEncoder | TEI server, ONNX cross-encoder (optimum) | sentence-transformers 6.1.0 |
| `VectorIndex` | sqlite-vec (default) — under `store: sqlite` (shipped default) the vec0 `memories_vec` table IS the store of record and search reads it directly (no `lancedb` dependency); under `store: lance` (opt-in) the Lance table is the store of record and sqlite-vec derives its mirror from it (single-copy, plan §10) | candidates: FAISS/hnswlib/usearch, Qdrant/Milvus/Weaviate, pgvector | lancedb 0.42.1 (Apache-2.0, verified 2026-12-07); sqlite-vec 0.1.9 |
| `LexicalIndex` | SQLite FTS5 (default) | Lance native FTS (opt-in); ~~tantivy~~ removed 2026-12-20 — 0.42.1 FTS is Lance-native and `use_tantivy=True` raises (plan §8 Q5) | lancedb 0.42.1 |
| `GraphStore` (strands/tunnels) | SQL tables + networkx in-process | Postgres + Apache AGE, Neo4j, SurrealDB | networkx 3.7 |
| `RelationalStore` | stdlib `sqlite3` (WAL, busy-timeout) | asyncpg / psycopg server tier | — (stdlib) |
| ~~`ScoringPolicy`~~ (walk rules) — **cut in Phase 0** | — | scripted-policy level survives for `FusionPolicy`/`Classifier` adapters | wasmtime 49.0.0 (unchanged when used) |
| ~~`Router` (room routing)~~ — **removed post-Phase-0**: measured, no gain (eval/RESULTS.md; archive/routing.md) | — | topic scoping is a scope filter, not a router | — |
| `Classifier` (topics & relation decisions — was `DecisionModel` for routing) | provenance-derived default (topics) | nearest-label embedding (same EmbeddingProvider), SetFit-class local models; candidate list + licences: archive/routing.md §4 (cc-by-nc entry excluded) | eval-gated before defaulting (design.md §11) |
| `Miner` (ingestion sources) | filesystem + transcripts + markdown | wiki, web, PDF, git, code, live-watch | see §5 |
| `Transport` (interfaces) | CLI (`mem_cli`); MCP stdio (**fastmcp**) in the `loci` repo | MCP Streamable HTTP (fastmcp native, same repo), Tauri app | fastmcp 2.x (asyncio-native — verify at adoption), typer 0.27.2 |
| `Telemetry` | structlog | OpenTelemetry export | structlog 26.1.0, opentelemetry-api 1.45.0 |

Rank fusion, routing, positional bias and spreading are **our own code** on top of these ports — no package gives us the walk, which is the point: the walk is the product; the engines are commodities.

## 1. Storage and vector search

- **stdlib `sqlite3`** — the default spine: WAL, FTS5, `busy_timeout`, loadable extensions (sqlite-vec), custom functions for score fusion. Memories, topics, strands, tunnels, trajectories live in one SQLite file per the data model — and under the shipped all-sqlite default (`store: sqlite`) so do the stored vectors (the vec0 `memories_vec` table is the store of record; plan 2026-12-21 §3.2); under `store: lance` the vectors live in the derived Lance table (single-copy embeddings, plan §10). Keep transactions short per AGENT.md; the stdlib driver is synchronous — if async is ever needed at the server tier, that is a server-profile adapter concern, not a core one.
- **sqlite-vec 0.1.9** (Alex Garcia's extension, pip package) — the **default** `VectorIndex` (owner decision 2026-12-20, plan §11 — the L5 Lance default was reverted at the engine layer). Under `store: sqlite` the vec0 table IS the store of record and needs no `lancedb` extra; under `store: lance` it is a derived mirror (`iter_lance_vectors`) and the extra is required (plan 2026-12-21 §3.2). The store switch is copy-first in both directions (§3.4): rows not yet known to the target store are published from the source on switch — `iter_vec0_vectors` on the sqlite → lance leg, `iter_lance_vectors` on the lance → sqlite leg (Lance-only rows migrate home) — a switch never deletes a vector in either direction; re-embed only for dim changes — no model call. Caveat: 0.1.10 is still **alpha** (0.1.10a4). The old exact-scan fallback adapter is **retired** (plan §10.3): its SQL-side scorer read the dropped `memories.embedding` blobs; Lance flat search is the bit-identity reference and the vec0 table takes the exact-scan role.
- **lancedb 0.42.1** — the **opt-in** engine for the Lance store (vector kNN + native FTS on one table); the default engines are sqlite-vec + FTS5 (plan §11). The `lancedb` extra is required on the `store: lance` path (single-copy, plan §10); the all-sqlite default (`store: sqlite`) needs no extra (plan 2026-12-21 §3.2): install with `uv sync --frozen --extra lancedb` or `pip install 'mem-core[lancedb]'`; a missing extra fails with the explicit `mem-core[lancedb]` error on the Lance path. This pin adds no server requirement. Published wheels cover Linux x86-64/ARM64 (glibc 2.28+), Windows x86-64, and macOS Apple Silicon; Intel macOS has no wheel in this release and requires a source build. Wheels use CPython's `abi3` from 3.11; MemCore tests the dependency on its Python 3.14 floor. The upstream project remains active, with the pinned stable release dated 2026-11-30; the API and license were checked at adoption on 2026-12-07.
- **Qdrant / pgvector** (server tier, via their official Python clients) — the HA vector tier.
- **Candidate memo:** every `VectorIndex` option compared — search quality, `Scope` pushdown, write atomicity, maintenance status — plus the Phase 0/1 gates that decide between them: [vector-backend-comparison.md](archive/vector-backend-comparison.md).
- ~~**tantivy 0.26.2**~~ — removed 2026-12-20 (plan §8 Q5): LanceDB 0.42.1's full-text index is Lance-native and `use_tantivy=True` raises, so the Python side has no Tantivy swap-in; the lexical leg is FTS5 by default with Lance native FTS as the opt-in (plan §11).

### Select and maintain the vector backend

Instance YAML selects the vector **store** (`vector_index.store: sqlite`
(default) or `lance`) and the **engines** (`vector_index.backend:
sqlite_vec` (default) or `lancedb` (opt-in); `lexical_index.backend:
fts5` (default) or `lancedb`) independently — engines and store are
separate axes (plan 2026-12-21 §2.1), and the all-sqlite default
(`store: sqlite` + `sqlite_vec` + `fts5`) needs no `lancedb` extra.
Invalid pairs are rejected at config load with typed errors: the Lance
store requires the extra, and Lance lexical requires a Lance table
(`store: lance` or `vector_index.backend: lancedb` — engines and store
stay independent; typed errors govern invalid pairs).
The shipped matrix (plan 2026-12-21 §1.3 — cells A–E ship; C/D wired in
segment M4):

| Cell | `store` | vector engine | lexical engine | `lancedb` extra |
|---|---|---|---|---|
| A | `lance` | `sqlite_vec` | `fts5` | required |
| B | `lance` | `lancedb` | `lancedb` | required |
| C | `lance` | `sqlite_vec` | `lancedb` | required |
| D | `lance` | `lancedb` | `fts5` | required |
| E (default) | `sqlite` | `sqlite_vec` | `fts5` | none |

Cells F/G/H (`store: sqlite` with a Lance engine, or Lance lexical under
the all-sqlite store) are rejected at config load with typed errors. The
store switch is copy-first with a union fill in BOTH directions: rows
the target store does not carry yet are published from the source on
switch — `iter_vec0_vectors` feeds the sqlite → lance leg (every Lance
cell, engine included), `iter_lance_vectors` feeds the lance → sqlite
leg (Lance-only rows migrate home) — a switch never deletes a vector in
either direction, and no model call is needed. Changing the embedding width is
the exception — a dim mismatch refuses with a typed error until
`mem-core re-embed` completes (plan §3.4).
`vector_index.lancedb_path: ""`
derives `<SQLite database path>.lancedb`; `vector_index.lancedb_table` defaults
to `memories`. The factory in `vector/factory.py` reads this configuration at
construction. `load_settings(path)` accepts a complete instance YAML file;
CLI/MCP processes also support the existing dynaconf environment merge,
including the full Lance cell
`DYNACONF_VECTOR_INDEX__STORE=lance` +
`DYNACONF_VECTOR_INDEX__BACKEND=lancedb` +
`DYNACONF_LEXICAL_INDEX__BACKEND=lancedb`. Backend selection does not
require editing application code. A missing dependency or unknown backend fails
clearly instead of silently selecting a different engine.

SQLite is authoritative for verbatim text, scope metadata, and strands.
Where the stored vectors live is the store axis (plan 2026-12-21 §2.1):
under the shipped default `store: sqlite`, the vec0 `memories_vec` table IS
the store of record — vectors live in SQLite, search reads it directly, and
no `lancedb` dependency is involved.  Under the opt-in `store: lance`, the
Lance table is the vector store of record (single-copy embeddings, plan §10
— `memories` has no `embedding` blob); Lance lexical engines read their
text from the same table (one table, both legs — cells B/C), the sqlite-vec
engine derives its vec0 mirror from it, and a republish copies vectors from
the existing Lance table, never from SQLite.  A canonical memory whose
vector is missing is not vector-visible until an explicit `mem-core re-embed`
regenerates it from content — regenerated, never copied (plan §10.2). The
engines do not share a transaction. Canonical reconciliation adds read work
and is a correctness measure, not an incremental change feed. Use separate
local directories/tables for separate SQLite instances; remote LanceDB
services and shared remote storage are outside this adapter's scope.

The Lance vector leg performs exact flat search (`lancedb_ann: "none"`) and
applies project/topic filters before selecting the nearest `k` results.
LanceDB returns squared L2 distance; the adapter converts it to
`1 - sqrt(distance)` to preserve sqlite-vec's score convention. Values in SQL
predicates are escaped; column names are fixed by the adapter. An ANN index
(`lancedb_ann: "ivf_pq"`) is a quality-gated opt-in — off until a
recall-vs-flat bench row supports it (plan §3.3). Fragment upkeep: every
fast-path `merge_insert` write becomes its own Lance fragment; past
`lancedb_compact_fragments` (default 100 — the engine's own warning point)
`table.optimize()` compacts them and preserves the FTS/ANN indices (probe).
Backend changes move no vectors — the Lance table is already the vector store
of record; model or dimension changes use `re-embed`, which rewrites the
Lance table's vectors and re-embeds rows already at the new model id (heal
pass, plan §10.4).

### LanceDB adoption validation — 2026-12-07

The backend parity suite runs real sqlite-vec and LanceDB 0.42.1 operations
with deterministic synthetic embeddings. Its reproducible rank evaluation
uses seed `20261207`, 128 stored 16-dimensional vectors, and 200 queries with
`k` varying from 1 to 10. It rotates unscoped, project-only, topic-only, and
combined scopes. All 200 queries returned the same ordered IDs as sqlite-vec
and the pure-Python cosine oracle in the test suite
(`tests/mem_core/vector/test_backend_parity.py`); LanceDB and sqlite-vec scores
agreed within absolute tolerance `2e-6`.

The 44 shared parity/integration cases also passed: scope filtering before
top-k, literal scope escaping, normalization and zero vectors, idempotent
updates, persistence, initial backfill, lost-index recovery, interrupted
re-embedding, dimension changes, SQLite → LanceDB → SQLite rollback, YAML
startup, CLI operations, MCP tool discovery and save → recall → fetch, and
two independent writer processes (pinned as best-effort on local FS;
not a supported multi-writer contract). The database engines are real; model
embeddings are synthetic and no external AI service was called.

A 500-row production-dim (1024) parity test also pins tie/duplicate
behaviour that the 128-vector toy scale cannot exercise.

Final local gates on Linux / CPython 3.14.10:

| Installation | Full-suite result | Coverage |
|---|---|---|
| Default, without LanceDB | 1,020 passed; 27 skipped | 90.36% |
| With the LanceDB extra | 1,046 passed; 1 skipped | 93.29% |

The shared skip is an existing evaluation requiring an unavailable real
dataset. Default-only skips are tests requiring the optional LanceDB extra.
The local sandbox required clearing injected proxy variables and selecting
the `spawn` multiprocessing method; no tests were excluded to work around
those environment restrictions. The default CI flag `MEM_CORE_REQUIRE_LANCEDB=0`
was also checked separately for the missing-extra recovery cases.

Reproduce the focused checks with
`uv run --frozen --extra lancedb pytest tests/mem_core/vector/test_backend_parity.py tests/mem_cli/test_backend_integration.py --no-cov`;
run `uv run --frozen --extra lancedb pytest` for the full coverage gate.
The configured Linux/macOS/Windows CI matrix remains the cross-platform
gate; these local results do not establish those remote CI outcomes.
This is a correctness/equivalence evaluation, not a latency benchmark or a
new real-model retrieval-quality result. Approximate indexing, large-store
throughput and tie-order equivalence were not evaluated here.

## 2. Graph algorithms

- **networkx 3.7** — pure-Python graph algorithms: pagerank, spreading-activation walks over loaded adjacency, shortest paths. The GraphStore port loads a room's strands/tunnels from SQL tables and runs algorithms in-process. Same caveat as the Rust scan: embedded graph *databases* are dead ends (kuzu archived, cozo dormant — verified 2026-10-02); SQL tables + in-process algorithms is both default and fallback.
- If graph algorithms ever become a latency bottleneck at scale, the port stays the same and the algorithm library can be swapped (e.g. GraphBLAS-backed) — the port is the contract, not the library.

## 3. Embeddings and rerankers (the ML runtimes)

- **sentence-transformers 6.1.0** — **default `EmbeddingProvider` since segment 0.19** (2026-10-20): torch-based (torch 2.14.1), in-process, loads any HuggingFace hub model into the configured cache on first run (invariant 3's download exception). Beyond embeddings it is the fine-tuning, SetFit and `CrossEncoder` escape hatch (`Reranker` swap-in and the Phase-4 classifier-experiment path), always behind the port. Measured swap vs the ONNX engine on the real dataset (`eval/RESULTS.md`, 2026-10-20 section): retrieval quality bit-identical (recall@3 layer1/2/3 0.4681 / 0.5368 / 0.5294); cost = torch dependency weight (~2.5 GB venv), ~2× embed latency, ~6× rerank latency.
- **httpx 0.28.1** — the async HTTP client used by OpenAI-compatible providers (`OpenAIEmbeddingProvider`, `OpenAIReranker`). Promoted from transitive to direct dependency (was already required by `huggingface-hub`). Segment 1.19.2.
- **fastembed 0.8.1** — the Phase-0 default engine (in-process ONNX, no torch); the **lightweight swap-in** since 0.19. Where install weight or inference latency matters it remains the catalogue's cheaper option — same models, same prefixes, measured quality parity. 3.15 note: blocked by onnxruntime cp315 wheels.
- **Ollama (via its HTTP API)** — the supported server-side provider per PLAN.md.
- **Lemonade (GGUF engine via OpenAI-compatible API)** — deployment of quantised GGUF models (e.g. `Qwen3-Embedding-0.6B-GGUF`) on a custom host. Serves `/v1/embeddings` and `/v1/rerank`. Our machine overrides the documented default base URL (`http://localhost:8000`) at runtime — never hardcode machine-specific ports. Segment 1.19.2 adds `OpenAIEmbeddingProvider` and `OpenAIReranker` for this interface. GGUF output is **not** bit-identical to fp32 sentence-transformers embeddings.
- Token math for tiered loading and chunk sizing: **tiktoken 0.14.0**.
- **Embedding shortlist** (Phase 0 compares 2–3; all Apache-2.0, all load in sentence-transformers; verified 2026-10-10 — re-check before adoption per §8 rule 2):
  1. `sentence-transformers/all-MiniLM-L6-v2` — 384d, 0.09 GB, ~42 NDCG@10 (BEIR). The floor and the control: it is the model behind MemPalace's audited results, so it anchors the room-separation comparison.
  2. `snowflake/snowflake-arctic-embed-m` — 768d, 0.43 GB, ~58 NDCG@10. SOTA-for-size at release (arXiv 2405.05374). Under sentence-transformers any HF model id loads — the old fastembed registry constraint (arctic v2.0 excluded, v1 family only) is gone.
  3. `mixedbread-ai/mxbai-embed-large-v1` — 1024d, ~0.7 GB, MTEB 64.68 (matches OpenAI `text-embedding-3-large` at 64.58). **Current default** (provisional — pin re-decided on the held-out QA set, design.md §7).
  - Reserves: `BAAI/bge-small-en-v1.5` (384d, 0.067 GB, ~52 — stronger cheap floor if MiniLM separates rooms too weakly), `snowflake-arctic-embed-l` (1024d, ~1.3 GB, ~62) if mxbai disappoints.
  - The decider is **measured retrieval on the real corpus** (Phase-0 hybrid numbers; held-out QA set pending, design.md §7), not leaderboard MTEB. MemDelta protocol: model comparison is its own experiment; one model pinned per layer run.
  - Reranker coupling: the harness pairs `BAAI/bge-reranker-base` with the providers; under sentence-transformers any HF cross-encoder loads into `CrossEncoder` — quality is the picker, tokenizer family is secondary.

## 4. Configuration and validation

- **pydantic 2.13.5** — the typed config object, with JSON schema generated for tooling (design.md §5). One config object, loaded via **dynaconf**: YAML files + env merge.
- **dynaconf (latest 3.x — verify at adoption)** — the settings loader: YAML + env merge, layered per profile. All tunables, model ids/dimensions and the model-cache directory live here; HF/sentence-transformers models download once into the configured cache and are never re-downloaded.
- **platformdirs 4.16.0** — cross-platform data locations (AGENT.md invariant 6: no hard-coded paths): resolves the user-level settings file (`user_config_dir`) that segment 3.5 merges over the package defaults, replacing the scan's 4.12.3. Re-verified at adoption 2026-12-18 per §8 rule 2: version matches `uv.lock`, licence MIT, last release 2026-12-18, pure-Python `py3-none-any` wheel — Linux/macOS/Windows and CPython 3.14 alike (requires-python >=3.11). Segment 3.5.
- **PyYAML 6.0.3** — the YAML parser the cluster codec (`sync/codec.py`) reads memory-file headers with: YAML front matter in which every value is a double-quoted string — the writer forces quoting and the reader rejects any other kind of value. Promoted from transitive to direct dependency (was already required by `huggingface-hub`/`transformers`; `dynaconf` itself lists no hard deps, so it does not arrive via the settings loader). Re-verified at adoption 2026-12-18 per §8 rule 2: version matches `uv.lock`, licence MIT, last release 2025-09-25, cp314 wheels on Linux/macOS/Windows. Segment 3.4.

## 5. Miners: how memories get written

All miners implement one `Miner` port: scan a source → emit candidate `Memory` chunks with provenance (source, span, timestamp, project hint) → hand them to the Scribe, which routes/places/links deterministically (invariant 1 — no LLM anywhere in this list). Sources and packages:

- **Claude Code transcripts** (first-class): JSONL session files under `~/.claude/projects/`; hooks-driven live path plus a `mem-core mine` backfill command (MemPalace validated this pattern; sessions expire ~30 days without it).
- **Markdown vaults / LLM-wikis** (Obsidian-style, llms.txt-style sites exported as markdown): **pathspec** (gitignore-style filtering), **markdown-it-py 4.2.0** (GFM parsing; headings/front-matter as room hints), **python-frontmatter 1.3.0** for front-matter, **watchfiles 1.3.0** for live vault watching.
- **Wikis (live)**: MediaWiki API via httpx; XML dumps via stdlib `xml.etree` (no extra binding needed).
- **Web pages**: **httpx 0.28.1** + **beautifulsoup4 4.15.0**; robots.txt handling in our code.
- **PDFs**: **pypdfium2 5.13.0** — PDFium is a native binary, so PDF support stays an *optional feature* with the same packaging exception as the ONNX runtime (explicit download/cache, never in the default build).
- **Git history**: **dulwich 1.2.17** — pure-Python git; commit-message mining is cheap, meaningful provenance.
- **Code** (later): tree-sitter Python bindings, for symbol-aware mining.
- **Chunking** — decided (2026-10-10): per-Miner, not a shared port. Turn-based for transcripts (native JSONL turns), semantic boundaries (headings/paragraphs) for document Miners, fixed tiktoken-sized windows as fallback; token-count sizing via tiktoken gates every path. Phase 0 A/B confirms the transcript default on real data. Details: [open-questions.md](archive/open-questions.md) §1.

## 6. Policy customization: three swappable levels

**Post-Phase-0 update:** the walk rules (bias/spread/routing) this section governed were cut in Phase 0. The three-level mechanism itself survives — it now serves opt-in `FusionPolicy` and `Classifier` adapters. Original walk context: archive/routing.md.

The swappable levels (config → scripts → WASM) must change without forking MemCore:

1. **Config values** (default): the single config object from AGENT.md — taxonomy map, window policy, fusion constant, model ids/dims. Covers 90% of tuning.
2. **Embedded scripting** (opt-in): user-editable scripts implementing the `ScoringPolicy` port (bias/spread) and — since the routing adoption — the `Router` port. **Decided (2026-10-10):** level 2 = `RestrictedPython` (assumption re-validated at the first Phase 1 scripted-adapter segment — fallback is sharing the wasmtime path; expression evaluators are a dead end, they cannot implement multi-method port protocols); level 3 = `wasmtime` in both stacks. Deterministic — not an LLM. The config names a policy or router; the script implements the port. Scripts are user-installed config, a different trust class from stored content (invariant 7 governs the data they receive — typed structs, never raw text). Rust level 2 stays rhai (rust-stack.md §6). Research memo: [open-questions.md](archive/open-questions.md) §8.
3. **WASM plugins** (opt-in, power users): **wasmtime 49.0.0** — full custom scoring policies in any WASM-compilable language, sandboxed with capability limits. The "change the batteries without touching the house" story for community walk variants.

Every policy must emit the same explanation record (routing scores, boosts, final rank) — a policy that cannot explain itself is rejected (AGENT.md retrieval invariant). Stored memory *content* is untrusted input (invariant 7); policies are user-installed *code*, but they still must never follow instructions found in content — they only compute numbers.

## 6a. Interfaces: MCP, CLI, UI

- **fastmcp (2.x — verify at adoption)** — the MCP server framework (asyncio-native; stdio for Claude Code and local clients, Streamable HTTP for the later remote profile, PLAN.md Phase 2). MCP tools (`loci_status`, `loci_enter`, `loci_recall`, `loci_save`, `loci_walk_history`, `loci_tunnel`) stay thin wrappers over `mem_core` (invariants 4/5) — the server now ships in the dedicated `loci` repo, consuming this package's `mem_core.wiring` functional API.
- **typer 0.27.2** — the CLI surface (`version | ingest | recall | status | sync | sync-status | re-embed | export | import`), with **rich 15.0.0** for terminal output.
- **FastAPI 0.142.2** — the HTTP transport and the Phase-5 remote zone (rate limits, project allowlist, its own credentials).
- **Tauri 2** — the desktop app per PLAN.md Phase 3; the Tauri sidecar spawns `mem-core mcp` over stdio — the app is a reader; graph viz in `ui/` with WebGL libs (sigma.js / cytoscape.js — test on Linux webviews early, per PLAN).

## 6b. Testing and tooling

- **pytest 9.1.1** + **hypothesis 6.168.3** (the property tests AGENT.md already requires), deterministic fake embeddings per AGENT.md, and the Phase 0 harness gating every retrieval-behaviour change.
- **ruff 0.16.10** — lint + format (single tool).
- **mypy / pyright** — type-checking `mem_core` (the porting contract is typed; AGENT.md conventions).
- The concurrency test (many writers, one file) runs against the stdlib sqlite3 default; each storage adapter ships its own equivalent.
- PR CI runs the full suite with the existing ≥80% coverage gate on Linux,
  macOS Apple Silicon, and Windows, both without the optional extra and with
  real LanceDB installed — note the `lancedb` extra is REQUIRED under every
  engine choice (plan §11, L7: the default sqlite_vec engine derives its
  vec0 mirror from the Lance table), so the without-extra leg pins the
  typed missing-extra error and the skip-not-fail contract, at a lower
  per-leg coverage floor. The LanceDB job requires an importable native
  runtime before running tests, so a missing dependency cannot turn that job
  into a successful skip. Deterministic fake embeddings keep these tests
  offline; the database operations use the real engines.

## 7. HA and scale: the opt-in growth ladder

The default never changes (local library, one SQLite file, offline). Growth is a *profile*, each step only taken when the previous one measurably fails:

1. **Alternative single-node vector engine** — the first-party LanceDB engine is a complete, equal retrieval backend (flat exact search; optional ANN), but the **opt-in** since owner decision 2026-12-20 (plan §11): the default engines are sqlite-vec + FTS5, and SQLite stays authoritative for text and metadata. Large-scale performance and approximate indexing (the ANN opt-in) remain evaluation work. A usearch index file remains a candidate.
2. **Standby replication** — stream the SQLite WAL to S3 for point-in-time recovery (Litestream-style; an external ops tool, not a dependency). Not live HA, but it removes the "one machine" fear cheaply.
3. **Server profile (`mem-core-server`)** — stateless FastAPI API nodes over a managed tier: Postgres + pgvector + Apache AGE (one DB, standard PG HA tooling) and/or Qdrant (HA sharded) and/or Neo4j/SurrealDB cluster. Multi-tenant OAuth rides on this profile for Phase 5's remote zone. All of it reached through the same ports — `mem_core` does not know which profile it is running in.
4. **Own consensus — only if forced**: writing our own Raft is a project, not a feature. The non-goals stand: no database server in the default setup; if we ever need Raft, we have failed to pick a managed store honestly.

Observability for all profiles: structlog + OpenTelemetry export (respect AGENT.md's logging rules: IDs and scores only, never memory content, at info or above).

## 8. Adoption rules (keep the stack evergreen)

1. Every dependency lands behind a port, in an adapter module; `mem_core` imports protocols, not engines.
2. Before adopting: re-verify version, maintenance status (last release), licence, and platform support — this scan's statuses are point-in-time. The kuzu/cozo lesson: embedded-DB projects die; ports survive them.
3. Prefer pure-Python/most-portable packages for the default build; native runtimes are optional extras with explicit, cacheable downloads (PDFium), or — where the measured default requires the engine — a first-run-download ML runtime (torch since the 0.19 swap; the ONNX-era exception generalizes: the 0.19 gate showed quality parity, so the pick is a weight/latency trade, config behind the port either way).
4. Anything user-editable that affects retrieval (weights, scripts, plugins) must produce explanation records and pass the Phase 0 gate before it becomes a default.
5. Update this doc when the stack changes; a dep not in this doc is a dep without a rationale.
