# mem-core — full-system design overview

Describes the system as landed on the `plan/palaces-git-sync` branch (PR #19). This document is the system-wide overview: every component, every phase, and how they fit. The detailed v1 design sections live in [docs/design.md](design.md); this file does not replace them — it spans them.

Everything below is **what exists in code**. Anything planned-but-absent is marked explicitly (§7 collects them).

---

## 1. What mem-core is

mem-core is a **local-first, cross-platform memory system for AI assistants**, plus a thin CLI over it. It stores conversation chunks **verbatim** (no LLM in the write path), links memories with typed strands, files every memory under a topic, and recalls with measured hybrid search: vector kNN + FTS5 BM25, fused by Reciprocal Rank Fusion. Cross-machine sharing runs through **palaces** (Phase 3): shared git repositories holding one Markdown file per memory, synced with a counts-only, no-LLM cycle.

**Store-first design:** the verbatim text in SQLite is the source of truth. Everything derived — embeddings, vector indexes, fusion ranks, palace files, judgment links — is regenerable from it and never modifies it (invariant 2, §4).

**Phases** (roadmap in [PLAN.md](../PLAN.md); segment-level record in [docs/plan/work-status.md](plan/work-status.md)):

| Phase | Content | Status |
|---|---|---|
| 0 | Evaluation harness (`eval/`): 78 real sessions, 229-chunk corpus, 68 QA pairs, keep/cut gates for every retrieval idea; spatial layers (rooms, routing, positional bias, spreading, rerank) measured and **cut**; hybrid baseline won | Landed 2026-10-19 |
| 1 | `mem_core` MVP: ports, config, SQLite store, FTS5, sqlite-vec, RRF, Storer, LocalSearch, Exchange format, re-embed | Landed (PR #2 chain) |
| 2 | Temporal semantics (event/transaction time, `as_of`/`as_known_at`), occurrences, supersedes history in fetch, LongMemEval adapter, Stage-T gate | Landed 2026-12-08 (PR #5) |
| 3 | Palaces: outbox, git sync, tombstones, judge (opt-in), export guard | Landed on `plan/palaces-git-sync` (PR #19); described here, not yet on `main` |
| 4–6 | Decision layer (optional), remote access, packaging | Planned |

The MCP server lives in a separate repo ([loci](https://github.com/CuriosityBiz/loci)) over the same `mem_core.wiring` functional API. The Tauri desktop app (`app/`, `ui/`) is planned; **no code ships yet** (the directories do not exist in the tree).

## 2. Component map

### 2.1 Core (`src/mem_core/`)

| File | Responsibility |
|---|---|
| `types.py` | Frozen dataclasses carrying every port's shapes: `Provenance`, `Memory` (verbatim content + embedding + topic + validity + provenance), `Hit`, `ExplanationRecord`, `Scope`, `VerbatimRecord`, `OutboxOp`/`OutboxRow`. |
| `ports.py` | The porting contract — 13 runtime-checkable Protocols, all `async def`: `EmbeddingProvider`, `MemoryStore`, `LexicalIndex`, `VectorIndex`, `FusionPolicy`, `QueryPreProcessor`, `Reranker` (optional, no default adapter — cut in Phase 0), `SessionSource`, `Classifier` (optional refinement), `Exchange`, `Outbox`, `PalaceTransport`, `DuplicateJudge` (+ `JudgeCandidate`, `JudgeVerdict` schema). Zero engine imports. |
| `config.py` | Dynaconf YAML load (package `settings.yaml` + optional platformdirs user file `~/…/mem-core/settings.yaml`, shallow top-level merge) + `DYNACONF_` env overrides + pydantic validation (`Settings`, `EmbeddingPreset`, `JudgePreset`, `FusionConfig`, `RetrievalConfig`, `VectorIndexConfig`, `SyncConfig`, `PalaceConfig`, `JudgeConfig`). |
| `settings.yaml` | Every tunable: named embedding presets (mxbai default; minilm, arctic, gemma, lemonade-embed, embeddinggemma-2), `batch_size: 32`, `fusion.k: 61`, `retrieval.k: 3` + fetch char caps, `vector_index.backend` (sqlite_vec \| lancedb), `window_policy`, `chunk_cap: 8192`, source→topic map, `sync:` block (palaces, judge off by default), `judge_presets`. |
| `wiring.py` | Construction helpers shared by every transport: `build_store` (outbox at `<db>.outbox.db` — never blocks a save on failure —, store, vector + lexical indexes attached), `build_provider` (`"config"` / `"fake"`). |
| `storer.py` | The write-path orchestrator ("the loom"): chunk → provenance-derived topic → batched embed → idempotent append → vector index. `memory_id = sha256(content)`; replay is a cheap `find_memory` pre-check; `EmbeddingMismatchError` refuses incompatible provider/model before any mutation; `forget()` thin-delegates to the store. |
| `search.py` | `LocalSearch` — the read path: optional `QueryPreProcessor` prefix → `embed_query` → vector leg + lexical leg (each `per_leg_k = top_k * 2`, `SUB_LIST_N_MULTIPLIER = 2`) → RRF fuse → top-k + `ExplanationRecord`. Temporal args `as_of`/`as_known_at` normalized (date-only = end-of-day snapshot, all inputs to UTC) and pushed into both legs. |
| `chunking.py` | Deterministic turn-based chunker; `effective_chunk_cap` clamps configured `chunk_cap` to the active preset's `window_tokens`. |
| `taxonomy.py` | `assign_topic`: config key matching as case-insensitive substring of `source_uri` (first key wins); fallback `default_topic` — every memory always has a topic. `ensure_topic` upserts the topic row. |
| `exchange.py` | `mem-core-export/1` NDJSON format + port functions: header line (format, version, embedding `{model_id, dim, window}`, counts), then topic/memory/strand records sorted by key — byte-identical output for unchanged store state. Vectors excluded by default. Import merges by content-derived key (`ON CONFLICT DO NOTHING`). Sync record builders for palace reuse. `Exchange.sync` is a stub (superseded by the palace transport). |
| `reembed.py` | Re-embed maintenance run: reload all verbatim texts, validate model consistency (uniform, or interrupted-run continuation), dimension-change → vector table rebuild (`recreate_for_dim`), batch-embed, `update_embedding` + re-index; content untouched. |
| `source/source_pi.py` | `SessionSource` adapter over pi transcripts (JSONL and exporter JSON shapes), yielding verbatim records with provenance. |

### 2.2 Storage (`src/mem_core/storage/`)

| File | Responsibility |
|---|---|
| `relational_store.py` | `RelationalStore` — SQLite adapter over the `MemoryStore` port: WAL mode, busy timeout, short transactions, stdlib `sqlite3` via `asyncio.to_thread`. Idempotent append (`ON CONFLICT(idempotency_key) DO NOTHING`), scoped `search_vectors`/`search_lexical` (delegated to attached index adapters), `find_memory`, strand CRUD + `find_supersedes_history` (BFS ≤128 entries, id tie-break), occurrences, `embedding_state`, `update_embedding`, `forget` (§2.7). Outbox call sites: `_record_outbox` fires `"upsert"` on `append`, `add_occurrence`, `update_embedding` and `"delete"` on `forget` — **upsert** outbox failures log and never block the write; a **delete**-row failure propagates before any removal (fail-closed: the delete row is the forget intent, so the memory is never gone locally while its palace file lingers). Embeddings L2-normalized on write so vec0 L2 distance ≡ cosine ranking. |
| `migrations/` | Numbered SQL migrations, applied by a flock-serialized runner: `001_init.sql` (topics, memories with `idempotency_key UNIQUE`, strands near/caused/supersedes), `002_temporal.sql` (event_from/event_to/expired_at rebuild), `003_occurrences.sql` (occurrences with FK + COALESCE unique index), `004_strand_lookup.sql`. Never edit an applied migration. |
| `outbox_sqlite.py` | `SQLiteOutbox` — the `Outbox` port over its **own** database file (`<store>.outbox.db`, never opens the store). One table `sync_outbox(memory_id PK, project, op, enqueued_at, updated_at)`; `record` coalesces per memory id (both directions upsert↔delete), commits before returning; WAL + busy timeout. |
| `exchange_file.py` | `ExchangeFile` — the `file` adapter behind the `Exchange` port (reference NDJSON export/import). |

### 2.3 Recall (`src/mem_core/` recall components)

| Component | Files | Responsibility |
|---|---|---|
| Embeddings | `embedding/factory.py`, `sentence_transformers_provider.py`, `openai_provider.py`, `fake_provider.py` | `EmbeddingProvider` adapters, engine-keyed dispatch from `preset.engine` (`sentence_transformers` → HF model in-process; `openai` → any OpenAI-compatible endpoint, e.g. Lemonade GGUF). Fixed batch size 32 enforced inside the provider (mandatory — unbatched corpus embed once peaked 58.8 GB RSS). Documents embedded unprefixed; queries via `embed_query` with the preset's `query_prefix`. Fake embedder is deterministic, test-only, not factory-registered. |
| Vector index | `vector/sqlite_vec_index.py` (default vec0), `lancedb_index.py` (optional extra, local dir only, exact search, reconciled from SQLite at startup), `exact_scan_index.py` (fallback, cosine brute-force), `vector/factory.py` | `VectorIndex` port: `search` (KNN, scope pushed down) and `remove` (Stage D delete). sqlite-vec measured bit-identical to exact scan (segment 0.15). LanceDB changes the vector index only — SQLite stays canonical for text, metadata, FTS5. |
| Lexical | `lexical/fts5_index.py` | `LexicalIndex` over FTS5 **external-content** table (no double storage), kept in sync by AFTER triggers on `memories` (insert/update/delete), BM25 rank negated to "higher is better", scope pushed into the join. |
| Fusion | `fusion/rrf_fusion.py` | `FusionPolicy` adapter: RRF `score(d) = Σ 1/(k + rank)`, `k=61` from config; rank-based, never score-mixed; deterministic tie-breaks (best rank, then memory_id). |
| Read path | `search.py` (see §2.1) | Orchestration + `ExplanationRecord` (embedder id, both leg lists, both rank maps, fused order, temporal predicates). |
| Reranker | `rank/openai_reranker.py`, `rank/factory.py` | `Reranker` port + adapter. **Cut in Phase 0** (reorders actively, net zero, high cost); the port and adapter exist but nothing on the default path uses them. |

### 2.4 Sync — palaces (`src/mem_core/sync/`, Phase 3)

| File | Responsibility |
|---|---|
| `git_palace.py` | `PalaceTransport` git adapter: clone (`open`), `fetch_fast_forward` (divergence → `DivergedError`, never merges), `changed_paths` (git `--name-status` since last synced commit), `push` (rejection → `False`, not an exception). Every git call via `asyncio.create_subprocess_exec` argument lists — no shell, no git library; credentials left to git; per-command timeout 120 s. Stderr tails in typed errors have URL userinfo (`user:token@`) redacted before truncation, so a token-bearing remote never reaches the logs; `open` removes half-cloned debris before cloning so a killed clone never wedges later ones. |
| `codec.py` | Pure byte-level encode/decode for every palace file shape: memory files (YAML front matter, all values double-quoted, fixed field order; body = verbatim text + one final newline; `key` must equal `sha256(text)`; `MAX_TEXT_BYTES = 65_536`), manifest (`palace.json`), occurrence lines, judgments, tombstones. No I/O, no clock, LF-only, UTF-8, no BOM. A record carrying an embedding is invalid — palaces store no vectors. |
| `layout.py` | Pure path functions: `<wing>/<hall>/<room>/<drawer>/<file>.md` = project / category (`general`) / sub-category (`unsorted`) / topic / `<opening-words-slug≤30>-<id[:12]>.md`. Slugs sanitized cross-platform (separators, `..`, Windows reserved names/chars, NFKC + casefold, 60-char segment cap). |
| `palace.py` | Filesystem layer of a checkout: `bootstrap` (`palace.json` + `.gitattributes`; **no production caller yet** — tests only), `scan` (recognize memory files by header, never by name; id↔path index; hash-mismatch files reported and skipped), `apply` (carry out the push plan with atomic tmp+fsync+`os.replace` writes; plan paths jailed; only the palace namespace is written). |
| `state.py` | Per-checkout sync state `<checkout>.sync.json` **beside** the checkout (never committed): last synced commit, last run, exported-in-full projects. Missing = first run; corrupt fields fall back per-field; atomic writes. |
| `push.py` | Push engine: plan from pending outbox rows (upsert-with-memory → file change + tombstone removal; delete row → `tombstones/<id>.json` + file removal; re-saved memory → upsert path clearing tombstone residue; stray rows acknowledged without a write) plus backfill (any push-set project memory missing from the palace). "Update where it lies" — a memory already in the palace is updated at its indexed path, never duplicated. Apply → stage (`git add -A -- <wing roots>` only; foreign files never committed) → commit (fixed message `palace: push {count} memories`, counts only) → push → acknowledge rows after success. Rejection → fetch, take the remote tree (fetch + `reset --hard`), **rebuild the plan against the post-reset tree** (a stale plan would duplicate a file the remote relocated) and re-apply it (bounded, `MAX_REPLAY_RETRIES = 2`). A **tombstone at HEAD supersedes a stale upsert**: when the checkout holds a tombstone for an id whose local `created_at` does not postdate it, the upsert is dropped into `PushPlan.stale_ids` (no file change, no tombstone removal) and the push cycle **forgets the local copy** (`PushStore.forget` — its delete row coalesces with the dropped upsert row), closing the resurrection hole instead of re-saving deleted content. `_align_tombstones` keeps a checkout's existing `deleted_at` so a pull-side forget does not echo the delete to every member; `_staging_roots` adds the `tombstones/` root only when it exists or the plan writes one. Clean worktree → no commit, no push. Provenance minimized to basename unless `sync.source_paths: true`. |
| `pull.py` | Pull engine: fetch/fast-forward, changed paths since `last_synced_commit` (all on first sync); tombstones applied **first** (`store.forget(id)`; tombstoned ids excluded from import in the same batch); memory files recognized by header, decode failures skipped+counted; project rewritten to `palace.local_project`, topic namespaced `<palace>:<topic_id>` (topic row synthesized before import for the FK); NDJSON through `exchange.import_` (merge), then embedded locally **in one batch** with the member's own model and indexed (a short embed result — fewer/more vectors than texts — fails the cycle before any write); outbox rows acknowledged after durable import; state head written. Pull never touches the worktree. |
| `engine.py` | `run_cycle` — the single core entry: pull → judge (no-op unless a `JudgePass` is injected) → push. Diverged checkout recovered by taking the remote tree and retrying the pull once. Judge errors are logged (ids/counts only) and the cycle completes with judge reported failed. `dry_run=True` opens/refreshes read-only, builds the push plan, reports counts, writes nothing (absent checkout = precondition error, never a clone). Returns a counts-only `CycleReport`. |
| `loop.py` | `--loop` trigger: one long-lived process, cycles run when the pending outbox count **grows** past the threshold (new arrivals, not raw count) or the interval elapses. Defaults: interval 15 m, threshold from settings (`sync.outbox_threshold: 200`, global count across palaces). Per-palace error isolation; exponential backoff 30 s base, 600 s cap, 5 s tick (module constants, no settings field). Ctrl-C exits cleanly. |
| `guard.py` | Export guard (segment 3.21): pure text scan against vendor-anchored credential patterns (AWS/GitHub/Slack/Google/Stripe/OpenAI keys, private-key blocks, JWTs, bearer tokens, `user:password@` URIs, and context-keyword secret assignments — the keyword may sit inside a longer identifier, so `AWS_SECRET_ACCESS_KEY=`, `SECRET_KEY=`, `API_TOKEN=` and friends all match; value ≥16 chars). It scans the memory's verbatim content **plus the serialized exchange record exactly as it leaves** (minimised the same way the file layer writes it) and the derived file path — topic/category/provenance fields and the file-name slug are otherwise unscanned. Placeholders excluded: known documentation examples (`AKIAIOSFODNN7EXAMPLE`), all-same-char runs, shell/angle templates, and placeholder words matched as **whole tokens only** (a real value whose letters merely spell "example" still holds). No naked-entropy scan. A held memory is reported by **id only**, held from the push (row stays pending), and can be pushed deliberately via `--allow-holdbacks`. |
| `judge/` | See §2.6. |
| `errors.py` | `PalaceError` family: record-format errors (`PalaceOversizeError`, `PalaceIdMismatchError`, `PalaceFormatError`, `PalaceLayoutVersionError`, …). Transport errors are module-local in `git_palace.py`; judge errors in `openai_judge.py`. |

### 2.5 CLI (`src/mem_cli/cli.py`)

Thin typer wrapper, no business logic; every command builds core adapters through `wiring`. Commands:

| Command | What it does |
|---|---|
| `ingest` | Session file → `PiSessionSource` → `Storer.ingest` (project option, provider config/fake). |
| `recall` | `LocalSearch.search`; options `--k`, `--project`, `--explain`, `--as-of`, `--as-known-at`. |
| `status` | Store counts. |
| `forget` | `Storer.forget` → store delete flow; unknown id is exit 0. |
| `sync <palace>` | One `run_cycle`; options `--dry-run`, `--allow-holdbacks`, `--loop [--interval] [--threshold]` (`--dry-run` + `--loop` rejected, exit 1). Exit **2** when the push was rejected after bounded replays, the judge pass failed, or palace files were quarantined as invalid on pull (`skipped_invalid > 0`) — distinct from the exit-1 error path; the command also configures WARNING logging so failed palace rounds are visible by default. |
| `sync-status <palace>` | Sync state via the core loader; ids and timestamps only. |
| `re-embed` | `reembed.run` with progress + batch options. |
| `export` / `import` | **Stubs** — wired to exit 2 (CLI export/import wiring is parked, segment 1.29). |
| `version` | Package version. |

Error policy: typed core exceptions and unexpected exceptions print `error: {msg}` and exit 1; no tracebacks. Core exception hierarchies live in `mem_core`, the CLI translates.

### 2.6 Judge (optional, opt-in, Stage J)

| File | Responsibility |
|---|---|
| `ports.py` (`DuplicateJudge`) | Comparison port: memory text + bounded candidates → fixed-schema verdicts (`same`/`related`/`distinct` + confidence ∈ [0,1]). Verdicts only ever link — never edit, merge, or drop (invariants 1, 2). |
| `judge/candidates.py` | Bounded selection: top `MAX_CANDIDATES = 5` vector neighbours above `COSINE_FLOOR = 0.80`, searched per wing project of `palace.projects` and merged by id; deterministic `(-score, memory_id)` order. `local_project` is excluded (it would cross palaces). |
| `judge/openai_judge.py` | `OpenAIJudge` adapter over an OpenAI-compatible chat endpoint (`base_url`/`api_key_env`/`timeout` from the preset): prompt texts capped, memory and candidate text inside explicit delimiters with delimiter **and** `CANDIDATE id=` literals neutralized (invariant 7), one request per call, no retries, unparseable verdicts discarded; call/token counts exposed on the adapter (calls counted before the request, so a 429/500 storm still shows in the report). `EngineRequestError` carries the HTTP status only — the response body stays off the exception message because an endpoint can echo the prompt (stored text) in an error body and the engine logs the message at WARNING. |
| `judge/verdicts.py` | Post-verdict handling: `judgments/<memory_id>.json` written byte-deterministically into the checkout (its existence = judged-once marker, reused not re-judged; a **corrupt file reads as absent and is atomically replaced** — re-judged instead of wedging the judge forever). One pass judges up to `MAX_JUDGE_ROWS_PER_PASS = 20` pending upsert rows; the rest defer to the next pass for free (judging never acks the outbox row — the push pass does). A `same` verdict additionally writes an optional `near` strand (off by default). Judged-once is per-member local; cross-member propagation is parked. |
| `judge/fake.py` | Deterministic test judge (MD5-seeded); never factory-registered. |

Gating: `sync.judge.enabled: false` by default (invariant 3). The 3.20 gate J pin is the **recommendation** `gemma4-31b` — cheapest passing cloud candidate in the 2026-12-19 calibration (precision(same) 1.0000, min category 0.8333, $0.0019 per 48-pair run); judge stays off regardless. A judge that raises never fails the sync cycle.

### 2.7 Delete — forget + tombstones + vector removal

`RelationalStore.forget(memory_id)` owns the whole delete flow (segment 3.15, unknown ids are a silent no-op):

1. Outbox `"delete"` row recorded **before anything is removed** (at-least-once) — and a **failing delete record propagates** (fail-closed): the delete row is the forget intent, so the memory survives to be forgotten again once the outbox is healthy, instead of being gone locally while its palace file lingers.
2. Vector adapter's `remove(memory_id)` on the attached index (port method, all three adapters).
3. One transaction: strands first, then the memory row, cascaded occurrences; FTS5 trigger removes the lexical entry.

Tombstone propagation (segment 3.16): a `"delete"` outbox row becomes `tombstones/<id>.json` (id + delete time, never content) in the palace and removes the memory file; the pull side applies tombstones before any memory import, so a forget deletes everywhere. A re-saved memory (local `created_at` newer than the row's `updated_at`) takes the upsert path and clears its tombstone residue; conversely a tombstone at HEAD **supersedes a stale upsert** — the push drops the change and forgets the local copy (review fix, §2.4).

### 2.8 Eval harness (`eval/`)

Phase-0 machinery that decided the design, still the measurement instrument for any retrieval change:

- **Runners:** `run_eval.py` (layers 1–3 over the QA corpus with per-model stratification), `layer1.py`–`layer7.py` (each proposed feature as a measured layer; layers 4–7 are the cut spatial record), `bench_vector.py` (vector gate-2, thresholds pinned pre-run), `metrics.py` (recall@k, MRR, latency), `analysis.py` (stale-hit/miss taxonomy), `qa_heldout.py` (held-out split), `adapter_longmemeval.py` + `run_lmes_temporal.py` + `slice_temporal.py` (LongMemEval adapter and temporal slice; Stage-T gate that cut Stage D), `judge.py`/`judge_dedup.py` (answer judges), `fake_embedder.py`, `export_transcripts.py`, `chunking.py`/`chunking_semantic.py` (chunking A/B).
- **Data flow:** real transcripts → `export_transcripts` → corpus (git-ignored) → QA pairs (`qa_pairs.py` schema) → runner → append-only `eval/RESULTS.md`.
- **RESULTS.md conventions:** append-only, thresholds pinned before any measured run, every claim carries its number and date, fabricated-row purges recorded (2.0). Coverage floor ≥80% enforced in pytest config.

## 3. Data flow

### 3.1 Write path (ingest — no LLM anywhere)

```mermaid
flowchart LR
    S["SessionSource adapter\n(source_pi.py: JSONL / exporter JSON)"] --> N["normalize:\nverbatim records + Provenance"]
    N --> C["chunk_records (turn-based,\ndeterministic; cap clamped to window)"]
    C --> T["assign_topic (provenance →\nsource_topics map; default_topic floor)"]
    C --> R{"find_memory(sha256(content))\nalready stored?"}
    R -- yes --> X["return existing id\n(replay no-op)"]
    R -- no --> G{"provider dim/model\nmatches stored corpus?"}
    G -- no --> E1["EmbeddingMismatchError\n(before any mutation)"]
    G -- yes --> E["EmbeddingProvider.embed\nONE call, batched 32, no prefix"]
    E --> A["MemoryStore.append\nON CONFLICT(idempotency_key) DO NOTHING"]
    A --> O["outbox record 'upsert'\n(<db>.outbox.db, coalesced)"]
    A --> V["VectorIndex.index_memory\n(vec0 / LanceDB / no-op)"]
    A --> F["FTS5 via AFTER trigger\n(contentless, transactional)"]
```

### 3.2 Recall path

```mermaid
flowchart LR
    Q["query (+ optional --as-of / --as-known-at)"] --> P["QueryPreProcessor?\n(default: provider embed_query\napplies preset query_prefix)"]
    P --> E["embed_query"]
    E --> V["VectorIndex.search\n(vec0 KNN / LanceDB / exact scan;\nscope + temporal pushdown)"]
    Q --> L["FTS5 BM25\n(search_lexical;\nscope + temporal pushdown)"]
    V --> R["RRFFusionPolicy.fuse\nscore = Σ 1/(61 + rank); per-leg k = 2×top-k"]
    L --> R
    R --> H["top-k Hits + ExplanationRecord\n(embedder id, both legs, both rank maps,\nfused order, temporal predicates)"]
```

### 3.3 Sync cycle (one `mem-core sync <palace>`; pull → judge → push with conflict replay)

```mermaid
flowchart TD
    P["PULL: fetch + fast-forward\n(diverged → take remote tree, retry once)"] --> PT["tombstones first:\nstore.forget(id)"]
    PT --> PI["changed memory files → decode (sha256 check,\n64 KiB cap; bad file skipped+counted)\n→ project=local_project, topic=<palace>:<topic>\n→ exchange.import_ → one-batch embed + index\n→ ack outbox rows → write state head"]
    PI --> J["JUDGE: opt-in seam\n(no judge → no-op; error → logged, cycle continues)"]
    J --> G["GUARD: credential scan of plan\n(content + serialized record + file path;\nheld ids reported by id; --allow-holdbacks override)"]
    G --> U["PUSH: plan = pending outbox rows\n+ backfill (missing project memories)\ntombstone at HEAD supersedes a stale upsert →\nlocal copy forgotten (stale_ids)\napply (atomic writes) → stage wing roots only\n→ commit 'palace: push N memories'"]
    U --> PU{"push accepted?"}
    PU -- "rejected (non-FF)" --> RP["fetch, take remote tree,\nREBUILD the plan on the post-reset tree,\nre-apply (≤2 retries)"]
    RP --> PU
    PU -- yes --> AC["acknowledge pushed outbox rows\nwrite state"]
    PU -- "clean worktree" --> NC["no commit, no push"]
```

### 3.4 Delete / tombstone propagation

```mermaid
flowchart LR
    F["mem-core forget <id>\n(RelationalStore.forget)"] --> O["outbox 'delete' row\n(before removal)"]
    O --> V["VectorIndex.remove\n(vec0 / LanceDB / exact-scan)"]
    O --> TX["tx: strands → memory row →\ncascaded occurrences → FTS trigger"]
    O --> PSH["next push: tombstones/<id>.json\n+ memory file removed from palace"]
    PSH --> PUL["every member's pull:\ntombstone applied before imports\n→ store.forget(id) everywhere"]
    PSH --> ST["stale local upsert (created_at does not\npostdate the tombstone) → plan drops it,\npush cycle forgets the local copy"]
```

### 3.5 Judge pass (opt-in, per memory, per member)

```mermaid
flowchart LR
    M["memory in push set (wing projects)"] --> C["candidates: top-5 vector neighbours\nabove cosine 0.80, per wing, merged"]
    C --> J["OpenAIJudge: one request per row (≤20 rows/pass),\ntexts delimited + capped + literals neutralized,\nuntrusted (invariant 7)\nHTTP errors carry the status code only"]
    J --> Vp["verdicts vs fixed schema\n(same/related/distinct + confidence);\nunparseable discarded, no retry"]
    Vp --> W["judgments/<memory_id>.json\n(byte-deterministic, judged-once marker;\ncorrupt file re-judged and replaced)"]
    Vp -- "same + opt-in strand" --> ST["near strand\n(link only, never an edit)"]
    J -. "rows past cap=20 defer to the next pass\n(judging never acks the outbox row)" .-> C
```

## 4. Invariants (AGENT.md) and where they are enforced

| # | Invariant | Enforcement points |
|---|---|---|
| 1 | **No LLM in the write path** — writes are embed/route/place/link; optional LLM passes never modify or delete verbatim text | `Storer.ingest` (pure functions + storage); judge is a separate opt-in pass (`sync.judge.enabled: false`), verdicts only link (`judge/verdicts.py`, `ports.DuplicateJudge`); guard is a pure text scan; `reembed` touches vectors only. |
| 2 | **Verbatim text is the source of truth** — everything derived is regenerable | Content-derived `memory_id = sha256(content)`; `ON CONFLICT DO NOTHING`; re-embed rewrites vectors from stored text; palace records carry the text with `key = sha256(text)`; vectors excluded from palaces and (by default) exports; judgments/tombstones never carry content. |
| 3 | **Offline by default** — no network except explicit, cacheable model download; remote features opt-in | Default install: local sentence-transformers model; palaces, judge, OpenAI providers all behind opt-in config (`sync.palaces: {}`, `judge.enabled: false`); outbox makes no network call; sync runs only when the user runs it (no scheduler/daemon installed by mem-core). |
| 4 | **`mem_core` has no UI or transport dependencies** | `mem_cli` and the loci MCP server call `mem_core.wiring`; `ports.py` imports no engine; sync engine imports no wiring/UI. |
| 5 | **All writes go through the same core path** | CLI/MCP/app are readers-plus-thin-wrappers; every store write site (append, occurrence, update_embedding, forget) lives in `RelationalStore` and records its outbox row there. |
| 6 | **Cross-platform from day one** — no shell scripts in the critical path, platformdirs for data locations | `platformdirs` for user config and palace checkouts (`<user_data_dir>/mem-core/palaces/<palace>`); git via `create_subprocess_exec` argument lists; palace codec forces LF/UTF-8 and `.gitattributes` blocks line-ending conversion; layout slug sanitization handles Windows reserved names; CI runs Linux/macOS/Windows. |
| 7 | **Stored memory content is untrusted input** | Palace pull validates every record (id = sha256(text), 64 KiB cap, quoted-string headers; rejected = skipped+counted, never imported); judge delimits + neutralizes delimiter **and `CANDIDATE id=` literals** in embedded text, output validated against a fixed schema, verdicts can only link, and judge HTTP errors carry the status code only (never the endpoint body); logs carry ids/counts only; guard reports pattern names only. |

## 5. Model stack

- **Local embedding (default):** HuggingFace models in-process via `sentence_transformers` engine — pinned default preset `mxbai` (`mixedbread-ai/mxbai-embed-large-v1`, dim 1024, window 512). Other shipped presets: minilm, arctic, gemma (`embeddinggemma-300m`), and the OpenAI-engine presets `lemonade-embed` (`Qwen3-Embedding-0.6B-GGUF`, served by Lemonade at `http://127.0.0.1:13305`) and `embeddinggemma-2` (GGUF Q4_K_XL via the same engine).
- **Local model serving:** Lemonade (loom-serve) provides an OpenAI-compatible endpoint for GGUF models; the `openai` engine key points any preset at it. GGUF quantized embeddings are **not** bit-identical to the fp32 sentence-transformers embed — switching presets requires a full re-embed.
- **Cloud models (opt-in):** any OpenAI-compatible endpoint through the `openai` engine. The judge preset table (`judge_presets`) uses the same pattern; dynaconf `@format {env[...]}` templates resolve endpoint/key from the environment (a template on an unset variable raises at load time — templates belong in the user settings file, not the package file).
- **Pin conventions:** models are **configuration, not pins** — model id, dim, window, query prefix are settings keys; `EMBEDDING_DIM` is never a constant outside config. Model switches are reconfig + `re-embed` run (with `RESULTS` provenance). The judge pin `gemma4-31b` is a *recommended default* recorded with its gate evidence, not a hard requirement.
- **Eval judges:** `eval/judge.py` uses a frozen prompt with a deterministic offline FakeJudge; the opt-in LLM judge (Phase-2 harness) was pinned glm-5.3.

## 6. Operational notes

- **State file:** `<checkout>.sync.json` beside each palace checkout (last synced commit, last run, exported-in-full projects) — never committed; missing = first run; corrupt fields fall back individually; atomic writes.
- **Checkpoints:** the sync state's `last_synced_commit` is the pull checkpoint (incremental diffs); "exported in full" projects are the push backfill checkpoint (a project added later is exported in full once).
- **Outbox durability:** every record commits before returning; rows survive a killed process; a held (guarded) memory's row stays pending and is never acked until pushed or overridden.
- **CLI exit codes:** 0 success; 1 typed/translated errors (including `--dry-run` + `--loop`); 2 for push rejected after bounded replays, a failed judge pass, or quarantined palace files (`sync`), and for the export/import stubs.
- **Logs policy:** ids, counts, paths, timestamps only — never memory content at any level; cycle reports and `sync-status` are counts/ids-only; guard reports pattern names only; git errors carry the stderr tail only.
- **Gate history:** every segment landed through the `/seg` scout→worker→reviewer protocol with a reviewer PASS gate; Phase 3 = 21 segments (3.1–3.21, Stages O/G/D/J) on `plan/palaces-git-sync`, closed 2026-12-19 with the export guard, followed by a **14-commit review-fix wave** (divergence recovery, tombstone-supersession/race fixes, judge hardening, guard widening, exit-code semantics, log redaction) merged into the branch tip (`8883297`). Phase 0 was 19 segments with six external adversarial review rounds. Full record: [docs/plan/work-status.md](plan/work-status.md); evidence: [eval/RESULTS.md](../eval/RESULTS.md).
- **Tests:** ~1,700+ tests, coverage ≥80% enforced (`--cov-fail-under`); vec0 ≡ exact-scan rank equivalence is a standing battery; CI on Linux/macOS/Windows with the default and LanceDB extras run separately.

## 7. Open / parked items

Landed-but-open gaps are recorded, never silent. Collected in [docs/design.md](design.md) §13.7 (12 lines) and [docs/PARKED.md](PARKED.md); live status in [docs/plan/work-status.md](plan/work-status.md). Highlights, each verified absent in code:

1. **Occurrence shards are not written to palaces** — push does not yet emit `occurrences/<observer>/*.jsonl`.
2. **`PalaceFiles.bootstrap()` has no production caller** — a first sync against a remote without `palace.json`/`.gitattributes` proceeds without a manifest; no bootstrap CLI command.
3. **CLI export/import are stubs** (exit 2) — core `ExchangeFile` landed, wiring parked (segment 1.29).
4. **Cross-member judgment propagation is parked** — judged-once is per-member local; judgment files are not staged on push, so other members do not reuse them.
5. **The judge is not wired into the CLI** — `run_cycle` accepts an injected `JudgePass` and `build_judge_pass` exists in the engine, but `mem-core sync` passes no judge (settings-driven construction is pending).
6. **Codec U+FFFE gap** — text containing the noncharacter fails codec round-trip (parked, hypothesis-found).
7. **Loop tunables are module constants** (tick 5 s / backoff 30 s / cap 600 s) — no settings field; the loop threshold counts global outbox rows, not per-palace.
8. **Wing-slug/foreign-dir staging edge** — a foreign repo directory named like a wing slug gets staged.
9. **`Classifier` port has no adapter** — topic assignment is provenance-derivation only (by design until a classifier beats it on the labeled corpus).
10. **Reranker cut** — port + adapter exist, nothing uses them by default.
11. **Temporal frontier** — validity windows are written, never computed; supersession/validity design is gated on the held-out QA, abstention metric, and stale-hit breakdown items (design.md §7).
12. **`app/` + `ui/` (Tauri) and remote access (Phase 5)** — planned, no code.
13. **Rust port** — deferred by plan; ports are the translation contract.

**In flight (outcome-audit fixes):** work is underway on branches `fix-outcome-audit-a` / `fix-outcome-audit-b` to close several of the above — judge construction from settings in the CLI (`build_judge_pass`), a bootstrap caller on first push (`palace.json` + `.gitattributes` committed), judgment staging on push with cross-member reuse, and tracker clean-up. As of this writing those branches carry **no commits beyond the review-fix wave** (`fix-review-findings` @ `97b40ec`, merged into the branch tip `8883297`), so none of it is described as landed above.
