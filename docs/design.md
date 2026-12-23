# MemCore design (v0.1) — the hybrid baseline

**The active design document.** First and only full design — project stage v0.1.

This revision is brought current to the landed system as of the
`plan/palaces-git-sync` branch (PR #19): every phase's landed code is
described, §0 gives the system-wide component map and data flows, and
§13–§16 cover Phase 3 (clusters), the model stack, operational notes and
the parked list (with the outcome-audit fixes recorded as landed).

**How we got here — the short version.** The original design
([archive/design.md](archive/design.md)) proposed a spatial retrieval thesis —
rooms, strands, walks, "retrieval is a walk, not a query." Before building it, we
built the evaluation harness first (Phase 0, `eval/`): exported 78 real sessions
into a corpus, authored QA pairs, implemented each proposed feature as a measured
layer, and ran keep/cut gates with paired bootstraps — then survived six rounds of
external adversarial review that demanded follow-up experiments (r-sweeps, routing
calibration probes, tokenizer-aware truncation controls, family-wide multiplicity
correction; raw record in `eval/RESULTS.md`, rounds 1–7). The verdict: the spatial
layers showed no gain in any tested configuration; the plain hybrid baseline
(vector + full-text, RRF) won. This document is that baseline's design — and the
evidence trail behind every load-bearing claim. The old document is preserved in
the archive as the record of what was tested and rejected.

Spatial machinery returns only if a named gap survives the measurement
prerequisites in §7 — and only as an adapter behind an existing port, never as a
rewrite.

House rule from Phase 0: every claim in the design that can carry a number must
carry the number and its source. The evidence base is `eval/RESULTS.md`
(append-only, rounds 1–7) and six rounds of third-party review.

## 0. The system at a glance — components, phases, data flow

MemCore is a **local-first, cross-platform memory system for AI assistants**,
plus a thin CLI over it. It stores conversation chunks **verbatim** (no LLM
in the write path — invariant 1), links memories with typed strands, files
every memory under a topic, and recalls with the measured hybrid baseline of
§3. Cross-machine sharing runs through **clusters** (§13): shared git
repositories holding one Markdown file per memory, synced with a
counts-only, no-LLM cycle. **Store-first:** the verbatim text in SQLite is
the source of truth; everything derived — embeddings, vector indexes,
fused ranks, cluster files, judgment links — is regenerable from it and
never modifies it (invariant 2).

### 0.1 Phases

| Phase | Content | Status |
|---|---|---|
| 0 | Evaluation harness (`eval/`): 78 real sessions, 229-chunk corpus, 68 QA pairs, keep/cut gates for every retrieval idea; the spatial layers measured and **cut**, the hybrid baseline won | Landed 2026-10-19 |
| 1 | `mem_core` MVP: ports, config, store, FTS5, sqlite-vec, RRF, Storer, LocalSearch, Exchange format, re-embed | Landed (PR #2 chain) |
| 2 | Temporal semantics (`as_of`/`as_known_at`, event/transaction time), occurrences, supersedes history in fetch, LongMemEval adapter; Stage-T gate cut Stage D | Landed 2026-12-08 (PR #5) |
| 3 | Clusters: outbox, git sync, cluster layout v2 (deletion by absence, no tombstones), judge (opt-in), export guard | Landed on `plan/palaces-git-sync` (PR #19) |
| 4–6 | Decision layer (optional), remote access, packaging | Planned, no code |

The MCP server lives in its own repo ([loci](https://github.com/CuriosityBiz/loci))
over the same `mem_core.wiring` functional API; the Tauri app (`app/`, `ui/`)
is planned with no code shipped.

### 0.2 Component map

**Core (`src/mem_core/`)**

| File | Responsibility |
|---|---|
| `types.py` | Frozen dataclasses for every port shape: `Provenance`, `Memory`, `Hit`, `ExplanationRecord`, `Scope`, `VerbatimRecord`, `OutboxOp`/`OutboxRow`. |
| `ports.py` | The porting contract — 13 runtime-checkable Protocols, all `async def`: `EmbeddingProvider`, `MemoryStore`, `LexicalIndex`, `VectorIndex`, `FusionPolicy`, `QueryPreProcessor`, `Reranker` (optional, no default adapter — cut Phase 0), `SessionSource`, `Classifier` (optional refinement), `Exchange`, `Outbox`, `ClusterTransport`, `DuplicateJudge` (+ `JudgeCandidate`/`JudgeVerdict`). Zero engine imports. |
| `config.py` + `settings.yaml` | Dynaconf load (package YAML + optional platformdirs user file, shallow top-level merge) + `DYNACONF_` env overrides + pydantic validation. Every tunable lives here: named embedding presets (mxbai default), `batch_size: 32`, `fusion.k: 61`, `retrieval.k: 3` + fetch caps, `vector_index.backend`, `window_policy`, `chunk_cap: 8192`, source→topic map, `sync:` block, `judge_presets`. |
| `wiring.py` | Construction helpers shared by every transport: `build_store` (outbox at `<db>.outbox.db` — a failing outbox never blocks a save), store + vector + lexical indexes attached), `build_provider` (`"config"`/`"fake"`). |
| `storer.py` | The write path ("the loom"): chunk → provenance-derived topic → batched embed → idempotent append → vector index. `memory_id = sha256(content)`; replay is a cheap `find_memory` pre-check; `EmbeddingMismatchError` refuses incompatible provider/model before any mutation; `forget()` thin-delegates to the store. |
| `search.py` | `LocalSearch` — the read path: optional prefix → `embed_query` → vector leg + lexical leg (per-leg k = 2×top-k) → RRF fuse → top-k + `ExplanationRecord`. Temporal args `as_of`/`as_known_at` normalized (date-only = end-of-day snapshot, all to UTC) and pushed into both legs. |
| `chunking.py` | Deterministic turn-based chunker; `effective_chunk_cap` clamps the configured cap to the preset's `window_tokens`. |
| `taxonomy.py` | `assign_topic`: config key as case-insensitive substring of `source_uri` (first key wins); fallback `default_topic` — every memory always has a topic. |
| `exchange.py` | `mem-core-export/1` NDJSON format + port functions (byte-identical output for unchanged state; vectors excluded by default; import merges by content-derived key). `Exchange.sync` is a stub, superseded by the cluster transport. |
| `reembed.py` | Re-embed maintenance run: reload verbatim texts, validate model consistency, rebuild the vector table on dim change, batch-embed, update; content untouched. |
| `source/source_pi.py` | `SessionSource` adapter over pi transcripts (JSONL + exporter JSON), yielding verbatim records with provenance. |

**Storage (`src/mem_core/storage/`)**

| File | Responsibility |
|---|---|
| `relational_store.py` | `RelationalStore` — SQLite `MemoryStore` adapter: WAL, busy timeout, short transactions, stdlib `sqlite3` via `to_thread`. Idempotent append, scoped search (delegated to attached index adapters), strand CRUD + `find_supersedes_history` (BFS ≤128, id tie-break), occurrences, `embedding_state`, `update_embedding_model` (metadata only — single-copy embeddings, plan 2026-12-19 §10: vectors live in the Lance table), `forget` (§13.7 deletion). Outbox call sites fire on `append`/`add_occurrence`/`update_embedding_model` (`upsert`) and `forget` (`delete`): upsert failures never block the write, a **delete**-row failure propagates (fail-closed — the delete row is the forget intent). Embeddings L2-normalized on write so vec0 L2 ≡ cosine ranking. |
| `migrations/` | Numbered SQL migrations via a flock-serialized runner: `001_init` (topics, memories with `idempotency_key UNIQUE`, strands), `002_temporal`, `003_occurrences`, `004_strand_lookup`. Never edit an applied migration. |
| `outbox_sqlite.py` | `SQLiteOutbox` — the `Outbox` port over its **own** file (`<store>.outbox.db`): one table, `record` coalesces per memory id (both directions upsert↔delete), commits before returning. |
| `exchange_file.py` | `ExchangeFile` — the `file` adapter behind `Exchange` (reference NDJSON export/import). |

**Recall**

| Component | Responsibility |
|---|---|
| `embedding/` | `EmbeddingProvider` adapters, engine-keyed dispatch from `preset.engine`: `sentence_transformers` (HF in-process; pinned default mxbai, dim 1024, window 512) or `openai` (any OpenAI-compatible endpoint, e.g. Lemonade GGUF). Fixed batch 32 enforced inside the provider (unbatched corpus embed once peaked 58.8 GB RSS). Documents unprefixed; queries via `embed_query` with the preset's `query_prefix`. `fake_provider.py` is test-only, not factory-registered. |
| `vector/` | `VectorIndex` adapters: `sqlite_vec_index.py` (default vec0, its mirror deriving from the shared Lance table), `lancedb_index.py` (opt-in backend, local dir only, flat exact kNN with a quality-gated ANN opt-in, reconciled from SQLite at startup). Single-copy embeddings (plan 2026-12-19 §10): stored vectors live only in the Lance table under both engine choices; the pre-L5 `exact_scan_index.py` fallback is retired (§3, plan §10.3). |
| `lexical/fts5_index.py` | `LexicalIndex` over a contentless FTS5 table, kept in sync by AFTER triggers on `memories`, BM25 rank negated, scope pushed into the join. |
| `fusion/rrf_fusion.py` | `FusionPolicy`: RRF `score = Σ 1/(k + rank)`, `k=61`; rank-based, never score-mixed; deterministic tie-breaks. |
| `rank/` | `Reranker` port + `openai_reranker.py` adapter — **cut in Phase 0**; exists, nothing on the default path uses it. |

**Sync / clusters (`src/mem_core/sync/`) — §13.** `git_cluster.py` (transport: clone, fast-forward — divergence → `DivergedError`, never merges —, changed paths, push; subprocess argument lists, 120 s timeout, URL userinfo redacted in error tails), `codec.py` (pure byte-level encode/decode for every cluster file shape; `key = sha256(text)`, 64 KiB cap, forced double-quoted YAML), `layout.py` (cluster layout v2 path functions: topic, optional category, optional sub-category, `<memory_id>.md`; cross-platform slug sanitization), `cluster.py` (checkout filesystem layer: bootstrap — called by `run_push` before the plan build, so a first push into an empty cluster commits `cluster.json` + `.gitattributes` —, header-based scan, atomic jailed apply), `state.py` (`<checkout>.sync.json` beside the checkout, never committed), `push.py` (plan from outbox rows + backfill, plus one strand file per strand whose endpoints are covered; update-where-it-lies; a `delete` row removes the memory's file and the strand files that name it; replay **rebuilds** the plan on the post-reset tree, ≤2 retries; stages the plan's exact paths via `--pathspec-from-file`, plus the bootstrap root files and the `judgments/` root when it holds files — no tombstones, a foreign folder that carries a topic's name is never staged), `pull.py` (deletions first — a `D` of `<64 hex>.md` forgets the memory it names, `--no-renames` on the diff so a move is a `D` plus an `A`; strand import after memories with endpoint checks; header recognition, project/topic rewrite, one-batch embed + index, ack after durable import), `engine.py` (`run_cycle`: pull → judge → push; divergence recovery; counts-only report), `loop.py` (`--loop` triggers: threshold on **new arrivals**, global count; per-cluster isolation, exponential backoff 30 s→600 s), `guard.py` (export guard: vendor-anchored credential scan of content + the serialized record as it leaves + the derived file path; held ids reported by id; `--allow-holdbacks`), `judge/` (§13.8).

**CLI (`src/mem_cli/cli.py`)** — thin typer wrapper, no business logic: `ingest`, `recall` (`--k`, `--project`, `--explain`, `--as-of`, `--as-known-at`), `status`, `forget`, `sync` (`--dry-run`, `--allow-holdbacks`, `--loop [--interval] [--threshold]`; exit 2 on rejected push / failed judge / quarantined files; wires `sync.judge` into the cycle — when enabled it builds the judge pass from the preset via `build_judge_pass` and hands it to `run_cycle` on both the one-shot and loop paths; while disabled no judge object is built and the judge package is not even imported; an enabled-but-empty preset warns and runs judge-free, an unknown preset is a CLI error), `sync-status`, `re-embed`; `export`/`import` are exit-2 stubs (wiring parked). Typed core exceptions print `error: {msg}` and exit 1.

**Eval harness (`eval/`)** — the Phase-0 machinery that decided this design and the measurement instrument for any retrieval change: `run_eval.py`, `layer1–7.py`, `bench_vector.py`, `metrics.py`, `analysis.py` (stale-hit/miss taxonomy), `qa_heldout.py`, `adapter_longmemeval.py` + `run_lmes_temporal.py` + `slice_temporal.py` (LongMemEval; the Stage-T gate that cut Stage D), `judge.py`/`judge_dedup.py`, `chunking.py`/`chunking_semantic.py`, `export_transcripts.py`. Data flow: real transcripts → export → corpus (git-ignored) → QA pairs → runner → append-only `eval/RESULTS.md` (thresholds pinned before any measured run).

### 0.3 Data flows

Write path (no LLM anywhere; §9 details it):

```mermaid
flowchart LR
    S["SessionSource adapter"] --> C["chunk (turn-based, deterministic)"]
    C --> R{"sha256(content)
already stored?"}
    R -- yes --> X["replay no-op"]
    R -- no --> E["embed — ONE call, batched 32,
no prefix; dim/model guard first"]
    E --> A["append — ON CONFLICT DO NOTHING"]
    A --> O["outbox 'upsert' row"]
    A --> V["vec0 index + FTS5 trigger"]
```

Recall path (§3):

```mermaid
flowchart LR
    Q["query (+ --as-of / --as-known-at)"] --> E["embed_query (preset prefix)"]
    E --> V["VectorIndex.search (KNN)"]
    Q --> L["FTS5 BM25"]
    V --> F["RRF fuse (k=61, per-leg k = 2×top-k)"]
    L --> F
    F --> H["top-k + ExplanationRecord"]
```

Sync cycle (§13.3 details each step):

```mermaid
flowchart TD
    P["PULL: fetch + fast-forward
(diverged → remote-tree reset, retry once)
deletions first → validate → import
→ one-batch embed + index → ack → state"] --> J["JUDGE: opt-in seam
(no judge → no-op; error → logged,
cycle continues)"]
    J --> G["GUARD: credential scan
(content + record + file path;
held by id; --allow-holdbacks)"]
    G --> U["PUSH: outbox rows + backfill;
delete row → file removed;
stage exact paths → commit → push"]
    U -- "rejected" --> RP["fetch, remote tree,
REBUILD plan, re-apply (≤2)"]
    RP --> U
    U -- "clean worktree" --> NC["no commit, no push"]
```

Delete propagation (§13.7):

```mermaid
flowchart LR
    F["forget(id)"] --> O["outbox 'delete' row first
(failure propagates — fail-closed)"]
    O --> V["VectorIndex.remove"]
    O --> T["tx: strands → row →
cascaded occurrences → FTS trigger"]
    O --> P["push: memory file removed
(+ the strand files that name it)"]
    P --> M["every member's pull:
D of <64 hex>.md → forget before imports"]
```

Judge pass (opt-in, §13.8):

```mermaid
flowchart LR
    M["pending upsert rows
(≤20 per pass; rest defer)"] --> C["top-5 neighbours
above cosine 0.80, per project"]
    C --> J["OpenAIJudge — one request,
texts delimited + capped + neutralised,
HTTP status-only errors"]
    J --> V["verdicts vs fixed schema;
unparseable discarded"]
    V --> W["judgments/<id>.json
(judged-once; corrupt → re-judged)"]
    V -- "same + opt-in" --> ST["near strand — link only"]
```

## 1. What this design changes

| | archived design (v1) | this design |
|---|---|---|
| Retrieval | route to room → search locally → positional bias → strand spread → rerank | **hybrid vector + full-text, RRF-fused, top-k** — both legs on sqlite-vec + FTS5 by default, LanceDB an equal opt-in (§3, "The LanceDB move") |
| Corpus organization | Rooms (centroid clusters), strands, tunnels | **Flat corpus + topic taxonomy** — every memory has a topic (product word: spool), optional category/sub-category; organization, not routing (§11) |
| Write path | Scribe routes/places/links | **Storer (the loom)**: derive topic, chunk, embed, append |
| Embeddings | — | **Configuration** — model id, dim, window all live in config (§5) |
| Explainability | ExplanationRecord of a walk | ExplanationRecord of the fusion (both leg lists, fused ranks) |

What survives unchanged from v1: verbatim memory records with validity windows,
ports-and-adapters, no LLM in the write path, offline by default, untrusted-content
handling, the project scope column, Python reference first. The store itself moved:
SQLite stays canonical for text and metadata, and one derived Lance table now
carries both retrieval legs (§3, "The LanceDB move").

## 2. Why — the Phase 0 verdict

Measured on 78 real sessions (229-chunk corpus, 68 QA pairs, headlines on the
scorable-61 subset, paired bootstraps throughout):

1. **Hybrid beats vector-only for the pinned model** (recall@3 0.5137 → 0.5902,
   +0.0765 CI crossing zero; MRR 0.5328 → 0.6284, +0.0956 CI excluding zero under
   all four seeds). Mechanism now measured (§4): for short-window models most of
   the lift is FTS compensating for truncated vectors; for a long-window model it
   is genuine complementarity.
2. **Routing showed no gain in any tested configuration** — centroid placement,
   size-capped placement, natural 52-room MiniLM placement, semantic k-means rooms
   with the rooms-routed knob swept (r = 1–14), against *both* the vector and the
   shipped hybrid baselines. Monotone-below-flat at every r. Harms were
   configuration-dependent and nothing survived family-wide Bonferroni (×16, all
   16 dual-metric CIs printed in RESULTS.md).
3. **Positional bias and trajectory are not testable in a static harness** —
   cut by construction, not by measurement.
4. **Strand spreading** was mildly dilutive whenever not artifact-swamped
   (multi-room probe −2.5 recall) at ~74% corpus token reach.
5. **Cross-encoder rerank** reorders actively (top-3 changed in 65/68 questions;
   8 gold gains vs 8 losses, net zero) for 1.2 GB and ~0.4 s/query (measured under
   the Phase-0 ONNX engine; the torch engine is slower still, §5) — cut on cost.
6. **Infrastructure:** sqlite-vec bit-identical recall to exact scan and to
   LanceDB **flat** search (~200× / 3× faster respectively); the bit-identity
   holds for flat Lance only — an ANN index is a quality-gated opt-in whose
   equivalence is measured recall, never bit-identity (§3, "The LanceDB move";
   the exact-scan adapter was later retired with the single-copy amendment).
   Turn-based chunking over semantic (decided on the 5.4× token-cost gate; its
   quality leg is disclosed as truncation-confounded, RESULTS round 6 §E).

## 3. The retrieval pipeline (the only retrieval pipeline)

```mermaid
flowchart LR
    Q["query text"] --> E["embed via QueryEncoder
    (provider + query prefix from config)"]
    Q --> X["Lance native FTS match (BM25,
    fts5_escape-sanitized)"]
    E --> V["Lance flat kNN, top-k
    (ANN a quality-gated opt-in)"]
    X --> F["RRF fuse (rank-based)"]
    V --> F
    F --> H["hits top-k
    + ExplanationRecord"]
```

- **Two legs, rank fusion — one shared Lance table; sqlite-vec + FTS5 the
  default engines (owner decision 2026-12-20), LanceDB the opt-in backend.**
  Default engines: vec0 exact kNN whose mirror derives from the shared Lance
  table, plus FTS5 BM25 over the canonical content. Lance backend: normalized
  embedding, Lance flat (exact) kNN — an ANN index is a quality-gated opt-in,
  off by default — plus BM25 over the full verbatim content via Lance's
  native full-text index, configured toward FTS5's tokenizer defaults.
  sqlite-vec + FTS5 are permanent default engines, never retirement
  candidates. RRF constant 61 (literature default, used as-is). Ranks, not
  scores — the legs' scales never need calibration.
- **No routing step.** Retrieval is flat, `project`-scoped or cross-project.
- **No rerank by default.** A `Reranker` port exists (§6) as an optional adapter —
  it failed its Phase-0 gate but the port costs one ABC.
- **Explanation:** the record names embedder, both leg lists, both ranks, the fused
  order. Retrieval explains itself, cheaply now.
- **k and leg sizes are config.** The Phase-0 harness ran k=3; per-corpus.

### The LanceDB move — what landed (2026-12-19/20)

Plan [2026-12-19-lancedb-move](plan/2026-12-19-lancedb-move.md), segments
L1–L7, all merged on `lancedb-move`:

| Segment | Outcome |
|---|---|
| L1 | Flat-default parity (Lance flat ≡ exact battery); ANN config — `ivf_pq` a quality-gated opt-in, off by default |
| L2 | Native FTS lexical leg on the shared table; FTS5↔Lance top-k overlap Jaccard@5 **0.958** with the plan §3.2 config (folding on) |
| L3 | Wiring — `lexical_index.backend`; Lance lexical requires Lance vector, validated at config load *(superseded by the store x engine matrix, plan 2026-12-21 §1.3: Lance lexical requires a Lance TABLE — `store='lance'` or vector backend `lancedb`; engines and store stay independent, typed errors govern invalid pairs)* |
| L4 | Evidence gate (`eval/RESULTS.md`): Lance-flat ≡ sqlite-vec **68/68** top-3; hybrid **0.5792 / 0.6120** vs **0.5738 / 0.6284** — both diffs inside the paired CI; reconcile ≈150–160 ms per cycle at ~5k rows |
| L5 | Default flip — both legs Lance; sqlite-vec + FTS5 selectable as rollback *(superseded by L7: the flip was reverted; the sqlite engines are the permanent default engines)* |
| L5b | Single-copy embeddings (plan §10): vectors live only in Lance; fragment policy — `optimize()` past 100 fragments |
| L6 | This doc pass |
| L7 | Default restored to sqlite-vec + FTS5 — Lance becomes the opt-in backend; single-copy storage unchanged (owner decision 2026-12-20) |

**End-state — single copy.** SQLite stays canonical for verbatim text,
metadata, and strands; the stored vectors live **only** in the Lance table
(`memories` has no `embedding` blob — migration 005), which also carries the
lexical `content` column. A lost Lance table loses the stored vectors: they
are regenerated by `mem-core re-embed` from content, never copied from
SQLite. sqlite-vec + FTS5 are the permanent default engines — the vec0 mirror derives
from the Lance table, so the `lancedb` extra is required under either choice; *(superseded by the store x engine matrix, plan 2026-12-21 §3.2: under the shipped all-sqlite default `store='sqlite'` the vec0 table is the store of record and the extra is NOT required — single-copy applies to the `store='lance'` cells)* the exact-scan adapter is retired (plan §10.3).

### The store x index matrix — what landed (2026-12-21)

Plan `2026-12-21-store-index-matrix.md` (branch `store-index-matrix-design` @ `33b7b3f`), segments M1–M5:

| Segment | Outcome |
|---|---|
| M1 | Config surface — `vector_index.store: sqlite\|lance` (default `sqlite`); the matrix validator replaces the L3 coupling rule |
| M2 | Cell E ships — the all-sqlite default completes with the `lancedb` extra completely absent (vec0 is the store of record) |
| M3 | Store switch both directions — `iter_vec0_vectors` reader + union fill: a switch never deletes a vector, no model call; dim mismatch refuses until re-embed |
| M4 | Cells C/D wired — Lance lexical reads the Lance side composed inside `SqliteVecIndex`; the replace fires on union-fill additions |
| M5 | This doc pass — matrix table + store-key docs |

Cells A–E ship; F/G/H are rejected at config load with typed errors
(plan §1.3). Switch rule (plan §3.4): copy-first + union fill, no model
call; width changes need `mem-core re-embed`.

## 4. The window table — why the embedding config matters

Phase 0's controlled experiment (FTS head-truncated to each model's own tokenizer
window, paired bootstraps, scorable-61):

| model (window / dim / size) | layers 1→2 lift | lift composition |
|---|---|---|
| all-MiniLM-L6-v2 (256 / 384 / 0.09 GB) | +13.9 recall | partial compensation; probable genuine residual (+6.8, unadjusted-sig) |
| snowflake-arctic-embed-m (512 / 768 / 0.43 GB) | +5.7 | ≈ all compensation |
| **mxbai-embed-large-v1 (512 / 1024 / 0.64 GB — current default)** | +7.7 recall | **≈ all truncation compensation** (FTS recovering tail text the 512-token window drops from 56% of chunks) |
| embeddinggemma-300m (2048 / 768 / 1.24 GB) | +12.6 recall | **near-pure complementarity** (residual +10.9, unadjusted-sig; largest model, best numbers, statistically tied with the rest at n=61) |

Design consequences:

1. **The window must be first-class config.** Truncation is not an edge case here — it is
   the dominant quality mechanism for short-window models. Config exposes `window_tokens`
   per model and Phase 1 ingests with an explicit policy: full-chunk embedding as now, and
   (configurable, default off) head+tail dual embedding or chunk sub-splitting at the window.
2. **Hybrid is load-bearing, not decorative.** With a 512-token window it carries
   compensation duty; with a long window it carries complementarity. Never make the
   lexical leg optional at write time.
3. **Nothing in this family survived family-wide multiplicity correction** — treat
   ordering below as preferences, not verdicts. The gemma-vs-mxbai choice awaits the
   held-out QA set (§7).

## 5. Embedding models are configuration

Phase-0 lesson: rankings across four candidates were indistinguishable at n=61, and
the mechanism answer (window) mattered more than the model choice. So:

- **One config object names the embedding model.** `{ model_id, dim, window_tokens,
  query_prefix, cache_dir }` — a named preset table shipped with the app plus a
  free-form entry. Switching models is reconfig + recompute (§6), never a code
  change. `EMBEDDING_DIM` is never a constant outside config: schema, provider,
  and store all take it from the config object at construction (the eval harness
  already works this way — `MemoryStore(path, dim=…)`,
  `SentenceTransformersProvider(dim=…)`;
  Phase 1 keeps the pattern and adds the dynaconf wiring).
- **The query prefix is part of the model config**, per-model — Phase 0 found the
  embedding engine applies none itself on a plain encode call (verified for
  fastembed 0.8.1 then and for sentence-transformers 6.1.0 now — the harness
  prepends prefixes itself) and prefix starvation cost arctic 44 points of
  recall (0.0515 → 0.4975 like-for-like). Prefixes ship in the preset table and are
  verified per preset by a smoke eval at first use.
- **Batching is mandatory.** Padding-to-longest-input makes unbatched corpus
  embeds explode: 58.8 GB RSS, OOM-killed (measured 2026-10-18 under the
  then-fastembed engine — the same shape applies to torch's batched attention).
  The provider embeds in fixed batches (32) regardless of model or engine.
- **Current default: mxbai-embed-large-v1** — recorded default, **provisional**. The
  pin decision (gemma vs mxbai, on cost dims 768/1.24 GB/2048-window vs 1024/0.64 GB/512-window)
  is deferred to the held-out QA set; either fits config-as-choice. Users may also
  point at anything the engine serves — the HuggingFace hub via sentence-transformers
  today; upgrades over time are the design's intent, not an exception.
- **Engine behind the port: sentence-transformers 6.1.0 (PyTorch), swapped in
  segment 0.19** (2026-10-20) for the Phase-0 fastembed/ONNX engine. The port
  made the swap an adapter change, never a rewrite. Measured on the real
  dataset (68 pairs, 229 chunks, k=3; `eval/RESULTS.md`, 2026-10-20 section):
  retrieval quality **bit-identical** to the ONNX engine — recall@3 layer1/2/3
  0.4681 / 0.5368 / 0.5294, MRR and per-ability breakdowns equal to the fourth
  decimal. Cost: ~2× embed latency (0.030 → 0.055 s/query) and the torch
  dependency weight (~2.5 GB venv vs onnxruntime's ~0.2 GB); the cut `Reranker`
  (§6) would run ~6× slower under torch (0.41 → 2.48 s/query) — the cut stands.
- **Model changes require re-embedding** the corpus; the store tracks
  `embedding_model_id` per batch (SQLite keeps the id; the stored vectors live
  in the Lance table — §3, "The LanceDB move") and the app offers a re-embed
  maintenance run.

## 6. Ports

```python
class EmbeddingProvider(Protocol):      # embed / embed_query / model_id / dim / window
    ...
class MemoryStore(Protocol):            # append / search_vectors / search_lexical /
    ...                                 # find_memory / upsert_room (compat) / project-scoped
class LexicalIndex(Protocol):           # FTS5 default; Lance native FTS opt-in
    ...
class VectorIndex(Protocol):            # sqlite-vec default (vec0 derived from Lance); Lance flat opt-in
    ...
class FusionPolicy(Protocol):           # RRF today; swappable, never reweighted silently
class QueryPreProcessor(Protocol):      # prefix application, per-model from config
class Reranker(Protocol):               # optional; absent by default (cut, Phase 0)
class SessionSource(Protocol):          # input adapters: pi transcripts today,
    ...                                 # exporter-format sessions; yields verbatim
                                        # {id, content + provenance} records
class Classifier(Protocol):             # topic taxonomy assignment (§11):
    ...                                 # provenance-derived default; optional
                                        # label-embedding / small-model adapters
class Exchange(Protocol):              # export/import/sync: file, git, S3 (§12)
    ...
```

Sources are adapters because input formats churn faster than the store does — the
pi exporter (`eval/export_transcripts.py`, plus the git-ignored converter in
`eval/data/tools/`) is the first one; anything that normalizes to the exporter
shape plugs into the same write path (§9).

Ports removed from v1 retrieval: `Router`, `RoomPlacement`, `SpreadPolicy`,
`PositionalBias`, `WalkState`. The concepts live in [archive/routing.md](archive/routing.md) as a
documented, measured, rejected branch — with the evidence attached.

## 7. What has NOT been measured — the frontier and its prerequisites

Before any supersession/validity design (or a spatial revisit) is written:

1. **Held-out QA set** on the 64 sessions without pairs — every current claim is
   full-set; no generalization test exists. This gates the model pin and unblocks
   honest "significant" language for the gemma/MiniLM residuals.
2. **Threshold-based abstention metric** — gold-based recall cannot score the
   abstention pairs (their recorded sources exist in the corpus but are judged
   non-answer-bearing; retrieving them is the wrong behavior and counts as hits).
3. **Stale-hit/miss breakdown of knowledge-update failures** (baseline recall
   0.5333, worst ability axis measured) — is the miss a retrieval miss or a
   stale-vs-current collision answer layer? Only then: validity windows,
   supersession links, the original "knowing what you no longer know" thesis.

These three are the actual Phase 1 backlog for memory quality. Phase 1 work that
does NOT require them: store/provider/fusion ports, config wiring, ingest path,
re-embed tooling.

## 8. Honest limits (record them once, here)

- n=61 scorable pairs; CI half-width ±9–12 points — effects below ~10 points are
  invisible; every "no gain" above is "no gain at this resolution."
- Single user, single project family, English code-prose corpora.
- Turn-based chunking decided on cost; its quality comparison was
  truncation-confounded (semantic chunks: median 4,322 tokens, 97.6% over 512).
- No LLM in the harness — answer quality never evaluated; recall is the proxy.
- The personal QA corpus stays local (git-ignored); the findings doc that drove
  these decisions is deliberately uncommitted.

## 9. The input pipeline (write path)

The write path is deliberately boring: verbatim text, deterministic chunking,
batched embedding, single idempotent append. **No LLM anywhere** (invariant 1) —
everything below is a pure function plus storage.

```mermaid
flowchart LR
    S["SessionSource adapter:<br>pi sessions / exporter JSON"]
    --> N["normalize:<br>filter trivial turns,<br>keep provenance"]
    --> C["turn-based chunker<br>(deterministic; median 596 cl100k tokens/chunk in the Phase-0 corpus)"]
    C --> T["topic assignment (§11):<br>provenance-derived default —<br>every memory always has a topic"]
    C --> W{"chunk longer than model window?<br>(window_tokens from config)"}
    W -- no --> E
    W -- yes --> WP["window policy (config)<br>default: full-chunk embed;<br>options: head+tail dual embed / sub-split<br>56% of the Phase-0 corpus exceeded 512 — see section 4"]
    WP --> E["EmbeddingProvider.embed<br>BATCHED 32 — mandatory<br>(unbatched corpus embed peaked 58.8 GB RSS)<br>documents embedded WITHOUT the query prefix"]
    T --> M
    E --> M["Memory record: verbatim content + embedding + topic/category<br>+ provenance (source_uri, span, observed_at)<br>+ validity (valid_from / valid_to)<br>+ content-derived idempotency_key"]
    M --> A["MemoryStore.append_memory<br>ON CONFLICT(idempotency_key) DO NOTHING<br>replay returns the existing id"]
    A --> DB[("SQLite file: canonical memories + metadata<br>derived Lance table: the stored vectors + content (both retrieval legs)")]
```

Write-path rules, all measured or enforced in Phase 0:

1. **Verbatim, always.** The chunker slices; it never rewrites. Content lands once,
   unmodified, in `memories` — SQLite stays the durable text record. The Lance
   table carries a derived `content` copy that feeds the FTS leg, and the fresh
   vector's single stored copy (single-copy embeddings: no blob in `memories`).
2. **Deterministic + idempotent.** Chunk boundaries and the content-derived
   `idempotency_key` make re-ingesting the same session a no-op returning the
   existing memory ids (measured: `ON CONFLICT DO NOTHING`). The pipeline can be
   re-run freely — cron, hooks, retries.
3. **Documents unprefixed; queries prefixed** (per-model, from config — prefix
   starvation cost arctic 44 recall points when wrong).
4. **Batching is mandatory** (unbatched gemma corpus embed peaked 58.8 GB RSS).
5. **The window policy is where section 4's mechanism lands.** Default preserves
   Phase-0 behavior (full-chunk embedding; FTS carrying compensation duty). The
   config options exist because we now know exactly what the window costs.
6. **Validity windows are written, not computed.** `valid_from` at ingest;
   `valid_to` open until supersession exists (frontier, section 7) — the write path
   does not judge content.
7. **Topic assignment is derivation, not judgment.** Every memory gets a topic from
   its provenance (source → config topic map); optional `Classifier` adapters only
   refine category/sub-category and never block an append (§11).

## 10. End-to-end user workflows

Three workflows cover Phase 1–2: ingest, recall, and the switch that "models are
configuration" implies.

### 10.1 Ingest — "remember this session" (hook or `mem-core ingest`)

```mermaid
sequenceDiagram
    actor U as User / agent session
    participant H as Hook / CLI ingest
    participant SRC as SessionSource
    participant ST as Storer
    participant EP as EmbeddingProvider
    participant DB as MemoryStore (SQLite + derived Lance table)
    U->>H: session ends (or manual run)
    H->>SRC: open transcript (pi / exporter JSON)
    SRC-->>H: normalized messages + provenance
    H->>ST: chunk(messages) — deterministic, turn-based
    ST->>ST: assign topic (provenance-derived, classifier optional)
    ST->>DB: idempotency check (content-derived keys)
    DB-->>ST: new chunks only (replays deduped)
    ST->>ST: window-policy check (config)
    ST->>EP: embed(new chunks, batched 32, no prefix)
    EP-->>ST: vectors (model from config, local, offline)
    ST->>DB: append_memory × N (verbatim + vector + provenance)
    DB-->>H: {ingested, deduped, chunk ids}
    H-->>U: one-line summary (silent on no-op)
```

### 10.2 Recall — "what did we decide last week?" (agent turn, MCP/hook)

```mermaid
sequenceDiagram
    actor U as User
    participant A as Agent
    participant R as recall tool (MCP server / hook)
    participant QP as QueryPreProcessor
    participant EP as EmbeddingProvider
    participant DB as MemoryStore
    participant F as FusionPolicy (RRF, k=61)
    U->>A: question in conversation
    A->>R: recall(question, k, project scope?)
    R->>QP: apply model's query prefix (config)
    QP->>EP: embed_query(prefixed question)
    par vector leg
        EP->>DB: search_vectors(query_vec, k)
        DB-->>F: vector hits (cosine ranks)
    and lexical leg
        R->>DB: search_lexical(question, k) — BM25 over full text
        DB-->>F: lexical hits (BM25 ranks)
    end
    F-->>R: fused top-k
    R-->>A: hits + ExplanationRecord (embedder id, both leg lists, fused order)
    A-->>U: answer (retrieval inspectable on request)
```

### 10.3 Embedding-model switch — "a better model shipped"

```mermaid
sequenceDiagram
    actor U as User
    participant CFG as Config (model_id, dim, window, prefix — one object)
    participant REC as re-embed maintenance run
    participant EP as EmbeddingProvider (new preset)
    participant DB as MemoryStore
    participant EV as smoke eval (per preset)
    U->>CFG: pick a preset (e.g. mxbai → newer model)
    U->>REC: run (or auto-offered on first use after the change)
    loop batches of 32 chunks
        REC->>DB: read verbatim contents (no re-chunk, no rewrite)
        REC->>EP: embed batch
        REC->>DB: write vectors into the Lance table at the new dim (embedding_model_id tracked)
    end
    REC->>EV: preset smoke eval (prefix wired? recall sane?)
    EV-->>U: smoke result + old-vs-new summary
    Note over U,DB: recall switches immediately after the run, rollback = config swap re-embed again
```

No migration framework is needed for the switch — verbatim content and provenance
are untouched; only the Lance table's vectors change (SQLite keeps the model id,
and a heal pass re-embeds rows already at the new model id). This workflow is the
direct product of section 5: upgrading over time is the design's intent, not an
exception.

## 11. Organization — the topic taxonomy (spools)

What Phase 0 cut was **routing** — steering queries into clusters. Grouping,
classification and browsing were never on trial, and v1 conflated the two ("rooms"
were both organization and routing units). This design separates them cleanly: organization
exists; retrieval ignores it unless the *user* says otherwise.

**The taxonomy.** Every `Memory` has a **topic** (required; product word: *spool* —
everything on one spool shares a topic), and an optional **category** and
**sub-category** from a config-defined taxonomy tree. Code names are plain:
`topics(topic_id, name, parent_category…)`; `memories` gains `topic_id`,
`category`, `subcategory` columns. The v1 `rooms` schema column stays for
migration compatibility; it no longer drives anything.

**Assignment — derivation first, classification optional, never LLM by default:**

1. **Derive (default, always on).** Topic comes from provenance: the
   `SessionSource` adapter plus the config's source→topic map. In the Phase-0
   corpus this is exact — the 9 projects *were* the natural topics. Fallback
   guarantee: a memory with no rule match gets its source's default topic. Every
   memory always has a topic because the floor is its source, not a classifier's
   confidence.
2. **Classify (optional adapters, measured before defaulting).** The `Classifier`
   port — nearest-label embedding (reuse the configured `EmbeddingProvider` and
   embed the label set once) or a small local SetFit-class model. No LLM. **Eval
   gate first:** Phase 0's centroid placement collapsed to 1 room (mxbai) or 52
   (MiniLM), so nearest-centroid-style assignment is an open question at personal
   corpus scale — the classifier must beat provenance-derivation on the
   project-labeled corpus (ground truth exists for free) before it defaults. Below
   the confidence threshold, the derived topic stands: classification refines, it
   never strands a memory.
3. **Re-classify (explicit maintenance).** Bulk relabeling — optionally LLM-assisted —
   is a user-triggered, recorded, reversible job, on the same precedent as the
   re-embed run (§10.3). The write path never needs it.

**How it interacts with retrieval.** Flat hybrid stays the only retrieval path —
auto-routing remains cut (four placement families, r-swept, both baselines,
§4.1). But **explicit scope is user intent**, and the mechanism is already
measured: `search_vectors`/`search_lexical` accept scope filters (the Phase-0
harness's room-scope plumbing becomes topic/scope filters). `recall(question,
topic=…, category=…)` narrows on demand; `ExplanationRecord` reports matched
topics regardless. The CLI/app facet views are the taxonomy browser and the
strand map — the spatial UI ideas (cluster map, walk replay) map here without the
spatial machinery.

**Strands** keep their v1 meaning minus the room boundary: typed links
(`near`/`caused`/`supersedes`) between any two memories, cross-project included
(what v1 called tunnels are just cross-scope strands). Supersession strands remain
frontier-gated (§7).

## 12. Export & sync — the `Exchange` port

Memories outlive machines and formats; the store must travel. One canonical
exchange format, one port, adapters where you keep things: **file, git, S3** —
and anything an adapter can write. *Never a live database file*: export is a
snapshot stream; import is a merge. Sync conflicts are designed out by
construction (below) rather than resolved by machinery.

**Format: `mem-core-export` (NDJSON — one record per line, sorted by content hash):**

```
{"format": "mem-core-export/1", "mem_core_version": "…", "exported_at": "…",
 "embedding": {"model_id": "…", "dim": 1024, "window": 512}, "counts": {"memories": N, "strands": M}}
{"type": "topic", "topic_id": "…", "name": "…", "category": "…", "subcategory": null}
{"type": "memory", "key": "<content-hash>", "content": "…", "provenance": {"source_uri": "…", "span": "…", "observed_at": "…"},
 "valid_from": "…", "valid_to": null, "topic": "…", "importance": 1.0}
{"type": "strand", "from": "<content-hash>", "to": "<content-hash>", "strand_type": "supersedes"}
```

- **Vectors excluded by default** — model-specific, heavy, and derivable; the
  header carries `{model_id, dim, window}` so an importer knows whether anything
  must be re-embedded. `--with-vectors` exists for same-model quick restores.
- **Sorted, line-based, content-hashed keys → stable git diffs**; gzip for S3.
- **Import is merge by content-derived idempotency key** (the measured
  `ON CONFLICT DO NOTHING` behavior) — re-importing, importing twice across
  machines, or git-merging two exports cannot duplicate a memory.
- **Model/dim mismatch at import triggers the existing re-embed machinery**
  (§10.3) — one workflow serves both model-switch and foreign-import.
- **Append-only records** (validity stays open until supersession exists — §7):
  no tombstones, no conflict resolution, no ordering hazards. When supersession
  arrives, its merge semantics ship with it.
- **Privacy is a stance:** export is explicit and local; git/S3 adapters carry the
  user's own credentials; an `age`-encrypted envelope adapter is the noted
  extension, not a promise.

**Adapters:** `file` (reference), `git` (file + commit/push to any remote —
GitHub, GitLab, self-hosted), `s3` (any S3-compatible endpoint; versioned objects +
`latest` pointer). All behind `Exchange`; all resolved from the one config
object per §6's capability rule.

## 13. Clusters — sharing memories over git (Stages O–J)

A *cluster* is a shared git repository: one Markdown file per memory, a
counts-only sync, and no LLM anywhere in the path. `mem-core sync <cluster>`
runs one cycle — pull, judge (off by default), push — and reports counts,
never content; two users can share memories in both directions. The
executable plan is §3 of the active plan (`docs/plan/ACTIVE.md`); this
section records what landed in segments 3.1–3.21 (Stages O, G, D and J),
plus the 14-commit review-fix wave at the branch tip. The §12 exchange format
stays what it was — a snapshot stream for one-shot export/import — while a
cluster is a live sync target built from the same record fields.

### 13.1 Layout — cluster, topic, category, sub-category, file (version 2)

`cluster.json` declares `{"format": "mem-core-cluster/1", "layout_version": 2}`;
an older layout version is refused at every read (manifest, header —
`ClusterLayoutVersionError`).

| Level | Source | Rule |
|---|---|---|
| cluster | git repo | one remote, one branch |
| topic | topic | slug of the topic id — the browsable unit of the tree |
| category | category | slug of the memory's category — present only when the memory carries one |
| sub-category | sub-category | slug of the memory's sub-category — present only when the memory carries one |
| file | the memory | `<memory_id>.md` — the file name is the id (64 lowercase hex) |

The path is derived from the header and nothing else
(`layout.memory_path(topic, category, subcategory, memory_id)`): the slug
of the topic, then the slug of the category when it is set, then the slug
of the sub-category when it is set, then `<memory_id>.md`. An unset level
is removed instead of adding a stand-in folder — the `general`,
`unsorted` and project (`wing`) levels of layout 1 are gone — and a value
whose slug comes out empty (punctuation only, or a Windows reserved name)
takes the fallback segment `memory` for that level only. So a memory may
sit at the topic level, the category level, the sub-category level or the
full depth; the depth is decided once, when the file is first written, by
whether the memory carries a category and a sub-category.

A memory's place is decided once, when it is first written to the cluster;
a memory already in the cluster is updated where it lies, so two members
who file the same memory under different categories never produce two
copies. **The file name is the memory id** — `<64 hex>.md`, the rule the
judgment and strand files already use; this is what lets a deleted path
name its memory without reading the old blob (§13.7). The opening-words
name of layout 1 is gone — the folders carry the readable part — and the
sync still recognises a memory file by its header, never by its name. A
slug collision (two values that slug alike, e.g. `C++` and `c`) shares one
folder and loses nothing, because every header keeps the distinct values.

**Fixed roots are recognised by shape, not by name:** `strands/`,
`occurrences/` and `judgments/` are told apart from topic folders by file
shape, so a topic may legitimately be called `strands` and its memory
files (recognised by header) coexist with the strand records
(`<64 hex>.json` directly under the root).

```text
team-otter/                                  ← remote: git@github.com:acme/team-otter-memory.git
├── cluster.json                             ← {"format": "mem-core-cluster/1", "layout_version": 2}; no embedding model
├── .gitattributes                           ← keeps git from changing line endings in memory files
├── sql/9b0d4e7f….md                        ← a memory at the topic level (no category, no sub-category)
├── sql/index/3f9a1c5d….md                  ← a memory at the category level (category, no sub-category)
├── sql/index/sqlite-vec/7c21e0ab….md       ← a memory at the full depth (category + sub-category)
├── sql/migrations/c1d2e3f4….md
├── strands/<strand_id>.json                 ← one file per strand whose endpoints are in the cluster (§13.9)
├── occurrences/alice/3f.jsonl               ← occurrence lines authored by alice, shard = memory_id[:2]
├── judgments/3f9a1c….json                   ← Stage J
```

Why one file per memory: a new memory is a new file, so two members adding
different memories never touch the same file. The only conflict left is two
members replacing the same memory file at once, which the conflict rule in
§13.3 resolves.

### 13.2 Records — Markdown files with a short header

- **One file per memory:** a short header between `---` lines, a blank line,
  the verbatim text exactly as stored, then one final newline. The header
  holds the memory's id, topic, category and sub-category, when it was
  observed, its source file name and its validity dates; a field with no
  value is left out.
- **YAML front matter, every value double-quoted** — the writer forces
  quoting and the reader (PyYAML) rejects any value that is not a quoted
  string.
- **The id is `sha256(text)` and files are machine-written.** A file whose
  text no longer matches its id was changed by hand or by an editor; the
  sync reports it and does not import it. The text is corrected in the
  author's local store and synced again, or saved there as a new memory.
- **A memory is capped at 64 KiB of text** (`MAX_TEXT_BYTES = 65_536`,
  `sync/codec.py:103`); an oversized or malformed file is skipped and
  counted, never imported.
- **`.gitattributes` marks memory files as off limits to line-ending
  conversion**, so git cannot alter them on any platform; `cluster.json`
  carries the format and layout version — and no embedding model.
- **No vectors.** Members run different embedding models, and one member
  changes model over time, so a vector in the repo would fit only some of
  them and would date quickly. Every member embeds the memories it pulls
  with its own model, once, in one batch. A record that carries an
  embedding is treated as invalid.
- **Occurrences are cluster-only and per observer:** each user exports their
  own store's occurrences into `occurrences/<observer>/`, shard = the first
  2 characters of the memory id; nobody re-exports what they pulled. The
  local `occurrences` table stays a record of what the local user saw.
  (Writing occurrence shards into the cluster is not wired yet — §13.10.)
- **Provenance is minimised:** `source_uri` defaults to its basename
  (`sync.source_paths: false`) — home-directory paths of other people do
  not belong in a shared repo; the observer handle defaults to the
  checkout's git `user.name`.
- **Nothing outside the namespace is touched:** a README or notes the team
  keeps in the same repo are left alone.

### 13.3 Sync cycle — pull, judge (off), push

One cycle (`run_cycle`, `sync/engine.py`), returning a report of counts —
ids and numbers only, never content:

1. **Pull** — fetch and fast-forward; read the paths that changed since the
   last synced commit (everything on a first sync). Every record is
   validated as untrusted input: the header id must be `sha256` of its
   text, the file must be within the 64 KiB cap and well-formed — a
   rejected path is skipped and reported, never imported. Valid records go
   through `exchange.import_` (the proven merge), then are embedded locally
   in one batch with the member's own model and indexed. Deletions are
   applied **before** any import: the transport diff runs with
   `--no-renames`, so a move is a `D` of the old path plus an `A` of the
   new one, and a `D` path whose file name is `<64 hex>.md` names its
   memory — the file name is the id (§13.1). Pull first collects the ids of
   every added and modified memory file in the batch; a `D` whose id is in
   that set is a move and is skipped, every other `D` runs `store.forget(id)`
   (a no-op for an unknown id, counted in the pull report), and any other
   `D` — a judgment, a strand record, a foreign-named file — is ignored.
   Changed `strands/` files are imported after the memories, with endpoint
   checks (§13.9). A diverged checkout no longer wedges the cycle: the
   engine takes the remote tree (fetch + `reset --hard`) and retries the
   pull once.
2. **Judge** — an opt-in seam, off by default (Stage J, §13.8). With no
   judge injected the step is a no-op; a judge that raises is logged
   (ids/counts only) and the cycle completes with the judge reported
   failed. A verdict is a link, never an edit (invariants 1 and 2).
3. **Push** — build the plan from the pending outbox rows, plus any memory
   of the cluster's projects that is missing from the cluster (which is all
   of them on a first sync), pass it through the export guard (§13.6),
   write the files, commit with the fixed message form
   `cluster: push {count} memories`, push, then acknowledge the outbox
   rows. Staging is by **exact path** (§13.4): `git add -A
   --pathspec-from-file` over the plan's own paths, plus the bootstrap
   root files and the `judgments/` root when it holds files — a foreign
   folder that happens to carry a topic's name is never staged. A
   `delete` outbox row removes the memory's indexed file and the strand
   files that name it, or is acknowledged without a write when the
   cluster never held the memory. The plan also writes one strand file
   per store strand whose two endpoints are in the index or in the plan
   (§13.9).
4. **Conflict rule** — if the push is rejected because someone pushed
   first: fetch, take the remote tree, **rebuild the plan against the
   post-reset tree** and re-apply it. Every local write is an idempotent
   upsert derived from the local store, so no cluster file needs a
   three-way merge and no merge driver is needed. Bounded retries
   (`MAX_REPLAY_RETRIES = 2`, `sync/push.py`); then stop and report.
5. **A sync that changes nothing makes no commit and no push.**

```mermaid
flowchart LR
    A["pull — fetch, fast-forward,<br>deletions, validate, import, embed + index"] --> B["judge — opt-in, off by default (Stage J)"]
    B --> C["push — write files, commit,<br>push, acknowledge"]
    C -- "rejected: someone pushed first" --> D["fetch, take the remote tree,<br>replay the plan (bounded retries)"]
    D --> C
    C -- "nothing changed" --> E["no commit, no push"]
```

Operational facts:

- **Checkout location:** `<platformdirs user_data_dir("mem-core")>/clusters/<cluster>`.
  The state file `<checkout>.sync.json` sits beside the checkout and is
  never committed.
- **Git identity is required for pushes:** commits carry the checkout's own
  git identity — no `-c` identity flags — so git fails until `user.name`
  and `user.email` are configured.
- **Per-command git timeout 120 s** (`_GIT_TIMEOUT_SECONDS = 120.0`,
  `sync/git_cluster.py:70`); a command past it is killed.
- **`--dry-run`** builds the push plan read-only, prints its counts and
  stops; it writes nothing.
- **`sync-status`** reads the state file through the core loader; a missing
  file is a first run; it prints ids and timestamps only.

### 13.4 Routing and staging

- Clusters live in the one settings object: `sync.clusters.<name>` names the
  `remote` (any git remote — SSH, HTTPS or a local path), the `branch`
  (default `main`) and the local `projects` pushed to it. The project is a
  header field on every memory record, not a folder level — layout v2 has
  no wing.
- **One cluster = one local scope:** pulled memories land in
  `local_project` (default: the cluster key), a scope that is not in the
  cluster's project list — so **pulls never propagate** back to the same
  cluster.
- Pulled topics are namespaced `<cluster>:<topic_id>`, so two clusters
  landing in one store never collide on a topic name.
- A project added to a cluster's list later is exported in full once: the
  push plan carries every memory of a mapped project that is missing from
  the cluster.
- **Staging is by exact path.** The push stages the paths its plan writes
  or removes — `git add -A --pathspec-from-file` — plus `cluster.json` and
  `.gitattributes` when the checkout holds them and the `judgments/` root
  when it holds files (the commit-message count excludes judgments). A
  foreign folder that happens to carry a topic's name is never staged,
  and a scoped re-check skips the commit when the staged namespace itself
  is unchanged (a tree dirtied only by foreign files makes no commit).
  This closes the layout-1 parked gap where a wing-root sweep could stage
  a foreign same-named directory.

### 13.5 Triggers

- **Manual:** `mem-core sync <cluster>`; `--dry-run` prints the plan counts
  and writes nothing.
- **Threshold and interval:** `mem-core sync <cluster> --loop [--interval 15m]
  [--threshold N]` runs cycles until interrupted — a cycle when the pending
  outbox count grows past the threshold (new arrivals, not the raw count —
  a held row that never drains cannot thrash every tick) or the interval
  elapses. Defaults:
  `--interval` 15m; `--threshold` the settings value
  `sync.outbox_threshold` = 200 (`config.py:219`). The threshold counts the
  **global** pending outbox rows, not per cluster. `--dry-run` with `--loop`
  is rejected (exit 1).
- The loop's own tunables — tick 5 s, backoff base 30 s, cap 600 s
  (`DEFAULT_TICK_SECONDS`, `DEFAULT_BACKOFF_SECONDS`,
  `DEFAULT_MAX_BACKOFF_SECONDS`; `sync/loop.py:81-91`) — are module
  constants; no settings field yet.
- **Cron and Task Scheduler:** any scheduler can run one cycle;
  mem-core installs no scheduler of its own. The README carries a crontab
  and a Task Scheduler entry.

### 13.6 Privacy stance

- **Opt-in by construction:** nothing syncs until the user runs a sync;
  mem-core installs no scheduler, daemon or background process (invariant
  3 — offline by default; the only network activity is the explicit
  sync's fetch/push).
- **No vectors in the cluster** — model-specific, heavy, and dating.
- **Minimised provenance** — `source_uri` basename by default; the observer
  handle is the checkout's git `user.name`.
- **Logs are ids and counts only, never content** — the cycle report and
  `sync-status` both follow this.
- **Untrusted-input validation on every pull** — header id = `sha256(text)`,
  64 KiB cap, quoted-string headers; rejected paths are skipped and
  counted.
- **Judge is opt-in and off by default**; verdicts are links, never edits
  (§13.8).
- **Export guard** — landed (segment 3.21): a pure text scan of the push
  plan against vendor-anchored credential patterns (AWS/GitHub/Slack/
  Google/Stripe/OpenAI keys, private-key blocks, JWTs, bearer tokens,
  `user:password@` URIs, and context-keyword secret assignments where the
  keyword may sit inside a longer identifier — `AWS_SECRET_ACCESS_KEY=`,
  `SECRET_KEY=`, `API_TOKEN=` all match). It scans the memory's verbatim
  content, the serialized record exactly as it leaves (minimised the same
  way the file layer writes it) and the derived file path; placeholders
  (documentation examples, templates, whole-token placeholder words) are
  excluded, and there is no naked-entropy scan. A held memory is reported
  by **id only** and held from the push — never deleted — and can be
  pushed deliberately via `mem-core sync --allow-holdbacks`.

### 13.7 Delete — deletion without tombstones (Stage D)

`RelationalStore.forget(memory_id)` owns the whole delete flow (unknown ids
are a silent no-op):

1. The outbox `"delete"` row is recorded **before anything is removed** —
   and a failing delete record propagates (fail-closed): the delete row IS
   the forget intent, so the memory is never gone locally while its cluster
   file lingers; it survives to be forgotten again once the outbox is
   healthy.
2. The injected vector adapter's `remove(memory_id)` runs next (port method
   on all three adapters).
3. One transaction: strands first, then the memory row, cascaded
   occurrences; the FTS5 trigger removes the lexical entry.

Propagation carries no tombstone (owner ruling 2026-12-22, plan addendum):
deletion is final, the cluster holds nothing about a deleted memory, and
git history is the record of what was deleted and when.

- **Pull treats a deleted memory file as the delete order.** The transport
  diff runs with `--no-renames`, so a move is a `D` of the old path plus an
  `A` of the new one and a deletion is always a bare `D`. A `D` path whose
  file name is `<64 hex>.md` names its memory — the file name is the id
  (§13.1) — so a bare deletion in git can name the memory without reading
  the old blob. Pull collects the ids of the batch's added and modified
  memory files first; a `D` whose id is in that set is a move and is
  skipped. After the fetch, a `D` whose id the checkout still indexes
  (the same header-recognising scan the push uses) is skipped too — a
  hand-removed duplicate copy of a memory whose own file is unchanged
  cannot forge a forget: the memory is deleted only when it is absent
  from the cluster, not merely from the batch. Every other `D` calls
  `store.forget(id)`, which removes the
  memory's strands and occurrences as today (a no-op for an unknown id,
  counted in the pull report's `forgotten`). Any other `D` — a judgment, a
  strand record, a foreign-named file — is ignored.
- **Push turns a `delete` row into a removed file** — plus the strand
  files that name the memory — when the index holds it; otherwise the row
  is acknowledged without a write. No tombstone is written, no
  timestamps are compared, and no upsert is dropped at HEAD. A `delete`
  row beside a memory the store still holds is an interrupted forget
  (the row was recorded, then the vector `remove` raised or a crash
  struck): the push cycle calls `store.forget` on the still-stored copy
  before anything is applied, so the next backfill cannot export the
  memory again.
- **Every cycle pulls before it pushes**, so a deletion reaches every
  member at its next pull — including the author's: a hand `git rm` on the
  remote deletes everywhere at the next pull, which tombstones never
  covered. A file added back — `git revert` of the deletion commit —
  imports again on every member.
- **Residual risk:** whatever is absent from the cluster at the end of a
  pull is deleted from the member's store — a hand `git rm`, a force-push
  or a branch rollback removes memories everywhere at the next pull, and
  git history is the only undo. A member that loses its sync state (or
  re-clones while keeping its store) reads a first pull as all-added and
  learns nothing about deletions, so local copies of memories deleted
  before the reset survive on that machine: a pulled copy sits in
  `local_project`, outside the push set, so it never leaves the machine,
  while a copy the member authored under a push-set project is exported
  again by the backfill at its next push, and the deleted memory then
  returns to the cluster for every member. Git history is the undo in
  both cases. A transcript that
  still holds the text resurrects the memory on re-ingest — true under
  tombstones too.

### 13.8 Judge — bounded duplicate detection (Stage J, opt-in)

The judge is the only LLM anywhere in the system, and it is opt-in
(`sync.judge.enabled: false` by default — invariant 3). One pass judges
pending upsert rows, capped at `MAX_JUDGE_ROWS_PER_PASS = 20` — rows past
the cap defer to the next pass for free, because judging never acks the
outbox row (the push pass does).

- **Candidates** come from the vector index within the cluster's
  projects: top `MAX_CANDIDATES = 5` neighbours above `COSINE_FLOOR = 0.80`,
  searched per project and merged by id, deterministic order.
  `local_project` is excluded (it would cross clusters).
- **Adapter** (`judge/openai_judge.py`): any OpenAI-compatible endpoint from
  the preset table; one request per memory, prompt texts capped, memory and
  candidate text inside explicit delimiters with delimiter and
  `CANDIDATE id=` literals neutralised (invariant 7 — a forged delimiter can
  never close a slot), no retries, unparseable verdicts discarded;
  `EngineRequestError` carries the HTTP status only, never the endpoint
  body (which can echo the prompt).
- **Verdicts** are a fixed schema — `same`/`related`/`distinct` plus a
  confidence in [0, 1] — and only ever link: `judgments/<memory_id>.json`
  is written byte-deterministically into the checkout (its existence is
  the judged-once marker, reused not re-judged; a corrupt file reads as
  absent and is replaced), and a `same` verdict optionally adds a `near`
  strand (off by default). No memory text is changed, merged or dropped.
  The records are cluster-shared: the push engine stages and commits the
  `judgments/` root whenever the checkout holds files (the commit-message
  count excludes them — judgments are not plan changes), a pull leaves the
  files in the checkout untouched (they are not memory files), and every
  member's pass reads them through `read_judgment` — so judged-once holds
  across members: a pair judged by one member is never re-judged by
  another.
- **Calibration** (gate J, segment 3.20): 48-pair fixture — glm-5.3-flash
  P1.00/R0.96 PASS, gpt-oss:20b FAIL, gemma4:31b P1.00/R0.92 PASS at
  $0.0019 per run; the recommended preset is `gemma4-31b` (cheapest
  passing cloud candidate), enabled stays false. The pin is a
  recommendation, not a rule.

### 13.9 Topics and strands

- **A topic is its id — no topic record is written to the cluster.** A
  topic is the `topic` field of every memory file under its folder, and
  the slug of that id is the folder name (§13.1). No code path ever wrote
  a topic name that differs from its id (`taxonomy.ensure_topic` stores
  the id as the name), and nothing reads a topic's category or
  sub-category outside the snapshot export — so the per-topic JSON file
  of the earlier design is gone. Pull synthesizes the namespaced topic
  row (`name` = the namespaced id, satisfying the `memories.topic_id`
  foreign key) before the memories import, as before.
- **Category and sub-category belong to each memory, not to the topic:**
  one topic folder holds memories at several depths, and each level
  arrives through that memory's header (§13.2), landing in the `memories`
  columns the store already has.
- **A topic's display name other than its id is not supported** (as
  before). Renaming a topic folder by hand on the remote renames no one's
  topic: the next new memory of that topic is written under the folder
  its id spells, and the two coexist.
- **Strands are cluster-shared.** The push plan writes one file per store
  strand whose two endpoints are in the index or in the plan —
  `strands/<strand_id>.json`, the strand id derived from the endpoint ids
  and link type, encoded through the judgment record's codec pattern —
  plus a backfill; a `delete` row also removes the strand files that name
  the deleted memory (§13.7). Pull reads changed `strands/` paths after
  the memories import: a record whose `strand_id` is not the one its
  endpoints and link type derive (`codec.strand_id_for`, the same rule
  the push names the file by) or that differs from its file name is
  skipped as malformed, a strand whose endpoint memory is missing is
  skipped and counted (logged by path), and the row lands through
  `store.add_strand` — idempotent, so a re-pull
  is a no-op.
- **Fixed roots are recognised by shape** (§13.1): a topic may be called
  `strands`; its memory files and the strand records share the folder
  and are told apart by file shape.

### 13.10 Parked and not yet

Known gaps and later stages, recorded so nothing is silently assumed:

1. **Occurrence shards are not written yet.** Occurrences are cluster-only
   per observer (§13.2); push does not yet write
   `occurrences/<observer>/*.jsonl`.
2. **`*.jsonl -text` in `.gitattributes` — recorded at 3.12 (work-status
   3.7): the attribute line is written at bootstrap only.
3. **Codec U+FFFE gap.** Codec does not round-trip memory text containing
   U+FFFE (a Unicode noncharacter): PyYAML rejects the emitted document
   with ClusterFormatError (unacceptable character #xfffe). Found by the
   hypothesis round-trip test (a stale .hypothesis example database replays
   the case; with a fresh Hypothesis storage the test passes, and the same
   code passes on the landed base). Underlying codec gap is real but out of
   scope so far; the fix belongs in codec.py (escape/reject noncharacters
   on encode) or in the test text strategy (exclude U+FFFE). Parked
   2026-12-18 (3.10/3.11 reviews).
4. **Git-identity requirement for pushes — commits run without `-c`
   identity flags; git fails without `user.name`/`user.email` configured
   (§13.3 documents this).
5. **State file** `<checkout>.sync.json` beside the checkout, never
   committed (`sync/state.py`) — documented in §13.3.
6. **Loop tunables are module constants** (tick 5 s / backoff 30 s /
   cap 600 s, `sync/loop.py`) — no settings field yet.
7. **The loop threshold counts the global pending outbox rows**, not
   per-cluster — documented as-is. The trigger fires on **new arrivals**
   (the count above the threshold grew since the last wake), so a held
   row that never drains cannot thrash a cycle every tick.

Previously parked here and now **landed**: the judge's CLI wiring and the
bootstrap caller on first push (outcome-audit A/B, §16 — `run_push` calls
`ClusterFiles.bootstrap()` before the plan build, so a first push into an
empty cluster commits `cluster.json` + `.gitattributes`), and the
slug/foreign-dir sweep collision edge (item 5 of the layout-1 list): staging
is by exact path (§13.4), so a foreign folder that carries a topic's name
is never staged.

## 14. Model stack

- **Local embedding (default):** HuggingFace models in-process via the
  `sentence_transformers` engine — pinned default preset `mxbai`
  (`mixedbread-ai/mxbai-embed-large-v1`, dim 1024, window 512). Shipped
  presets also include minilm, arctic, gemma (`embeddinggemma-300m`) and
  the OpenAI-engine presets `lemonade-embed` (`Qwen3-Embedding-0.6B-GGUF`)
  and `embeddinggemma-2` (GGUF Q4_K_XL), both served by Lemonade at
  `http://127.0.0.1:13305`.
- **Cloud models (opt-in):** any OpenAI-compatible endpoint through the
  `openai` engine key; the judge preset table uses the same pattern, and
  dynaconf `@format {env[...]}` templates resolve endpoint/key from the
  environment (a template on an unset variable raises at load time —
  templates belong in the user settings file, never the package file).
- **Pin conventions:** models are **configuration, not pins** — id, dim,
  window and query prefix are settings keys, `EMBEDDING_DIM` is never a
  constant outside config, and a model switch is reconfig plus a re-embed
  run. GGUF-quantized embeddings are **not** bit-identical to the fp32
  sentence-transformers embed — switching presets requires a full re-embed.
  The judge pin `gemma4-31b` is a recommended default recorded with its
  gate evidence (§13.8), not a hard requirement.
- **Eval judges:** `eval/judge.py` uses a frozen prompt with a
  deterministic offline FakeJudge; the opt-in LLM judge in the harness was
  pinned glm-5.3.

## 15. Operational notes

- **State file:** `<checkout>.sync.json` beside each cluster checkout (last
  synced commit, last run, exported-in-full projects) — never committed;
  missing = first run; corrupt fields fall back individually; atomic
  writes. `last_synced_commit` is the pull checkpoint (incremental diffs);
  "exported in full" is the push backfill checkpoint.
- **Outbox durability:** every record commits before returning; rows survive
  a killed process; a held (guarded) memory's row stays pending until
  pushed or overridden via `--allow-holdbacks`.
- **CLI exit codes:** 0 success; 1 typed/translated errors (including
  `--dry-run` combined with `--loop`); 2 for a push rejected after bounded
  replays, a failed judge pass, or quarantined cluster files (`sync`), and
  for the export/import stubs.
- **Logs policy:** ids, counts, paths and timestamps only — never memory
  content at any level. Cycle reports and `sync-status` are counts/ids
  only; the guard reports pattern names only; git errors carry a
  redacted stderr tail; judge HTTP errors carry the status code only.
  `mem-core sync` configures WARNING logging so failed cluster rounds are
  visible by default.
- **Gate history:** every segment landed through the scout→worker→reviewer
  protocol with a reviewer PASS gate; Phase 3 = 21 segments (3.1–3.21,
  Stages O/G/D/J) closed 2026-12-19, followed by a 14-commit review-fix
  wave at the branch tip. Full record: `docs/plan/work-status.md`;
  evidence: `eval/RESULTS.md`.
- **Tests:** ~1,200 core tests plus the local-only eval harness,
  coverage ≥80% enforced via `--cov-fail-under` (per-leg floors in CI);
  vec0 ≡ Lance flat rank equivalence is a standing battery; CI runs
  Linux (ubuntu-only since 2026-12-18) with the default and LanceDB
  extras separately.

## 16. Parked items (system-wide)

Cluster-level gaps are §13.10; broader parked items (also in
`docs/PARKED.md` and `docs/plan/work-status.md`):

1. **CLI export/import are stubs** (exit 2) — core `ExchangeFile` landed,
   wiring parked (segment 1.29).
2. **`Classifier` port has no adapter** — topic assignment is
   provenance-derivation only, by design until a classifier beats it on
   the project-labeled corpus (§11's eval gate).
3. **Reranker cut** (Phase 0) — port and adapter exist, nothing uses them
   by default.
4. **Temporal frontier** (§7) — validity windows are written, never
   computed; supersession/validity design stays gated on the held-out QA
   set, the abstention metric and the stale-hit breakdown.
5. **`app/` + `ui/` (Tauri) and remote access (Phase 5)** — planned, no code.
6. **Rust port** — deferred by plan; the ports in `ports.py` are the
   translation contract.

**Landed (outcome-audit fixes):** the outcome audit closed the gaps
this section previously listed as in flight — judge construction from
settings in the CLI (`build_judge_pass` wired into both the one-shot and
loop `sync` paths; while disabled no judge object is built and the judge
package is not even imported), a bootstrap caller on first push (`run_push`
calls `ClusterFiles.bootstrap()`; a first push into an empty cluster commits
`cluster.json` + `.gitattributes`; staging sweeps the root files on
existence), judgment staging on push with cross-member judged-once reuse
(§13.8), and the tracker clean-up (outcome-audit A `fb91e61` / B
`5664836`, merged at the branch tip).
