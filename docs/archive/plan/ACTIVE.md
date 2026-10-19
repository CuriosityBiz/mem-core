# Phase 0 → Phase 1 implementation plan

**Date:** 2026-10-10 · **ACTIVE plan** · Companion roadmap: [PLAN.md](../../../PLAN.md) · Decisions record: [open-questions.md](../open-questions.md)

**Scope.** Phase 0 (eval harness + retrieval layers) and Phase 1 (`tantu_core` MVP). Phase 2+ gets its own dated plan file when due; nothing here reaches CLI/MCP/Tauri.

**Worker context budget.** `segment-worker` and `segment-scout` run on Qwen3.6-27B with a **128k token window**. Segment sizing already caps work at ≤2 substantive files per segment (AGENT.md); additionally: keep files lean (<400 lines target; split a module before 600), the scout report must stay a compressed map (it is the worker's whole world), and no segment may require reading more than the grounding blocks it names. If a segment feels bigger than this budget, the segment is mis-scoped — re-split it, don't stretch the worker.

**Preconditions.**
- Real-dataset experiments (0.16–0.18, layer keep/cut evaluations) require the user's exported conversation history (git-ignored). Until then every segment gates on deterministic synthetic fixtures.
- Phase 1 segment gates marked *depends: Phase 0* are finalized when the corresponding Phase 0 outcome lands (embedding model → `EMBEDDING_DIM`; vector backend → adapter choice; layer keep/cut → which Scribe/Walker pieces exist at all).

**Protocol constraints (apply to every layer segment).** MemDelta: one embedding model pinned per layer run, stratify by answer-model family, write-path cost per variant. Hygiene: frozen judge prompt, verified gold answers, multi-run variance, full-context baseline. Failure attribution: EvalMem split + MemTrace taxonomy. Decision gate: a layer survives only if it beats the previous layer on held-out questions — recorded in `eval/RESULTS.md`. That keep/cut evaluation is a real-dataset experiment, not a per-segment Verify gate; segments below prove *correctness on fixtures*.

**Code guidelines (AGENT.md conventions, enforced here):** Python 3.14+ (floor validated 2026-10-10 — onnxruntime has no cp315 wheels, so fastembed/sentence-transformers cannot install on 3.15 yet; bump when they land); coverage ≥80% (`--cov-fail-under` wired in 0.1, part of every Verify gate); imports at the top, lazy only for optional/heavy engines; one class per file, ports module holds interfaces, adapters per-implementation, no circular imports; asyncio-first (`async def` ports, sync engines via `asyncio.to_thread`); dual-purpose package — embeddable library + standalone MCP server (fastmcp); dynaconf YAML settings carrying all tunables, model ids/dimensions and the model-cache dir (models download once, never re-downloaded).

## Phase 0 segments

### 0.1 Project scaffold
**Files:** `pyproject.toml` (+ empty `eval/__init__.py`, `src/tantu_core/__init__.py` — minor).
**Verify:** `uv sync` clean; `requires-python >= 3.14`; `ruff check .` passes; `mypy` passes on the empty packages; `pytest` collects zero tests without error; pytest config wires `--cov --cov-fail-under=80`; `.gitignore` covers `eval/data/` and model caches.
**Notes:** deps and exact versions from [stack.md](../../stack.md) §0/§1 only (fastembed, sqlite-vec, tiktoken, dynaconf, pytest, pytest-cov, hypothesis, ruff, mypy; typer only when 1.1 needs it).

### 0.2 Dataset contract
**Files:** `eval/export_transcripts.py` (Claude Code JSONL history → normalized, git-ignored transcript files), `eval/qa_pairs.py` (QA-pair schema `{question, gold_answer, source_chunk_ids, ability_tag, answer_model_family}` + loader/validator).
**Verify:** export produces a normalized file from a fixture JSONL; validator accepts a well-formed pair and rejects each malformed variant (missing field, empty `source_chunk_ids`, unknown ability tag); `pytest` green.

### 0.3 Chunking — turn-based default
**Files:** `eval/chunking.py`.
**Verify:** one chunk = one exchange (user message + its assistant reply/replies); oversized exchanges split at the tiktoken cap; per-message spans recorded; property tests: chunk token counts ≤ cap; verbatim content reconstructable from chunks (byte-equal); deterministic (same input → same chunks).
**Notes:** decision record open-questions.md §1.

### 0.4 Shared store
**Files:** `eval/store.py`.
**Verify:** sqlite-vec KNN with `WHERE room_id` returns (not errors); FTS5 `MATCH` returns; exact-scan fallback gives identical results to vec0 on the same data; `PRAGMA journal_mode` = `wal`; duplicate upsert is idempotent; scope property test — room-scoped search never returns another room's memory.
**Notes:** minimal Phase-0 schema (memories + rooms only — strands/tunnels join at layers 6/7). FTS5 contentless, external content = memories (open-questions.md §5).

### 0.5 Metrics
**Files:** `eval/metrics.py`.
**Verify:** hand-computed fixture numbers match exactly for recall@k (k configurable, default strict), MRR, tokens loaded, latency; write-path cost accrues per variant; `pytest` green.
**Notes:** metric definitions from PLAN.md Phase 0; no invented definitions.

### 0.6 Embeddings + Layer 1 (baseline A)
**Files:** `eval/embeddings.py` (FastEmbedProvider wrapper + deterministic FakeEmbedder for tests), `eval/layer1.py` (verbatim chunks + vector search).
**Verify:** FakeEmbedder is deterministic across runs; layer 1 end-to-end on fixtures: store → embed → search → ranked hits; recall@k computed on a hand-checkable fixture set.

### 0.7 Harness runner
**Files:** `eval/run_eval.py`.
**Verify:** end-to-end on fixtures: loads QA pairs, runs a named variant, writes `eval/RESULTS.md` rows with every metric column; `--model` flag selects the embedding provider; exit code reflects gate comparison when two variants are named.
**Notes:** RESULTS.md is append-only with per-run metadata (model id, variant, dataset tag, run date).

### 0.8 Layer 2 — hybrid + rank fusion (baseline B)
**Files:** `eval/layer2.py`.
**Verify:** RRF fusion math unit-tested against hand-computed ranks; on fixtures, hybrid ≥ vector-only when lexical is informative and never silently drops vector hits; runner comparison row written.

### 0.9 Layer 3 — cross-encoder rerank (baseline C)
**Files:** `eval/layer3.py`.
**Verify:** rerank reorders only within the candidate set (never injects unseen ids); deterministic given the same model; fake reranker for tests; runner row written.

### 0.10 Layer 4 — room routing
**Files:** `eval/layer4.py`.
**Verify:** placement is deterministic: same write order → same room assignments; FIT/NEW gates use config knobs (`room_fit_threshold`, `new_room_min_distance`) read from the config object, not literals; routing-stage latency split out in the runner row.
**Notes:** the gate that decides whether rooms exist at all — keep/cut happens on the real dataset (layer 4 must beat baseline C), not in this segment.

### 0.11 Layer 5 — positional bias
**Files:** `eval/layer5.py`.
**Verify:** bias contributions recorded per hit (boosts visible, sum-checkable); decay/recency monotonicity property tests; no bias on an empty context.

### 0.12 Layer 6 — strand spreading
**Files:** `eval/layer6.py`.
**Verify:** spreading activation never introduces a memory outside the requested scope (property test); spread contributions recorded; deterministic.

### 0.13 Layer 7 — trajectory prior
**Files:** `eval/layer7.py`.
**Verify:** transition probabilities sum to 1 per room (or are undefined on cold rooms — explicit); walk with empty trajectory equals layer 6 behaviour; deterministic.

### 0.14 Layer 8 — decision-model routing (conditional)
**Files:** `eval/layer8.py`.
**Verify:** composite escalation respects `max_options` centroid pre-filter (routing.md §9.4); never more than `max_options` rooms reach the model; deterministic; explanation row names the strategy.
**Notes:** build only if layers 4/7 survive their real-dataset gates; runs atop the best of 4/7; cut if composite never escalates (PLAN.md Phase 0 layer 8).

### 0.15 Vector gate-2 benchmark
**Files:** `eval/bench_vector.py`.
**Verify:** exact scan vs sqlite-vec at fixture room sizes (and real sizes when the dataset exists): recall@k, per-room scan latency; thresholds named *before* the first run and recorded in RESULTS.md; FTS5 side pinned.
**Notes:** gates from [vector-backend-comparison.md](../vector-backend-comparison.md) §7.1–7.2 — this segment produces the numbers, the gate decision is the user's on real data.

### 0.16 Embedding model comparison *(needs real dataset)*
**Files:** touches `eval/run_eval.py` only (model flags / shortlist registry).
**Verify:** all three shortlist models (stack.md §3) run the leading variants end-to-end; RESULTS.md gains the comparison section stratified per MemDelta; one model is pinned as the Phase-0 layer-run default.

### 0.17 Chunking A/B *(needs real dataset)*
**Files:** `eval/chunking_semantic.py` (semantic splitter for transcript/doc variants).
**Verify:** A/B run (turn-based vs semantic) on the same QA set with the same embedding model; recall@k + write-path cost recorded per variant.
**Notes:** open-questions.md §1 — confirms or overturns the turn-based default.

### 0.18 External validation *(stretch, needs real dataset)*
**Files:** `eval/adapter_longmemeval.py`.
**Verify:** LongMemEval-S (and/or LoCoMo) ingests and runs the leading variants; results land in RESULTS.md alongside own-dataset numbers.

## Phase 1 segments (draft — finalize gates after Phase 0)

### 1.1 `tantu_core` + `tantu_cli` skeleton
**Files:** `src/tantu_cli/__init__.py` (typer app + console script wiring), `pyproject.toml` (edit: `tantu` script, `tantu-mem` distribution name).
**Verify:** `uv run tantu --help` works; CI runs on Linux/macOS/Windows from day one.

### 1.2 Ports
**Files:** `src/tantu_core/ports.py`.
**Verify:** every Protocol from design.md §4 typed and `mypy --strict` clean; signatures match design.md field-for-field (reviewer checks against the doc); all port methods are `async def` (design.md §4 intro).

### 1.3 Config object
**Files:** `src/tantu_core/config.py` (+ `settings.yaml` default).
**Verify:** all tunables from routing.md §5 + AGENT.md documented with defaults and calibrate-me notes; no tunable is a literal anywhere else (grep-proof); dynaconf loads YAML + env merge; embedding model ids, dimensions and the model-cache directory are settings keys; models download once into the configured cache and are never re-downloaded (invariant 3).

### 1.4 Migration-1 + RelationalStore
**Files:** `src/tantu_core/storage/migrations/001_initial_schema.sql`, `src/tantu_core/store.py`.
**Verify:** the draft gate in open-questions.md §5 — `.schema` shows all 8 tables; vec0 KNN with `WHERE` returns; FTS5 `MATCH` returns; duplicate insert hits UNIQUE `idempotency_key`; `journal_mode` = `wal`; FKs enforced; scope property test passes; `EMBEDDING_DIM` constant wired from config (*depends: Phase 0 model pick*).

### 1.5 EmbeddingProvider adapters
**Files:** `src/tantu_core/adapters/fastembed_provider.py`, `src/tantu_core/adapters/fake_provider.py`.
**Verify:** model_id() and dim() reported per port contract; deterministic fake for tests; first-run download cached (invariant 3).

### 1.6 VectorIndex adapters
**Files:** `src/tantu_core/adapters/sqlite_vec_index.py`, `src/tantu_core/adapters/exact_scan_index.py`.
**Verify:** both adapters pass the same adapter test suite (Scope pushdown, kNN correctness); exact scan permanently tested (stack.md §1). *Depends: Phase 0 gate-2 decision.*

### 1.7 LexicalIndex adapter
**Files:** `src/tantu_core/adapters/fts5_index.py`.
**Verify:** contentless FTS5 against the store's memories; MATCH/quote escaping tests; adapter suite shared with 1.6.

### 1.8 Scribe
**Files:** `src/tantu_core/scribe.py`.
**Verify:** route → FIT/NEW → place → link → centroid update on fixtures; idempotent replay returns the existing id; no LLM anywhere in the path (reviewer greps for it); short transaction verified.

### 1.9 Router + explanation records
**Files:** `src/tantu_core/router.py`, `src/tantu_core/explanation.py`.
**Verify:** centroid router deterministic + order-invariant (routing.md §2 property tests); every recall returns an ExplanationRecord with router_id, scores, boosts.

### 1.10 Walker + ScoringPolicy
**Files:** `src/tantu_core/walker.py`, `src/tantu_core/scoring.py`.
**Verify:** bias/spread_weights only (design.md §4.7); deterministic; explanation record flows; *only the pieces that survived Phase 0* — *depends: Phase 0 keep/cut*.

## Out of scope for this plan

Phase 2 (CLI/hooks/MCP), Phase 3 (Tauri), Phase 4 (decision layer), Phase 5 (aspirational) — each gets its own dated plan file when its predecessor's gates close. Consolidation pass (rooms merge/split offline job, open-questions.md §2) is Phase 1+ follow-up work, planned after a populated store exists.