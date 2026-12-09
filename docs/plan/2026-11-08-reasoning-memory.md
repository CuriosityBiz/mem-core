# Phase 2 proposal — Reasoning / time / context-aware memory

**Date:** 2026-11-08 · **ACTIVE plan** (adopted 2026-11-08; supersedes the Phase 1 plan as ACTIVE — Phase 1's open segment 1.28 is carried here as segment 2.0). Addresses [issue #3](https://github.com/nkanish2002/tantu/issues/3) (Design Questions). Companion: [design.md](../design.md) (v0.1 hybrid baseline), [PLAN.md](../../PLAN.md), Phase 1 plan ([2026-10-20-phase1.md](2026-10-20-phase1.md)).

**Status:** APPROVED by maintainer — this is the ACTIVE plan; `docs/plan/ACTIVE.md` points here. Run segments as `/seg 2.0` … `/seg 2.13`, or `/seg-run 2` for the whole list in order. The Phase 1 plan remains at [2026-10-20-phase1.md](2026-10-20-phase1.md) as a historical record.

---

## 1. The claim we are testing

Issue #3 argues that the current system — verbatim chunks + hybrid retrieval + typed strands — is a *retrieval database*, not a memory: it does not track when a claim was true, what a conclusion depends on, or whether stored text is observation, speculation or derived output. The proposal below adds three properties, each gated on measurement:

1. **Time-aware**: recall can answer "what was true at time T" and "what did we know at time T", and ingestion never asserts event-time truth.
2. **Dependency-aware**: a retracted or superseded premise flags the conclusions that depended on it for review (never auto-deletes them).
3. **Epistemically aware**: every stored statement carries a claim status separate from retrieval relevance, so speculation and generated answers never retrieve with the authority of observations.

**The discipline from Phase 0 carries over unchanged:** every layer ships only if it beats the hybrid baseline on named eval slices, with thresholds and gates declared before the first run. Phase 0 cut routing, bias and spreading for zero measured gain; this phase must not become a second spatial-features graveyard. The difference from Phase 0's cut features: the layers below have published, reproduced evidence (§3) that *some* version of them helps — our job is to find the minimal version that helps *us*.

## 2. Scope fences

**In scope:** schema extensions (columns + one new table), `as_of` recall, a strand vocabulary extension, a revalidation traversal, an offline extraction pass, LongMemEval-derived eval slices, explanation records extended with temporal/dependency output.

**Out of scope (explicitly):** no graph database (embedded graph DBs remain measured dead ends — see PLAN.md Phase 1); no SAT solver, kernel contraction, or any formal belief-revision machinery (§3.4 — reviewers of the strongest such paper could not attribute gains to it over plain support tracking); no LLM on the write path (the loom stays deterministic); no auto-invalidation of dependents (flag, don't delete); skills (Phase 3 of this roadmap, only after the layers below prove out).

## 3. Research summary (feasibility, with sources)

### 3.1 Bi-temporal time: proven, cheap, plain SQL

**Zep / Graphiti** ([arXiv 2501.13956](https://arxiv.org/abs/2501.13956)) is the deployed reference. Every fact edge carries four timestamps on two independent timelines: `t_valid` / `t_invalid` (event time — when the fact was true in the world) and `t'_created` / `t'_expired` (transaction time — when the system knew it). Ingestion never sets event-time truth from the write clock; relative dates ("two weeks ago") resolve against the episode's reference timestamp at extraction time. Contradiction handling is **invalidation, not deletion**: a superseding fact sets the old edge's `t_invalid := new edge's t_valid` and expires it on the transaction timeline. Nothing is ever removed, so both "what was true in March" and "what did we know in March" are single WHERE-clause predicates over the version chain.

- **No graph DB is required.** The same bi-temporal model implemented in SQLite over 100k edges runs `as_of` scans in ~0.09 ms (bi-temporal walkthrough, [aviavni.github.io](https://aviavni.github.io/database-learning-path/topics/38-graphrag-agent-memory/reading-zep-graphiti.html) companion experiment). SQLite lacks SQL:2011 `FOR SYSTEM_TIME` syntax, but the half-open-interval predicate pattern (`valid_from <= t AND (valid_to IS NULL OR t < valid_to)`) is the standard fallback and is what we will implement.
- **Measured payoff:** on LongMemEval (gpt-4o), Zep's temporal graph lifted accuracy 60.2% → 71.2% overall vs full-context, with temporal reasoning +38.4% per-category, while shrinking the prompt from ~115k to ~1.6k tokens ([§4.3, Tables 2–3](https://arxiv.org/abs/2501.13956)).
- **Where tantu already is:** `Memory` carries `valid_from`, `valid_to`, `observed_at`, `created_at` — the four-timestamp shape is structurally present. Two gaps: `valid_from` defaults to write time (asserting ingestion-time truth, the exact failure issue #3 names) and nothing queries the validity window.

### 3.2 Dependency revalidation: active research, strong early evidence, simple version sufficient

Issue #3 gap 5 ("changed premises must trigger dependency review") is precisely the 2026 research topic *dependency-mediated memory revision*:

- **Cascade Memory** (ICLR 2027 submission, [acceptodds/papers/iclr2027-54143](https://acceptodds.com/papers/iclr2027-54143)): explicit dependency graph + assumption-based truth maintenance + belief-base contraction. On the MEME benchmark: 77.95% → 93.52% overall vs LLM-only; Deletion 45.0% → 96.0%, Cascade 67.7% → 96.3%. Improvement consistent across four model backbones.
- **PACMI** ([arXiv 2610.05732](https://arxiv.org/abs/2610.05732)), **Dependency-Aware State Revision** ([arXiv 2611.02912](https://arxiv.org/html/2611.02912v1)), **BeliefMem** ([Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.576/)) attack the same problem from provenance-aware and belief-base angles.
- **The critical caveat, from Cascade Memory's own reviews:** reviewers could not attribute gains to the formal machinery (SAT checking, kernel contraction) over *plain support tracking over a dependency link table* — the full system led the Graph+ATMS configuration by only 1.8pp, single seed, and the paper assumes known, clean dependency relations. **This supports tantu implementing the simple version**: typed dependency strands + a traversal that sets `needs_revalidation` on dependents when a premise changes. Flag, don't compute, don't delete.

### 3.3 Claim status + LLM extraction: extraction is the weak link; status is the mitigation

- Argument-mining literature shows LLMs *can* classify support/contradiction/require relations between passages, but reliability varies sharply with model class ([arXiv 2402.11243](https://arxiv.org/abs/2402.11243), [arXiv 2411.05639](https://arxiv.org/html/2411.05639), [arXiv 2505.22956](https://arxiv.org/html/2505.22956)).
- Graphiti's own tracker is the field report: contradiction detection **collapses on non-reasoning small models** ([getzep/graphiti#1666](https://github.com/getzep/graphiti/issues/1666)); edge invalidation searched too broadly and retired unrelated facts ([getzep/graphiti#1728](https://github.com/getzep/graphiti/issues/1728)); attribute-hallucination guards were needed after LLMs dumped meta-reasoning into entity fields ([v0.29.1 notes](https://github.com/getzep/graphiti/releases/tag/v0.29.1)).
- **Implications for the design:** (a) extraction stays **offline** (`Miner` port, background pass, never on the write path — preserves the "verbatim first, no LLM at write" principle); (b) every mined relation is a **proposal with provenance and confidence**, stored separately from verified strands, promotable on review; (c) claim status (observation / reported claim / hypothesis / decision / derived conclusion) is assigned at write time from *source provenance* (deterministic, no LLM) and corrected only by the miner or explicit user action. Issue #3's gap 6 — verbatim storage preserves speculation alongside observations — is answered by status columns, not by filtering.

### 3.4 Evaluation: slices exist off the shelf

- **LongMemEval** ([ICLR 2025](https://xiaowu0162.github.io/long-mem-eval/), [MIT, 500 questions](https://github.com/xiaowu0162/LongMemEval)) tests exactly the five abilities issue #3 demands, including temporal reasoning, knowledge updates and **abstention**. Directly importable as slices.
- **LoCoMo is treacherous** — scores swing on judge/prompt/baseline choices, and shortcuts (gold-answer leakage into ingestion, lenient judges) inflate scores ([arXiv 2611.19199](https://arxiv.org/abs/2611.19199), [cognee's own accounting](https://www.cognee.ai/locomo-scores)). PLAN.md's Phase 0 hygiene rules (frozen judge, verified gold, multi-run variance, full-context baseline) already anticipate this and apply unchanged.
- **Dedup-with-context (issue #3 gap 10)** has no benchmark slice; it ships as a schema invariant (occurrence table) verified by fixture tests, not by LLM-judged eval.

### 3.5 Feasibility verdict

| Issue #3 gap | Feasibility | Risk |
|---|---|---|
| 1 (retrieval ≠ reasoning) | Partial — evidence-set recall is an eval outcome, not a feature to build blindly | Medium; gated on slice results |
| 2 (richer link semantics) | High — plain SQL strand table, vocabulary change | Low |
| 4 (time on claims/relations) | Proven (Zep, bi-temporal SQL); ~0.1 ms scans in SQLite | Low |
| 5 (premise → dependency review) | Strong early evidence; simple version sufficient per peer review | Medium |
| 6 (claim status) | High — deterministic from provenance at write time | Low |
| 7 (eval must test reasoning) | Slices exist (LongMemEval) | Low |
| 9 (memory → skills) | Deferred to Phase 3 of this roadmap | Unproven; gated |
| 10 (dedup preserves context) | High — occurrence table | Low |

## 4. Design

### 4.1 Time semantics (the four clocks)

| Column | Timeline | Meaning | Set by |
|---|---|---|---|
| `event_from` (rename of `valid_from`) | event time | when the statement became true in the world | Extraction / user; **nullable = unknown** |
| `event_to` (rename of `valid_to`) | event time | when it stopped being true; NULL = still true or unknown-end | Invalidation (miner / supersession) |
| `observed_at` | event-ish | when the content was first observed (source metadata) | Source adapter |
| `created_at` | transaction time | when the row entered the store | Write clock |
| `expired_at` (new) | transaction time | when the system invalidated/superseded the row | Invalidation |

Breaking changes to current behavior: (a) **`event_from` no longer defaults to write time** — it defaults to `NULL` ("unknown") unless the source provides a date or the miner resolves one; (b) validity columns move from memories to **claims** (4.2) so the memory (verbatim chunk) is never time-filtered — only its claim interpretation is. Verbatim chunks are always recallable; their claim status carries the temporal authority.

`as_of` recall = scope filter + `event_from <= as_of AND (event_to IS NULL OR as_of < event_to)` on claims, joined back to memories. `as_known_at` adds the transaction-time predicate on `created_at`/`expired_at` for "what did we know then" queries.

### 4.2 Claims: a derived layer over verbatim memories

New table `claims` (one row = one interpreted statement extracted from one or more memories):

```
claims(
  claim_id, subject?, predicate?, object?,          -- optional entity triple, miner-filled
  statement,                                          -- normalized statement text
  claim_type,      -- observation|reported_claim|hypothesis|decision|derived_conclusion
  verification,   -- unverified|supported|contradicted|needs_revalidation
  confidence,      -- miner-assigned, 0..1; 1.0 for user-asserted
  event_from, event_to, expired_at,
  proposed_by,     -- "user"|"miner:<model_id>"|...  (provenance, per §3.3)
  created_at
)
claim_support(claim_id, memory_id)  -- traceability: every claim cites its verbatim source chunks
```

Deterministic at write time: every save creates at least one `observation`-typed claim **without** an LLM — a mechanical projection of the memory chunk with `claim_type` inferred from provenance (user statement in session source → `observation`; imported document → `reported_claim`; anything the miner generates later → `hypothesis`/`derived_conclusion`). The miner upgrades and enriches claims offline; it never edits verbatim memories. This answers issue #3 gap 6: verification status lives on the claim, retrieval relevance lives on the memory, and the two never merge.

### 4.3 Strand vocabulary

Extend strand types: keep `near`, `caused`, `supersedes`; add `requires`, `supports`, `contradicts`, `applies_if`, `derived_from`, `same_entity`. Add `link_status` (`verified`|`proposed`|`rejected`) and `confidence` to strands — mirroring claim provenance, so a *claimed* causal relation (`proposed`) is permanently distinguishable from a verified one, per issue #3 gap 2. Claim-support links (`derived_from` from claim → source memories/claims) make evidence traceable end to end.

### 4.4 Revalidation traversal (flag, don't compute, don't delete)

When a claim is superseded, contradicted, or its `event_to` closes: walk `derived_from`/`requires`/`supports` edges transitively from the changed claim and set dependents' `verification = 'needs_revalidation'`. No deletion, no value recomputation (the Cascade Memory reviews show that is where the formal machinery bought nothing we can measure). A `needs_revalidation` claim still recalls — but the explanation record carries the flag, so the consuming agent sees "this conclusion's premise changed on <date>" and can abstain. Abstention support (issue #3 gap 1) is therefore surfaced, not decided: tantu reports missing support; the agent decides.

### 4.5 Occurrences (dedup preserving context — issue #3 gap 10)

Relax content-derived idempotency to an `occurrences` table: dedup the memory (keep one content row + one embedding) but record `(memory_id, project, source_uri, observed_at)` per occurrence. Content is deduplicated; context and provenance are not.

### 4.6 Miner port (offline extraction)

`Miner` already exists in the Phase 1 port list; this phase gives it its first adapter. Contract: read new memories since last pass → propose (a) event-time resolutions for `NULL` event_from, (b) typed strand candidates between claims/memories, (c) contradiction candidates against semantically-near existing claims (bounded candidate search — Graphiti #1728 is the cautionary tale), (d) derived-conclusion claims with support links. All output is `proposed` with confidence + `proposed_by` provenance; nothing auto-applies to `verified`. Batching and cost accounting follow MemDelta protocol (write-path cost per variant, reported).

## 5. Build segments (`/seg`-executable, eval-gated)

**Segment ids and ordering.** Segments carry the phase prefix `2.` and run in numeric order — `/seg 2.0` … `/seg 2.13`, or `/seg-run 2` for the whole list. `/seg-run` stops at any red gate after 2 fix rounds, any unmet precondition marker, plan drift, or low context budget (per AGENT.md); the Work status tracker makes a stopped run resumable. The three eval segments (2.6, 2.10, 2.13) are **stage gates**: a red stage gate stops the run — the next stage's precondition is unmet.

**Worker context budget (Phase 1 conventions, sized for Qwen3.6-35B @ 128k).** Each segment names **≤2 substantive files** (≤4 ceiling only where marked *contract-wide*), files lean (<400 lines target, split before 600), the scout report is a compressed map, and no segment requires reading beyond the grounding blocks it names. **Sizing was checked against the actual repo** — the big files are `exchange.py` (836 lines), `relational_store.py` (742), `ports.py` (498), `storer.py` (503); segments touching these are split accordingly (e.g. the `valid_from` rename spans `types.py` + `relational_store.py` + `exchange.py` and is therefore its own *contract-wide* segment, not folded into the migration). Mis-scoped segment → STOP and report, never stretch.

**Landing protocol.** Same shape as Phase 1: open phase branch `feat/phase2` (cut from the landed Phase 1 branch) when segment 2.1 starts; every `/seg` run branches off it and merges back `--no-ff` (`<SEG>: <summary>` merge titles); the phase lands on `main` as one PR at phase close — never per-segment merges to main. Reviewer PASS on the segment's Verify gate — not self-assessment — defines done.

**Protocol constraints (eval segments 2.6/2.10/2.13).** MemDelta: one embedding model pinned per comparison, stratify by answer-model family, write-path cost per variant. Hygiene: frozen judge prompt, verified gold answers, multi-run variance, full-context baseline. RESULTS.md append-only; thresholds and gates declared before the first run — they are, below.

**Preconditions.**

- `*(depends: 1.28)*` — superseded by segment 2.0, which carries Phase 1's 1.28 (eval-on-src migration) into this plan; all eval slices run against `tantu_core` ports, not the old eval store.
- `*(needs LLM judge)*` — eval segments 2.6/2.10/2.13 require a judge-model decision (pin recorded in RESULTS.md before the first run); until then they hold.
- All non-eval segments gate on deterministic fixtures only.

### Stage 0 — inherited from Phase 1

**2.0 Eval-on-src migration** *(carries Phase 1 segment 1.28 verbatim; the eval PR track: eval/_store + eval/embeddings deleted, layers onto tantu_core ports; supersedes the phase-0 standalone rule; 1.23 bullets dissolve here)* `← FIRST SEGMENT TO RUN`
**Files/Verify:** as specified in [2026-10-20-phase1.md](2026-10-20-phase1.md) segment 1.28.
**Notes:** this segment is the precondition for every 2.x eval slice; carrying it here lets the Phase 2 plan take over ACTIVE.md without stranding 1.28 in a superseded plan.

### Stage T — Time (pure SQL, no LLM anywhere)

**2.1 Temporal schema migration** `*(depends: 2.0)*`
**Files:** `src/tantu_core/storage/migrations/<next>_temporal.sql`, `src/tantu_core/storage/relational_store.py` (row mapping for the renames + new columns: `valid_from`/`valid_to` → `event_from`/`event_to`; add `expired_at`; default `event_from` `NULL` — **never** write time).
**Verify:** migration idempotent + re-run safe; fixture pre-phase store migrates with `event_from` backfilled **NULL** (issue #3 gap 4: unknown is unknown); idempotent duplicate insert still a no-op; mypy strict + ruff + coverage ≥80.
**Notes:** `types.py`/`exchange.py` keep the old field names talking to the store through the row mapping until 2.2 renames them — two small segments instead of one contract-wide sweep.

**2.2 Validity rename, contract-wide** `*(depends: 2.1)*` *contract-wide (≤4 files)*
**Files:** `src/tantu_core/types.py`, `src/tantu_core/exchange.py`, `src/tantu_core/storage/relational_store.py` (row mapping now maps to renamed dataclass fields).
**Verify:** grep-proof — `rg -n 'valid_from|valid_to' src/` returns zero hits after the segment (eval/ is replaced by 1.28); exchange NDJSON round-trip fixture carries `event_from`/`event_to`/`expired_at`; mypy strict.

**2.3 Occurrences table** `*(depends: 2.2)*`
**Files:** `src/tantu_core/storage/migrations/<next>_occurrences.sql`, `src/tantu_core/storage/relational_store.py` (occurrence insert on save; per §4.5).
**Verify:** duplicate-content save = one memory row + two occurrence rows `(memory_id, project, source_uri, observed_at)`; export/import preserves occurrences; migration idempotent.

**2.4 `as_of` / `as_known_at` recall** `*(depends: 2.2)*`
**Files:** `src/tantu_core/search.py`, `src/tantu_core/types.py` (temporal args on the recall query + predicate strings on the explanation record).
**Verify:** `as_of` applies `event_from <= t AND (event_to IS NULL OR t < event_to)`; `as_known_at` adds the transaction-time predicate on `created_at`/`expired_at`; explanation records carry the applied predicates verbatim; deterministic fixtures (fact true in window A, superseded at B: as_of before/during/after returns the right rows; NULL `event_from` never time-filtered out); absent temporal args = current behavior bit-identical; mypy strict.
**Notes:** `as_of` is a scope filter, never a re-ranker — the fused order is untouched.

**2.5 Temporal args on CLI + MCP** `*(depends: 2.4)*`
**Files:** `src/tantu_cli/cli.py`, `src/tantu_cli/mcp.py` (mechanical threading of the optional temporal args; no core logic).
**Verify:** `tantu recall --as-of <ts>` and the MCP tool parameter reach the recall port unchanged; help text updated; no behavior change when args absent.

**2.5.1 LongMemEval adapter + judge tooling** `*(depends: 2.5)*`
**Files:** `eval/adapter_longmemeval.py`, `eval/judge.py` (both new), `eval/run_eval.py` (as_of variant flag — mechanical edit), `eval/RESULTS.md` (decision + pin, append-only). Eval-only; no `src/` changes.
**Verify:** adapter loads `eval/data/longmemeval/longmemeval_s_cleaned.json`, ingests each question's haystack sessions onto a `tantu_core` store, maps questions to `QAPair` (question_type → ability_tag, question_date → as_of source, answer_session_ids → gold chunk ids); `run_eval` supports the +`as_of` variant on the slice (hybrid vs +as_of, fake-embedder smoke only — real runs belong to 2.6); judge runner with frozen prompt template, model-configurable, deterministic fake judge in tests, no network in the offline default; **judge-model decision recorded in RESULTS.md before any slice run** — default: 2.6 scored mechanically (gold-session recall@k/MRR), judge pinned `glm-5.3` for the generation-style slices (2.10/2.13); full suite green; no LLM call in the test suite.
**Notes:** satisfies the `*(needs LLM judge)*` precondition of 2.6/2.10/2.13 — once this lands, the decision + pin are recorded in RESULTS.md and the tag's dependency is met; worker sizing = 2 substantive new files + 1 mechanical edit + docs append (within ceiling). The dataset is in-repo (download-once invariant already honored).

**2.6 Stage gate T — temporal eval slice** `*(needs LLM judge)*` `*(depends: 2.5.1)*`
**Files:** `eval/` slice harness (new files only) — LongMemEval temporal-reasoning + knowledge-update categories ported onto `tantu_core`, runner pattern carried from 1.28.
**Verify:** hybrid baseline vs +`as_of` semantics, same embedding model, same token budget, multi-run variance; result appended to `eval/RESULTS.md`.
**Gate:** temporal slice improves ≥10pp over the hybrid baseline → Stage D proceeds. Fail → time layers stay schema-only (provenance remains useful), `/seg-run 2` stops, cut decision recorded like Phase 0's.

**2.6.1 Eval embedding persistence + throughput** `*(depends: 2.6)*`
**Files:** `eval/run_lmes_temporal.py`, `eval/runner_core.py` (edits to 2.6's own new files), `eval/RESULTS.md` (protocol note, append-only). Eval-only; no `src/` changes.
**Verify:** the ingested slice store persists to a cache path (keyed by engine + model id + corpus fingerprint) and is reused across runner invocations — a second invocation performs ZERO embedding calls (verified by server-request count, not wall clock); corpus/model change invalidates the cache and rebuilds; batch-size and HTTP-timeout guards hold for the longest sessions (max ≈ 20k tokens per session); fake-embedder smoke green; full suite green; RESULTS.md records the persistence design plus one-time vs cached timings from a real lemonade-embed invocation.
**Notes:** motivated by 2.6's real run — the slice corpus is ~23.7M tokens (9,086 sessions, mean ≈ 2.6k tokens); single-stream GGUF prefill at ~6–10k tok/s makes first ingestion ≈ 40–70 min. 2.6 already landed embed-once-within-a-run; this segment amortizes ingestion ACROSS invocations (re-runs, reviewer reproductions, later slices). Out of scope, parked not absorbed: parallel HTTP prefill requests (`src/` provider change), turn-level chunking (contradicts the recorded session-level chunking decision). Not a stage gate — runs regardless of 2.6's gate outcome; Stage D remains gated on 2.6 alone.

**2.6.2 Runner embed-path integrity — fail-loud, pre-send truncation, warm store** `*(depends: 2.6.1)*`
**Files:** `eval/runner_core.py`, `eval/run_lmes_temporal.py` (edits to 2.6's new files), tests under `tests/eval/`. Eval-only; no `src/` changes.
**Verify:** the embed path contains NO retry/re-embed-on-500 loops — any non-window HTTP 500 aborts the run with the server error verbatim (regression guard: already true in the working tree, `eval/adapter_longmemeval.py` `_embed_with_recovery` re-raises; keep it true and test-pinned); sessions exceeding the settled server-token margin are truncated BEFORE the request (deterministic binary search, server-ratio accounted, budget recorded — effective window 5,488 cl100k tokens = 0.67×8192, current count 4, 0 gold, independently re-verified 2026-11-27); recorded protocol notes in RESULTS.md match the shipped margin/budget (fix the drift: `_append_supersede_note` and the runner_core docstring still say 7782/expected-2 or budget-2 while the code ships 5,488/budget-4); the store persists in a cache path keyed by engine+model+corpus fingerprint and is reused across invocations with zero re-embedding (second invocation: server token counter delta == query-side only); one clean gate run of 2.6's slice completes end-to-end without truncation-loop interference, under an explicit long shell timeout. Full suite green; RESULTS.md records per-path throughput (raw HTTP vs provider vs runner) as measured.
**Notes:** motivates (measured 2026-11-27, server 127.0.0.1:13305, embeddinggemma-2-GGUF-UD-Q4_K_XL): raw HTTP ≈ 13–16k tok/s (5.1–6.2s per 32-session ~67k-cl100k-token batch; earlier rounds 4.7–5.1s — consistent within server variance), provider path ≈ 7–11k tok/s (~1.5–1.9× per-batch overhead, mild degradation with volume), runner effective collapsed to ≈ 1.5–3k tok/s across restart cycles — each killed attempt re-embedded from zero (throwaway `mkdtemp` store per invocation, no keyed persistence), and pre-fix rounds re-embedded whole batches per HTTP-500 retry (r3 failure mode, now stripped). REVIEWER CORRECTION: fix items (i) fail-loud and (ii) pre-send truncation are ALREADY in the working tree, uncommitted (`eval/adapter_longmemeval.py:283-325` re-raises on any 500, no retry; `eval/runner_core.py:124-165` margin binary-search truncation, budget 4, 0 gold — re-verified). Remaining work: (iii) warm store (overlaps 2.6.1's persistence goal — if 2.6.1's keying already satisfies it, 2.6.2 reduces to regression guards + protocol-note sync + clean gate run) and (iv) one clean gate re-measurement: the 2026-11-27T16:42Z gate record (FAIL, +2.2pp, Stage D CUT) has uncertain path provenance — `eval/runner_core.py` was edited 16:13Z the same hour and its recorded protocol note (7782/expected-2) drifts from the shipped tree (5,488/budget-4), so that record must NOT be treated as final. DEPENDENCY NOTE: 2.6.2 (at minimum its regression guards, protocol-note sync, and the clean gate run — plus 2.6.1's warm store so the re-measurement is not itself a 40-min re-embed) must land BEFORE the 2.6 gate verdict is treated as final; the gate verdict must come from a run on the fixed tree. Not a stage gate.

**2.6.3 Fetch supersedes-history (external follow-up)** `*(no dependencies — independent of the Stage D cut)*`
**Files:** `src/tantu_core/storage/relational_store.py` (new `find_strands_for` + `find_supersedes_history`), `src/tantu_cli/mcp.py` (opt-in `history` flag on `tantu_fetch`), `tests/tantu_core/storage/test_relational_store.py`, `tests/tantu_cli/test_mcp.py`.
**Verify:** `tantu_fetch(memory_id, history=True)` walks the full connected `supersedes` component from the anchor in BOTH directions (predecessors + successors), each version exactly once (queue-based BFS, visited set, cycle-proof, defensive 128-entry cap with marker); output is line-based per entry: `memory_id`, `link_type` (`self` for anchor), `direction`, `strand_id`, `event_from`/`event_to` (literal `null` when unknown — NULL-dated entries included), `created_at`, then content with per-entry `fetch_max_chars` truncation; chronological order (unknown dates after dated, tie-break `created_at` then `memory_id`); default `history=False` is byte-identical to current fetch (existing tests green); regression: the original version sits outside BOTH search shortlists (per-leg cap runs pre-fusion, `src/tantu_core/search.py:279-283`) yet still appears in the history opened from the newer version, including a NULL-`event_from` entry; unknown anchor id keeps the existing error string; dangling supersedes links (impossible under FK-on writes, possible in imported DBs) emit a marker and never abort. Full suite green; no LLM in tests.
**Notes:** external follow-up (Bowen, PR #5 comments — open linked versions incl. superseded entries and unknown dates). Search ranking untouched: the per-leg shortlist cap executes before the temporal post-filter, so an older version can be absent from both recall lists — fetch-by-id is the recovery path, not a search change. Opt-in default-off keeps the MCP contract at four tools (`mcp.py:6-9`); traversal lives in the store layer per the tool-body rule (`mcp.py:15-16`). Benchmark work is NOT this segment — PR #6/#7 route separately post-2.6.*. Bowen-implementable; touches no `eval/` files.

### Stage D — Dependencies + status (one traversal, no LLM)

**2.7 Claim schema + strand vocabulary** `*(depends: 2.6 gate PASS)*`
**Files:** `src/tantu_core/storage/migrations/<next>_claims.sql` (claims, claim_support tables per §4.2; strand `link_status`/`confidence` columns per §4.3).
**Verify:** migration idempotent; schema matches §4.2 sketch; `rg`-proofed enum values for `claim_type`/`verification`/`link_status`; no storage-layer logic beyond the tables.

**2.8 Claim projection at write** `*(depends: 2.7)*`
**Files:** `src/tantu_core/storer.py`, `src/tantu_core/types.py` (claim records; deterministic claim_type from provenance per §4.2).
**Verify:** every save produces ≥1 claim with traceable `claim_support`; fixtures per claim_type (session statement → `observation`; imported doc → `reported_claim`); a `contradicted` claim still recalls, flagged — verification never filters retrieval; write path still zero LLM calls (asserted by test).

**2.9 Revalidation traversal** `*(depends: 2.8)*`
**Files:** `src/tantu_core/revalidation.py` (new; bounded BFS over `derived_from`/`requires`/`supports` from a changed claim → `verification = 'needs_revalidation'`).
**Verify:** fixture chains — A→B→C: change A, B and C flagged; independent-support case: B retains `supported` when another `supports` edge survives (the selective-retention case Cascade Memory's reviewers demanded); nothing deleted, no values recomputed; bounded BFS, no recursion-depth hazards; explanation records surface the flag.

**2.10 Stage gate D — update/abstention eval slice** `*(needs LLM judge)*` `*(depends: 2.9)*`
**Files:** `eval/` slice harness (new files) — knowledge-update + abstention categories; runner carried from 2.6.
**Verify:** baseline vs +claims/traversal, same protocol as 2.6; abstention measured as correctly-declined unsupported answers; appended to RESULTS.md.
**Gate:** update/abstention slice improves ≥10pp over baseline → Stage M proceeds. Fail → schema + traversal stay (zero write-path cost), Stage M is cut, run stops, recorded.

### Stage M — Miner (LLM, offline, proposals only)

**2.11 Miner port + no-op adapter** `*(depends: 2.10 gate PASS)*`
**Files:** `src/tantu_core/ports.py` (`Miner` contract per §4.6), `src/tantu_core/miner/noop.py` (new).
**Verify:** no-op miner changes nothing (bit-identical store state); proposal rows record `proposed_by` + confidence; cost-accounting hooks present; mypy strict.

**2.12 Extraction adapter (local model)** `*(depends: 2.11)*`
**Files:** `src/tantu_core/miner/extract.py` (new; event-time resolution; strand/contradiction proposals with **bounded candidate sets** — Graphiti #1728 is the cautionary tale; derived-conclusion claims with support links).
**Verify:** no proposal ever mutates a verbatim memory or a `verified` strand; write-path latency unchanged (miner is async by construction); proposal-precision fixtures on labeled pairs (threshold set in a first calibration run, recorded in RESULTS.md before gate 2.13).

**2.13 Stage gate M — full reasoning eval** `*(needs LLM judge)*` `*(depends: 2.12)*`
**Files:** `eval/` — miner enabled vs disabled across all slices; cost reported (tokens, runtime per write).
**Gate:** net improvement across slices with no slice regressing ≥5pp → miner ships **default-off, opt-in**. Fail → miner stays experimental; phase closes with T+D.

### Deferred — Stage S (skills)

Skill records (prerequisites, steps, outcomes, failure conditions, versions, execution evidence — issue #3 gap 9) are **not in this plan**. They depend on gates 2.6+2.10 proving out; a skill is a claim with procedural content, and building it before revalidation works would stack speculation on unverified dependency tracking.

## 6. Risks

1. **Extraction noise poisons the graph** (Graphiti #1666/#1728 precedent). Mitigation: proposals-only, bounded search, default-off miner, review UI later.
2. **Claim layer doubles the store** without measured gain. Mitigation: 2.8's deterministic claim projection is cheap; stage gates can cut further miner investment while keeping schema.
3. **Eval slices too small for 10pp resolution.** Mitigation: combine LongMemEval slices + own dataset; multi-run variance reported; thresholds revisited only by a recorded decision in RESULTS.md, never post-hoc.
4. **Backfill ambiguity** on existing stores (what did `valid_from` mean?). Mitigation: NULL backfill + one-time report of affected row counts; the user can bulk-assign via miner later.
3. **This phase recreates Phase 0's over-build.** Mitigation: 10 of 13 segments contain zero LLM work; every stage has a killable gate; skills deferred.

## 7. Activation (done)

- `docs/plan/ACTIVE.md` re-pointed to this file (2026-11-08); `/seg 2.0` is the first runnable segment.
- Open `feat/phase2` cut from `main` at segment 2.0 (2.0 is this phase's inherited first segment; the Phase 1 branch already landed via PR #2).
- Stage order is time-first, miner-last; a red stage gate (2.6 / 2.10 / 2.13) stops `/seg-run 2` — the next stage's precondition is unmet.
- Each stage's gate result is recorded in `eval/RESULTS.md` before the next stage's gate runs.
- Anything failing a gate stays schema-only or is cut — cut decisions recorded like Phase 0's.

---

### Appendix A — sources

- Zep: A Temporal Knowledge Graph Architecture for Agent Memory — arXiv 2501.13956 (bi-temporal contract §2.2, invalidation-not-deletion, LongMemEval Tables 2–3)
- Bi-temporal model in plain SQLite (as-of scan ~0.09 ms / 100k edges) — aviavni.github.io database-learning-path, Graphiti chapter + companion experiment
- Cascade Memory: Dependency-Mediated Belief Revision (ICLR 2027 submission) — MEME 77.95→93.52%, incl. reviewer critiques of formal machinery attribution
- PACMI — arXiv 2610.05732; Dependency-Aware State Revision — arXiv 2611.02912; BeliefMem — Findings of EMNLP 2026
- Graphiti issue tracker: #1666 (small-model contradiction collapse), #1728 (unbounded invalidation), v0.29.1 (attribute hallucination)
- LongMemEval — ICLR 2025, xiaowu0162/LongMemEval (MIT); LoCoMo protocol instability — arXiv 2611.19199, cognee.ai/locomo-scores
- Argument mining with LLMs — arXiv 2402.11243, 2411.05639, 2505.22956
