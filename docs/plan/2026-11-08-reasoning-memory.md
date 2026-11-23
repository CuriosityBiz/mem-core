# Phase 2 proposal — Reasoning / time / context-aware memory

**Date:** 2026-11-08 · **DRAFT — not yet ACTIVE.** Addresses [issue #3](https://github.com/nkanish2002/tantu/issues/3) (Design Questions). Companion: [design.md](../design.md) (v0.1 hybrid baseline), [PLAN.md](../../PLAN.md), Phase 1 plan ([2026-10-20-phase1.md](2026-10-20-phase1.md)).

**Status of this document:** research-backed proposal awaiting maintainer approval. Nothing below is started. This document exists so the design can be reviewed, amended or rejected before any segment lands.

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

## 5. Build segments (eval-gated, `/seg`-sized)

Layering rule: each phase builds on the previous, but **nothing ships into a release until its gate passes**. Gates are declared now, before any run (Phase 0 hygiene).

### Stage T — Time (pure SQL, no LLM anywhere)

- **T1. Migration + type changes.** Rename validity columns, add `expired_at`, occurrences table; `event_from` default NULL. Migration must backfill old rows as `event_from = created_at`? **No — backfill as NULL** (unknown is unknown; issue #3 gap 4 is explicit). *Verify:* migration idempotent; old stores migrate; fixture tests for backfill semantics.
- **T2. `as_of` / `as_known_at` recall filters.** Recall port grows optional temporal args; explanation records carry the applied temporal predicates. *Verify:* deterministic fixtures (fact true in window A, superseded in B; as_of before/during/after returns the right rows); mypy strict; explanation record shows the predicate.
- **T3. Eval slice T (temporal).** LongMemEval temporal-reasoning + knowledge-update questions over our store with and without `as_of` semantics. **Gate:** temporal slice improves ≥10pp over the hybrid baseline (both configured for same token budget), else time layers stay schema-only (still useful for provenance) and no further temporal work ships.

### Stage D — Dependencies + status (one traversal, no LLM)

- **D1. Strand vocabulary + claim tables.** New claim tables, claim_type inference from provenance, link_status columns. *Verify:* every save produces ≥1 claim with traceable `claim_support`; fixtures per claim_type; verification column independent of retrieval (a `contradicted` claim still recalls, flagged).
- **D2. Revalidation traversal.** Supersession / contradiction events (user-initiated or via the `supersedes` strand) trigger the dependent-flag walk. *Verify:* fixture chains (A→B→C, change A: B,C flagged; independent support case: B retains `supported` when another `supports` edge survives — the selective-retention case Cascade Memory's reviewers demanded); traversal is a bounded BFS, no recursion-depth hazards.
- **D3. Eval slice D (updates + premise change).** Knowledge-update questions; abstention measured as correctly-declined unsupported answers. **Gate:** update/abstention slice improves ≥10pp over baseline. If it fails: status columns stay (they cost nothing at write time), traversal stays, miner work in Stage M is cut.

### Stage M — Miner (LLM, offline, proposals only)

- **M1. Miner port contract + no-op adapter.** Port shape, provenance recording, cost accounting hooks. *Verify:* no-op miner changes nothing; schema records proposals correctly.
- **M2. Extraction adapter (local model).** Event-time resolution + strand/contradiction proposals, bounded candidate sets, confidence-scored. *Verify:* proposal-accuracy fixture suite (precision of proposed `supports`/`contradicts` on labeled pairs ≥ threshold TBD after first calibration run); no proposal ever mutates verbatim memory or a `verified` strand; write path latency unchanged (miner is async by construction).
- **M3. Eval slice M (full reasoning).** The Phase-1 frontier protocol with miner enabled vs disabled, all slices. **Gate:** net improvement across slices with cost reported (tokens, runtime per write); regressions on any slice ≥5pp block promotion of the miner to default-on. Miner ships **default-off**, opt-in.

### Deferred — Stage S (skills)

Skill records (prerequisites, steps, outcomes, failure conditions, versions, execution evidence — issue #3 gap 9) are **not in this plan**. They depend on Stages T+D proving out; a skill is a claim with procedural content, and building it before revalidation works would stack speculation on unverified dependency tracking.

## 6. Risks

1. **Extraction noise poisons the graph** (Graphiti #1666/#1728 precedent). Mitigation: proposals-only, bounded search, default-off miner, review UI later.
2. **Claim layer doubles the store** without measured gain. Mitigation: D1's deterministic claim projection is cheap; Stage gates can cut further miner investment while keeping schema.
3. **Eval slices too small for 10pp resolution.** Mitigation: combine LongMemEval slices + own dataset; multi-run variance reported; thresholds revisited only by a recorded decision in RESULTS.md, never post-hoc.
4. **Backfill ambiguity** on existing stores (what did `valid_from` mean?). Mitigation: NULL backfill + one-time report of affected row counts; the user can bulk-assign via miner later.
5. **This phase recreates Phase 0's over-build.** Mitigation: three of five stages contain zero LLM work; every stage has a killable gate; skills deferred.

## 7. What approval of this plan means

- Stage T starts first (no LLM, no risk to existing behavior beyond a migration).
- Each stage's gate result is recorded in `eval/RESULTS.md` before the next stage's gate is run.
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
