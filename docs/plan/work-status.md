# Work status

Maintained by `/seg` step 7 — the live segment tracker; git history is the audit trail. `← NEXT` marks where to resume. ACTIVE plan: [docs/plan/2026-12-13-palaces.md](docs/plan/2026-12-13-palaces.md) (Phase 3 — palaces: sharing memories across users over git, segments 3.1–3.21; adopted 2026-12-13 via PR #19). Phase 2 plan: [docs/plan/2026-11-08-reasoning-memory.md](docs/plan/2026-11-08-reasoning-memory.md) (landed; see PR #5 below). Phase 1 plan: [docs/plan/2026-10-20-phase1.md](docs/plan/2026-10-20-phase1.md) (historical record; open 1.28 carried into Phase 2 as segment 2.0).

- [x] 0.1 — project scaffold (pyproject + package inits) — done 2026-10-10 (uv/ruff/mypy/pytest gates green)
- [x] 0.2 — dataset contract (transcript export + QA-pair schema) — done 2026-10-10 (26 tests, cov 99.5%)
- [x] 0.3 — chunking, turn-based default — done 2026-10-10 (57 tests, property-tested, PASS round 1)
- [x] 0.4 — shared store (SQLite + sqlite-vec + FTS5, fallback) — done 2026-10-10 (98 tests, non-unit vec0≡exact-scan verified)
- [x] 0.5 — metrics (recall@k, MRR, tokens, latency, write cost) — done 2026-10-10 (42 tests, 100% module coverage, ruff clean)
- [x] 0.6 — embeddings + layer 1 (baseline A) — done 2026-10-10 (28 tests, 168 total, cov 98.55%)
- [x] 0.7 — harness runner + RESULTS.md — done 2026-10-11 (30 tests, 198 total cov 98.58%, PASS after tokens id-map fix; 2 red rounds + resume)
- [x] 0.8 — layer 2 hybrid + rank fusion (baseline B) — done 2026-10-11 (221 tests, RRF hand-verified, CLI lift 0.39→0.94 recall@3)
- [x] 0.9 — layer 3 cross-encoder rerank (baseline C) — done 2026-10-11 (251 tests, no-injection property tested, cross-process determinism)
- [x] 0.10 — layer 4 room routing — done 2026-10-11 (PlacementConfig knobs, write-order determinism, routing_latency_s column)
- [x] 0.11 — layer 5 positional bias — done 2026-10-11 (325 tests, sum-checkable boosts, monotonicity properties bind production methods)
- [x] 0.12 — layer 6 strand spreading — done 2026-10-11 (361 tests, scope+reachability property, sum-checkable spread records)
- [x] 0.13 — layer 7 trajectory prior — done 2026-10-18 (402 tests, per-room sum-to-1 or explicit cold None, empty-trajectory ≡ layer 6 identity, cov 98.47%)
- [x] 0.14 — layer 8 decision routing — MOOT 2026-10-19 (layers 4 and 7 cut at the Phase 0 decision gate; see RESULTS.md layer keep/cut chain section)
- [x] 0.15 — vector gate-2 benchmark (exact scan vs sqlite-vec) — done 2026-10-18 (423 tests, 12/12 bench rows PASS, recall@k identical vec0≡exact at all sizes, thresholds pinned pre-run in RESULTS.md)
- [x] 0.16 — embedding model comparison (needs real dataset) — done 2026-10-18 (441 tests, 3 models × layer1/2/3 on real data, mxbai-embed-large-v1 pinned by evidence, cov 98.61%)
- [x] 0.17 — chunking A/B (needs real dataset) — done 2026-10-18 (465 tests, turn-based default CONFIRMED on real data: semantic loses MRR and loads 5.4x tokens, cov 98.46%)
- [ ] 0.18 — external validation, LongMemEval-S/LoCoMo (stretch) — carried to the Phase 1 plan as segment 1.22
- [x] 0.19 — eval embedding engine swap fastembed → sentence-transformers — done 2026-10-20 (SentenceTransformersProvider/Reranker over ST 6.1.0, ports unchanged, 465 tests cov 98.32%, 2 fix rounds for stale fastembed mentions)
- [x] 1.1 — mem_core/mem_cli skeleton + console script — done 2026-10-21 (typer 0.27.2, mem-core --help gate, 468 tests cov 98.21%, reviewer PASS)
- [x] 1.2 — ports + record types (design.md §6, async def, mypy --strict) — done 2026-10-21 (10 Protocols + 6 dataclasses; 1 fix round: 4 sync accessors → async def; reviewer PASS)
- [x] 1.3 — typed config object + dynaconf presets (models are configuration) — done 2026-10-21 (2 fix rounds: dynaconf loader restored, corrupt gemma preset, starved arctic/gemma prefixes; reviewer PASS)
- [x] 1.4 — migration framework + migration-1 (topics/memories/strands) — done 2026-10-21 (runner + 001_init.sql, 22 tests, reviewer PASS; executescript autocommit hazard parked → mandatory fix in 1.5)
- [x] 1.5 — RelationalStore adapter (idempotent append, concurrency test) — done 2026-10-21 (525 tests cov 97.93%; 1 fix round: flaky concurrency data loss fixed via Queue error propagation + pragma ordering + INSERT OR IGNORE; reviewer independently re-ran suite 10×)
- [x] 1.6 — VectorIndex adapters (sqlite-vec + exact-scan fallback) — done 2026-10-21 (equivalence battery 200-query rank-identical, 552 tests cov 97.94%; 2 fix rounds: skipped property test + write-hack exact-scan; vec0 TEXT-PK idempotency; index wiring parked → 1.13)
- [x] 1.7 — LexicalIndex adapter (contentless FTS5) — done 2026-10-21 (582 tests cov 98.01%; 2 fix rounds: migration-1 edit reverted, self-inflicted FTS5 staleness adjudicated to the 'delete'-command trigger form; reviewer probe proved the documented pattern)
- [x] 1.8 — FusionPolicy adapter (RRF k=61 + ExplanationRecord) — done 2026-10-21 (reviewer hand-verified math independently, 605 tests cov 98.10%, PASS first gate; 3 one-liners parked)
- [x] 1.9 — EmbeddingProvider adapters (sentence-transformers + fake) — done 2026-10-21 (624 tests cov 98.13%; 1 fix round: to_thread wrap + discriminating batching test; reviewer mutation-verified; lazy-torch proof)
- [x] 1.10 — SessionSource adapter (pi transcripts) — done 2026-10-21 (24 tests, verbatim byte-fidelity proven incl. real-data spot check; PASS first gate; 2 low nits parked)
- [x] 1.11 — chunker (turn-based, deterministic) — done 2026-10-21 (34 tests incl. 7 hypothesis properties, byte-equal reconstruction; VerbatimRecord.role refinement sanctioned; 682 total green, reviewer PASS)
- [x] 1.12 — topic assignment (spools, provenance-derived) — done 2026-10-21 (22 tests incl. 200-example property, FK path proven; PASS first gate; minors parked)
- [x] 1.13 — Storer write path (loom) — done 2026-10-21 (723 tests cov 98.01%; sha256 content-derived ids, replay pre-check, vec0 parity closed the 1.6 park; PASS first gate, LLM grep clean)
- [x] 1.14 — LocalSearch read path (hybrid + scope filters) — done 2026-10-21 (10 tests; hybrid≥vector-only ported; RRF reconstruction hand-verified exact by reviewer; 1 fix round: mypy stub conformance + test strengthening; parks: multiplier config-promotion, embedder_id port-leak)
- [x] 1.15 — CLI surface (typer: ingest|recall|status|re-embed|export|import) — done 2026-10-21 (15 tests, e2e ingest→status→recall real chain; 1 fix round: -k tunable literal → config; deferred stubs exit 2)
- [x] 1.16 — MCP server (fastmcp stdio) — done 2026-10-21 (fastmcp 4.1.3, 3 tools, 10 tests; 1 fix round: sha256 stripped from tool body, CWD isolation, wiring dedupe; save→recall round-trips)
- [x] 1.17 — Exchange format + file adapter (mem-core-export NDJSON) — done 2026-10-21 (34 tests; 2 fix rounds: port extension reverted → narrow ExchangeStore protocol, mypy/ruff red gates, silent settings-swallow → wrapped ExchangeError; byte-identical exports proven)
- [x] 1.18 — re-embed maintenance run — done 2026-10-21 (811 tests cov 97.98%; append-no-op caught → update_embedding; dim-change vec0 rebuild; rollback byte-verified; PASS first gate; hygiene parks)
- [x] 1.19 — held-out QA set — done 2026-10-25 (qa_heldout.py split/carve + CLI check; held-out leg run on mxbai pin: layer1 0.5965/0.6667, layer2 0.5614/0.6491, layer3 0.6754/0.7193; split section in RESULTS.md — 4 shared sessions + 2 shared chunks recorded; stratification unchanged; 1 fix round: CLI hard-fail validation)
- [x] 1.20 — abstention metric — done 2026-10-25 (inverted abstention bucket: recall=1−recall@k, mrr=1−rr, excluded from global; RESULTS.md corrected held-out leg: layer1 0.6146/0.6979, layer2 0.5729/0.6771, layer3 0.7083/0.7604; supersession note by timestamp; 1 fix round: cutline + type-ignore revert)
- [x] 1.19.1 — layout refactor — done 2026-10-25 (test_lazy_no_torch subprocess-isolated — laziness invariant now in subprocess; exchange_file in storage/ by ruling; eval tests eval_test_* prefix; 2 fix rounds: skip-guard blocker + hardcoded cwd)
- [x] 1.19.2 — OpenAI-compatible providers — done 2026-10-25 (842 tests cov 95.59; file = embedding/openai_provider.py — plan filename note: shorthand; 2 fix rounds: batch_size→settings, live warning validator, reranker rstrip; live smoke: dim 1024 vs lemonade :13305, rerank ordered; httpx promoted)
- [x] 1.21 — stale-hit/miss breakdown — done 2026-10-25 (eval/analysis.py: mechanical taxonomy hit/retrieval_miss/stale_collision; REAL mxbai layer2 run: 9 hit / 5 miss / 1 stale, 0.6000 ↔ published 0.5333 reconciled (2 partial-gold pairs); 1 fix round: fake-embedder fabrication + id-map rowid bug caught by reviewer)
- [ ] 1.22 — external validation *(stretch → EVAL PR track per 2026-10-25 PR strategy: rebase feat/1.22-external-validation onto the eval PR branch after 1.28; adapter code gated, real-run smoke on the lemonade-embed engine)*
- [ ] 1.23 — eval hygiene *(PAUSED mid-scout 2026-10-25; → EVAL PR track; bullets ride 1.28's rewrite — EMBEDDING_DIM dissolves; branch deleted, nothing built)*
- [x] 1.24 — orchestrator protocol bugs — done 2026-10-25 (seg-run phase-base landing + generalized stop markers w/ landed-dep exception; design.md grounding + §-numbers aligned scout/worker/reviewer; 27B→35B; reviewer pin glm-5.3:cloud; 1 fix round: reviewer §4→§6 citations)
- [x] 1.25 — segment discipline rules — done 2026-10-25 (5 worker gate-discipline rules + 2 reviewer trust rules, each with failure-citation comments; insertions only, contradiction-scanned; first gate run under the new re-run-authority rule)
- [x] 1.26 — vec0 scoped-KNN fix — done 2026-10-25 (scope columns pushed into vec0 DDL, k applies after scope; migration waived per user — in-code rebuild_for_scope() upgrade; 1 fix round: ruff format on test file)
- [x] 1.27 — provider factory + interface map — done 2026-10-25 (build_embedding_provider/build_reranker engine-keyed factories, stack.md 10-port table, cli rewired; mcp.py/reembed.py zero-diff confirmed findings; 1 fix round: union return type, suppressions dropped)
- [x] 1.28 — eval-on-src migration *(carried into the Phase 2 plan as segment 2.0 when it took over ACTIVE, 2026-11-08 — run as `/seg 2.0`; the 1.23 bullets and eval-PR-track notes dissolve there)*
- [ ] 1.29 — CLI export/import wiring *(PR-review R4: wire the stubbed CLI commands to the landed ExchangeFile core)*
- [x] 1.30 — MCP content resolution — mem_core_fetch — landed 2026-10-26 (986 tests cov 93.65; merge 399bbcb; 1 fix round: chained save→recall→fetch test)
- [x] 1.32 — MCP recall default scope — landed 2026-10-26 (987 tests; merge 0d329a0; recall default "" = unscoped, save "default" unchanged)
- [ ] 1.31 — topics composite uniqueness — migration-2 *(PR-review R6: cross-project topic-id collision reassigns ownership; composite key (project, topic_id))*
- [x] 2.0 — eval-on-src migration — done 2026-11-24 (eval/_store+store.py+embeddings.py deleted; harness onto mem_core ports; spatial layers keep eval-only spatial_store adapter; mxbai L1/L2 byte-comparable ×3 harnesses, L3 RRF-tie divergence root-caused + documented in RESULTS.md; fabricated rows from an earlier round purged after reviewer caught them; 935 tests cov 92.68%, PASS after 2+2 fix rounds; 2 mem_core port-inversion attempts reverted)
- [x] 2.1 — temporal schema migration — done 2026-11-24 (002_temporal.sql: table rebuild w/ FK-off + BEGIN IMMEDIATE, event_from NULL backfill + expired_at; FTS objects dropped, lazy recreate+seed via _ensure_fts5_schema; NULL→'' bridge for types until 2.2; migrations runner serialized via flock — reviewer race-probe 0/240 vs 122 no-lock; 945 tests cov 92.67%; PASS after 2 fix rounds)
- [x] 2.2 — validity rename, contract-wide — done 2026-11-24 (event_from/event_to/expired_at dataclass fields, str|None defaults — never-write-time; NULL→'' bridge removed; NDJSON dual-key import w/ legacy fallback; grep-proof 12 residual hits ruled intent-satisfied; store INSERT = dumb persistence, r1 probe 15/15; 946 tests cov 92.67%; PASS after 1 fix round (ruff-only))
- [x] 2.3 — occurrences table — done 2026-11-24 (003_occurrences.sql w/ FK + COALESCE unique index; _append records provenance on both paths same-tx; exchange OccurrenceData round-trip + legacy tolerance; replay stays no-op (8 live probes); store protocol +add_occurrence/list_occurrences; 964 tests cov 92.74%; PASS first gate)
- [x] 2.4 — as_of/as_known_at recall — done 2026-11-24 (post-fusion temporal scope filter; half-open predicates w/ NULL-event_from never filtered; ExplanationRecord += predicate fields verbatim; no-arg fast path spy-proven 0 find_memory calls; survivor scores exact (r1 medium rank-drift fixed); 982 tests cov 92.79%; PASS after 1 fix round)
- [x] 2.5 — temporal args on CLI + MCP — done 2026-11-26 (recall --as-of/--as-known-at typer options + MCP mem_core_recall params threaded to search.search unchanged; --explain prints event_time_predicate/transaction_time_predicate; reviewer e2e: as-of in/out window + as-known-at reproduced against fresh tmp db; core diff empty; 985 tests cov 92.73%; PASS first gate)
- [x] 2.5.1 — LongMemEval adapter + judge tooling — done 2026-11-26 (adapter_longmemeval.py: session-level chunks w/ event_from, vocab fix + _abs→abstention, open_lmes_store wiring, idempotent ingest; judge.py: frozen prompt, FakeJudge offline default, LLMJudge opt-in glm-5.3 pin; run_eval +as-of/hybrid pseudo-variants via LocalSearch; RESULTS.md decision recorded before any run; 1054 tests cov 93.09%; PASS first gate)
- [x] 2.6 — Stage gate T — temporal eval slice — done 2026-11-27 (ENGINE: embeddinggemma-2-GGUF-UD-Q4_K_XL via Lemonade GPU, ubatch-8192 pinned server config; slice 211 q × 9,086 sessions; GATE OUTCOME: FAIL +2.2pp < +10pp threshold → Stage D CUT per pre-committed branch, recorded Phase-0-style; hybrid 0.2985 / +as_of 0.3203, 3 runs std=0, arithmetic review-verified exact; provenance: double-lmes-prefix root cause found+fixed+mutation-tested regression test, tokenizer-margin truncation 4/0-gold, invalid earlier rounds superseded; glm-5.3 reviewer PASS after 1 fix round; 1072 tests cov 88.02%; eval-only, 4 follow-up hygiene items ride 2.6.1/2.6.2)
- [x] 2.6.1 — Eval embedding persistence + throughput — done 2026-11-27 (fingerprint-keyed warm store: engine+model+sha256-corpus+schema-v3; zero-embed cache HIT proven by reviewer via lemonade_llamacpp_prompt_tokens_total delta 0 (HIT) vs +100 tokens/+2 decodes (MISS); flock-guarded persist, fresh-clone mkdir fix, call-time lock path, 100 genuine concurrency blocks reproduced; 1086 tests cov 87.94%; PASS after 2 fix rounds (correct-counter erratum + hermetic lock + counter-numbers supplement rides 2.6.2 protocol-note sync))
- [x] 2.6.2 — Runner embed-path integrity — done 2026-11-27 (fail-loud test-pinned (7 tests: 500→RuntimeError, call_count==1 no-retry); drift purged: 7782/budget-2 wording gone from shipped code, 5488/budget-4 recorded; dead `_append_supersede_note` removed; clean gate re-measurement on fixed tree: hybrid 0.2985 / +as_of 0.3203 (+2.2pp, byte-identical to 16:42Z) → Stage D CUT now rests on provenance-clean record (MISS→HIT erratum chain: MISS rebuilt corpus→50a0c4b6 cache, warm HIT delta 25,000 tokens query-side via lemonade_llamacpp_prompt_tokens_total, wall 1m13s vs 31-min MISS; Truncated:4→0 retracted w/ code-path proof); RESULTS append-only 314/0; worker mid-branch-commit + subset-run-report deviations flagged/adjudicated non-blocking; 1093 tests cov 88.03%; PASS after 2 fix rounds)
- [x] 2.6.3 — Opt-in supersedes history in MCP fetch — implemented in `59445c0`. The regression opens an undated predecessor from its successor after both recall shortlists miss it. Tests cover default fetch, traversal in both directions, cycles, dangling links and truncation.

Phase 2 landed — [PR #5](https://github.com/CuriosityBiz/mem-core/pull/5) merged 2026-12-08 (the PR-strategy notes in AGENT.md are historical as of this). The final Stage T measurement was +2.2 percentage points against a +10-point threshold. Stage D is cut. The external fixture diagnostic (#7) follows #5, then the public baseline (#6) can rebase and rerun on the merged schema.
- [x] R — rename tantu → mem-core, MCP extraction to loci — merged to `main` 2026-12-13
  ([PR #16](https://github.com/CuriosityBiz/mem-core/pull/16), squash `0e84b87`; MCP server lives in
  [CuriosityBiz/loci](https://github.com/CuriosityBiz/loci) over `mem_core.wiring`).

## Phase 3 — palaces: sharing over git ([docs/plan/2026-12-13-palaces.md](docs/plan/2026-12-13-palaces.md))

Base branch for every 3.x segment: `plan/palaces-git-sync` (PR #19, where the whole plan is implemented). Segments branch off it and merge back `--no-ff`; the phase lands on `main` when PR #19 is merged.

### Stage O — Outbox, layout, codec (no git, no LLM)

- [x] 3.1 — outbox interface (port) + SQLite implementation — done 2026-12-18 (25 outbox tests, adapter cov 97%, 547 tests cov 81.77%, ruff/mypy clean, reviewer PASS round 1; OutboxOp/OutboxRow in types.py, additive)
- [x] 3.1.1 — outbox call sites in the store — done 2026-12-18 (14 call-site tests, 1166 tests cov 87.81%, ruff/mypy clean, reviewer PASS round 1; 3 minor non-blocking notes parked in the review)
- [x] 3.1.2 — category and sub-category from the creator — done 2026-12-18 (3 tests, 1169 tests cov 87.82%, ruff/mypy clean, reviewer PASS round 1; NULL adjudicated as "two empty values")
- [x] 3.2 — palace layout (pure path functions) — done 2026-12-18 (76 layout tests cov 100%, 1245 tests cov 87.98%, ruff/mypy clean, reviewer PASS round 1; plan golden example corrected to the 30-char rule)
- [x] 3.3 — exchange record builders — done 2026-12-18 (4 public builders, exports byte-identical verified independently by the reviewer, exchange.py 999 lines, 1252 tests cov 88.00%, ruff/mypy clean, reviewer PASS round 1; note for 3.4: do not add to exchange.py)
- [x] 3.4 — palace codec and errors *contract-wide (≤4 files)* — done 2026-12-18: codec.py + errors.py pure encode/decode (memory files, manifest, occurrence lines, judgments, tombstones; no I/O, no clock, byte-deterministic LF/UTF-8, forced double-quoted header, sha256 id rule, 64 KiB MAX_TEXT_BYTES cap); PyYAML 6.0.3 promoted to direct dep + uv.lock regenerated; 84 codec tests, CI-scope suite 731 passed 28 skipped cov 88.69% ≥ 80, ruff + mypy clean, reviewer PASS round 1 (3 non-blocking nits parked: non-finite importance round-trip, duplicate header keys last-wins, error message echoes header names only)

### Stage G — Git transport, sync, CLI (no LLM)

- [x] 3.5 — configuration *contract-wide (≤4 files)* — done 2026-12-18 (SyncConfig/PalaceConfig/JudgePreset + top-level judge_presets, platformdirs user-file merge, 9 new tests, 1345 tests cov 88.40%, ruff/mypy clean, reviewer PASS round 1; uv.lock byproduct accepted)
- [x] 3.6 — palace transport and the git adapter — done 2026-12-18 (PalaceTransport port + subprocess git adapter, 23 tests, 1368 tests cov 89.22%, ruff/mypy clean, reviewer PASS round 1 on glm-5.3 (owner-approved deviation, glm-5.4 pin rejected by Orca launch env))
- [x] 3.7 — palace files — done 2026-12-18 (palace.py + 44 tests, palace.py cov 100%, 1412 tests cov 88.93%, ruff/mypy clean, reviewer PASS round 1; *.jsonl -text accepted, record at 3.12; 3 hygiene nits follow up separately: observer/memory-id validation, tmp-file sweep)
- [x] 3.8 — push — done 2026-12-18 (push engine: state + plan builder + cycle w/ bounded replay; 47 push tests, 1477 tests cov 89.28%, ruff/mypy clean; reviewer FAIL round 1 -> FIX round 1 (staging scoped to wing roots, git add -A -- paths; foreign files never committed) -> PASS round 2; edge note: project slug colliding with a foreign repo dir swept too — parked)
- [x] 3.9 — pull — done 2026-12-18 (pull.py: fetch ff, incremental paths, decode skip+count, project/topic rewrite, namespaced topics, one-batch embed+index, ack-after-durable, state head; 19 tests, CI cov 90.78%, ruff/mypy clean, reviewer PASS round 1; 3 non-blocking notes parked: crash-before-ack row window when local_project in push set, dup-memory re-embed, _read_head None-on-any-git-failure)
- [x] 3.10 — sync cycle and trigger loop — done 2026-12-18 (engine.py run_cycle + loop.py run_loop; 27 tests, 1523 tests cov 89.66%, ruff/mypy clean, reviewer PASS round 1; parked: bootstrap no production caller, global pending_count threshold, interval/backoff constants pending settings field)
- [x] 3.11 — CLI — done 2026-12-18 (mem-core sync/sync-status wired to core entries; 6 e2e real-git commands verified by reviewer; 1534 tests cov 89.84%, ruff/mypy clean, reviewer PASS round 1; --dry-run+--loop rejected exit 1 by worker decision, judged acceptable)
- [x] 3.12 — Stage G documentation — done 2026-12-18 (design.md §13 with all 12 parked lines + stack/README/AGENT/PLAN updates; documented commands verified to run by the reviewer; 1534 tests, ruff/mypy clean; reviewer PASS round 1; base-side failures confirmed env; docs-cleanup parked: design §6 port rows, README save/topics)

### Stage D — Delete (a tombstone deletes everywhere, decided §7.4)

- [x] 3.14 — vector removal on the index adapters *contract-wide (≤4 files)* — done 2026-12-18 (remove() on port + 3 adapters, FK-safe exact-scan rows delete per coordinator ruling; Lance verified with real extra; 1567 tests cov 92.02%, ruff/mypy clean, reviewer PASS round 1; note for 3.15: cover the unreachable VectorIndexError path in exact_scan forget)
- [x] 3.15 — forget — done 2026-12-18 (RelationalStore.forget + thin Storer delegate; delete-row-before-removal, strands-first tx, vector entry via port remove, unknown-id no-op, None-adapter tolerated; 10 tests, 1577 tests cov 92.07%, ruff/mypy clean, reviewer PASS round 1; 2 low notes parked: vector-removed-before-store-tx window, exact-scan error test via conn proxy)
- [x] 3.16 — tombstones — done 2026-12-18 (3 micro-turn commits: push tombstone engine 9e00ed1, pull application 96151f5, CLI forget 5a924ab; delete-to-everywhere verified with real stores A/B/fresh-C by the reviewer; FAIL round 1 -> FIX round 1 (mem-presence guard dropped, upsert plans tombstone removal, conditional staging root) -> PASS round 2; 1597 tests cov 92.07%, ruff/mypy clean)
- [x] 3.17 — judge port and fake — done 2026-12-18 (DuplicateJudge port + verdict surface in ports.py, MD5-seeded FakeJudge, invariant-7 contract verbatim; 12 tests, 1610 tests cov 92.12%, ruff/mypy clean, reviewer PASS round 1; nothing wired into run_cycle)
- [ ] 3.18 — judge adapter for an OpenAI-compatible endpoint ← NEXT

### Stage J — Judge (LLM, opt-in, gated)

- [ ] 3.19 — candidates and verdicts
- [ ] 3.20 — stage gate J — calibration and the recommended default

### Last

- [ ] 3.21 — export guard (approved 2026-12-13, §7.5)
