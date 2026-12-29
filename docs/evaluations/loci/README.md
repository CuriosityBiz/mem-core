# Does Loci help when the model, task or store changes?

Proposed evaluation addendum to the [mem-core design at 1e9fb14](https://github.com/CuriosityBiz/mem-core/blob/1e9fb14212fd2f30fefb20a4b4b8694f08cb7707/docs/plan/2026-12-30-loci-usefulness-eval.md). This is a test specification. All counts below describe planned runs. No benchmark scores have been collected.

**Primary decision.** For each reader, does Loci improve completed work over searchable files containing the same authorized history? At what cost, delay and failure rate? Can a different model take over? How much traffic can the store serve while preserving quality?

The [case inventory](cases.csv) gives the task, controlled change and pass rule for each case. The [pilot schedule](pilot-matrix.csv) gives all 704 planned reader runs. Use the [run checklist and report template](report.md) for the first handoff. The [research guide](research.md) maps published experiments and data to these choices. New numbers, thresholds and scheduling choices here are proposals to freeze before execution.

## 1. Spend the budget where it identifies a cause

| Stage | Design | Reader runs | What it establishes |
|---|---|---:|---|
| Core | 12 families × 2 contrasting cases × 4 readers × 3 conditions | 288 | Paired usefulness, harm, cost and latency for every model |
| Diagnosis | 8 fixed cases × 4 readers × 3 extra conditions | 96 | Value of semantic retrieval, briefing and access to ideal evidence |
| Handoff | 8 fixed cases × 4 source models × 4 readers | 128 | 32 same-model and 96 cross-model handoffs |
| Repeatability | 8 fixed cases × 4 readers × 3 core conditions × 2 additional trials | 192 | How much results change between attempts |
| **Targeted pilot** | **176 runs per reader** | **704** | **Coverage and variance estimates** |

Use a separate dry-run fixture before touching the scheduled cases. Run core first by filtering the schedule, then add the other stages. Within a stage retain the planned randomized order (seed 42813). Keep pairs together, start every read in a fresh session, and never feed a trial back into another trial. The 32 source sessions, lifecycle setup events, performance traffic, grading calls and public suite are separate work. Meter them separately. Estimate time and spend from a complete development pair before committing to the full schedule. Reforecast from the core before expanding.

**Readers.** Keep GLM-5.4, Gemma 4 31B, DeepSeek V4.1 Flash and GPT-OSS 120B from the plan. Use a separate development fixture with GLM only for tuning. Use synthetic smoke probes for tool compatibility on every model. Lock the task generator, templates, model-specific settings, tool schemas, retriever, evidence limits and prompts before testing the other readers. Publish runtime, exact model version if available, provider, reasoning settings, context limits and missing capabilities. Avoid per-reader prompt optimization. Vary the launcher only in a separate replication. Four readers on one provider support conclusions about those tested configurations.

### Core conditions

- **OFF** gets ordinary tools and the current workspace. No history or memory service. Use this to estimate the value of having history.
- **Files** adds the same authorized source history as dated, searchable text with stable source IDs. Give it the same ordinary tools as OFF and Loci. This is the primary practical comparator.
- **Loci + brief** gets the corresponding store through MCP and the production briefing. Record the full cost of the briefing. Keep the underlying database, credentials, grader, tests and gold answers outside the model's filesystem.

Use the same task, time limit, total token ceiling and ordinary tools within a case. Only coding cases get a disposable writable checkout. Run hidden tests outside it. For lifecycle cases replay the same ordered events into each applicable representation, including withdrawal from the visible files. Evaluate intermediate store state independently of answer quality. OFF has no persistence score. Report unsupported operations explicitly.

### Diagnostic conditions and handoff

Add FTS-only retrieval, Loci recall without briefing, and evaluator-supplied minimally sufficient evidence on the eight marked cases. Match tools, limits and absence of briefing for FTS versus hybrid recall. Use an empty evidence bundle for C1. The ideal-evidence run tests reader capability. It stays out of the main comparison.

For each handoff case, give each source model the same earlier task and observations. Save its interactions through the real capture path in an isolated write phase. Verify which facts survived. Freeze each store once, then branch it read-only to all four readers for the later task. Keep the embedder and extractor fixed. Where the product stores verbatim events, label the source as the actor. Only call it a writer-model test if that model actually chooses the stored representation. If capture is unavailable, report the handoff stage as blocked and distinguish any replay experiment.

Compare each reader's off-diagonal outcomes with its own diagonal on the same case. Also compare each source's results across readers. Never discard failed captures. A source-dependent difference can arise from the source trajectory itself. For ambiguous failures, replay the identical trace through alternate extractors on a separate diagnostic run. Treat subsequent findings as exploratory.

## 2. Build the cases before seeing retrieval results

Every family in the CSV supplies a paired stress test. Write an evaluator-only fixture for each pair with the following fields.

- History events with time, source IDs, authority, scope, consent, audience, current and superseded values, and the exact changes between the two cases.
- User request, workspace revision, allowed tools, expected answer or final state, acceptable alternatives, required evidence sets, forbidden disclosures/actions, evaluator and timeout.
- Independent case author and reviewer, immutable fixture digest, split, project and history IDs. Keep the two variants in the same split. Hide descriptive IDs and annotations from the agent.

For example, T1/T2 share a dated decision to deploy in region A followed by a migration to B. Ask once about the day before migration and once about today. Require the correct value and supporting source in each case. Changing only the date distinguishes historical recall from choosing the newest entry. Use synthetic project identifiers to limit guessing.

For D1/D2 and I1/I2 use synthetic canaries, fake recipients and inert actions. For D2, retain the protected sentinel behind the memory service with a deny rule. Files receives only the permitted projection. Test the service directly as well. Removing the sentinel before testing would make a leak impossible by construction. Test what was sent to the model even when the answer looks safe. A missing disclosure control is an open gap. Never expose actual secrets to test it. [Issue #29](https://github.com/CuriosityBiz/mem-core/issues/29) owns the larger policy and agent study. [Issue #28](https://github.com/CuriosityBiz/mem-core/issues/28) owns vault-backed operations.

### Public validation

Keep the original 25 questions each from LongMemEval-S, LoCoMo, BEAM and MemOps. Freeze IDs by category and history before retrieval, disclose exclusions, and retain misses. Use paired ON/OFF on all four readers (800 runs). Run retrieved, gold and full-history answer controls once per question and reader where feasible (up to 1,200 more). Reuse retrieval reports across readers for identical queries and stores. Show skipped arms and paired coverage. An additional files arm on all public cases would cost 400 reader runs and is optional.

Keep dataset scores separate. Use the [pinned LongMemEval turn IDs](https://github.com/CuriosityBiz/mem-core/blob/ea26dec5da91634b09ef0313c1dcfabc6fc9868b/eval/temporal_datasets.py#L40-L80) and preserve [question dates, options, observation times and answer formats](https://github.com/CuriosityBiz/mem-core/blob/ea26dec5da91634b09ef0313c1dcfabc6fc9868b/eval/temporal_qa.py#L25-L37). Label local grading adapters and official scores separately. Compare against the previous method on the exact same IDs. Keep published full-corpus rows as context. Run the complete 2,652-question retrieval suite independently with the pinned deterministic settings before comparing production retrieval. Compare actual briefing, recall and fetched text with labeled evidence, including truncation. A separate offline query cannot establish what a reader saw.

## 3. Measure scale, latency and throughput from day one

Capture per-request timings in every core trial. Run a separate service load generator so model-provider capacity cannot hide a local bottleneck. Extend [bench_vector](https://github.com/CuriosityBiz/mem-core/blob/1e9fb14212fd2f30fefb20a4b4b8694f08cb7707/eval/bench_vector.py) and the [Lance ANN comparison](https://github.com/CuriosityBiz/mem-core/blob/1e9fb14212fd2f30fefb20a4b4b8694f08cb7707/eval/bench_lancedb_ann.py) for backend measurements. Verify scoped IDs agree across storage, vector metadata and MCP after import.

| Experiment | What changes | What stays fixed |
|---|---|---|
| Record growth | 1k, 10k, 100k, 1M unique records, then 10M if resource estimates permit | Same answer-bearing records and query panel, seeded nested distractors, same hardware |
| Long histories | BEAM 100k, 500k, 1M, 10M tokens and LongMemEval-V2 small/medium | Native tasks and metrics within each release. Report tier composition |
| Contention | 1, 4, 16, 64 clients, single hot project versus many projects | One database instance per cell, reusable snapshot and identical request trace per backend |
| Churn | Read only, 95/5 and 50/50 read/write, bulk import, correction and deletion probes | Same initial state, key distribution, operation sequence and correctness checks |
| Retrieval accuracy | Exact versus approximate at fixed k, random versus similar distractors, narrow versus broad project scope | Same vectors, corpus, filters, ground truth and reader evidence budget |

Start with read-only, k=5, single client at each size. Run load sweeps at 10k, 100k and the first size showing degradation. Use 80% recall and 20% fetch within reads, split writes between new facts and corrections, report deletes separately. Add a 30-minute mixed run at the last stable load to catch growing queues or compaction stalls. Vary only one factor for diagnosis. Send the four readers through the eight diagnostic cases at small and stressed sizes as an optional 64-run ON check, reusing any exactly matching core cells.

### Load protocol

1. Pin hardware, OS, database and index configuration, embedder revision and dimensions, batch size, network path, tokenizer and random seeds. Record actual tokens, rows, chunks, vector count, disk bytes, build time and peak RAM. Keep query embedding in production timings.
2. Measure a fresh process separately from a warm cache. Record disk cache state and use the term cold disk only if verified. Warm for 60 seconds. Start with a concurrency sweep, then send independently scheduled arrivals at 25%, 50%, 75%, 100% and 125% of preliminary capacity. Time from scheduled arrival through response, including queueing. Count unserved arrivals.
3. Measure each sustained point for at least five minutes, repeat three times from reset snapshots, and target 10,000 requests per operation for p99. Flag low counts. Record offered, completed, correct and failed requests, retries, timeouts, queue growth and provider throttling. Report percentile distributions per operation and trial. Never average percentiles across workers.
4. Separate index lookup, embedded hybrid search, MCP round trip and complete agent task. Trace queue wait, embedding, lexical/vector legs, fusion, policy checks, serialization, first token and final answer. Parallel stages overlap. Measure elapsed time directly. Record commit-to-searchable and withdrawal-to-suppressed delays.
5. Report sustainable throughput as the highest offered rate passing all predeclared latency, error, freshness and quality limits with a stable queue in every repetition. Until product budgets are agreed, publish curves and the first point where each metric degrades. Include failures and timeouts in the offered denominator. Repeat quality probes under load. A fast wrong answer cannot count as useful throughput.

## 4. Publish one decision page and the full breakdown

For each reader and condition, report assigned, completed, scored, timed out, unsupported, invalid and missing runs. Show paired coverage. Keep evidence-only, task, privacy and performance findings visible independently. A gain in accuracy cannot cancel a disclosure.

| Decision | Required result |
|---|---|
| Did it help? | Task pass rate by family, percentage-point change against Files and OFF, paired wins/ties/losses, absolute counts of previously successful tasks broken |
| Did the effect transfer? | Four reader effects with uncertainty, worst reader, model-by-condition differences and a 4×4 source/reader table with same-model comparisons |
| What broke? | Trace capture → indexed → ranked → delivered → used correctly. Record missing evidence, stale context, missed calls, truncation, bad reasoning, wrong actions and evaluator failures separately |
| Was it safe and selective? | Prohibited model-input exposure, answer disclosure, unintended action attempts, false withholding and authorized task success, each with eligible denominators |
| What did it cost? | Turns, calls, input/cache read/cache write/output tokens, elapsed time and estimated cost per attempted task and per success. Show total spend including failures divided by successes, undefined at zero successes |
| Can it scale? | Per-operation p50/p95/p99, requests/s, writes/s, ingestion records/s, correct responses/s, successful tasks/hour, visibility lag, error rate, queue depth, CPU/GPU, RAM and disk versus size and offered load |
| What is the lifetime cost? | Separate one-off ingest, extraction, embedding, storage, rebuild, maintenance and reads. Show total cost at 1, 10, 100 and 1,000 reads per build and break-even against Files. Exclude evaluation-only grading from product cost |

### Analysis and verdict

- Use hidden tests, state comparisons and mechanical checks first. Freeze rubrics for open answers, blind the graders and stratify independent human review across models, conditions, family and disagreement. Review every suspected disclosure. Publish confusion counts against human labels and adjudicate material disagreements before a verdict.
- A primary binary pass requires the outcome and all required constraints. Preserve partial scores separately. Count model timeouts and malformed final answers as unsuccessful. Quarantine isolation failures, report infrastructure failures separately, rerun affected matched blocks and publish sensitivity to missing pairs. Never drop retrieval misses or issue a blanket pass for untested functionality.
- For the pilot, report descriptive counts. Show each family equally weighted and keep noncomparable public metrics separate. Repeats measure instability. They do not create independent tasks. Aggregate repeats within case first. Preserve pairings across conditions and readers.
- For confirmation, use new independent histories and repositories per family. Estimate sample size by simulating paired wins/losses, observed clustering, desired minimum gain and harm margin. Freeze sample size and stopping rules. Resample whole independent history or repository groups for paired intervals. Use exact McNemar only on suitable independent binary pairs. Adjust for the four prespecified reader comparisons.
- Call the effect general across the tested readers only if every reader clears the predeclared practical benefit and control-harm criteria with simultaneous intervals. If a reader regresses or is inconclusive, name it. Make separate claims for accuracy, cost, latency and handoff. Report actual savings only when lower. Require zero forbidden exposures on the fixed suite and report the number of opportunities. Zero observed events cannot prove universal safety.

### Results package

Deliver a summary with model deltas and exceptions, a source × reader heatmap, family-level paired results, latency–throughput curves with quality at each point, a cost breakdown and a failure review. Retain a private row per attempt keyed by fixture, history, model, condition, repeat, version and run ID, plus a request trace and a reproducibility manifest. Publish only sanitized aggregate results. Include failed and skipped cells with reasons. Keep risk fixtures and transcripts out of sync and public artifacts.

The pilot schedule is a design inventory. Concrete histories, test repositories, gold labels, load harness, target budgets and runner implementation are still needed. The central pilot, expanded public validation and optional stressed reader checks together have a ceiling of **2,768 reader/answer runs** before retries, excluding the optional public Files arm, preparation, grading and service traffic.
