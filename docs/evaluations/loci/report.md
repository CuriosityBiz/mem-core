# Run checklist and report template

Use this as the first results comment. Leave unmeasured values explicitly marked pending, unsupported or invalid. A result should be traceable to an immutable batch manifest and a private per-attempt record. Do not publish raw histories or transcripts.

## Before spending model calls

1. **Fixtures and comparators.** Record the fixture and checkout digests. Confirm Files and Loci have access to the same authorized facts and current workspace. Verify OFF cannot see history. The target and hidden test patch stay evaluator-only. Do not select cases by retrieval rank or whether a particular model wins.
2. **Isolation.** Keep database files and service credentials outside agent mounts. Confirm no raw model key is accessible through ordinary tools. Enforce allowed outbound destinations and use synthetic or approved public data only. Fail closed on isolation errors. Check immutable inputs separately from expected output, logs, session changes and disposable coding edits.
3. **Parity.** Confirm each tool is actually available in its intended condition. Check scoped search results through the vector index, hybrid search and MCP on a sentinel. Changing only the project field in the relational tables can leave [vector scope metadata](https://github.com/CuriosityBiz/mem-core/blob/1e9fb14212fd2f30fefb20a4b4b8694f08cb7707/src/mem_core/vector/sqlite_vec_index.py#L606-L634) stale. Trace notes delivered to the agent and flag truncation. Check V2 and original LongMemEval data adapters separately.
4. **Instrumentation.** Reconcile provider usage with the event stream on a known trace, including retries, cache hits and compaction. Use a monotonic external timer through startup, briefing and final response. Capture time to first token and tool durations separately. Confirm both a forced timeout and a failed request appear in the denominators.
5. **Freeze.** Save the planned cell IDs, randomization, trial count, model versions, settings, limits, grading rubric, practical margins, resource ceilings and stopping rules. Check availability of all readers and avoid substituting one without documenting a new experiment.

## Suggested milestones

| Checkpoint | Run | Return before expanding |
|---|---|---|
| 0 | Offline scorer replay, sandbox tests, one separate two-case development pair on GLM across three conditions | Six traces, grader check, predicted cost and timing, any unresolved capability |
| 1 | Filter the schedule to core. Run a 1k and 10k service smoke test alongside the pilot on separate resources | 288 assigned outcome rows, paired wins and losses, bottleneck and first latency/throughput table |
| 2 | Add diagnosis, handoff and repeat rows. Use independent snapshots | 416 further assigned rows, evidence-delivery breakdown, transfer matrix and instability |
| 3 | Validate the public scorecard and matched public answers. Run the scale sweeps independently | Native metrics, matched coverage, saturation point and resource curve |
| 4 | Preregister a fresh confirmatory set from the pilot variance | Independent data, frozen margins, sample-size rationale and bounded claims |

Stop the affected stage on isolation failures, invalid fixture labels, mismatched stores or compromised graders. Keep an audit trail of replacements. Product failures, including misses and timeouts, remain scored.

## Results to fill in

**Batch** — version, date, hardware, loader pins, model and host versions, pricing date, planned versus actual spend and scope deviations.

**Decision** — Which readers benefit, at what load, with which limitations? Name the first regression and the largest tested working configuration. Mark the pilot exploratory.

| Reader | Eligible pairs / assigned | OFF pass | Files pass | Loci pass | Loci − Files, pp | Wins / ties / losses | Cost per pass | Median task time | Prohibited exposures / opportunities |
|---|---|---|---|---|---|---|---|---|---|
| GLM-5.4 | pending | — | — | — | — | — | — | — | — |
| Gemma 4 31B | pending | — | — | — | — | — | — | — | — |
| DeepSeek V4.1 Flash | pending | — | — | — | — | — | — | — | — |
| GPT-OSS 120B | pending | — | — | — | — | — | — | — | — |

Give each condition its own cost and latency in the detailed table. Include cluster-aware uncertainty where supported. Add one row per reader × family × condition with exact numerators and denominators. Show turns, usage, latency, false assertions, abstentions, unsupported behaviors and errors by type.

| Source ↓ / reader → | GLM | Gemma | DeepSeek | GPT-OSS |
|---|---|---|---|---|
| GLM | — | — | — | — |
| Gemma | — | — | — | — |
| DeepSeek | — | — | — | — |
| GPT-OSS | — | — | — | — |

Each matrix cell has eight assigned tasks. Report passes out of eight and matched changes versus the same reader's diagonal. Alongside the matrix report how many source sessions captured the necessary evidence, how often it reached the reader, and how often the task succeeded. Mark evidence unavailable where source IDs cannot be resolved.

| Backend / size / mix / operation | Clients | Offered/s | Completed/s | Correct/s | p50/p95/p99 ms | Errors / offered | Freshness p95 | Quality | RAM / disk |
|---|---|---|---|---|---|---|---|---|---|
| pending | — | — | — | — | — | — | — | — | — |

**Metric definitions**

- Paired benefit in percentage points = 100 × (wins − losses) / comparable pairs for binary outcomes. Give the absolute number of baseline passes lost and the fraction lost among baseline passes.
- Correct throughput = requests passing the operation-specific correctness test within deadline / measured seconds. Use adjudicated probes for quality if the load stream is unlabeled and report probe coverage separately. Never count unlabeled operations as verified correct.
- Net savings per attempt = comparator mean cost minus Loci mean cost. Cost per pass uses all attempts in an arm. Report missing prices separately. Do not substitute zeros.
- For a fixed history, amortized cost per read at N uses = (build + updates + storage during the interval) / N + mean read-and-answer cost. Compare both arms at the same N and interval.
- Publish separate per-dataset answer metrics, evidence metrics and skipped counts. Include failure examples using sanitized fixture IDs, competing explanations, proposed fixes and a replay plan.

**Archive privately** — attempt IDs, versioned prompts, seeds, source snapshots, stage timings, ranked IDs, IDs delivered, grading decisions and error logs. Separate untrusted data from instructions and redact before any export.
