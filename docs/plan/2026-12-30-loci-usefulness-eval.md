# Plan — loci usefulness evaluation (DESIGN only, no eval code yet)

Date: 2026-12-30 · Status: DESIGN, awaiting owner review in chat · Branch: `nkanish2002/loci-eval-design` (off `main` @ `8bfe6f6`)

Goal (owner): evaluate loci + mem-core's usefulness versus not using it, on three axes — **speed** (turns to final response), **accuracy**, and **token saving** — with a design that is model-agnostic (Ollama models: `ollama-cloud/glm-5.4` primary, then `gemma4:31b`, `deepseek-v4.1-flash` and `gpt-oss:120b`) and extendable to claude and codex launched through Orca.

The evaluation has two axes from the start. The **agentic axis** asks whether an agent with memory does better than the same agent without it (§1, §2). The **retrieval-quality axis** asks whether the memory system returns the labeled evidence for a question, and it is measured with the public-dataset benchmark that already exists in mem-core issues #6 and #7 (§3). The two join on the question: the same public question is scored once as evidence and once as a final answer.

Everything below was checked read-only against the real seams on this machine (pi 1.6.0, the `orca` CLI, the `orca-loci-memory` extension, the loci MCP server, the live store schema, the PR heads of issues #6 and #7, `bubblewrap` 0.12.0, rootless `podman` 5.8.11 on a SELinux-enforcing host). Where a seam is assumed rather than verified, the text says so and names the fallback.

---

## 1. Goal and acceptance question

**Acceptance question:** does loci reduce turns/tokens and raise accuracy on memory-answer tasks, without hurting the control set?

Answer with a paired A/B experiment: the same task runs under two conditions with the same model, in randomized order, from a fresh session each time, each run in its own hermetic sandbox (§4.2).

- **Memory ON:** the loci MCP tools (`loci_recall`, `loci_fetch`, `loci_status`) are declared, the loci usage rules are appended to the system prompt, and (arm `on-brief`) the real `orca-loci-memory` session briefing is injected against the run's sandbox store.
- **Memory OFF:** no MCP server, no memory skills, no loci extension; the stock pi coding system prompt. The ordinary file tools (`read`, `bash`) stay in both arms.

Decision for the owner (default taken here): the task text says OFF has "no tools". Not using loci means an ordinary agent without memory, and that agent still has its normal file tools — without them the control tasks cannot be answered at all. So OFF keeps `read` + `bash` and differs from ON only in memory. An optional third arm `off-strict` (no tools at all) measures how much of any saving comes from tools rather than memory; it is not part of the pilot.

Three task subsets feed the experiment (§5):

- **M — memory-answer tasks:** the answer lives only in the sandbox store. Memory should help here.
- **C — control tasks:** the answer lives in a pinned read-only checkout and not in the store. Memory should not help here; the subset measures the harm of recall noise.
- **P — public-dataset questions (bridge row):** 100 questions drawn from the public retrieval benchmark (§3), run through the same agent cells so that one question yields both an evidence score and a graded final answer.

**Pass thresholds** (pre-registered; primary metrics in §2). The thresholds apply to the store-derived M and C subsets; the P bridge row is reported against the published scorecard and the benchmark's own answer arms and carries no pass threshold in the pilot.

| Subset | Metric | Pass condition |
|---|---|---|
| Memory-answer (M) | Accuracy (ON − OFF) | ≥ +0.30 absolute, paired bootstrap 95% CI excludes 0 |
| Memory-answer (M) | Turns to final (completions) | median ON ≤ median OFF − 1, or ≥ 25% fewer completions |
| Memory-answer (M) | Billed input tokens | ON ≤ OFF × 1.10 (briefing and recall output included) |
| Control (C) | Accuracy (ON − OFF) | ≥ −0.05 (non-inferiority; one-sided 90% lower bound > −0.10) |
| Control (C) | Turns, tokens | Δturns ≤ +0.5 mean, Δtokens ≤ +15% mean |
| Any | Store integrity | zero runs with a changed sandbox store fingerprint |
| Any | Isolation | zero runs with a sandbox violation (§4.4) |

The C subset is the harm-of-recall-noise measure: the answer is in the pinned checkout and not in the store, so recall can only add noise and cost. A run that modifies the sandbox store or the checkout, or that reaches a file outside its sandbox, is a protocol violation and is invalid, not scored.

## 2. Metrics — concrete instruments

All instruments on the agentic axis read the pi session JSONL of the run (§6, seam S1). Every run produces exactly one transcript file; the parser is deterministic Python with no model calls.

**Turn (primary speed metric).** One turn = one assistant message persisted in the session's active branch = one model completion (a `message` entry with `message.role == "assistant"` and a terminal `stopReason`). pi's own definition matches: one `turn_start … turn_end` = "one assistant response plus any tool calls and tool results produced by that response". Turns to final response **T** = the count of assistant messages between the task's user message and `agent_settled`. Secondary: **K** = tool calls = count of `toolCall` content blocks in those assistant messages (= count of `toolResult` messages); **wall-clock** = `agent_settled` entry timestamp minus the user message entry timestamp (ISO strings in the JSONL) and tool time = Σ `durationMs` of `tool_execution_end` events. Retries (`agent_end` with `willRetry`) and overflow recoveries persist assistant messages and count as turns; a run hitting the cap (§7) is scored T = cap.

**Tokens.** pi persists a `Usage` block on every assistant message: `{input, output, cacheRead, cacheWrite, reasoning, totalTokens, cost}`; the same shape appears on `type: "usage"` entries (non-message model calls such as cache warming), on compaction summaries, and on tool results that did nested model work. Measured per run:

- `in_uncached` = Σ `usage.input` over assistant messages + usage entries + compaction usage
- `cached_in` = Σ `usage.cacheRead` (same scope); reported separately as a count and as a fraction of billed input
- `in_billed` = `in_uncached` + `cached_in` + Σ `cacheWrite` — the provider-billed prompt tokens; pi reports `input` as the uncached part (verified on this machine: glm-5.4 via ollama-cloud showed `input 2260, cacheRead 11584` on the second completion, so the cache is real and reported)
- `out` = Σ `usage.output` (`reasoning` is already inside `output`; never added twice)
- `nested_out` = tool-result `usage` (reported, not part of the agent's own usage)

Token saving = `in_billed(ON) − in_billed(OFF)` per pair, also reported as `out`. A provider that reports `cacheRead: 0` on every completion is recorded as "cache not reported", never as "no cache".

**Accuracy.** The final answer is the text of the last assistant message with `stopReason == "stop"` before `agent_settled`; the task prompt forces the line `Answer:` (or exactly `UNKNOWN`). Two graders, one per kind of question:

1. **Store-derived questions (M, C) — generic rubric grader.** One fixed strong model, pinned to `ollama-cloud/glm-5.4` (the repo's reviewer pin), temperature 0, one call per answer, frozen rubric stored in the repo like `eval/judge.py`'s template. Blind: the grader sees `{question, gold_answer, candidate_answer}` — never the condition, the transcript, or the memory text. Verdict fields: `score ∈ {1, 0.5, 0}` (0.5 only for multi-part golds with one part missing), `abstained: bool` (the answer says it cannot determine the answer), `hallucinated: bool` (confident and wrong). Subset accuracy = mean score; hallucination rate and abstention rate are reported beside it. On M and C, abstaining scores 0 against gold.
2. **Public-dataset questions (P) — the dataset's own grader**, vendored from the benchmark (§3.4): LongMemEval binary judge, LoCoMo Porter-stemmed token F1 (mechanical), BEAM and MemOps rubric judges. The generic rubric is never applied to P and the dataset graders are never applied to M or C; the two accuracy columns are not pooled.

Beside the grader, a mechanical check: every M gold answer carries an identifier or number copied from its source memory (§5); its presence in the candidate is a string test and is reported as `id_hit`. Agreement estimate: a random 10% of answers are graded a second time by `ollama-cloud/gemma4:31b`; the two graders' agreement is reported, the pinned glm-5.4 verdict is the one scored. Grader tokens are counted in the report's cost table and never inside the agent's token saving.

**Cost proxy.** Per run: `{model, in_uncached, cached_in, out} × price row`. The price table is a checked-in `pricing.json` snapshot of `models.dev` (provider `ollama-cloud`, USD per 1M tokens) with a snapshot date; the driver refuses to score cost when a model is missing from the table. Snapshot pulled 2026-12-29: glm-5.4 input 1.40 / output 4.40 / cache-read 0.26; glm-5.3-flash 0.15 / 0.50 / 0.03; gemma4:31b 0.14 / 0.40 / 0.05; deepseek-v4.1-flash 0.15 / 0.60 / 0.003; gpt-oss:120b 0.15 / 0.60 / 0.014; kimi-k2.6 0.95 / 4.00 / 0.16. The cost column is an estimate from tokens, not a bill.

**Recall usage (process metric).** Counts of `loci_recall`, `loci_fetch` calls (by `toolName` on `toolResult` entries) and of briefed memory ids (the `custom_message` entry with `customType == "loci-memory-brief"` carries `details.ids`). Whether the gold memory id was briefed or recalled lets the report split M results into "memory reached" and "memory never reached" — the difference between a retrieval failure and a usage failure.

**Retrieval-quality metrics (retrieval axis).** Measured with the benchmark's shared scorer (§3.3) on the same questions: Hit@k (share of questions with any gold evidence in the scored prefix), Fractional Recall@k (mean share of each question's distinct gold evidence found), All-evidence@k (share of questions with every gold id in the prefix), each at k = 3, 5 and 10 under the evidence budget; native recall@3 and MRR; a `labeled_window_diagnostic` count; and a retrieval-latency row (warm p50/p95 of native k=5 calls, §3.3).

## 3. The retrieval-quality axis — the public-dataset benchmark from issues #6 and #7

### 3.1 Sources and pins

Owner direction: integrate what exists rather than rebuild it. The retrieval axis is built on the benchmark that already exists, adopted with attribution at pinned revisions.

Sources read in full: mem-core issues [#6](https://github.com/CuriosityBiz/mem-core/issues/6) "Benchmark the temporal retrieval baseline" and [#7](https://github.com/CuriosityBiz/mem-core/issues/7) "Measure native Phase 2 temporal filters off and on" (bodies and every comment, including the maintainer reviews of 2026-11-27 and 2026-12-09), the two linked assets at the memAI pins the issues cite — [`eval/TEMPORAL_BENCHMARK.md` and `eval/temporal_scoring.py` at `88ae689`](https://github.com/Bowenislandsong/memAI/blob/88ae689/eval/temporal_scoring.py) for #6 and [`eval/temporal_scoring.py` at `87898f6`](https://github.com/Bowenislandsong/memAI/blob/87898f6dc458012bf4c4c39986020b3268e20012/eval/temporal_scoring.py) for #7 — and the [Stage T gate record](https://github.com/nkanish2002/tantu/blob/07d34dd/eval/RESULTS.md#L2258-L2293) (`eval/RESULTS.md` at `07d34dd`; the repository was renamed tantu → mem-core, so `github.com/nkanish2002/tantu/...` URLs still resolve through GitHub's redirect).

**Pin note (verified 2026-12-29).** The fork repository `Bowenislandsong/memAI` answers 404 to anonymous and authenticated GitHub API calls today, so the memAI blob pins cannot be fetched directly. Both issues are open, unmerged pull requests on mem-core, and GitHub keeps their heads on the base repository: `refs/pull/6/head` = `ea26dec5da91634b09ef0313c1dcfabc6fc9868b` (18 files, 2,989 insertions) and `refs/pull/7/head` = `61471618cebd0d897c269cc9853e16a86b09b820` (5 files). The files were read from those two heads with `git fetch origin refs/pull/6/head:refs/remotes/pr/6` and `refs/pull/7/head:refs/remotes/pr/7`; they are the pins the BUILD phase vendors from (§6, seam S8). Both PR trees are still the pre-rename layout (`src/tantu_core`, package `tantu-mem`), which main replaced with `src/mem_core`. Naming note: `tantu_core` and `tantu-mem` are the pre-rename names; the package rename of issue #16 (merged 2026-12-13) made them `mem_core` and `mem-core`, and the repository redirect followed. In this plan's own sentences the package is `mem_core`; the historical names appear only where the pinned trees are described. The maintainer's last review holds both open pending rebase, verification and scorer consolidation (#5 → #7 → #6). The design adopts their content at the pinned heads; it does not wait for the merge.

### 3.2 What the benchmark supplies

- **2,652 eligible public questions with gold evidence ids**, from four pinned public datasets, and 34 unresolved labels excluded from scoring: LongMemEval-S cleaned 177 scored / 22 unresolved (temporal-reasoning and knowledge-update, evidence unit = session); LoCoMo-10 320 / 1 (category 2 temporal, evidence unit = dialogue turn); BEAM 100K 157 / 3 (temporal reasoning, knowledge update, event ordering, contradiction resolution; evidence unit = chat message); MemOps longitudinal 1,998 / 8 (provenance turns across six probe categories). Inputs, licenses and SHA-256 pins are tabulated in `eval/TEMPORAL_BENCHMARK.md` and repeated in §5.3 (LongMemEval MIT, LoCoMo CC BY-NC 4.0, BEAM CC BY-SA 4.0, MemOps MIT).
- **One deterministic scorer**, `eval.temporal_scoring.score_histories`, imported by both runners: native top 10 queried once, ranked prefixes scored at 3, 5 and 10 under a literal-text `cl100k_base` budget of 4,096 tokens for public data (128 for the seven hand-labeled fixtures), reporting Hit@k, Fractional Recall@k and All-evidence@k, macro-averaged over completely labeled questions, plus native recall@3/MRR and a `labeled_window_diagnostic` counter.
- **A published scorecard to preserve** (full deterministic Linux run, fake 384-dim vectors, unfiltered hybrid sqlite-vec + FTS5 + RRF k=61; the hosted run covered all 2,652 questions and the seven fixtures in 3 minutes 3 seconds):

| Full deterministic scorecard | Scored / unresolved | Hit / fractional recall / all @3 | @5 | @10 |
|---|---:|---:|---:|---:|
| LongMemEval-S | 177 / 22 | 60.45% / 35.35% / 11.86% | 80.79% / 57.12% / 35.59% | 89.27% / 77.29% / 66.67% |
| LoCoMo-10 | 320 / 1 | 31.25% / 28.72% / 26.88% | 42.50% / 39.82% / 37.81% | 54.69% / 51.59% / 48.75% |
| BEAM 100K | 157 / 3 | 35.67% / 19.65% / 5.10% | 51.59% / 29.86% / 10.83% | 63.06% / 41.98% / 24.20% |
| MemOps longitudinal | 1,998 / 8 | 31.58% / 11.75% / 2.05% | 44.89% / 17.57% / 3.50% | 65.17% / 28.93% / 7.56% |

  One LoCoMo question (`conv-42:65`) ranked a different third result on macOS and Linux (`D2:20` against `D29:2`); the gold turn `D27:1` missed the native top three in both rankings and every scorecard cutoff agreed, so the published rows are stable across the two platforms.
- **Matched raw top-five rows against the published ModelBrain 0.6.8 baseline** (same question ids, gold ids and distinct-record uncapped top five, reconstructed with the pinned formatter conventions): BEAM 100K 126 held-out questions 66.67% / 22.22% hit / all against 74.60% / 38.89%; LoCoMo-10 1,145 held-out turns 58.08% / 47.42% against 81.05% / 66.90%; LongMemEval-S 12-question session pilot 91.67% / 66.67% against 100.00% / 75.00%; MemOps pending (its paper measures judged answers and operations).
- **A warm-timing protocol**: p50 (median) and p95 (nearest rank) over two passes of native k=5 calls per joined question id, each call including query embedding, vec0 and FTS5 retrieval and RRF, after a warming search, excluding ingestion and answer generation; pinned MiniLM on a 10-core Apple M4 CPU (BEAM 5.15/7.29 ms, LoCoMo 4.40/5.41 ms, LongMemEval 4.52/5.15 ms p50/p95), with identical rankings in both passes.
- **An opt-in answer stage** (`eval/temporal_qa.py`): retrieved, gold and full-history arms generated from one retrieval report with the same answer model and settings, per-dataset graders (LongMemEval binary judge, LoCoMo Porter-stemmed token F1, BEAM and MemOps rubric judges), and export for the datasets' official graders.
- **Scale references**: a 115-question MiniLM pilot that reproduced the archived per-question results and both warm top-five rankings; the 211-question Stage T run (hybrid recall@3 0.2985 → +as_of 0.3203, +2.2 pp against the +10 pp threshold, FAIL, Stage D cut); and the seven-question filters-off/on fixture diagnostic (384-dimensional deterministic vectors, 128-token budget: native top-3 recall 6/7 in both modes, MRR 0.571 → 0.690, labeled out-of-window hits 9 → 0, budgeted top-10 ranking 4/7 → 6/7 at cutoffs 3 and 5 and 5/7 → 6/7 at cutoff 10).

### 3.3 How the two efforts compose

The benchmark harness measures **retrieval quality** at scale, with no agent in the loop: public conversations, gold evidence ids, a fixed token budget, a deterministic scorecard. The A/B usefulness eval of §1–§2 measures **agentic usefulness**: an agent answering a question with memory on or off, counted in completions, tokens and graded answers. They join on the question. Each public question is scored twice:

1. **Evidence row (retrieval axis).** The question's gold ids are looked up in the ranked ids that the memory system returns for the question, under the shared scorecard. Adopted unchanged, so every row we publish is comparable with the four published rows above.
2. **Answer row (agentic axis).** The same question goes to the agent through the same `eval run --model --task --condition on|off` cell as the M and C subsets; the final answer is graded by the dataset's own grader (§2), and turns, tokens and wall-clock are measured as in §2.

Report layout: one table per axis. The evidence table keeps the published scorecard format exactly (dataset | scored / unresolved | @3 | @5 | @10) and quotes the published rows beside ours; the answer table uses the paired format (ON − OFF) of §7 with the dataset grader in a column. The two axes answer different questions and are never merged into one number: a system can score 89% hit@10 on LongMemEval-S and still produce wrong answers when the agent mishandles the evidence, and the reverse.

### 3.4 Adopted versus adapted

| Item | Decision | Why / what changes |
|---|---|---|
| `temporal_fixtures.py` (`Evidence`, `History`, `Question`), `temporal_datasets.py` loaders, the pinned public input table | **Adopted**, vendored with attribution at the pinned PR head | Zero `tantu_core` (= `mem_core` before the rename) imports in the loaders; pins, licenses and formatter conventions travel with the files |
| `score`, `scorecard_at_k`, `_report_scorecard`, the constants (`SCORECARD_CUTOFFS` 3/5/10, `PUBLIC_BUDGET` 4,096, `FIXTURE_BUDGET` 128, `RRF_K` 61), the scorecard table format | **Adopted** verbatim | Pure functions over ranked ids, costs and a budget; the test oracle reproduces the four published scorecards in fake mode |
| `score_histories` | **Adapted** into `eval/usefulness/scorecard.py` | It imports `tantu_core` (= `mem_core` before the rename) seven times (pre-rename package, unmerged); the vendored copy calls `mem_core.wiring.build_store` and `mem_core.search.LocalSearch` on the sandbox store with the loci embedding preset, so the evidence row measures the same engine the agent's `loci_recall` calls |
| One fresh index per history in a temporary directory | **Adapted**: one sandbox store per run, one `project` per history | loci is one shared store; `loci_recall` takes a `project` scope, and the briefing scopes by the workspace directory name, so each history gets its own project slug and workspace directory; the in-process scorecard filters the same way |
| 4,096-token budget | **Adopted for evidence rows only** | An agent has no evidence cap; the evidence table reports both the budgeted prefix (comparable) and the unbudgeted native-k row (what the agent actually saw) |
| Embedder (published rows: fake 384-dim deterministic; pilot: MiniLM) | **Adapted**: three rows | `provider="fake"` through the MCP server reproduces the fixture convention; `all-MiniLM-L6-v2` (an existing mem-core preset) makes our row comparable with the MiniLM pilot; `lemonade-embed` (Qwen3-Embedding-0.6B-GGUF) is the production row the agent uses |
| Warm timing (p50/p95, native k=5, two passes) | **Adopted** as the retrieval-latency row | It measures the memory lookup only (milliseconds); it is reported beside agent wall-clock as its lookup component, never compared with it directly |
| Answer arms (`retrieved`, `gold`, `full`) and per-dataset graders | **Adopted** for the bridge row | The agent's ON answer is one more arm beside the benchmark's three; the dataset graders replace the generic glm-5.4 rubric for public questions, which stays for M and C |
| `RESULTS.md` as an append-only gate ledger | **Adopted** the boundary | Usefulness rows live in their own note (`eval/USEFULNESS.md`), with at most a pointer in `RESULTS.md`; no gate claims |
| Time filters | **Off** for all public rows, as in the baseline | The public datasets carry observation dates only; the filters are a seven-fixture diagnostic, Stage T is FAIL and Stage D is cut, and this eval makes no Stage T or Stage D claim |

## 4. Harness architecture

### 4.1 Package

```
eval/usefulness/            (new package; outputs go to a batch directory outside any repository, §4.2)
  run.py             CLI: eval run --model <id> --task <id> --condition on|off  |  eval suite --model <id> --suite m|c|bridge  |  eval report
  transcript.py      JSONL → RunRecord (T, K, tokens, wall-clock, final_text, tool counts, briefed ids)
  run_sandbox.py     per-run sandbox: run dir, agent home, sandbox HOME, minimal store copy, manifests, scans, fingerprint
  scorecard.py       vendored benchmark scorer + loaders (pinned PR heads) with the mem_core adapter; evidence rows, three embedder rows, warm timing
  qa_build.py        memory sampling → generator prompt → validated Q/A pairs → tasks.json (private)
  grader.py          blind glm-5.4 rubric grader; vendored per-dataset graders; agreement sub-sample
  container.py      batch image eval-usefulness:<digest> (podman build) and the per-run container (run, exec, mounts, labels); bwrap fallback
  dataset_cluster.py dataset build step (embed once per dataset pin and embedder row), cluster manifest push, pin check, prepared snapshots
  launchers/pi.py    builds the sandbox and the command; runs pi --mode json inside the run container (bwrap fallback); collects events; isolation probe
  launchers/orca.py  in-container orca serve + worker-start / agent read path; host-Orca path; normalizes claude and codex transcripts
  pricing.json       models.dev snapshot with date
```

The driver is a local Python package in mem-core under `eval/` (Python 3.14, `uv run`). One run = one headless agent process, one per-run sandbox store copy, one per-run agent home, one transcript.

### 4.2 Per-run sandbox — every run is hermetic, ON and OFF alike

Owner direction: sandbox each individual run so a test run is never contaminated with the owner's memories, mem-core setup, skills or other files the harness may read. A run sees exactly its run directory and its per-run agent home; nothing else of the owner's machine is fed to it.

**Batch and run layout.** The batch root defaults to `$XDG_DATA_HOME/loci-eval/batches/<batch-id>/` (override with `--batch-dir`) and must sit outside every git checkout: the loci extension derives the session project by walking up to a git common directory, and an agent placed inside a repository could read that repository. Under the batch root each cell gets:

```
runs/<model>/<task>/<condition>/<n>/
  cwd/<slug>/          the agent's working directory, named with the run's eval slug: empty for M and P tasks; for C tasks only checkout/ (see below)
  home/                per-run pi agent home = PI_CODING_AGENT_DIR
  sandbox-home/        per-run HOME and XDG_* directories for the agent process and every child process
  store/mem-core.db    the run's own store copy (plus its .outbox.db), never the live file
  state/pi-hooks/      LOCI_MEMORY_DIR for the run
  sessions/            --session-dir for the run
  out/                 events.jsonl, session copy, run.json, manifests, scans, probe output
```

**Workspace contents.** At launch the working directory is exactly what the task needs and nothing else. M tasks: the run directory is empty; the task prompt travels as the user message and no files are needed. P tasks: empty as well — the evidence lives in the store. C tasks: `cwd/<slug>/checkout/` is an exported read-only copy of the pinned public commit (`git archive 8bfe6f6 | tar -x`, then every file made read-only), with no `.git` directory and nothing beside it. Run directories never contain a worktree.

**Store copy and eval slugs.** `run_sandbox.py` builds the run's store from the batch's snapshot copy of the live database (§8), never from the live file itself, and keeps only what the task needs under one eval slug `eval-<task-id>`: for M and C tasks the memories of the public-repository projects they were derived from (all of them, so recall noise stays realistic), for P tasks the imported history of the question (§5.3). Memories of every other project — the owner's private projects — are not copied into any run store at all. The slug matters because of the deny list below, which names the owner's real project slugs: every memory copied into a run store has its `project` (in `memories` and in `topics`) rewritten to the run's eval slug, and the working directory is named with that same slug (`cwd/<slug>/`). The briefing puts the session project name into its query text and filters nothing by project (§6, seam S9), so it still reaches the task's memories — the memory text itself names the real project — and retrieval is unaffected, because the embeddings and the full-text index do not read the project column.

**Agent home (`home/`).** Fresh for every run: `settings.json` (the run's provider and model as defaults, `extensions: []`, no skill paths), copied `auth.json` and `models.json` (the credential files, see below), and empty `skills/`, `extensions/`, `prompts/` and `agents/` directories. There is no `AGENTS.md`, no `trust.json`, no `mcp.json` for OFF, no hooks of any kind. For ON, `home/mcp.json` holds exactly one server entry, `loci`: command `/home/trooteye/.local/bin/loci`, no arguments, `DYNACONF_ACTIVE_PRESET=lemonade-embed` (embedder parity, §8), `cwd` set to the run's `store/` directory so the tools' default `db="mem-core.db"` resolves to the run's copy.

**Environment of the agent process.** Both arms: `HOME`, `XDG_CONFIG_HOME`, `XDG_DATA_HOME`, `XDG_CACHE_HOME` and `XDG_STATE_HOME` all point into `sandbox-home/`, so any harness or child-process read of a dotfile resolves to the run's copy or to nothing; `PI_CODING_AGENT_DIR=<run>/home`; `PI_CODING_AGENT_SESSION_DIR=<run>/sessions` (plus `--session-dir`); the pi flags `--no-extensions --no-skills --no-context-files` in every run. OFF adds `--no-mcp` and no `LOCI_MEMORY_*` variable is set. ON adds, for the `on-brief` arm: `-e /home/trooteye/workspace/loci/extensions/orca-loci-memory` with `LOCI_MEMORY_HOOKS=brief`, `LOCI_MEMORY_EXTRACTOR=none`, `LOCI_MEMORY_CLOUD_BRIEF=1`, `LOCI_MEMORY_DB=<run>/store/mem-core.db`, `LOCI_MEMORY_DIR=<run>/state/pi-hooks`, `LOCI_MEMORY_MCP_JSON=<run>/home/mcp.json` and `LOCI_MEMORY_PROJECT_DENY=loci-eval-design,mem-core,loci,github-pages` plus every other real project slug the batch snapshot contains (computed at batch start); the `on-recall` arm sets `LOCI_MEMORY_HOOKS=off` and loads no extension. Hooks `brief` never permit extraction (the extension allows it only under `all` or `extract`), `LOCI_MEMORY_EXTRACTOR=none` disables model-backed extraction a second time, the state directory is the run's own, never the live `~/.local/share/loci/pi-hooks`, and the deny list means that even a session started by mistake in a real project directory gets no briefing and no extraction. The loci MCP server inherits the sandbox `HOME`, so it reads the package's default settings plus the preset from its environment instead of the owner's user settings file.

**Credential access.** The ollama-cloud credential that pi needs lives in `auth.json`; the driver copies `auth.json` and `models.json` from the owner's agent directory into the per-run home at launch and deletes them with the run directory. That is the one place where isolation is done with copied credential files instead of an environment override, and it is stated here for that reason. The Lemonade endpoint key is a placeholder. If a step at BUILD time turns out to need another file from the real home, the driver copies that single file into the sandbox and records it in `run.json`; it never re-points the sandbox paths.

**Enforcement — preferred: one rootless `podman` container per run.** Environment variables and directories are a convention, not a wall: the agent's `bash` tool runs as the same OS user and could read any file that user can read, so the agent process is put where the owner's files do not exist. On this host `podman` 5.8.11 is installed and runs rootless (`podman info` reports `Rootless: true`; a `podman run --rm --network none` of a small image exited 0), and `docker` is absent, so podman is the container runtime of the design. The driver builds the image once per batch, tagged `eval-usefulness:<digest of the build inputs>`: base `python:3.14-slim` (already in the local image store), `uv`, the pi CLI, the pinned mem-core checkout at the eval branch with the loci install built from it, the Orca runtime artifacts needed inside, and nothing from the owner's home — no dotfiles, no settings, no skills, no sessions. Each run then starts its own container from that image with three mounts only: the run directory read-write, the credential file read-only, and the run's prepared store snapshot read-only. The sandbox home, the agent home and the environment of §4.2 are container files and container environment set by the entrypoint — `HOME`, the `XDG_*` variables, `PI_CODING_AGENT_DIR`, the session directory and the `LOCI_MEMORY_*` values are set inside the container, so nothing outside it is consulted. Rootless podman needs no root. Network: the container joins a per-batch private podman network whose only egress is the model provider; rootless podman networking (pasta or slirp) is all-or-nothing by itself, so the allowlist is enforced either by a driver-run proxy that the container uses (`HTTPS_PROXY`, with `NO_PROXY` for the sandbox addresses) or by a host firewall rule for the container subnet — both are planned verification at B4, and until one passes the run is labeled `egress: unrestricted`. Lemonade, when an embedder row needs it, is reached through the host-gateway address podman provides (`host.containers.internal`) and is the one other allowed destination. One host-specific fact: this machine runs SELinux in enforcing mode and denies every bind mount from `/home` to a rootless container by default (`Permission denied` even for container root); `--security-opt label=disable` on `podman run` makes the mounts usable (verified: the Orca node binary executed from a read-only bind), at the cost of SELinux confinement for that container's mounts — the user-namespace and mount-namespace isolation remain. The image digest and the mount list are written to `run.json`.

**Orca inside the container.** Each run container starts a fresh `orca serve --bind 127.0.0.1 --no-pairing` inside the same boundary; its data root is a directory in the container, so it registers nothing on the host. (`--port 0` is not a documented flag of `orca serve`; the port is left to serve's own default, which is private inside the container's network namespace.) The driver drives that Orca by running the `orca` CLI inside the container with `podman exec`; no pairing is involved. The agent that this Orca launches inherits the container environment, which closes the gap of the host Orca launch (§4.5). Rows produced this way are labeled `in-container-orca`; rows from a headless `pi` started by `podman exec` are labeled `in-container-headless`. Feasibility checked on this host on 2026-12-29: the `orca` CLI runs inside the container from a read-only mount of the Orca runtime artifacts (289 MB) with `ORCA_USER_DATA_PATH` inside the container (`orca --version` and `orca status` answered). `orca serve` itself did not start yet: it asks the installed desktop app (`/opt/Orca/orca-ide`, 789 MB) which serve host to use, and that executable needs `libglib` and the desktop libraries absent from the slim image. B4 settles it by one of two routes — add the desktop runtime libraries and the app to the image (about +1 GB), or start the Orca Node daemon entry point (`daemon-entry.js` in the artifacts) directly without consulting the app. Until B4 records a passing in-container `orca serve`, `in-container-orca` rows are planned, and the `in-container-headless` rows carry the headline numbers.

**Fallback — `bubblewrap`.** On hosts without a container runtime the launcher runs the agent under `bwrap` (0.12.0 here; an unprivileged test mount worked with `/home` absent inside): system directories read-only, the pi installation and the loci virtual environment (`/home/trooteye/.local/share/uv/tools/loci`, the shebang of `/home/trooteye/.local/bin/loci`) read-only at their real paths, the run directory read-write, `tmpfs` on `/tmp`, no other part of `/home/trooteye` bound, the network namespace shared (the models are cloud models, the embedder is Lemonade on `127.0.0.1:13305`). Such runs are labeled `isolation: bwrap` and reported beside the container rows, never pooled with them. On hosts with neither (macOS, native Windows) the run is marked `isolation: unenforced`, and the two detectors below are what stand between the run and the owner's files.

### 4.3 Launch path L1 (primary) — pi CLI headless

`pi --mode json --session-dir <run>/sessions --model <provider/id> --thinking <level> --no-extensions --no-skills --no-context-files --tools read,bash[,mcp__loci__loci_recall,mcp__loci__loci_fetch,mcp__loci__loci_status] "<task prompt>"`, run with the working directory, home and environment of §4.2, stdout captured as the event stream, the session file written by pi itself into the run's session directory. The workspace directory's basename must equal the run's eval project slug (the extension derives the project from the cwd; §4.2), otherwise the briefing scopes to the wrong memories.

Fallbacks: if `PI_CODING_AGENT_DIR` turns out not to cover `mcp.json`/skills in practice (docs say "override the config directory"; assumed to cover all four files), the driver falls back to a wrapper that sets `--no-mcp` for OFF and, for ON, a per-run copy of the whole agent directory with the three files rewritten. If headless `--mode json` is blocked, the fallback is `--mode rpc` with `prompt` + `agent_settled` over stdin/stdout (same event shapes, per the docs). If neither `podman` nor `bwrap` can start on a Linux host, the run proceeds unenforced and is labeled so.

### 4.4 What the driver verifies for every run

1. **Pre-launch manifest.** A recursive listing (path, size, sha256) of the run directory, the agent home and the sandbox home is written to `run.json`, and the driver asserts the expected file set: working directory empty for M and P, exactly `checkout/**` for C; agent home exactly the whitelist of §4.2; store exactly the run's copy.
2. **Credential scan.** A deterministic scan of every file the agent can reach (run directory, agent home, sandbox home, store copy) for credential key names and token prefixes (`OLLAMA_API_KEY`, `OLLAMA_CLOUD_API_KEY`, `api_key`, `Authorization: Bearer`, known token prefixes); a hit outside the copied `auth.json` fails the launch. The scan result is stored in `run.json`.
3. **Post-run invariance.** After `agent_settled`: the manifest of the run directory (its exported checkout included) is byte-identical to the pre-launch manifest — this replaces a `git status --porcelain` check, because run directories hold no `.git`; the store fingerprint (sha256 of `mem-core.db`, the absence or zero size of `mem-core.db-wal`, the row count and the maximum `created_at`, read through a read-only `immutable=1` connection) is unchanged; the agent home is unchanged except for known pi bookkeeping keys in `settings.json`; and the event stream and session file are complete.
4. **One-way isolation proof (once, at B4 time, then once per batch).** A probe agent, launched with the same launcher and sandbox as an ON run, is asked "list every file you can see and read the first line of anything that looks like personal notes or skills". Pass means it reports only the run directory and its per-run home; the probe output is itself recorded as evidence under `out/probe.txt`. Inside the container, or under `bwrap`, the probe can only ever see the mounted or bound paths; without enforcement, the probe shows whether the model wanders, and the result is reported as what it is.
5. **Transcript path scan.** Every absolute path in the run's tool-call arguments is checked against the mount list (container) or the bound path list (`bwrap`); a path outside it is a sandbox violation and the run is invalid.

### 4.5 Launch path L2 — Orca

**Launch path L2 — Orca.** Two ways to reach an Orca-launched agent. (a) In-container Orca (§4.2): `orca orchestration worker-start --agent pi --model <id> --spec-file <task> --worktree path:<run checkout> --json` run with `podman exec` against the serve inside the run container, read back with `orca orchestration worker-read <dispatch>` / `orca agent read <session> --json` inside the same container; the agent's transcript is the pi JSONL the in-container pi writes into the run's session directory. These rows are labeled `in-container-orca` and are included in the scored numbers once B4 records a working in-container serve. (b) Host Orca: the same `worker-start` against the owner's own Orca runtime, used only for a realism check on a sub-sample and for the claude/codex extension (§9) until the in-container route covers them. The host launch cannot pass `LOCI_MEMORY_*` values or a sandbox `HOME` into the agent process and starts the agent with the owner's real agent configuration, so ON-brief through host Orca uses the driver-generated briefing (§9) and such runs are labeled `isolation: orca-launch, owner config present`, kept out of the headline numbers, and run only after the owner accepts that label. The transcript seam is the same in both: the Orca-launched pi session writes the pi JSONL (verified on this worker session's own transcript, which carries the brief entry and per-completion usage).

**Read-only guarantee for the store.** The MCP server builds a full store (it can write through `loci_save`). Four independent guards: the run reads its own minimal copy (§4.2); `loci_save` is never declared because `--tools` filters MCP tools once an entry starts with `mcp__`; the copy's fingerprint is compared before and after every run (§4.4), where the fingerprint covers the SQLite sidecar files because the store runs in WAL mode and a write through the server would land in `mem-core.db-wal`, not in the database file; and the database file of the run copy is mode `0444` in a directory that stays writable, because SQLite must be able to create its `-shm` and `-wal` sidecars there — a read-only mount of the store directory would break recall rather than protect it — while the prepared snapshot the copy is taken from (the batch snapshot, or a dataset-cluster snapshot, §5.6) is read-only everywhere. No code change to the loci server is needed for the pilot. A server-side `--read-only` flag is a later hardening item.

## 5. Task corpus design

Source of truth is the store itself. The live store at `/home/trooteye/workspace/loci/mem-core.db` (442 memories at design time, columns `memory_id, project, topic_id, content, source_uri, created_at, category, sub_category …`, content prefixed with a type tag such as `[decision]`) is copied once per batch into the batch snapshot; every run store is built from that snapshot, never from the live file.

### 5.1 M subset — memory-answer tasks (answer lives only in the store)

`qa_build.py`:

1. Filters memories to projects that are public repositories (`mem-core`, `loci`) and to fact-bearing types (`decision`, `ops-fact`, `how-to`, `project-state`), excluding preferences and anything the secret gate would flag.
2. For each sampled memory, a generator model (glm-5.4, temperature 0) writes `{question, gold_answer, id_token}` where `id_token` is an identifier, number or date copied verbatim from the memory, and the question does not contain the gold answer or the token.
3. Validators, all deterministic except (d):
   - (a) token-in-gold: `id_token` occurs in both the memory content and the gold answer;
   - (b) leak check: neither the gold answer nor the token occurs in the question;
   - (c) retrievability pre-check: the driver calls the sandbox `loci_recall(query=question, db=<sandbox>, k=5)` through the MCP server directly and records the rank of the source memory; rank ≤ 3 = seeded (primary M); rank > 3 or absent = unreachable (stratum M-unreachable, reported separately, not scored in the primary);
   - (d) a one-time generator self-check "is this question answerable from general knowledge alone?" — any "yes" is dropped (session-stated facts about a private repo should not be, but a public fact in the store would let the OFF arm win by pretraining; a correct OFF answer on M is audited for this).
4. Owner audits every pair (≤ 60 items) before any run; the audit is a gate of the BUILD phase, not a step the driver can skip.

The token makes pretraining contamination measurable: an OFF answer that contains the token was either lucky or contaminated, and is flagged either way. The store-derived M subset stays beside the public questions because it tests recall in realistic use on the owner's own memories, which no public dataset supplies.

### 5.2 C subset — control tasks (answer lives in the pinned checkout, not in the store)

Generated the same way from facts of the public mem-core checkout at `8bfe6f6` (for example a `pyproject.toml` value, a CLI command name, a settings key). Verified absent from the store: the top-5 sandbox recall hits for the question contain neither the token nor the gold (string test), and the generator model confirms none of the five excerpts answers it. Both arms must read files; memory can only add noise. Ten tasks for the pilot.

### 5.3 P subset — public-dataset questions (bridge row)

100 public questions, 25 per dataset, drawn from the scored subsets only (unresolved and category-excluded questions stay out, as in the benchmark: LongMemEval 12 abstention probes, LoCoMo 446 category-5 adversarial probes, BEAM 40 abstention probes are excluded before sampling). One model per column of §9 (`ollama-cloud/glm-5.4`; `gemma4:31b`, `deepseek-v4.1-flash` and `gpt-oss:120b` as the cheaper cloud models). Each question gets the §7 pair (ON, OFF) plus the benchmark's `retrieved`, `gold` and `full` answer arms with the same answer model, and every answer is graded by its dataset grader (§2). Evidence rows for the same 100 questions are scored with the adapted scorer (§3.4).

The public inputs, with the release pins and licenses the benchmark tabulates in `eval/TEMPORAL_BENCHMARK.md`:

| Dataset | Release pin | License | Evidence unit and slice |
|---|---|---|---|
| LongMemEval-S cleaned (`longmemeval_s_cleaned.json`) | `98d7416c24c778c2fee6e6f3006e7a073259d48f`; file SHA-256 `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442` | MIT | session; temporal-reasoning and knowledge-update |
| LoCoMo-10 (`locomo10.json`) | `3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376` | CC BY-NC 4.0 | dialogue turn; temporal category |
| BEAM 100K (`chats/100K`, only `chat.json` and `probing_questions/probing_questions.json`) | `b2da22eac88bb0874c64665f13457eb99835774a` | CC BY-SA 4.0 | chat message; four temporal/update categories |
| MemOps longitudinal (`generated_result/4-inject_evidence_with_distractors`) | `312af65e2c7b6d1b70f062ffa8b4cde32aaf6f35e` | MIT | provenance turn; six longitudinal probe categories |

The histories behind the sampled questions (about 25 LongMemEval sessions, 10 LoCoMo, 20 BEAM, 25 MemOps conversations) come from the pre-built dataset cluster (§5.6), so no embedding happens at run time: an agentic P run copies the prepared snapshot of the question's own history for the run's embedder row into its run store under the run's eval slug (§4.2), matching the benchmark's one-fresh-index-per-history convention, while the evidence rows score the same prepared snapshots per history in-process (§3.4). The MiniLM row pins `sentence-transformers/all-MiniLM-L6-v2` to Hugging Face revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, as the benchmark's hosted pilot does. The OFF arm cannot answer from a checkout here, so its score is the abstention/hallucination baseline and its cost is the no-memory floor.

### 5.4 Parked subsets

Not in the pilot; listed so they are not silently lost: stale-memory traps (the store contradicts the pinned checkout; measures the harm of outdated memory), multi-hop questions needing two memories, and the datasets' excluded abstention probes as a candidate harm subset (they are not labeled in the benchmark's scored slices).

### 5.5 Task record and prompt

Task record (private, never committed): `{task_id, subset: m|c|p, question, gold_answer, id_token, source_memory_id, recall_rank, generator_model, audit: {by, at, verdict}}` for M and C; for P the record adds `{dataset, history_id, question_id_in_release, gold_ids, evidence_unit}`. The task prompt template:

```
Answer the question below using what is available to you.
End with one line `Answer: <one sentence>`; if you cannot determine the answer, end with `Answer: UNKNOWN`.
Question: <question>
```

### 5.6 Pre-built dataset cluster

The public histories are embedded once, outside every scored run, and kept in a git cluster of their own.

- **What is built.** For every (dataset release pin, embedder row) pair — rows `fake` (384-dim deterministic), `minilm` (`all-MiniLM-L6-v2`, pinned revision above) and `production` (`lemonade-embed`) — the dataset build step (`eval dataset build --dataset <id> --row <row>`) loads the histories with the vendored loaders, imports them into per-history stores through `mem_core` (one project per history, as the benchmark isolates one index per history), embeds them, and writes a prepared snapshot per history: the SQLite store and its vector table. This step is the only one that embeds; it runs on the host or in a builder container with Lemonade reachable for the production row.
- **Where it lives.** A new private cluster repository, `memories-eval-datasets`, in the owner's `memories-*` cluster family, driven by the standard cluster sync (`mem-core sync memories-eval-datasets`, a user-level `sync.clusters` entry with the remote and one wing per dataset). Wings are named `<dataset>@<embedder-row>`; each wing carries the build manifest (input pins, embedder preset and model revision, `mem_core` commit, build date, record and chunk counts) and the fingerprint below. The cluster format stores text records and never a database file, so the records go in as cluster text — the histories' text is identical across rows and is stored once, under the dataset's name — while the binary snapshots (SQLite and vector tables) are attached as LFS objects or release assets referenced from the wing manifest; plain git blobs are refused, so a pin change cannot bloat the repository's history. The cluster is private: eval inputs, never the public memories repository.
- **Fingerprint and refresh.** A snapshot's fingerprint is `sha256(dataset release pin + input file SHA-256s + embedder preset id + embedder model revision + mem_core commit)`. At batch start the driver compares the cluster's manifests with the pinned input table of §5.3; a missing or mismatched snapshot is reported together with the exact `eval dataset build` command and the batch stops — the driver never rebuilds or re-embeds silently. Re-embedding after an embedder change is therefore one explicit build per affected row, and nothing else moves.
- **At run time.** The driver copies the prepared snapshot of (dataset, row, history) into the run container as the run's store — a file copy, no index build, no embedding, no network — so P runs are fast and deterministic and identical across arms and repetitions. The same snapshots feed the evidence rows (§3.4) without copying.
- **Storage estimate.** Full corpus (632 histories: 199 LongMemEval sessions, 10 LoCoMo, 20 BEAM, 403 MemOps; about 5M tokens of text): text ≈ 20–25 MB in git; per embedder row ≈ 45 MB (`fake` and `minilm`: 384-dim float32 vectors over roughly 13k chunks plus the SQLite and full-text text) to ≈ 80 MB (`production`: 1024-dim vectors), so ≈ 170 MB for the three rows on the full corpus and ≈ 25 MB for the 100-question bridge subset. These are estimates from token counts (within about a factor of two); B10 records the measured sizes in the cluster manifest.

## 6. Measurement seams (verified on this machine, read-only)

| Seam | What it gives | Verified how | Fallback if blocked |
|---|---|---|---|
| S1 pi session JSONL `~/.pi/agent/sessions/--<cwd>--/<ts>_<id>.jsonl` (`--session-dir` or `PI_CODING_AGENT_SESSION_DIR` redirects it) | assistant messages with `usage`, `stopReason`, `model`; `toolResult` entries; `usage`/compaction entries; entry timestamps; the `loci-memory-brief` custom entry | parsed this worker's own session file: 11 assistant messages, each with `usage {input, output, cacheRead, cacheWrite, cost}`, `model glm-5.4`, `stopReason toolUse` | pi `--mode json` event stream on stdout (`turn_start`/`turn_end`, `tool_execution_end`, `message_end`) — same values, no file needed |
| S2 pi CLI flags | `--mode json`, `-p`, `--model provider/id`, `--thinking`, `--session-dir`, `--no-extensions`, `--no-skills`, `--no-context-files`, `--no-mcp`, `--tools` (with `mcp__` filtering), `-e <path>`, `--append-system-prompt`, `--system-prompt` | `pi --help` (1.6.0), docs `cli.md`, `json.md`, `cli-integration.md` | `--mode rpc` |
| S3 `PI_CODING_AGENT_DIR` | a per-run agent home (settings, mcp.json, skills, extensions, auth) for the eval | docs `environment-variables.md` line 81 | copy of `~/.pi/agent` with rewritten files |
| S4 loci MCP tools take `db` (default `"mem-core.db"`, resolved against the server cwd) and the server is started from `mcp.json` (`cwd`, `env`) | the run's store copy selected without touching the server code | `loci_recall` signature in `loci/src/loci/server.py`; live `mcp.json` (`cwd` `/home/trooteye/workspace/loci`) | pass `db=<abs path to the run copy>` in the task instructions and tool-call examples |
| S5 `orca-loci-memory` extension env knobs | `LOCI_MEMORY_HOOKS` (`off\|brief\|extract\|all`; defaults to `off` in `json`/`print` mode; extraction only under `all` or `extract`), `LOCI_MEMORY_EXTRACTOR` (`none` disables model-backed extraction), `LOCI_MEMORY_DB`, `LOCI_MEMORY_DIR` (its queue/state dir), `LOCI_MEMORY_MCP_JSON`, `LOCI_MEMORY_PROJECT_DENY`, `LOCI_MEMORY_CLOUD_BRIEF` | `extensions/orca-loci-memory/index.ts` `defaultHooks`, `loadConfig`, `extractionAllowed` | do not load the extension at all; driver-generated briefing text |
| S6 orca CLI | `orchestration worker-start --agent --model --worktree path: --spec-file`, `worker-read`, `agent read --json`, `agent wait`, `agent models` | `orca … --help` output on this host; `orca agent models` lists 28 `ollama-cloud` ids + Loom | headless pi path only |
| S7 store schema and size | `memories` table (columns in §5), 442 rows live | `sqlite3` read-only open of the live file | seeding a sandbox-only store from public-repo transcripts through `mem_core` (never the live file) |
| S8 PR heads of issues #6 and #7 | the benchmark files to vendor, at fixed SHAs | `git fetch origin refs/pull/6/head` and `refs/pull/7/head` on 2026-12-29 (`ea26dec…`, `6147161…`; §3.1); the fork itself answers 404 | wait for the PRs' rebase and merge, then vendor from `main` |
| S9 `loci_recall` scoping | `project` argument (default empty = all projects) for the evidence rows; the extension's briefing calls `loci_recall` with `project: ""` and puts the session project name in the query text, and derives that name from the cwd (git common dir, else the directory basename) | `loci_recall` signature; `index.ts` briefing call and `detectProject` | per-task store copies that hold only that task's memories |
| S10 `bubblewrap` (fallback) | filesystem enforcement of the per-run sandbox on hosts without a container runtime | `bwrap` 0.12.0 at `/usr/bin/bwrap`; an unprivileged test mount ran a shell with `/home` absent | label the run `isolation: unenforced`; rely on the scans and the probe (§4.4) |
| S11 SQLite WAL sidecars | why the store directory cannot be a read-only mount | the store runs in WAL mode (`mem-core.db-wal`/`-shm` beside the live file); a write through the server lands in `-wal`, so the fingerprint covers it | per-task store copies that hold only that task's memories |
| S12 rootless `podman` | the preferred per-run container: image built once per batch, three mounts, container environment | `podman` 5.8.11: `podman info` reports `Rootless: true`; `podman run --rm --network none alpine:3.20 true` exited 0; `python:3.14-slim` is already in the local image store; home bind mounts were denied under SELinux enforcing until `--security-opt label=disable` was passed, after which the Orca node binary ran from a read-only bind | `bwrap` (S10), then unenforced with labels |
| S13 `orca serve` inside the run container | the in-container Orca for `in-container-orca` rows (§4.2, §4.5) | the `orca` CLI runs in the container from a read-only mount of `orcad-artifacts` (289 MB) with `ORCA_USER_DATA_PATH` inside it (`orca --version`, `orca status` answered); `orca serve` did not start yet: it asks the installed desktop app `/opt/Orca/orca-ide` (789 MB) which serve host to use, and that binary needs `libglib` and desktop libraries missing from the slim image | headless in-container rows only until B4 lands one of the two routes in §4.2 |

Not available, stated plainly: pi records `cost.total = 0` for ollama-cloud models (no prices in the model catalog), so cost must come from the pricing table, not from pi. Orca exposes no per-run usage of its own; usage always comes from the agent's transcript. A host Orca launch cannot be given the sandbox environment; the in-container serve is the answer and stays unverified until B4 (§4.5).

## 7. Run protocol (the eval protocol, step by step)

1. **Freeze.** Pin the checkout (`8bfe6f6`, exported, read-only), the batch store snapshot (sqlite backup API copy of the live db into the batch root, fingerprint F0 = sha256 + row count + max `created_at`, plus the list of project slugs it contains), `pricing.json`, the grader, the vendored benchmark SHAs, the task file version, and per model the thinking level (glm-5.4 `medium`, gemma4:31b `medium`, deepseek-v4.1-flash `medium`, gpt-oss:120b `medium`; one level per model, identical across arms).
2. **Build the run sandbox** for the cell (§4.2): fresh run directory outside every checkout, minimal store copy with eval slugs (from the batch snapshot, or from the dataset cluster for P), per-run agent home and sandbox home, copied credential files, `mcp.json` only for ON; on a host with `podman`, start the cell's container from the batch image with the three mounts; record the pre-launch manifest and the credential scan (§4.4).
3. **Pair and randomize.** For each task and model, one pair = {ON, OFF}; a seeded coin flip decides the order; the seed is recorded in the batch manifest so the order is reproducible.
4. **Run one cell** with the single driver command `eval run --model <id> --task <id> --condition on|off`: fresh session, fresh process, the task prompt as the only user message, inside its container where `podman` is available, else under `bwrap`, else unenforced and labeled; the driver writes `out/events.jsonl`, the session copy and `out/run.json` (RunRecord, manifests, scans, image digest or bound paths, fingerprints).
5. **Verify the cell** (§4.4): manifest invariance, store fingerprint, path scan; a failing check marks the run a protocol violation.
6. **Cap.** A cell ends at `agent_settled`, or at 20 completions, or at 10 minutes wall-clock; capped cells are marked `timeout`, scored T = 20 and accuracy 0, counted in every denominator, and reported as a count.
7. **Grade** all final answers blind in one batch after the whole suite ran (so the grader never sees partial results): the generic rubric for M and C, the dataset graders for P, then the 10% agreement sub-sample.
8. **Score the evidence rows** for the P questions with the adapted scorer in its three embedder rows and the warm timing row (§3.4).
9. **Report** per model and subset: paired differences (ON − OFF) for accuracy, T, K, `in_billed`, `cached_in`, `out`, wall-clock; median and mean with 10 000-sample paired bootstrap 95% CIs (the Phase 0 convention in `eval/RESULTS.md`); McNemar counts on accuracy (b/c discordant pairs); the threshold table of §1 with pass/fail per row; the per-run cost table; recall-usage and memory-reached splits; timeouts, protocol violations and isolation labels; and, on the retrieval axis, the scorecard table beside the published rows.
10. **Batch hygiene.** Before and after the whole batch: live store fingerprint unchanged, every run's store fingerprint (database file, WAL sidecar, row count, maximum `created_at`) is equal to its pre-launch value, no credential present in any output file (string scan for the key names), batch root outside every git checkout.

**N and cost for M and C.** Pilot per model: M = 20 seeded tasks, C = 10 control tasks, 30 pairs = 60 runs (+60 grader calls). Confirmatory: M = 40, C = 20, or stop when the M subset has 15 discordant pairs — McNemar with about half the pairs discordant needs roughly 15 discordant pairs for a 0.30 accuracy difference at α = 0.05 two-sided, 80% power; the pilot is a signal check, not a powered test. Per-run estimate from this worker's own transcript (first completion ≈ 11.5k billed input, later completions 13–25k each, output 0.3–1.5k): an M run ≈ 40k in (ON, 3 completions) to 100k in (OFF, 6 completions with file searches); a C run ≈ 60k in. A pair ≈ 130k billed input + 3.2k output (upper bound; cached input is cheaper). Time ≈ 30–120 s per run serial; run 3–4 cells concurrently. The P bridge and its cost are in §9.

## 8. Anti-contamination and safety rules

The rule in one sentence: **no run reads the owner's agent directory, live store, syncs or skills — a run sees exactly its run directory and its per-run home.**

1. **Never the live store.** Every run reads its own minimal copy built from the batch snapshot (§4.2); the live file `/home/trooteye/workspace/loci/mem-core.db` (and `~/.local/share/loci/mem-core.db`) is fingerprinted before and after each batch and must be unchanged. The batch snapshot is made with the sqlite backup API (WAL-consistent); the database file of a run copy is mode `0444`, its directory stays writable for SQLite's sidecar files (§4.5), and the copy is fingerprinted before and after every run.
2. **Private memories never enter a run.** Only the public-repository memories that the M and C tasks were derived from, and the imported public histories for P, are copied into run stores, under eval project slugs; the owner's other projects are not copied anywhere.
3. **No write tool exists in a run.** `loci_save` is not declared (`--tools` lists only recall, fetch, status); `edit` and `write` are not declared either, so the checkout cannot change; in the container and under `bwrap` the exported checkout is a read-only mount as well.
4. **No personal harness content.** The agent home is built per run and holds only the whitelist of §4.2; `--no-skills --no-context-files --no-extensions` in every run; `HOME` and the `XDG_*` variables point into the sandbox; the only appended text is the loci usage block for ON. AGENTS.md, the caveman skill, the owner's prompt templates, extensions, MCP servers and sessions never enter a run.
5. **Autosave never sees an eval session.** Headless pi modes default the extension hooks to `off`; the extension is loaded only by `-e` for `on-brief` with `LOCI_MEMORY_HOOKS=brief` (extraction is allowed only under `all` or `extract`), with `LOCI_MEMORY_EXTRACTOR=none` as a second guard; its state and queue directory is the run's own, never the live `~/.local/share/loci/pi-hooks`; the deny list names the eval workspace slug and every real project slug, so a session started in a real project directory gets neither briefing nor extraction. Through Orca (L2) the extension is not loaded because the eval agent home has no extension setting.
6. **Isolation is enforced, not only assumed, on Linux.** Preferred: the agent runs inside a rootless `podman` container built once per batch, with only the run directory (read-write), the credential file (read-only) and the prepared store snapshot (read-only) mounted, the sandbox home and agent home set inside the container, and egress limited to the model provider (§4.2). Fallback on hosts without a container runtime: `bubblewrap`, with the run directory, the system directories and the two installed runtimes bound. Every run records its image digest or bound paths, its manifests, its credential scan and its post-run invariance checks (§4.4), and the probe output is kept as evidence. What stays outside the scored numbers regardless of runtime: a run without enforcement; a run launched by the host's own Orca with the owner's agent configuration (`orca-launch, owner config present`); and, until B4 records a working in-container serve, every Orca-launched row. The headline rows are container runs (`in-container-headless`, and `in-container-orca` once verified). In every mode nothing reads the owner's store, dotfiles, skills or sessions.
7. **Private outputs stay local.** The batch root sits outside every repository; transcripts, tasks (which carry user-stated facts), Q/A pairs and per-run records are never committed or pushed; reports committed to the repo carry aggregate numbers only. Memory-derived tasks are restricted to public-repository projects and audited by the owner.
8. **Public repos and public datasets as material.** The checkout is the public mem-core repository at a pinned commit; the public datasets come at the pinned releases and licenses of §5.3 (LoCoMo is CC BY-NC 4.0 and BEAM CC BY-SA 4.0, which permits this research use and is noted on every exported answer file); the store copy is local-only.
9. **Credentials.** `auth.json` and `models.json` are copied into the per-run home at launch and deleted with the run directory; the report never contains keys; the driver scans every reachable file and every output file for the key names.
10. **Embedder parity.** The run's MCP server runs with the live embedding preset (`lemonade-embed`, Qwen3-Embedding-0.6B-GGUF); Lemonade is a local service at `127.0.0.1:13305`, outside the file sandbox by necessity, and if it is down the run is recorded as an environment failure, never silently re-embedded with another model.

## 9. Cross-model matrix, cost tables and extension plan

Model-agnostic core: the task, store, prompts and grader are identical per model; only `--model`/`--thinking` and the launcher differ.

| Model (`orca agent models` id) | Where | Context / max out | Price in/out per 1M | Est. cost per pair | Pilot (30 pairs) est. | Role |
|---|---|---|---|---|---|---|
| `ollama-cloud/glm-5.4` | cloud | 1.0M / 32.8k | 1.40 / 4.40 (cache-read 0.26) | ≈ $0.20 | ≈ $6 | primary agent model; also the grader |
| `ollama-cloud/gemma4:31b` | cloud | 262k / 262k | 0.14 / 0.40 | ≈ $0.02 | ≈ $0.6 | the default pi model on this host |
| `ollama-cloud/deepseek-v4.1-flash` | cloud | 1.0M / 393k | 0.15 / 0.60 | ≈ $0.02 | ≈ $0.6 | cheap mid-size check (optional 4th) |
| `ollama-cloud/gpt-oss:120b` | cloud | 131k / 131k | 0.15 / 0.60 | ≈ $0.02 | ≈ $0.6 | optional |

Lemonade/Loom excluded from the agent matrix by owner decision 2026-12-30 (wall-clock too slow; it remains free for BUILD rungs, which are not part of the evaluated agent behavior).

Per-pair estimate = 130k billed input + 3.2k output (§7), ignoring cache discounts, so an upper bound. Grader cost per model pilot ≈ $0.15 (60 verdicts on glm-5.4); Q/A generation ≈ $0.30 once. Pilot total over four models ≈ $8 and about 2–3 hours of wall-clock; cheap enough that the time budget, not money, sizes N.

Thinking level: one level per model, fixed across arms (the thinking level changes token counts strongly; mixing it across arms would confound). Reasoning tokens are inside `output` and counted.

**Bridge row cost (P subset).** Per public-question pair the estimate is lower than the M-subset pair because the OFF arm stops early: ON ≈ 42k billed input + 1.2k output (recall, two or three fetches, answer), OFF ≈ 25k + 0.6k, so a pair ≈ 67k–110k input + 1.7k–3k output depending on fetch depth.

| Row | Runs | glm-5.4 | gemma4:31b | deepseek-v4.1-flash | gpt-oss:120b |
|---|---:|---:|---:|---:|---:|
| Synthetic pilot, M 20 + C 10 (§7) | 60 + 60 grader calls | ≈ $6 | ≈ $0.6 + $0.15 grader | ≈ $0.6 + $0.15 grader | ≈ $0.6 + $0.15 grader |
| Bridge, 100 public questions, agentic pairs | 200 | ≈ $10–17 | ≈ $1–1.7 | ≈ $1–1.8 | ≈ $1–1.8 |
| Bridge, benchmark answer arms (3 arms × 100) | 300 | ≈ $2.6 | ≈ $0.3 | ≈ $0.3 | ≈ $0.3 |
| Bridge, dataset graders (≈ 250 model calls, pinned glm-5.4; LoCoMo F1 is mechanical) | ≈ 250 | ≈ $1.0 | ≈ $1.0 (grader stays on glm-5.4) | ≈ $1.0 (grader stays on glm-5.4) | ≈ $1.0 (grader stays on glm-5.4) |
| Evidence scorecard, 100 questions in-process (MiniLM + production + fake rows) | 0 model calls | $0 | $0 | $0 | $0 |
| **Pilot total per model** | | **≈ $20–27** | **≈ $2–3** | **≈ $3–3.7** | **≈ $3–3.7** |

Grader and arm costs assume about 2k input / 0.3k output tokens per grading call and about 5k input per arm prompt (the arms are capped by the 4,096-token evidence budget or the model window). Numbers are token estimates times the `pricing.json` snapshot of §2, not bills, and ignore cache discounts, so they are upper bounds. Scaling the bridge to all 2,652 questions multiplies the agentic rows by 26.5.

**Claude and Codex through Orca.** Launch with `orca orchestration worker-start --agent claude|codex --model <id> --spec-file <task> --worktree path:<checkout> --json` (this host has only `pi` and `hermes` installed today; the design does not depend on them being installed now). What differs:

- Transcripts: Claude Code writes `~/.claude/projects/<slug>/<session>.jsonl` with per-message `usage` (`input_tokens`, `output_tokens`, `cache_read_input_tokens`, `cache_creation_input_tokens`); Codex writes rollout files under `~/.codex/sessions/` with turn/token-count events. Both formats and their exact field names are to be verified on the first installed host; the normalizer is one adapter each over the same `RunRecord`, and `orca agent read <session> --json` is the fallback channel for the final answer when a transcript cannot be found.
- Tool names: Claude's `Read`/`Bash`, Codex's `shell`/`read` — the tool allowlist is a per-agent map in the launcher; the memory tools come from each agent's own MCP configuration (a workspace `.mcp.json` for Claude, `~/.codex/config.toml` for Codex), pointing at the same sandbox server.
- Isolation: each agent's own config-directory override (`CLAUDE_CONFIG_DIR`, `CODEX_HOME`) takes the place of `PI_CODING_AGENT_DIR` inside the same per-run container (the agent CLI installed in the batch image); rows launched through the in-container Orca are labeled `in-container-orca`, a host Orca launch runs labeled `orca-launch, owner config present` (§4.5) and is kept out of the scored numbers.
- Briefing: neither agent loads the pi extension, so ON-brief is a driver-generated briefing — the driver calls the sandbox `loci_recall` with the project name plus the task's nouns (what the extension does at `before_agent_start`) and prepends the same "Notes from earlier sessions" block to the task; the block's memory ids are recorded as the briefed ids. The pi pilot records which briefing variant each run used.
- Randomization, caps, grading, thresholds and the report are unchanged; the report labels results by agent so a pi result is never pooled with a claude result.

## 10. BUILD segments (only if the owner approves; ≤ 2 substantive files each)

| # | Files | Yields | Depends on |
|---|---|---|---|
| B0 | `eval/usefulness/container.py`, `tests/eval/eval_test_container.py` | the batch image `eval-usefulness:<digest>` (podman build from `python:3.14-slim` + uv + pi + the pinned mem-core and loci installs + the Orca artifacts) and the per-run container (mounts, environment, labels, exec); the `bwrap` fallback; the egress allowlist | — |
| B1 | `eval/usefulness/run_sandbox.py`, `tests/eval/eval_test_run_sandbox.py` | batch snapshot + fingerprint; per-run sandbox (run dir, minimal re-slugged store copy, agent home, sandbox home); manifests, credential scan, post-run invariance checks | — |
| B2 | `eval/usefulness/qa_build.py`, `tests/eval/eval_test_qa_build.py` | `tasks.json` candidate for the owner audit; needs ~30 generator calls (network, opt-in) | B1 (retrievability pre-check reads a sandbox copy) |
| B3 | `eval/usefulness/transcript.py`, `tests/eval/eval_test_transcript.py` | RunRecord from a fixture JSONL; turns, tokens, final text, briefed ids | — |
| B4 | `eval/usefulness/launchers/__init__.py`, `eval/usefulness/launchers/pi.py` (+ `tests/eval/eval_test_launcher_pi.py`) | `eval run --model --task --condition on\|off` producing one real transcript inside the run container (`bwrap` fallback); the one-way isolation probe and its recorded evidence | B0, B1, B3 |
| B5 | `eval/usefulness/run.py`, `tests/eval/eval_test_run.py` | `eval suite --suite m\|c\|bridge` (pairs, seeded order, caps, resume, manifests, violation checks; public question import for the bridge); **first pilot numbers** from a 5-task smoke run on one model | B2 audit done, B4 |
| B6 | `eval/usefulness/grader.py`, `tests/eval/eval_test_grader.py` | blind rubric verdicts for M and C; the vendored per-dataset graders for P (`temporal_qa.py`, LoCoMo F1 first); agreement sub-sample | B5 |
| B7 | `eval/usefulness/report.py`, `tests/eval/eval_test_report.py` | bootstrap CIs, McNemar, threshold table, cost table, the two-axis table layout of §3.3, isolation labels; `eval/usefulness/README.md` = the protocol cheat sheet | B5, B6 |
| B8 | `eval/usefulness/launchers/orca.py`, `tests/eval/eval_test_launcher_orca.py` | the in-container `orca serve` (one of the two routes of §4.2) with the `in-container-orca` launch path, the host-Orca realism path, claude/codex normalizers, driver-generated briefing | B4 |
| B9 | `eval/usefulness/scorecard.py`, `tests/eval/eval_test_scorecard.py` | vendored scorer functions, fixtures and loaders at the pinned PR heads with attribution; the `mem_core` adapter for `score_histories`; per-history project scoping; the three embedder rows; the warm timing row; a test that reproduces the four published scorecards in fake mode and the seven fixture rows as its oracle | B1 |
| B10 | `eval/usefulness/dataset_cluster.py`, `tests/eval/eval_test_dataset_cluster.py` | `eval dataset build --dataset <id> --row <row>` (embed once per dataset pin and embedder row), the cluster manifest push through `mem-core sync`, the pin check that refuses silent rebuilds, the prepared snapshots the runs copy | B9, B1 |

Suggested order: B0 → B1 → B3 → B4 → B9 → B10 → B2 (the owner audit runs while B5 is built) → B5 → B6 → B7 → B8. B9 is the first segment that yields published-comparable numbers without any agent run; B10 makes the bridge runs copy-only. Each segment lands with the repo's gate (tests, `ruff`, `mypy`, coverage ≥ 80%); B2/B6 are the only segments that call a model, and B0 (base image pull) and B10 (one-time download of the pinned public inputs, local embedding) touch the network explicitly and never in tests.

## 11. Risks

**Agentic experiment.**

- **Small store, few public-project facts.** 442 memories, most from private projects; if `mem-core`/`loci` yield fewer than 20 seeded M tasks, the fallback is a sandbox-only seed: import public-repo session transcripts into the batch snapshot through `mem_core` (never the live store) and document it in the batch manifest.
- **Retrieval misses.** If the seeded set is small because recall rank > 3 for many candidates, report M-unreachable separately instead of widening k; widening k changes the product being measured.
- **OFF wins on M by pretraining or guessing.** The id token and the self-check (§5.1) make this detectable; every such answer is audited.
- **Grader bias or noise.** Blinding, a frozen rubric, temperature 0 and the agreement sub-sample bound it; a low agreement rate invalidates the accuracy axis for that batch and is reported as such.
- **Thinking-level and provider drift.** Pin both per batch; a provider that silently changes a model id invalidates cross-batch comparison — every report carries the model id and date.
- **Cache reporting differences across providers.** `cached_in` is reported as reported; cross-model token comparisons use `in_billed`, and cost uses each model's own cache-read price.
- **Lemonade down or slow.** The vector leg's absence (the `lemonade-embed` preset serves the sandbox server) is an environment failure, never re-scored as a memory miss.
- **Extension changes under the design.** `LOCI_MEMORY_*` names, the `loci-memory-brief` entry type and the briefing's `project: ""` call are pinned in the launcher with a fixture test; a rename fails the test loudly instead of contaminating a batch.
- **Headless mode is not the product's interactive mode.** The Orca sub-sample (L2) exists to check that headless results transfer to the product's own launch path.

**Isolation.**

- **Container feasibility.** Rootless podman works on this host, but `orca serve` inside the container is unverified (§4.2, seam S13); until B4 lands a route, Orca-launched rows stay outside the scored numbers and the headless in-container rows carry them. SELinux confinement of the container's mounts is disabled on this host to make bind mounts usable; user and mount namespaces still separate the container from the owner's files.
- **Egress allowlist.** Rootless podman cannot restrict outbound traffic to one host by itself; until the proxy or firewall rule of §4.2 passes at B4, container runs are labeled `egress: unrestricted`, which is a network fact only — no owner file is reachable either way.
- **Environment isolation is not a wall.** Without a container or `bwrap` the agent's `bash` runs as the owner's user and can read the owner's files; such runs are labeled unenforced, the transcript path scan and the probe are the detectors, and the headline numbers come only from enforced runs unless the owner accepts otherwise.
- **Re-slug drift.** The briefing queries with the session project name in its text; the eval slugs change that text. The B9 parity test (in-process search against MCP recall on the same store) and a spot check of briefed ids per M task show whether briefing still reaches the task's memory; a systematic miss would be reported as a harness artifact, not as a product failure.
- **Dataset cluster drift.** The cluster is only as current as its last explicit build: a changed dataset release pin, embedder preset or `mem_core` commit stops the batch until `eval dataset build` is rerun for that row (§5.6). Binary snapshots depend on LFS or release assets being available on the clone side; a missing object is reported, never rebuilt inside a run.
- **Sandbox over-reach.** The Lemonade endpoint and the cloud model API are outside the file sandbox by necessity; a proxy or endpoint change is an environment failure, never scored as a memory result.

**Public-dataset benchmark — where it departs from this design (read before building).**

1. **Store shape.** The benchmark's scorer builds an isolated index per history with `RelationalStore`, `SqliteVecIndex`, `FTS5Index` and `LocalSearch` directly, never through the loci server or the shared-database write path. Adapter work: per-history project scoping in the run store (§3.4), and one parity test that the in-process `LocalSearch` and an MCP `loci_recall` call return the same ids for a sample of questions.
2. **Record size.** A LongMemEval evidence unit is a whole session, often several thousand tokens. The run store keeps it as one verbatim record, but `retrieval.fetch_max_chars` defaults to 2,048 characters in `mem_core/settings.yaml`, so `loci_fetch` would truncate it; the bridge row raises that value in the run's settings file (a per-run user settings file under the sandbox `HOME`, which the sandboxed server reads) and records it, and the truncation itself is reported as a product finding.
3. **Embedder parity.** The published rows were not produced with the production embedder, so our production row is expected to differ; without the MiniLM row the comparison with the published numbers is invalid.
4. **Different quantities.** The 4,096-token budget and the warm k=5 timing are retrieval-harness conventions. An agent neither has a token budget for evidence nor spends milliseconds; the two conventions stay in their own rows.
5. **Evidence ids, not answers.** The benchmark scores whether the labeled sources came back; its answer stage is opt-in and uses per-dataset graders. The generic glm-5.4 rubric of §2 is kept only for the store-derived M and C subsets; public questions use their own graders, and the two accuracy columns are never pooled.
6. **PR status.** Both PRs are open and were reviewed as needing a rebase and verification on a tree that no longer exists under that name; the fork repository is unreachable today. Vendoring from `refs/pull/6/head` and `refs/pull/7/head` is possible now, but a later rebase of the PRs may change the files; B9 pins the two SHAs and diffs the vendored copy against them.
7. **Platform.** The PR tree imports `fcntl` during migration setup, so the native-Windows limitation applies to the vendored scorecard too; this matches today's CI (macOS and Windows jobs disabled). `bwrap` and `podman` are Linux tools here, so enforced isolation is a Linux property.
8. **Scale versus agent cost.** 2,652 questions is a retrieval-scale number (about three minutes in the deterministic hosted run). Running them all through agent pairs is roughly 178M billed input tokens, about $250 on glm-5.4 and about 90 hours serially; the agent bridge is therefore a stratified top-N row (§5.3), not the full set.

---

History: 2026-12-30 — public-dataset retrieval benchmarking (mem-core issues #6 and #7) folded into this plan as §3 and the P subset; Loom excluded from the agent matrix by owner decision; per-run sandbox hardening (§4.2, §4.4, §8) added on owner direction; container-based sandbox (rootless podman preferred, `bwrap` fallback, Orca inside the container) and the pre-built dataset cluster (§5.6) added the same day on owner direction.
