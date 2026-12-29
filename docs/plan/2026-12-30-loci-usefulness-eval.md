# Plan — loci usefulness evaluation (DESIGN only, no eval code yet)

Date: 2026-12-30 · Status: DESIGN with addendum of the same date (public-dataset benchmark from issues #6 and #7), awaiting owner review in chat · Branch: `nkanish2002/loci-eval-design` (off `main` @ `8bfe6f6`)

Goal (owner): evaluate loci + mem-core's usefulness versus not using it, on three axes — **speed** (turns to final response), **accuracy**, and **token saving** — with a design that is model-agnostic (Ollama models: `ollama-cloud/glm-5.4` primary, then `gemma4:31b`, `deepseek-v4.1-flash` and `gpt-oss:120b`) and extendable to claude and codex launched through Orca.

Everything below was checked read-only against the real seams on this machine (pi 1.6.0, the `orca` CLI, the `orca-loci-memory` extension, the loci MCP server, the live store schema). Where a seam is assumed rather than verified, the text says so and names the fallback.

---

## 1. Goal and acceptance question

**Acceptance question:** does loci reduce turns/tokens and raise accuracy on memory-answer tasks, without hurting the control set?

Answer with a paired A/B experiment: the same task runs under two conditions with the same model, in randomized order, from a fresh session each time.

- **Memory ON:** the loci MCP tools (`loci_recall`, `loci_fetch`, `loci_status`) are declared, the loci usage rules are appended to the system prompt, and (arm `on-brief`) the real `orca-loci-memory` session briefing is injected against a sandbox store.
- **Memory OFF:** no MCP server, no memory skills, no loci extension; the stock pi coding system prompt. The ordinary file tools (`read`, `bash`) stay in both arms.

Decision for the owner (default taken here): the task text says OFF has "no tools". Not using loci means an ordinary agent without memory, and that agent still has its normal file tools — without them the control tasks cannot be answered at all. So OFF keeps `read` + `bash` and differs from ON only in memory. An optional third arm `off-strict` (no tools at all) measures how much of any saving comes from tools rather than memory; it is not part of the pilot.

**Pass thresholds** (pre-registered; primary metrics in §2):

| Subset | Metric | Pass condition |
|---|---|---|
| Memory-answer (M) | Accuracy (ON − OFF) | ≥ +0.30 absolute, paired bootstrap 95% CI excludes 0 |
| Memory-answer (M) | Turns to final (completions) | median ON ≤ median OFF − 1, or ≥ 25% fewer completions |
| Memory-answer (M) | Billed input tokens | ON ≤ OFF × 1.10 (briefing and recall output included) |
| Control (C) | Accuracy (ON − OFF) | ≥ −0.05 (non-inferiority; one-sided 90% lower bound > −0.10) |
| Control (C) | Turns, tokens | Δturns ≤ +0.5 mean, Δtokens ≤ +15% mean |
| Any | Store integrity | zero runs with a changed sandbox store fingerprint |

The C subset is the harm-of-recall-noise measure: the answer is in the pinned checkout and not in the store, so recall can only add noise and cost. A run that modifies the sandbox store or the checkout is a protocol violation and is invalid, not scored.

## 2. Metrics — concrete instruments

All instruments read the pi session JSONL of the run (§5, seam S1). Every run produces exactly one transcript file; the parser is deterministic Python with no model calls.

**Turn (primary speed metric).** One turn = one assistant message persisted in the session's active branch = one model completion (a `message` entry with `message.role == "assistant"` and a terminal `stopReason`). pi's own definition matches: one `turn_start … turn_end` = "one assistant response plus any tool calls and tool results produced by that response". Turns to final response **T** = the count of assistant messages between the task's user message and `agent_settled`. Secondary: **K** = tool calls = count of `toolCall` content blocks in those assistant messages (= count of `toolResult` messages); **wall-clock** = `agent_settled` entry timestamp minus the user message entry timestamp (ISO strings in the JSONL) and tool time = Σ `durationMs` of `tool_execution_end` events. Retries (`agent_end` with `willRetry`) and overflow recoveries persist assistant messages and count as turns; a run hitting the cap (§6) is scored T = cap.

**Tokens.** pi persists a `Usage` block on every assistant message: `{input, output, cacheRead, cacheWrite, reasoning, totalTokens, cost}`; the same shape appears on `type: "usage"` entries (non-message model calls such as cache warming), on compaction summaries, and on tool results that did nested model work. Measured per run:

- `in_uncached` = Σ `usage.input` over assistant messages + usage entries + compaction usage
- `cached_in` = Σ `usage.cacheRead` (same scope); reported separately as a count and as a fraction of billed input
- `in_billed` = `in_uncached` + `cached_in` + Σ `cacheWrite` — the provider-billed prompt tokens; pi reports `input` as the uncached part (verified on this machine: glm-5.4 via ollama-cloud showed `input 2260, cacheRead 11584` on the second completion, so the cache is real and reported)
- `out` = Σ `usage.output` (`reasoning` is already inside `output`; never added twice)
- `nested_out` = tool-result `usage` (reported, not part of the agent's own usage)

Token saving = `in_billed(ON) − in_billed(OFF)` per pair, also reported as `out`. A provider that reports `cacheRead: 0` on every completion is recorded as "cache not reported", never as "no cache".

**Accuracy.** The final answer is the text of the last assistant message with `stopReason == "stop"` before `agent_settled`; the task prompt forces the line `Answer:` (or exactly `UNKNOWN`). Grading:

1. Grader = one fixed strong model, pinned to `ollama-cloud/glm-5.4` (the repo's reviewer pin), temperature 0, one call per answer, frozen rubric stored in the repo like `eval/judge.py`'s template. Blind: the grader sees `{question, gold_answer, candidate_answer}` — never the condition, the transcript, or the memory text.
2. Verdict fields: `score ∈ {1, 0.5, 0}` (0.5 only for multi-part golds with one part missing), `abstained: bool` (the answer says it cannot be determined), `hallucinated: bool` (confident and wrong). Subset accuracy = mean score; hallucination rate and abstention rate are reported beside it. On M and C, abstaining scores 0 against gold.
3. Mechanical check beside the grader: every gold answer carries an identifier or number copied from its source memory (§4); its presence in the candidate is a string test and is reported as `id_hit` for the M subset.
4. Agreement estimate: a random 10% of answers are graded a second time by `ollama-cloud/gemma4:31b`; the two graders' agreement is reported, the pinned glm-5.4 verdict is the one scored.
5. Grader tokens are counted in the report's cost table and never inside the agent's token saving.

**Cost proxy.** Per run: `{model, in_uncached, cached_in, out} × price row`. The price table is a checked-in `pricing.json` snapshot of `models.dev` (provider `ollama-cloud`, USD per 1M tokens) with a snapshot date; the driver refuses to score cost when a model is missing from the table. Snapshot pulled 2026-12-29: glm-5.4 input 1.40 / output 4.40 / cache-read 0.26; glm-5.3-flash 0.15 / 0.50 / 0.03; gemma4:31b 0.14 / 0.40 / 0.05; deepseek-v4.1-flash 0.15 / 0.60 / 0.003; gpt-oss:120b 0.15 / 0.60 / 0.014; kimi-k2.6 0.95 / 4.00 / 0.16. The cost column is an estimate from tokens, not a bill.

**Recall usage (process metric).** Counts of `loci_recall`, `loci_fetch` calls (by `toolName` on `toolResult` entries) and of briefed memory ids (the `custom_message` entry with `customType == "loci-memory-brief"` carries `details.ids`). Whether the gold memory id was briefed or recalled lets the report split M results into "memory reached" and "memory never reached" — the difference between a retrieval failure and a usage failure.

## 3. Harness architecture

```
eval/usefulness/            (new package; every file git-ignored under eval/out/ for outputs)
  run.py            CLI: eval run --model <id> --task <id> --condition on|off  |  eval suite --model <id>  |  eval report
  transcript.py     JSONL → RunRecord (T, K, tokens, wall-clock, final_text, tool counts, briefed ids)
  store_sandbox.py  copy live store → sandbox; fingerprint (sha256, row count, max created_at); write detector
  qa_build.py       memory sampling → generator prompt → validated Q/A pairs → tasks.json (private)
  grader.py         blind glm-5.4 grader with the frozen rubric; agreement sub-sample
  launchers/pi.py   builds the isolated pi agent home and the command; runs pi --mode json; collects events
  launchers/orca.py worker-start / agent read path; normalizes claude and codex transcripts
  pricing.json      models.dev snapshot with date
```

The driver is a local Python package in mem-core under `eval/` (Python 3.14, `uv run`). One run = one headless agent process, one sandbox store copy, one pinned read-only checkout, one transcript.

**Launch path L1 (primary) — pi CLI headless.** `pi --mode json --session-dir <run>/sessions --model <provider/id> --thinking <level> --no-extensions --no-skills --no-context-files --tools read,bash[,mcp__loci__loci_recall,mcp__loci__loci_fetch,mcp__loci__loci_status] "<task prompt>"`, stdout captured as the event stream, the session file written by pi itself. Isolation comes from `PI_CODING_AGENT_DIR=<eval agent home>`: a driver-built directory holding a copied `auth.json` and `models.json` (credentials never leave the machine, directory git-ignored), a `settings.json` with no extensions and no default skills, and an `mcp.json` present only for ON, whose `loci` server entry is the live one (`/home/trooteye/.local/bin/loci`, `DYNACONF_ACTIVE_PRESET=lemonade-embed`) with `cwd` set to the sandbox store directory, so the tools' default `db="mem-core.db"` resolves to the sandbox copy. For `on-brief`, the driver adds `-e /home/trooteye/workspace/loci/extensions/orca-loci-memory` with `LOCI_MEMORY_HOOKS=brief`, `LOCI_MEMORY_DB=<sandbox abs path>`, `LOCI_MEMORY_DIR=<run>/pi-hooks-state`, `LOCI_MEMORY_PROJECT_DENY=<eval workspace slug>`. The workspace directory's basename must equal the memory project slug (the extension derives the project from the cwd; e.g. `eval/out/workspaces/mem-core/`), otherwise the briefing scopes to the wrong project.

Fallbacks: if `PI_CODING_AGENT_DIR` turns out not to cover `mcp.json`/skills in practice (docs say "override the config directory"; assumed to cover all four files), the driver falls back to a wrapper that sets `--no-mcp` for OFF and, for ON, a per-run copy of the whole `~/.pi/agent` directory with the three files rewritten. If headless `--mode json` is blocked, the fallback is `--mode rpc` with `prompt` + `agent_settled` over stdin/stdout (same event shapes, per the docs).

**Launch path L2 — Orca.** `orca orchestration worker-start --agent pi --model ollama-cloud/glm-5.4 --spec-file <task> --worktree path:<pinned checkout> --json` from a driver-side coordinator session, then `orca orchestration worker-read <dispatch>` / `orca agent read <session> --json` for the final answer, and the agent's own transcript file for usage. The Orca-launched pi session writes the same pi JSONL under `~/.pi/agent/sessions/` (verified: this worker session's own transcript is there and carries the brief entry and per-completion usage). The Orca path is used for (a) a realism check on a sub-sample — the same model through the product's own launcher, and (b) the claude/codex extension (§8). It is not the pilot path because the Orca launch cannot pass `LOCI_MEMORY_*` environment values into the agent process, so ON-brief through Orca uses the driver-generated briefing (§8).

**Read-only guarantee for the store.** The MCP server builds a full store (it can write through `loci_save`). Three independent guards: the sandbox is a copy (§7); `loci_save` is never declared because `--tools` filters MCP tools once an entry starts with `mcp__`; the sandbox file is made read-only after the copy and its fingerprint is compared before and after every run. No code change to the loci server is needed for the pilot. A server-side `--read-only` flag is a later hardening item.

## 4. Task corpus design

Source of truth is the store itself. The live store at `/home/trooteye/workspace/loci/mem-core.db` (442 memories at design time, columns `memory_id, project, topic_id, content, source_uri, created_at, category, sub_category …`, content prefixed with a type tag such as `[decision]`) is copied into the sandbox; Q/A pairs are derived from the copy, never from the live file.

**M subset — memory-answer tasks (answer lives only in the store).** `qa_build.py`:

1. Filters memories to projects that are public repositories (`mem-core`, `loci`) and to fact-bearing types (`decision`, `ops-fact`, `how-to`, `project-state`), excluding preferences and anything the secret gate would flag.
2. For each sampled memory, a generator model (glm-5.4, temperature 0) writes `{question, gold_answer, id_token}` where `id_token` is an identifier, number or date copied verbatim from the memory, and the question does not contain the gold answer or the token.
3. Validators, all deterministic except (d):
   - (a) token-in-gold: `id_token` occurs in both the memory content and the gold answer;
   - (b) leak check: neither the gold answer nor the token occurs in the question;
   - (c) retrievability pre-check: the driver calls the sandbox `loci_recall(query=question, db=<sandbox>, k=5)` through the MCP server directly and records the rank of the source memory; rank ≤ 3 = seeded (primary M); rank > 3 or absent = unreachable (stratum M-unreachable, reported separately, not scored in the primary);
   - (d) a one-time generator self-check "is this question answerable from general knowledge alone?" — any "yes" is dropped (session-stated facts about a private repo should not be, but a public fact in the store would let the OFF arm win by pretraining; a correct OFF answer on M is audited for this).
4. Owner audits every pair (≤ 60 items) before any run; the audit is a gate of the BUILD phase, not a step the driver can skip.

The token makes pretraining contamination measurable: an OFF answer that contains the token was either lucky or contaminated, and is flagged either way.

**C subset — control tasks (answer lives in the pinned checkout, not in the store).** Generated the same way from facts of the public mem-core checkout at `8bfe6f6` (for example a `pyproject.toml` value, a CLI command name, a settings key). Verified absent from the store: the top-5 sandbox recall hits for the question contain neither the token nor the gold (string test), and the generator model confirms none of the five excerpts answers it. Both arms must read files; memory can only add noise. Ten tasks for the pilot.

**Parked subsets** (not in the pilot; listed so they are not silently lost): stale-memory traps (the store contradicts the pinned checkout; measures the harm of outdated memory), and multi-hop questions needing two memories.

Task record (private, git-ignored): `{task_id, subset: m|c, question, gold_answer, id_token, source_memory_id, recall_rank, generator_model, audit: {by, at, verdict}}`. The task prompt template:

```
Answer the question below using what is available to you.
End with one line `Answer: <one sentence>`; if you cannot determine the answer, end with `Answer: UNKNOWN`.
Question: <question>
```

## 5. Measurement seams (verified on this machine, read-only)

| Seam | What it gives | Verified how | Fallback if blocked |
|---|---|---|---|
| S1 pi session JSONL `~/.pi/agent/sessions/--<cwd>--/<ts>_<id>.jsonl` (`--session-dir` or `PI_CODING_AGENT_SESSION_DIR` redirects it) | assistant messages with `usage`, `stopReason`, `model`; `toolResult` entries; `usage`/compaction entries; entry timestamps; the `loci-memory-brief` custom entry | parsed this worker's own session file: 11 assistant messages, each with `usage {input, output, cacheRead, cacheWrite, cost}`, `model glm-5.4`, `stopReason toolUse` | pi `--mode json` event stream on stdout (`turn_start`/`turn_end`, `tool_execution_end`, `message_end`) — same values, no file needed |
| S2 pi CLI flags | `--mode json`, `-p`, `--model provider/id`, `--thinking`, `--session-dir`, `--no-extensions`, `--no-skills`, `--no-context-files`, `--no-mcp`, `--tools` (with `mcp__` filtering), `-e <path>`, `--append-system-prompt`, `--system-prompt` | `pi --help` (1.6.0), docs `cli.md`, `json.md`, `cli-integration.md` | `--mode rpc` |
| S3 `PI_CODING_AGENT_DIR` | an isolated agent home (settings, mcp.json, skills, extensions) for the eval | docs `environment-variables.md` line 81 | copy of `~/.pi/agent` with rewritten files |
| S4 loci MCP tools take `db` (default `"mem-core.db"`, resolved against the server cwd) and the server is started from `mcp.json` (`cwd`, `env`) | sandbox store selected without touching the server code | `loci_recall` signature in `loci/src/loci/server.py`; live `mcp.json` (`cwd` `/home/trooteye/workspace/loci`) | pass `db=<abs sandbox path>` in the task instructions and tool-call examples |
| S5 `orca-loci-memory` extension env knobs | `LOCI_MEMORY_HOOKS` (`off|brief|extract|all`; defaults to `off` in `json`/`print` mode), `LOCI_MEMORY_DB`, `LOCI_MEMORY_DIR` (its queue/state dir), `LOCI_MEMORY_PROJECT_DENY`, `LOCI_MEMORY_CLOUD_BRIEF` | `extensions/orca-loci-memory/index.ts` `defaultHooks`, `loadConfig` | do not load the extension at all; driver-generated briefing text |
| S6 orca CLI | `orchestration worker-start --agent --model --worktree path: --spec-file`, `worker-read`, `agent read --json`, `agent wait`, `agent models` | `orca … --help` output on this host; `orca agent models` lists 28 `ollama-cloud` ids + Loom | headless pi path only |
| S7 store schema and size | `memories` table (columns above), 442 rows live | `sqlite3` read-only open of the live file | seeding a sandbox-only store from public-repo transcripts through `mem_core` (never the live file) |

Not available, stated plainly: pi records `cost.total = 0` for ollama-cloud models (no prices in the model catalog), so cost must come from the pricing table, not from pi. Orca exposes no per-run usage of its own; usage always comes from the agent's transcript.

## 6. Run protocol (the eval protocol, step by step)

1. **Freeze.** Pin the checkout (`8bfe6f6`, clean, read-only), the store snapshot (sqlite backup API copy of the live db into `eval/out/<batch>/store/`, fingerprint F0 = sha256 + row count + max `created_at`), `pricing.json`, the grader, the task file version, and per model the thinking level (glm-5.4 `medium`, gemma4:31b `medium`, deepseek-v4.1-flash `medium`, gpt-oss:120b `medium`; one level per model, identical across arms).
2. **Build the agent home** (§3 L1): copied credentials, settings without extensions/skills, `mcp.json` only for ON pointing at the sandbox directory.
3. **Pair and randomize.** For each task and model, one pair = {ON, OFF}; a seeded coin flip decides the order; the seed is recorded in the batch manifest so the order is reproducible.
4. **Run one cell** with the single driver command `eval run --model <id> --task <id> --condition on|off`: fresh session, fresh process, the task prompt as the only user message; the driver writes `<batch>/runs/<model>/<task>/<condition>/<n>/` with `events.jsonl`, the pi session file, `run.json` (RunRecord), the sandbox fingerprint after the run, and the checkout's `git status --porcelain` after the run.
5. **Cap.** A cell ends at `agent_settled`, or at 20 completions, or at 10 minutes wall-clock; capped cells are marked `timeout`, scored T = 20 and accuracy 0, counted in every denominator, and reported as a count.
6. **Grade** all final answers blind in one batch after the whole suite ran (so the grader never sees partial results), then the 10% agreement sub-sample.
7. **Report** per model and subset: paired differences (ON − OFF) for accuracy, T, K, `in_billed`, `cached_in`, `out`, wall-clock; median and mean with 10 000-sample paired bootstrap 95% CIs (the Phase 0 convention in `eval/RESULTS.md`); McNemar counts on accuracy (b/c discordant pairs); the threshold table of §1 with pass/fail per row; the per-run cost table; recall-usage and memory-reached splits; timeouts and protocol violations.
8. **Batch hygiene.** Before and after the whole batch: live store fingerprint unchanged, sandbox fingerprints equal to F0, no `eval/out` path in git status, credentials not present in any output file (string scan for the key names).

**N and cost.** Pilot per model: M = 20 seeded tasks, C = 10 control tasks, 30 pairs = 60 runs (+60 grader calls). Confirmatory: M = 40, C = 20, or stop when the M subset has 15 discordant pairs — McNemar with about half the pairs discordant needs roughly 15 discordant pairs for a 0.30 accuracy difference at α = 0.05 two-sided, 80% power; the pilot is a signal check, not a powered test. Per-run estimate from this worker's own transcript (first completion ≈ 11.5k billed input, later completions 13–25k each, output 0.3–1.5k): an M run ≈ 40k in (ON, 3 completions) to 100k in (OFF, 6 completions with file searches); a C run ≈ 60k in. A pair ≈ 130k billed input + 3.2k output (upper bound; cached input is cheaper). Time ≈ 30–120 s per run serial; run 3–4 cells concurrently.

## 7. Anti-contamination and safety rules

1. **Never the live store.** Every eval process reads a sandbox copy; the live file `/home/trooteye/workspace/loci/mem-core.db` (and `~/.local/share/loci/mem-core.db`) is fingerprinted before and after each batch and must be unchanged. The copy is made with the sqlite backup API (WAL-consistent) and made read-only.
2. **No write tool exists in ON.** `loci_save` is not declared (`--tools` lists only recall, fetch, status); `edit` and `write` are not declared either, so the checkout cannot change.
3. **Autosave never sees an eval session.** Headless pi modes default the extension hooks to `off`; the eval agent home has no extensions, so the extension is loaded only by `-e` for `on-brief` with `LOCI_MEMORY_HOOKS=brief`, which disables extraction; its state/queue directory is `LOCI_MEMORY_DIR=<run>/pi-hooks-state`, never the live `~/.local/share/loci/pi-hooks`; `LOCI_MEMORY_PROJECT_DENY` names the eval workspace as a third guard. Through Orca (L2), the extension is not loaded because the eval agent home has no extension setting.
4. **No personal skills, no context files.** `--no-skills --no-context-files --no-extensions` in every run; the only appended text is the loci usage block for ON. AGENTS.md and the caveman skill never enter an eval session.
5. **Private outputs stay local.** `eval/out/` is git-ignored; transcripts, tasks (which carry user-stated facts), Q/A pairs and per-run records are never committed or pushed; reports committed to the repo carry aggregate numbers only. Memory-derived tasks are restricted to public-repository projects and audited by the owner.
6. **Public repos as material.** The checkout is the public mem-core repository at a pinned commit; the store copy is local-only.
7. **Credentials.** `auth.json` is copied into the eval agent home (git-ignored) and deleted after a batch; the report never contains keys; the driver scans output files for the key variable names.
8. **Embedder parity.** The sandbox server runs with the live embedding preset (`lemonade-embed`, Qwen3-Embedding-0.6B-GGUF); if Lemonade is down, the run is recorded as an environment failure, never silently re-embedded with another model.

## 8. Cross-model matrix and extension plan

Model-agnostic core: the task, store, prompts and grader are identical per model; only `--model`/`--thinking` and the launcher differ.

| Model (`orca agent models` id) | Where | Context / max out | Price in/out per 1M | Est. cost per pair | Pilot (30 pairs) est. | Role |
|---|---|---|---|---|---|---|
| `ollama-cloud/glm-5.4` | cloud | 1.0M / 32.8k | 1.40 / 4.40 (cache-read 0.26) | ≈ $0.20 | ≈ $6 | primary agent model; also the grader |
| `ollama-cloud/gemma4:31b` | cloud | 262k / 262k | 0.14 / 0.40 | ≈ $0.02 | ≈ $0.6 | the default pi model on this host |
| `ollama-cloud/deepseek-v4.1-flash` | cloud | 1.0M / 393k | 0.15 / 0.60 | ≈ $0.02 | ≈ $0.6 | cheap mid-size check (optional 4th) |
| `ollama-cloud/gpt-oss:120b` | cloud | 131k / 131k | 0.15 / 0.60 | ≈ $0.02 | ≈ $0.6 | optional |

Lemonade/Loom excluded from the agent matrix by owner decision 2026-12-30 (wall-clock too slow; it remains free for BUILD rungs, which are not part of the evaluated agent behavior).

Per-pair estimate = 130k billed input + 3.2k output (§6), ignoring cache discounts, so an upper bound. Grader cost per model pilot ≈ $0.15 (60 verdicts on glm-5.4); Q/A generation ≈ $0.30 once. Pilot total over four models ≈ $8 and about 2–3 hours of wall-clock; cheap enough that the time budget, not money, sizes N.

Thinking level: one level per model, fixed across arms (the thinking level changes token counts strongly; mixing it across arms would confound). Reasoning tokens are inside `output` and counted.

**Claude and Codex through Orca.** Launch with `orca orchestration worker-start --agent claude|codex --model <id> --spec-file <task> --worktree path:<checkout> --json` (this host has only `pi` and `hermes` installed today; the design does not depend on them being installed now). What differs:

- Transcripts: Claude Code writes `~/.claude/projects/<slug>/<session>.jsonl` with per-message `usage` (`input_tokens`, `output_tokens`, `cache_read_input_tokens`, `cache_creation_input_tokens`); Codex writes rollout files under `~/.codex/sessions/` with turn/token-count events. Both formats and their exact field names are to be verified on the first installed host; the normalizer is one adapter each over the same `RunRecord`, and `orca agent read <session> --json` is the fallback channel for the final answer when a transcript cannot be found.
- Tool names: Claude's `Read`/`Bash`, Codex's `shell`/`read` — the tool allowlist is a per-agent map in the launcher; the memory tools come from each agent's own MCP configuration (a workspace `.mcp.json` for Claude, `~/.codex/config.toml` for Codex), pointing at the same sandbox server.
- Briefing: neither agent loads the pi extension, so ON-brief is a driver-generated briefing — the driver calls the sandbox `loci_recall` with the project name plus the task's nouns (what the extension does at `before_agent_start`) and prepends the same "Notes from earlier sessions" block to the task; the block's memory ids are recorded as the briefed ids. The pi pilot records which briefing variant each run used.
- Randomization, caps, grading, thresholds and the report are unchanged; the report labels results by agent so a pi result is never pooled with a claude result.

## 9. BUILD segments (only if the owner approves; ≤ 2 substantive files each)

| # | Files | Yields | Depends on |
|---|---|---|---|
| B1 | `eval/usefulness/store_sandbox.py`, `tests/eval/eval_test_store_sandbox.py` | sandbox copy + fingerprint + write detector | — |
| B2 | `eval/usefulness/qa_build.py`, `tests/eval/eval_test_qa_build.py` | `tasks.json` candidate for the owner audit; needs ~30 generator calls (network, opt-in) | B1 (retrievability pre-check reads the sandbox) |
| B3 | `eval/usefulness/transcript.py`, `tests/eval/eval_test_transcript.py` | RunRecord from a fixture JSONL; turns, tokens, final text, briefed ids | — |
| B4 | `eval/usefulness/launchers/__init__.py`, `eval/usefulness/launchers/pi.py` (+ `tests/eval/eval_test_launcher_pi.py`) | `eval run --model --task --condition on|off` producing one real transcript | B1, B3 |
| B5 | `eval/usefulness/run.py`, `tests/eval/eval_test_run.py` | `eval suite` (pairs, seeded order, caps, resume, manifests); **first pilot numbers** from a 5-task smoke run on one model | B2 audit done, B4 |
| B6 | `eval/usefulness/grader.py`, `tests/eval/eval_test_grader.py` | blind verdicts, agreement sub-sample | B5 |
| B7 | `eval/usefulness/report.py`, `tests/eval/eval_test_report.py` | bootstrap CIs, McNemar, threshold table, cost table; `eval/usefulness/README.md` = the protocol cheat sheet | B5, B6 |
| B8 | `eval/usefulness/launchers/orca.py`, `tests/eval/eval_test_launcher_orca.py` | Orca launch path, claude/codex normalizers, driver-generated briefing | B4 |

Suggested order: B1 → B3 → B4 → B2 (the owner audit runs while B5 is built) → B5 → B6 → B7 → B8. Each segment lands with the repo's gate (tests, `ruff`, `mypy`, coverage ≥ 80%), and B2/B6 are the only network-touching segments (generator and grader calls, explicitly opt-in, never in tests).

## 10. Risks

- **Small store, few public-project facts.** 442 memories, most from private projects; if `mem-core`/`loci` yield fewer than 20 seeded M tasks, the fallback is a sandbox-only seed: import public-repo session transcripts into the sandbox copy through `mem_core` (never the live store) and document it in the batch manifest.
- **Retrieval misses.** If the seeded set is small because recall rank > 3 for many candidates, report M-unreachable separately instead of widening k; widening k changes the product being measured.
- **OFF wins on M by pretraining or guessing.** The id token and the self-check (§4) make this detectable; every such answer is audited.
- **Grader bias or noise.** Blinding, a frozen rubric, temperature 0 and the agreement sub-sample bound it; a low agreement rate invalidates the accuracy axis for that batch and is reported as such.
- **Thinking-level and provider drift.** Pin both per batch; a provider that silently changes a model id invalidates cross-batch comparison — every report carries the model id and date.
- **Cache reporting differences across providers.** `cached_in` is reported as reported; cross-model token comparisons use `in_billed`, and cost uses each model's own cache-read price.
- **Lemonade down or slow.** The vector leg's absence (the `lemonade-embed` preset serves the sandbox server) is an environment failure, never re-scored as a memory miss.
- **Extension changes under the design.** `LOCI_MEMORY_*` names and the `loci-memory-brief` entry type are pinned in the launcher with a fixture test; a rename fails the test loudly instead of contaminating a batch.
- **Headless mode is not the product's interactive mode.** The Orca sub-sample (L2) exists to check that headless results transfer to the product's own launch path.

---

## Addendum — 2026-12-30: folding the public-dataset benchmark in (issues #6 and #7)

Owner direction: integrate what exists rather than rebuild it. Sources read in full: mem-core issues [#6](https://github.com/CuriosityBiz/mem-core/issues/6) "Benchmark the temporal retrieval baseline" and [#7](https://github.com/CuriosityBiz/mem-core/issues/7) "Measure native Phase 2 temporal filters off and on" (bodies and every comment, including the maintainer reviews of 2026-11-27 and 2026-12-09), the two linked assets at the memAI pins the issues cite — [`eval/TEMPORAL_BENCHMARK.md` and `eval/temporal_scoring.py` at `88ae689`](https://github.com/Bowenislandsong/memAI/blob/88ae689/eval/temporal_scoring.py) for #6 and [`eval/temporal_scoring.py` at `87898f6`](https://github.com/Bowenislandsong/memAI/blob/87898f6dc458012bf4c4c39986020b3268e20012/eval/temporal_scoring.py) for #7 — and the [Stage T gate record in tantu `eval/RESULTS.md` at `07d34dd`](https://github.com/nkanish2002/tantu/blob/07d34dd/eval/RESULTS.md#L2258-L2293).

**Pin note (verified 2026-12-29).** The fork repository `Bowenislandsong/memAI` answers 404 to anonymous and authenticated GitHub API calls today, so the memAI blob pins cannot be fetched directly. Both issues are open, unmerged pull requests on mem-core, and GitHub keeps their heads on the base repository: `refs/pull/6/head` = `ea26dec5da91634b09ef0313c1dcfabc6fc9868b` (18 files, 2,989 insertions) and `refs/pull/7/head` = `61471618cebd0d897c269cc9853e16a86b09b820` (5 files). This addendum was read from those two heads with `git fetch origin refs/pull/6/head:refs/remotes/pr/6` and `refs/pull/7/head:refs/remotes/pr/7`; they are the pins the BUILD phase vendors from. Both PR trees are still the pre-rename layout (`src/tantu_core`, package `tantu-mem`), which main replaced with `src/mem_core`, and the maintainer's last review holds both open pending rebase, verification and scorer consolidation (#5 → #7 → #6). The design adopts their content at the pinned heads; it does not wait for the merge.

### A1. What the two issues supply

- **2,652 eligible public questions with gold evidence ids**, from four pinned public datasets, and 34 unresolved labels excluded from scoring: LongMemEval-S cleaned 177 scored / 22 unresolved (temporal-reasoning and knowledge-update, evidence unit = session); LoCoMo-10 320 / 1 (category 2 temporal, evidence unit = dialogue turn); BEAM 100K 157 / 3 (temporal reasoning, knowledge update, event ordering, contradiction resolution; evidence unit = chat message); MemOps longitudinal 1,998 / 8 (provenance turns across six probe categories). Inputs, licenses and SHA-256 pins are tabulated in `eval/TEMPORAL_BENCHMARK.md` (LongMemEval MIT, LoCoMo CC BY-NC 4.0, BEAM CC BY-SA 4.0, MemOps MIT).
- **One deterministic scorer**, `eval.temporal_scoring.score_histories`, imported by both runners: native top 10 queried once, ranked prefixes scored at 3, 5 and 10 under a literal-text `cl100k_base` budget of 4,096 tokens for public data (128 for the seven hand-labeled fixtures), reporting Hit@k (any gold in the prefix), Fractional Recall@k (mean share of distinct gold found) and All-evidence@k (every gold found), macro-averaged over completely labeled questions, plus native recall@3/MRR and a `labeled_window_diagnostic` counter.
- **A published scorecard to preserve** (full deterministic Linux run, fake 384-dim vectors, unfiltered hybrid sqlite-vec + FTS5 + RRF k=61):

| Full deterministic scorecard | Scored / unresolved | Hit / fractional recall / all @3 | @5 | @10 |
|---|---:|---:|---:|---:|
| LongMemEval-S | 177 / 22 | 60.45% / 35.35% / 11.86% | 80.79% / 57.12% / 35.59% | 89.27% / 77.29% / 66.67% |
| LoCoMo-10 | 320 / 1 | 31.25% / 28.72% / 26.88% | 42.50% / 39.82% / 37.81% | 54.69% / 51.59% / 48.75% |
| BEAM 100K | 157 / 3 | 35.67% / 19.65% / 5.10% | 51.59% / 29.86% / 10.83% | 63.06% / 41.98% / 24.20% |
| MemOps longitudinal | 1,998 / 8 | 31.58% / 11.75% / 2.05% | 44.89% / 17.57% / 3.50% | 65.17% / 28.93% / 7.56% |

  and the matched raw top-five rows against the published ModelBrain 0.6.8 baseline (same question ids, gold ids and distinct-record uncapped top five): BEAM 126 questions 66.67% / 22.22% vs 74.60% / 38.89%; LoCoMo 1,145 questions 58.08% / 47.42% vs 81.05% / 66.90%; LongMemEval-S 12-question session pilot 91.67% / 66.67% vs 100.00% / 75.00%; MemOps pending.
- **A warm-timing protocol**: p50 (median) and p95 (nearest rank) over two passes of native k=5 calls per joined question id, each call including query embedding, vec0 and FTS5 retrieval and RRF, after a warming search, excluding ingestion and answer generation; pinned MiniLM on a 10-core Apple M4 (BEAM 5.15/7.29 ms, LoCoMo 4.40/5.41 ms, LongMemEval 4.52/5.15 ms p50/p95).
- **An opt-in answer stage** (`eval/temporal_qa.py`): retrieved, gold and full-history arms from one retrieval report, same answer model and settings, per-dataset graders (LongMemEval binary judge, LoCoMo Porter-stemmed token F1, BEAM and MemOps rubric judges), official-grader export.
- **Scale references**: a 115-question MiniLM pilot, the 211-question Stage T run (hybrid recall@3 0.2985 → +as_of 0.3203, +2.2 pp against the +10 pp threshold, FAIL, Stage D cut), and the seven-question filters-off/on fixture diagnostic (9 → 0 out-of-window hits).

### A2. How the two efforts compose

The memAI harness measures **retrieval quality** at scale, with no agent in the loop: public conversations, gold evidence ids, a fixed token budget, a deterministic scorecard. The A/B usefulness eval of §1–§6 measures **agentic usefulness**: an agent answering a question with memory on or off, counted in completions, tokens and graded answers. They join on the question. Each public question can be scored twice:

1. **Evidence row (retrieval axis).** The question's gold ids are looked up in the ranked ids that the memory system returns for the question, under the shared scorecard. Adopted unchanged, so every row we publish is comparable with the four published rows above.
2. **Answer row (agentic axis).** The same question goes to the agent through the same `eval run --model --task --condition on|off` cell as the M and C subsets; the final answer is graded by the dataset's own grader (A3), and turns, tokens and wall-clock are measured as in §2.

Report layout: one table per axis. The evidence table keeps the published scorecard format exactly (dataset | scored / unresolved | @3 | @5 | @10) and quotes the published rows beside ours; the answer table uses the §6 paired format (ON − OFF) with the dataset grader in a column. The two axes answer different questions and are never merged into one number: a system can score 89% hit@10 on LongMemEval-S and still produce wrong answers when the agent mishandles the evidence, and the reverse.

### A3. Adopted versus adapted

| Item | Decision | Why / what changes |
|---|---|---|
| `temporal_fixtures.py` (`Evidence`, `History`, `Question`), `temporal_datasets.py` loaders, the pinned public input table | **Adopted**, vendored with attribution at the pinned PR head | Zero `tantu_core` imports in the loaders; pins, licenses and formatter conventions travel with the files |
| `score`, `scorecard_at_k`, `_report_scorecard`, the constants (`SCORECARD_CUTOFFS` 3/5/10, `PUBLIC_BUDGET` 4,096, `FIXTURE_BUDGET` 128, `RRF_K` 61), the scorecard table format | **Adopted** verbatim | Pure functions over ranked ids, costs and a budget; the test oracle reproduces the four published scorecards in fake mode |
| `score_histories` | **Adapted** into `eval/usefulness/scorecard.py` | It imports `tantu_core` seven times (pre-rename package, unmerged); the vendored copy calls `mem_core.wiring.build_store` and `mem_core.search.LocalSearch` on the sandbox store with the loci embedding preset, so the evidence row measures the same engine the agent's `loci_recall` calls |
| One fresh index per history in a temporary directory | **Adapted**: one sandbox store, one `project` per history | loci is one shared store; `loci_recall` takes a `project` scope, and the briefing scopes by the workspace directory name, so each history gets its own project slug and workspace directory; the in-process scorecard filters the same way |
| 4,096-token budget | **Adopted for evidence rows only** | An agent has no evidence cap; the evidence table reports both the budgeted prefix (comparable) and the unbudgeted native-k row (what the agent actually saw) |
| Embedder (published rows: fake 384-dim deterministic; pilot: MiniLM) | **Adapted**: three rows | `provider="fake"` through the MCP server reproduces the fixture convention; `all-MiniLM-L6-v2` (an existing mem-core preset) makes our row comparable with the MiniLM pilot; `lemonade-embed` (Qwen3-Embedding-0.6B-GGUF) is the production row the agent uses |
| Warm timing (p50/p95, native k=5, two passes) | **Adopted** as the retrieval-latency row | It measures the memory lookup only (milliseconds); it is reported beside agent wall-clock as its lookup component, never compared with it directly |
| Answer arms (`retrieved`, `gold`, `full`) and per-dataset graders | **Adopted** for the bridge row | The agent's ON answer is one more arm beside the harness's three; the dataset graders replace the generic glm-5.4 rubric for public questions, which stays for M and C |
| `RESULTS.md` as an append-only gate ledger | **Adopted** the boundary | Usefulness rows live in their own note (`eval/USEFULNESS.md`), with at most a pointer in `RESULTS.md`; no gate claims |
| Time filters | **Off** for all public rows, as in the baseline | The public datasets carry observation dates only; the filters are a seven-fixture diagnostic, Stage T is FAIL and Stage D is cut, and this eval makes no Stage T or Stage D claim |

### A4. Where the issues contradict the design (read before building)

1. **Store shape.** The scorer builds an isolated index per history with `RelationalStore`, `SqliteVecIndex`, `FTS5Index` and `LocalSearch` directly, never through the loci server or the shared-database write path. Adapter work: per-history project scoping in one sandbox store (A3), and one parity test that the in-process `LocalSearch` and an MCP `loci_recall` call return the same ids for a sample of questions.
2. **Record size.** A LongMemEval evidence unit is a whole session, often several thousand tokens. The sandbox keeps it as one verbatim record, but `retrieval.fetch_max_chars` defaults to 2,048 characters in `mem_core/settings.yaml`, so `loci_fetch` would truncate it; the bridge row raises that value in the sandbox settings and records it, and the truncation itself is reported as a product finding.
3. **Embedder parity.** The published rows were not produced with the production embedder, so our production row is expected to differ; without the MiniLM row the comparison with the published numbers is invalid.
4. **Different quantities.** The 4,096-token budget and the warm k=5 timing are retrieval-harness conventions. An agent neither has a token budget for evidence nor spends milliseconds; the two conventions stay in their own rows.
5. **Evidence ids, not answers.** The harness scores whether the labeled sources came back; its answer stage is opt-in and uses per-dataset graders. The generic glm-5.4 rubric of §2 is kept only for the store-derived M and C subsets; public questions use their own graders, and the two accuracy columns are never pooled.
6. **PR status.** Both PRs are open and were reviewed as needing a rebase and verification on a tree that no longer exists under that name; the fork repository is unreachable today. Vendoring from `refs/pull/6/head` and `refs/pull/7/head` is possible now, but a later rebase of the PRs may change the files; the BUILD segment pins the two SHAs and diffs the vendored copy against them.
7. **Platform.** The PR tree imports `fcntl` during migration setup, so the native-Windows limitation applies to the vendored scorecard too; this matches today's CI (macOS and Windows jobs disabled).
8. **Scale versus agent cost.** 2,652 questions is a retrieval-scale number (about three minutes in the hosted deterministic run). Running them all through agent pairs is roughly 178M billed input tokens, about $250 on glm-5.4 and about 90 hours serially; the agent bridge is therefore a stratified top-N row (A5), not the full set.

### A5. The bridge row and the revised cost table

**Bridge row:** 100 public questions, 25 per dataset, drawn from the scored subsets only (unresolved and category-excluded questions stay out, as in the harness), one model per column (`ollama-cloud/glm-5.4`; `gemma4:31b`, `deepseek-v4.1-flash` and `gpt-oss:120b` as the cheaper cloud models). Each question gets the §6 pair (ON, OFF) plus the harness's `retrieved`, `gold` and `full` answer arms with the same answer model, and every answer is graded by its dataset grader. Evidence rows for the same 100 questions are scored under A3. Only the histories behind the sampled questions are imported into the sandbox (about 25 LongMemEval sessions, 10 LoCoMo, 20 BEAM, 25 MemOps conversations; local embedding only). The OFF arm cannot answer from a checkout here, so its score is the abstention/hallucination baseline and its cost is the no-memory floor.

Per public-question pair the estimate is lower than the M-subset pair because the OFF arm stops early: ON ≈ 42k billed input + 1.2k output (recall, two or three fetches, answer), OFF ≈ 25k + 0.6k, so a pair ≈ 67k–110k input + 1.7k–3k output depending on fetch depth.

| Row | Runs | glm-5.4 | gemma4:31b | deepseek-v4.1-flash | gpt-oss:120b |
|---|---:|---:|---:|---:|---:|
| Synthetic pilot, M 20 + C 10 (§6) | 60 + 60 grader calls | ≈ $6 | ≈ $0.6 + $0.15 grader | ≈ $0.6 + $0.15 grader | ≈ $0.6 + $0.15 grader |
| Bridge, 100 public questions, agentic pairs | 200 | ≈ $10–17 | ≈ $1–1.7 | ≈ $1–1.8 | ≈ $1–1.8 |
| Bridge, harness answer arms (3 arms × 100) | 300 | ≈ $2.6 | ≈ $0.3 | ≈ $0.3 | ≈ $0.3 |
| Bridge, dataset graders (≈ 250 model calls, pinned glm-5.4; LoCoMo F1 is mechanical) | ≈ 250 | ≈ $1.0 | ≈ $1.0 (grader stays on glm-5.4) | ≈ $1.0 (grader stays on glm-5.4) | ≈ $1.0 (grader stays on glm-5.4) |
| Evidence scorecard, 100 questions in-process (MiniLM + production + fake rows) | 0 model calls | $0 | $0 | $0 | $0 |
| **Pilot total per model** | | **≈ $20–27** | **≈ $2–3** | **≈ $3–3.7** | **≈ $3–3.7** |

Grader and arm costs assume about 2k input / 0.3k output tokens per grading call and about 5k input per arm prompt (the arms are capped by the 4,096-token evidence budget or the model window). Numbers are token estimates times the `pricing.json` snapshot of §2, not bills, and ignore cache discounts, so they are upper bounds. Scaling the bridge to all 2,652 questions multiplies the agentic rows by 26.5.

### A6. Changes to the BUILD segments

- **B9 (new): `eval/usefulness/scorecard.py`, `tests/eval/eval_test_scorecard.py`.** Vendored scorer functions, fixtures and loaders at the pinned PR heads with attribution; the `mem_core` adapter for `score_histories`; per-history project scoping; the three embedder rows; the warm timing row; a test that reproduces the four published scorecards in fake mode and the seven fixture rows as its oracle.
- **B2** unchanged (the store-derived M subset stays: it tests recall in realistic use on the owner's own memories, which no public dataset supplies).
- **B5** gains `--suite bridge` (public question import into the sandbox, pair execution) beside `--suite m|c`.
- **B6** gains the per-dataset graders (vendored from `temporal_qa.py`, LoCoMo F1 first) beside the generic rubric.
- **B7** renders two tables per the A2 layout.
- Suggested order becomes B1 → B3 → B4 → B9 → B2 → B5 → B6 → B7 → B8; B9 is the first segment that yields published-comparable numbers without any agent run.

