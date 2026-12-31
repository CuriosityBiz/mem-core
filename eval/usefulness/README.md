# Usefulness evaluation — protocol cheat sheet

Design: `docs/plan/2026-12-30-loci-usefulness-eval.md` (§1 thresholds, §2
metrics, §4 sandbox, §7 run protocol, §9 stage table). This directory is the
harness the plan's BUILD segments land in: `B1` store sandbox, `B3` transcript
parser, `B4` pi launcher, `B5` suite driver, `B6` blind grader, `B7` report.
One cell = one headless agent run in its own sandbox; one pair = the same task
under `off` and `on`; one suite = the cells of one model and subset.

The order is always `freeze → sandbox → seeded order → run → verify → cap →
grade → report`. Nothing after `run` calls a model except `grade`.

## 0. What you need

- Python 3.14 with the repo's dev group (`uv sync`).
- `podman` for enforced isolation (`--isolation bwrap` falls back, and
  `unenforced` is labelled as such — never pooled with container rows).
- The private audited corpus at `eval/data/usefulness/tasks.json` (git-ignored,
  written by B2, owner-audited before any run).
- The batch store: the live loci store, snapshotted once per batch
  (`--source-store`, or `LOCI_EVAL_SOURCE_STORE` / `LOCI_DB`).
- `OLLAMA_API_KEY` in the environment for the grading step only.
- Batch root outside every git checkout. The default is
  `$XDG_DATA_HOME/loci-eval/batches/<batch-id>/`; artifacts (summaries,
  grades, reports) are copied to the git-ignored `eval/data/usefulness/`.

Nothing memory-derived, no transcript and no candidate answer is ever
committed (§8 rule 7). Reports carry aggregates only.

## 1. Run one cell

```sh
uv run python -m eval.usefulness.run run \
  --model ollama-cloud/glm-5.4 \
  --task m-01-9cbe97e0 --condition off \
  --thinking medium --isolation container
```

Writes `runs/<model>/<task>/<condition>/<n>/out/{run.json,events.jsonl}` under
the batch root, plus the pre-launch manifest, the credential scan, the store
fingerprint and the post-run invariance checks (§4.4). `--condition` is
`off`, `files` or `on`; `--batch-dir` / `--batch-id` move the batch root;
`--max-completions` and `--timeout-s` are the §7 step 6 caps.

A violating or capped cell is **invalid, not dropped**: it stays in the
denominator and its codes are counted in the report.

## 2. Run a suite (Stage 0 smoke: 5 M tasks × {off, on})

```sh
uv run python -m eval.usefulness.run suite \
  --model ollama-cloud/glm-5.4 --smoke \
  --seed 42813 --limit 5 --subset m \
  --thinking medium --isolation container
```

The suite plans every cell (one seeded coin per task decides arm order, so the
seed alone reproduces the schedule), resumes recorded cells unless
`--no-resume`, writes the batch manifest after every cell, then copies
`eval/data/usefulness/smoke-summary.json` and `smoke-report.md`. `--json`
prints the summary. One model and one thinking level per suite: mixing them
across arms confounds the token counts.

## 2b. Run the reduced core (Stage 1: M x {OFF, FILES, ON}, C x {OFF, ON})

```sh
uv run python -m eval.usefulness.run suite \
  --model ollama-cloud/glm-5.4 --pilot-core \
  --seed 42813 --thinking medium --isolation container \
  --batch-id pilot-core \
  --artifacts-dir eval/data/usefulness/pilot-core
```

92 cells on the audited corpus (24 M tasks x three arms, 10 C tasks x two:
C has no FILES arm, because its facts live in the pinned checkout that OFF
already reads). Serial, capped at 20 completions / 10 minutes per cell, one
seeded coin per task for the arm order, resume-safe manifest after every cell.

`files` cells get the FILES arm (`files_arm.py`): the driver recomputes the
briefing the ON arm would deliver — the extension's query, depth and
selection rules, with the loci server's excerpt rule — renders one dated file
per delivered memory under `cwd/<slug>/history/` and checks parity (same ids,
same item line, excerpt present in the body) before the cell launches. The
run itself reads files only: no `mcp.json`, no hooks, no store copy. A parity
failure refuses the cell rather than measuring a different comparator.

### Store isolation and the C checkout (G1, G2)

The run's store copy lives **beside** the run directory (`<run>-store`), not
inside it: the run directory is the container's one writable mount, and the
pilot's agents opened `/run/store/mem-core.db` with `sqlite3` over `bash`. The
loci MCP server runs on the launcher side (`python -m eval.usefulness.loci_endpoint
serve`, one `loci` child per connection, working directory = the store) and
speaks its stdio on a Unix socket; the sandbox's `mcp.json` starts a stdio
bridge (`/run/loci/loci_endpoint.py`) instead of `loci`, so no process inside
the sandbox holds a path into the store. OFF and FILES cells stage no store at
all, and the path scan still treats any `/run/store` access as a hard
`store_access` exclusion. `--store-source` alone does not stage anything.

The endpoint confines what a sandboxed client can ask for (review R1/R2 F1/F2/F4):

* every `tools/call` has `arguments.db` **pinned** to the run's own copy; a
  call naming any other path (the owner's live store, `../..`, a symlink) is
  answered with a JSON-RPC error, never forwarded to the `loci` child, and
  recorded as a hard `store_access` violation of the cell;
* the socket is owner-only (`0600`) inside an owner-only directory, a child
  starts on a connection's first line (so the launcher's reachability probe
  costs nothing), at most four children run at once, and a client beyond that
  cap is counted as a direct one (hard);
* every `tools/call` and every refusal is appended to `<run>-store/endpoint.jsonl`,
  mode `0600`, beside the copy — no mount reaches it, so the count is the
  launcher's, not the scan's — and `run.json` reports it per cell under
  `post_run.endpoint` (`by_tool`, `refused_by_reason`, the records);
* a path token into the endpoint's directory is scanned as its own class
  (`endpoint`, counted, never a violation), so the one surface the agent can
  reach is visible in the path scan;
* the endpoint process gets no host environment — the run's `HOME`/`XDG_*`,
  the embedder preset and its base URL only (§8 rule 4) — and `run.json`
  records the `loci` bytes behind it (`loci`: path, sha256, package version,
  source commit).

`tests/eval/eval_test_brief_parity.py` pins one live on-brief cell's brief
against the FILES arm's port: the delivered ids, the 1200-character cap and the
>=2-shared-token filter, reproduced byte for byte from the recall hits the
endpoint returned for the same prompt
(`eval/usefulness/fixtures/brief_parity_on_brief_m01.json`). The fixture also
records one deliberate drift: the eval image's extension sends a 400-character
save rule while the port's frame says 1000, so the port is asked for the
delivered frame.

C tasks are not empty: each C cell gets `git archive --checkout-rev` (default
the §5.2 pin `8bfe6f6`, `--checkout-repo` to name the clone) exported read-only
into `cwd/<slug>/checkout/` with no `.git`, and the task is refused when the
briefing query's delivered items carry the id token or the gold answer
(`store_absence` in the manifest). M tasks keep the empty workspace.

## 3. Grade the suite (blind, one batch, after the run)

```sh
uv run python -m eval.usefulness.grader \
  --summary eval/data/usefulness/smoke-batch/smoke-summary.json
```

Grades every final answer blind with the pinned `ollama-cloud/glm-5.4`
(temperature 0, frozen rubric hash), writes `grades.json` and
`grades-report.md`, then re-grades the seeded 10 % sub-sample with
`ollama-cloud/gemma4:31b` for the agreement estimate. A cell with no final
text is a mechanical 0 with no model call. Grader tokens are counted
separately and never inside the agent's token saving. `--no-agreement` skips
the sub-sample; `--json` prints the grades document.

## 4. Report (statistics and tables)

```sh
uv run python -m eval.usefulness.report \
  --summary eval/data/usefulness/smoke-batch/smoke-summary.json \
  --grades  eval/data/usefulness/smoke-batch/grades.json \
  --tasks-file eval/data/usefulness/tasks.json
```

Joins the two artifacts per `(task, condition)` and writes `report.json` and
`report.md` with:

- paired `ON − OFF` rows for accuracy, `T`, `K`, `in_billed`, the cached-in
  fraction, `out` and wall-clock;
- median and mean of each difference with a 10 000-sample paired bootstrap
  95 % percentile interval (seed 42, the `eval/RESULTS.md` Phase 0
  convention) and the share of resamples at or below zero;
- McNemar `b`/`c` discordant counts and the exact two-sided p-value;
- the §1 threshold table: every row this batch can measure is `PASS`/`FAIL`;
  every row it cannot (frozen families, handoff, public evidence rows) is
  `NOT APPLICABLE`, never `PASS`, and so is a row whose arm did not run;
- the ON − FILES arm beside ON − OFF when the batch ran the FILES condition:
  its own paired table, its own bootstrap intervals and its own McNemar
  counts (M tasks only — C carries no FILES arm);
- per-model/per-arm token and cost rows priced from the §2 `models.dev`
  snapshot, with grader and agreement cost in their own rows (a model absent
  from the table is `unpriced`, never `$0`);
- abstention and hallucination rates beside accuracy, plus `id_hit`;
- the memory-reached split: `briefed`, `recalled only`, `never reached`,
  `off`, `unrecorded`, with recall-call counts and gold-id delivery when the
  corpus is readable;
- timeouts, capped cells, crashed exits, protocol-violation codes and
  isolation labels, and each cell's store audit.

`--no-run-records` renders memory delivery as `unrecorded` when the batch
directory is gone; `--samples` and `--seed` override the bootstrap.

## 5. Reading the report honestly

- **A smoke is not a verdict.** Five pairs cannot settle a 0.30 accuracy
  threshold: the bootstrap interval is wide by construction. Read the row
  values and the discordant counts, not the pass/fail word.
- **Mean and median are both shown** because turns and tokens are skewed.
  The threshold rows use the statistic §1 names (median for turns, mean for
  billed input); the interval beside it is the paired bootstrap.
- **McNemar uses a binary pass** (score 1.0); the accuracy mean keeps 0.5
  partials. They are different instruments and are never merged.
- **Accuracy columns are never pooled across subsets**: M and C use the
  generic rubric, public questions use their dataset graders (B9).
- **Cost is an estimate** from tokens × prices, not a bill; cache-read is
  priced at its own row and pi reports `cost 0` for these cloud models.
- **Protocol violations invalidate a cell** (§4.4). A batch with violations
  is reported with its counts; it does not silently lose rows.

## 6. Gates

```sh
uv run pytest tests/eval/eval_test_report.py        # this segment
uv run pytest tests/eval                            # eval tests (local-only: need eval/data)
uv run ruff check eval/usefulness/report.py tests/eval/eval_test_report.py
uv run ruff format --check eval/usefulness
uv run mypy eval/usefulness/report.py tests/eval/eval_test_report.py
```

The tests are 100 % deterministic: synthetic batches in `tmp_path`, no
network, no model call, no clock, and a bootstrap interval reproduced by
construction (identical differences give a closed interval; the two-pair
`{0, 10}` batch gives `[0, 10]` under any percentile convention).
