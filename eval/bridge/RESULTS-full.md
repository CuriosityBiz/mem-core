# BEAM bridge — full 160-question panel on deepseek-v4.1-flash (2026-12-31)

Public-benchmark memory test, full panel: the same probing question answered
with the chat mined into a loci store (ON), the chat's raw dataset in the run
directory (FILES), and an empty workspace (OFF). Instrument: `eval/bridge/`
(own panel, own frozen rubric grader, own report). Batch `beam-full-deepseek`,
480 cells (160 questions × 3 arms), reader `ollama-cloud/deepseek-v4.1-flash`,
thinking medium, seed 42813, pool width 4. Grader: `ollama-cloud/glm-5.4` at
temperature 0, blind (question, ideal answer, rubric, candidate only);
agreement re-grade on a seeded sub-sample by `ollama-cloud/gemma4:31b` at
temperature 0. Grading is now parallel and resumable (`driver grade --workers
N --resume <progress.jsonl>`, `ThreadPoolExecutor`, one appended JSONL row per
settled verdict), so the pass that closes this report settled the batch's last
210 cells at 8 workers (2 judged, 208 mechanical zeros for cells with no final
answer) instead of a serial rate-bound loop.

## Three-arm table (160 questions, 480 cells, deepseek-v4.1-flash)

| arm | cells | excl | accuracy | turns (med) | in_billed (med) | out (med) | cost $ | abstain | halluc | id_hit | gold-deliv |
|---|---|---|---|---|---|---|---|---|---|---|---|
| off | 160 | 64 | 0.052 | 22.0 | 657803 | 4585 | 9.61 | 0.188 | 0.000 | 0.000 | 0.000 |
| files | 160 | 0 | 0.925 | 7.0 | 65572 | 1366 | 2.86 | 0.000 | 0.056 | 0.037 | 1.000 |
| on | 160 | 29 | 0.309 | 17.0 | 389440 | 7033 | 9.95 | 0.000 | 0.221 | 0.031 | 0.626 |

`excl` = cells dropped from that arm's every statistic by a hard protocol code
(§7 step 6); the `cost $` column is the surviving cells' §9 estimate, not the
bill. Batch total spend (driver counter, all attempts) is $32.68 — see Spend.

## Paired deltas (10 000-sample paired bootstrap, seed 42; McNemar exact on pass)

| comparison | pairs | coverage | d accuracy (mean [CI]) | McNemar b/c, p | d turns (mean [CI]) | d in_billed (mean [CI]) |
|---|---|---|---|---|---|---|
| on - off | 80 | 80/160 | +0.275 [+0.175, +0.375] p(<=0)=0.000 | 22/0, p=0.0000 | -2.487 [-4.225, -0.688] p(<=0)=0.996 | -146849.450 [-268465.543, -20833.973] p(<=0)=0.990 |
| on - files | 131 | 131/160 | -0.607 [-0.687, -0.523] p(<=0)=1.000 | 0/80, p=0.0000 | +9.084 [+7.840, +10.298] p(<=0)=0.000 | +364883.656 [+295942.155, +434630.395] p(<=0)=0.000 |
| files - off | 96 | 96/160 | +0.854 [+0.781, +0.917] p(<=0)=0.000 | 82/0, p=0.0000 | -11.684 [-13.084, -10.158] p(<=0)=1.000 | -522239.432 [-609228.264, -432385.119] p(<=0)=1.000 |

Coverage is the honest column: hard-excluded cells and cells with no final
answer leave the pair, so ON–OFF keeps 80 of 160 questions and ON–FILES 131.

## Per-ability accuracy, grouped by cohort

Policy-matched abilities (the chat's own policy decides the answer, so a brief
should carry it) versus keep-everything abilities (the answer is the chat's
content, so the raw-everything arm is the natural one):

| ability | cohort | cells | off | files | on |
|---|---|---|---|---|---|
| knowledge_update | policy-matched | 101 | 0.034 | 0.975 | 0.531 |
| temporal_reasoning | policy-matched | 95 | 0.167 | 0.975 | 0.694 |
| event_ordering | keep-everything | 95 | 0.000 | 0.912 | 0.029 |
| contradiction_resolution | keep-everything | 96 | 0.000 | 0.838 | 0.030 |

Panel covers 4 of the plan's 10 abilities: knowledge_update and
temporal_reasoning (policy-matched), event_ordering and
contradiction_resolution (keep-everything). Not covered by this panel:
multi_session_reasoning, preference_following, information_extraction,
summarization, abstention, instruction_following — so nothing here is evidence
about those six.

The split lands where the pre-registered reading expected it: ON keeps 53–69 %
of the two policy-matched abilities and collapses to 3 % of both
keep-everything abilities, where FILES holds 84–98 %. ON's advantage over OFF
(+0.275, CI excludes zero) is carried by knowledge_update and
temporal_reasoning; its 0.607 deficit to FILES is those same two abilities at
0.975 against its 0.531/0.694 plus the two it cannot answer at all.

## Deepseek-v4.1-flash against glm-5.4 on the 16 overlapping questions

Same 16-question pilot slice (chats 1–2, all abilities), same panel sha256, same
mined store, same frozen grader — only the reader differs. ON arm, paired:

| arm | pairs | coverage | primary | second | d accuracy (mean [CI]) | McNemar b/c, p |
|---|---|---|---|---|---|---|
| on | 13 | 13/16 | `ollama-cloud/deepseek-v4.1-flash` 0.308 | `ollama-cloud/glm-5.4` 0.308 | +0.000 [-0.385, +0.385] p(<=0)=0.585 | 3/3, p=1.0000 |

13 of 16 questions pair (3 ON cells of this batch leave on a hard code). The
two readers tie at 0.308 with the verdicts genuinely different on six of the 13
pairs (3/3 discordant, p=1.0): at n=13 the interval is ±0.385, so this row says
"no measured difference", not "equal".

## Spend

* Agent/reader spend from the batch's counter: OFF $17.25, FILES $2.86, ON
  $12.58, **batch total $32.68** of the $40 budget (no arm tripped its 2×
  stop; arm share $13.33). The three `spend-report-{120,240,360}.json`
  snapshots on the way were $8.77 / $16.51 / $24.55 for 120 / 240 / 360 cells
  marked; the batch finished after the last snapshot, so $32.68 is read from
  `summary.json`'s `spend_usd_by_arm`, the same counter.
* Grading cost: the resumed pass made 2 primary calls ($0.019 measured,
  1444 prompt / 3870 completion tokens); the other 270 verdicts were graded in
  earlier sessions whose JSONL rows carry no token counters, so the batch's
  grader cost is estimated at **$1.9–2.6** for 272 verdicts (pilot per-call
  rate 876 prompt / 1305 completion = $0.0070/call; this pass's tail rate 722
  prompt / 1935 completion = $0.0095/call). The header above carries the upper
  bound, $2.60. Grading is therefore ~8 % of the reader spend.
* Grand total: **$32.68 reader + $2.60 grader = $35.28** (estimate, §9 rows).

## Deviations and seams

1. **208 of 480 cells produced no final answer** (`events_incomplete`): OFF
   130, ON 76, FILES 2. Per §2 those score a mechanical 0 with no grader call,
   which is a large part of OFF's 0.052 and ON's abstention-free 0.309. The
   asymmetry (OFF 81 %, FILES 1 %) is a harness seam, not a model result: the
   empty-workspace arm's agent ran long enough to be cut off, while the
   files arm finished in 7 turns.
2. **85 hard exclusions**, almost all `credential_in_output` (OFF 58+1, ON 20+1)
   — agents reading their own run home's `auth.json`, the §4.4 rule firing as
   designed. ON also lost 8 cells on `store_access` (7 alone, 1 with
   `credential_in_output`: a write reached the arm store) and 1 to
   `workspace_changed`.
3. Agreement is now drawn from judged rows only: the earlier pass sampled all
   480 rows and counted mechanical zeros as grader agreement (0.979 over 48);
   the seeded 10 % sample of the 272 real verdicts is 28/28 = 1.000 (a perfect
   score at n=28 is weak evidence, not proof of agreement).
4. `id_hit` stays BEAM's `source_chat_ids` string tripwire, reported beside the
   score and never in it; `arm_budget` sizes from the batch budget
   ($40/3 = $13.33) rather than the pilot's flat $3.
5. Reader spend vs per-cell §9 recompute: the arm cost column ($22.42 total)
   counts surviving cells only, while the driver's counter ($32.68) also holds
   the excluded/abandoned cells' tokens.
6. Wall clock of this batch (pool width 4) is not comparable with the serial
   slice's; the summary records the width.

## Gates

* `ruff check` / `ruff format --check` clean; `mypy` strict clean on
  `eval/bridge/{judge,driver,report}.py` and `tests/eval/eval_test_bridge.py`.
* Bridge suite: 35 offline tests pass (fake judge, fake embedder,
  `httpx.MockTransport`; no socket). New: parallel bound and no duplicate
  progress row, resume at width skipping existing pairs, `--workers`/`--resume`
  reaching the grader, per-ability cohort grouping, and the two-reader paired
  row.
