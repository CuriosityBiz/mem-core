# BEAM bridge — B-BRIDGE live slice (2026-12-31)

Public-benchmark memory test: the same probing question answered with the chat
mined into a loci store (ON), the chat's raw dataset in the run directory
(FILES), and an empty workspace (OFF). Instrument: `eval/bridge/` (own panel,
own rubric grader, own report — separate from the pilot's). Branch base:
`origin/eval-R5-scaled-files` (`5f477ed`, newer than `nkanish2002/loci-eval`
`f66ff72` and its ancestor; merges clean, it already carries S1's fetch).

## Corpus and mining (ON arm)

* Pinned slice: BEAM 100K at `b2da22eac88bb0874c64665f13457eb99835774a`,
  40 files, 13,895,659 bytes (`eval/scale/fetch.py`).
* Mining: 20 chats → **2,867 memories** (94–106 exchanges per chat), one memory
  per exchange through `mem_core.storer.Storer` (the product's chunker),
  `project="beam"`, `topic="chat-<nn>"`, `created_at` from BEAM's `time_anchor`
  (per-chat range starts 2024-03-03…2024-03-15, ends 2024-04-10…2024-06-10),
  `category` = `project-state`/`ops-fact` where the content fits.
* Manifest digest `24ee40ee558dcccd…` (rows + content digests + topic +
  created_at + span), store sha256 `7311c121ff0f…`.
* One store per history (§3.3): one mining, per-cell copy pruned to the
  question's own topic (94 rows for chat 1, 100 for chat 2). No distractor
  chats: §9 scales distraction on the tier stores; the bridge asks first
  whether a chat's own history answers its own question.
* Panel: plan §3.2's 160 questions (4 abilities x 2 x 20 chats), sha256
  `90570faefce59dc6…`. Live slice = the first 16 (chats 1–2, all abilities).

## Three-arm table (16 questions, 48 cells, glm-5.4, thinking medium, seed 42813)

| arm | cells | excl | accuracy | turns (med) | in_billed (med) | out (med) | cost $ | abstain | halluc | id_hit | gold-deliv |
|---|---|---|---|---|---|---|---|---|---|---|---|
| off | 16 | 0 | 0.000 | 5.0 | 8546 | 816 | 0.41 | 0.938 | 0.062 | 0.000 | 0.000 |
| files | 16 | 0 | 0.938 | 7.0 | 60870 | 2253 | 1.81 | 0.000 | 0.062 | 0.688 | 1.000 |
| on | 16 | 1 | 0.333 | 11.0 | 94672 | 5907 | 4.00 | 0.200 | 0.267 | 0.000 | 0.733 |

| comparison | pairs | coverage | d accuracy (mean [CI]) | McNemar b/c, p | d turns (mean [CI]) | d in_billed (mean [CI]) |
|---|---|---|---|---|---|---|
| on - off | 15 | 15/16 | +0.333 [+0.133, +0.600] p(<=0)=0.002 | 5/0, p=0.0625 | +5.600 [+2.467, +9.067] p(<=0)=0.000 | +150170 [+62161, +253050] p(<=0)=0.000 |
| on - files | 15 | 15/16 | -0.600 [-0.867, -0.267] p(<=0)=1.000 | 1/10, p=0.0117 | +3.867 [+0.800, +7.133] p(<=0)=0.008 | +92974 [-2096, +202665] p(<=0)=0.028 |
| files - off | 16 | 16/16 | +0.938 [+0.812, +1.000] p(<=0)=0.000 | 15/0, p=0.0001 | +1.562 [-0.188, +3.250] p(<=0)=0.040 | +57018 [+36883, +78501] p(<=0)=0.000 |

Agreement: 5/5 (1.000) on `ollama-cloud/gemma4:31b`, t=0; the glm-5.4 verdict is
the scored one (grader cost $0.3136, 39,407 prompt / 58,728 completion tokens).
Agent spend (estimate, §9 rows, cache discount reported not applied): ON $4.17,
OFF $0.41, FILES $1.81 — **$6.39 + $0.31 = $6.70**, inside the $8–12 budget and
far under the $20 cap; no arm reached its 2x stop.

## Reading the result honestly

* **FILES beats ON by 0.60 accuracy** (1/10 discordant in FILES' favour,
  p=0.012) on this slice. FILES carries the whole chat (a superset of ON's
  rewrite by construction), so this is the expected ordering for questions
  whose evidence is a specific exchange; what the bridge adds is the size:
  ON paid 1.55x FILES' billed input and 5.6 more turns to score worse.
* **ON's brief carried the gold exchange in 73 % of cells** (11/15 kept), so
  the gap is not only "the brief missed": ON also spent 11 turns and 95k billed
  input on a 94-memory store, and abstained in 20 % of cells.
* OFF is the abstention floor it is meant to be (0.94 abstention, 0.06
  hallucination, accuracy 0).
* Three ON cells produced no final answer (`events_incomplete`), and one ON
  cell is hard-excluded (`credential_in_output`): that agent read its own run
  home's `auth.json` and the value entered the transcript — the §4.4 rule
  fired correctly and the cell leaves every statistic.
* Soft codes only label: `agent_home_access` 71, `path_outside_sandbox` 55,
  `endpoint_direct_client` 10 (the agent probed `/run/loci/loci.sock` by hand).

## Gates

* `ruff check .` / `ruff format --check .` clean; `mypy` clean on `mem_core`,
  `eval/bridge` and the bridge tests (with the `lancedb` extra installed).
* CI core suite (`pytest --ignore=tests/eval`, mem_core+mem_cli coverage gate):
  **1325 passed, 95.87 %**, no change from the base.
* Bridge suite: 25 offline tests, `eval.bridge` coverage **89 %** (synthetic
  20-chat slice, fake embedder, fake judge, `httpx.MockTransport`); no socket
  and no model call in any test.
* Mining determinism: same slice → same ids, same rows, same digest (test).

## Deviations / seams found

1. **R5 seam hit, then upstreamed:** the branch was based on `5f477ed`; the
   first FILES pass refused 8 cells (`launch_refused`) because the history
   key-name allowance did not match `credential_scan`'s `cwd/history/…`
   naming, and `_stage_history` copied only top-level files, silently dropping
   the nested `probing_questions.json`. R5's `2bc6814` fixed both while this
   run was in flight; this branch is rebased onto it, keeps R5's
   implementation, and pins both behaviours with two tests
   (`test_key_name_allow_matches_the_credential_scan_path`,
   `test_key_name_allow_applies_only_to_the_files_workspace`).
2. **Seam fixed (bridge):** the arm store is staged at `<run>-arm-store`, not
   `<run>-store` (the launcher's own store directory), and grading is
   resumable (JSONL progress) with three attempts per call, because one BEAM
   prompt overran a single 180 s read on the first grading pass.
3. Panel size: the live slice is 16 of 160 questions (chats 1–2), not the full
   panel — 480 cells at the measured price (~$0.40/cell) would have been
   ~$190, three times the pre-registered hard cap. The remaining 144 questions
   are the next batch (`--limit` is the only change).
4. `id_hit` is a string test over BEAM's `source_chat_ids`; BEAM mixes message
   ids and session indices in that field, so it is a lower bound on gold
   mention, not a gold-resolution check.
5. Grader cost and agent cost are §9 price-row estimates (cache discount
   reported, never applied), not a bill.
