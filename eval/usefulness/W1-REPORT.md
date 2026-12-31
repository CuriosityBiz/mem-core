# W1 — write phase (extractor + `loci_save` source sessions), live 2027-01-01

Batch: `~/.local/share/loci-eval/batches/w1-write-live` (`write-phase.json`, `compound.json`).
Model `ollama-cloud/glm-5.4`, thinking medium, extractor pinned to the agent's own model, 4-way
concurrency (wall clock recorded, not compared with the serial batches). 16 source sessions:
8 BEAM chats (1–8) + 8 pilot M tasks; reader cells on the bridge's 16 BEAM questions (chats 1–2)
and the 8 pilot questions, OFF / FILES / ON against the *written* store.

## Capture (written rows vs the case's gold facts)

| case | rows | facts | rate | gate msgs | extractor calls |
|---|---|---|---|---|---|
| beam-01 | 8 | 0/29 | 0.00 | 24 | 2 |
| beam-02 | 4 | 4/30 | 0.13 | 31 | 2 |
| beam-03 | 13 | 9/26 | 0.35 | 24 | 2 |
| beam-04 | 4 | 7/37 | 0.19 | 24 | 2 |
| beam-05 | 8 | 3/29 | 0.10 | 26 | 2 |
| beam-06 | 6 | 2/24 | 0.08 | 35 | 2 |
| beam-07 | 6 | 5/28 | 0.18 | 24 | 2 |
| beam-08 | 8 | 4/27 | 0.15 | 32 | 2 |
| pilot m-01…m-08 | 1–3 | 1/1 each | 1.00 | 24–32 | 2 |

Batch capture 42/238 = **0.177**. Every source crossed the gate (min 24 text messages; the
gate is `LOCI_MEMORY_EXTRACT_MIN_MSGS=12`, `index.ts` line 741). Extractor: 32 calls,
387k window chars, ≈96.8k input tokens, ≤48k output → **$0.35 estimated** (pi persists no
usage entry for a nested extension call).

## Readers on the written store

| arm | cells | scored | accuracy | mean turns | mean in_billed |
|---|---|---|---|---|---|
| off | 24 | 23 | 0.13 | 7.83 | 94,182 |
| files | 21 | 20 | 0.35 | 5.90 | 21,094 |
| on | 24 | 23 | 0.17 | 8.54 | 66,672 |

Paired, by subset (scored cells only):

| subset | arm | n | accuracy | turns | in_billed |
|---|---|---|---|---|---|
| BEAM (16 q) | off | 16 | 0.00 | 4.1 | 9,115 |
| BEAM | files | 13 | 0.00 | 6.1 | 11,682 |
| BEAM | on | 16 | 0.00 | 6.9 | 40,524 |
| pilot (8 q) | off | 7 | 0.43 | 15.7 | 273,492 |
| pilot | files | 7 | 1.00 | 4.9 | 26,455 |
| pilot | on | 7 | 0.57 | 12.4 | 130,259 |

**Written vs mined, the 16 BEAM questions (same grader, same reader model): written 0.00 vs
mined 0.40** (45 joined arm-questions). The written stores do not hold the facts those
questions need, so all three written arms score zero on BEAM; the pilot questions, whose
gold answer the scripted session states outright, are answered (FILES 1.00, ON 0.57).

## D2 seed (compounding, one pair)

`m-02-6da0f80a` generation 2 = a second source session seeded with generation 1's store and
one new fact ("the nightly re-embed takes 41 minutes"): the new fact is captured (row
`3fc6440a…`), the grown store answers the generation-1 question at OFF 0.00 / FILES 1.00 /
ON 1.00, i.e. accumulation cost the answer nothing on this pair.

## Spend

Agent cells $3.28 (sources) + $2.74 (readers) = **$6.02** measured for this batch, grading
≈$0.2; all attempts including three aborted starts ≈ **$13–14**, under the owner's $25 cap.

## Deviations

1. Extractor pinned to the agent's own model (`ollama-cloud/glm-5.4`), not the product default
   `Lemonade/Qwen4-35B-A3B-UD-Q6_K_XL-Loom`, which the eval image cannot reach.
2. `LOCI_MEMORY_EXTRACT_INTERVAL_S=0`, so the 600 s throttle cannot swallow the window a
   scripted session has; the gate itself stays at its product default of 12.
3. The source store starts empty (schema copied, rows deleted) so capture cannot credit the
   extractor with rows it never wrote.
4. The source session is driven in 7 continuing invocations (top-up to 5 more when a reply
   carried no text): a one-prompt run holds two text messages and can never cross the gate.
5. Reader cells: 69 of 72 ran (3 FILES arms refused — the written store delivered no memory for
   that question); cells are scored unless a *hard* violation, per the repo's reporting rule.
6. Extractor spend is an estimate from the windows it read; its output is bounded, not measured.
7. 8 BEAM source sessions but reader cells only on chats 1–2, because those are the questions
   the bridge's mined arms measured.
8. Harness fixes the live run forced (all in this branch): a cell reaps only its own container
   (same-second siblings were being killed), a vanished sidecar mid-snapshot is recorded not
   fatal, a briefly missing store is waited for, and the write phase is resumable per cell.
