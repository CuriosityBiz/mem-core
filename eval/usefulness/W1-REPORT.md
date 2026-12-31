# W1 — write phase (extractor + `loci_save` sources), live 2027-01-01
Batch `~/.local/share/loci-eval/batches/w1-write-live` (`write-phase.json`, `compound.json`).
`ollama-cloud/glm-5.4`, thinking medium, extractor = the agent's own model, 4-way (wall clock
recorded, not compared with the serial batches). 16 sources: 8 BEAM chats (1–8) + 8 pilot M
tasks; readers on the bridge's 16 BEAM questions (chats 1–2) and the 8 pilot questions.
**Capture** (rows/facts, gate messages; gate is 12, `index.ts:741`): beam-01 0/29 (8, 24) ·
beam-02 4/30 (4, 31) · beam-03 9/26 (13, 24) · beam-04 7/37 (4, 24) · beam-05 3/29 (8, 26) ·
beam-06 2/24 (6, 35) · beam-07 5/28 (6, 24) · beam-08 4/27 (8, 32) · pilot m-01…m-08 1/1 each
(1–3 rows, 24–32). Batch **42/238 = 0.177**; all 16 sources crossed the gate; 8/8 pilot cases
pass capture, 0/8 BEAM cases do.
**Readers on the written store** (mean per arm; cells/scored):
| arm | cells | scored | acc | turns | in_billed | cost |
|---|---|---|---|---|---|---|
| off | 24 | 23 | 0.13 | 7.8 | 94,182 | $1.16 |
| files | 21 | 20 | 0.35 | 5.9 | 21,094 | $0.34 |
| on | 24 | 23 | 0.17 | 8.5 | 66,672 | $1.02 |
Paired by subset (scored only) — BEAM 16 q: off 0.00 / 16, files 0.00 / 13, on 0.00 / 16
(turns 4.1 / 6.1 / 6.9; in_billed 9,115 / 11,682 / 40,524). Pilot 8 q: off 0.43 / 7, files
1.00 / 7, on 0.57 / 7 (turns 15.7 / 4.9 / 12.4; in_billed 273,492 / 26,455 / 130,259).
ON−OFF on the written store: BEAM 0.00, pilot +0.14; FILES beats ON on the pilot (1.00 vs 0.57)
because the written memories are already the facts, rendered as files without recall cost.
**Written vs mined, the same 16 BEAM questions and the same grader/reader model: written 0.00
vs mined 0.40** (45 joined arm-questions). The written stores lack the facts those questions
need, so every written arm scores zero on BEAM; the mined arms answer 40%.
**Extractor cost**: 32 calls, 387k window chars ≈ 96.8k input tokens, ≤48k output → **$0.35
estimated** (pi persists no usage entry for a nested extension call, so this is windows ×
chars/4 and the extension's own output bound, not a measurement).
**Spend**: agent cells $3.28 sources + $2.74 readers = **$6.02**; grading ≈$0.2; all attempts
incl. three aborted starts ≈ **$13–14**, under the $25 cap. **D2 seed** (`m-02…` gen 2, seeded
with gen 1's store + one new fact): new fact captured, OFF 0.00 / FILES 1.00 / ON 1.00 on the
gen-1 question — accumulation cost the answer nothing on this pair.
**Deviations**: extractor = the agent's model, not the unreachable default
`Lemonade/Qwen4-35B-A3B-UD-Q6_K_XL-Loom`; `LOCI_MEMORY_EXTRACT_INTERVAL_S=0` (throttle vs one
window, gate itself default); the source store starts empty so capture cannot credit unwritten
rows; the session is 7 continuing invocations (+≤5 top-ups) — a one-prompt run holds 2 text
messages and cannot cross the gate; 69 of 72 reader cells ran (3 FILES arms refused: no memory
delivered for that question), cells are scored unless a *hard* violation; BEAM readers on chats
1–2 only, the questions the mined arms measured; harness fixes this run forced: per-cell
container reaping (same-second siblings were killed), a vanished sidecar mid-snapshot, a briefly
missing store, cell-level resume.
