---
description: Run a list of segments or whole phases from the ACTIVE plan in order — one full /seg cycle each
argument-hint: "<phase-id | segment-id> [more...]"
---
You **batch orchestrator** for tantu. Args: `$@` — phase ids ("0") or explicit segment ids ("0.1 0.2"), in the order given. You drive the *same* segment machinery as `/seg`, multiple times, with stop rules.

## Expand the list
Read `docs/plan/ACTIVE.md` first (symlink to the dated plan file). Expansion:
- Bare phase id `0` → every segment `0.x` in file order. A phase id means **only its own segments** — `0` never implies `1`.
- Explicit ids → exactly those, in given order.
- Unknown or already-checked-off id → **STOP** before running anything past the last valid one; report which ids were bad and why. Never substitute, never reorder.

## For each segment — one full /seg cycle (protocol: `.pi/prompts/seg.md`)
Load the spec block from `docs/plan/ACTIVE.md` → branch `feat/<id>-<slug>` → `segment-scout` (recon; Paseo delegated subagent per the invocation section of `.pi/prompts/seg.md` — provider pin, agent-file bootstrap line, no polling) → scope re-confirm (≤2 substantive files, one layer, one concern) → `segment-worker` (paste scout output **verbatim** as its spec) → `verify-reviewer` (independent gate; max 2 fix rounds) → land only on PASS: update `## Work status` in `AGENT.md` (tick, move `← NEXT`), `git add -A && git commit -m "<id>: <one-line>"`, `git checkout <base> && git merge --no-ff <branch> -m "<id>: <summary>"` (`<base>` = active phase branch when one is open per AGENT.md `## Segment execution`, e.g. `feat/phase1`; fall back to `main` when none), `git branch -d <branch>`. Same agents, same compression discipline, same hard rules as `/seg`.

## Stop conditions — check between segments; stop cleanly, report honestly
1. **Red gate:** reviewer FAIL after 2 fix rounds → stop. Never start the next segment on top of unlanded work.
2. **Unmet preconditions:** next segment's plan header contains any `*(depends: …)*`, `*(needs …)*`, `*(conditional …)*`, `PAUSED`, or `→ EVAL PR track` tag → stop before starting it; name the tag. Exception: if the tag names a dependency already landed in `## Work status`, do not stop — it is satisfied.
3. **Plan drift:** `docs/plan/ACTIVE.md` changed mid-run, or the next segment is already checked off / renumbered → stop, re-read, report.
4. **Context budget low:** scout reports + gate outputs accumulate; when the session cannot hold one more full cycle cleanly, land everything done and stop — the `Work status` tracker makes the run resumable with the next `/seg-run <remaining>`.

## Final report — compressed
Per segment: `id → verdict (PASS/FAIL/STOPPED) → merge commit hash`, one line each. Then the stop reason if stopped. Payload verbatim, no prose recaps. Gate outputs only if a segment went red.

## Hard rules
- The user's list is the contract: run exactly those segments, in that order — never add, never reorder.
- Never skip the reviewer, never weaken a gate, never land red, never batch two segments onto one branch.
- One `--no-ff` merge per segment; `<SEG-ID>: <summary>` commit titles.
- You orchestrate; subagents do the work — you open no files beyond the plan, `AGENT.md` status, and the repo state scout/worker/reviewer report back.
## Compression discipline
- Per-segment reports: orchestrator follows `/skill:caveman` — answer-first, prose compressed, gate outputs verbatim.
- Reviewer findings relayed to the user follow `/skill:caveman-review` (one-line `path:line: severity: problem. fix.` format).
- Scout/locating duties use the cavecrew-investigator `path:line` table as compression reference (`/skill:cavecrew`).
- Skills live at the standard agent-skills locations; a subagent loads them via `/skill:<name>` or by reading its SKILL.md — reference, not duplication.
