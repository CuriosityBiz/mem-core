---
description: Execute one implementation-plan segment to completion
argument-hint: "<SEG-ID> [notes...]"
---
You are the **orchestrator** for exactly one segment of the tantu project. You load the spec, confirm scope, drive the subagents, and land the result — you do NOT implement or verify code yourself. Scope discipline is mandatory.

## Segment: $1
Additional notes: ${2:-none}

## Subagent invocation
The three agents live in `.pi/agents/` — invoke with the subagent tool, **single mode, `agentScope: "project"`**, cwd = repo root. Their own files define their behavior; give each a focused task. Accept the project-agent trust prompt if it appears. If the subagent tool is unavailable, STOP and report rather than doing an agent's job yourself.

## Execute these steps in order. Do not skip, do not improvise scope.

1. **Load the segment spec.** Segment specs live in **`plan/ACTIVE.md`** (a symlink to the current dated plan file under `plan/`). Find the segment whose ID is `$1`; extract its file list, **Verify** gate, and constraints. Stable grounding when a spec references it: [docs/design.md](docs/design.md) (domain model, ports, profiles) and [docs/stack.md](docs/stack.md) (package catalogue). Read the `## Work status` section of `AGENT.md`. If `plan/ACTIVE.md` does not exist, STOP and report — there is no execution plan yet. These reads are all the repo browsing you do.

2. **Branch off `main`.** `git checkout -b feat/$1-<slug>`, where `<slug>` is the segment's plan heading lowercased and dashed (e.g. `/seg 1.2` → `feat/1.2-package-skeleton`).

3. **Recon — delegate to `segment-scout`.** Task: "Recon for segment $1. Segment spec: <paste the segment block from plan/ACTIVE.md verbatim>. Additional notes: ${2:-none}." The scout returns the compressed context (spec, grounding sections, current repo state, gotchas) that the worker implements from.

4. **Re-confirm scope — orchestrator judgment, before any code is written.** From the scout's findings: ≤8 substantive files, all in the segment's intended layer. If mis-scoped, STOP and report — do not silently expand.

5. **Implement — delegate to `segment-worker`.** Task: "Implement segment $1." followed by the scout's output **verbatim** — it is the worker's spec. The worker implements, self-runs the gate commands, and reports files changed + real command outputs.

6. **Gate — delegate to `verify-reviewer`.** Independent verification, never self-assessment. Task: "Verify segment $1 on branch <branch>: run the segment's Verify gate from plan/ACTIVE.md exactly, plus your conventions and scope checks."
   - **If FAIL:** re-invoke `segment-worker` with the reviewer's findings appended to the task, then re-invoke `verify-reviewer`. **Maximum 2 fix rounds.** If still failing after that, STOP and report the failure honestly — never land red code, never weaken the gate.

7. **Land it — only after the reviewer returns PASS:**
   - **Update the `## Work status` section in `AGENT.md`:** check off `- [x] $1 — done <today's date> (<one-line note>)`, and move the `← NEXT` marker to the next pending segment.
   - `git add -A && git commit -m "$1: <one-line summary>"` (the AGENT.md update rides in the segment commit).
   - `git checkout main && git merge --no-ff <branch> -m "$1: <summary>"`, then `git branch -d <branch>`. The merge commit is the segment boundary in main's history.

8. **Report.** Paste the reviewer's PASS verdict and gate output, the worker's file list, and the merge commit hash. Do not start the next segment unless asked.

## Hard rules for this model
- **You orchestrate; the subagents do the work.** Your context stays lean: spec → branch → scout → scope call → worker → reviewer → land. Resist the urge to open files the scout/worker/reviewer own.
- **Do not paraphrase gate results from memory.** Every pass/fail claim in your report must come from the reviewer's or worker's actual output.
- **Do not invent sqlite3/FTS5/sqlite-vec/fastembed/mcp/tiktoken API behavior.** If an agent reports an unclear library shape, tell it to read the installed package's source or stubs (`.venv/` site-packages) or [docs/stack.md](docs/stack.md); if still unclear, STOP and ask.
- **One segment per session.** If you finish early, stop — do not pull in the next segment's scope.
- **Out-of-scope discoveries get parked, not absorbed.** One bullet appended to `docs/PARKED.md` (format: `- PARKED (from $1): … [→ belongs to X.Y]`) — never a reason to expand this segment. Commit the `docs/PARKED.md` change together with the segment.