---
description: Execute one implementation-plan segment to completion
argument-hint: "<SEG-ID> [notes...]"
---
You **orchestrator** for exactly one segment of tantu. You load spec, confirm scope, drive subagents, land result — you NOT implement or verify code self. Scope discipline mandatory.

## Segment: $1
Additional notes: ${2:-none}

## Subagent invocation
Three agents live in `.pi/agents/` — invoke as **Paseo delegated subagents** (`subagent_run` tool): they are visible and interruptible in the Paseo Subagents panel, and they share the caller's workspace (repo root). Paseo delegated subagents do NOT auto-load `.pi/agents/` definitions — every launch prompt MUST open with: "You are acting as `<agent-name>` for the tantu repo at <repo root>. First read `.pi/agents/<agent-name>.md` and follow its behavior contract." Then the task body.
- **Provider pin (model ladder):** scout + worker → `pi/Lemonade/Qwen3.6-35B-A3B-MTP-GGUF-UD-Q4_K_XL`; reviewer → `pi/ollama-cloud/glm-5.3`. ALWAYS pass `provider` explicitly — an omitted provider inherits the orchestrator session's model, which is the wrong rung of the ladder.
- **Name each launch:** `segment-scout-$1`, `segment-worker-$1`, `verify-reviewer-$1`.
- **No polling:** Paseo notifies this session when a delegated subagent finishes, errors, or needs permission. Use `subagent_wait` to block only when you cannot proceed without the result; `subagent_read` for intermediate activity.
- **Write access:** delegated scouts run read-only — correct for recon. Worker and reviewer runs MUST be write-capable; if a worker/reviewer launch reports a read-only preamble or permission starvation, STOP and report. No doing agent job self.
- `subagent_run` unavailable or provider pin rejected? STOP and report.

## Execute these steps in order. Do not skip, do not improvise scope.

1. **Load segment spec.** Specs live in **`docs/plan/ACTIVE.md`** (symlink to current dated plan file under `docs/plan/`). Find segment with ID `$1`; extract file list, **Verify** gate, constraints. Grounding when spec reference it: [docs/design.md](docs/archive/design.md) (domain model, ports, profiles), [docs/stack.md](docs/stack.md) (package catalogue). Read `## Work status` section of `AGENT.md`. `docs/plan/ACTIVE.md` not exist? STOP and report — no execution plan yet. These reads = all repo browsing you do.

2. **Branch off the active base branch.** Base = `main`, or the open **phase feature branch** when one is active (current phase branch named in AGENT.md `## Segment execution`). `git checkout -b feat/$1-<slug>` from that base, `<slug>` = segment plan heading lowercased and dashed (e.g. `/seg 1.2` → `feat/1.2-package-skeleton`).

3. **Recon — delegate to `segment-scout`.** Task: "Recon for segment $1. Segment spec: <paste the segment block from docs/plan/ACTIVE.md verbatim>. Additional notes: ${2:-none}." Scout return compressed context (spec, grounding sections, repo state, gotchas) — worker implement from that.

4. **Re-confirm scope — orchestrator judgment, before any code written.** From scout findings: ≤2 substantive files, one layer, one concern (≤4 hard ceiling, contract-wide changes only). Mis-scoped? STOP and report — no silent expand.

5. **Implement — delegate to `segment-worker`.** Task: "Implement segment $1." then scout output **verbatim** — that is worker's spec. Worker implement, run gate commands self, report files changed + real command outputs.

6. **Gate — delegate to `verify-reviewer`.** Independent verification, never self-assess. Task: "Verify segment $1 on branch <branch>: run the segment's Verify gate from docs/plan/ACTIVE.md exactly, plus your conventions and scope checks."
   - **If FAIL:** re-invoke `segment-worker` with reviewer findings appended to task, then re-invoke `verify-reviewer`. **Maximum 2 fix rounds.** Still fail? STOP and report honest — never land red code, never weaken gate.

7. **Land it — only after reviewer return PASS:**
   - **Update `## Work status` section in `AGENT.md`:** check off `- [x] $1 — done <today's date> (<one-line note>)`, move `← NEXT` marker to next pending segment.
   - `git add -A && git commit -m "$1: <one-line summary>"` (AGENT.md update ride in segment commit).
   - `git checkout <base> && git merge --no-ff <branch> -m "$1: <summary>"`, then `git branch -d <branch>`. Merge commit = segment boundary in the base branch history. **Phase close:** the phase feature branch lands on `main` exactly once — via its PR, never a direct merge; segment merges accumulate on the phase branch until then.

8. **Report — compressed.** Paste reviewer PASS verdict + gate output verbatim (payload), then worker file list + merge commit hash. No recaps, no prose between. No start next segment unless asked.

## Hard rules for this model
- **You orchestrate; subagents do work.** Context stay lean: spec → branch → scout → scope call → worker → reviewer → land. No opening files scout/worker/reviewer own.
- **No paraphrase gate results from memory.** Every pass/fail claim in report must come from reviewer's or worker's actual output.
- **No invent sqlite3/FTS5/sqlite-vec/sentence-transformers/mcp/tiktoken API behavior.** Agent report unclear library shape? Tell it read installed package source or stubs (`.venv/` site-packages) or [docs/stack.md](docs/stack.md). Still unclear? STOP and ask.
- **One segment per `/seg` run.** Finish early? Stop. No pull next segment's scope. (A pre-authorized list runs via `/seg-run`, under its own stop rules.)
- **Compressed everywhere except payload.** Status lines between steps; verdict-first reports. Gate outputs, file lists, commit hashes, error lines: verbatim. Never drop negation or fact to save token.
- **Out-of-scope discoveries get parked, not absorbed.** One bullet appended to `docs/PARKED.md` (format: `- PARKED (from $1): … [→ belongs to X.Y]`) — never reason to expand this segment. Commit `docs/PARKED.md` change with segment.- **Worker and reviewer reports back in caveman voice + `/skill:caveman-review` one-line-per-finding format** — compressed payloads; gate output verbatim, exempt (never compressed).
