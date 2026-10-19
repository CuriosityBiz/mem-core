# PLAN.md

Roadmap for Tantu. Phases are ordered by risk: find out whether the core idea works before polishing anything around it.

## Goal

A local-first, cross-platform memory system for AI assistants that:

- stores conversations verbatim, shared across related projects,

- retrieves by routing to a room and searching locally, with positional bias and strand spreading,

- works with Claude Code via hooks and MCP, and optionally with phone apps via a remote endpoint,

- ships as a Python package (pip/uv) plus a Tauri app that makes retrieval inspectable; a compiled single-binary distribution is a later, separate phase.

## Success criteria

- Beats a plain hybrid-search baseline (verbatim chunks + vector + full-text + rerank) on our own evaluation set, **or** we cut the features that don't.

- Save hook adds no noticeable delay to a session.

- Several tool instances can write concurrently without data loss.

- Installs and runs on Linux, macOS and Windows without a database server.

## Language plan

**Python reference implementation first; compiled-language port later.** The Phase 0 harness is Python regardless, and the ports-and-adapters design makes the eventual port a mechanical translation of interfaces, not a redesign. The core package is `tantu_core`, distributed as `tantu-mem` on PyPI (the `tantu` name on PyPI is an unrelated language project, verified 2026-10-03; `tantu-mem` is free on both PyPI and crates.io), and the console command stays `tantu`.

The port happens only when a real constraint forces it, in this order: (1) hook latency budgets a Python daemon cannot meet; (2) distribution friction pip cannot solve; (3) a dependency we need has no Python binding.

## Phase 0: Evaluation harness and prototype (Python) — LANDED 2026-10-19

**Status: complete.** 465 tests, 98.41% coverage, ruff + mypy clean. Results in `eval/RESULTS.md` (append-only, rounds 1–7). The retrieval decision per six external review rounds: **the spatial layers were cut — no gain observed in any tested configuration** (routing across four placement families and a rooms-routed sweep against both baselines; bias/trajectory untestable statically; spreading mildly dilutive; rerank reorders at zero net recall and real cost) — **the hybrid baseline (vector + FTS5, RRF) ships**. Embeddings are configuration, not a pin (see the measured window/truncation mechanism). The Phase 1 design is **[docs/DESIGN_V2.md](docs/DESIGN_V2.md)**, which supersedes the retrieval half of docs/design.md.

<details>
<summary>original Phase 0 segment list (historical)</summary>

**Purpose:** decide which spatial features are worth building.

- Export real conversation history into a private, git-ignored dataset.

- Build question/answer pairs with known source chunks (hand-written first, synthetic later).

- Implement retrieval variants as incremental layers over one shared store:

1. Verbatim chunks + vector search (baseline A)

2. + full-text hybrid with rank fusion (baseline B)

3. + cross-encoder reranking (baseline C)

4. + room routing (centroid similarity)

5. + positional bias (recency, proximity, decay)

6. + strand spreading

7. + trajectory prior (room transition model)

8. + decision-model routing (`decision`/`composite` `Router` strategies, opt-in extra) — run atop the best of layers 4/7; report recall lift and cost (routing latency, tokens loaded, escalation rate); cut if the composite never escalates at personal scale ([docs/routing.md](docs/routing.md) §6)

- Metrics: Recall@k (use a stricter measure than "any in top 5"), MRR, tokens loaded, latency, routing-stage latency split out.

- Compare 2 or 3 embedding models.

- Evaluation protocol controls (per MemDelta, arXiv 2606.29914): fix the embedding model across layer comparisons, stratify results by answer-model family, and report write-path cost per variant.

- Benchmark hygiene (from the LoCoMo audit, research-scan.md §7): frozen judge prompt, verified gold answers, multi-run variance, and a full-context-with-same-CoT-prompt baseline. LoCoMo scores swing 30+ points across protocols; single-run, self-judged numbers are not evidence.

- Stretch benchmarks: LoCoMo-Plus (latent-constraint application) once the core set works; LongMemEval-V2's gotchas and premise-awareness categories as a secondary slice (research-scan.md §7).

- Failure attribution: report EvalMem's examiner split (encoding / retrieval / generation) and MemTrace's error taxonomy instead of end-to-end accuracy alone — retrieval is the dominant failure layer at 22.1% in published diagnostics (research-scan.md §6).

- Named comparison targets (both ship today): mempal (Rust rooms/tunnels, one-shot RRF — the scoping-only baseline to beat) and M-flow (path-walk retrieval, LLM-heavy document RAG) — research-scan.md §2–3.

- External validation: run the leading variants on LongMemEval-S and/or LoCoMo alongside our own dataset, so results are comparable to published systems (see docs/research-scan.md).

- Question taxonomy should cover LongMemEval's five abilities (information extraction, multi-session reasoning, temporal reasoning, knowledge updates, abstention) — the latter two are exactly what validity windows and supersession exist for.

**Decision gate:** keep a layer only if it improves results over the previous layer on held-out questions. Record outcomes in `eval/RESULTS.md`.

</details>

## Phase 1: `tantu_core` MVP (Python)

- Package skeleton: `src/tantu_core/`, `src/tantu_cli/`, `pyproject.toml` with a `tantu` console script (typer app), distributed as `tantu-mem` on PyPI. CI on three platforms from day one.

- SQLite schema and migrations: memories, rooms, strands, tunnels, trajectories, transitions. (v2 note: rooms/strands/tunnels/trajectories remain in the schema for compatibility and future revisit; the v2 retrieval path is flat — see DESIGN_V2 §2.)

- Every engine behind a port (see docs/stack.md): `EmbeddingProvider`, `VectorIndex`, `LexicalIndex`, `FusionPolicy`, `Miner`, `Transport`. (v2: `Router`/`ScoringPolicy` are cut from the retrieval path; the measured-rejected branch is preserved in docs/routing.md; an optional `Reranker` port exists but is absent by default.)

- Build against docs/DESIGN_V2.md (the post-Phase-0 retrieval design), with docs/design.md for the store schema, profiles, and explanation records.

- Embedding provider port with an in-process ONNX implementation (fastembed) and an Ollama implementation. **Model is config, not a pin:** `{ model_id, dim, window_tokens, query_prefix }` from one config object; `EMBEDDING_DIM` never appears as a constant outside config (DESIGN_V2 §5); batched embedding mandatory (unbatched peaked 58.8 GB RSS, OOM — measured).

- Vector search via the sqlite-vec extension or exact scan; FTS5 for keyword search; rank fusion.

- Scribe → **Storer**: embed and append verbatim chunks (routing/placement/linking were cut in Phase 0).

- Retrieval with explanation records.

- Concurrency test: multiple writer processes against one file.

## Phase 2: CLI, hooks and MCP (local)

- `tantu save | recall | status | enter | walk`.

- MCP server over stdio (**fastmcp**): `tantu_status`, `tantu_enter`, `tantu_recall`, `tantu_save`, `tantu_walk_history`, `tantu_tunnel`.

- Claude Code integration: periodic save, pre-compaction save, session-end update, all calling the `tantu` CLI (no shell scripts). Measure hook latency in practice; if per-invocation interpreter startup is noticeable, the fallback is a small local daemon (long-lived MCP process holding warm embeddings), not a rewrite.

- Tiered loading: a tiny palace map and entry points at startup, deeper recall on demand.

## Phase 3: Tauri app

Build the retrieval inspector **first**; the pretty graph comes second.

1. Retrieval inspector: for a query, show routing scores, boosts and final ranking.

2. Room view: memories in a room with strands, ordered by position.

3. Palace map: rooms as nodes, tunnels as edges, centroids projected to 2D.

4. Walk replay: animate a session's trajectory.

5. Review queue for flagged contradictions (after Phase 4).

Test the graph view's WebGL behaviour on Linux early, since system webviews differ per platform.

## Phase 4: Decision layer (optional)

- Detect supersession and contradiction between memories with a small local classifier (candidates: a ModernBERT-based relation classifier or a small Qwen-based decision model; verify licences and accuracy first).
- The classifier runs through the `DecisionModel` port — same port as routing, separate adapter and `model_id` (routing.md §9.7).

- Calibrate thresholds on held-out data from our own conversations; do not trust raw probabilities.

- Log which memory drove each decision so mistakes can be audited.

- Never modify verbatim text; only set validity windows and links.

## Phase 5: Remote access (phone apps) — aspirational

**Not scheduled.** Kept as a design reference (the remote zone in design.md §5.3); revisit only if there is real demand. No gate is defined.

- Streamable HTTP MCP transport.

- OAuth flow suitable for the Claude and ChatGPT custom-connector flows (verify current requirements before building).

- Public HTTPS via a tunnel (Tailscale Funnel, Cloudflare Tunnel or similar) from an always-on machine.

- Separate security zone: own credentials, project allowlist, read-mostly tools, rate limits.

- Documentation of the privacy tradeoff: retrieved chunks enter the provider's conversation.

## Phase 6: Packaging and release

- Python packaging: publish `tantu-mem` to PyPI with `uv`/pip installable wheels; console script `tantu`; Python-version floor documented and tested.

- Early test of the ONNX runtime packaging on all platforms (fastembed's model download must be explicit and cacheable, per the offline invariant).

- First-run model download with progress and cache.

- The compiled single-binary distribution is **not** in this phase: it is the future port, triggered by the criteria in the language plan above. When triggered, the crate catalogue in docs/rust-stack.md is the starting point.

- Documentation, example hook configs, README screenshots.

## Data model sketch

```
rooms(room_id, project, name, centroid, entry_memory_id, created_at, last_visited, visit_count)

memories(memory_id, project, room_id, content, embedding, idempotency_key, source_uri, span, observed_at, temporal_rank, centroid_distance, importance, created_at, valid_from, valid_to)

strands(strand_id, source_id, target_id, room_id, weight, link_type, created_at)

tunnels(tunnel_id, memory_a, memory_b, strength, discovered_at)

trajectory_log(session_id, step, room_id, memory_id, timestamp)

room_transitions(from_room, to_room, count, probability)
```

All tables live in one SQLite file. Rooms and memories carry a `project` column so one store can serve several related projects with scoped or cross-project retrieval.

## Open questions

- Names: `tantu-mem` is free on PyPI and crates.io (checked 2026-10-03); `tantu` is taken on PyPI by an unrelated language project and the GitHub repo exists (private, ours). Domains checked 2026-10-10 via RDAP: tantu.io/dev/ai/app/software are taken; **tantu-mem.io, tantumem.io and tantu.sh are available**.

- Vector backend: SQLite extension, exact scan, or LanceDB? Decide with Phase 0 and Phase 1 benchmarks. Candidate comparison and the decision gates live in [docs/vector-backend-comparison.md](docs/vector-backend-comparison.md).

- Which embedding model gives the best room separation at acceptable size? Compare 2 or 3. Shortlist decided 2026-10-10 (registry-verified, details in stack.md §3): `all-MiniLM-L6-v2` (384d floor/control), `snowflake-arctic-embed-m` (768d), `mxbai-embed-large-v1` (1024d); reserves `bge-small-en-v1.5`, `arctic-embed-l`. Phase 0 layer-4 gate (room separation) is the decider — leaderboard MTEB is context, not verdict.

- Chunking strategy: **decided (2026-10-10)** — chunking is per-Miner (the `span` in `Provenance` decides), not a shared Chunker port: turn-based for transcripts, semantic boundaries for document Miners, fixed tiktoken windows as fallback; Phase 0 A/B confirms the transcript default. Research memo: [docs/open-questions.md](docs/open-questions.md) §1.
- Room creation policy: **decided (2026-10-10)** — creation uses the two placement knobs (`room_fit_threshold`, `new_room_min_distance`); merge/split is a deterministic offline consolidation pass (sleep-time pattern): size-triggered split, centroid-proximity merge with a size floor, one short transaction, all thresholds in the config object; implemented Phase 1+, never inline in the Scribe. Research memo: [docs/open-questions.md](docs/open-questions.md) §2.
- Eval harness QA-pair schema: **decided (2026-10-10)** — `{question, gold_answer, source_chunk_ids, ability_tag, answer_model_family}` (LongMemEval five abilities); numeric layer-gate thresholds, k, judge model and dataset size stay Phase 0 measurements. Research memo: [docs/open-questions.md](docs/open-questions.md) §6.
- Routing strategy: **decided (2026-10-10)** — the `Router` port is adopted; `route_scores` moved out of `ScoringPolicy`, scripted routing is a `Router` adapter, and the `DecisionModel` engine port backs the opt-in `decision`/`composite` strategies. Remaining sub-questions tracked in routing.md §9. Design memo: [docs/routing.md](docs/routing.md).

- Cross-machine sync: export/import based (never a live DB file). Format decision (research-scan.md §8): own verbatim-first export primary; optional COGX interop for importing memories from other systems (COGX is a data-archive format with shipped importers); monitor memorywire (an operations protocol, single-author, zero adoption, unstable through v0.5) rather than adopting it.

- Licence: **decided** — Apache-2.0 (the LICENSE file is the reference); README updated to match.

## Risks

| Risk | Mitigation |
|---|---|
| Spatial features give no measurable gain | Phase 0 gate; cut them and ship the strong baseline |
| Embedding runtime packaging breaks on one OS | Test ONNX packaging early on all three platforms |
| Python per-hook startup latency is noticeable | Measure in Phase 2; fallback is a small local daemon (long-lived MCP process), and the compiled port remains the last resort |
| Concurrent writers cause lock contention | WAL, short transactions, busy timeout; fallback to a small local daemon |
| Poisoned stored content steers decisions | Treat memory text as untrusted; audit logs; keep LLM-driven passes opt-in |
| Remote endpoint leaks sensitive memories | Separate zone, allowlist, read-mostly tools |
| Scope creep into a full knowledge graph | Explicit non-goal in AGENT.md |

## Non-goals

- A global knowledge graph or entity resolution.

- LLM summarization at write time as a default.

- Any cloud dependency in the default setup.

- Syncing a live database file through file-sync services.