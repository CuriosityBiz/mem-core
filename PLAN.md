# PLAN.md

Roadmap for MemCore. Phases are ordered by risk: find out whether the core idea works before polishing anything around it.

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

**Python reference implementation first; compiled-language port later.** The Phase 0 harness is Python regardless, and the ports-and-adapters design makes the eventual port a mechanical translation of interfaces, not a redesign. The core package is `mem_core`, distributed as `mem-core` on PyPI (the `mem-core` name on PyPI is an unrelated language project, verified 2026-10-03; `mem-core` is free on both PyPI and crates.io), and the console command stays `mem-core`.

The port happens only when a real constraint forces it, in this order: (1) hook latency budgets a Python daemon cannot meet; (2) distribution friction pip cannot solve; (3) a dependency we need has no Python binding.

## Phase 0: Evaluation harness and prototype (Python) — LANDED 2026-10-19

**Status: complete.** 465 tests, 98.41% coverage, ruff + mypy clean. Results in `eval/RESULTS.md` (append-only, rounds 1–7). The retrieval decision per six external review rounds: **the spatial layers were cut — no gain observed in any tested configuration** (routing across four placement families and a rooms-routed sweep against both baselines; bias/trajectory untestable statically; spreading mildly dilutive; rerank reorders at zero net recall and real cost) — **the hybrid baseline (vector + FTS5, RRF) ships**. Embeddings are configuration, not a pin (see the measured window/truncation mechanism). The Phase 1 design is **[docs/design.md](docs/design.md)** (the original spatial draft is archived at docs/archive/design.md).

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

8. + decision-model routing (`decision`/`composite` `Router` strategies, opt-in extra) — run atop the best of layers 4/7; report recall lift and cost (routing latency, tokens loaded, escalation rate); cut if the composite never escalates at personal scale ([docs/archive/routing.md](docs/archive/routing.md) §6)

- Metrics: Recall@k (use a stricter measure than "any in top 5"), MRR, tokens loaded, latency, routing-stage latency split out.

- Compare 2 or 3 embedding models.

- Evaluation protocol controls (per MemDelta, arXiv 2606.29914): fix the embedding model across layer comparisons, stratify results by answer-model family, and report write-path cost per variant.

- Benchmark hygiene (from the LoCoMo audit, archive/research-scan.md §7): frozen judge prompt, verified gold answers, multi-run variance, and a full-context-with-same-CoT-prompt baseline. LoCoMo scores swing 30+ points across protocols; single-run, self-judged numbers are not evidence.

- Stretch benchmarks: LoCoMo-Plus (latent-constraint application) once the core set works; LongMemEval-V2's gotchas and premise-awareness categories as a secondary slice (archive/research-scan.md §7).

- Failure attribution: report EvalMem's examiner split (encoding / retrieval / generation) and MemTrace's error taxonomy instead of end-to-end accuracy alone — retrieval is the dominant failure layer at 22.1% in published diagnostics (archive/research-scan.md §6).

- Named comparison targets (both ship today): mempal (Rust rooms/tunnels, one-shot RRF — the scoping-only baseline to beat) and M-flow (path-walk retrieval, LLM-heavy document RAG) — archive/research-scan.md §2–3.

- External validation: run the leading variants on LongMemEval-S and/or LoCoMo alongside our own dataset, so results are comparable to published systems (see docs/archive/research-scan.md).

- Question taxonomy should cover LongMemEval's five abilities (information extraction, multi-session reasoning, temporal reasoning, knowledge updates, abstention) — the latter two are exactly what validity windows and supersession exist for.

**Decision gate:** keep a layer only if it improves results over the previous layer on held-out questions. Record outcomes in `eval/RESULTS.md`.

</details>

## Phase 1: `mem_core` MVP (Python)

**Segment plan (ACTIVE):** [docs/plan/2026-10-20-phase1.md](docs/plan/2026-10-20-phase1.md) — 18 build segments + 5 memory-quality frontier segments, each `/seg`-sized for the local worker.

- Package skeleton: `src/mem_core/`, `src/mem_cli/`, `pyproject.toml` with a `mem-core` console script (typer app), distributed as `mem-core` on PyPI. CI on three platforms from day one.

- SQLite schema and migrations: memories, **topics** (the spool taxonomy: `topic_id`, category, sub_category — see docs/design.md §11), **strands** (typed links, any scope). The v1 rooms/tunnels/trajectories/transitions tables are dropped — the measured-rejected spatial branch is preserved in docs/archive/routing.md; a `room_id`-shaped migration column survives for one release if needed for compat.

- Every engine behind a port (see docs/stack.md): `EmbeddingProvider`, `VectorIndex`, `LexicalIndex`, `FusionPolicy`, `SessionSource`, `Classifier`, `Exchange`, `Miner`. (post-Phase-0: `Router`/`ScoringPolicy` are cut from the retrieval path; the measured-rejected branch is preserved in docs/archive/routing.md; an optional `Reranker` port exists but is absent by default.) Embedded graph DBs remain dead ends (kuzu archived, cozo dormant, verified 2026-10-02) — strands are plain SQL tables.

- Build against docs/design.md (the post-Phase-0 design), with docs/archive/design.md retained as store-schema reference (v1 retrieval superseded).

- Embedding provider port with an in-process torch implementation (sentence-transformers 6.1.0 — default since segment 0.19; fastembed/ONNX demoted to catalogue swap-in) and an Ollama implementation. **Model is config, not a pin:** `{ model_id, dim, window_tokens, query_prefix }` from one config object; `EMBEDDING_DIM` never appears as a constant outside config (docs/design.md §5); batched embedding mandatory (unbatched peaked 58.8 GB RSS, OOM — measured).

- Vector search via the sqlite-vec extension or exact scan; FTS5 for keyword search; rank fusion.

- Write path: chunk verbatim, **assign topic** (provenance-derived default; `Classifier` adapters optional — eval-gated per docs/design.md §11), embed batched, append idempotently. (The v1 Scribe's route/place/link was cut in Phase 0.)

- Retrieval with explanation records (both leg lists + fused order; embedder id).

- Export/import via `Exchange` (docs/design.md §12): canonical `mem-core-export` NDJSON, file/git/S3 adapters, merge-safe import by content-derived key, re-embed on model mismatch.

- Concurrency test: multiple writer processes against one file.

## Phase 2: CLI, hooks and MCP (local)

- `mem-core save | recall | status | enter | walk`.

- MCP server over stdio (**fastmcp**): `mem_core_status`, `mem_core_enter`, `mem_core_recall`, `mem_core_save`, `mem_core_walk_history`, `mem_core_tunnel`.

- Claude Code integration: periodic save, pre-compaction save, session-end update, all calling the `mem-core` CLI (no shell scripts). Measure hook latency in practice; if per-invocation interpreter startup is noticeable, the fallback is a small local daemon (long-lived MCP process holding warm embeddings), not a rewrite.

- Tiered loading: a tiny cluster map and entry points at startup, deeper recall on demand.

## Phase 3: Tauri app

Build the retrieval inspector **first**; the pretty graph comes second.

1. Retrieval inspector: for a query, show both leg lists (vector + lexical), the fused ranking, and the explanation record.

2. Topic browser: topics → categories → memories with strands.

3. Strand map: memories as nodes, strands as edges.

4. Session-trail replay: animate a session's recall history (parked with the walk concept; build after the frontier work, if ever).

5. Review queue for flagged contradictions (after Phase 4).

Test the graph view's WebGL behaviour on Linux early, since system webviews differ per platform.

## Phase 4: Decision layer (optional)

- Detect supersession and contradiction between memories with a small local classifier (candidates: a ModernBERT-based relation classifier or a small Qwen-based decision model; verify licences and accuracy first).
- The classifier runs through the `Classifier` port (shared with topic classification; docs/design.md §11). The v1 `DecisionModel` lineage is preserved in docs/archive/routing.md §9.7.

- Calibrate thresholds on held-out data from our own conversations; do not trust raw probabilities.

- Log which memory drove each decision so mistakes can be audited.

- Never modify verbatim text; only set validity windows and links.

## Phase 5: Remote access (phone apps) — aspirational

**Not scheduled.** Kept as a design reference (the remote zone in docs/archive/design.md §5.3); revisit only if there is real demand. No gate is defined.

- Streamable HTTP MCP transport.

- OAuth flow suitable for the Claude and ChatGPT custom-connector flows (verify current requirements before building).

- Public HTTPS via a tunnel (Tailscale Funnel, Cloudflare Tunnel or similar) from an always-on machine.

- Separate security zone: own credentials, project allowlist, read-mostly tools, rate limits.

- Documentation of the privacy tradeoff: retrieved chunks enter the provider's conversation.

## Phase 6: Packaging and release

- Python packaging: publish `mem-core` to PyPI with `uv`/pip installable wheels; console script `mem-core`; Python-version floor documented and tested.

- Early test of the ML runtime packaging on all platforms (sentence-transformers/torch model download must be explicit and cacheable, per the offline invariant; the ONNX swap-in carries the same requirement).

- First-run model download with progress and cache.

- The compiled single-binary distribution is **not** in this phase: it is the future port, triggered by the criteria in the language plan above. When triggered, the crate catalogue in docs/rust-stack.md is the starting point.

- Documentation, example hook configs, README screenshots.

## Data model sketch (v2)

```
topics(topic_id, project, name, category, sub_category, created_at)

memories(memory_id, project, topic_id, content, embedding, idempotency_key, source_uri, span, observed_at, importance, created_at, valid_from, valid_to)

strands(strand_id, source_id, target_id, link_type, weight, created_at)
```

All tables live in one SQLite file. Memories carry `project` and `topic_id` so one store serves several projects with scoped or cross-project retrieval (filters, not routing — docs/design.md §11). The v1 schema (rooms/tunnels/trajectory_log/room_transitions) is superseded; recorded in docs/archive/design.md.

## Open questions

- Names: `mem-core` is free on PyPI and crates.io (checked 2026-10-03); `mem-core` is taken on PyPI by an unrelated language project and the GitHub repo exists (private, ours). Domains checked 2026-10-10 via RDAP: mem-core.io/dev/ai/app/software are taken; **mem-core.io, memcore.io and mem-core.sh are available**.

- Vector backend: **decided (2026-10-18, Phase 0 gate)** — sqlite-vec (bit-identical recall to exact scan and LanceDB; record in eval/RESULTS.md). Exact-scan fallback adapter retained. Candidate memo: [docs/archive/vector-backend-comparison.md](docs/archive/vector-backend-comparison.md).

- Embedding model: **open by design** — models are configuration (docs/design.md §5); Phase 0 measured a 4-way statistical tie at n=61 with window size the real differentiator (§4 mechanism table). Recorded default: mxbai-embed-large-v1, provisional. The pin between gemma-300m and mxbai awaits the held-out QA set (one of the frontier prerequisites).

- Topic taxonomy: **decided (2026-10-19)** — every memory has a topic (spool), category/sub-category optional; provenance-derived by default, `Classifier` adapters eval-gated (docs/design.md §11).

- Chunking strategy: **decided (2026-10-10)** — chunking is per-Miner (the `span` in `Provenance` decides), not a shared Chunker port: turn-based for transcripts, semantic boundaries for document Miners, fixed tiktoken windows as fallback; Phase 0 A/B confirms the transcript default **on the token-cost gate** (quality leg confounded by truncation — eval/RESULTS.md round 6 §E). Research memo: [docs/archive/open-questions.md](docs/archive/open-questions.md) §1.
- Eval harness QA-pair schema: **decided (2026-10-10)** — `{question, gold_answer, source_chunk_ids, ability_tag, answer_model_family}` (LongMemEval five abilities). Research memo: [docs/archive/open-questions.md](docs/archive/open-questions.md) §6.
- v1 room/routing decisions (creation policy, Router port): **superseded (2026-10-19)** — the spatial branch was Phase-0-measured and cut. History: [docs/archive/open-questions.md](docs/archive/open-questions.md) §2, [docs/archive/routing.md](docs/archive/routing.md).

- Cross-machine sync: **landed (2026-12-18, Stage G)** — clusters: shared git repos of one Markdown file per memory; `mem-core sync <cluster>` runs pull → judge (off by default) → push with counts-only reports, so two users can share memories in both directions with no LLM anywhere. Design: docs/design.md §13; executable plan: docs/plan/ACTIVE.md §3. The earlier `Exchange` export design (docs/design.md §12) remains for one-shot export/import: export/import based (never a live DB file), merge-safe by content-derived keys, re-embed on model mismatch; file/git/S3 adapters. Optional COGX interop and the memorywire watch-list remain as the original scan recorded ([docs/archive/research-scan.md](docs/archive/research-scan.md) §8).

- Licence: **decided** — Apache-2.0 (the LICENSE file is the reference); README updated to match.

## Risks

| Risk | Mitigation |
|---|---|
| ~~Spatial features give no measurable gain~~ — **materialized; Phase 0 cut executed, hybrid baseline ships** | Evidence: eval/RESULTS.md; design: docs/design.md |
| Topic auto-classification underperforms provenance derivation at personal scale | Eval gate before the `Classifier` defaults (docs/design.md §11); provenance floor guarantees a topic regardless |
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