# PLAN.md

Roadmap for Tantu. Phases are ordered by risk: find out whether the core idea works before polishing anything around it.

## Goal

A local-first, cross-platform memory system for AI assistants that:

- stores conversations verbatim, shared across related projects,

- retrieves by routing to a room and searching locally, with positional bias and strand spreading,

- works with Claude Code via hooks and MCP, and optionally with phone apps via a remote endpoint,

- ships as a single binary plus a Tauri app that makes retrieval inspectable.

## Success criteria

- Beats a plain hybrid-search baseline (verbatim chunks + vector + full-text + rerank) on our own evaluation set, **or** we cut the features that don't.

- Save hook adds no noticeable delay to a session.

- Several tool instances can write concurrently without data loss.

- Installs and runs on Linux, macOS and Windows without a database server.

## Phase 0: Evaluation harness and prototype (Python)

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

- Metrics: Recall@k (use a stricter measure than "any in top 5"), MRR, tokens loaded, latency.

- Compare 2 or 3 embedding models.

- Evaluation protocol controls (per MemDelta, arXiv 2606.29914): fix the embedding model across layer comparisons, stratify results by answer-model family, and report write-path cost per variant.
- Benchmark hygiene (from the LoCoMo audit, research-scan.md §7): frozen judge prompt, verified gold answers, multi-run variance, and a full-context-with-same-CoT-prompt baseline. LoCoMo scores swing 30+ points across protocols; single-run, self-judged numbers are not evidence.
- Stretch benchmarks: LoCoMo-Plus (latent-constraint application) once the core set works; LongMemEval-V2's gotchas and premise-awareness categories as a secondary slice (research-scan.md §7).
- Failure attribution: report EvalMem's examiner split (encoding / retrieval / generation) and MemTrace's error taxonomy instead of end-to-end accuracy alone — retrieval is the dominant failure layer at 22.1% in published diagnostics (research-scan.md §6).
- Named comparison targets (both ship today): mempal (Rust rooms/tunnels, one-shot RRF — the scoping-only baseline to beat) and M-flow (path-walk retrieval, LLM-heavy document RAG) — research-scan.md §2–3.

- External validation: run the leading variants on LongMemEval-S and/or LoCoMo alongside our own dataset, so results are comparable to published systems (see docs/research-scan.md).

- Question taxonomy should cover LongMemEval's five abilities (information extraction, multi-session reasoning, temporal reasoning, knowledge updates, abstention) — the latter two are exactly what validity windows and supersession exist for.

**Decision gate:** keep a layer only if it improves results over the previous layer on held-out questions. Record outcomes in `eval/RESULTS.md`.

## Phase 1: `tantu-core` MVP (Rust)

- Workspace, CI on three platforms, `cargo-dist` skeleton.

- SQLite schema and migrations: memories, rooms, strands, tunnels, trajectories, transitions.

- Every engine behind a port (see docs/rust-stack.md): `EmbeddingProvider`, `VectorIndex`, `LexicalIndex`, `GraphStore`, `ScoringPolicy`, `Miner`, `Transport`. Graph stays in SQL tables + petgraph in-process — embedded graph DBs are dead ends (kuzu archived, cozo dormant, verified 2026-10-02).

- Build against docs/design.md: domain model, EngineRegistry, the Scribe/Walker pipelines, and the profile matrix (embedded → replicated → distributed).

- Embedding provider trait with an in-process ONNX implementation and an Ollama implementation.

- Vector search via SQLite extension or exact scan; FTS5 for keyword search; rank fusion.

- Scribe: route, place, link, update centroid (only the pieces that survived Phase 0).

- Retrieval with explanation records.

- Concurrency test: multiple writer processes against one file.

## Phase 2: CLI, hooks and MCP (local)

- `tantu save | recall | status | enter | walk`.

- MCP server over stdio: `tantu_status`, `tantu_enter`, `tantu_recall`, `tantu_save`, `tantu_walk_history`, `tantu_tunnel`.

- Claude Code integration: periodic save, pre-compaction save, session-end update, all calling the single binary (no shell scripts).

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

- Calibrate thresholds on held-out data from our own conversations; do not trust raw probabilities.

- Log which memory drove each decision so mistakes can be audited.

- Never modify verbatim text; only set validity windows and links.

## Phase 5: Remote access (phone apps)

- Streamable HTTP MCP transport.

- OAuth flow suitable for the Claude and ChatGPT custom-connector flows (verify current requirements before building).

- Public HTTPS via a tunnel (Tailscale Funnel, Cloudflare Tunnel or similar) from an always-on machine.

- Separate security zone: own credentials, project allowlist, read-mostly tools, rate limits.

- Documentation of the privacy tradeoff: retrieved chunks enter the provider's conversation.

## Phase 6: Packaging and release

- Release binaries per platform with `cargo-dist`; static musl build on Linux; universal or per-arch macOS builds; MSVC on Windows.

- Early test of the ONNX runtime packaging on all platforms.

- First-run model download with progress and cache.

- Documentation, example hook configs, README screenshots.

## Data model sketch

```

rooms(room_id, project, name, centroid, entry_memory_id, created_at, last_visited, visit_count)

memories(memory_id, project, room_id, content, embedding, temporal_rank,

centroid_distance, importance, created_at, valid_from, valid_to)

strands(source_id, target_id, room_id, weight, link_type, created_at)

tunnels(tunnel_id, memory_a, memory_b, strength, discovered_at)

trajectory_log(session_id, step, room_id, memory_id, timestamp)

room_transitions(from_room, to_room, count, probability)

```

All tables live in one SQLite file. Rooms and memories carry a `project` column so one store can serve several related projects with scoped or cross-project retrieval.

## Open questions

- Is `tantu` available on crates.io, GitHub and as a domain? Fallback names: `tantu-mem`, `tantu-rs`. **Checked 2026-10-03:** `tantu` and `tantu-mem` are free on crates.io; the GitHub repo exists (private). Domain still unchecked.

- Vector backend: SQLite extension, exact scan, or LanceDB? Decide with Phase 0 and Phase 1 benchmarks.

- Which embedding model gives the best room separation at acceptable size? Compare 2 or 3.

- Chunking strategy: fixed windows, turn-based, or semantic boundaries?

- Room creation policy: how far from existing centroids must a new room be, and when should rooms merge or split?

- Cross-machine sync: export/import based (never a live DB file). Format decision (research-scan.md §8): own verbatim-first export primary; optional COGX interop for importing memories from other systems (COGX is a data-archive format with shipped importers); monitor memorywire (an operations protocol, single-author, zero adoption, unstable through v0.5) rather than adopting it.

- Which phone-app flows actually work from mobile once a connector is configured? Test before investing in Phase 5.

- Licence: README/PLAN say "MIT proposed", but the LICENSE file on disk is Apache-2.0 — reconcile before publishing.

## Risks

| Risk | Mitigation |

|---|---|

| Spatial features give no measurable gain | Phase 0 gate; cut them and ship the strong baseline |

| Embedding runtime packaging breaks on one OS | Test ONNX packaging early on all three platforms |

| Concurrent writers cause lock contention | WAL, short transactions, busy timeout; fallback to a small local daemon |

| Poisoned stored content steers decisions | Treat memory text as untrusted; audit logs; keep LLM-driven passes opt-in |

| Remote endpoint leaks sensitive memories | Separate zone, allowlist, read-mostly tools |

| Scope creep into a full knowledge graph | Explicit non-goal in AGENT.md |

## Non-goals

- A global knowledge graph or entity resolution.

- LLM summarization at write time as a default.

- Any cloud dependency in the default setup.

- Syncing a live database file through file-sync services.