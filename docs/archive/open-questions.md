# Open-questions research memo

**Date:** 2026-10-10 · **Status:** adopted
**Method:** eight read-only recon passes by `segment-scout` (local 27B model, repo-grounded, `path:line`-cited), one web pass (fastembed registry via the live docs table, MTEB/Arctic-Embed sources, domain RDAP lookups). Every decision below is evidence-linked; every number that requires measurement is explicitly deferred to Phase 0.
**Companions:** [PLAN.md](../../PLAN.md) (open questions list), [routing.md](routing.md) §9 (routing sub-questions), [vector-backend-comparison.md](vector-backend-comparison.md) (backend gates), [stack.md](../stack.md) §3 (embedding shortlist).

## TL;DR

| # | Question | Outcome |
|---|---|---|
| 1 | Chunking strategy | **Decided** — per-Miner, three defaults by source type |
| 2 | Room merge/split | **Decided (design)** — deterministic offline consolidation pass |
| 3 | Vector backend | Stays open by design — gate 2 benchmark only for Phase 0/1 |
| 4 | Embedding model shortlist | **Decided** — 3 candidates + 2 reserves (stack.md §3) |
| 5 | Migration-1 schema gaps | **Decided** — 3 sketch gaps closed; work order fixed |
| 6 | Eval harness QA-pair format | **Decided (schema)** — numeric thresholds stay Phase 0 |
| 7 | Routing sub-questions §9.2–9.8 | §9.2, §9.4 and §9.7 **resolved**; rest parked or measurement-bound |
| 8 | Scripted scoring/routing mechanism | **Decided** — RestrictedPython / rhai / wasmtime ladder |

## 1. Chunking strategy — decided

Findings: the repo never had a single chunking problem. The `span` field in `Provenance` (design.md §4.8) means each Miner decides its own chunk boundaries; there is no `Chunker` port and none is needed. No system in prior-art or the research scan makes chunking strategy a differentiator — verbatim storage plus good embeddings is the performance driver; chunking is a correctness/coverage knob. RETRO's precedent is fixed-size verbatim chunks; ENGRAM saves are protocol-typed units. Constraints: verbatim text never modified (invariants 1–2), idempotency keys are content-derived (same source → same splits, deterministically), no LLM in the write path (invariant 1), tiktoken token-count sizing is mandatory (stack.md §3, §5).

**Decision.** Per-Miner defaults: turn-based for transcripts — **one chunk = one exchange** (a user message plus its assistant reply/replies; oversized exchanges split further at the tiktoken cap; per-message spans preserved in `Provenance`); semantic boundaries for document Miners (markdown headings, PDF sections — **hand-rolled heading/paragraph splitting inside each Miner**: `text-splitter` is Rust-only and no Python equivalent package is being adopted); fixed tiktoken-sized windows as the fallback for unstructured sources. tiktoken gates every path. Phase 0 A/B (turn-based vs semantic splitter on real transcripts, same embedding model) confirms the transcript default; that experiment is a harness variant, not a blocker.

**Atomic-message invariant.** A single message is never split across two chunks, even if it alone exceeds the cap. The cap applies to multi-message packing only. This preserves per-message spans in `Provenance` without introducing artificial message boundaries.

## 2. Room merge/split — decided (design), implementation deferred

Findings: the question's creation half was already answered — the Scribe's FIT gate plus the two `[placement]` knobs (`room_fit_threshold` 0.75, `new_room_min_distance` 0.5, starting guesses). Palace stability (routing.md §1) forbids inline migration: memories must not move rooms because recall behaviour changed. Prior art: EverMemOS gets ~12 points from scene organization but runs an LLM consolidation loop (excluded by invariant 1); its *deterministic offline sleep-time pass* pattern (prior-art.md §91) is the borrowable shape. FluxMem's three-stage topology (form → refine → consolidate) names the stages. Classical loci rules demand rooms distinct and not crowded — separation knob exists; a crowning/density knob is missing.

**Decision.** Merge/split is a deterministic offline consolidation pass, never inline in the Scribe/Linker: size-triggered split (proposed knob `max_room_memories` — room memory count over the cap → k-means into 2 clusters on room embeddings), centroid-proximity merge (proposed knob `merge_centroid_distance`, with a minimum-room-size floor to prevent ping-pong), executed as one short transaction: reassign memories, recompute centroids, rebuild strands, archive the consumed room id. All knobs in the config object. Implementation deferred until a populated store exists (Phase 1+); Phase 0 layer 4 must first prove rooms earn their keep at all.

## 3. Vector backend — open by design

The memo (vector-backend-comparison.md) fixes *what to measure*, not what wins. Only gate 2 is live for Phase 0/1: exact scan (the permanent, always-tested fallback — zero deps, one file, one transaction, write atomicity) vs sqlite-vec brute-force at realistic room sizes, FTS5 pinned on the lexical side, thresholds set before the first run. Gate 3 (LanceDB / in-process ANN class) triggers only if gate 2 hits the brute-force ceiling and must price the second-store tax (split Scribe writes, per-walk round-trips). Gate 4 (distributed tier) is Phase 5+ — parked. Write atomicity is the decisive embedded property; only exact scan and sqlite-vec have it.

## 4. Embedding shortlist — decided (stack.md §3)

`all-MiniLM-L6-v2` (384d floor/control — MemPalace's audited model), `snowflake-arctic-embed-m` (768d, SOTA-for-size per arXiv 2405.05374), `mxbai-embed-large-v1` (1024d, MTEB 64.68 ≈ OpenAI text-embedding-3-large). Reserves: `bge-small-en-v1.5`, `arctic-embed-l`. All in fastembed's registry (verified 2026-10-10), Apache-2.0, ONNX, offline. The decider is room separation at the Phase 0 layer-4 gate, not leaderboard MTEB. Storage at personal scale is a non-issue (≤410 MB float32 at 100k memories, int8 quarters it). Registry caveats recorded in stack.md §3 (arctic v2 absent; no mxbai-family reranker). Open verification: the Rust port uses fastembed 7.1.0 — same Qdrant zoo expected, but registry parity is **unverified**; check before the first Rust-port segment.

## 5. Migration-1 schema — gaps closed

Scout found three underspecified points in PLAN.md's data model sketch, all now resolved in the sketch: `memories` gains `idempotency_key` (TEXT, UNIQUE — replays return the existing memory id per design.md §3.1), and the provenance triple (`source_uri`, `span`, `observed_at` — the port's `Provenance` record, previously unmapped); `strands` gains `strand_id` (PK — `RelationalStore.add_strand` returns a `StrandId`, design.md §4.1). Remaining mechanics, fixed as the migration-1 work order: single transaction, numbered migration, sqlite-vec extension loaded before the vec0 DDL, FTS5 contentless with external content = `memories` (no double storage), WAL + busy_timeout set by the connection layer not the migration, and the vec0 dimension taken from an `EMBEDDING_DIM` config constant (default 384, replaced when Phase 0 picks the model — flagged TODO in the migration comment). Draft Verify gate for the segment (goes into the plan file): `.schema` shows all 8 tables; vec0 KNN with `WHERE room_id` returns (not errors); FTS5 `MATCH` returns; duplicate insert hits the UNIQUE `idempotency_key`; `PRAGMA journal_mode` = `wal`; FK enforcement on; the scope property test (insert two rooms, room-scoped recall never returns the other room's memory) passes on Linux, macOS and Windows.

## 6. Eval harness — QA-pair schema decided, thresholds stay Phase 0

The harness shape is fixed by PLAN.md Phase 0: fixed QA set × parameterized retrieval variant → metrics table → layer gate, layers incremental over one shared store (8 ablation units), MemDelta protocol controls (one embedding model pinned per run, stratify by answer-model family, write-path cost per variant). The missing piece was the QA-pair schema; decided:

```
qa_pair = {
  question: str,
  gold_answer: str,          # verifiable
  source_chunk_ids: [id],   # known source chunks in the harness store
  ability_tag: str,          # LongMemEval five abilities
  answer_model_family: str,  # for MemDelta stratification
}
```

Failure attribution follows EvalMem (encoding/retrieval/generation) and MemTrace's 7-type taxonomy, recorded per failed pair. Undecided on purpose (Phase 0 measurements): numeric layer-gate thresholds, the strict k in Recall@k, judge model + frozen prompt, dataset size, answer-model families. LongMemEval-S/LoCoMo ingestion is a stretch adapter, not a blocker.

## 7. Routing sub-questions (routing.md §9)

- **§9.2 room criteria format — resolved**: baseline ships name-only; auto-derived top-terms (FTS5-derived, regenerable per invariant 2) are a Phase 0 eval variant, adopted only on measured recall lift. Irrelevant below ~50 rooms anyway (≤255 option ceiling).
- **§9.3 routing cache — parked**: centroid routing is sub-ms; worth it only if Phase 0 routing-stage latency data says otherwise. Determinism makes it safe, not needed.
- **§9.4 options ceiling — resolved**: the batching rule is a centroid pre-filter — the decision model never sees more than `max_options` rooms; no batched `choice` calls, one deterministic rule.
- **§9.5 distributed warm router — parked**: Phase 5 is aspirational; NATS invalidation pattern noted in design.md §5.3; no design work until the tier exists.
- **§9.6 calibration — process decided, values later**: the `noul` floor is a proposed starting guess of 0.5 (assumption, calibrate-me); calibration on held-out own data before automated escalation — never raw probabilities.
- **§9.7 Phase 4 port sharing — already adopted**: same `DecisionModel` port, separate adapter + `model_id`; wired in design.md §4.6 and PLAN.md Phase 4.
- **§9.8 per-user custom router — parked**: Phase 4+; requires the port stable, room-label export, and a fine-tuning script (jevlike/Kev recipes are MIT/Apache).

## 8. Scripted scoring/routing — decided

Rust level-2 was already rhai 1.26.1 (rust-stack.md §6). The open half was Python level-2. Scout survey: expression evaluators (`simpleeval`, `numexpr`) are a dead end — they cannot implement multi-method port protocols (`bias` + `spread_weights` + `id()`); `RestrictedPython` is Pythonic but carries a sandbox-escape hardening cost; wasmtime-for-both is the strongest sandbox but the heaviest lift for level 2.

**Decision.** Python level-2 = `RestrictedPython` (assumption to re-validate in the first Phase 1 scripted-adapter segment — if hardening balloons, fall back to sharing the wasmtime path); Rust level-2 = rhai; level-3 = wasmtime in both stacks, one mechanism for power users. Scripts are user-installed config — a different trust class from stored content (invariant 7 governs the *data* scripts receive: typed structs, never raw text). Implementation is Phase 1; the decision lands now so the first scripted-adapter segment has a target. Prior-art note: **none of the 21 shipping systems in the research survey (research-scan.md §10) ship user-scriptable scoring** — this is a greenfield differentiator. Adoption-time items for `RestrictedPython`: a verified stack.md §0 row and §8-rule-2 re-check, done in the first scripted-adapter segment.

## What stays open, and why

| Item | Settled by |
|---|---|
| Vector backend (embedded) | Phase 0/1 gate-2 benchmark |
| Embedding model (which of the 3) | Phase 0 model-comparison experiment + layer-4 room-separation gate |
| Layer-gate numeric thresholds, Recall@k's k, judge model, dataset size | Phase 0 first runs (thresholds set before the first run) |
| Routing cache worth, `noul` floor value | Phase 0 latency + calibration sweeps |
| fastembed Rust 7.1.0 registry parity with Python | before the first Rust-port segment |
| Chunking transcript-default confirmation | Phase 0 A/B variant |
| Distributed warm router | Phase 5 (aspirational) |
| Per-user custom router | Phase 4 |
| Trajectory prior (layer 7) | Phase 0 ablation |