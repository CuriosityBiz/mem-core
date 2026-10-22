# Parked discoveries

Out-of-scope findings made during a segment land here — never inside the segment. One bullet per discovery, format:

`- PARKED (from <SEG>): <finding> [→ belongs to <segment, plan, or PLAN.md open question>]`

The file is append-only from segment sessions; a parked item is never a reason to expand a segment's scope.
- PARKED (from 0.16): --stratify mode interleaves 12-column main-run rows into 8-column comparison tables in RESULTS.md — markdown column mismatch. fix: suppress or relocate main-row appends in stratify mode. [→ belongs to 0.7 runner polish]
- PARKED (from 0.16): `# type: ignore[call-arg]` papers over the layer3 constructor branch in run_eval.py:460 — a small dispatch table or typed union would remove it. [→ belongs to 1.x port translation or eval runner polish]
- PARKED (from 0.16): EMBEDDING_DIM default (384) in eval/_store/types.py no longer matches the pinned 1024d DEFAULT_MODEL — one-word flip, deferred to keep 0.16 scoped. [→ belongs to next eval-harness segment]
- PARKED (from gemma follow-up): fastembed's content-addressed cache symlinks each file separately; ONNX models with external weight files (model.onnx + model.onnx_data, e.g. google/embeddinggemma-300m) fail to load — ORT rejects external data that escapes the model directory. Manual fix applied (hardlink blob files into the snapshot dir, dedup preserved); a fresh download will recreate the broken layout. Needs a cache-layer fix (co-locate external-data files) before any external-data ONNX model is adopted. [→ belongs to eval harness cache polish or 1.5 EmbeddingProvider adapters]
- PARKED (from 0.19): stale `FastEmbedProvider` docstring references at eval/layer1.py:32 and eval/layer2.py:133 — out of the 0.19 inventory, two-word doc fixes. [→ belongs to the next eval-harness segment]
- PARKED (from 0.19): no unit tests pin query-prefix application and dim-mismatch on a real model (same as pre-swap baseline — would need real-model calls); verified by code inspection + live probe only. [→ belongs to a future fixture-with-pinned-vectors test]
- PARKED (from 1.4): migration runner uses `executescript`, which auto-COMMITs the pending `_migrations` INSERT — a mid-migration failure records the file applied forever (verified by reviewer probe). Fix before ANY migration beyond 001 (1.5+): insert tracking row after successful executescript or wrap explicit BEGIN/COMMIT. [→ belongs to 1.5 RelationalStore segment]
- PARKED (from 1.4): busy_timeout=5000 hard-coded in the migration runner — candidate for config promotion if tuning is ever needed. [→ belongs to a later config segment]
- PARKED (from 1.6): vector-index write wiring (`index_memory` on append) belongs to the Storer (1.13) — the store-level append hook was removed as dead code (never-awaited sync→async call, reviewer probe 1.6/fix1). 1.13's orchestration must call the injected VectorIndex's `index_memory(memory_id, embedding)` after append so vec0 rows stay in parity with memories. [→ belongs to 1.13 Storer]
- PARKED (from 1.8): three one-liners in rrf_fusion: deprecated asyncio.iscoroutinefunction→inspect (py3.16 removal), dead leg0/leg1_label params, dead TYPE_CHECKING block; plus rank-map last-wins-vs-best documented divergence if duplicate ids in one leg ever occur. [→ belongs to a later hygiene pass or 1.14 wiring]
