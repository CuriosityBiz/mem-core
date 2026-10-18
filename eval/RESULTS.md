<!-- bench-vector: thresholds pinned before first measured run -->

## Vector gate-2 benchmark (segment 0.15)

Thresholds — constants in `eval/bench_vector.py`, pinned **before**
the first measured run (guesses pending 0.16 calibration):

- recall@k gap (vec0 vs exact scan): abs diff ≤ 0.0000 (sqlite-vec 0.1.9 is brute force; any gap signals a bench bug)
- rank agreement (vec0 vs exact scan, identical top-k): ≥ 1.0000
- per-room p95 latency budgets (ms): exact_scan: 100->60ms, 500->150ms, 2000->450ms, 5000->1200ms; vec0: 100->20ms, 500->40ms, 2000->120ms, 5000->300ms; lexical: 100->20ms, 500->40ms, 2000->120ms, 5000->300ms
- fallback budget for unlisted room sizes: 2000ms

FTS5 side pinned (vector-backend-comparison.md §7 gate 1): lexical
rows are the fixed reference; only the vector backend varies.

| date | backend | room_size | k | queries | recall@k | recall_diff_vs_exact | rank_agreement | mean_ms | p95_ms | ok |
|------|---------|-----------|---|---------|----------|----------------------|----------------|---------|--------|-----|
| 2026-10-18T16:46:39.927265+00:00 | exact_scan | 100 | 3 | 5 | 1.0000 | - | - | 6.381 | 6.436 | PASS |
| 2026-10-18T16:46:39.927306+00:00 | vec0 | 100 | 3 | 5 | 1.0000 | +0.0000 | 1.0000 | 0.366 | 0.697 | PASS |
| 2026-10-18T16:46:39.927311+00:00 | lexical | 100 | 3 | 5 | 1.0000 | - | - | 0.240 | 0.252 | PASS |
| 2026-10-18T16:46:39.927314+00:00 | exact_scan | 500 | 3 | 5 | 1.0000 | - | - | 30.703 | 30.863 | PASS |
| 2026-10-18T16:46:39.927318+00:00 | vec0 | 500 | 3 | 5 | 1.0000 | +0.0000 | 1.0000 | 0.409 | 0.525 | PASS |
| 2026-10-18T16:46:39.927320+00:00 | lexical | 500 | 3 | 5 | 1.0000 | - | - | 0.300 | 0.330 | PASS |
| 2026-10-18T16:46:39.927323+00:00 | exact_scan | 2000 | 3 | 5 | 1.0000 | - | - | 122.024 | 123.369 | PASS |
| 2026-10-18T16:46:39.927326+00:00 | vec0 | 2000 | 3 | 5 | 1.0000 | +0.0000 | 1.0000 | 0.652 | 0.878 | PASS |
| 2026-10-18T16:46:39.927328+00:00 | lexical | 2000 | 3 | 5 | 1.0000 | - | - | 0.547 | 0.620 | PASS |
| 2026-10-18T16:46:39.927330+00:00 | exact_scan | 5000 | 3 | 5 | 1.0000 | - | - | 306.196 | 309.979 | PASS |
| 2026-10-18T16:46:39.927332+00:00 | vec0 | 5000 | 3 | 5 | 1.0000 | +0.0000 | 1.0000 | 1.081 | 1.387 | PASS |
| 2026-10-18T16:46:39.927334+00:00 | lexical | 5000 | 3 | 5 | 1.0000 | - | - | 0.627 | 0.860 | PASS |

## Embedding model comparison — 2026-10-18T20:45:42.166491+00:00 (real dataset, qa_pairs, k=3)

Placement write cost measured explicitly (PARKED 0.10 — layer-4 place_all on a fresh store fed the same corpus, excluded from per-query latency columns):

- model_id: sentence-transformers/all-MiniLM-L6-v2
- memories_placed: 105
- rooms_assigned: 30
- time_s: 0.075087

Metrics stratified per ``answer_model_family`` (MemDelta protocol):

| model_id | variant | answer_model_family | n_pairs | recall@k | mrr | tokens_loaded | mean_latency_s |
|----------|---------|---------------------|---------|---------|-----|---------------|----------------|
| 2026-10-18T20:45:42.324750+00:00 | sentence-transformers/all-MiniLM-L6-v2 | layer1 | qa_pairs | 0.4706 | 0.5490 | 45435 | 0.003433 | 0.000000 | 0.000000 | 0 | information_extraction: 0.5000; knowledge_updates: 0.7500; multi_session_reasoning: 0.6250; temporal_reasoning: 0.5000; abstention: 0.0000 |
| sentence-transformers/all-MiniLM-L6-v2 | layer1 | glm-5.2 | 13 | 0.5769 | 0.6410 | 34896 | 0.002506 |
| sentence-transformers/all-MiniLM-L6-v2 | layer1 | glm-5.3 | 4 | 0.1250 | 0.2500 | 10539 | 0.002606 |
| 2026-10-18T20:45:42.497224+00:00 | sentence-transformers/all-MiniLM-L6-v2 | layer2 | qa_pairs | 0.5000 | 0.5882 | 52308 | 0.003163 | 0.000000 | 0.000000 | 0 | information_extraction: 0.5000; knowledge_updates: 1.0000; multi_session_reasoning: 0.6250; temporal_reasoning: 0.5000; abstention: 0.0000 |
| sentence-transformers/all-MiniLM-L6-v2 | layer2 | glm-5.2 | 13 | 0.6154 | 0.6923 | 39736 | 0.003259 |
| sentence-transformers/all-MiniLM-L6-v2 | layer2 | glm-5.3 | 4 | 0.1250 | 0.2500 | 12572 | 0.003191 |
| 2026-10-18T20:46:18.167742+00:00 | sentence-transformers/all-MiniLM-L6-v2 | layer3 | qa_pairs | 0.4412 | 0.5000 | 46956 | 2.089991 | 0.000000 | 0.000000 | 0 | information_extraction: 0.4167; knowledge_updates: 0.7500; multi_session_reasoning: 0.6250; temporal_reasoning: 0.5000; abstention: 0.0000 |
| sentence-transformers/all-MiniLM-L6-v2 | layer3 | glm-5.2 | 13 | 0.4615 | 0.5000 | 39319 | 0.347961 |
| sentence-transformers/all-MiniLM-L6-v2 | layer3 | glm-5.3 | 4 | 0.3750 | 0.5000 | 7637 | 0.361784 |

## Embedding model comparison — 2026-10-18T20:46:54.418305+00:00 (real dataset, qa_pairs, k=3)

Placement write cost measured explicitly (PARKED 0.10 — layer-4 place_all on a fresh store fed the same corpus, excluded from per-query latency columns):

- model_id: snowflake/snowflake-arctic-embed-m
- memories_placed: 105
- rooms_assigned: 3
- time_s: 0.115912

Metrics stratified per ``answer_model_family`` (MemDelta protocol):

| model_id | variant | answer_model_family | n_pairs | recall@k | mrr | tokens_loaded | mean_latency_s |
|----------|---------|---------------------|---------|---------|-----|---------------|----------------|
| 2026-10-18T20:46:54.647995+00:00 | snowflake/snowflake-arctic-embed-m | layer1 | qa_pairs | 0.0588 | 0.0882 | 6243 | 0.008857 | 0.000000 | 0.000000 | 0 | information_extraction: 0.1667; knowledge_updates: 0.0000; multi_session_reasoning: 0.0000; temporal_reasoning: 0.0000; abstention: 0.0000 |
| snowflake/snowflake-arctic-embed-m | layer1 | glm-5.2 | 13 | 0.0385 | 0.0769 | 4195 | 0.008159 |
| snowflake/snowflake-arctic-embed-m | layer1 | glm-5.3 | 4 | 0.1250 | 0.1250 | 2048 | 0.008583 |
| 2026-10-18T20:46:54.980299+00:00 | snowflake/snowflake-arctic-embed-m | layer2 | qa_pairs | 0.2941 | 0.2941 | 30147 | 0.008918 | 0.000000 | 0.000000 | 0 | information_extraction: 0.3333; knowledge_updates: 0.5000; multi_session_reasoning: 0.5000; temporal_reasoning: 0.0000; abstention: 0.0000 |
| snowflake/snowflake-arctic-embed-m | layer2 | glm-5.2 | 13 | 0.3462 | 0.3077 | 25281 | 0.008902 |
| snowflake/snowflake-arctic-embed-m | layer2 | glm-5.3 | 4 | 0.1250 | 0.2500 | 4866 | 0.009255 |
| 2026-10-18T20:47:02.312957+00:00 | snowflake/snowflake-arctic-embed-m | layer3 | qa_pairs | 0.5000 | 0.5196 | 44077 | 0.417779 | 0.000000 | 0.000000 | 0 | information_extraction: 0.5833; knowledge_updates: 1.0000; multi_session_reasoning: 0.6250; temporal_reasoning: 0.2500; abstention: 0.0000 |
| snowflake/snowflake-arctic-embed-m | layer3 | glm-5.2 | 13 | 0.5385 | 0.5256 | 37010 | 0.362552 |
| snowflake/snowflake-arctic-embed-m | layer3 | glm-5.3 | 4 | 0.3750 | 0.5000 | 7067 | 0.392387 |

## Embedding model comparison — 2026-10-18T20:48:31.991734+00:00 (real dataset, qa_pairs, k=3)

Placement write cost measured explicitly (PARKED 0.10 — layer-4 place_all on a fresh store fed the same corpus, excluded from per-query latency columns):

- model_id: mixedbread-ai/mxbai-embed-large-v1
- memories_placed: 105
- rooms_assigned: 1
- time_s: 0.172091

Metrics stratified per ``answer_model_family`` (MemDelta protocol):

| model_id | variant | answer_model_family | n_pairs | recall@k | mrr | tokens_loaded | mean_latency_s |
|----------|---------|---------------------|---------|---------|-----|---------------|----------------|
| 2026-10-18T20:48:32.523409+00:00 | mixedbread-ai/mxbai-embed-large-v1 | layer1 | qa_pairs | 0.5882 | 0.6373 | 45827 | 0.024515 | 0.000000 | 0.000000 | 0 | information_extraction: 0.6667; knowledge_updates: 1.0000; multi_session_reasoning: 0.6250; temporal_reasoning: 0.7500; abstention: 0.0000 |
| mixedbread-ai/mxbai-embed-large-v1 | layer1 | glm-5.2 | 13 | 0.6538 | 0.7308 | 35398 | 0.022986 |
| mixedbread-ai/mxbai-embed-large-v1 | layer1 | glm-5.3 | 4 | 0.3750 | 0.3333 | 10429 | 0.023201 |
| 2026-10-18T20:48:33.408519+00:00 | mixedbread-ai/mxbai-embed-large-v1 | layer2 | qa_pairs | 0.5588 | 0.6373 | 46134 | 0.023961 | 0.000000 | 0.000000 | 0 | information_extraction: 0.6667; knowledge_updates: 1.0000; multi_session_reasoning: 0.6250; temporal_reasoning: 0.5000; abstention: 0.0000 |
| mixedbread-ai/mxbai-embed-large-v1 | layer2 | glm-5.2 | 13 | 0.6154 | 0.6795 | 37270 | 0.024043 |
| mixedbread-ai/mxbai-embed-large-v1 | layer2 | glm-5.3 | 4 | 0.3750 | 0.5000 | 8864 | 0.024327 |
| 2026-10-18T20:48:41.621449+00:00 | mixedbread-ai/mxbai-embed-large-v1 | layer3 | qa_pairs | 0.5000 | 0.5784 | 44099 | 0.453652 | 0.000000 | 0.000000 | 0 | information_extraction: 0.5000; knowledge_updates: 0.7500; multi_session_reasoning: 0.6250; temporal_reasoning: 0.7500; abstention: 0.0000 |
| mixedbread-ai/mxbai-embed-large-v1 | layer3 | glm-5.2 | 13 | 0.5385 | 0.6026 | 34191 | 0.390618 |
| mixedbread-ai/mxbai-embed-large-v1 | layer3 | glm-5.3 | 4 | 0.3750 | 0.5000 | 9908 | 0.395807 |

## Phase-0 default model pin (segment 0.16)

`mxbai-embed-large-v1` (mixedbread-ai/mxbai-embed-large-v1, 1024d) is
pinned as the Phase-0 layer-run default (`DEFAULT_MODEL` in
`eval/run_eval.py`, `--model` optional).

Decision basis — the three real-dataset comparison sections above
(17 QA pairs, 105-doc corpus, k=3, no walk-state layers):

- Best overall recall and MRR on the leading variants: layer1
  0.5882 / 0.6373 and layer2 0.5588 / 0.6373, ahead of
  all-MiniLM-L6-v2 (layer1 0.4706 / 0.5490) and
  snowflake-arctic-embed-m (layer1 0.0588 / 0.0882 vector-only).
- Ahead or tied on both `answer_model_family` strata
  (glm-5.2: 0.6538 layer1 recall; glm-5.3: 0.3750, tied best).
- arctic-embed-m is only competitive behind the layer3 reranker
  (0.5000); layer3 does not beat the winning layer1 with mxbai, so the
  reranker is not part of the pin.

Reported follow-up (out of segment scope): `EMBEDDING_DIM` (384) in
`eval/_store/types.py` and the `FastEmbedProvider` default no longer
match the pinned model's 1024d and need a separate flip.
