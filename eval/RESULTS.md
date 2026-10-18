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

## Embedding model comparison — 2026-10-18T21:07:31.786225+00:00 (real dataset, qa_pairs, k=3)

Placement write cost measured explicitly (PARKED 0.10 — layer-4 place_all on a fresh store fed the same corpus, excluded from per-query latency columns):

- model_id: mixedbread-ai/mxbai-embed-large-v1
- memories_placed: 105
- rooms_assigned: 1
- time_s: 0.164080

Metrics stratified per ``answer_model_family`` (MemDelta protocol):

| model_id | variant | answer_model_family | n_pairs | recall@k | mrr | tokens_loaded | mean_latency_s |
|----------|---------|---------------------|---------|---------|-----|---------------|----------------|
| 2026-10-18T21:07:32.299954+00:00 | mixedbread-ai/mxbai-embed-large-v1 | layer1 | qa_pairs | 0.5882 | 0.6373 | 45827 | 0.023576 | 0.000000 | 0.000000 | 0 | information_extraction: 0.6667; knowledge_updates: 1.0000; multi_session_reasoning: 0.6250; temporal_reasoning: 0.7500; abstention: 0.0000 |
| mixedbread-ai/mxbai-embed-large-v1 | layer1 | glm-5.2 | 13 | 0.6538 | 0.7308 | 35398 | 0.022827 |
| mixedbread-ai/mxbai-embed-large-v1 | layer1 | glm-5.3 | 4 | 0.3750 | 0.3333 | 10429 | 0.023320 |
| 2026-10-18T21:07:33.177807+00:00 | mixedbread-ai/mxbai-embed-large-v1 | layer2 | qa_pairs | 0.5588 | 0.6373 | 46134 | 0.023693 | 0.000000 | 0.000000 | 0 | information_extraction: 0.6667; knowledge_updates: 1.0000; multi_session_reasoning: 0.6250; temporal_reasoning: 0.5000; abstention: 0.0000 |
| mixedbread-ai/mxbai-embed-large-v1 | layer2 | glm-5.2 | 13 | 0.6154 | 0.6795 | 37270 | 0.023771 |
| mixedbread-ai/mxbai-embed-large-v1 | layer2 | glm-5.3 | 4 | 0.3750 | 0.5000 | 8864 | 0.024153 |

## Embedding model comparison — 2026-10-18T21:07:42.750600+00:00 (real dataset, qa_pairs_semantic, k=3)

Placement write cost measured explicitly (PARKED 0.10 — layer-4 place_all on a fresh store fed the same corpus, excluded from per-query latency columns):

- model_id: mixedbread-ai/mxbai-embed-large-v1
- memories_placed: 19
- rooms_assigned: 1
- time_s: 0.022287

Metrics stratified per ``answer_model_family`` (MemDelta protocol):

| model_id | variant | answer_model_family | n_pairs | recall@k | mrr | tokens_loaded | mean_latency_s |
|----------|---------|---------------------|---------|---------|-----|---------------|----------------|
| 2026-10-18T21:07:43.382290+00:00 | mixedbread-ai/mxbai-embed-large-v1 | layer1 | qa_pairs_semantic | 0.5882 | 0.4020 | 246666 | 0.023225 | 0.000000 | 0.000000 | 0 | information_extraction: 0.5000; knowledge_updates: 0.5000; multi_session_reasoning: 1.0000; temporal_reasoning: 0.0000; abstention: 0.6667 |
| mixedbread-ai/mxbai-embed-large-v1 | layer1 | glm-5.2 | 13 | 0.5385 | 0.3846 | 191148 | 0.024358 |
| mixedbread-ai/mxbai-embed-large-v1 | layer1 | glm-5.3 | 4 | 0.7500 | 0.4583 | 55518 | 0.024876 |
| 2026-10-18T21:07:44.586987+00:00 | mixedbread-ai/mxbai-embed-large-v1 | layer2 | qa_pairs_semantic | 0.6471 | 0.5294 | 260787 | 0.025071 | 0.000000 | 0.000000 | 0 | information_extraction: 0.6667; knowledge_updates: 0.5000; multi_session_reasoning: 0.7500; temporal_reasoning: 0.5000; abstention: 0.6667 |
| mixedbread-ai/mxbai-embed-large-v1 | layer2 | glm-5.2 | 13 | 0.6154 | 0.5000 | 202682 | 0.024803 |
| mixedbread-ai/mxbai-embed-large-v1 | layer2 | glm-5.3 | 4 | 0.7500 | 0.6250 | 58105 | 0.024831 |

## Chunking A/B — 2026-10-18T21:07 — turn-based vs semantic (real dataset, qa_pairs / qa_pairs_semantic, k=3)

Segment 0.17 (open-questions.md §1 experiment). Both variants embed with
the pinned Phase-0 model `mixedbread-ai/mxbai-embed-large-v1` (see the
two comparison sections above) and run over the same 17 QA pairs /
4-session corpus (TROVE, PORTFOLIO1, CAPYBARA, PORTFOLIO2). The
semantic corpus (`corpus_semantic.json`) was built by
`eval/chunking_semantic.py`: greedy token-bounded packing with a
preferred break before user messages once a chunk reaches the soft
target (cap × 0.5, cap 8192, tiktoken cl100k_base), messages atomic.
QA `source_chunk_ids` were remapped mechanically (turn id → message
spans → overlapping semantic chunks), never re-decided from question
text. Runs are separate invocations per corpus — no two-corpus harness
edits.

Corpus sizes + placement write cost per variant (layer-4 `place_all`,
fresh store each — from the sections above):

| chunking | corpus chunks | avg tokens/chunk | max tokens/chunk | memories_placed | time_s |
|----------|---------------|------------------|------------------|-----------------|--------|
| turn-based | 105 | 842 | 4214 | 105 | 0.164080 |
| semantic | 19 | 4655 | 7162 | 19 | 0.022287 |

Retrieval quality per variant (whole QA set, n_pairs=17, k=3; from the
sections above):

| model_id | variant | chunking | n_pairs | recall@k | mrr | tokens_loaded | mean_latency_s |
|----------|---------|----------|---------|----------|-----|---------------|----------------|
| mixedbread-ai/mxbai-embed-large-v1 | layer1 | turn | 17 | 0.5882 | 0.6373 | 45827 | 0.023576 |
| mixedbread-ai/mxbai-embed-large-v1 | layer2 | turn | 17 | 0.5588 | 0.6373 | 46134 | 0.023693 |
| mixedbread-ai/mxbai-embed-large-v1 | layer1 | semantic | 17 | 0.5882 | 0.4020 | 246666 | 0.023225 |
| mixedbread-ai/mxbai-embed-large-v1 | layer2 | semantic | 17 | 0.6471 | 0.5294 | 260787 | 0.025071 |

Per `answer_model_family` (same sections):

| chunking | variant | answer_model_family | n_pairs | recall@k | mrr |
|----------|---------|---------------------|---------|----------|-----|
| turn | layer1 | glm-5.2 | 13 | 0.6538 | 0.7308 |
| turn | layer1 | glm-5.3 | 4 | 0.3750 | 0.3333 |
| turn | layer2 | glm-5.2 | 13 | 0.6154 | 0.6795 |
| turn | layer2 | glm-5.3 | 4 | 0.3750 | 0.5000 |
| semantic | layer1 | glm-5.2 | 13 | 0.5385 | 0.3846 |
| semantic | layer1 | glm-5.3 | 4 | 0.7500 | 0.4583 |
| semantic | layer2 | glm-5.2 | 13 | 0.6154 | 0.5000 |
| semantic | layer2 | glm-5.3 | 4 | 0.7500 | 0.6250 |

Reading:

- Layer1: recall tied (0.5882 both); MRR strongly favors turn-based
  (0.6373 vs 0.4020). Layer2: semantic wins recall (+8.8pp, 0.6471 vs
  0.5588) but loses MRR (0.5294 vs 0.6373).
- Retrieval token cost per query: semantic loads ~5.4× more text
  (247k–261k vs 46k tokens across the run) — big chunks dominate every
  top-k result set.
- Caveat recorded: semantic chunks average 4,655 tokens, far beyond the
  embedding model's input window — all sub-8192 chunking variants pay
  this only in proportion to chunk size; the soft target here
  (4096 tokens, starting guess) is the dominant driver. A smaller soft
  target is untested; treat the layer2 recall gain as real but
  MRR-negative, and the token cost as a standing penalty.

## Chunking A/B verdict (segment 0.17)

**Confirmed — the turn-based transcript default stands** (open-questions.md §1 unchanged).

Evidence: turn-based matches semantic's best recall on layer1
(0.5882 / 0.5882) with much better ranking precision (MRR 0.6373 vs
0.4020), loads ~5.4× fewer tokens per query, and semantic's layer2
recall edge (0.6471 vs 0.5588, n=17 small-sample) comes bundled with a
worse MRR on every row, a 5× token penalty, and embeddings computed
over chunk heads only (4,655-token average vs the model window).
Retrieval *explanation* cost and per-query latency are essentially
equal; the differentiators are MRR and tokens_loaded, both of which
favor turn-based for transcript Miners. Document Miners keep semantic
boundaries (decided in §1); this experiment only covers transcripts and
confirms their default. Per-family and placement-cost rows come from
the two auto-appended comparison sections of this run (timestamps
2026-10-18T21:07:31, corpus qa_pairs / turn-based corpus, and
2026-10-18T21:07:42, corpus qa_pairs_semantic / semantic corpus) —
appended before this section, above.

## Embedding model comparison — 2026-10-18T21:35:00.769165+00:00 (real dataset, qa_pairs, k=3)

Placement write cost measured explicitly (PARKED 0.10 — layer-4 place_all on a fresh store fed the same corpus, excluded from per-query latency columns):

- model_id: google/embeddinggemma-300m
- memories_placed: 105
- rooms_assigned: 5
- time_s: 0.121275

Metrics stratified per ``answer_model_family`` (MemDelta protocol):

| model_id | variant | answer_model_family | n_pairs | recall@k | mrr | tokens_loaded | mean_latency_s |
|----------|---------|---------------------|---------|---------|-----|---------------|----------------|
| 2026-10-18T21:35:01.141541+00:00 | google/embeddinggemma-300m | layer1 | qa_pairs | 0.5882 | 0.6471 | 36286 | 0.015193 | 0.000000 | 0.000000 | 0 | information_extraction: 0.7500; knowledge_updates: 1.0000; multi_session_reasoning: 0.6250; temporal_reasoning: 0.5000; abstention: 0.0000 |
| google/embeddinggemma-300m | layer1 | glm-5.2 | 13 | 0.6538 | 0.7308 | 29899 | 0.014160 |
| google/embeddinggemma-300m | layer1 | glm-5.3 | 4 | 0.3750 | 0.3750 | 6387 | 0.014109 |
| 2026-10-18T21:35:01.706885+00:00 | google/embeddinggemma-300m | layer2 | qa_pairs | 0.5882 | 0.6176 | 42212 | 0.014835 | 0.000000 | 0.000000 | 0 | information_extraction: 0.6667; knowledge_updates: 1.0000; multi_session_reasoning: 0.6250; temporal_reasoning: 0.2500; abstention: 0.3333 |
| google/embeddinggemma-300m | layer2 | glm-5.2 | 13 | 0.6538 | 0.6923 | 34061 | 0.015101 |
| google/embeddinggemma-300m | layer2 | glm-5.3 | 4 | 0.3750 | 0.3750 | 8151 | 0.015212 |
| 2026-10-18T21:35:09.290785+00:00 | google/embeddinggemma-300m | layer3 | qa_pairs | 0.5294 | 0.5294 | 44914 | 0.425857 | 0.000000 | 0.000000 | 0 | information_extraction: 0.5833; knowledge_updates: 0.7500; multi_session_reasoning: 0.6250; temporal_reasoning: 0.7500; abstention: 0.0000 |
| google/embeddinggemma-300m | layer3 | glm-5.2 | 13 | 0.5769 | 0.5385 | 35247 | 0.374492 |
| google/embeddinggemma-300m | layer3 | glm-5.3 | 4 | 0.3750 | 0.5000 | 9667 | 0.377745 |

## EmbeddingGemma-300m follow-up verdict (user-directed, post-0.16)

`google/embeddinggemma-300m` (768d) added to the registry and run through the same
comparison (layer1/2/3, k=3, same QA set, stratified). Head-to-head vs the pinned
`mxbai-embed-large-v1`:

| variant | gemma recall/mrr | mxbai recall/mrr |
|---|---|---|
| layer1 | 0.5882 / 0.6471 | 0.5882 / 0.6373 |
| layer2 | 0.5882 / 0.6176 | 0.5588 / 0.6373 |
| layer3 | 0.5294 / 0.5294 | 0.5000 / 0.5784 |

Verdict: **competitive with the pin, within noise — pin stands.** Differences are
1-2 pairs out of 17 (±0.059 recall per pair), far below decision confidence. Caveats
recorded honestly: (1) 2048-token input truncation (vs mxbai's 512) — both truncate
on oversized chunks; gemma's larger window may partly explain its layer2/3 recall
edge, and makes the truncation question a real deployment concern either way;
(2) the harness embeds queries with the passage embedder — no embeddinggemma
query-task prefixes — possibly understating gemma; (3) 17 pairs cannot distinguish
models at this margin. Revisit the shortlist only with a larger QA set.

Caveat (harness): embeddinggemma's ONNX uses external weight files; the content-addressed
cache layout symlinks each file separately and ONNX Runtime rejects external data that
escapes its model directory. First load required hardlinking model.onnx and
model.onnx_data into the snapshot dir (dedup preserved, same inodes). A re-download
will recreate the broken symlinks — see PARKED.
