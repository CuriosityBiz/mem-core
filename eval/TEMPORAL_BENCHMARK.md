# Temporal evidence retrieval benchmark

This baseline runs the production `LocalSearch` hybrid path from upstream
`main` at `1034b46`, using sqlite-vec, FTS5, and RRF with k=61. Each corpus
gets a fresh index. Hand-labeled fixtures distinguish when a fact held from when
the system knew it, include both half-open interval boundaries, and test relevant
older evidence competing with more recent results.

```sh
uv run python -m eval.temporal_retrieval
```

The fixtures use 384-dimensional deterministic fake vectors and a 128-token
evidence budget. Public runs use a 4,096-token budget. The scored context is the
longest prefix of the top three results that fits the budget. Token accounting
uses `cl100k_base`, treating dialogue as literal text. The tokenizer fetches its
public assets once unless already cached. Recall is the mean fraction of gold
IDs recovered per question. MRR uses the rank of the first gold ID in the scored
context. The JSON includes raw retrieval order, the context, missing labels, and
labeled out-of-window hits for the fixtures.

## Public inputs

Place the following official files under the ignored `eval/data/` directory or
use the corresponding paths elsewhere. The GitHub Actions workflow pins the same
releases.

| Dataset | Download and license | Evidence measured |
|---|---|---|
| LongMemEval-S cleaned | [Official release at `98d7416`](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/blob/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json), MIT. SHA-256 `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`. [Benchmark and format](https://github.com/xiaowu0162/LongMemEval). | Non-abstention temporal reasoning and knowledge update. Turn flags within published answer sessions identify gold. Repeated filler session IDs gain a position prefix. |
| LoCoMo-10 | [Official `locomo10.json` at `3eb6f2c`](https://github.com/snap-research/locomo/blob/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/data/locomo10.json), [CC BY-NC 4.0](https://github.com/snap-research/locomo/blob/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/LICENSE.txt). [Paper](https://aclanthology.org/2024.acl-long.747/). | Temporal category (2), using labeled dialogue turns. |
| BEAM 100K | [Official `chats/100K` at `b2da22e`](https://github.com/mohammadtavakoli78/BEAM/tree/b2da22eac88bb0874c64665f13457eb99835774a/chats/100K), [CC BY-SA 4.0](https://huggingface.co/datasets/Mohammadta/BEAM). [Paper](https://arxiv.org/abs/2510.27246). | Temporal reasoning, knowledge update, event ordering and contradiction resolution, using `source_chat_ids` mapped to message IDs. Only each conversation's `chat.json` and `probing_questions/probing_questions.json` are needed. |
| MemOps longitudinal | [Official injected histories at `312af65`](https://github.com/MemTensor/MemOps/tree/312af65e2c7b6d1b70f062ffa8b4cde32aaf6f35/generated_result/4-inject_evidence_with_distractors), [release repository license (MIT)](https://github.com/MemTensor/MemOps/blob/312af65e2c7b6d1b70f062ffa8b4cde32aaf6f35/LICENSE). The authors also acknowledge UltraChat as carrier text. [Paper](https://arxiv.org/abs/2607.12893). | Turn provenance coverage for all six longitudinal probe categories. Gold quotes must resolve once within the marked injected carrier segment. |

Pass `--model minilm` to select the existing local sentence-transformers preset
(`sentence-transformers/all-MiniLM-L6-v2`). The provider can truncate embedding
inputs at its model window. FTS5 indexes the full text, and token accounting
uses that same full text. The default fake provider exercises the pipeline and
permits comparison to the fixture baseline.

```sh
uv run python -m eval.temporal_retrieval --dataset longmemeval --input eval/data/longmemeval_s_cleaned.json --progress
uv run python -m eval.temporal_retrieval --dataset locomo --input eval/data/locomo10.json --progress
uv run python -m eval.temporal_retrieval --dataset beam --input eval/data/100K --progress
uv run python -m eval.temporal_retrieval --dataset memops --input eval/data/4-inject_evidence_with_distractors --progress
```

Choose `--max-per-category 3` for LongMemEval or `--max-histories N` for a
bounded pilot. Session dates are observation metadata. The public runs leave
the time filters off because these timestamps carry observation metadata alone.
The fixtures supply explicit validity and system-knowledge timestamps.

## Measured baseline with deterministic vectors

| Input | Histories | Scored | Unresolved | Recall@3 | MRR | Mean context tokens |
|---|---:|---:|---:|---:|---:|---:|
| Fixtures | 3 | 7 | 0 | 85.71% | 0.571 | 38 |
| LongMemEval-S cleaned slices | 199 | 177 | 22 | 42.50% | 0.485 | 522 |
| LoCoMo-10 temporal | 10 | 320 | 1 | 33.10% | 0.231 | 90 |
| BEAM 100K selected categories | 20 | 157 | 3 | 24.56% | 0.308 | 1,412 |
| MemOps all longitudinal histories | 403 | 1,998 | 8 | 12.19% | 0.211 | 343 |

Each public row covers the full named slice. The unresolved column counts
selected questions with incomplete evidence mappings. It excludes
questions filtered out by category or abstention. On LongMemEval, temporal
reasoning scored 43.68% (107 questions), and knowledge update scored 40.71%
(70 questions). The fixture groups scored 100% (event time), 100% (knowledge
time), and 66.67% (crowded history). Unfiltered search also returned nine labeled
out-of-window records across the fixture queries, and missed the archived
roster record.

## Published reference results

| Dataset | Published reference | Protocol differences |
|---|---|---|
| LongMemEval-S | MemORAI reports 71.13% turn Recall@3 and 90.17% session Recall@3. [Tables 2–3](https://aclanthology.org/2026.findings-acl.1408.pdf#page=8) | Closest published turn-level cutoff. Their broader question set and indexing differ from this temporal/update, budgeted slice. |
| LoCoMo-10 | MemORAI reports 42.63% turn Recall@3 and 72.05% session Recall@3. [Tables 2–3](https://aclanthology.org/2026.findings-acl.1408.pdf#page=8) | Their aggregate spans question categories. Tantu's row covers temporal questions at the turn level. |
| BEAM 100K | ModelBrain self-reports 74.60% any@5 and 38.89% all@5 on 126 held-out questions. [Vendor report](https://modelbrain.net/benchmarks.html). BEAM's paper reports a 0.358 average answer score for LIGHT with Llama 4 Maverick on the 100K tier. [Table 1](https://arxiv.org/html/2510.27246v2) | The vendor uses binary any/all scores, a top-five cutoff, and its own split. The paper grades generated answers. |
| MemOps | The paper reports 0.845 answer accuracy and 0.845 Operation F1 for session RAG with GPT-4.1-mini. [Table 3](https://arxiv.org/html/2607.12893v1) | Those are judged scores for reconstructed operations and answers. The Tantu row measures recovery of published evidence spans. |

These references give scale and identify the protocols needed for a direct
comparison. A cross-system ranking or the Phase 2 Stage T gate would require
matched questions and controls. Stage T additionally requires a fixed answerer
and judge and multi-run variance.

## GitHub Actions

Run **Temporal benchmark** with `pilot` or `full` and `minilm` or `fake`.
The workflow UI can expose manual dispatch after integration into the default
branch. The fork also accepted a dispatch to the existing benchmark branch:

```sh
gh workflow run temporal-benchmark.yml -R Bowenislandsong/memAI \
  --ref codex/temporal-retrieval-baseline -f scope=full -f model=fake
```
A push to the dedicated baseline branch runs the MiniLM pilot and fixtures.
The Phase 2 comparison branch push runs its fixture off/on pair. Public pilot
limits are three histories per LongMemEval category, two each for LoCoMo and
BEAM, and six for MemOps. Full runs remove these limits. The jobs report progress
and upload only evidence IDs, scores and run metadata. The workflow uses public
downloads and CPU-local embeddings.

### Hosted full deterministic run

The [full GitHub Actions run](https://github.com/Bowenislandsong/memAI/actions/runs/45875425938)
passed all five jobs in 3 minutes 3 seconds. It covered all 2,652 resolved
public questions across the named slices, plus the seven fixtures. Hosted and
local evidence recall, MRR, and exclusion counts matched on every dataset.
One LoCoMo query returned a different distractor across the two environments.
Its evidence score was unchanged.

### Hosted MiniLM pilot

All four public jobs and the fixture job passed in the [fork's hosted pilot](https://github.com/Bowenislandsong/memAI/actions/runs/45874144929).
The parallel workflow finished in 3 minutes 56 seconds. MiniLM was pinned to
Hugging Face revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.

| Input | Histories | Questions scored | Unresolved | Recall@3 | MRR |
|---|---:|---:|---:|---:|---:|
| LongMemEval-S cleaned pilot | 6 | 6 | 0 | 61.11% | 0.639 |
| LoCoMo-10 pilot | 2 | 63 | 0 | 47.62% | 0.320 |
| BEAM 100K pilot | 2 | 16 | 0 | 29.69% | 0.427 |
| MemOps longitudinal pilot | 6 | 30 | 0 | 12.64% | 0.283 |

A separate GitHub Actions push verified the [Phase 2 fixture off/on run](https://github.com/Bowenislandsong/memAI/actions/runs/45874233523).
The artifacts contain per-question retrieval and exclusions. The workflow
retains each artifact for 14 days.

### Full local MiniLM runs and LongMemEval reference metric

| Completed local MiniLM slice | Histories | Scored | Unresolved | Recall@3 | MRR |
|---|---:|---:|---:|---:|---:|
| LoCoMo-10 temporal | 10 | 320 | 1 | 38.72% | 0.297 |
| BEAM 100K selected categories | 20 | 157 | 3 | 45.88% | 0.642 |

BEAM event-ordering evidence recall was 3.21% on 37 resolved questions.
LongMemEval and MemOps MiniLM are reported as hosted pilots. Their six-history
scoring steps took 3:27 and 3:23 respectively. A linear projection for the
403-history MemOps slice exceeds the hosted full-job cap of two hours. The
full deterministic runs cover both corpora.

An extra local MiniLM run over the same six LongMemEval pilot questions gave
raw turn any@5 of 83.33% (5/6) and all@5 of 66.67% (4/6). Use
`--model minilm --max-per-category 3 --reference-cutoff 5` to reproduce.
This applies the [published all@5 cutoff](https://github.com/xiaowu0162/LongMemEval/blob/main/src/evaluation/print_retrieval_metrics.py)
to the same labeled turns without a context cap. The full release and
session-level figures use different samples or retrieval units.

## Opt-in answer evaluation

Generate a retrieval JSON report first. Use the same official input path to
reconstruct the answer contexts. For example, with an already running
OpenAI-compatible chat endpoint and models you choose:

```sh
uv run python -m eval.temporal_retrieval --dataset longmemeval \
  --input eval/data/longmemeval_s_cleaned.json --model minilm \
  --max-per-category 3 > eval/data/longmemeval-retrieval.json

uv run python -m eval.temporal_qa --dataset longmemeval \
  --input eval/data/longmemeval_s_cleaned.json \
  --retrieval eval/data/longmemeval-retrieval.json \
  --base-url http://127.0.0.1:13305/v1 --answer-model "$ANSWER_MODEL" \
  --judge-model "$JUDGE_MODEL" --limit 6 --context-window 131072 \
  > eval/data/longmemeval-qa.json
```

Use the other dataset names and paths in the public inputs table. Set
`--judge-base-url` when the judge uses a separate endpoint. The optional
`TANTU_BENCH_ANSWER_KEY` and `TANTU_BENCH_JUDGE_KEY` environment variables
configure authentication for each endpoint. Omitting the judge leaves
model-graded answers unscored. Use `--generate-only` to skip optional grading
explicitly. `--limit` defaults to five questions. Use `--category` to select
one category from the retrieval report.

The same answer model, prompt format, temperature and output limit apply to
each question's retrieved, gold, and full-history arms. The retrieved arm uses
the exact IDs that fit in the retrieval report. The gold arm uses all labeled
messages when they fit the same evidence budget. Full history uses the complete
conversation when it fits the configured model window. The runner skips arms
that exceed those limits and reports the reason. It estimates model prompt
length with `cl100k_base` and a small margin for message framing. Configure a
window suitable for the endpoint's tokenizer. The report includes score deltas
on the questions scored in both arms.

| Dataset | Grading and export |
|---|---|
| LongMemEval | The local binary judge follows the release's temporal and knowledge-update rules. `--official-output-dir` writes per-arm `question_id`/ `hypothesis` JSONL for the [official judge entry point](https://github.com/xiaowu0162/LongMemEval/blob/main/src/evaluation/evaluate_qa.py). |
| LoCoMo | Uses the [released temporal QA metric](https://github.com/snap-research/locomo/blob/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/task_eval/evaluation.py), Porter-stemmed token F1. Invoke the QA command with `uv run --with nltk==3.9.1 python` to install the optional stemmer for this run. |
| BEAM | The local judge grades published rubric items and averages coverage. The [authors' evaluation](https://github.com/mohammadtavakoli78/BEAM/tree/b2da22eac88bb0874c64665f13457eb99835774a/src/evaluation) uses task-specific scoring. |
| MemOps | The local answer judge grades the response against the published rubric. `--official-output-dir` plus `--memops-evidence-dir` (the authors' `generated_result/2-evidence_conversation`) exports structured answers and gold operations for the separate [official operation evaluator](https://github.com/MemTensor/MemOps/blob/312af65e2c7b6d1b70f062ffa8b4cde32aaf6f35/5.5-evaluate_operation_metrics.py). Run its `--input-file` separately for each exported arm and supply the same clean evidence directory with `--evidence-dir`. |

The QA runner was verified offline with a mock backend and actual records from
all four releases. Model-backed QA and the official MemOps operation diagnostics
need a configured backend. Default GitHub Actions jobs exercise evidence
retrieval only.
