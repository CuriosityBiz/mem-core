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

## Phase 2 integration

The baseline and the native filter comparison import `eval.temporal_scoring`.
It builds each history's index, runs each retrieval mode, and scores the native
top three and the budgeted prefixes of the wider ranking. The public-data
runner adds reference recall and warm timings while that same index is open.
For questions with explicit exclusions, `labeled_window_diagnostic` reports
how many labeled out-of-window records reached the budgeted native top three.

The integration uses the Phase 2 adapter from #7 directly, preserves unknown
event dates as `None`, and carries transaction expiry in `expired_at`.
Both fixture entry points and the four public dataset smoke runs must be
verified on the integrated revision before merge. The public runner uses
only unfiltered hybrid retrieval: these scorecards are baseline evidence,
not a Stage T rerun or a basis to reopen Stage D. The public scorecards
live in this note. [Maintainer's sequencing and schema review](https://github.com/nkanish2002/tantu/pull/6#issuecomment-7225828858)

The local rehearsal used #5 at `59445c0`, #7's Phase 2 adapter and the public
loaders from this branch. Across all four datasets, the pinned MiniLM pilot
reproduced the earlier macOS ranking and score rows for all 115 questions.
Both warm top-five passes also reproduced all 115 rankings. Each fixture
entry point reproduced its earlier per-question output. The new fixture
counter totals nine labeled out-of-window hits with filters off and zero
with filters on.

The full deterministic Phase 2 run scored 2,652 questions. Each dataset
reproduced the published Linux hit, fractional recall and all-evidence
scores at 3, 5 and 10, plus native recall@3 and MRR. One question had a
different ranking. For LoCoMo `conv-42:65`, both macOS schemas returned
`D2:20` in third place, while Linux returned `D29:2`. The gold turn
`D27:1` missed the native top three in both rankings. All three budgeted
scorecard cutoffs agreed for that question.

## Run all four locally

From the repository checkout, run:

```sh
uv run --locked python -m eval.run_temporal_benchmarks
```

The command acquires the pinned public inputs and tokenizer when absent and
writes one JSON report per dataset under
`eval/data/temporal-public/results/pilot-fake/`. Use `--model minilm` for the
pinned local semantic model and two warm latency passes, `--scope full` for
all supported questions, and `--offline` for an existing cache. Explicit
`--data-dir` and `--output-dir` values work with arbitrary local paths. An
initial run needs network access for tools and uncached public assets. The
same Python entry point acquires inputs for the hosted matrix.

## Test expectations

| Test or arm | Expected behavior |
|---|---|
| Event time | The result includes evidence valid on the requested date and excludes stale or future facts. |
| Knowledge time | The result uses only records known at the cutoff, preventing hindsight from later corrections. |
| Crowded history | Eligible older evidence should remain reachable when newer candidates dominate. |
| Public evidence retrieval | The result should contain the labeled sources the answer needs. |
| Retrieved, gold and full answer arms | Gold and full-history controls help diagnose whether failures persist when the answerer receives stronger evidence. |
| MemOps provenance and native traces | Evidence retrieval should find the supporting turns, while the separate native grader checks the operation binds to the right target and state. |
| Warm query timing | Repeated warm calls should quantify interactive wait and preserve the ranked output. |

Prospective coverage for parallel edits would check what was known before,
during and after the conflict, and require incompatible same-target claims
to surface until an authoritative resolution. Math and parallel-edit scenarios
are outside these runs. [DinoMem S1, S2 and S6](https://github.com/Dinomem/dinomem-bench/blob/main/DESIGN.md#4-scenarios).

## Public inputs

Place the following official files under the ignored `eval/data/` directory or
use the corresponding paths elsewhere. The GitHub Actions workflow pins the same
releases.

| Dataset | Download and license | Evidence measured |
|---|---|---|
| LongMemEval-S cleaned | [Official release at `98d7416`](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/blob/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json), MIT. SHA-256 `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`. [Benchmark format](https://github.com/xiaowu0162/LongMemEval). [ICLR 2025 paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/d813d324dbf0598bbdc9c8e79740ed01-Abstract-Conference.html). | Non-abstention temporal reasoning and knowledge update. Turn flags within published answer sessions identify gold. Repeated filler session IDs gain a position prefix. |
| LoCoMo-10 | [Official `locomo10.json` at `3eb6f2c`](https://github.com/snap-research/locomo/blob/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/data/locomo10.json), [CC BY-NC 4.0](https://github.com/snap-research/locomo/blob/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/LICENSE.txt). [Paper](https://aclanthology.org/2024.acl-long.747/). | Temporal category (2), using labeled dialogue turns. |
| BEAM 100K | [Official `chats/100K` at `b2da22e`](https://github.com/mohammadtavakoli78/BEAM/tree/b2da22eac88bb0874c64665f13457eb99835774a/chats/100K), [CC BY-SA 4.0](https://huggingface.co/datasets/Mohammadta/BEAM). [ICLR 2026 paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d7f0cfa0fe759b033d5262e1bb7d4065-Abstract-Conference.html). | Temporal reasoning, knowledge update, event ordering and contradiction resolution, using `source_chat_ids` mapped to message IDs. Only each conversation's `chat.json` and `probing_questions/probing_questions.json` are needed. |
| MemOps longitudinal | [Official injected histories at `312af65`](https://github.com/MemTensor/MemOps/tree/312af65e2c7b6d1b70f062ffa8b4cde32aaf6f35/generated_result/4-inject_evidence_with_distractors), [release repository license (MIT)](https://github.com/MemTensor/MemOps/blob/312af65e2c7b6d1b70f062ffa8b4cde32aaf6f35/LICENSE). The authors also acknowledge UltraChat as carrier text. [2026 preprint](https://arxiv.org/abs/2607.12893). | Turn provenance coverage for all six longitudinal probe categories. Gold quotes must resolve once within the marked injected carrier segment. |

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

## Shared scorecard

Each history is indexed using the documented evidence unit. For each question
the common scorecard requests native top 10 once and evaluates prefixes at
3, 5 and 10. Each prefix is capped by the same literal-text evidence budget
of 4,096 tokens for public datasets or 128 tokens for fixtures. A record
that exceeds the remaining budget ends the prefix. Every question with a
complete labeled evidence set receives equal weight.

- Hit@k is the share of questions with any gold evidence in the scored prefix.
- Fractional Recall@k is the mean share of each question's distinct gold
  evidence found.
- All-evidence@k is the share of questions with every gold ID in the prefix.

The artifact reports overall and category metrics, query IDs, gold IDs, raw
top-10 rankings, and scored context IDs. The original `overall`, `categories`
and `questions` fields retain native top-3 search with its own candidate
depth. The two top-3 metrics can differ because a native top-10 call supplies
a larger candidate pool. The QA runner consumes the preserved top-3 contexts.

| Full deterministic slice | Scored | Unresolved evidence | @3 hit / recall / all | @5 hit / recall / all | @10 hit / recall / all |
|---|---:|---:|---:|---:|---:|
| LongMemEval-S | 177 | 22 | 60.45% / 35.35% / 11.86% | 80.79% / 57.12% / 35.59% | 89.27% / 77.29% / 66.67% |
| LoCoMo-10 | 320 | 1 | 31.25% / 28.72% / 26.88% | 42.50% / 39.82% / 37.81% | 54.69% / 51.59% / 48.75% |
| BEAM 100K | 157 | 3 | 35.67% / 19.65% / 5.10% | 51.59% / 29.86% / 10.83% | 63.06% / 41.98% / 24.20% |
| MemOps longitudinal | 1,998 | 8 | 31.58% / 11.75% / 2.05% | 44.89% / 17.57% / 3.50% | 65.17% / 28.93% / 7.56% |

The [full shared-scorecard Actions run](https://github.com/Bowenislandsong/memAI/actions/runs/45876315304)
includes the four reports and fixture results. The scoped LongMemEval-S
categories have 12 separately excluded abstention probes. LoCoMo-10 selects
category 2 and leaves 446 category-5 adversarial probes out of scope. The BEAM
100K release has 40 abstention probes outside the selected categories. These
are distinct from the unresolved evidence counts. MemOps uses the longitudinal
provenance labels available for its six probe types.

## Published reference results

| Dataset | Published reference | Protocol differences |
|---|---|---|
| LongMemEval-S | MemORAI reports 71.13% turn Recall@3 and 90.17% session Recall@3. [Tables 2–3](https://aclanthology.org/2026.findings-acl.1408.pdf#page=8) | Closest published turn-level cutoff. Their broader question set and indexing differ from this temporal/update, budgeted slice. |
| LoCoMo-10 | MemORAI reports 42.63% turn Recall@3 and 72.05% session Recall@3. [Tables 2–3](https://aclanthology.org/2026.findings-acl.1408.pdf#page=8) | Their aggregate spans question categories. Tantu's row covers temporal questions at the turn level. |
| BEAM 100K | ModelBrain self-reports 74.60% any@5 and 38.89% all@5 on 126 held-out questions. [Vendor report](https://modelbrain.net/benchmarks.html). BEAM's paper reports a 0.358 average answer score for LIGHT with Llama 4 Maverick on the 100K tier. [Table 1](https://arxiv.org/html/2510.27246v2) | The vendor uses binary any/all scores, a top-five cutoff, and its own split. The paper grades generated answers. |
| MemOps | The paper reports 0.845 answer accuracy and 0.845 Operation F1 for session RAG with GPT-4.1-mini. [Table 3](https://arxiv.org/html/2607.12893v1) | Those are judged scores for reconstructed operations and answers. The Tantu row measures recovery of published evidence spans. |

Direct cross-system ranking comparisons require matched questions, evidence
units and scoring rules. The upstream Stage T gate measured gold-session
recall@3 mechanically on 211 LongMemEval questions across three runs. Adding
`as_of` raised recall from 0.2985 to 0.3203. The 2.2 percentage point gain
fell below the 10-point threshold, so the plan cut Stage D.
[Final gate record](https://github.com/nkanish2002/tantu/blob/07d34dd/eval/RESULTS.md#L2258-L2293)

### Matched raw top-five comparison

The matched run joins [ModelBrain 0.6.8's self-reported per-question rankings](https://modelbrain.net/benchmarks/068-scores.txt)
to the official releases using the exact published question and source record
IDs. Both sides are graded by the same distinct-record, raw, uncapped top-five
hit and all-evidence calculation. The comparison reconstructs record text
using the pinned formatter conventions for BEAM role/date tags, LoCoMo
speaker/date and image captions, and LongMemEval dated session text.
The publisher provides hashes for its normalized units. The public input
IDs and gold labels can be verified from the released rows and source
datasets, while the publisher's internal normalized text remains unaudited.
[Published row checksums](https://modelbrain.net/benchmarks/rows-068/SHA256SUMS) ·
[Preregistration](https://modelbrain.net/benchmarks/preregistration.md) ·
[Pinned formatter source](https://github.com/vbcherepanov/total-agent-memory/tree/16d8c82ece393ecb992f5067c6c65c79401b154e/benchmarks)

| Matched workload | Questions | Tantu MiniLM hit / all @5 | ModelBrain 0.6.8 hit / all @5 | Tantu minus reference |
|---|---:|---:|---:|---:|
| BEAM 100K, whole held-out split | 126 | 66.67% / 22.22% | 74.60% / 38.89% | -7.94 pp / -16.67 pp |
| LoCoMo-10, held-out turns with resolvable gold | 1,145 | 58.08% / 47.42% | 81.05% / 66.90% | -22.97 pp / -19.48 pp |
| LongMemEval-S, held-out session pilot | 12 | 91.67% / 66.67% | 100.00% / 75.00% | -8.33 pp / -8.33 pp |
| MemOps longitudinal | Pending | Published operation/QA protocol | Published operation/QA protocol | — |

The BEAM rescore reproduces the published reference counts (94 any, 49 all)
over the complete 126-question held-out split. Seven LoCoMo reference rows
have incomplete source evidence IDs in the pinned release and are excluded
from both columns. The LongMemEval comparison uses the first six eligible
held-out questions per named category with unique session IDs. The official
LongMemEval paper's larger M-variant results use a different corpus. The
MemOps paper evaluates generated answers and reconstructed operations, so its
native comparison awaits compatible model outputs and judging.
[LongMemEval paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/d813d324dbf0598bbdc9c8e79740ed01-Paper-Conference.pdf) ·
[MemOps experiment protocol](https://arxiv.org/html/2607.12893v1)

Download the three `modelbrain-0.6.8_*_test.jsonl` files named in the
checksum manifest beside the public dataset inputs. Run:

```sh
uv run python -m eval.temporal_published --dataset beam \
  --input eval/data/100K --reference eval/data/modelbrain-0.6.8_beam100K_test.jsonl
uv run python -m eval.temporal_published --dataset locomo \
  --input eval/data/locomo10.json --reference eval/data/modelbrain-0.6.8_locomo_test.jsonl
uv run python -m eval.temporal_published --dataset longmemeval \
  --input eval/data/longmemeval_s_cleaned.json \
  --reference eval/data/modelbrain-0.6.8_lme_test.jsonl --max-per-category 6
```

### Warm query latency

Tantu timing surrounds each native k=5 search call and includes query
embedding, vec0 and FTS5 retrieval, and RRF. Preceding searches warm each
indexed history. Timing excludes ingestion, download, evaluation, and answer
generation. Each pass uses every joined question ID once per history.
P50 is the median and p95 uses nearest rank. The local runs use the pinned
MiniLM model on an Apple M4 CPU (10 logical cores, macOS 27.0.1, PyTorch
2.14.1 with two intra-op threads, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`).
All three workloads returned the same ranking in both passes.

| Workload | n per pass | Tantu p50 / p95 pass 1 (ms) | Tantu p50 / p95 pass 2 (ms) | ModelBrain 0.6.6 plain / reranked p50–p95 (ms) |
|---|---:|---:|---:|---:|
| BEAM 100K messages | 126 | 5.15 / 7.29 | 5.21 / 7.30 | 19.4–29.0 / 552–645 |
| LoCoMo-10 turns | 1,145 | 4.40 / 5.41 | 4.37 / 5.28 | 14.9–18.4 / 174–204 |
| LongMemEval-S sessions | 12 | 4.52 / 5.15 | 4.64 / 5.66 | 16.6–29.0 / 548–584 |


The vendor timing table covers an Apple M2 Pro, a previous ModelBrain release
and its published workload sizes. It provides a cross-hardware reference.
The earlier release's plain mode times a wider candidate fetch, and the
published reranked mode uses its own scoring and thread settings. MemORAI's
graph traversal timings time a component and stay separate.
[ModelBrain query timings](https://modelbrain.net/benchmarks.html) ·
[Reference machine](https://modelbrain.net/benchmarks/machine.txt) ·
[MemORAI Tables 6–7](https://aclanthology.org/2026.findings-acl.1408.pdf#page=8)

## GitHub Actions

Run **Temporal benchmark** with `pilot` or `full` and `minilm` or `fake`.
The workflow UI can expose manual dispatch after integration into the default
branch. The fork also accepted a dispatch to the existing benchmark branch:

```sh
gh workflow run temporal-benchmark.yml -R Bowenislandsong/memAI \
  --ref codex/temporal-retrieval-baseline -f scope=full -f model=fake
```
A push to the dedicated baseline branch runs the deterministic pilot and
fixtures. Request `-f model=minilm` explicitly for local-model measurements.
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

### Hosted MiniLM pilot with legacy top-3 scoring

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

### One-command MiniLM scorecard pilot

The macOS warm-cache command completed all four reports. The
[Ubuntu MiniLM scorecard run](https://github.com/Bowenislandsong/memAI/actions/runs/45876976213)
includes repeat query timings for all four. The [Ubuntu workflow using the
final one-command downloader](https://github.com/Bowenislandsong/memAI/actions/runs/45878358689)
passed with the default deterministic pilot.

| Local MiniLM pilot | Scored | Hit / fractional recall / all @3 | @5 | @10 |
|---|---:|---:|---:|---:|
| LongMemEval-S | 6 | 83.33% / 61.11% / 33.33% | 83.33% / 75.00% / 66.67% | 100.00% / 88.89% / 83.33% |
| LoCoMo-10 | 63 | 41.27% / 41.27% / 41.27% | 57.14% / 57.14% / 57.14% | 73.02% / 73.02% / 73.02% |
| BEAM 100K | 16 | 75.00% / 41.15% / 12.50% | 75.00% / 47.40% / 25.00% | 75.00% / 52.08% / 31.25% |
| MemOps longitudinal | 30 | 56.67% / 18.53% / 0.00% | 76.67% / 32.90% / 10.00% | 93.33% / 48.52% / 16.67% |

## Reproduction platforms

The full unit suite passed on macOS with Python 3.14. GitHub Actions verified
the benchmark on Ubuntu Linux. Windows was outside the verification runs.
For the stacked comparison, the current Phase 2 migration module
unconditionally imports `fcntl`, which is unavailable on native Windows.
The local dependencies come from `uv sync --locked`. The hosted workflow
selects the CPU PyTorch wheel for opt-in MiniLM runs.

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
