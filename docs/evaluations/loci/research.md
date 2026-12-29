# Research guide for the Loci evaluation

These are primary sources for the proposed experiments. The workload choices in the [plan](README.md) are recommendations. The cited studies do not establish how Loci will perform.

## What recent research tests

| Research | What the authors tested | What to borrow |
|---|---|---|
| [VibeMemBench](https://arxiv.org/abs/2609.23570) | Executable coding outcomes across 111 targets and five held-out solvers. Verified prior experience helped four solvers directly, yet 11 of 12 system–solver combinations failed to beat memory off. | Separate ideal evidence from actual retrieval. Score hidden tests. Include unselected work alongside cases known to benefit. |
| [AFTER](https://arxiv.org/abs/2606.23127) | Procedural skill transfer across tasks, roles, model backbones and mixed versus single sources. | Compare source and reader models separately. Add a mixed-source store after baseline handoffs. |
| [MemDev-Bench](https://arxiv.org/abs/2610.27524) | Chronologically valid repository experience, prior-task relevance and failures introduced on otherwise solvable work. | Compare to raw history, count correct-to-wrong flips and test changed APIs. |
| [MemoryArena](https://arxiv.org/abs/2602.16313) | Interdependent sessions where an earlier action or piece of feedback changes a later decision. | Include interrupted work and stateful workflows with observable final outcomes. |
| [MemOps](https://arxiv.org/abs/2607.12893) | Remembering, updating and forgetting with traces of the target, scope and state transition. | Evaluate state at every checkpoint, including after restart, separately from the final answer. |
| [Harness the Memory](https://arxiv.org/abs/2608.15008) | Multiple memory representations across three backbones and four suites. More retrieval can harm sequential decisions. | Vary scope, task type and distractors. Track action quality and evidence cost together. |
| [DolphinBench](https://arxiv.org/abs/2609.24971) | Task completion across knowledge-work personas, with cost and latency required alongside accuracy. | Show cost, latency and task success on the same report. Include tasks that never explicitly request recall. |
| [Agent Memory systems study](https://arxiv.org/abs/2606.06448) | Separates construction, retrieval and generation across ten memory systems. | Measure write/read costs, freshness and amortization by reuse. |
| [HUSH-Bench](https://arxiv.org/abs/2606.06055) | Matched requests with and without a reason to use sensitive history. | Measure exposure to the generator separately from unsolicited use in its answer. |
| [MemJoin](https://arxiv.org/abs/2610.24359) | Sensitive relationships inferred by joining individually incomplete records across sessions. | Test cumulative disclosure with synthetic data in [#29](https://github.com/CuriosityBiz/mem-core/issues/29). |
| [HEAMS](https://arxiv.org/abs/2611.20144) | Utility, governance, deletion, security and privacy evaluated together. | Compare a deterministic policy with the same policy plus a local selector. Track helpfulness lost to overblocking. |

## Which large datasets answer which question?

| Layer | Data and scale | Use and limits |
|---|---|---|
| Conversation quality | [BEAM paper, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d7f0cfa0fe759b033d5262e1bb7d4065-Abstract-Conference.html) and [release directories](https://github.com/mohammadtavakoli78/BEAM/tree/b2da22eac88bb0874c64665f13457eb99835774a/chats) cover 100k, 500k, 1M and 10M tokens. | Start here because the existing loader already handles the 100k format. Validate the larger schemas and evidence IDs. Different tier questions can change difficulty. Keep a second fixed-query growth test. |
| Agent history quality | [LongMemEval-V2, §3.2](https://arxiv.org/pdf/2605.12493#page=6) has approximately 25M and 115M token history tiers. The [public release](https://huggingface.co/datasets/xiaowu0162/longmemeval-v2) contains 451 questions, 1,870 trajectories and the two history mappings. | Best large agent workload. Use native mappings, preserve failed trajectories and score bounded evidence with a fixed reader first. Label text-only subsets and account for missing screenshots. Keep original LongMemEval-S as a separate series. |
| Large searchable text | [TREC Deep Learning / MS MARCO](https://www.microsoft.com/en-us/research/wp-content/uploads/2022/05/trec2021-deeplearning-overview.pdf#page=3) offers about 8.8M passages in v1 and 138M in v2. | Measure lexical and hybrid throughput, storage and ranking against relevance labels. Use the matching query set for each release. This workload measures document search. |
| Very large vector index | [NeurIPS Big ANN](https://arxiv.org/abs/2205.03763) benchmarks six billion-scale vector datasets. | Optional infrastructure test for recall versus throughput at constrained RAM. Its vectors cannot measure a reader's ability to use memory. |
| Extreme filtered search | [Supernova / Q-FineWeb-10B](https://arxiv.org/abs/2612.37646) reports ten billion records with dense and sparse representations and over 50 TiB of data. | Future distributed stress test only. Estimate hardware, transfer and storage before acquiring data. |

Token counts, records and vectors measure different limits. Track all three and measure the actual bytes per item. For illustration, one million 1,024-dimensional float32 vectors alone take 4.096 GB before text, indexes, caches or backups. Validate data terms and redistribution permissions before fetching or mirroring. Record release revision, checksums, split IDs, transform version and actual exclusions.

For service load, adapt the [YCSB workload mixes](https://github.com/brianfrankcooper/YCSB/blob/master/doc/coreworkloads.html) and [MLPerf LoadGen measurement approach](https://docs.mlcommons.org/inference/submission/). The proposed Loci experiments are independent measurements and carry no official benchmark certification.
