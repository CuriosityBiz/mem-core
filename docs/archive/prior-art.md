# Prior art notes

Research notes on prior systems and ideas MemCore draws from. Each section says what it is, where it was verified, and what (if anything) it implies for the design. Keep claims sourced; this doc is for grounding, not marketing. Verified across two passes: 2026-10-02 (initial) and 2026-10-03 (expansion pass that closed the unread list, deep-read the MemOS/EverMemOS family, and swept the shipping ecosystem — see [research-scan.md](research-scan.md)).

## Method of loci (the memory palace)

**What it is.** A mnemonic technique from classical antiquity: fix a sequence of locations in a familiar environment and place vivid images of what you want to remember at each location. Recall is a mental walk in a fixed order. Attributed to Simonides of Ceos; described in Cicero's *De Oratore* (55 BCE), the anonymous *Rhetorica ad Herennium* (~90 BCE), and Quintilian's *Institutio Oratoria* (~95 CE). Revived in the Renaissance (Ricci, Bruno; see Frances Yates, *The Art of Memory*, 1966) and still the standard technique of memory-competition champions. Also called memory palace, memory journey, mind palace.

**The hierarchy it requires.** The technique does not work on a flat set of places. It is a nested structure in which each level has a distinct job:

```
1. Palace (environment)    a pre-learned spatial framework — the stable index you never re-learn
   └─ 2. Route             a fixed traversal order — sequential/temporal structure
        └─ 3. Loci          distinct, well-separated stations — grouping and distinctiveness
             └─ 4. Sub-positions   slots within a station (door, table, window)
                  └─ 5. Images     the vivid payloads — the memories themselves
```

The classical rules (*Rhetorica ad Herennium*) are all about keeping this hierarchy navigable: loci must be distinct and not too similar (else interference), moderately spaced and not crowded, visited in the same fixed order every time, and set in an environment already familiar to the memorizer.

**Mapping to MemCore.** The data model is close to a literal translation:

| Loci level | MemCore | Schema |
|---|---|---|
| Palace (environment) | The store, scoped by project | `project` column, palace map |
| Route (fixed order) | Walk + learned route prior | `trajectory_log`, `room_transitions` |
| Locus (station) | Room | `rooms(centroid, entry_memory_id, ...)` |
| Sub-position in a locus | A memory's position in its room | `temporal_rank`, `centroid_distance` |
| Image at a position | Memory | `memories(content, embedding, ...)` |

**Where MemCore deviates, deliberately.**

- *The route is learned, not fixed.* Classical loci fixes one route forever; MemCore learns a statistical route (`room_transitions` as a retrieval prior). Whether a learned route beats plain similarity search is exactly the Phase 0 hypothesis.
- *Palaces accumulate instead of being cleared.* Classical technique reuses palaces by wiping them; MemCore keeps history and handles staleness with validity windows and `supersedes` strands.
- *The framework is emergent, not familiar.* Classical loci works because the palace is pre-learned (you have walked your house a thousand times). MemCore's rooms are computed clusters you have never seen. The palace map, `status` and the retrieval inspector are the "learn your palace" step, made explicit — which is why the inspectability principle in the README is not decoration but load-bearing.

**Status: inspiration, not evidence.** The method of loci is a mnemonic for deliberate human memorization. That its structure transfers to machine retrieval is a hypothesis; Phase 0 decides which pieces earn a place.

## Engram: a name collision, and a paper that matters anyway

Three unrelated things now share the name — all borrowed from the neuroscience term *engram* (the physical trace a memory leaves in the brain):

- **ENGRAM** — the agent-memory system with typed memories (`Gentleman-Programming/engram`, Go, ~7k stars, verified 2026-10-03). This is the project the README's prior-art credit refers to.
- **Engram** — the conditional-memory module from *Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models* (arXiv 2601.07372, Peking University + DeepSeek-AI). Unrelated to agent-memory systems; it is a model-architecture paper. Summarized below because its findings bear directly on MemCore's design questions.
- **EngramaBench** (arXiv 2604.21229) — a single-author benchmark for structured-graph conversational memory; see [research-scan.md](research-scan.md) §7.

### The paper in brief

- **Thesis.** Transformers have no native knowledge-lookup primitive, so they simulate retrieval through computation: early attention + FFN layers re-derive static entities (e.g. "Diana, Princess of Wales" over ~6 layers) that are really just table entries. The fix is a conditional-memory module — classic N-gram embeddings modernized — as a second sparsity axis alongside MoE's conditional computation.
- **Architecture.** (1) tokenizer compression to canonical IDs (~23% vocabulary reduction on a 128k tokenizer); (2) multi-head hashing of 2-/3-gram suffixes into massive prime-sized embedding tables, O(1) lookup; (3) context-aware gating: the current hidden state is the Query, the retrieved embedding is Key/Value, and a scalar gate suppresses lookups that contradict context (handles hash collisions and polysemy); (4) short depthwise conv, then residual add — inserted only at selected layers (2 and 15 in the 27B model).
- **U-shaped allocation law.** With total parameters and FLOPs fixed, sweep ρ = the share of the inactive ("sparse") parameter budget given to MoE experts versus memory slots. The optimum is ρ ≈ 75–80%, stable across scales. Pure MoE and pure memory both lose. Memory and computation are complements, not competitors.
- **Results.** Engram-27B (55 routed experts + 5.7B memory parameters) beats the iso-parameter, iso-FLOPs MoE-27B (72 experts) on the same 262B-token run: MMLU +3.0, CMMLU +4.0, and — notably — larger gains in *reasoning* (BBH +5.0, ARC-Challenge +3.7, DROP +3.3) and code/math (HumanEval +3.0, MATH +2.4) than in knowledge tasks, where memory should intuitively help.
- **Mechanism.** CKA/LogitLens analyses show Engram's shallow layers are functionally equivalent to the baseline's deeper layers: offloading static reconstruction effectively "deepens" the network for reasoning.
- **Long context.** Delegating local dependencies to lookups frees attention capacity for global structure: Multi-Query NIAH 84.2 → 97.0, Variable Tracking 77.0 → 89.0.
- **Systems.** Deterministic hashing means memory addresses are known before the layer executes, enabling prefetch from host memory: a 100B-parameter table offloaded to host RAM costs < 3% throughput. Zipfian access patterns justify a tiered cache hierarchy (HBM → DRAM → SSD).

### What it implies for MemCore

Parametric memory inside model weights (Engram) and non-parametric external memory at the tool layer (MemCore) are orthogonal, but the paper's findings rhyme with MemCore's design questions:

1. **Cheap deterministic lookup beats re-derivation** — MemCore's thesis one level down. The same caveat applies: most of Engram's measured gain came from verbatim storage with good keys, and the reasoning gains were side effects of freed capacity. That is the pattern our honest caveat and the Phase 0 gate anticipate: structure must earn its complexity over the boring baseline.
2. **The U-shape is a warning.** Both extremes lose (pure computation = flat store leaves value on the table; pure memory = loses dynamic capacity). MemCore should expect a hybrid optimum and must find its own ρ empirically, one Phase 0 layer at a time.
3. **Gating ≈ positional bias + validity windows.** Engram suppresses retrieved content that contradicts the current context via a scalar gate; MemCore's counterparts are recency/proximity/decay boosts and `valid_from`/`valid_to`. Neither takes "whatever matches the key" at face value.
4. **Predictable addressing enables prefetch.** Engram prefetches because hash IDs are known before execution. `room_transitions` is the same idea: a learned route makes the next room predictable and cheap to pre-load. A concrete argument for keeping the trajectory prior (Phase 0 layer 7) even if raw routing gains (layer 4) turn out small.
5. **Zipfian locality justifies tiered loading.** A small hot set carries most accesses. Engram tiers HBM → DRAM → SSD; MemCore's tiered loading (tiny palace map at startup, deep recall on demand) is the same shape.

## The parametric-memory lineage (the Engram paper's related work — now read)

The eight adjacent papers listed as unread in the first pass were verified against primary sources on 2026-10-03. None is a competitor: all store memory in model weights or inside attention, reachable only through training or model surgery. MemCore's non-parametric store at the tool layer is orthogonal — the lineage is worth reading for its addressing and storage patterns.

- **PKM — Large Memory Layers with Product Keys** (arXiv 1907.05242, Lample, Sablayrolles, Ranzato, Denoyer, Jegou, Facebook AI Research, 2019). A key-value memory layer replacing some FFNs; product-key factorization (two sub-key codebooks) gives exact top-k over N² slots with ~√N comparisons; only the top-k slots update per example (sparse read/write). A 12-layer transformer with one PKM layer beats a 24-layer baseline on 30B-word language modeling at 2× inference speed. Implication: the in-weights ancestor of route-then-search-locally — two-stage addressing over a huge space; sparse slot updates rhyme with append-only writes.
- **N-Grammer — Augmenting Transformers with latent n-grams** (arXiv 2207.06366, Roy, Anil et al., Google Brain, 2022). Embeddings quantized to discrete latent codes via product quantization; bigram IDs over consecutive codes, a bounded k² table; matches larger transformer quality (C4, SuperGLUE) at lower inference cost. Implication: quantize → discrete codes → pair-lookup is precedent for centroid clustering plus within-room pair anchoring.
- **PEER — Mixture of a Million Experts** (arXiv 2407.04153, Xu Owen He, Google DeepMind, 2024). Over a million single-neuron experts retrieved by a product-key router at O(√N); outperforms dense FFWs and coarse-grained MoEs on the performance-compute trade-off (abstract-level result). Implication: route on compressed summaries before touching the bulk — validation for centroid routing over brute-force scan. (Correction to our first-pass note: Google DeepMind, not DeepSeek.)
- **UltraMem — Ultra-Sparse Memory Network** (arXiv 2411.12364, ByteDance Seed, ICLR 2025; V2 arXiv 2508.18756 extends to 120B parameters). A memory layer tuned for inference cost: Tucker-decomposed query-key retrieval plus implicit value expansion; up to 6× faster than iso-parameter MoE; 20M memory slots in the largest variant. Implication: memory-access accounting (bytes touched per token) is a metric MemCore's walk should report. (Correction: ByteDance, not DeepSeek.)
- **OverEncoding — the Over-Tokenized Transformer** (arXiv 2501.16975, ByteDance, ICML 2025). A large input-only hierarchical n-gram embedding table (up to 12.8M entries); the token embedding fed to the transformer is the sum of 1/2/3-gram lookups; the output head keeps the normal vocabulary. A 400M model with a 128× larger input vocabulary matches a 1B baseline's training loss. Implication: independent evidence that phrase-level lookup is a cheap, high-value recall path — keep the FTS5 n-gram channel beside vectors.
- **SCONE — Scaling Embedding Layers in Language Models** (arXiv 2502.01637, Yu, Cohen, Ghazi, Huang, Kamath, Kumar, Liu, Zhang, Google, NeurIPS 2025). Contextualized n-gram embeddings produced by a jointly-trained f-gram transformer; precomputed after training and offloaded to RAM/NVMe; inference does cheap lookups at fixed accelerator cost. A 1B accelerator-resident-parameter model beats a 1.9B-parameter baseline at ~half the FLOPs. Implication: the tiered hot/cold storage split. (Note: the Engram paper flags SCONE as incompatible with its strict iso-compute protocol — the auxiliary f-gram model adds training FLOPs.)
- **REALM — Retrieval-Augmented Language Model Pre-Training** (arXiv 2002.08909, Guu, Lee, Tung, Pasupat, Chang, Google Research, ICML 2020). The MLM loss backpropagates through retrieval sampled from a MIPS index over Wikipedia, jointly training retriever and knowledge-augmented encoder; +4–16% absolute on three Open-QA benchmarks. Implication: retrieval probabilities exposed per document are the precedent for ExplanationRecord routing scores.
- **RETRO — Improving language models by retrieving from trillions of tokens** (arXiv 2112.04426, Borgeaud, Mensch, Hoffmann et al., DeepMind, ICML 2022). A frozen BERT retriever over a 2-trillion-token database of verbatim 64-token chunks (keys precomputed offline); chunked cross-attention fuses the k nearest neighbors; the database grows or swaps without retraining. 7.5B parameters match GPT-3 175B on the Pile. Implication: the strongest published precedent for MemCore's core claim — verbatim chunks in an external store with a frozen retriever beat parameter scaling — though access requires model surgery, so it complements the tool-layer approach. Borrow: precomputed frozen keys at write time, chunk-granularity storage, DB-swap-without-retraining.

## The MemOS / EverMemOS family (now read in depth)

Title-level in the first pass; papers, repos and press verified 2026-10-03. This family is the funded, shipping version of "memory as an operating system" — the closest thing to an incumbent category MemCore must position against.

- **Position paper** — *Memory-Augmented Generation* (arXiv 2505.22101, MemTensor + Shanghai Jiao Tong University + Renmin University + China Telecom Research Institute, May 2025). Elevates memory to a first-class OS-managed resource across three types — parametric (weights), activation (KV caches), plaintext (RAG text) — unified by the MemCube abstraction (provenance, versioning, tracking, fusion, migration). Vision only; no benchmarks.
- **Full system** — *MemOS: A Memory OS for AI System* (arXiv 2507.03724, v4 Dec 2025, 36 pp). MemScheduler (creation/activation/fusion/disposal), MemVault (hot/cold tier migration; tag/semantic/full-text loading modes), MemGovernance (access control, auditing, semantic watermarking), and a proposed paid "Memory-as-a-Service". MemOS-1031 tops their own LongMemEval leaderboard; the repo's protocol (Jul 2026) reports LoCoMo 88.83, LongMemEval 89.20, and a 35.24% token-savings claim.
- **A different group, easily confused**: *Memory OS of AI Agent* (arXiv 2506.06326, BAI-LAB, EMNLP 2025) imports literal OS mechanics — STM/MTM/LPM tiers, FIFO dialogue chains, segmented paging with heat-based eviction, user and agent persona tiers. Academic, plaintext-only, no company behind it. Its heat-based eviction is the closest thing in the family to MemCore's deterministic-write philosophy. (Benchmark caution: it reports +49.11 F1 over baselines under its own protocol, but 54.70/60.11 under EverMemOS's — LoCoMo scores swing 30+ points across protocols.)
- **EverMemOS** (arXiv 2601.02163, EverMind, San Mateo, Jan 2026). MemCells (episodic traces, atomic facts, time-bounded Foresight signals) clustered online into thematic MemScenes that distill stable structure and update user profiles; "self-organizing" means an LLM-run consolidation loop (systems-consolidation inspired) including conflict resolution; retrieval is MemScene-guided agentic search with an explicit sufficiency check. LoCoMo 93.05 (GPT-4.1-mini) vs Zep 85.22, MemOS 80.76, Mem0 64.20; ablations: without MemScenes 89.16, without MemCells 81.82 — structural organization carries ~12 points over flat storage, external evidence for MemCore's spatial bet. Costs ~19.7M tokens per full LoCoMo run: the write path is LLM-heavy. **The 93.05 is audit-contested** (github.com/dial481/locomo-audit): 99/1,540 gold answers wrong (a 93.57% ceiling), the judge accepts 62.81% of wrong-but-topical answers, a third-party reproduction gets 38.38, and full-context with the same CoT prompt scores 92.62. The "~94.5%" figure recorded in our first pass appears only in a third-party repo under a lenient rubric.
- **Commercial reality.** MemTensor (Shanghai, founded Nov 2024): ~11k-star repo, live cloud API and dashboard, $13.8M seed (May 2025) plus ¥100M pre-A (Jul 2026) led by Huawei Hubble and Honor — PitchBook total ~$28.6M, revenue-generating. EverMind: EverOS, a local-first Markdown-native memory runtime, 13.3k stars in ~11 months — the nearest commercial neighbor to MemCore's lane. EverMind funding unverified (Tracxn lists "Unfunded").
- **Lineage.** All descend in framing from MemGPT's LLM-as-OS metaphor (context window as RAM, storage paged via function calls, arXiv 2310.08560); none keeps self-paging as its centerpiece. Letta itself has since pivoted: the V1 memory-server API is retired, and the active code is letta-code, a TypeScript terminal harness (~25k stars on the original repo).

**What this family does that MemCore does not**: runtime scheduling (load/evict/migrate at write and access time — MemCore tiers only at read), heterogeneous memory types (KV-cache and parametric tiers), online LLM reconsolidation, and write-path governance. **What MemCore should borrow**: a deterministic offline "sleep-time" pass that recomputes rooms, strands, tunnels and access-heat promotion (the MemVault pattern, compatible with the no-LLM invariant since it is our own code, and already hinted in PLAN Phase 2's session-end update); per-record provenance and versioning (MemCube-style); EverMemOS's sufficiency check as a stop criterion for tiered loading; and the audit's evaluation controls — frozen judge, verified gold answers, multi-run variance, full-context-with-same-prompt baseline. **Explicit non-goals**: KV-cache-as-memory, LLM-run consolidation, Memory-as-a-Service. The family's write paths burn tens of millions of tokens per benchmark run; zero-LLM writes remain MemCore's cost, privacy and auditability edge.

## What remains shallow

Everything flagged unread in the first pass has now been read. Still abstract-level or unverifiable: the multimodal trio (V-Mem, CUE-Mem, SuperMemory-VQA — adjacent, skipped; abstention-eval precedents noted in research-scan.md §7), Synthius-Mem (no visible affiliation, self-reported numbers), MeMo's full author list (truncated in the arXiv HTML), and MemForest / MemMachine (still title-only). The shipping-ecosystem and commercial-platform surveys live in research-scan.md §8–9.