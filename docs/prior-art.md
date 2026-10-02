# Prior art notes

Research notes on prior systems and ideas Tantu draws from. Each section says what it is, where it was verified, and what (if anything) it implies for the design. Items we have not yet looked up are listed at the end. Keep claims sourced; this doc is for grounding, not marketing.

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

**Mapping to Tantu.** The data model is close to a literal translation:

| Loci level | Tantu | Schema |
|---|---|---|
| Palace (environment) | The store, scoped by project | `project` column, palace map |
| Route (fixed order) | Walk + learned route prior | `trajectory_log`, `room_transitions` |
| Locus (station) | Room | `rooms(centroid, entry_memory_id, ...)` |
| Sub-position in a locus | A memory's position in its room | `temporal_rank`, `centroid_distance` |
| Image at a position | Memory | `memories(content, embedding, ...)` |

**Where Tantu deviates, deliberately.**

- *The route is learned, not fixed.* Classical loci fixes one route forever; Tantu learns a statistical route (`room_transitions` as a retrieval prior). Whether a learned route beats plain similarity search is exactly the Phase 0 hypothesis.
- *Palaces accumulate instead of being cleared.* Classical technique reuses palaces by wiping them; Tantu keeps history and handles staleness with validity windows and `supersedes` strands.
- *The framework is emergent, not familiar.* Classical loci works because the palace is pre-learned (you have walked your house a thousand times). Tantu's rooms are computed clusters you have never seen. The palace map, `status` and the retrieval inspector are the "learn your palace" step, made explicit — which is why the inspectability principle in the README is not decoration but load-bearing.

**Status: inspiration, not evidence.** The method of loci is a mnemonic for deliberate human memorization. That its structure transfers to machine retrieval is a hypothesis; Phase 0 decides which pieces earn a place.

## Engram: a name collision, and a paper that matters anyway

Two unrelated projects share the name — both borrowed from the neuroscience term *engram* (the physical trace a memory leaves in the brain):

- **ENGRAM** — the agent-memory system with typed memories. This is the project the README's prior-art credit refers to. Not yet looked up in detail.
- **Engram** — the conditional-memory module from *Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models* (arXiv 2601.07372, Peking University + DeepSeek-AI). Unrelated to agent-memory systems; it is a model-architecture paper. Summarized below because its findings bear directly on Tantu's design questions.

### The paper in brief

- **Thesis.** Transformers have no native knowledge-lookup primitive, so they simulate retrieval through computation: early attention + FFN layers re-derive static entities (e.g. "Diana, Princess of Wales" over ~6 layers) that are really just table entries. The fix is a conditional-memory module — classic N-gram embeddings modernized — as a second sparsity axis alongside MoE's conditional computation.
- **Architecture.** (1) tokenizer compression to canonical IDs (~23% vocabulary reduction on a 128k tokenizer); (2) multi-head hashing of 2-/3-gram suffixes into massive prime-sized embedding tables, O(1) lookup; (3) context-aware gating: the current hidden state is the Query, the retrieved embedding is Key/Value, and a scalar gate suppresses lookups that contradict context (handles hash collisions and polysemy); (4) short depthwise conv, then residual add — inserted only at selected layers (2 and 15 in the 27B model).
- **U-shaped allocation law.** With total parameters and FLOPs fixed, sweep ρ = the share of the inactive ("sparse") parameter budget given to MoE experts versus memory slots. The optimum is ρ ≈ 75–80%, stable across scales. Pure MoE and pure memory both lose. Memory and computation are complements, not competitors.
- **Results.** Engram-27B (55 routed experts + 5.7B memory parameters) beats the iso-parameter, iso-FLOPs MoE-27B (72 experts) on the same 262B-token run: MMLU +3.0, CMMLU +4.0, and — notably — larger gains in *reasoning* (BBH +5.0, ARC-Challenge +3.7, DROP +3.3) and code/math (HumanEval +3.0, MATH +2.4) than in knowledge tasks, where memory should intuitively help.
- **Mechanism.** CKA/LogitLens analyses show Engram's shallow layers are functionally equivalent to the baseline's deeper layers: offloading static reconstruction effectively "deepens" the network for reasoning.
- **Long context.** Delegating local dependencies to lookups frees attention capacity for global structure: Multi-Query NIAH 84.2 → 97.0, Variable Tracking 77.0 → 89.0.
- **Systems.** Deterministic hashing means memory addresses are known before the layer executes, enabling prefetch from host memory: a 100B-parameter table offloaded to host RAM costs < 3% throughput. Zipfian access patterns justify a tiered cache hierarchy (HBM → DRAM → SSD).

### What it implies for Tantu

Parametric memory inside model weights (Engram) and non-parametric external memory at the tool layer (Tantu) are orthogonal, but the paper's findings rhyme with Tantu's design questions:

1. **Cheap deterministic lookup beats re-derivation** — Tantu's thesis one level down. The same caveat applies: most of Engram's measured gain came from verbatim storage with good keys, and the reasoning gains were side effects of freed capacity. That is the pattern our honest caveat and the Phase 0 gate anticipate: structure must earn its complexity over the boring baseline.
2. **The U-shape is a warning.** Both extremes lose (pure computation = flat store leaves value on the table; pure memory = loses dynamic capacity). Tantu should expect a hybrid optimum and must find its own ρ empirically, one Phase 0 layer at a time.
3. **Gating ≈ positional bias + validity windows.** Engram suppresses retrieved content that contradicts the current context via a scalar gate; Tantu's counterparts are recency/proximity/decay boosts and `valid_from`/`valid_to`. Neither takes "whatever matches the key" at face value.
4. **Predictable addressing enables prefetch.** Engram prefetches because hash IDs are known before execution. `room_transitions` is the same idea: a learned route makes the next room predictable and cheap to pre-load. A concrete argument for keeping the trajectory prior (Phase 0 layer 7) even if raw routing gains (layer 4) turn out small.
5. **Zipfian locality justifies tiered loading.** A small hot set carries most accesses. Engram tiers HBM → DRAM → SSD; Tantu's tiered loading (tiny palace map at startup, deep recall on demand) is the same shape.

## Now verified

MemPalace, ENGRAM (the typed-memory system) and Cognee have since been looked up in detail, along with the wider landscape of memory papers and projects — see [research-scan.md](research-scan.md). The MemPalace critique there (arXiv 2604.21284) matters most: an independent audit attributes its benchmark results to verbatim storage + embedding quality rather than the spatial metaphor, confirming the pattern our README's honest caveat anticipates.

Still unread:

- Adjacent lines from the Engram paper's related work, should they ever matter: OverEncoding, SCONE, N-Grammer, PKM/PEER/UltraMem (parametric memory), REALM/RETRO (non-parametric).
- Deeper reads of the MemOS/EverMemOS family (title-level only in the scan so far).