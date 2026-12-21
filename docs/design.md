# MemCore design (v0.1) — the hybrid baseline

**The active design document.** First and only full design — project stage v0.1.

**How we got here — the short version.** The original design
([archive/design.md](archive/design.md)) proposed a spatial retrieval thesis —
rooms, strands, walks, "retrieval is a walk, not a query." Before building it, we
built the evaluation harness first (Phase 0, `eval/`): exported 78 real sessions
into a corpus, authored QA pairs, implemented each proposed feature as a measured
layer, and ran keep/cut gates with paired bootstraps — then survived six rounds of
external adversarial review that demanded follow-up experiments (r-sweeps, routing
calibration probes, tokenizer-aware truncation controls, family-wide multiplicity
correction; raw record in `eval/RESULTS.md`, rounds 1–7). The verdict: the spatial
layers showed no gain in any tested configuration; the plain hybrid baseline
(vector + full-text, RRF) won. This document is that baseline's design — and the
evidence trail behind every load-bearing claim. The old document is preserved in
the archive as the record of what was tested and rejected.

Spatial machinery returns only if a named gap survives the measurement
prerequisites in §7 — and only as an adapter behind an existing port, never as a
rewrite.

House rule from Phase 0: every claim in the design that can carry a number must
carry the number and its source. The evidence base is `eval/RESULTS.md`
(append-only, rounds 1–7) and six rounds of third-party review.

## 1. What this design changes

| | archived design (v1) | this design |
|---|---|---|
| Retrieval | route to room → search locally → positional bias → strand spread → rerank | **hybrid vector + full-text, RRF-fused, top-k** — both legs on sqlite-vec + FTS5 by default, LanceDB an equal opt-in (§3, "The LanceDB move") |
| Corpus organization | Rooms (centroid clusters), strands, tunnels | **Flat corpus + topic taxonomy** — every memory has a topic (product word: spool), optional category/sub-category; organization, not routing (§11) |
| Write path | Scribe routes/places/links | **Storer (the loom)**: derive topic, chunk, embed, append |
| Embeddings | — | **Configuration** — model id, dim, window all live in config (§5) |
| Explainability | ExplanationRecord of a walk | ExplanationRecord of the fusion (both leg lists, fused ranks) |

What survives unchanged from v1: verbatim memory records with validity windows,
ports-and-adapters, no LLM in the write path, offline by default, untrusted-content
handling, the project scope column, Python reference first. The store itself moved:
SQLite stays canonical for text and metadata, and one derived Lance table now
carries both retrieval legs (§3, "The LanceDB move").

## 2. Why — the Phase 0 verdict

Measured on 78 real sessions (229-chunk corpus, 68 QA pairs, headlines on the
scorable-61 subset, paired bootstraps throughout):

1. **Hybrid beats vector-only for the pinned model** (recall@3 0.5137 → 0.5902,
   +0.0765 CI crossing zero; MRR 0.5328 → 0.6284, +0.0956 CI excluding zero under
   all four seeds). Mechanism now measured (§4): for short-window models most of
   the lift is FTS compensating for truncated vectors; for a long-window model it
   is genuine complementarity.
2. **Routing showed no gain in any tested configuration** — centroid placement,
   size-capped placement, natural 52-room MiniLM placement, semantic k-means rooms
   with the rooms-routed knob swept (r = 1–14), against *both* the vector and the
   shipped hybrid baselines. Monotone-below-flat at every r. Harms were
   configuration-dependent and nothing survived family-wide Bonferroni (×16, all
   16 dual-metric CIs printed in RESULTS.md).
3. **Positional bias and trajectory are not testable in a static harness** —
   cut by construction, not by measurement.
4. **Strand spreading** was mildly dilutive whenever not artifact-swamped
   (multi-room probe −2.5 recall) at ~74% corpus token reach.
5. **Cross-encoder rerank** reorders actively (top-3 changed in 65/68 questions;
   8 gold gains vs 8 losses, net zero) for 1.2 GB and ~0.4 s/query (measured under
   the Phase-0 ONNX engine; the torch engine is slower still, §5) — cut on cost.
6. **Infrastructure:** sqlite-vec bit-identical recall to exact scan and to
   LanceDB **flat** search (~200× / 3× faster respectively); the bit-identity
   holds for flat Lance only — an ANN index is a quality-gated opt-in whose
   equivalence is measured recall, never bit-identity (§3, "The LanceDB move";
   the exact-scan adapter was later retired with the single-copy amendment).
   Turn-based chunking over semantic (decided on the 5.4× token-cost gate; its
   quality leg is disclosed as truncation-confounded, RESULTS round 6 §E).

## 3. The retrieval pipeline (the only retrieval pipeline)

```mermaid
flowchart LR
    Q["query text"] --> E["embed via QueryEncoder
    (provider + query prefix from config)"]
    Q --> X["Lance native FTS match (BM25,
    fts5_escape-sanitized)"]
    E --> V["Lance flat kNN, top-k
    (ANN a quality-gated opt-in)"]
    X --> F["RRF fuse (rank-based)"]
    V --> F
    F --> H["hits top-k
    + ExplanationRecord"]
```

- **Two legs, rank fusion — one shared Lance table; sqlite-vec + FTS5 the
  default engines (owner decision 2026-12-20), LanceDB the opt-in backend.**
  Default engines: vec0 exact kNN whose mirror derives from the shared Lance
  table, plus FTS5 BM25 over the canonical content. Lance backend: normalized
  embedding, Lance flat (exact) kNN — an ANN index is a quality-gated opt-in,
  off by default — plus BM25 over the full verbatim content via Lance's
  native full-text index, configured toward FTS5's tokenizer defaults.
  sqlite-vec + FTS5 are permanent default engines, never retirement
  candidates. RRF constant 61 (literature default, used as-is). Ranks, not
  scores — the legs' scales never need calibration.
- **No routing step.** Retrieval is flat, `project`-scoped or cross-project.
- **No rerank by default.** A `Reranker` port exists (§6) as an optional adapter —
  it failed its Phase-0 gate but the port costs one ABC.
- **Explanation:** the record names embedder, both leg lists, both ranks, the fused
  order. Retrieval explains itself, cheaply now.
- **k and leg sizes are config.** The Phase-0 harness ran k=3; per-corpus.

### The LanceDB move — what landed (2026-12-19/20)

Plan [2026-12-19-lancedb-move](plan/2026-12-19-lancedb-move.md), segments
L1–L7, all merged on `lancedb-move`:

| Segment | Outcome |
|---|---|
| L1 | Flat-default parity (Lance flat ≡ exact battery); ANN config — `ivf_pq` a quality-gated opt-in, off by default |
| L2 | Native FTS lexical leg on the shared table; FTS5↔Lance top-k overlap Jaccard@5 **0.958** with the plan §3.2 config (folding on) |
| L3 | Wiring — `lexical_index.backend`; Lance lexical requires Lance vector, validated at config load *(superseded by the store x engine matrix, plan 2026-12-21 §1.3: Lance lexical requires a Lance TABLE — `store='lance'` or vector backend `lancedb`; engines and store stay independent, typed errors govern invalid pairs)* |
| L4 | Evidence gate (`eval/RESULTS.md`): Lance-flat ≡ sqlite-vec **68/68** top-3; hybrid **0.5792 / 0.6120** vs **0.5738 / 0.6284** — both diffs inside the paired CI; reconcile ≈150–160 ms per cycle at ~5k rows |
| L5 | Default flip — both legs Lance; sqlite-vec + FTS5 selectable as rollback *(superseded by L7: the flip was reverted; the sqlite engines are the permanent default engines)* |
| L5b | Single-copy embeddings (plan §10): vectors live only in Lance; fragment policy — `optimize()` past 100 fragments |
| L6 | This doc pass |
| L7 | Default restored to sqlite-vec + FTS5 — Lance becomes the opt-in backend; single-copy storage unchanged (owner decision 2026-12-20) |

**End-state — single copy.** SQLite stays canonical for verbatim text,
metadata, and strands; the stored vectors live **only** in the Lance table
(`memories` has no `embedding` blob — migration 005), which also carries the
lexical `content` column. A lost Lance table loses the stored vectors: they
are regenerated by `mem-core re-embed` from content, never copied from
SQLite. sqlite-vec + FTS5 are the permanent default engines — the vec0 mirror derives
from the Lance table, so the `lancedb` extra is required under either choice; *(superseded by the store x engine matrix, plan 2026-12-21 §3.2: under the shipped all-sqlite default `store='sqlite'` the vec0 table is the store of record and the extra is NOT required — single-copy applies to the `store='lance'` cells)* the exact-scan adapter is retired (plan §10.3).

### The store x index matrix — what landed (2026-12-21)

Plan `2026-12-21-store-index-matrix.md` (branch `store-index-matrix-design` @ `33b7b3f`), segments M1–M5:

| Segment | Outcome |
|---|---|
| M1 | Config surface — `vector_index.store: sqlite\|lance` (default `sqlite`); the matrix validator replaces the L3 coupling rule |
| M2 | Cell E ships — the all-sqlite default completes with the `lancedb` extra completely absent (vec0 is the store of record) |
| M3 | Store switch both directions — `iter_vec0_vectors` reader + union fill: a switch never deletes a vector, no model call; dim mismatch refuses until re-embed |
| M4 | Cells C/D wired — Lance lexical reads the Lance side composed inside `SqliteVecIndex`; the replace fires on union-fill additions |
| M5 | This doc pass — matrix table + store-key docs |

Cells A–E ship; F/G/H are rejected at config load with typed errors
(plan §1.3). Switch rule (plan §3.4): copy-first + union fill, no model
call; width changes need `mem-core re-embed`.

## 4. The window table — why the embedding config matters

Phase 0's controlled experiment (FTS head-truncated to each model's own tokenizer
window, paired bootstraps, scorable-61):

| model (window / dim / size) | layers 1→2 lift | lift composition |
|---|---|---|
| all-MiniLM-L6-v2 (256 / 384 / 0.09 GB) | +13.9 recall | partial compensation; probable genuine residual (+6.8, unadjusted-sig) |
| snowflake-arctic-embed-m (512 / 768 / 0.43 GB) | +5.7 | ≈ all compensation |
| **mxbai-embed-large-v1 (512 / 1024 / 0.64 GB — current default)** | +7.7 recall | **≈ all truncation compensation** (FTS recovering tail text the 512-token window drops from 56% of chunks) |
| embeddinggemma-300m (2048 / 768 / 1.24 GB) | +12.6 recall | **near-pure complementarity** (residual +10.9, unadjusted-sig; largest model, best numbers, statistically tied with the rest at n=61) |

Design consequences:

1. **The window must be first-class config.** Truncation is not an edge case here — it is
   the dominant quality mechanism for short-window models. Config exposes `window_tokens`
   per model and Phase 1 ingests with an explicit policy: full-chunk embedding as now, and
   (configurable, default off) head+tail dual embedding or chunk sub-splitting at the window.
2. **Hybrid is load-bearing, not decorative.** With a 512-token window it carries
   compensation duty; with a long window it carries complementarity. Never make the
   lexical leg optional at write time.
3. **Nothing in this family survived family-wide multiplicity correction** — treat
   ordering below as preferences, not verdicts. The gemma-vs-mxbai choice awaits the
   held-out QA set (§7).

## 5. Embedding models are configuration

Phase-0 lesson: rankings across four candidates were indistinguishable at n=61, and
the mechanism answer (window) mattered more than the model choice. So:

- **One config object names the embedding model.** `{ model_id, dim, window_tokens,
  query_prefix, cache_dir }` — a named preset table shipped with the app plus a
  free-form entry. Switching models is reconfig + recompute (§6), never a code
  change. `EMBEDDING_DIM` is never a constant outside config: schema, provider,
  and store all take it from the config object at construction (the eval harness
  already works this way — `MemoryStore(path, dim=…)`,
  `SentenceTransformersProvider(dim=…)`;
  Phase 1 keeps the pattern and adds the dynaconf wiring).
- **The query prefix is part of the model config**, per-model — Phase 0 found the
  embedding engine applies none itself on a plain encode call (verified for
  fastembed 0.8.1 then and for sentence-transformers 6.1.0 now — the harness
  prepends prefixes itself) and prefix starvation cost arctic 44 points of
  recall (0.0515 → 0.4975 like-for-like). Prefixes ship in the preset table and are
  verified per preset by a smoke eval at first use.
- **Batching is mandatory.** Padding-to-longest-input makes unbatched corpus
  embeds explode: 58.8 GB RSS, OOM-killed (measured 2026-10-18 under the
  then-fastembed engine — the same shape applies to torch's batched attention).
  The provider embeds in fixed batches (32) regardless of model or engine.
- **Current default: mxbai-embed-large-v1** — recorded default, **provisional**. The
  pin decision (gemma vs mxbai, on cost dims 768/1.24 GB/2048-window vs 1024/0.64 GB/512-window)
  is deferred to the held-out QA set; either fits config-as-choice. Users may also
  point at anything the engine serves — the HuggingFace hub via sentence-transformers
  today; upgrades over time are the design's intent, not an exception.
- **Engine behind the port: sentence-transformers 6.1.0 (PyTorch), swapped in
  segment 0.19** (2026-10-20) for the Phase-0 fastembed/ONNX engine. The port
  made the swap an adapter change, never a rewrite. Measured on the real
  dataset (68 pairs, 229 chunks, k=3; `eval/RESULTS.md`, 2026-10-20 section):
  retrieval quality **bit-identical** to the ONNX engine — recall@3 layer1/2/3
  0.4681 / 0.5368 / 0.5294, MRR and per-ability breakdowns equal to the fourth
  decimal. Cost: ~2× embed latency (0.030 → 0.055 s/query) and the torch
  dependency weight (~2.5 GB venv vs onnxruntime's ~0.2 GB); the cut `Reranker`
  (§6) would run ~6× slower under torch (0.41 → 2.48 s/query) — the cut stands.
- **Model changes require re-embedding** the corpus; the store tracks
  `embedding_model_id` per batch (SQLite keeps the id; the stored vectors live
  in the Lance table — §3, "The LanceDB move") and the app offers a re-embed
  maintenance run.

## 6. Ports

```python
class EmbeddingProvider(Protocol):      # embed / embed_query / model_id / dim / window
    ...
class MemoryStore(Protocol):            # append / search_vectors / search_lexical /
    ...                                 # find_memory / upsert_room (compat) / project-scoped
class LexicalIndex(Protocol):           # FTS5 default; Lance native FTS opt-in
    ...
class VectorIndex(Protocol):            # sqlite-vec default (vec0 derived from Lance); Lance flat opt-in
    ...
class FusionPolicy(Protocol):           # RRF today; swappable, never reweighted silently
class QueryPreProcessor(Protocol):      # prefix application, per-model from config
class Reranker(Protocol):               # optional; absent by default (cut, Phase 0)
class SessionSource(Protocol):          # input adapters: pi transcripts today,
    ...                                 # exporter-format sessions; yields verbatim
                                        # {id, content + provenance} records
class Classifier(Protocol):             # topic taxonomy assignment (§11):
    ...                                 # provenance-derived default; optional
                                        # label-embedding / small-model adapters
class Exchange(Protocol):              # export/import/sync: file, git, S3 (§12)
    ...
```

Sources are adapters because input formats churn faster than the store does — the
pi exporter (`eval/export_transcripts.py`, plus the git-ignored converter in
`eval/data/tools/`) is the first one; anything that normalizes to the exporter
shape plugs into the same write path (§9).

Ports removed from v1 retrieval: `Router`, `RoomPlacement`, `SpreadPolicy`,
`PositionalBias`, `WalkState`. The concepts live in [archive/routing.md](archive/routing.md) as a
documented, measured, rejected branch — with the evidence attached.

## 7. What has NOT been measured — the frontier and its prerequisites

Before any supersession/validity design (or a spatial revisit) is written:

1. **Held-out QA set** on the 64 sessions without pairs — every current claim is
   full-set; no generalization test exists. This gates the model pin and unblocks
   honest "significant" language for the gemma/MiniLM residuals.
2. **Threshold-based abstention metric** — gold-based recall cannot score the
   abstention pairs (their recorded sources exist in the corpus but are judged
   non-answer-bearing; retrieving them is the wrong behavior and counts as hits).
3. **Stale-hit/miss breakdown of knowledge-update failures** (baseline recall
   0.5333, worst ability axis measured) — is the miss a retrieval miss or a
   stale-vs-current collision answer layer? Only then: validity windows,
   supersession links, the original "knowing what you no longer know" thesis.

These three are the actual Phase 1 backlog for memory quality. Phase 1 work that
does NOT require them: store/provider/fusion ports, config wiring, ingest path,
re-embed tooling.

## 8. Honest limits (record them once, here)

- n=61 scorable pairs; CI half-width ±9–12 points — effects below ~10 points are
  invisible; every "no gain" above is "no gain at this resolution."
- Single user, single project family, English code-prose corpora.
- Turn-based chunking decided on cost; its quality comparison was
  truncation-confounded (semantic chunks: median 4,322 tokens, 97.6% over 512).
- No LLM in the harness — answer quality never evaluated; recall is the proxy.
- The personal QA corpus stays local (git-ignored); the findings doc that drove
  these decisions is deliberately uncommitted.

## 9. The input pipeline (write path)

The write path is deliberately boring: verbatim text, deterministic chunking,
batched embedding, single idempotent append. **No LLM anywhere** (invariant 1) —
everything below is a pure function plus storage.

```mermaid
flowchart LR
    S["SessionSource adapter:<br>pi sessions / exporter JSON"]
    --> N["normalize:<br>filter trivial turns,<br>keep provenance"]
    --> C["turn-based chunker<br>(deterministic; median 596 cl100k tokens/chunk in the Phase-0 corpus)"]
    C --> T["topic assignment (§11):<br>provenance-derived default —<br>every memory always has a topic"]
    C --> W{"chunk longer than model window?<br>(window_tokens from config)"}
    W -- no --> E
    W -- yes --> WP["window policy (config)<br>default: full-chunk embed;<br>options: head+tail dual embed / sub-split<br>56% of the Phase-0 corpus exceeded 512 — see section 4"]
    WP --> E["EmbeddingProvider.embed<br>BATCHED 32 — mandatory<br>(unbatched corpus embed peaked 58.8 GB RSS)<br>documents embedded WITHOUT the query prefix"]
    T --> M
    E --> M["Memory record: verbatim content + embedding + topic/category<br>+ provenance (source_uri, span, observed_at)<br>+ validity (valid_from / valid_to)<br>+ content-derived idempotency_key"]
    M --> A["MemoryStore.append_memory<br>ON CONFLICT(idempotency_key) DO NOTHING<br>replay returns the existing id"]
    A --> DB[("SQLite file: canonical memories + metadata<br>derived Lance table: the stored vectors + content (both retrieval legs)")]
```

Write-path rules, all measured or enforced in Phase 0:

1. **Verbatim, always.** The chunker slices; it never rewrites. Content lands once,
   unmodified, in `memories` — SQLite stays the durable text record. The Lance
   table carries a derived `content` copy that feeds the FTS leg, and the fresh
   vector's single stored copy (single-copy embeddings: no blob in `memories`).
2. **Deterministic + idempotent.** Chunk boundaries and the content-derived
   `idempotency_key` make re-ingesting the same session a no-op returning the
   existing memory ids (measured: `ON CONFLICT DO NOTHING`). The pipeline can be
   re-run freely — cron, hooks, retries.
3. **Documents unprefixed; queries prefixed** (per-model, from config — prefix
   starvation cost arctic 44 recall points when wrong).
4. **Batching is mandatory** (unbatched gemma corpus embed peaked 58.8 GB RSS).
5. **The window policy is where section 4's mechanism lands.** Default preserves
   Phase-0 behavior (full-chunk embedding; FTS carrying compensation duty). The
   config options exist because we now know exactly what the window costs.
6. **Validity windows are written, not computed.** `valid_from` at ingest;
   `valid_to` open until supersession exists (frontier, section 7) — the write path
   does not judge content.
7. **Topic assignment is derivation, not judgment.** Every memory gets a topic from
   its provenance (source → config topic map); optional `Classifier` adapters only
   refine category/sub-category and never block an append (§11).

## 10. End-to-end user workflows

Three workflows cover Phase 1–2: ingest, recall, and the switch that "models are
configuration" implies.

### 10.1 Ingest — "remember this session" (hook or `mem-core ingest`)

```mermaid
sequenceDiagram
    actor U as User / agent session
    participant H as Hook / CLI ingest
    participant SRC as SessionSource
    participant ST as Storer
    participant EP as EmbeddingProvider
    participant DB as MemoryStore (SQLite + derived Lance table)
    U->>H: session ends (or manual run)
    H->>SRC: open transcript (pi / exporter JSON)
    SRC-->>H: normalized messages + provenance
    H->>ST: chunk(messages) — deterministic, turn-based
    ST->>ST: assign topic (provenance-derived, classifier optional)
    ST->>DB: idempotency check (content-derived keys)
    DB-->>ST: new chunks only (replays deduped)
    ST->>ST: window-policy check (config)
    ST->>EP: embed(new chunks, batched 32, no prefix)
    EP-->>ST: vectors (model from config, local, offline)
    ST->>DB: append_memory × N (verbatim + vector + provenance)
    DB-->>H: {ingested, deduped, chunk ids}
    H-->>U: one-line summary (silent on no-op)
```

### 10.2 Recall — "what did we decide last week?" (agent turn, MCP/hook)

```mermaid
sequenceDiagram
    actor U as User
    participant A as Agent
    participant R as recall tool (MCP server / hook)
    participant QP as QueryPreProcessor
    participant EP as EmbeddingProvider
    participant DB as MemoryStore
    participant F as FusionPolicy (RRF, k=61)
    U->>A: question in conversation
    A->>R: recall(question, k, project scope?)
    R->>QP: apply model's query prefix (config)
    QP->>EP: embed_query(prefixed question)
    par vector leg
        EP->>DB: search_vectors(query_vec, k)
        DB-->>F: vector hits (cosine ranks)
    and lexical leg
        R->>DB: search_lexical(question, k) — BM25 over full text
        DB-->>F: lexical hits (BM25 ranks)
    end
    F-->>R: fused top-k
    R-->>A: hits + ExplanationRecord (embedder id, both leg lists, fused order)
    A-->>U: answer (retrieval inspectable on request)
```

### 10.3 Embedding-model switch — "a better model shipped"

```mermaid
sequenceDiagram
    actor U as User
    participant CFG as Config (model_id, dim, window, prefix — one object)
    participant REC as re-embed maintenance run
    participant EP as EmbeddingProvider (new preset)
    participant DB as MemoryStore
    participant EV as smoke eval (per preset)
    U->>CFG: pick a preset (e.g. mxbai → newer model)
    U->>REC: run (or auto-offered on first use after the change)
    loop batches of 32 chunks
        REC->>DB: read verbatim contents (no re-chunk, no rewrite)
        REC->>EP: embed batch
        REC->>DB: write vectors into the Lance table at the new dim (embedding_model_id tracked)
    end
    REC->>EV: preset smoke eval (prefix wired? recall sane?)
    EV-->>U: smoke result + old-vs-new summary
    Note over U,DB: recall switches immediately after the run, rollback = config swap re-embed again
```

No migration framework is needed for the switch — verbatim content and provenance
are untouched; only the Lance table's vectors change (SQLite keeps the model id,
and a heal pass re-embeds rows already at the new model id). This workflow is the
direct product of section 5: upgrading over time is the design's intent, not an
exception.

## 11. Organization — the topic taxonomy (spools)

What Phase 0 cut was **routing** — steering queries into clusters. Grouping,
classification and browsing were never on trial, and v1 conflated the two ("rooms"
were both organization and routing units). This design separates them cleanly: organization
exists; retrieval ignores it unless the *user* says otherwise.

**The taxonomy.** Every `Memory` has a **topic** (required; product word: *spool* —
everything on one spool shares a topic), and an optional **category** and
**sub-category** from a config-defined taxonomy tree. Code names are plain:
`topics(topic_id, name, parent_category…)`; `memories` gains `topic_id`,
`category`, `subcategory` columns. The v1 `rooms` schema column stays for
migration compatibility; it no longer drives anything.

**Assignment — derivation first, classification optional, never LLM by default:**

1. **Derive (default, always on).** Topic comes from provenance: the
   `SessionSource` adapter plus the config's source→topic map. In the Phase-0
   corpus this is exact — the 9 projects *were* the natural topics. Fallback
   guarantee: a memory with no rule match gets its source's default topic. Every
   memory always has a topic because the floor is its source, not a classifier's
   confidence.
2. **Classify (optional adapters, measured before defaulting).** The `Classifier`
   port — nearest-label embedding (reuse the configured `EmbeddingProvider` and
   embed the label set once) or a small local SetFit-class model. No LLM. **Eval
   gate first:** Phase 0's centroid placement collapsed to 1 room (mxbai) or 52
   (MiniLM), so nearest-centroid-style assignment is an open question at personal
   corpus scale — the classifier must beat provenance-derivation on the
   project-labeled corpus (ground truth exists for free) before it defaults. Below
   the confidence threshold, the derived topic stands: classification refines, it
   never strands a memory.
3. **Re-classify (explicit maintenance).** Bulk relabeling — optionally LLM-assisted —
   is a user-triggered, recorded, reversible job, on the same precedent as the
   re-embed run (§10.3). The write path never needs it.

**How it interacts with retrieval.** Flat hybrid stays the only retrieval path —
auto-routing remains cut (four placement families, r-swept, both baselines,
§4.1). But **explicit scope is user intent**, and the mechanism is already
measured: `search_vectors`/`search_lexical` accept scope filters (the Phase-0
harness's room-scope plumbing becomes topic/scope filters). `recall(question,
topic=…, category=…)` narrows on demand; `ExplanationRecord` reports matched
topics regardless. The CLI/app facet views are the taxonomy browser and the
strand map — the spatial UI ideas (palace map, walk replay) map here without the
spatial machinery.

**Strands** keep their v1 meaning minus the room boundary: typed links
(`near`/`caused`/`supersedes`) between any two memories, cross-project included
(what v1 called tunnels are just cross-scope strands). Supersession strands remain
frontier-gated (§7).

## 12. Export & sync — the `Exchange` port

Memories outlive machines and formats; the store must travel. One canonical
exchange format, one port, adapters where you keep things: **file, git, S3** —
and anything an adapter can write. *Never a live database file*: export is a
snapshot stream; import is a merge. Sync conflicts are designed out by
construction (below) rather than resolved by machinery.

**Format: `mem-core-export` (NDJSON — one record per line, sorted by content hash):**

```
{"format": "mem-core-export/1", "mem_core_version": "…", "exported_at": "…",
 "embedding": {"model_id": "…", "dim": 1024, "window": 512}, "counts": {"memories": N, "strands": M}}
{"type": "topic", "topic_id": "…", "name": "…", "category": "…", "subcategory": null}
{"type": "memory", "key": "<content-hash>", "content": "…", "provenance": {"source_uri": "…", "span": "…", "observed_at": "…"},
 "valid_from": "…", "valid_to": null, "topic": "…", "importance": 1.0}
{"type": "strand", "from": "<content-hash>", "to": "<content-hash>", "strand_type": "supersedes"}
```

- **Vectors excluded by default** — model-specific, heavy, and derivable; the
  header carries `{model_id, dim, window}` so an importer knows whether anything
  must be re-embedded. `--with-vectors` exists for same-model quick restores.
- **Sorted, line-based, content-hashed keys → stable git diffs**; gzip for S3.
- **Import is merge by content-derived idempotency key** (the measured
  `ON CONFLICT DO NOTHING` behavior) — re-importing, importing twice across
  machines, or git-merging two exports cannot duplicate a memory.
- **Model/dim mismatch at import triggers the existing re-embed machinery**
  (§10.3) — one workflow serves both model-switch and foreign-import.
- **Append-only records** (validity stays open until supersession exists — §7):
  no tombstones, no conflict resolution, no ordering hazards. When supersession
  arrives, its merge semantics ship with it.
- **Privacy is a stance:** export is explicit and local; git/S3 adapters carry the
  user's own credentials; an `age`-encrypted envelope adapter is the noted
  extension, not a promise.

**Adapters:** `file` (reference), `git` (file + commit/push to any remote —
GitHub, GitLab, self-hosted), `s3` (any S3-compatible endpoint; versioned objects +
`latest` pointer). All behind `Exchange`; all resolved from the one config
object per §6's capability rule.
