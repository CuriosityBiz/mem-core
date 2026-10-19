# Tantu design, v2 — the hybrid baseline

Supersedes the retrieval half of [design.md](design.md). The spatial thesis
("retrieval is a walk, not a query") was tested in Phase 0 against this plain
hybrid baseline and did not earn its complexity. This document is the design the
measured evidence supports. Spatial machinery returns only if a named gap survives
the measurement prerequisites in §7 — and only as an adapter behind an existing
port, never as a rewrite.

House rule from Phase 0: every claim in the design that can carry a number must
carry the number and its source. The evidence base is `eval/RESULTS.md`
(append-only, rounds 1–7) and six rounds of third-party review.

## 1. What v2 changes

| | design v1 | design v2 |
|---|---|---|
| Retrieval | route to room → search locally → positional bias → strand spread → rerank | **hybrid vector + FTS5, RRF-fused, top-k** |
| Corpus organization | Rooms (centroid clusters), strands, tunnels | **Flat** — one default room per project (schema keeps `room_id` for compatibility; it is set-and-ignored) |
| Write path | Scribe routes/places/links | Storer embeds and appends verbatim chunks |
| Embedding model | pinned mxbai-embed-large-v1, hard dim | **Configuration** — model id, dim, window all live in config (§5) |
| Explainability | ExplanationRecord of a walk | ExplanationRecord of the fusion (both leg lists, fused ranks) |

What survives unchanged from v1: the store (SQLite + sqlite-vec + FTS5 in one
file), verbatim memory records with validity windows, ports-and-adapters, no LLM
in the write path, offline by default, untrusted-content handling, the project
scope column, Python reference first.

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
   8 gold gains vs 8 losses, net zero) for 1.2 GB and ~0.4 s/query — cut on cost.
6. **Infrastructure:** sqlite-vec bit-identical recall to exact scan and LanceDB
   (~200× / 3× faster respectively); turn-based chunking over semantic (decided on
   the 5.4× token-cost gate; its quality leg is disclosed as truncation-confounded,
   RESULTS round 6 §E).

## 3. The retrieval pipeline (the only retrieval pipeline)

```mermaid
flowchart LR
    Q["query text"] --> E["embed via QueryEncoder
    (provider + query prefix from config)"]
    Q --> X["FTS5 match (BM25,
    fts5_escape-sanitized)"]
    E --> V["sqlite-vec kNN, top-k"]
    X --> F["RRF fuse (rank-based)"]
    V --> F
    F --> H["hits top-k
    + ExplanationRecord"]
```

- **Two legs, rank fusion.** Vector leg: normalized embedding, vec0 KNN (exact-scan
  fallback adapter retained). Lexical leg: BM25 over the full verbatim content.
  RRF constant 61 (literature default, used as-is). Ranks, not scores — the legs'
  scales never need calibration.
- **No routing step.** Retrieval is flat, `project`-scoped or cross-project.
- **No rerank by default.** A `Reranker` port exists (§6) as an optional adapter —
  it failed its Phase-0 gate but the port costs one ABC.
- **Explanation:** the record names embedder, both leg lists, both ranks, the fused
  order. Retrieval explains itself, cheaply now.
- **k and leg sizes are config.** The Phase-0 harness ran k=3; per-corpus.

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
  already works this way — `MemoryStore(path, dim=…)`, `FastEmbedProvider(dim=…)`;
  Phase 1 keeps the pattern and adds the dynaconf wiring).
- **The query prefix is part of the model config**, per-model — Phase 0 found
  fastembed applies none itself and prefix starvation cost arctic 44 points of
  recall (0.0515 → 0.4975 like-for-like). Prefixes ship in the preset table and are
  verified per preset by a smoke eval at first use.
- **Batching is mandatory.** fastembed pads whole calls to the longest input: an
  unbatched corpus embed peaked at 58.8 GB RSS (OOM, measured). The provider embeds
  in fixed batches (32) regardless of model.
- **Current default: mxbai-embed-large-v1** — recorded default, **provisional**. The
  pin decision (gemma vs mxbai, on cost dims 768/1.24 GB/2048-window vs 1024/0.64 GB/512-window)
  is deferred to the held-out QA set; either fits config-as-choice. Users may also
  point at anything fastembed or a local engine serves; upgrades over time are the
  design's intent, not an exception.
- **Model changes require re-embedding** the corpus; the store tracks
  `embedding_model_id` per batch and the app offers a re-embed maintenance run.

## 6. Ports (v2 surface)

```python
class EmbeddingProvider(Protocol):      # embed / embed_query / model_id / dim / window
    ...
class MemoryStore(Protocol):            # append / search_vectors / search_lexical /
    ...                                 # find_memory / upsert_room (compat) / project-scoped
class LexicalIndex(Protocol):           # FTS5 today; adapter behind the same face
    ...
class VectorIndex(Protocol):            # sqlite-vec today; exact-scan fallback adapter
    ...
class FusionPolicy(Protocol):           # RRF today; swappable, never reweighted silently
class QueryPreProcessor(Protocol):      # prefix application, per-model from config
class Reranker(Protocol):               # optional; absent by default (cut, Phase 0)
class SessionSource(Protocol):          # input adapters: pi transcripts today,
    ...                                 # exporter-format sessions; yields verbatim
                                        # {id, content + provenance} records
```

Sources are adapters because input formats churn faster than the store does — the
pi exporter (`eval/export_transcripts.py`, plus the git-ignored converter in
`eval/data/tools/`) is the first one; anything that normalizes to the exporter
shape plugs into the same write path (§9).

Ports removed from v1 retrieval: `Router`, `RoomPlacement`, `SpreadPolicy`,
`PositionalBias`, `WalkState`. The concepts live in `docs/routing.md` as a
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
    C --> W{"chunk longer than model window?<br>(window_tokens from config)"}
    W -- no --> E
    W -- yes --> WP["window policy (config)<br>default: full-chunk embed;<br>options: head+tail dual embed / sub-split<br>56% of the Phase-0 corpus exceeded 512 — see section 4"]
    WP --> E["EmbeddingProvider.embed<br>BATCHED 32 — mandatory<br>(unbatched corpus embed peaked 58.8 GB RSS)<br>documents embedded WITHOUT the query prefix"]
    E --> M["Memory record: verbatim content + embedding + provenance
    (source_uri, span, observed_at) + validity (valid_from / valid_to)
    + content-derived idempotency_key"]
    M --> A["MemoryStore.append_memory<br>ON CONFLICT(idempotency_key) DO NOTHING<br>replay returns the existing id"]
    A --> DB[("one SQLite file: memories + vec0 (kNN) + memories_fts (BM25) — contentless FTS, no double storage")]
```

Write-path rules, all measured or enforced in Phase 0:

1. **Verbatim, always.** The chunker slices; it never rewrites. Content lands once,
   unmodified, in `memories`; vec0 and FTS5 index it (contentless FTS with
   external content = `memories`).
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

## 10. End-to-end user workflows

Three workflows cover Phase 1–2: ingest, recall, and the switch that "models are
configuration" implies.

### 10.1 Ingest — "remember this session" (hook or `tantu ingest`)

```mermaid
sequenceDiagram
    actor U as User / agent session
    participant H as Hook / CLI ingest
    participant SRC as SessionSource
    participant ST as Storer
    participant EP as EmbeddingProvider
    participant DB as MemoryStore (SQLite: vec0 + FTS5)
    U->>H: session ends (or manual run)
    H->>SRC: open transcript (pi / exporter JSON)
    SRC-->>H: normalized messages + provenance
    H->>ST: chunk(messages) — deterministic, turn-based
    ST->>DB: idempotency check (content-derived keys)
    DB-->>ST: new chunks only (replays deduped)
    ST->>ST: window-policy check (config)
    ST->>EP: embed(new chunks, batched 32, no prefix)
    EP-->>ST: vectors (model from config; local, offline)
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
        REC->>DB: rewrite vectors at the new dim (embedding_model_id tracked)
    end
    REC->>EV: preset smoke eval (prefix wired? recall sane?)
    EV-->>U: smoke result + old-vs-new summary
    Note over U,DB: recall switches immediately after the run;<br>rollback = config swap + re-embed again
```

No migration framework is needed for the switch — verbatim content and provenance
are untouched; only the vec0 column changes. This workflow is the direct product
of section 5: upgrading over time is the design's intent, not an exception.
