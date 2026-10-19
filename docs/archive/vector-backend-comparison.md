# Vector backend comparison: the `VectorIndex` decision memo

Every candidate engine for the `VectorIndex` port, compared — the criteria and benchmark gates for [PLAN.md](../../PLAN.md)'s open question ("Vector backend: SQLite extension, exact scan, or LanceDB?"). Companion to [stack.md](../stack.md) (§1 catalogue, §7 growth ladder, §8 adoption rules) and [design.md](design.md) (§4.2–4.3 the ports, §5 profiles). Versions and maintenance status verified against PyPI, the GitHub API and upstream docs on **2026-10-04**; re-verify before any adoption (stack.md §8 rule 2). The decision itself stays with the Phase 0/1 benchmarks — this memo fixes *what to measure*, not what wins. Chosen by benchmark, not fashion. A same-day field sweep widens the lens past the engines the stack already catalogues, on measured popularity rather than completeness: the in-process ANN library class (FAISS, §3.7), the server specialists (Milvus, Weaviate, §3.8–3.9) and the excluded tier (§3.10). Popularity shortlists; the port and the gates decide.

## 1. The contract every candidate must fit

The port is deliberately narrow — `upsert`, `remove`, `search(q, k, scope)` (design.md §4.2) — with three consequences:

1. **`Scope` is mandatory pushdown.** Project/room constraints ride *inside* the query, and the property test "recall never returns out-of-scope memories" (AGENT.md) runs against every adapter. Post-filtering inside an adapter is a spec violation, not an optimization. In the distributed profile this graduates from property test to security boundary: the remote zone enforces project allowlists, and out-of-scope vectors must be excluded before scores are computed.
2. **Rank fusion is ours, not the engine's.** RRF over `LexicalIndex` + `VectorIndex` is `tantu_core` code (design.md §4.3). A candidate that bundles its own hybrid search is convenience, never architecture — and when benchmarking, the lexical side stays pinned (FTS5) so the vector backend is the only variable.
3. **The walk is ours.** Routing (centroid dot products), positional bias, strand spreading and rerank never touch the vector engine. Routing runs on local caches in every profile — the vector tier only ever sees room-scoped queries, never whole-store top-k.

Two properties decide the ladder:

- **Write atomicity with the SQL spine.** The Scribe commits memory row + embedding + FTS doc + strand links in one short transaction (design.md §5.1). Every non-SQLite candidate breaks this in the embedded profile; that is the price each asks.
- **Scope-pushdown fidelity.** How honestly the engine enforces `Scope` inside its query, not after it.

One external data point frames what we are *not* choosing an engine for: the MemPalace audit (research-scan.md §1) showed its palace hierarchy reduces to metadata filtering in ChromaDB, and that flat scoping alone did not beat the baseline. Room scoping is necessary plumbing for the walk, not the product — the engine must serve it cheaply and honestly, but "has metadata filters" is table stakes, not a differentiator.

## 2. At a glance

| Engine | Form | Vector search | Lexical story | Atomicity with the SQL spine | Profile slot | Verdict |
|---|---|---|---|---|---|---|
| Exact scan | SQL over stored floats | brute force, zero deps | FTS5, same tx | yes — one file | embedded fallback | permanent safe mode |
| sqlite-vec 0.1.9 | C extension in SQLite | brute force; ANN/quantization in 0.1.10 alphas | FTS5, same tx | yes — one file | embedded default | default; Phase 0 confirms |
| FAISS / hnswlib / usearch | in-process ANN *libraries* | brute force + the full ANN zoo (FAISS); HNSW (hnswlib, usearch) | none — vector-only libraries | no — index files beside the DB | embedded step | ANN without columnar; Scope pushdown manual (§3.7) |
| LanceDB 0.39.0 | embedded columnar (Lance format) | IVF-PQ / DiskANN-style | built-in Tantivy FTS + RRF | no — second store | embedded upgrade | when the store outgrows SQLite |
| ChromaDB 1.5.9 | app DB, embedded or server | HNSW (Rust core) | `$contains`/`$regex` document *filters*, not ranked FTS | no | — | rejected (§3.4) |
| pgvector (extension v0.8.7) | Postgres column | HNSW / IVFFlat + iterative scans | PG full-text, same DB | yes — one DB (distributed) | profile 3 one-DB | default for the distributed tier |
| Qdrant (server 1.19.x) | vector DB cluster | filterable HNSW, quantization, sharding | none — vector only, by design | no — two stores | profile 3 specialist | when the vector tier measurably bottlenecks |
| Milvus (server 3.x) | distributed vector platform (Go/C++) | HNSW / DiskANN-class / GPU + scalar filters | BM25 since 2.5 (sparse-vector path) | no — own storage layer | profile 3 alternative | ops-heaviest; Qdrant's benchmark class (§3.8) |
| Weaviate (server 1.39.x) | server vector DB, single Go binary | HNSW + BM25 hybrid, RRF built in | BM25 built-in | no — own storage | profile 3 alternative | ops-light specialist; does more than the port needs (§3.9) |

## 3. Engine notes

Status pins in each entry: pip package + upstream repo, verified 2026-10-04.

### 3.1 Exact scan — the permanent fallback

Vector search as a SQL scan over stored embeddings (cosine in Python or a custom SQL function). Zero dependencies, exact recall, one file, one transaction. Sufficient at personal scale — and the safe failure mode for every other candidate: if any adapter misbehaves, the store still answers truthfully. Kept permanently tested (stack.md §1). Its ceiling is the reason the rest of this memo exists.

### 3.2 sqlite-vec — the embedded default (Phase 0 confirms)

`vec0` virtual tables via a single pip-installed C extension; int8 and float32 vectors; KNN and range queries; `Scope` pushdown via `WHERE` on vec0 metadata columns. Stable 0.1.9 is brute force — exact, no recall loss, and room-scoped scans make the effective scan size a room subset, not the store.

- **Status:** pip 0.1.9; upstream asg017/sqlite-vec, v0.1.9 released 2026-03-31, last push 2026-05-18, 8.2k stars, Apache-2.0. One-maintainer project, conservative cadence — alive but slow-moving; the ANN/quantization track rides the 0.1.10 alphas (0.1.10a4 per stack.md's 2026-10-03 scan; not on PyPI as stable). The hedge is architectural, not the project's velocity: the exact-scan fallback stays forever.
- **Why default:** the only candidate that keeps the Scribe's write atomicity (embedding, FTS, strands, one transaction, one file); trivial packaging satisfies the offline invariant; expected sufficient at personal scale — a Phase 0 measurement, not an assumption.
- **Caveats:** brute force only in stable; single-maintainer bus factor (the kuzu/cozo lesson says embedded-database projects die — ports survive them, and the fallback is the survival plan).

### 3.3 LanceDB — the embedded upgrade

Embedded columnar store on the Lance format (Rust core): disk-resident past RAM, IVF-PQ / DiskANN-style ANN, built-in Tantivy full-text with RRF fusion (convenient; ours stays authoritative), native versioning.

- **Status:** pip 0.39.0; upstream lancedb/lancedb pushed 2026-10-03, v0.39.0 released 2026-09-17, 11.6k stars, Apache-2.0. VC-backed, very active.
- **Why the upgrade:** zero infrastructure while lifting the RAM and brute-force ceilings — the natural step when the store outgrows SQLite (stack.md §7 ladder step 1).
- **Caveats:** a second store — the Scribe's write spans two systems and the split must be engineered (idempotent writes, repair tooling); every walk pays a store round-trip the in-file index does not; pyarrow-class dependency weight in a "one install" CLI — same packaging-exception class as the ONNX runtime, test per-platform early (PLAN.md risk table).

### 3.4 ChromaDB — rejected for both embedded and distributed slots

Application store: collections of (document, embedding, metadata), embedding generation as a first-class API, embedded or client-server. 1.x line runs the Rust core rewrite.

- **Status:** pip 1.5.9; upstream chroma-core/chroma pushed 2026-10-04, 29.4k stars, Apache-2.0. Healthy, very active, popular — the rejection is about shape, not health.
- **Rejection rationale:**
  1. **Wrong shape.** It wants to be the whole store (owns the embedding pipeline, collection-centric data model). Our architecture wants a narrow battery slot behind a 3-method port with SQL as the spine.
  2. **No ranked lexical index.** Its document-content operators are `$contains` / `$regex` — case-sensitive substring and pattern *filters*, not BM25-style ranking (verified 2026-10-04 from the current docs in chroma-core/chroma main). There is nothing to pair with vector hits in RRF; `where_document` filters a query, it does not contribute scores.
  3. **Offline-invariant conflict.** Default embedding functions fetch models on first use; invariant 3 has to be fought for, not free.
  4. **Heaviest dependency tree** of the embedded candidates.
  5. **The audit data point.** The flagship user of exactly this pattern (MemPalace) was shown to be metadata filtering in ChromaDB — the flat-scoping baseline we must beat, not adopt (research-scan.md §1).

### 3.5 pgvector — the distributed one-DB default

A Postgres column type + index operators. Postgres + pgvector + Apache AGE = relational + vector + graph in one database: the only distributed candidate that **restores Scribe write atomicity** (memory row, embedding, strands — one transaction). `Scope` pushdown is SQL `WHERE` in the query plan, airtight for the out-of-scope property test and for remote-zone allowlists.

- **Status:** pip helper `pgvector` 0.5.0; extension at v0.8.7 (tags, 2026-10-04); upstream pgvector/pgvector pushed 2026-10-01, 23.2k stars, PostgreSQL licence. Active, mature.
- **Caveats:** filtered HNSW under highly selective filters is pgvector's known sore spot — and room-scoped queries are exactly that shape; iterative index scans (extension 0.8.x) exist precisely for this, so **pin the extension version at adoption** (the feature matrix varies by it; the pip helper lags the extension). Honest framing: pgvector itself is not distributed — HA comes from standard PG replication tooling; horizontal sharding would need Citus. HA via Postgres, not vector-native scale.

### 3.6 Qdrant — the distributed specialist

Dedicated vector database: filterable HNSW (payload-indexed filters are its core competency), scalar/binary/product quantization, mmap on-disk, native sharding with replication factor, Raft-managed cluster metadata. The only candidate with horizontal vector scale built in.

- **Status:** pip qdrant-client 1.19.1; server v1.19.1 released 2026-09-04; upstream qdrant/qdrant pushed 2026-10-03, 34.9k stars, Apache-2.0. Very active.
- **Caveats:** vector-only — strands, rooms, trajectories stay in Postgres, so writes span two stores (idempotency keys make retries safe per design.md §5.3, but payload drift needs reconciliation tooling, and `Scope` pushdown rides payload filters that must be kept in sync). Lexical ranking is absent by design; the `LexicalIndex` port is served by PG FTS / tantivy in that profile regardless (profile matrix, design.md §5.4).

### 3.7 In-process ANN libraries — FAISS, hnswlib, usearch

Libraries, not stores: vectors in, indices out, no metadata, no transactions; persistence is an index file beside the DB. FAISS is the most popular vector package on PyPI (12.2M downloads/30d, 41.0k★) and the most complete ANN library — brute force, IVF, HNSW, DiskANN-class, GPU. hnswlib is the reference HNSW implementation — the engine inside several server stores. usearch is the single-file challenger already catalogued as a swap-in (stack.md).

- **Status:** faiss-cpu 1.15.1 (upstream v1.15.1, 2026-09-16, pushed 2026-10-03, MIT); hnswlib pip 0.8.0, upstream v0.9.0 (2026-03-28, pushed 2026-09-15 — pip lags GitHub); usearch 2.26.3 (pushed 2026-10-02, Apache-2.0). Downloads/30d: faiss-cpu 12.2M, usearch 630k, hnswlib 619k.
- **Where they fit:** ladder step 1 (stack.md §7) — when brute force is too slow but a columnar store is unwanted. `Scope` pushdown is manual: build an ID selector from the SQL spine and exclude before scoring — honest, but the discipline is all ours. FAISS's wheel is pyarrow-class weight; hnswlib/usearch are lighter.
- **Verdict:** one benchmark class (gate 3). If the class ever matters, popularity says FAISS; the port makes any of them an adapter.

### 3.8 Milvus — the most-starred server specialist

The most-starred purpose-built vector DB on GitHub (46.3k★, ahead of Qdrant's 34.9k★) and Zilliz's open-source core. A full distributed platform: standalone mode is one container; distributed mode is a system of systems — etcd for metadata, object storage for segments, a message queue for the log. An index zoo beyond Qdrant's (HNSW, DiskANN-class, GPU), scalar filtering, and BM25 full-text since 2.5 via the sparse-vector path.

- **Status:** server v3.0.2 (2026-09-20), pushed 2026-10-03, pip pymilvus 3.0.2 (3.7M downloads/30d), Apache-2.0. Very active.
- **Caveats:** heaviest ops of every candidate here — the distributed dependency set is exactly the infrastructure design.md prefers to rent or avoid ("own consensus is a last resort"); at personal-to-team scale its platform features (multi-tenancy, RBAC, CDC) are unused weight.
- **Verdict:** profile-3 alternative in Qdrant's benchmark class (gate 4) — chosen only if its measured filtered recall/latency beats the others *and* the ops appetite exists.

### 3.9 Weaviate — the ops-light hybrid specialist

A server vector DB in a single Go binary: HNSW + built-in BM25 with RRF — the philosophy closest to our retrieval shape. Sharding and replicas in the core; the module ecosystem (vectorizers, rerankers) is why RAG stacks like it.

- **Status:** server v1.39.8 (2026-10-01), pushed 2026-10-02, pip weaviate-client 4.23.1 (10.0M downloads/30d — third-highest of the dedicated vector clients, behind faiss-cpu and qdrant-client). Core BSD-3-Clause; some modules ship under the source-available Weaviate License (verified from the repo LICENSE, 2026-10-04). Very active.
- **Caveats:** built-in hybrid is convenience — fusion stays ours (§1); vectorizer modules want models/APIs at collection-config time (invariant-3 friction unless disabled); smaller community than Qdrant/Milvus (16.9k★).
- **Verdict:** profile-3 alternative in the same gate — the natural pick if same-server BM25 ever matters more than Qdrant's vector-only focus.

### 3.10 Considered and excluded — popularity is not candidacy

| Engine | Measured popularity (2026-10-04) | Why excluded |
|---|---|---|
| Pinecone | pip pinecone-client 1.0M/30d; no OSS server | managed SaaS, closed source: no embedded mode, no self-host; data egress violates the local-first default and the product's open-source identity. Not a candidate at any profile |
| Redis / Valkey | 76.6k★; pip redis 199M/30d (the platform, not the vector feature) | RediSearch KNN is real, but in-memory-first economics for a disk-priced problem; licence is now RSALv2 / SSPLv1 / AGPLv3 (pre-7.2 was BSD — the Valkey fork exists for a reason) |
| Elasticsearch / OpenSearch | 78.2k★ / 13.8k★; pip 34M / 39M | real filtered kNN, but JVM platform weight; a profile-3 fit only where an org already operates one |
| Vespa | 7.1k★; pip 166/30d | extreme-scale application engine (Yahoo lineage); heaviest ops of all; an engine for a different product |
| ObjectBox | 193★; pip ~1k/30d | embedded vector search aimed at mobile/IoT; negligible Python story — watch only |
| DuckDB VSS | 268★; no releases | experimental by declaration; the conceptual sibling of sqlite-vec (an extension in an embedded DB). Watch item; if it matures it enters gate 2's class |
| pgvectorscale / pgvecto.rs | 3.1k★, active (0.9.1, 2026-09-04) / 2.2k★, dormant (no push since 2025-02) | Postgres sibling extensions; pgvector stays the pin (§9), siblings re-evaluated at profile-3 time |
| Annoy (and the library shelf behind FAISS) | Annoy: 14.3k★, 918k/30d, no release since 2023 | the zombie-popularity pattern the kuzu/cozo lesson warns about — downloads without maintenance; the rest of the shelf (nmslib, ScaNN) offers nothing FAISS and hnswlib don't already cover |

## 4. Embedded profiles (1–2): default and upgrade

### 4.1 Why sqlite-vec is the default

In the embedded profile the decisive property is atomicity with the SQL spine, and only exact scan and sqlite-vec have it. sqlite-vec adds metadata pushdown and a maintained `vec0` table over the same file at negligible packaging cost. Brute force is a feature here: exact recall, no index build, no tuning — and room-scoped search keeps the scan small. Phase 0 confirms sufficiency; it does not re-litigate the shape.

### 4.2 When LanceDB earns the slot

Measured triggers, not vibes (define thresholds before the first run):

- per-room scan latency fails the recall-step budget at realistic room sizes (Phase 0), or
- the store outgrows RAM / acceptable scan cost, or
- sqlite-vec's 0.1.10 ANN track stays unstable while ANN is demonstrably needed.

Then LanceDB — and the benchmark must include the second-store tax: split-write cost on the Scribe path and round-trip latency per walk step, against the in-file baseline. The in-process ANN libraries (§3.7) are the lighter alternatives in the same slot — FAISS, hnswlib, usearch, same second-store caveat class — if ANN is the only need; benchmark the class against LanceDB if the slot ever opens.

### 4.3 ChromaDB

Rejected (§3.4). It would either wrap awkwardly behind the port or tempt us to invert the architecture around it.

## 5. Distributed profile (3): one database or one specialist

The same ports, server-tier adapters (design.md §5.3); routing stays on API-node centroid caches invalidated via the bus, so the vector tier never sees whole-store top-k. Two candidate shapes:

- **One DB (Postgres + pgvector + AGE)** — the low-operations tier and the stated default: atomic Scribe writes return, scope pushdown is plain SQL, HA is boring in the good way (streaming replication, standard backups). Qdrant and Neo4j remain per-port alternatives, "chosen by benchmark, not fashion" (design.md §5.3).
- **Qdrant cluster** — when the vector tier is the measured bottleneck: concurrent recall load or room-scoped filtered recall/latency that pgvector's iterative scans cannot hold. Price: two-store writes (idempotent ingest + reconciliation tooling), payload-sync discipline for `Scope`, a second operational species.
- **Milvus / Weaviate** — the same class as Qdrant, on the same gate (§3.8–3.9): Milvus trades the heaviest ops in the field (etcd + object storage + message queue in distributed mode) for the biggest index zoo; Weaviate trades a smaller community for built-in BM25 hybrid in a single binary. Neither displaces the one-DB default.

The deciding benchmark is **room-scoped filtered queries** — recall and p50/p95 under concurrency — not raw ANN throughput over millions of unfiltered vectors. Filtered search is our dominant query shape (§1); it is also exactly where the candidates differ most (filterable HNSW vs iterative scans over SQL filters).

## 6. What flips between profiles

| Property | Embedded weight | Distributed weight |
|---|---|---|
| Atomicity with the SQL spine | decisive | gone for everyone — writes are cross-node by construction; pgvector restores it, uniquely |
| Filtered-ANN quality | minor — brute force is exact | decisive |
| Scope pushdown | property test | security boundary (remote zone) |
| Cost of a second store | Scribe split + round-trip tax | already paying cross-store prices; idempotency is the currency |
| Ops burden | packaging weight | cluster tooling |

Hence the ladder order (stack.md §7): sqlite-vec → LanceDB → pgvector/Qdrant, each step only when the previous measurably fails.

## 7. Phase 0/1 decision gates

1. **Pin the lexical side.** FTS5 for every candidate, in every profile; the vector backend is the only variable (same discipline as the MemDelta controls, PLAN.md).
2. **Embedded gate.** Exact scan vs sqlite-vec at realistic room sizes; thresholds for the recall-step budget are set *before* the first run (tunables are guesses until calibrated — AGENT.md).
3. **Second-store gate.** LanceDB (and the library class — FAISS/hnswlib/usearch — if in contention) measured on split-write cost and per-walk round-trip, not just search latency.
4. **Distributed gate** (when profile 3 is built). pgvector (iterative scans, pinned extension) vs the server specialists — Qdrant, Milvus, Weaviate — on room-scoped filtered queries: recall, p50/p95, tail under concurrency. Per-adapter concurrency test and the out-of-scope property test are part of each adapter's definition of done (stack.md §6b).
5. **No engine lands on claims.** Every number in this repo comes from a reproducible eval run (AGENT.md); anything this memo asserts as "expected" is a hypothesis until then.

## 8. Status pins and popularity (verified 2026-10-04)

Sorted by PyPI downloads, last 30 days — popularity is a shortlisting signal, never a verdict (§1):

| Engine | pip package | Upstream | Last push | Licence | PyPI 30d |
|---|---|---|---|---|---|
| pgvector | pgvector 0.5.0 (helper); extension v0.8.7 | pgvector/pgvector, 23.2k★ | 2026-10-01 | PostgreSQL | 30.9M |
| FAISS | faiss-cpu 1.15.1 | facebookresearch/faiss, 41.0k★ | 2026-10-03 | MIT | 12.2M |
| Qdrant | qdrant-client 1.19.1; server v1.19.1 | qdrant/qdrant, 34.9k★ | 2026-10-03 | Apache-2.0 | 11.9M |
| Weaviate | weaviate-client 4.23.1; server v1.39.8 | weaviate/weaviate, 16.9k★ | 2026-10-02 | BSD-3 (core; modules source-available) | 10.0M |
| LanceDB | lancedb 0.39.0 | lancedb/lancedb, 11.6k★ | 2026-10-03 | Apache-2.0 | 7.7M |
| ChromaDB | chromadb 1.5.9 | chroma-core/chroma, 29.4k★ | 2026-10-04 | Apache-2.0 | 6.5M |
| sqlite-vec | sqlite-vec 0.1.9 (0.1.10a4 alpha) | asg017/sqlite-vec, 8.2k★ | 2026-05-18 | Apache-2.0 | 5.4M |
| Milvus | pymilvus 3.0.2; server v3.0.2 | milvus-io/milvus, 46.3k★ | 2026-10-03 | Apache-2.0 | 3.7M |
| usearch | usearch 2.26.3 | unum-cloud/usearch, 4.3k★ | 2026-10-02 | Apache-2.0 | 630k |
| hnswlib | hnswlib 0.8.0 (GitHub v0.9.0) | nmslib/hnswlib, 5.3k★ | 2026-09-15 | Apache-2.0 | 619k |

Caveats on the popularity column: pip volume measures the Python client, not deployments — server installs (pgvector, Qdrant, Milvus, Weaviate) are invisible to PyPI, the pgvector helper's 30.9M says the Postgres-vector path is wired into many stacks rather than how many exist, and faiss-cpu volume is research-and-everything, not database usage. The read: the embedded default (sqlite-vec, mid-table) is chosen for port fit (§4.1), not fame — and the popularity leaders all sit where the memo already places them: FAISS in the library class, Qdrant/Milvus/Weaviate in the specialist gate.

Point-in-time snapshot — re-verify version, maintenance status, licence and platform support before adoption (stack.md §8).

## 9. Open points

- **pgvector extension pin:** feature matrix (iterative scans, halfvec, index options) varies by extension version; the pip helper lags. Decide the pinned extension version when profile 3 is built — and put the siblings (pgvectorscale, active; pgvecto.rs, dormant) in the same decision, not the default.
- **Centroid-cache invalidation protocol:** bus event with a room epoch, not bare invalidation — read-after-write across API nodes depends on it (design.md §5.3 keeps caches warm; the epoch semantics are undesigned).
- **Two-store reconciliation tooling:** required if Qdrant (or LanceDB) is ever chosen — idempotent writes make retries safe, not drift-proof.
- **sqlite-vec 0.1.10 watch:** adopt ANN only when it ships stable *and* passes the same gates; until then the exact-scan fallback is the story.