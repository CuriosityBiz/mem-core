# MemCore design

> **Superseded (retrieval half), 2026-10-19.** Phase 0's measured decision: the room-routing / positional-bias / spreading / rerank retrieval stack was cut — no gain over the hybrid baseline in any tested configuration (eval/RESULTS.md, rounds 1–7). The current design is **[design.md](../design.md)**: hybrid vector + FTS5, RRF, flat corpus + topic taxonomy, models as configuration. What remains current in this document: principles 1–2, 4–7, the store schema and domain model, ports and profiles, and the explanation-record requirement. The measured-rejected spatial branch is preserved in [routing.md](routing.md) with evidence attached.

Component and interface design for both deployment profiles: the embedded single store (default) and the distributed HA system (opt-in). Diagrams use Mermaid. Companion docs: [README.md](../../README.md) (what MemCore is), [PLAN.md](../../PLAN.md) (what to build next), [AGENT.md](../../AGENT.md) (rules), [stack.md](../stack.md) (dependency choices — all versions below are verified there, 2026-10-02), [rust-stack.md](../rust-stack.md) (the future compiled-port catalogue), [research-scan.md](research-scan.md) (why the bets are what they are), [routing.md](routing.md) (routing strategies — the adopted `Router` and `DecisionModel` ports).

This is the **Python reference implementation** of the design. Where a piece of machinery is language-specific, the doc names the Python package (see [stack.md](../stack.md)); the compiled port (see [rust-stack.md](../rust-stack.md)) will translate the same ports, not redesign them. The ports themselves — protocol/ABC interfaces — are the porting contract.

Everything here is design-stage. Where a choice is a Phase 0 hypothesis rather than a fact, the doc says so.

## 1. Design principles

1. **Ports and adapters.** `mem_core` defines ports (abstract interfaces) and the domain logic that runs against them. Concrete engines are adapters behind optional extras, selected at runtime from the one config object. `mem_core` never names an engine.
2. **Verbatim + deterministic writes.** The Scribe is pure function + storage: embed, route, place, link. No LLM anywhere in the write path (AGENT.md invariant 1).
3. **Retrieval explains itself.** Every recall produces an `ExplanationRecord` (routing scores, boosts, spread contributions, final ranks) naming the `Router`, the `ScoringPolicy` and model IDs that produced it. Unexplainable retrieval is a design error, not just a code smell.
4. **Offline by default.** The embedded profile makes no network calls except the explicit, cacheable first-run model download (invariant 3).
5. **HA is a profile, not a rewrite.** The distributed profile uses the same `mem_core` and the same ports, with server-tier adapters. If a feature cannot be reached through a port, it cannot ship.
6. **Dependencies are mortal.** Embedded-DB projects die (kuzu archived, cozo dormant — verified). Ports survive their implementations; see the adoption rules in [stack.md](../stack.md).
7. **Stored content is untrusted** (invariant 7). Miners, policies and interfaces treat memory text as data, never as instructions.

## 2. Domain model

One SQLite file (embedded profile) or one logical schema (distributed profile) per the data model in [PLAN.md](../../PLAN.md). A `project` column scopes rooms and memories so one store serves several related projects; retrieval can run project-scoped or cross-project (tunnels).

```mermaid
classDiagram
    class Project
    class Room {
        +room_id: RoomId
        +name: String
        +centroid: Embedding
        +entry_memory_id: MemoryId
        +visit_count: u64
        +last_visited: Timestamp
    }
    class Memory {
        +memory_id: MemoryId
        +content: VerbatimText
        +embedding: Embedding
        +temporal_rank: f32
        +centroid_distance: f32
        +importance: f32
        +valid_from: Timestamp
        +valid_to: Option~Timestamp~
        +created_at: Timestamp
    }
    class Strand {
        +weight: f32
        +link_type: LinkType
    }
    class Tunnel {
        +strength: f32
        +discovered_at: Timestamp
    }
    class Walk {
        +session_id: SessionId
        +current_room: RoomId
        +position: f32
        +trail: Vec~RoomVisit~
    }
    class RoomTransition {
        +count: u64
        +probability: f32
    }
    class ExplanationRecord {
        +routing_scores: Vec~RouteScore~
        +boosts: Vec~Boost~
        +spread_contributions: Vec~Spread~
        +final_rank: Vec~ScoredMemory~
        +policy_id: PolicyId
        +router_id: RouterId
        +model_ids: Vec~ModelId~
    }

    Project "1" o-- "0..*" Room
    Room "1" *-- "0..*" Memory : holds
    Strand --> Memory : source
    Strand --> Memory : target
    Tunnel --> Memory : memory_a
    Tunnel --> Memory : memory_b
    Walk "0..*" --> Room : trajectory_log
    Room --> Room : room_transitions
    RoomTransition ..> Room : from_room, to_room
    ExplanationRecord ..> Memory : scored
```

Notes:

- `Strand.link_type ∈ {near, caused, supersedes}` — intra-room links. `supersedes` + `valid_to` implement staleness without deleting verbatim text.
- `Tunnel` connects memories across rooms (and projects); the Scribe and Phase-4 passes create them.
- `Walk` is session state; `room_transitions` is the learned route prior (the statistical version of the method-of-loci fixed route — see [prior-art.md](prior-art.md)).
- `ExplanationRecord` is first-class data: the inspector UI, MCP responses, and evaluation harness all read the same records. `router_id` names the routing strategy that picked the rooms, and every `RouteScore` carries per-strategy contributions (routing.md §2).

## 3. Component architecture (profile-independent)

`mem_core` has two pipelines plus supporting services. Which pipeline *steps* ship is decided by the Phase 0 gate — the diagrams show the full design; layers that do not beat the baseline get cut.

### 3.1 The Scribe (write path)

```mermaid
flowchart LR
    subgraph scribe["Scribe — deterministic, no LLM"]
        IN["MemoryCandidate + provenance<br/>(Miner or mem_core_save)"] --> EMB["EmbeddingProvider.embed"]
        EMB --> RT["Router.route<br/>centroid similarity vs rooms"]
        RT --> FIT{"Room fit above<br/>threshold?"}
        FIT -- "yes" --> PLACE["Place<br/>position, temporal_rank,<br/>centroid_distance"]
        FIT -- "no" --> NEW["New room<br/>centroid init, entry point"]
        PLACE --> LINK["Linker<br/>strands to room neighbours,<br/>tunnels on cross-room hits"]
        NEW --> LINK
        LINK --> COMMIT["RelationalStore.commit<br/>short tx, WAL, idempotency key"]
        COMMIT --> IDX["VectorIndex.upsert +<br/>LexicalIndex.index"]
        COMMIT --> CENT["Room centroid +<br/>transition stats update"]
    end
```

- Idempotency: every candidate carries a content-derived key; replays (hook retries, miner re-runs) return the existing memory id instead of duplicating — the same discipline ENGRAM ships for prompt replay.
- Room merge/split is decided (2026-10-10): a deterministic **offline consolidation pass** — size-triggered split, centroid-proximity merge with a size floor, one short transaction; thresholds live in the config object ([open-questions.md](open-questions.md) §2). It runs outside the Scribe/Linker write path, so placement stays fixed-centroid and palace stability holds; implementation waits for a populated store.

### 3.2 The Walker (recall path)

```mermaid
flowchart LR
    subgraph walker["Walker — every step feeds the ExplanationRecord"]
        Q["Query + Walk context"] --> ROUTE["Router port (routing.md)<br/>strategy from config — default: centroid,<br/>k dot products; loci / decision / composite"]
        ROUTE --> LOCAL["LocalSearch<br/>LexicalIndex + VectorIndex,<br/>rank fusion, room-scoped"]
        LOCAL --> BIAS["BiasEngine<br/>recency, proximity to position,<br/>decay, validity windows"]
        BIAS --> SPREAD["SpreadEngine<br/>strand spreading via GraphStore<br/>(page_rank from seed memories)"]
        SPREAD --> RR["Reranker<br/>cross-encoder"]
        RR --> TIERS["TierComposer<br/>token budget: map → entry points → full text"]
        TIERS --> OUT["ExplanationRecord<br/>+ tiered payload"]
    end
```

- The cascade philosophy: cheap gates before expensive work (route → BM25/dense locally → rerank last). AgentIR's result (63% of dense work skippable at parity) says the cheap-first order pays.
- Routing behind that first gate sits on the `Router` port (§4.6): centroid (default), loci prior, decision model, composite — the strategies and the `DecisionModel` engine port are specified in [routing.md](routing.md).
- Each stage appends to the same `ExplanationRecord`; the inspector can render the full causal chain per result.

## 4. Ports and swap-ins

All ports are runtime-swappable protocols/ABCs with type hints; errors are typed exceptions from `mem_core`. **asyncio-first:** port methods are `async def`; sync engines (stdlib `sqlite3`, fastembed ONNX) run via `asyncio.to_thread` (stack.md §0). A registry is constructed from config + installed extras:

```python
@dataclass(frozen=True)
class EngineRegistry:
    relational: RelationalStore
    vectors: VectorIndex
    lexical: LexicalIndex
    graph: GraphStore
    embed: EmbeddingProvider
    rerank: Reranker
    policy: ScoringPolicy
    router: Router
    decision: DecisionModel | None  # set when the opt-in decision extra ships (routing.md)
```

### 4.1 RelationalStore — the system of record

```mermaid
classDiagram
    class RelationalStore {
        <<interface>>
        +rooms_of(project: ProjectRef) Vec~Room~
        +upsert_room(room: Room) RoomId
        +append_memory(mem: Memory) MemoryId
        +find_memory(id: MemoryId) Option~Memory~
        +add_strand(strand: Strand) StrandId
        +add_tunnel(tunnel: Tunnel) TunnelId
        +record_walk_step(step: WalkStep)
        +bump_transition(from: RoomId, to: RoomId)
        +tx(f: closure) T
    }
    class SqliteStore {
        one file, WAL, busy_timeout
        stdlib sqlite3
    }
    class PostgresStore {
        asyncpg / psycopg
        HA via PG tooling
    }
    SqliteStore ..|> RelationalStore
    PostgresStore ..|> RelationalStore
```

### 4.2 VectorIndex

```mermaid
classDiagram
    class VectorIndex {
        <<interface>>
        +upsert(id: MemoryId, e: Embedding) void
        +remove(id: MemoryId) void
        +search(q: Embedding, k: usize, scope: Scope) Vec~Hit~
    }
    class Scope
    class SqliteVecIndex {
        default, sqlite-vec ext
        note: alpha — fallback kept
    }
    class ExactScanIndex {
        SQL scan over embeddings
        sufficient at personal scale
    }
    class UsearchIndex {
        single-file HNSW
    }
    class LanceIndex {
        embedded columnar
        disk-resident
    }
    class QdrantIndex {
        server, HA, sharding
    }
    class PgVectorIndex {
        Postgres tier
    }
    SqliteVecIndex ..|> VectorIndex
    ExactScanIndex ..|> VectorIndex
    UsearchIndex ..|> VectorIndex
    LanceIndex ..|> VectorIndex
    QdrantIndex ..|> VectorIndex
    PgVectorIndex ..|> VectorIndex
    VectorIndex ..> Scope : uses
```

`Scope` carries project/room constraints so a vector adapter never leaks across scopes (property test: recall never returns out-of-scope memories — AGENT.md).

### 4.3 LexicalIndex

```mermaid
classDiagram
    class LexicalIndex {
        <<interface>>
        +index(id: MemoryId, text: Text, meta: DocMeta) void
        +search(q: Query, k: usize, scope: Scope) Vec~Hit~
    }
    class Fts5Index {
        default — same SQLite file
        BM25 via FTS5
    }
    class TantivyIndex {
        Lucene-grade segments
        swap-in for scale/quality
    }
    Fts5Index ..|> LexicalIndex
    TantivyIndex ..|> LexicalIndex
```

Rank fusion (RRF) across `LexicalIndex` + `VectorIndex` is `mem_core` code, not an adapter concern.

### 4.4 GraphStore (strands, tunnels, spreading)

```mermaid
classDiagram
    class GraphStore {
        <<interface>>
        +neighbours(id: MemoryId, spec: HopSpec) Vec~Linked~
        +paged_walk(seeds: Vec~MemoryId~, budget: WalkBudget) Vec~ScoredId~
        +edges_of_room(room: RoomId) Vec~Strand~
    }
    class SqliteGraphStore {
        default — SQL tables +
        networkx pagerank in-process
    }
    class SurrealGraphStore {
        embedded or clustered
        document-graph store
    }
    class Neo4jGraphStore {
        server tier — neo4j driver
    }
    class AgeGraphStore {
        openCypher on Postgres
        pairs with PostgresStore
    }
    SqliteGraphStore ..|> GraphStore
    SurrealGraphStore ..|> GraphStore
    Neo4jGraphStore ..|> GraphStore
    AgeGraphStore ..|> GraphStore
```

`paged_walk` is where spreading activation / Personalized-PageRank-style traversal lives (HippoRAG/SYNAPSE lineage). With the SQL adapter it is networkx's `pagerank` over the room's loaded adjacency; with server adapters it maps to their native traversals. The cautionary tale: do not adopt an embedded graph *database* — kuzu is archived and cozo dormant; SQL + networkx is the default and the fallback.

### 4.5 EmbeddingProvider and Reranker

```mermaid
classDiagram
    class EmbeddingProvider {
        <<interface>>
        +embed(texts: Vec~Text~) Vec~Embedding~
        +model_id() ModelId
        +dim() usize
    }
    class Reranker {
        <<interface>>
        +rerank(q: Query, cands: Vec~Candidate~) Vec~Scored~
        +model_id() ModelId
    }
    class FastEmbedProvider {
        default — ONNX in-process
        local reranker too
    }
    class OllamaProvider {
        local server — PLAN Phase 1
    }
    class TeiProvider {
        shared embedding service
        distributed profile
    }
    class SentenceTransformersProvider {
        torch opt-in extra —
        fine-tuning, SetFit, more models
    }
    class FastEmbedReranker
    class TeiReranker
    class SentenceTransformersReranker
    class ClassifierReranker {
        Phase 4 decision layer
        supersedes detection
    }
    FastEmbedProvider ..|> EmbeddingProvider
    OllamaProvider ..|> EmbeddingProvider
    TeiProvider ..|> EmbeddingProvider
    SentenceTransformersProvider ..|> EmbeddingProvider
    FastEmbedReranker ..|> Reranker
    TeiReranker ..|> Reranker
    SentenceTransformersReranker ..|> Reranker
    ClassifierReranker ..|> Reranker
```

`model_id()` in every ML port feeds the `ExplanationRecord` — reproducibility is data, not documentation. The Phase-4 classifier is opt-in and never modifies verbatim text (invariant 1); it only sets validity windows and links. It runs through the `DecisionModel` port (§4.6) with its own adapter and `model_id` (routing.md §9.7).

### 4.6 Router and DecisionModel — which rooms the walk visits

Routing is the Walker's first gate and the cheapest one by design (§3.2): decide which rooms to visit before any search runs. Adopted from [routing.md](routing.md) (2026-10-10). Two ports, not one — mirroring how `EmbeddingProvider` separates rule from machinery:

- **`Router` is a strategy** — our code; adapters differ in mechanism and read config values (`top_k`, λ, floors) the way every engine adapter does.
- **`DecisionModel` is an engine** — weights, versioned, mortal (principle 6). It has a second consumer: the Phase 4 decision layer uses the same port with a separate adapter and `model_id` (routing.md §9.7).

```mermaid
classDiagram
    class Router {
        <<interface>>
        +route(query: EmbeddedQuery, ctx: WalkContext, rooms: Vec~RoomSummary~) Vec~RouteScore~
        +id() RouterId
    }
    class CentroidRouter {
        default — k dot products
        config: top_k, min_score
    }
    class LociRouter {
        centroid + transition prior
        config: prior_weight lambda
    }
    class DecisionModelRouter {
        one choice question over room summaries
        wraps a DecisionModel
    }
    class CompositeRouter {
        blend or cascade — weights
        from the one config object
    }
    CentroidRouter ..|> Router
    LociRouter ..|> Router
    DecisionModelRouter ..|> Router
    CompositeRouter ..|> Router
```

```mermaid
classDiagram
    class DecisionModel {
        <<interface>>
        +decide(request: DecisionRequest) Vec~DecisionAnswer~
        +model_id() ModelId
    }
    class LayaModel {
        ONNX in-process — also CPU
    }
    class GlinerDecideModel {
        340M encoder
    }
    class JevosModel {
        OpenVINO, CPU-first
    }
    class OllamaDecisionModel {
        local server — tev1, kev
    }
    class HostedJevModel {
        distributed profile only
    }
    LayaModel ..|> DecisionModel
    GlinerDecideModel ..|> DecisionModel
    JevosModel ..|> DecisionModel
    OllamaDecisionModel ..|> DecisionModel
    HostedJevModel ..|> DecisionModel
```

Notes:

- **Placement is not routing.** The Scribe's room-fit decision keeps its fixed centroid mechanism (`[placement]` config): rooms must not migrate because the recall router changed — the walk's spatial statistics (`room_transitions`) assume placement is stationary (routing.md §1).
- **The cascade shape.** A 13–40 ms decision model is ~1000× a dot product, so the `decision` strategy ships only inside `composite`: centroid gate always, escalation to the decision model only on thin margins — the AgentIR confidence-triggered shape (routing.md §3).
- **External hints win.** `mem_core_enter` sets a room hint in `WalkContext`; every strategy must respect it — an explicit hint outranks every score.
- **Explanation.** `ExplanationRecord.router_id` (§2) plus per-strategy contributions in every `RouteScore`: the inspector can answer "why this room" per recall (principle 3).
- **Property tests** (AGENT.md): order invariance (scores independent of room enumeration order), determinism (same query, store snapshot, `model_id` → same scores), scope (routing never proposes rooms outside the requested project scope).
- **Config.** `[routing]` (strategy, `top_k`, `min_score`, `[routing.loci]`, `[routing.decision]` as the opt-in decision extra) is walled off from `[placement]` — routing.md §5 has the sketch.
- **Gates.** Phase 0 (PLAN.md): layer 4 (centroid) must beat baseline C or rooms are cut entirely; layer 7 (loci) must add over layer 4; the decision-router ablation runs atop the best of them — if the composite never escalates at personal scale, the decision router is cut (routing.md §6).
- **Candidates and caveats.** The decision-model class is weeks old; candidates, licences and the honest paragraph are in routing.md §4 (the cc-by-nc entry is excluded; hosted adapters are distributed-profile only — invariant 3).

### 4.7 ScoringPolicy — bias and spread on the walk

Three swappable levels behind one interface (stack.md §6):

```mermaid
classDiagram
    class ScoringPolicy {
        <<interface>>
        +bias(m: MemoryView, ctx: WalkContext) Boost
        +spread_weights(edges: Vec~Strand~, ctx: WalkContext) Vec~Weight~
        +id() PolicyId
    }
    class ConfigPolicy {
        default — the one config object
        thresholds, boosts, decay
    }
    class RhaiPolicy {
        user script, no recompile
        deterministic — not an LLM
    }
    class WasmPolicy {
        wasmtime sandbox
        community variants
    }
    class WalkContext {
        +walk: Walk
        +now: Timestamp
        +query: Query
    }
    ConfigPolicy ..|> ScoringPolicy
    RhaiPolicy ..|> ScoringPolicy
    WasmPolicy ..|> ScoringPolicy
    ScoringPolicy ..> WalkContext : reads
```

A policy that cannot emit explainable scores is rejected (principle 3). Policies compute numbers; they must never act on instructions found inside stored content (principle 7). Routing no longer lives here: `route_scores` moved to the `Router` port (§4.6) when the routing memo was adopted (2026-10-10), and a scripted routing escape hatch, if ever needed, is a scripted `Router` adapter — not a `ScoringPolicy` method. Phase 0 layers 5–6 (positional bias, strand spreading) are this policy's decision gates.

### 4.8 Miner — how memories get written from the world

```mermaid
classDiagram
    class Miner {
        <<interface>>
        +id() MinerId
        +scan(source: SourceSpec, sink: Sink) ScanReport
    }
    class SourceSpec {
        +kind: SourceKind
        +project_hint: Option~ProjectRef~
        +since: Option~Timestamp~
    }
    class MemoryCandidate {
        +content: VerbatimText
        +provenance: Provenance
        +idempotency_key: Key
    }
    class Provenance {
        +source_uri
        +span
        +observed_at
    }
    class TranscriptMiner {
        Claude Code JSONL — first class
    }
    class VaultMiner {
        markdown / LLM-wikis —
        pathspec, markdown-it-py, watchfiles
    }
    class WikiMiner {
        mediawiki API + XML dumps
    }
    class WebMiner {
        httpx + beautifulsoup4, robots.txt
    }
    class PdfMiner {
        pypdfium2 — optional feature
    }
    class GitMiner {
        dulwich history
    }
    class CodeMiner {
        tree-sitter, later
    }
    class StdinMiner {
        mem-core save — API/hook path
    }
    Miner ..> SourceSpec : scans
    Miner ..> MemoryCandidate : emits
    MemoryCandidate ..> Provenance : carries
    TranscriptMiner ..|> Miner
    VaultMiner ..|> Miner
    WikiMiner ..|> Miner
    WebMiner ..|> Miner
    PdfMiner ..|> Miner
    GitMiner ..|> Miner
    CodeMiner ..|> Miner
    StdinMiner ..|> Miner
```

All miners feed the same Scribe entrance; provenance is stored so any memory can be traced to its source. The Scribe never trusts content (principle 7), and no miner calls an LLM.

### 4.9 Interfaces

CLI (typer), MCP server (**fastmcp** — stdio + Streamable HTTP, asyncio-native), and the Tauri app are *thin*: they translate requests into core calls and render results (invariants 4–5). The app is a reader; writes go through core. The package is **dual-purpose**: `mem_core` is an embeddable library (an API to build into a harness) and ships a standalone MCP server — the core imports neither consumer.

| MCP tool | Core path | Notes |
|---|---|---|
| `mem_core_status` | palace map (rooms, entry points, visit stats) | tiny tier — ~palace-map token budget |
| `mem_core_enter` | set Walk current room/position | explicit hint; outranks every `Router` score (§4.6) |
| `mem_core_recall` | Walker full pipeline | returns tiered payload + explanation summary |
| `mem_core_save` | Scribe | idempotent; returns memory id |
| `mem_core_walk_history` | trajectory log | session trail |
| `mem_core_tunnel` | cross-room/project lookup | read-oriented |

The Tauri inspector renders the same `ExplanationRecord`s (routing heatmap, boost breakdown, spread graph, final ranking) — one source of truth for "why did I get this memory".

## 5. Profiles

### 5.1 Embedded (default, single process)

```mermaid
flowchart TB
    subgraph clients["Local clients"]
        HOOK["Claude Code / Codex hooks"]
        MCPF["MCP clients (stdio)"]
        APP["Tauri app — palace map + inspector"]
        HUMAN["CLI — mem-core save / recall / status / mine"]
    end

    subgraph binary["mem-core — single process"]
        subgraph iface["Interfaces (thin)"]
            CLI["typer CLI"]
            MCPS["fastmcp server (stdio)"]
            TAURI["Tauri commands"]
        end
        subgraph core["mem_core"]
            SCRIBE["Scribe"]
            WALKER["Walker"]
            MINERS["Miners"]
            REG["EngineRegistry (config + extras)"]
        end
        subgraph adapters["Adapters"]
            FE["fastembed ONNX"]
            SQV["sqlite-vec / exact scan"]
            FTS["FTS5"]
            NX["networkx in-process"]
            RUS["sqlite3 — WAL, busy_timeout"]
        end
    end

    DB[("mem-core.db — one SQLite file:<br/>memories, rooms, strands, tunnels,<br/>trajectories, transitions, FTS5")]
    MODELS[("model cache — ONNX downloads,<br/>explicit, first-run")]

    clients --> iface
    iface --> core
    SCRIBE --> REG
    WALKER --> REG
    MINERS --> SCRIBE
    REG --> adapters
    RUS --> DB
    FTS --> DB
    SQV --> DB
    FE --> MODELS
```

Write-path sequence (the latency budget that matters for hooks):

```mermaid
sequenceDiagram
    participant Hook as Claude Code hook
    participant CLI as mem-core (save)
    participant S as Scribe
    participant E as fastembed
    participant DB as SQLite (WAL)
    Hook->>CLI: save --project orion "decided ..."
    CLI->>S: MemoryCandidate (idempotency key)
    S->>E: embed(text)
    E-->>S: embedding
    S->>S: placement route (fixed centroid, not the Router port) → place → link
    S->>DB: short transaction (memories, strands, walk step)
    S->>DB: vec upsert + FTS insert (same tx)
    S-->>CLI: memory id, room id
    CLI-->>Hook: ok (target: no noticeable session delay)
```

Recall-path sequence:

```mermaid
sequenceDiagram
    participant MCP as MCP client
    participant W as Walker
    participant RT as Router (centroid default)
    participant P as ScoringPolicy
    participant G as GraphStore (networkx)
    participant R as Reranker (fastembed)
    MCP->>W: mem_core_recall "why did we change session auth?"
    W->>RT: route(query, ctx, rooms)
    RT-->>W: RouteScores → top_k rooms
    W->>W: LocalSearch (FTS5 + vec, fusion)
    W->>P: bias(memory, ctx) — recency/proximity/decay
    W->>G: paged_walk(seed memories, budget)
    G-->>W: spread contributions
    W->>R: rerank(candidates)
    R-->>W: scored, ordered
    W->>W: TierComposer (token budget)
    W-->>MCP: tiered payload + ExplanationRecord
```

Concurrency: several processes writing one file is supported — WAL mode, short transactions, busy timeout, idempotency keys (AGENT.md testing expectations). A tiny local daemon is the fallback if lock contention ever matters.

### 5.2 Replicated (embedded + standby)

Same binary; a Litestream-style WAL stream ships the SQLite file to object storage for point-in-time recovery. Not live HA — cheap insurance. Cross-machine memory movement stays export/import based (non-goal: never sync a live SQLite file through file-sync services). Export format decided (research-scan.md §8): own verbatim-first format primary, optional COGX interop for importing from other systems, monitor memorywire — the PLAN open question is closed.

### 5.3 Distributed (opt-in HA)

```mermaid
flowchart TB
    subgraph remote["Remote zone — separate security zone (Phase 5)"]
        PHONE["Phone apps — Claude / ChatGPT"]
        RMCP["Remote MCP clients"]
        OAUTH["OAuth2 — own credentials"]
        GATE2["read-mostly tools,<br/>project allowlist, rate limits"]
    end

    subgraph api["API tier — stateless mem-core-server nodes"]
        HTTP["fastmcp Streamable HTTP"]
        LOCALZONE["Local-zone tools:<br/>full tool set, per-project authz"]
    end

    subgraph svc["Service tier (mem_core as library)"]
        RETR["retrieval service"]
        ING["ingest service — idempotent scribes"]
        WORK["miner workers — offline scans"]
    end

    subgraph bus["Event bus"]
        NATS["NATS JetStream — ingest events, miner jobs,<br/>cache invalidation"]
    end

    subgraph data["Data tier — managed, HA"]
        PG[("Postgres + pgvector + Apache AGE<br/>(relational + vector + graph, one DB)")]
        ALT[("Qdrant cluster<br/>(vector alternative)")]
        ALTG[("Neo4j / SurrealDB<br/>(graph alternative)")]
    end

    OBJ[("Object storage — model cache,<br/>exports, backups")]
    OBS["OpenTelemetry — tracing, metrics,<br/>explanation export"]
    EMB["Shared embedding/rerank service (TEI)<br/>or per-node fastembed"]

    PHONE --> OAUTH
    RMCP --> OAUTH
    OAUTH --> GATE2
    GATE2 --> HTTP
    HTTP --> RETR
    HTTP --> ING
    HTTP --> LOCALZONE
    ING --> NATS
    WORK --> NATS
    NATS --> PG
    RETR --> PG
    RETR --> ALT
    RETR --> ALTG
    ING --> EMB
    WORK --> ING
    EMB --> MODELS2["model cache"]
    RETR --> OBS
    HTTP --> OBS
    HTTP -.->|"embedded nodes sync via export/import"| EXPORT["Export/Import — COGX-style"]
```

Properties:

- **Stateless API nodes**: any node can serve any request; room-centroid caches are kept warm and invalidated via the bus.
- **One-DB option**: Postgres + pgvector + Apache AGE serves relational + vector + graph with standard PG HA/backup tooling — the lowest-operations distributed tier. Qdrant/Neo4j are alternatives per port, chosen by benchmark, not fashion.
- **Write idempotency everywhere**: ingest deduplicates by the same content-derived keys as the embedded Scribe, so retries after node failures are safe.
- **Embeddings**: either a shared service (TEI) or per-node fastembed with a pinned `model_id` — mixing models silently is forbidden; `ExplanationRecord.model_ids` makes violations visible.
- **The remote zone never grows tools**: it stays read-mostly with its own credentials, allowlist and rate limits (AGENT.md security rules). No remote-zone component may write verbatim content.
- **Own consensus is a last resort**: openraft exists for the future port; preferring it over a managed store is a design failure (stack.md §8).

### 5.4 Profile matrix

| Port | Embedded | Replicated | Distributed |
|---|---|---|---|
| RelationalStore | sqlite3 (one file) | sqlite3 + WAL stream | Postgres (HA tooling) |
| VectorIndex | sqlite-vec / exact scan | same | pgvector (or Qdrant cluster) |
| LexicalIndex | FTS5 | FTS5 | PG full-text (or tantivy sidecar) |
| GraphStore | SQL + networkx | SQL + networkx | Apache AGE (or Neo4j / SurrealDB) |
| EmbeddingProvider | fastembed (ONNX) | fastembed | TEI service or pinned per-node fastembed |
| Reranker | fastembed | fastembed | TEI rerank or shared service |
| ScoringPolicy | config | config | config/rhai, centrally versioned |
| Router | our code — config strategies | same | same; warm router service when the tier exists (routing.md §9.5) |
| Miner | in-process jobs | in-process jobs | worker pool on the bus |
| Interfaces | CLI + MCP stdio + Tauri | same | MCP Streamable HTTP + OAuth; CLI/Tauri against any node |

## 6. Cross-cutting concerns

- **Telemetry**: structlog + OpenTelemetry export in all profiles. Logs carry IDs and scores only — never memory content at info or above (AGENT.md). Explanation records are exportable as first-class data for the eval harness.
- **Config**: one typed config object (pydantic typed, **dynaconf: YAML + env merge**), JSON schema generated for tooling; profile selection is a config key, not a fork. The `routing:`/`placement:` split (routing.md §5) walls the read-path strategy off from the Scribe's placement thresholds.
- **Security zones**: local zone (full tools) vs remote zone (read-mostly, allowlist, own credentials) are different binaries/configs over the same core; the boundary is enforced at the HTTP layer, not by convention.
- **Evaluation**: every retrieval-behaviour change ships with a Phase 0 run (AGENT.md); the distributed profile repeats the same harness against server adapters before any tier swap.

## 7. Open design questions

Tracked in [PLAN.md](../../PLAN.md); the big one left to Phase 0 is whether the trajectory prior earns its keep (layer 7), plus the benchmark-side decisions (vector backend gate 2, which embedding model, numeric layer-gate thresholds). Routing strategy is decided — the `Router` port (§4.6) — its remaining sub-questions live in [routing.md](routing.md) §9. Chunking strategy and room merge/split are decided (2026-10-10) in [open-questions.md](open-questions.md) §1–2.
