# Routing: the `Router` port, strategies, and decision models

Design memo for the Walker's first gate: how a recall decides **which rooms to visit**. Covers the strategies, the port they sit behind, and the new class of small decision models ("Jev-class" / System One models) that can serve as one strategy. Companion to [design.md](design.md) (§3.2 the Walker, §4.6 `ScoringPolicy`, §4 the ports, §5 profiles), [PLAN.md](../../PLAN.md) (Phase 0 layers 4 and 7 are the decision gates), [stack.md](../stack.md) (adoption rules), [research-scan.md](research-scan.md) (cascade evidence, §6; prior-art.md for the loci lineage). The decision-model ecosystem was verified against primary sources on **2026-10-04**; the field is weeks old — re-verify before any adoption (stack.md §8). Everything here is design-stage. **Chosen by benchmark, not fashion:** Phase 0 decides which strategies ship, exactly as it decides pipeline layers; numbers below are cited to their source, not endorsed.

## 1. Two different decisions both called "routing"

| | Placement (Scribe) | Attention (Walker) |
|---|---|---|
| Question | Which room does a new memory *live in*? | Which rooms do I *visit* for this query? |
| Path | Write — deterministic, no LLM (invariant 1) | Read — first cascade gate |
| Swappable? | **No.** Thresholds are calibrated config (`room_fit_threshold` 0.75, `new_room_min_distance` 0.5 — AGENT.md starting guesses); merge/split is decided — deterministic offline consolidation pass (2026-10-10, [open-questions.md](open-questions.md) §2) | **Yes — the subject of this memo**, behind the `Router` port |
| Why fixed | Palace stability: memories must not migrate rooms because the recall router changed; the walk's spatial statistics (`room_transitions`) assume placement is stationary | Routing is a recall-time hypothesis about *attention*; changing it must never mutate the store |
| Explanation | Recorded at write time (the chosen `room_id`) | `ExplanationRecord.routing_scores` on every recall |

The Scribe's room-fit decision keeps its centroid mechanism; this memo does not touch it. Everything below is read-path.

## 2. The contract: two ports, not one

Before adoption, routing lived as `ScoringPolicy.route_scores` with the mechanism fixed (centroid dot products). Adopted 2026-10-10: routing graduated into its own strategy port, with decision-model engines behind their own engine port — mirroring how `EmbeddingProvider` separates rule from machinery.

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

**Upstream substrate.** `Router` consumes an `EmbeddedQuery`: the centroid strategies and the composite's always-on gate sit on the `EmbeddingProvider` port (design.md §4.5 — fastembed default; sentence-transformers/Ollama/TEI swap-ins). Strategies add judgment on top of the similarity substrate; they never replace it. The families overlap rather than compete — Laya is ModernBERT-large plus a decision head, GLiNER-Decide is DeBERTa-v3 plus a head, so decision-model encoders are sentence-transformer-class models with typed heads; classification uses (NLI, SetFit) go through the `Reranker`/`DecisionModel` ports.

Why two ports (principle 1 discipline):

- **`Router` is a strategy** — our code, numbers from the one config object. Adapters differ in *mechanism*, and any adapter may read config values (`top_k`, λ, floors), the way every engine adapter does.
- **`DecisionModel` is an engine** — weights, versioned, mortal (principle 6). It has a *second consumer*: the Phase 4 decision layer (supersession/contradiction detection — PLAN.md Phase 4 already names "a small Qwen-based decision model" as a candidate; this memo's §4 table is that candidate list). That reuse is why it is not folded into `Router`.
- **`ScoringPolicy` boundary shifts**: `route_scores` moves out; the policy keeps `bias` and `spread_weights`. Rhai/Wasm scripting remains the escape hatch for user-authored routing logic if the config knobs are not enough (resolved: §9.1 — scripted routing is a `Router` adapter).
- **`EngineRegistry`** gains a `router: Router` slot (and, when adopted, `decision: DecisionModel`).
- **`ExplanationRecord`** gains `router_id` beside `policy_id` and `model_ids` (principle 3 — reproducibility is data). Every `RouteScore` carries per-strategy contributions so the inspector can answer "why this room" per recall.
- **`mem_core_enter`** (explicit room hint) enters `WalkContext`; every strategy must respect it — an external hint outranks every score.
- **Property tests** (AGENT.md discipline): (a) *order invariance* — route scores must not depend on room enumeration order; (b) *determinism* — same query, store snapshot and `model_id` → same scores; (c) *scope* — routing never proposes rooms outside the requested project scope.

## 3. The strategies

| Strategy | Mechanism | Marginal cost per recall | Status / gate |
|---|---|---|---|
| `centroid` (default) | dot(query, room.centroid); top_k rooms, score floor | sub-millisecond | PLAN Phase 0 **layer 4** — must beat baseline C or rooms are cut entirely |
| `loci` | centroid blended with the `room_transitions` prior P(next \| current); λ from config; pure-centroid fallback when no walk state | sub-millisecond | **layer 7**; hypothesis (prior-art.md — the learned route vs. the classical fixed route) |
| `decision` | one `choice` question over room summaries via a `DecisionModel`; the returned probabilities *are* the `RouteScore`s | ~13–40 ms + model load | new Phase 0 ablation; opt-in extra |
| `composite` | weighted blend of sub-routers, or the cascade below (cheap gate always; escalate only on thin margins) | varies | the only way a decision model ships without paying ~1000× everywhere |

The cascade (AgentIR's confidence-triggered shape, research-scan.md §6 — 63% of dense work skippable at parity):

```mermaid
flowchart LR
    Q["Query + WalkContext"] --> C["CentroidRouter<br/>k dot products, sub-ms"]
    C --> M{"margins thin?"}
    M -- "no" --> R["visit top_k rooms"]
    M -- "yes" --> N["noul gate via DecisionModel<br/>'is the routing ambiguous?'"]
    N -- "confident" --> R
    N -- "uncertain" --> D["DecisionModelRouter<br/>choice over room summaries"]
    D --> U["union of candidate rooms"]
    U --> L["LocalSearch"]
    R --> L
    L --> OUT["bias → spread → rerank → tiers<br/>(design.md §3.2, unchanged)"]
```

Notes:

- Routing is the *cheapest* gate by design (design.md §3.2); a 13–40 ms decision model is cheap for an LLM but ~1000× a dot product, hence composite/cascade is the default shape for `decision`, never `decision` alone.
- Even if layer 7's recall gains are small, Engram's prefetch argument (prior-art.md: predictable addressing enables pre-load) keeps the transition prior interesting as a latency hedge — but prefetch is an optimization, not a gate-passing feature.
- The LociRouter reads only counts and probabilities we already store (`room_transitions`, `Walk`); no new write-path machinery.

## 4. The decision-model ecosystem (verified 2026-10-04)

**What the class is.** Jev — TypeSafe AI's flagship "System One" model (announced 2026-09-15; hosted API opened 2026-09-21; [docs.typesafe.ai](https://docs.typesafe.ai/concepts/system-one)) — takes a `state` (text/JSON) plus typed questions and returns: **choice** (pick one of up to 255 request-time-defined options, with per-option probabilities + confidence), **score** (ordered scale, ≤10 levels), **noul** (yes/no as 0..1, ~0.5 = uncertain). No generation, no parsing, no chain of thought; labels live in the request (zero-shot). The name is Kahneman's: fast System 1 judgments inside software, instead of renting System 2 (an LLM) for them. Jev's own numbers: ~80 ms short text decisions, ~210 ms web decisions (1,460 prompt tokens, 23 options, one H100, FP8) — their claims. The `/v1/systemone` request shape is becoming a de-facto wire format ("Jev-compatible"), and **Ollama ≥ 0.35 runs the class natively** — relevant because PLAN.md Phase 1 already plans an `OllamaProvider`.

**Open-weights alternatives** (sources: Hugging Face model cards, project repos, listed in the [systemonemodels.ai](https://systemonemodels.ai) and [decisionapi.org](https://decisionapi.org/models) directories; all read 2026-10-04):

| Model | Form / size | Licence | Verified notes (as reported by each project) | MemCore slot |
|---|---|---|---|---|
| **Laya** ([HF](https://huggingface.co/convaiinnovations/laya), Convai Innovations) | encoder (ModernBERT-large 421M EN; mmBERT-base 322M, 100+ langs; typed-decisions ckpt) | Apache-2.0 | choice/score/noul in one pass, ~33 ms (their claim); ONNX, CPU, browser; trained with RLCD against proper scoring rules; 0.766 on their own 2k-decision suite — base ckpts near chance on that suite (their own report: use the fine-tuned ckpt) | embedded default candidate (fastembed pattern: explicit first-run download, in-process) |
| **GLiNER2.5-Decide** (Fastino) | encoder (DeBERTa-v3-large, 340M) | Apache-2.0 | call-time label schema, single pass, cross-question constraints; 60.2% avg on their 17-domain eval (SemIf 56.4%, Laya 46.6% in the same setup) | embedded candidate; CPU-capable |
| **jevos** | compact, OpenVINO 8-bit | MIT | CPU-first native binary (no Python/GPU); speaks the Jev wire format; 80.8% on 999 self-written yes/no (self-run) | embedded candidate; lowest-dependency local server |
| **JevK5** ([GitHub](https://github.com/allebee/jevk5)) | Qwen3.5-4B/9B + distilled LoRA | Apache-2.0 | SemIf option-logit readout, zero generated tokens; 13 ms on H100 (CUDA graphs); JevBench v1.4: 62.04, 2nd of 76 systems, best open entrant (Jev 1.13.0: 63.29); ≤16 options per pass | local-server tier (needs a GPU) |
| **Tev1** ([Ollama library](https://ollama.com/library/tev1), Together AI) | Qwen3.5 0.8B/4B | experimental | in the Ollama library (≥ 0.35); returns answer letter + per-option probabilities | local-server tier via the planned OllamaProvider |
| **Kev** | Qwen3.5/3.8, 0.8B–27B | Apache-2.0 | drop-in System One server (TypeSafe SDK works after a base-URL change); full training recipe published; Kev-4B the recommended start | local-server tier; recipe = the train-your-own path |
| **SemIf** ([GitHub](https://github.com/TheoLeeCJ/openjev), formerly OpenJev) | readout protocol over existing LMs (Qwen3.5-4B, MiniCPM5-2B, …) | MIT | option-logit scoring, no decoding loop; WebGPU browser demo; per-workload temperature calibration | the mechanism reference, not a product dependency |
| **NanoJev** | Qwen3-0.6B | MIT | 2–255 dynamic candidates in one pass; game-trained; beat Jev on ViZDoom matched runs (their harness) | research note |
| **Bespoke Nimble** (Bespoke Labs) | Qwen3.5-9B | Apache-2.0 (model package; repo licence file missing) | 8,192-token state, ≤255 choices; recipe published; likely the "Nimble 9B" at 75.7% in OpenJev's 10k suite | local-server tier; recipe path |
| **Clef / Clef-flash** (Cloudflare) | Qwen3.8-27B / Qwen3.5-9B | Apache-2.0 | multimodal state (text/JSON/image/video); Jev/System One API compatible; hosted on Workers AI | distributed profile |
| **openjev/openjev** ([HF](https://huggingface.co/openjev/openjev)) | Qwen3.5-based | **cc-by-nc-4.0** | 84.0% vs hosted Jev 85.4% on their 10k-question suite | **excluded — non-commercial licence** (stack.md rule) |
| **Hosted Jev** (TypeSafe) | closed | — | text-only state; third-party-reported pricing ($0.042/1M input tokens, output free — jevmodel.org, unverified) | **distributed profile only** (invariant 3) |
| **AlexWortega/openjev** ([HF](https://huggingface.co/AlexWortega/openjev)) | Qwen3.5 cross-encoder | MIT | NLI readout (entailment/contradiction/neutral); tagged as a reranker | dual-use: a `Reranker` adapter, not a router |
| **jevlike** | training kit (frozen encoder + compact scorer head) | MIT | train your own candidate-set scorer from labelled examples; CPU/MPS/CUDA | the per-user custom-router path (Phase 4+) |

Benchmarks to watch (all community/vendor-run, protocols differ): JevBench v1.4 ([GitHub](https://github.com/fstandhartinger/jevbench), 76 systems; on its 308 sealed decisions JevK5 scored 33.1% vs Jev 36.7% — the evaluator calls the set difficult), the HF Jev Decision Index (49 systems), Fastino's 17-domain suite, Laya's 2k suite. Treat cross-benchmark rankings as non-comparable; PLAN.md's benchmark-hygiene rules apply here too.

**Primitives → MemCore uses:**

- `choice` → room routing (this memo; ≤255 options covers palace scale) and Phase 4 supersession/contradiction classification.
- `score` → rubric scoring (importance, urgency) if ever needed.
- `noul` → cascade gates ("is the routing ambiguous?") and validity checks.

**The honest paragraph.** The entire field is 2–4 weeks old; every number above is self- or community-reported under differing protocols; one licence trap found (cc-by-nc). Principle 6 applies to the whole class: the port targets the *interface* — state + typed questions → calibrated probabilities — because every model in the table is mortal. Confidence values are signals, not guarantees (Jev's own docs say so); gate thresholds get calibrated on our own held-out data (PLAN.md Phase 4 discipline) before any automated escalation trusts them.

## 5. Configuration sketch

One config object, YAML + env merge via dynaconf, JSON schema for tooling (design.md §6). Per-project override is a config key, not a fork.

```yaml
# Walker attention (read path)
routing:
  strategy: centroid          # centroid | loci | decision | composite
  top_k: 3                    # rooms visited per recall
  min_score: 0.5              # score floor — starting guess (AGENT.md); calibrate in Phase 0
  loci:                       # used by strategy "loci" and by "composite"
    prior_weight: 0.3         # λ: blend of the room_transitions prior
    require_walk_state: false  # fall back to pure centroid when no walk state
  decision:                   # opt-in extra: mem-core[jev]; absent by default
    model: laya                # laya | jevos | gliner-decide | ollama:tev1 | http://…
    escalate: on_ambiguity    # always | on_ambiguity | never (composite only)
    max_options: 64           # rooms per call; more than this → centroid pre-filter (§9.4)

# Scribe placement (write path) — NOT affected by routing
placement:
  room_fit_threshold: 0.75    # starting guess (AGENT.md); calibrate
  new_room_min_distance: 0.5   # starting guess (AGENT.md); calibrate
```

## 6. Phase 0 gates, metrics, property tests

- **Layer 4 (centroid):** must beat baseline C on held-out questions, else rooms are cut entirely (research-scan.md §1: static scoping ≈ metadata filtering ≈ no gain — mempal ships scoping-only rooms today).
- **Layer 7 (loci):** must add over layer 4. Same harness, same embedding model (MemDelta protocol controls).
- **Decision router (new ablation):** run on top of the best of 4/7; report recall lift *and* cost: extra latency per recall, tokens loaded, escalation/skip rate (our AgentIR-equivalent). If the composite never escalates at personal scale, the decision router is cut — that is the expected honest outcome until measured otherwise.
- Metrics unchanged (Recall@k, MRR, tokens loaded, latency) plus routing-stage latency split out; UltraMem-style bytes-touched reporting (prior-art.md) for decision-model adapters.
- Property tests from §2 ship with the port: order invariance, determinism, scope.
- Failure attribution per EvalMem (research-scan.md §6): routing misses are retrieval-layer defects — attribute to route vs. search vs. rerank, not end-to-end accuracy alone.

## 7. Security notes

- **Invariant 7:** what enters a `DecisionModel` state is the query, walk context, and room *names/metadata we generate* — not pasted memory content. If a future variant feeds content excerpts, they are untrusted data (principle 7); decision models emit no text, so there is no decoding loop to hijack, but the rule stands.
- **Invariant 3:** the embedded profile ships no hosted adapters; `http://` decision endpoints are opt-in extras for the distributed profile, where they sit inside the remote-zone rules (read-mostly, allowlist, own credentials).
- **Logging:** IDs and scores only, never query text or content at info or above (AGENT.md).

## 8. Consequences for the companion docs (adopted 2026-10-10, applied)

Adopted with open question 9.1 resolved as the full move. Applied changes:

- design.md: `Router` and `DecisionModel` ports added as §4.6 (`route_scores` left `ScoringPolicy`, which keeps `bias` and `spread_weights` and is now §4.7); §5.4 profile matrix gained a Router row; `ExplanationRecord` gained `router_id`; §3.2 and both §5.1 sequences now go through the port.
- stack.md §0: gained a `Router` row (default: our code, no package) and a `DecisionModel` row (no default adapter until Phase 0 picks one; candidates and licences in §4 above — the cc-by-nc entry stays excluded).
- PLAN.md: Phase 0 gained the decision-router ablation (layer 8) and routing-stage latency; Phase 1 port list gained `Router` (+ `DecisionModel` when the extra ships); Phase 4 names the `DecisionModel` port; the routing-strategy open question closed.
- rust-stack.md: the ports are the porting contract — no new engines there until the Python side proves them.
- AGENT.md: the §2 property tests (order invariance, determinism, scope) joined the testing expectations.
- README.md: routing named among the swappable parts; walk step 1 references the port.

## 9. Open questions

1. **`route_scores` ownership** — *resolved 2026-10-10*: full move to the `Router` port. A scripted escape hatch, if ever needed, is a scripted `Router` adapter (same machinery as `ScoringPolicy` — Python: RestrictedPython per stack.md §6; Rust: rhai; WASM/wasmtime at level 3), not a `ScoringPolicy` method. One decision type per interface.
2. **Room criteria format** for decision models — *resolved 2026-10-10*: baseline ships name-only; auto-derived top-terms (FTS5-derived, regenerable per invariant 2) are a Phase 0 eval variant, adopted only on measured recall lift. Below ~50 rooms the question is moot (≤255 option ceiling).
3. **Routing cache**: deterministic scores make (query hash, walk position, router_id) cacheable within a session; worth it only if measured. Centroid routing is sub-ms — parked until Phase 0 latency data says otherwise (see [open-questions.md](open-questions.md) §7).
4. **Options ceiling** — *resolved 2026-10-10*: the batching rule is a centroid pre-filter — the DecisionModel never sees more than `max_options` rooms; no batched `choice` calls, one deterministic rule.
5. **Distributed profile**: warm router service with centroid-cache invalidation over the bus (design.md §5.3 pattern) — design when the tier exists.
6. **Calibration**: gate thresholds (e.g. the ambiguity `noul` floor) calibrated on our own held-out data before automated escalation; never trust raw probabilities.
7. **Phase 4 sharing** — *resolved*: the supersession classifier shares the `DecisionModel` port with routing — same port, separate adapter and `model_id` — one interface, two consumers, distinct audit trails (wired in design.md §4.6 and PLAN.md Phase 4).
8. **Custom per-user router** (jevlike/Kev/Bespoke recipes): train a tiny scorer on the user's own palace labels — offline, deterministic, never touches verbatim text. Phase 4+ material; the differentiation no hosted memory system can copy.