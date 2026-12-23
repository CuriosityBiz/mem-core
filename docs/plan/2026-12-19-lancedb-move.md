# Plan — Move the retrieval legs to LanceDB (2026-12-19)

Status: **proposal, awaiting owner approval.** No code is changed by this plan document. Base: `plan/palaces-git-sync` @ `857a78a`.

Owner's ask: "move this stuff to LanceDB — I believe LanceDB supports this stuff by default." Verdict on the instinct: **mostly right, with two corrections.** LanceDB 0.42.1 does vector search, full-text search and hybrid RRF natively — but (1) its full-text search in this version is Lance's **native** index, not Tantivy (`table.py:2409-2412`, and the API carries a "highly experimental" warning, `table.py:2382-2384`); (2) its native hybrid RRF cannot reproduce our pinned ranking without rebuilding the explanation ourselves (§3.1). The recommendation is therefore: **move both backend legs to LanceDB, keep our fusion.**

## 1. Goal and non-goals

**Goal.** One Lance table holds both retrieval legs — vectors and text — so retrieval reads one derived store, and the ports (`ports.py:222-303`), the search API and the explanation record do not change.

### 1.1 Target end-state — what lives where

| Data | Today | Target |
|---|---|---|
| Verbatim memory text, `memories`, `topics`, `strands`, `occurrences`, migrations | SQLite (`design.md:0.2`, `relational_store.py`) | **SQLite, unchanged.** Canonical. |
| Stored embeddings (`memories.embedding` blobs) | SQLite | **SQLite, unchanged.** Lance holds a derived copy; re-embed and dim changes keep going through `update_embedding` / `recreate_for_dim` (`test_backend_parity.py:412`). |
| `sync_outbox` | SQLite file of its own (`<db>.outbox.db`, `wiring.py:57`) | **Unchanged.** |
| Cluster/sync state (`<checkout>.sync.json`, design.md §15) | JSON file | **Unchanged.** |
| Vector leg (ANN/KNN) | sqlite-vec `vec0` default; LanceDB opt-in, exact L2 only (`lancedb_index.py:326-329`) | **LanceDB.** Default search stays exact (flat); an ANN index is opt-in (§3.3). |
| Lexical leg (BM25) | SQLite FTS5 `memories_fts` + triggers (`fts5_index.py:95-135`) | **LanceDB native FTS** on a `content` column of the same Lance table, configured to match FTS5's tokenizer defaults as closely as it can (§3.2). |
| Fusion (RRF, k=61) | `fusion/rrf_fusion.py` | **Unchanged — ours** (§3.1). |
| Plumbing: `search.py`, `LocalSearch.search` signature, `ExplanationRecord` | `search.py:241-249`, `types.py:106-135` | **Unchanged.** |

The `memory_id` stays `sha256(content)` and is the join key in the Lance table (`lancedb_index.py:209-215`); nothing in the identity model moves.

### 1.2 Non-goals

- Moving canonical storage to Lance. The clusters plan's risk row already assumes the canonical store stays SQLite (`2026-12-13-clusters.md:474`); issue #15's "full integration" is **not** this plan.
- Changing ranking semantics: RRF constant, per-leg k = 2×top-k (`search.py:121`), tie-breaks.
- Reranking, dedup collapsing, or any recall change (each needs its own evaluation run, `2026-12-13-clusters.md:456`).
- Removing sqlite-vec or FTS5 code — ever. They are the **permanent default engines** (owner decision 2026-12-20; §11 reverted L5's default flip), and Lance is the opt-in retrieval option over the same single-copy Lance table (§10.3, §11).
- Upgrading the lancedb pin. The plan is verified against **0.42.1**, the pinned version (`pyproject.toml:21`).

## 2. Verified against the installed 0.42.1 API

Source read: `lancedb` 0.42.1 wheel (same wheel in the `tantu-31` worktree venv; the root `.venv` does not have the extra synced). Line numbers are from `site-packages/lancedb/`. A throwaway probe in `/tmp` confirmed each behavioural row marked "probe".

| Capability | Evidence |
|---|---|
| Vector search, L2, flat (exact) | `query.py:2421` `distance_type`, `query.py:2859` `bypass_vector_index`; probe: flat and bypass returned identical distances |
| ANN index creation | `table.py:1985` `create_index`; default `index_type="IVF_PQ"` (`table.py:2001-2003`); config objects `IvfPq` (`index.py:909`), `HnswPq/HnswSq/HnswFlat` (`index.py:440/572/680`); `nprobes` `query.py:2447` |
| Native full-text index | `table.py:2354` `create_fts_index`; one field per index; `use_tantivy=True` raises (`table.py:2409-2412`) |
| FTS tokenizers/defaults | `base_tokenizer="simple"` (`table.py:2416-2417`); `stem=None → True` for simple (`table.py:2434-2437`); `remove_stop_words=None → True` (`table.py:2438-2442`); `ascii_folding=True` (`table.py:2443-2446`); all overridable per index |
| FTS query defaults | string query, operator **OR** default (`query.py:2918-2926`, `MatchQuery.operator` `query.py:796`); structured `BooleanQuery`/`Occur` (`query.py:946-960`); probe: a raw question with `?` ran without error |
| Hybrid search | `table.py:2631` `search(..., query_type="hybrid")`; there is **no** `Table.hybrid_search` method in 0.42.1 (probe) |
| Hybrid RRF | `RRFReranker(K=60)` default (`rerankers/rrf.py:33`), K is a constructor argument and can be 61; score `1/(i+K)` per leg (`rerankers/rrf.py:55-57`) |
| Hybrid limits | each leg fetches `limit + offset` rows, not an independent per-leg k (`query.py:3968-3972`, default limit 10 at `query.py:165`) |
| Hybrid tie order | sort by `_relevance_score` descending only (`rerankers/rrf.py:69`); no secondary key |
| Hybrid key | fusion is on `_rowid`, not on a business key (`rerankers/rrf.py:49-53`) |
| Hybrid + string query | needs an embedding function registered on the table: `ValueError: No embedding function for vector` (`query.py:1408`, probe). Vector must be supplied with `.vector([...]).text(...)` |
| FTS after table overwrite | `mode="overwrite"` drops every index; FTS query then raises `ValueError: Cannot perform full text search unless an INVERTED index has been created` (probe) |
| FTS after delete / merge_insert | deleted rows vanish and new rows are found without an index rebuild (probe) |
| FTS scope filter | `.where("project = 'p'")` applies to FTS queries (probe; `query.py:1739`) |

## 3. Design decisions

### 3.1 Fusion — keep our RRF (option b). **Recommended.**

Two options were evaluated.

**(a) Native hybrid + `RRFReranker(K=61)`.** K is configurable (`rerankers/rrf.py:33`), so the constant is not the problem. Four things are:

1. **Per-leg fetch differs.** Native fetches `limit` rows per leg (`query.py:3971-3972`); we fetch `2 × top_k` (`search.py:121,347`), the value the eval numbers were produced with (`eval/layer2.py:48`, `RESULTS.md:367`). Calling `.limit(2*k)` then slicing gives the right fetch but the wrong fused cut.
2. **Tie order is not ours.** Ours breaks ties by best rank, then `memory_id` (`rrf_fusion.py:84-88`), pinned by `tests/mem_core/fusion/test_rrf_fusion.py:208` and documented as a reproducibility fact (`RESULTS.md:1131-1142`). Native sorts on score only (`rerankers/rrf.py:69`), i.e. by row order — probe: single-leg-only rows came back in `_rowid` order.
3. **No explanation comes back.** Fusion is on `_rowid` (`rerankers/rrf.py:49-53`). To fill `ExplanationRecord.vector_ranks / lexical_ranks / vector_leg / lexical_leg` (`types.py:128-133`, shape described at `rrf_fusion.py:15-27`) we would need `return_score="all"`, then re-derive each leg's ranking from `_distance` and `_score` — which is re-implementing the fusion we were trying to delete. Temporal post-filtering (`search.py:375-480`) also needs those legs.
4. **The string form couples LanceDB to the embedder.** `query_type="hybrid"` with a string requires a LanceDB embedding function (`query.py:1408`); our rule is that the `EmbeddingProvider` port embeds the query (`search.py:343`). Avoidable by passing `.vector()`, but it shows the native path was designed for a different wiring.

**(b) Two Lance legs, our fusion.** `search.py` stays as is: `store.search_vectors` and `store.search_lexical` (`search.py:350-357`) each query the same Lance table — one vector query, one FTS query — and `RRFFusionPolicy` fuses. Cost: two queries instead of one fused call; at personal scale this is microseconds beside the embedding call. Benefit: every pinned behaviour — k=61, per-leg 2×k, tie-breaks, `ExplanationRecord` shape, scope pushdown per leg, temporal filter, port conformance tests (`tests/mem_core/test_search.py`) — stays green without an equivalence argument.

**Decision:** (b). `rrf_fusion.py` and `search.py` are not edited by this phase. Native hybrid stays an available opt-in to benchmark later; it is not a default candidate until LanceDB exposes per-leg limits and a deterministic secondary sort.

### 3.2 Lexical leg — native FTS, configured toward FTS5 parity, gated on measured difference

FTS5 today uses the default `unicode61` tokenizer with **no stemming, no stop-word removal, no ASCII folding**, and the query is rewritten by `fts5_escape` into quoted `\w+` tokens joined by `OR` (`fts5_index.py:54-88`), because natural-language questions otherwise match nothing (`fts5_index.py:71-76`, `RESULTS.md:1088-1094`). BM25 rank is negated to "higher is better" (`fts5_index.py:292`).

LanceDB's native defaults are the opposite on three axes: stemming on, stop words removed, ASCII folding on (`table.py:2434-2446`). Probe: "Where is the API key stored?" and "api key" scored identically (stop words dropped); "runs" matched "running" (stemming); "cafe naive" matched "café naïve" (folding). **reviewer-corrected 2026-12-19:** the original text claimed "None of that happens under FTS5" — wrong on the folding axis: FTS5's `unicode61` folds diacritics by default (`remove_diacritics=1`), so "cafe" matches "café" under FTS5 too. FTS5 does no stemming and no stop-word removal; it does fold diacritics.

Decision rules for the Lance FTS leg:

- Index config: `base_tokenizer="simple", stem=False, remove_stop_words=False, ascii_folding=True, lower_case=True` — the closest native equivalent of `unicode61`. **reviewer-corrected 2026-12-19:** `ascii_folding` flipped False→True to match FTS5's default diacritic folding (`remove_diacritics=1`); measured FTS5↔Lance mean top-k Jaccard@5 on the fixture corpus: **0.9583** folding ON vs 0.8750 folding OFF. Exact token-boundary behaviour (digits, underscores, CJK) is **not** asserted equal; segment L2 measures it.
- Query side: keep `fts5_escape`'s tokenization (`\w+`) as the single query normalizer, and pass the tokens to Lance as a `BooleanQuery` of `SHOULD` clauses (`query.py:946-960`) or as an `operator="OR"` string. The helper and its verbatim tests (`tests/mem_core/lexical/test_fts5_index.py:157-178`) stay untouched.
- Score: Lance `_score` is higher-is-better; the adapter must not negate it.
- **Parity is a gate, not an assumption.** L2 ships a comparison test that runs the same corpus through FTS5 and Lance FTS and reports top-k overlap; and L4 runs the eval suite on the Lance path. If hybrid recall@3 / MRR move outside the confidence bands of `RESULTS.md:367`, the flip in L6 does not happen.

### 3.3 ANN — exact flat search by default; IVF_PQ opt-in above a measured size

The repo already measured this. On the real dataset LanceDB flat search was bit-identical to sqlite-vec, 68/68 top-3 agreement (`RESULTS.md:411-413`). On the ANN worst-case probe IVF_PQ **lost recall**: 0.33 at 20k and 0.23 at 50k rows (`RESULTS.md:419-421`). A personal corpus is "thousands" of rows, where brute force is exact and costs a few milliseconds (`RESULTS.md:425-427`).

Decision: the Lance vector leg defaults to **flat exact search** (no vector index; `bypass_vector_index()` as today, `lancedb_index.py:329`). This keeps the standing discipline intact: *Lance flat ≡ sqlite-vec ≡ exact scan* is a bit-identity gate, not a quality estimate (`design.md:225`, `RESULTS.md:8-9`).

An ANN index is a config option for later: `ivf_pq` (default LanceDB type, `table.py:2001-2003`) or `hnsw_flat` (`index.py:680`). **IVF_PQ over HNSW** as the first opt-in because it is the type the repo has already benchmarked and because `HnswFlat` was only confirmed to exist as a config class here, not exercised. Any ANN setting is a **quality-gated** setting: enabling it requires a recall-vs-flat bench row in `RESULTS.md` on real embeddings (the earlier probe used random vectors and is explicitly a lower bound, `RESULTS.md:427-428`), with a recall floor the owner sets. Until that run exists the setting stays off.

### 3.4 Index upkeep — the one real design change in the vector adapter

`LanceDBIndex._replace` republishes the whole table with `mode="overwrite"` (`lancedb_index.py:219-225`). In 0.42.1 that **drops every index** on the table (probe, §2). With FTS (and optionally ANN) on that table, every slow-path reconcile would have to recreate them. Options:

1. **Recreate after replace** — simplest; the FTS rebuild is fast on a small corpus (probe: 6 rows in 4 ms, meaningless at scale; L2 measures it at 5k). Correct by construction.
2. **Replace by delta** — turn the slow path into delete-missing + `merge_insert` changed rows, which keeps indices and needs no rebuild (probe: delete and `merge_insert` are visible to FTS at once).

Decision: start with 1 in L2 (correct, small), and make 2 a measured follow-up only if L4's bench shows the reconcile cost matters. The invariant either way: SQLite is canonical and the Lance table is rebuildable from it (`stack.md:74-76`), so a lost index is rebuilt, never a data loss. Note the existing provisional-removal caveat stays as documented (`lancedb_index.py:431-438`).

## 4. What must stay green

| Contract | Where pinned | How this plan keeps it |
|---|---|---|
| `VectorIndex` port | `ports.py:222-269`; parity suite `tests/mem_core/vector/test_backend_parity.py:99-731` | `LanceDBIndex` signature unchanged; parity suite runs on the new adapter unchanged |
| `LexicalIndex` port | `ports.py:186-214`; `tests/mem_core/lexical/test_fts5_index.py:135-144` | new Lance lexical adapter implements the same face |
| vec0 ≡ exact-scan battery | `tests/mem_core/vector/test_vec0_equivalence.py:95`, design.md §15 (`design.md:971`) | untouched; Lance path adds its own flat ≡ exact battery row (L1) |
| Embedding-preset independence / dim changes | `test_backend_parity.py:412,458`, `recreate_for_dim` (`lancedb_index.py:464`) | `recreate_for_dim` must also drop/re-create the FTS and ANN indices (the table is re-created; L1 gate) |
| `memory_id` identity | `sha256(content)`, `2026-12-13-clusters.md:26`; Lance key `lancedb_index.py:209` | unchanged; Lance `memory_id` column remains the join key |
| `ExplanationRecord` shape | `types.py:106-135`, `rrf_fusion.py:15-27` | unchanged, because fusion is ours (§3.1) |
| Search API signature | `search.py:241-249` | unchanged |
| RRF k=61, per-leg 2×top-k, tie-break | `settings.yaml:82-83`, `config.py:98-105`, `test_rrf_fusion.py:31,208`, `search.py:121` | unchanged |
| fts5_escape behaviour | `fts5_index.py:54-88`, tests `test_fts5_index.py:157-178` | helper unchanged and reused as the query normalizer for the Lance leg |

**Cluster / sync path — verified, it does touch the vector layer.** Three call sites:

- pull calls `vector_index.index_memory(memory_id, embedding)` after the store commit (`sync/pull.py:552-557`), duck-typed.
- the judge reads candidates through `vector_index.search` (`sync/judge/candidates.py:85-118`).
- forget calls `self._vector_index.remove(memory_id)` (`relational_store.py:1054-1057`).

None of them name a backend; all go through the constructed index. So sync needs **no code change**, but its tests (`tests/mem_core/sync/`) must run once with `vector_index.backend=lancedb` as part of L3's gate. The lexical leg is **not** touched by sync: FTS5 is trigger-maintained (`fts5_index.py:108-134`), and with Lance FTS the text column must be written by the same adapter path that writes the vector row (`index_memory`, `_replace`) — that is new work in L2, and it is the one place a sync-pulled memory could become vector-visible but not lexical-visible. L2's gate covers it.

**Eval harness.** Hard-wired to the SQLite backends, needs a Lance path:

- `eval/bench_vector.py` — vec0 vs exact-scan gate (`:281-346`); add a Lance flat column and keep the existing thresholds.
- `eval/layer2.py`, `runner_core.py:24`, `run_eval.py:81` — use `RRFFusionPolicy` (fine) but SQLite legs.
- `eval/adapter_longmemeval.py:252-280` — constructs `SqliteVecIndex` + `FTS5Index` directly.
- `eval/spatial_store.py:141-148,397` — its own `memories_vec` and FTS5 DDL; this is the archived spatial harness and is **out of scope** (it only imports `fts5_escape`, `:27`).

L4 adds a backend switch where the production `build_store` (`wiring.py:34-83`) is used, and leaves the spatial harness alone.

## 5. Build segments (`/seg`)

**Order:** L1 → L2 → L3 → L4 → L5 → L6. L4 is the evidence gate: **L5 and L6 are holds** `*(conditional: L4 results within band)*`.

**Common gate (every segment):** full `pytest` with coverage ≥ 80, `ruff check . && ruff format --check .`, mypy on `mem_core`, no LLM call and no network call in tests, no memory content in logs. With Lance now on the retrieval path, the suite must pass both with and without the `lancedb` extra, as CI does today (`.github/workflows/pr-tests.yml:46`, `stack.md:118-130`).

**Sizing:** each segment names at most two substantive source files plus their tests, per the clusters plan's worker sizing (`2026-12-13-clusters.md:334`). `lancedb_index.py` is already 475 lines; L2 must not grow it past ~700 — the FTS upkeep belongs in the new lexical module.

**L1 Lance ANN config and flat-equivalence** *(no behaviour change by default)*
**Files:** `src/mem_core/vector/lancedb_index.py`, `src/mem_core/config.py` + the matching `settings.yaml` keys (`vector_index.lancedb.ann: "none"` default; `nprobes`).
**Verify:** default path is byte-for-byte the current behaviour (existing parity suite green, unchanged); with `ann: ivf_pq` an index is created and listed, and the equivalence test reports recall vs flat instead of asserting identity; `recreate_for_dim` leaves a table with no stale index and a working search; `remove` and `index_memory` stay correct with an index present; a lost index file is detected and rebuilt from SQLite.
**Gate:** parity suite + new `tests/mem_core/vector/test_lancedb_ann.py`; a bench row (flat vs IVF_PQ at 1k/5k synthetic) in the segment report, not in RESULTS.md.

**L2 Lance FTS leg** *(depends: L1)*
**Files:** `src/mem_core/lexical/lancedb_lexical.py` (new), `src/mem_core/vector/lancedb_index.py` (text column + index upkeep only).
**Verify:** the Lance table gains a `content` column fed from canonical `memories.content` by `_replace` and `index_memory`; `remove`/`forget` hides the row from FTS; the FTS index is re-created after every overwrite; port conformance on the new adapter; scope pushdown works; `fts5_escape` output drives the query and the "no word tokens → no hits" rule holds; FTS5-vs-Lance top-k overlap reported on the parity fixture corpus with the §3.2 config, including stemming/folding/stop-word probes that must show **no** stemming or stop-word loss on the Lance side and diacritic folding **on** to match FTS5's default (reviewer-corrected 2026-12-19; overlap 0.9583); empty query and empty index behaviour equal to `test_fts5_index.py:187-215`.
**Gate:** `tests/mem_core/lexical/test_lancedb_lexical.py`; an FTS5↔Lance overlap number in the segment report.

**L3 Wiring and configuration** *(depends: L2)*
**Files:** `src/mem_core/wiring.py` (lexical adapter choice), `src/mem_core/config.py` + `settings.yaml` (`lexical_index.backend: fts5|lancedb`; validation that Lance lexical requires Lance vector, since they share one table).
**Verify:** `build_store` returns a store whose `search_lexical` delegates to the chosen adapter (`relational_store.py:489-493`); defaults are unchanged (`fts5`); `DYNACONF_` overrides work; the full `tests/mem_core/sync/` suite passes with both legs on Lance (pull, judge candidates, forget); CLI `search` output identical for a fixture DB under both backends up to lexical score values.
**Gate:** `tests/mem_core/test_wiring.py` additions + sync suite under Lance.

**L4 Eval and bench refresh — the evidence gate** *(depends: L3)*
**Files:** `eval/bench_vector.py` (Lance flat + Lance FTS columns), `eval/runner_core.py` (backend switch through `build_store`), plus `eval/RESULTS.md` (append-only).
**Verify:** same corpus, same pinned model, 68 questions: (1) Lance flat ≡ sqlite-vec top-3 agreement, expecting 68/68 as in `RESULTS.md:411`; (2) hybrid recall@3 / MRR on the Lance lexical leg reported beside baseline B (`RESULTS.md:367`: 0.5515 / 0.5662) with paired bootstrap CI; (3) per-room p95 latency beside the existing budgets (`RESULTS.md:10`); (4) reconcile cost after an overwrite at 5k rows. Optional, informational only: native `RRFReranker(K=61)` hybrid vs our RRF top-3 agreement, to put a number on §3.1.
**Gate:** (1) must be exact; (2) is the hold condition for L5/L6 — the owner sets the acceptable band before L4 runs (§6, Q1).

**L5 Default flip and deprecation notes** *(conditional: L4 within band)*
**Files:** `src/mem_core/settings.yaml` (defaults to `lancedb` for both legs), `README.md` (install: the `lancedb` extra becomes required for the default; `uv sync --extra lancedb`).
**Verify:** fresh install without the extra fails with the existing explicit missing-dependency error (`test_lancedb_recovery.py:64`), and selecting `sqlite_vec`/`fts5` explicitly restores the old default; a `--db` created under the old default opens and reconciles under the new one without a model call.
**Notes:** sqlite-vec and FTS5 are **not removed** here; they are the rollback path. *(Superseded by owner decision 2026-12-20, §11: this segment's flip — and the deprecation framing in its title — never stood; sqlite-vec and FTS5 are the permanent default engines.)*

**L6 Documentation** *(depends: L5 or on the decision to stop at opt-in)*
**Files:** `docs/design.md`, `docs/stack.md` (README touched in L5).
**Verify:** every stale statement listed in §7 is corrected; no number is stated without a reproducible run behind it.
**Notes:** docs are a legitimate segment; nothing in design.md §2 is edited before L6.

## 6. Risks

| Risk | Mitigation |
|---|---|
| Native FTS is labelled "highly experimental" and the API "highly likely to change" (`table.py:2382-2384`) | pin stays 0.42.1; the lexical adapter is behind `LexicalIndex`, so FTS5 is one config line away |
| Tokenizer/BM25 differences change recall: native defaults stem, drop stop words and fold ASCII (`table.py:2434-2446`) | §3.2 config; L2 overlap report; L4 is a hard hold before any default flip |
| Overwrite drops indices, so a reconcile silently ends with no FTS → FTS query raises (probe) | L2 recreates by construction and has a test for "search right after a slow-path reconcile"; L1 adds an index-present check at open |
| The repo `.venv` currently has no lancedb installed, so the default suite silently skips the Lance tests | every segment gate runs the suite once with `--extra lancedb` and `MEM_CORE_REQUIRE_LANCEDB=1` |
| A second derived store beside SQLite: extra directory `<db>.lancedb` (`lancedb_index.py:80`), more files to back up/exclude; no shared transaction with SQLite | unchanged from today's opt-in (`stack.md:77-80`): rebuildable from canonical SQLite, never synced, never in a cluster |
| Native RRF would change the pinned ranking (tie order, per-leg k) | not used (§3.1); benchmark only in L4 |
| ANN silently lowers recall (0.33/0.23 on the worst-case probe, `RESULTS.md:419-421`) | off by default; quality-gated opt-in (§3.3) |
| Wheel weight and a native dependency on every install (~83 MB wheel + pyarrow, `RESULTS.md:427`) | becomes the default cost only at L5; owner decision (Q3) |

## 7. What becomes stale in the docs (for L6 — not edited now)

- `design.md:92` — says the Lance adapter is "exact search" only and omits FTS.
- `design.md:93` — lexical leg "over a contentless FTS5 table, kept in sync by AFTER triggers" — becomes one of two adapters.
- `design.md:245`, `:403`, `:409`, `:442` — the data-flow and sequence diagrams name vec0 + FTS5 as *the* legs.
- `design.md:225` — "sqlite-vec bit-identical recall to exact scan and LanceDB": stays true for flat search and must be re-stated as holding for **flat** LanceDB only once ANN exists.
- `design.md:328-330` — the port sketches annotate "FTS5 today" / "sqlite-vec today".
- `design.md:945-972` (§15) — the tests bullet should name the Lance flat ≡ exact battery.
- `stack.md:9-15`, `:40-41`, `:60` — tantivy 0.26.2 is listed as the planned `LexicalIndex` swap-in; 0.42.1 cannot use Tantivy (`table.py:2409-2412`), so that row needs a decision: drop it or keep it as a separate binding.
- `stack.md:73-90` — "FTS5 still supplies the lexical leg", "initial adapter performs exact search", "ANN tuning deferred until a reproducible evaluation supports it" (the last stays true until §3.3's gate passes).
- `README.md:38`, `:117`, `:188-197` — two-legs description, storage paragraph, LanceDB section.

## 8. Open questions for the owner

1. **Acceptable quality band for the flip (decides L5).** Should Lance FTS be allowed to change hybrid recall@3 / MRR at all, or must L4 land inside the bootstrap CI of baseline B (`RESULTS.md:367`)? If "no change at all", the flip is likely blocked: the tokenizers differ in principle (§3.2) and only the measurement tells by how much.
2. **Scope of the move.** Is the goal "LanceDB is the default for a normal install" (L5, makes the ~83 MB extra a default dependency) or "LanceDB is a complete, equal alternative behind one config line" (stop after L4, keep SQLite defaults)?
3. **Drop sqlite-vec/FTS5 later?** — **CLOSED (owner decision 2026-12-20): NO retirement, ever.** As originally posed, the question framed retirement as a possible later phase; the owner ruled that the sqlite engines are the permanent default engines and Lance the opt-in retrieval option (§11). No retirement phase exists and none will be proposed.
4. **ANN.** Agree that flat exact stays the default and ANN is a quality-gated opt-in? If you want ANN on by default, L4 must first add a real-embedding recall bench (the existing ANN numbers are random-vector, `RESULTS.md:427-428`).
5. **tantivy row in stack.md** — remove it, since 0.42.1 FTS is native and `use_tantivy=True` raises?

## 9. Activation (on approval)

- `docs/plan/ACTIVE.md` → this file; `/seg L1` is the first runnable segment.
- Base branch: whatever branch the owner designates; nothing here depends on the clusters branch beyond the call sites listed in §4.
- Out-of-scope discoveries go to `docs/PARKED.md`.

---

## 10. Amendment: single-copy embeddings (owner decision 2026-12-19)

**Owner decision.** Stored embeddings must live **only** in Lance. SQLite keeps no embedding blob. This overrides §1.1's row "Stored embeddings … SQLite, unchanged. Lance holds a derived copy" and the invariant that SQLite is the canonical source for rebuilds (§3.4, `stack.md:72`). The text column is **not** part of this decision (§10.6).

### 10.1 New end-state

| Data | Today (on `lancedb-move` after L3) | Amended end-state |
|---|---|---|
| Verbatim memory text | SQLite `memories.content`, canonical (`001_init.sql:5`); copied into the Lance `content` column (`lancedb_index.py:249-252`, `_snapshot` `:262-303`) | **Unchanged.** SQLite stays the durable text record; Lance keeps a complete derived copy. |
| Stored embeddings | SQLite `memories.embedding BLOB NOT NULL` (`001_init.sql:29`, rebuild in `002_temporal.sql:63`); Lance `vector` column is a derived copy (`lancedb_index.py:253-256`) | **Lance only** (`lancedb_index.py:253`). SQLite `memories` has no `embedding` column. |
| Embedding metadata | `memories.embedding_model_id` per row (`001_init.sql:31`); dim derived from `len(blob)/4` (`relational_store.py:479`) | SQLite keeps `embedding_model_id` (cheap, needed by the ingest compatibility guard `storer.py:362-415` and the export header `exchange.py:469-478`); dim moves to Lance table schema metadata beside `_SOURCE_KEY` / `_FINGERPRINT_KEY` (`lancedb_index.py:47-48`, `_schema` `:243`, metadata `:259`) as a new `mem-core.embedding_dim` key. |

**Schema change and compatibility cost.** SQLite cannot drop a `NOT NULL` column in place with the migration files as written; a new migration must rebuild `memories` without `embedding` (the pattern `002_temporal.sql:84-89` already uses: create, `INSERT … SELECT`, drop, rename). Costs that must be paid in the same segment: (a) `Memory.embedding: list[float]` becomes optional (`types.py:69`); (b) `mem-core re-embed` cannot read old dim or old model from a blob any more (`reembed.py:242`, `:312`, `_blob_dim` `:331`); (c) export `with_vectors=True` must read vectors from Lance (`exchange.py:541`); (d) an old `--db` upgraded in place loses its blobs, so the upgrade must run **after** a Lance table exists for that db, or the embeddings are re-embedded on upgrade (§10.2). Sites are listed in §10.7.

**Status note (PR #21 final review, 2026-12-21):** item (c) landed as a typed refusal, not a Lance read: export with `with_vectors=True` raises `ExchangeError` (`src/mem_core/exchange.py:457-468`) — vectors do not travel by NDJSON; the envelope never carries them (import ignores a legacy `embedding` field, and a fresh install re-embeds). The Lance read sketched here was never built.

### 10.2 What replaces the canonical-rebuild invariant

Today: lost or stale Lance table is republished from `memories.embedding` (`_snapshot` `lancedb_index.py:262-303`, `_synchronize_inner` `:412-425`). After the amendment a lost Lance table means **the stored vectors are gone**; they are regenerated, not copied:

1. Read canonical `memory_id, content, project, topic_id, embedding_model_id` from SQLite.
2. Build the pinned provider for that `embedding_model_id` (`build_embedding_provider`, `embedding/factory.py:63`).
3. Embed `content` in fixed batches of 32 (`settings.yaml:57-59`, "Batching (mandatory)").
4. Write the Lance table; set dim and model metadata; create FTS/ANN indices.

This is deterministic only under the same model id and engine: `openai_provider.py:153` states the OpenAI-compatible (GGUF) engine is "NOT bit-identical" to the fp32 `sentence_transformers` embedding, and `stack.md:146` repeats it. Rebuilds therefore restore *equivalent* vectors, not bit-identical ones, unless the same engine is used. The re-embed path (`reembed.py:150-322`) already implements steps 1–3 and is the natural reuse; a rebuild becomes "re-embed into an empty Lance table with the stored model id".

**Cost evidence.** `eval/RESULTS.md` has **no personal-scale (thousands of rows) embed-cost row**; the honest nearest numbers are the LongMemEval corpus: ~31 min for ~34.9M tokens on one invocation (`RESULTS.md:2176`) and ~13–16k tok/s raw HTTP for the GGUF engine (`RESULTS.md:2131`). A personal corpus of a few thousand short chunks is seconds-to-minutes under those rates; the number is an extrapolation and is flagged as such. L4 should add a measured "rebuild-from-content" row so the claim stops being an extrapolation.

### 10.3 Rollback backends (sqlite-vec kept through L5)

**Status note (owner decision 2026-12-20, §11):** the "rollback backends" label in this section — and in the §10.5 risk row that cites it — is historical. sqlite-vec and FTS5 are the permanent default engines, never a temporary rollback. The mechanics below stand unchanged: sqlite_vec DERIVES its vec0 mirror from the shared Lance table.

`SqliteVecIndex` today sources vec0 from `memories.embedding` in three places: the reconcile `synchronize` (`sqlite_vec_index.py:186-262`, blob read `:223-225`), `index_memory` (`:413-500`), and `rebuild_for_scope` (`:543-575`, `INSERT … SELECT … embedding FROM memories`). `ExactScanIndex` scores `memories.embedding` directly in SQL (`exact_scan_index.py:196-238`). All three become invalid when the column is gone. The amendment keeps them usable by making them **read vectors from the Lance table**:

- New internal reader: `iter_lance_vectors(db_path) -> (dim, rows[(memory_id, project, topic_id, vector_bytes)])`. It opens the same table `LanceDBIndex` owns (`lancedb._db.open_table`, table name default `memories` at `lancedb_index.py:97`), checks `_SOURCE_KEY` (`lancedb_index.py:237`) so a table from another db is refused, and reads `memory_id, project, topic_id, vector` once.
- `synchronize` compares `memories_vec` against that row list instead of the `memories` blob query; insert path unchanged (`:248-253`).
- `rebuild_for_scope` iterates the reader and inserts; it can no longer use `INSERT … SELECT`.
- `index_memory(memory_id, embedding)` already receives the vector from the caller (`storer.py:487`, `reembed.py:312`); it needs no SQLite blob read and stays as is.
- `ExactScanIndex` either loads the same rows into a temporary in-memory table before scoring or is retired; **recommend retire** — it exists as the no-`sqlite-vec` fallback (`exact_scan_index.py:290`) and with Lance as the vector store its "exact scan over the same vectors" guarantee (`exact_scan_index.py:5-9`) only holds if it reads Lance. Decision for the owner: keep via the reader, or retire with sqlite-vec as the sole rollback.

Consequence: the rollback path requires the `lancedb` extra installed (the vector data is there), and rollback is now **Lance → vec0**, never SQLite → vec0. If the Lance table is lost while rolled back, §10.2 applies.

### 10.4 Migration placement — recommendation: a new segment L5b

Options: fold into L5 (the default flip) or add a separate segment after L5.

**Recommend a separate segment `L5b — single-copy embeddings`**, conditional on L4 passing, after L5. Reasons:

1. L5's gate is "a `--db` created under the old default opens and reconciles under the new one without a model call". Dropping `embedding` is the opposite: an upgrade either needs Lance populated first or needs a model call. Folding it into L5 makes that gate unverifiable.
2. L5 is a two-file segment (`settings.yaml`, `README.md`). The amendment touches at least `relational_store.py`, `lancedb_index.py`, `sqlite_vec_index.py`, `exact_scan_index.py`, `reembed.py`, `exchange.py`, `types.py`, `storer.py` and one migration (§10.7); that breaks the two-substantive-files sizing rule (§5).
3. Rollback safety: until L5b, the pre-flip state (SQLite blobs, Lance derived) is the recovery for a bad L4/L5. Removing blobs before the default flip is proven removes that recovery.
4. The parity suite `tests/mem_core/vector/test_backend_parity.py:412,458` pins dim-change behaviour on SQLite blobs; a separate segment lets the suite change once, with its own gate, instead of inside the flip.

**Updated re-embed / dim-change flow (single store).** Today: `recreate_for_dim` empties the derived table and leaves SQLite blobs intact (`lancedb_index.py:580-585`, "canonical embeddings remain untouched"; `reembed.py:267`), then each row is `update_embedding` + `index_memory` (`reembed.py:298-312`), and interrupted runs heal from stored blobs (`reembed.py:312`, Step 6b). After the amendment:

- `recreate_for_dim(new_dim)` creates a new Lance table version with the new fixed-width `vector` schema (`_schema` `:251-254`) **and keeps the old table until the first batch commits** (Lance versions are cheap; `mode="overwrite"` at `_replace` `:304` must not be used here because it drops versions). Alternative: a new table name suffixed by dim, swapped by a metadata pointer.
- Each batch: embed, `merge_insert` vectors into the new table, update `embedding_model_id` in SQLite **in one logical step**; SQLite `tx()` (`relational_store.py:212`) cannot span a Lance write, so the heal rule becomes "rows whose `embedding_model_id` differs from the table's model metadata are re-embedded" — the same rule as today (`reembed.py:220-238`) with the model id read from SQLite, not the blob.
- The crash window no longer loses data: rows not yet converted keep their old vectors in the old table version; rows converted exist in the new one. A run that dies between the two writes leaves a row with the new model id but no vector in the new table; the heal pass re-embeds it (content is intact).
- `update_embedding` (`relational_store.py:886-937`) becomes `update_embedding_model(memory_id, model_id)` — no blob to write.

### 10.5 Risks

| Risk | Mitigation |
|---|---|
| **Model unavailability.** If the pinned model for a lost table cannot be loaded (hub download fails, Lemonade server down, `settings.yaml:50-52`), embeddings are unrecoverable until it returns. Content is intact; search falls back to the lexical leg (FTS on Lance `content`, or FTS5). | Table metadata records model id + dim; rebuild refuses a *different* model unless `re-embed` is requested explicitly; document that a lost Lance dir plus a dead model equals lexical-only retrieval. |
| **Non-deterministic rebuild across engines** (`openai_provider.py:153`, `stack.md:146`) | Record engine beside model id in table metadata; rebuild uses the same engine or logs the change. |
| **Lance schema/version drift.** Fixed-width `vector` schema is dim-specific (`lancedb_index.py:253-256`); a table written by a future version with extra columns must still open. `_SOURCE_KEY` check (`:237`) guards cross-db reuse, not version. | Add a `mem-core.schema_version` metadata key and a test "older table opens read-only and is upgraded, never silently overwritten". |
| **Every SQLite-embedding read/write site must change** (list in §10.7); missing one raises `sqlite3.OperationalError: no such column` at runtime, not at import. | L5b gate: `grep -n "embedding" src/mem_core/storage` returns only `embedding_model_id`; full suite with and without `--extra lancedb`; `tests/mem_core/vector/test_backend_parity.py` and `test_reembed.py` rewritten for the Lance source. |
| **Rollback backends depend on Lance** (§10.3 — "rollback" label superseded by §11: the default engines themselves require Lance) | `build_vector_index` raises the existing explicit missing-dependency error when `sqlite_vec` is selected without lancedb installed (`test_lancedb_recovery.py:64` pattern). |
| **Exchange interop.** NDJSON export with `with_vectors=True` (`exchange.py:541`) and import (`exchange.py:606-613`) are the cross-install path; with no blob, export must open Lance. | L5b adds an export round-trip test; import writes vectors into Lance through `index_memory`. |

### 10.6 Owner line: "LanceDB should be able to hold both the vectors and raw text" — it already does

Landed design on `lancedb-move`: the shared Lance table carries a `content` column fed from canonical `memories.content` by `_snapshot` (`lancedb_index.py:268`, `:298`) and by `_index_memory` (`:525`, `:540`), and the vector column (`:253`). The lexical adapter `lancedb_lexical.py` builds its FTS index on that column (`lancedb_lexical.py:5-8`, `:81`, `:278`) and never writes text itself (`:105-107`). So the table is derived-but-complete: vectors + raw text for every memory.

The bigger question this line implies: should Lance be the **only** text store too? Stated honestly:

- Text in both stores has no size or token cost of the kind duplicated embeddings had: the Lance `content` column is the FTS source (`lancedb_lexical.py:317`) and the SQLite column is the FTS5 source (`fts5_index.py:6-11`, external-content mode, no second copy inside FTS5). Neither copy costs an embedding call.
- **Asymmetry.** Embeddings are recomputable from content (§10.2). Content is not recomputable from anything: if Lance were the only text store, a lost Lance directory means the memories are lost, and §10.2's "re-embed" becomes "re-ingest". Single-copy **text** is a durability decision, not a storage-layout one.
- **Recommendation.** Keep SQLite text as the durable canonical store (unchanged from §1.1). If the owner wants Lance-only text, that is a separate plan with its own backup story; it is not enabled by this amendment.

### 10.7 Every code site that reads or stores embedding blobs

Grepped with `grep -rn "embedding" src/mem_core`, `.embedding` and `memories_vec` usage, and `eval/`. "Touched" = must change under this amendment.

**Schema**

- `src/mem_core/storage/migrations/001_init.sql:29` — `embedding BLOB NOT NULL` column. **Touched** (superseded by new migration; file itself stays for fresh installs only if the new migration rebuilds the table).
- `src/mem_core/storage/migrations/002_temporal.sql:63,84-89` — table rebuild copying `embedding`. **Not touched** (historical migration); the new migration uses the same pattern.

**Store — write**

- `src/mem_core/storage/relational_store.py:65-84` — `normalize_embedding`. **Not touched** (still used by Lance and vec0 query paths, `lancedb_index.py:453`, `sqlite_vec_index.py:306`).
- `relational_store.py:284,290,304` — `_append` serializes and inserts the blob. **Touched.**
- `relational_store.py:886-937` — `update_embedding` / `_update_embedding` writes the blob. **Touched** (becomes model-id update, §10.4).

**Store — read**

- `relational_store.py:464-487` — `_find_memory` reads blob, derives dim from `len(blob)//4` (`:479`). **Touched.**
- `relational_store.py:763-783` — `_list_memories` same. **Touched.**
- `relational_store.py:856-876` — `embedding_state` reads `embedding, embedding_model_id` for the ingest guard. **Touched** (keep model id; drop blob dim — dim comes from Lance metadata or the active preset).
- `relational_store.py:150-151,270-271` — docstrings describing blob serialization. **Touched** (doc only).

**Vector adapters**

- `src/mem_core/vector/lancedb_index.py:268-298` — `_snapshot` reads `embedding` from `memories`. **Touched** (no blob; slow path becomes re-embed, §10.2).
- `lancedb_index.py:525-537` — `_index_memory` re-reads the blob to validate dim and finiteness, although the caller passed the vector (`:495`). **Touched** (use the passed vector).
- `lancedb_index.py:581` — docstring "canonical embeddings remain untouched". **Touched** (doc + behaviour, §10.4).
- `src/mem_core/vector/sqlite_vec_index.py:223-225,233-234,248-253` — `synchronize` reads `memories.embedding` and compares with `memories_vec`. **Touched** (§10.3 reader).
- `sqlite_vec_index.py:566-571` — `rebuild_for_scope` `INSERT … SELECT … FROM memories`. **Touched.**
- `sqlite_vec_index.py:413-500` — `_index_memory` inserts into `memories_vec` from the passed vector. **Not touched.**
- `src/mem_core/vector/exact_scan_index.py:196-238` — scores `memories.embedding` in SQL. **Touched** (reader or retire, §10.3).
- `src/mem_core/vector/factory.py:30` — docstring on dim replacement. **Not touched** (doc may be reworded).

**Re-embed and ingest**

- `src/mem_core/reembed.py:242` — `old_dim = len(memories[0].embedding)`. **Touched** (dim from Lance metadata).
- `reembed.py:312` — Step 6b re-indexes converged rows from `mem.embedding`. **Touched** (heal rule per §10.4).
- `reembed.py:331` — `_blob_dim`. **Touched** (remove).
- `src/mem_core/storer.py:290,362-415` — `_check_embedding_compat` via `embedding_state`. **Touched** (model id only; dim check against Lance metadata or skipped when the table is empty).
- `storer.py:316,487` — passes fresh vectors to `index_memory`. **Not touched.**
- `src/mem_core/types.py:69` — `Memory.embedding: list[float]`. **Touched** (optional).

**Exchange**

- `src/mem_core/exchange.py:469-478` — header reads `embedding_model_id` and `len(m.embedding)`. **Touched.**
- `exchange.py:541-546` — `with_vectors=True` emits `mem.embedding`. **Touched** (vectors from Lance).
- `exchange.py:606-613` — import "with their vectors". **Touched** (writes into Lance via `index_memory`).
- `src/mem_core/storage/exchange_file.py:56-73` — passes `with_vectors` through. **Not touched.**

**Sync path.** §4 cites `sync/pull.py:552-557` and `sync/judge/candidates.py:85-118`; **neither file exists on `lancedb-move`** (`find src -name pull.py -name candidates.py` returns nothing), so no sync site is listed here. When the clusters branch merges, its `index_memory` call passes a vector and is not touched by this amendment.

**Eval**

- `eval/layer4.py:134-135,369` — `memories_vec` MATCH and `room_id` update. **Not touched** (vec0 stays; `room_id` column is eval-local).
- `eval/layer4.py:265,273,300,308` — reads `memories.embedding`. **Touched.**
- `eval/layer6.py:222` — `SELECT memory_id, embedding FROM memories`. **Touched.**
- `eval/spatial_store.py:141-148,259,293,327,397-434` — its **own** `memories`/`memories_vec` DDL with a blob column; archived harness (`§4`). **Not touched** (self-contained schema).
- `eval/adapter_longmemeval.py`, `eval/run_eval.py`, `eval/run_lmes_temporal.py`, `eval/analysis.py`, `eval/judge.py` — provider imports and comments only. **Not touched.**

**Tests that read or assert blobs** (all to be rewritten or kept with a fixture that populates Lance): `tests/mem_core/vector/test_backend_parity.py`, `test_lancedb_recovery.py`, `test_sqlite_vec_index.py`, `test_vec0_equivalence.py`, `test_vector_index.py` (29 blob references in the first two), `tests/mem_core/storage/test_relational_store.py`, `test_migrations.py`, `test_exchange_file.py`, `tests/mem_core/test_exchange.py`, `test_reembed.py`, `test_search.py`, `test_storer.py`, `test_wiring.py`, `tests/mem_cli/test_backend_integration.py`.

### 10.8 Doc statements this amendment makes stale (for L6)

- `docs/stack.md:72` — "SQLite is authoritative for verbatim text, stored embeddings" → text only.
- `docs/stack.md:88` — "the stored embeddings; model or dimension changes still use `re-embed`" → vectors live in Lance.
- `README.md:28` — "stored with its embedding"; `README.md:117` — "holds the canonical memories, embeddings".
- `README.md:38-41` and this plan §1.1, §3.4, §4 (dim-change row), §6 ("rebuildable from canonical SQLite") — restated by this section.

---

## 11. Amendment: default restored to sqlite engines (owner decision 2026-12-20)

**Owner decision.** The default flips back to the original engines — `vector_index.backend: sqlite_vec` + `lexical_index.backend: fts5` in the bundled `settings.yaml` (segment L7). LanceDB becomes the opt-in retrieval backend: set BOTH keys to `lancedb` (instance YAML, or the `DYNACONF_VECTOR_INDEX__BACKEND=lancedb` + `DYNACONF_LEXICAL_INDEX__BACKEND=lancedb` env pair for CLI/MCP). The L5 flip (§5) is reverted at the engine-selection layer only.

**What does NOT change:** single-copy storage (§10, L5b) stays — vectors live ONLY in the Lance table, which remains the vector store of record under either engine choice; the `exact_scan` retirement, the coupling validator, and the missing-extra typed error are untouched.

**Single-copy extra-requirement consequence:** "default sqlite" does not make the install lighter. The sqlite_vec engine DERIVES its vec0 mirror from the shared Lance table (§10.3), so the `lancedb` extra remains required under EVERY install, and a fresh install without the extra still fails with the explicit `mem-core[lancedb]` error on the default path (pinned by `test_default_missing_extra_fails_without_fallback`; `test_rollback_without_extra_requires_lancedb_too` keeps the composed-path pin).

**Where the env opt-in lives now:** the bundled `settings.yaml` defaults to sqlite_vec/fts5, and the pydantic field defaults AGREE with it (the L5-era two-layer disagreement is resolved); opting in to Lance is the `DYNACONF_` pair above (eval: `eval/run_eval.py --backend lancedb`). README "Choose a retrieval backend" documents the opt-in; the default/rollback CI matrix becomes default/opt-in with the same without-extra skip-not-fail contract.
