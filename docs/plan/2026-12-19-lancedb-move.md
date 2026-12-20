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
| Palace/sync state (`<checkout>.sync.json`, design.md §15) | JSON file | **Unchanged.** |
| Vector leg (ANN/KNN) | sqlite-vec `vec0` default; LanceDB opt-in, exact L2 only (`lancedb_index.py:326-329`) | **LanceDB.** Default search stays exact (flat); an ANN index is opt-in (§3.3). |
| Lexical leg (BM25) | SQLite FTS5 `memories_fts` + triggers (`fts5_index.py:95-135`) | **LanceDB native FTS** on a `content` column of the same Lance table, configured to match FTS5's tokenizer defaults as closely as it can (§3.2). |
| Fusion (RRF, k=61) | `fusion/rrf_fusion.py` | **Unchanged — ours** (§3.1). |
| Plumbing: `search.py`, `LocalSearch.search` signature, `ExplanationRecord` | `search.py:241-249`, `types.py:106-135` | **Unchanged.** |

The `memory_id` stays `sha256(content)` and is the join key in the Lance table (`lancedb_index.py:209-215`); nothing in the identity model moves.

### 1.2 Non-goals

- Moving canonical storage to Lance. The palaces plan's risk row already assumes the canonical store stays SQLite (`2026-12-13-palaces.md:474`); issue #15's "full integration" is **not** this plan.
- Changing ranking semantics: RRF constant, per-leg k = 2×top-k (`search.py:121`), tie-breaks.
- Reranking, dedup collapsing, or any recall change (each needs its own evaluation run, `2026-12-13-palaces.md:456`).
- Removing sqlite-vec or FTS5 code in this phase; they stay as the rollback path (§6, segment L6 only retires the *default*).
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
| `memory_id` identity | `sha256(content)`, `2026-12-13-palaces.md:26`; Lance key `lancedb_index.py:209` | unchanged; Lance `memory_id` column remains the join key |
| `ExplanationRecord` shape | `types.py:106-135`, `rrf_fusion.py:15-27` | unchanged, because fusion is ours (§3.1) |
| Search API signature | `search.py:241-249` | unchanged |
| RRF k=61, per-leg 2×top-k, tie-break | `settings.yaml:82-83`, `config.py:98-105`, `test_rrf_fusion.py:31,208`, `search.py:121` | unchanged |
| fts5_escape behaviour | `fts5_index.py:54-88`, tests `test_fts5_index.py:157-178` | helper unchanged and reused as the query normalizer for the Lance leg |

**Palace / sync path — verified, it does touch the vector layer.** Three call sites:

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

**Sizing:** each segment names at most two substantive source files plus their tests, per the palaces plan's worker sizing (`2026-12-13-palaces.md:334`). `lancedb_index.py` is already 475 lines; L2 must not grow it past ~700 — the FTS upkeep belongs in the new lexical module.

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
**Notes:** sqlite-vec and FTS5 are **not removed** here; they are the rollback path.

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
| A second derived store beside SQLite: extra directory `<db>.lancedb` (`lancedb_index.py:80`), more files to back up/exclude; no shared transaction with SQLite | unchanged from today's opt-in (`stack.md:77-80`): rebuildable from canonical SQLite, never synced, never in a palace |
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
3. **Drop sqlite-vec/FTS5 later?** This plan keeps them as the rollback path. Retiring them is a separate phase with its own migration and is not proposed here.
4. **ANN.** Agree that flat exact stays the default and ANN is a quality-gated opt-in? If you want ANN on by default, L4 must first add a real-embedding recall bench (the existing ANN numbers are random-vector, `RESULTS.md:427-428`).
5. **tantivy row in stack.md** — remove it, since 0.42.1 FTS is native and `use_tantivy=True` raises?

## 9. Activation (on approval)

- `docs/plan/ACTIVE.md` → this file; `/seg L1` is the first runnable segment.
- Base branch: whatever branch the owner designates; nothing here depends on the palaces branch beyond the call sites listed in §4.
- Out-of-scope discoveries go to `docs/PARKED.md`.
