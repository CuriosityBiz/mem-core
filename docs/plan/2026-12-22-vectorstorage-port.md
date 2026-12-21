# VectorStorage port — implementation plan

**Date:** 2026-12-22 · **Status:** PLAN, no code in this file. Target branch `nkanish2002/m1-m2-store-matrix`.
Every `path:line` below is that tree @ `a613ef7` unless named. Design data: `docs/plan/2026-12-21-store-index-matrix.md` §3.3/§3.4/§5 @ `33b7b3f`.
Suite at `a613ef7`: 1182 test functions in 53 files, 248 test classes (grep; the brief's "628-class" figure was not reproduced).

## 1. VectorStorage Protocol (`src/mem_core/ports.py`, after `VectorIndex` at `ports.py:218-254`)

```python
VectorRow = tuple[str, str, str, list[float]]  # (memory_id, project, topic_id, vector); scope "" when absent

@runtime_checkable
class VectorStorage(Protocol):
    def has_vectors(self) -> bool: ...          # True when the store carries >= 1 vector
    def declared_dim(self) -> int | None: ...  # schema width record; None when no table
    def read_vectors(self) -> tuple[int, list[VectorRow]]: ...   # (dim, rows); (0, []) when no table
    def write_vectors(self, rows: Iterable[VectorRow], *, replace_all: bool = False) -> int: ...
    def vector_ids(self) -> set[str]: ...
    def recreate_for_dim(self, dim: int) -> None: ...
    def has_scope_columns(self) -> bool: ...    # vec0 only; LanceStorage returns True
```

- `read_vectors` is the tuple shape of both readers today (`sqlite_vec_index.py:1099-1162`, `lancedb_index.py:899-971`): NULL vectors skipped, no table gives `(0, [])`, unit-length `list[float]`.
- `write_vectors` default is **insert-missing** (never overwrite): an id that already carries a vector is left as is, the store of record wins. It returns the count written.
- `replace_all=True` drops and rebuilds the whole table from `rows` in one transaction. `Vec0Storage` supports it (`sqlite_vec_index.py:492-517`). `LanceStorage` refuses it with `VectorIndexError`; a Lance republish is the engine's `_replace` (`lancedb_index.py:459`).
- **Width rule:** if any row must be written and its vector length differs from the store's declared width while the store carries vectors, raise `VectorIndexError` with the re-embed message. A source whose ids the store already carries writes nothing and raises nothing (holds `test_store_matrix.py:645` by construction). Both refusals today are this rule: `sqlite_vec_index.py:570-576`, `lancedb_index.py:403-412`.
- **Transaction rule:** each `write_vectors` call is one `BEGIN IMMEDIATE` with rollback on the store's own connection (`sqlite_vec_index.py:578-611`, `lancedb_index.py:264-278`). A caller never nests it inside the other store's transaction (`sqlite_vec_index.py:469-471`).
- `LanceStorage.write_vectors` reads `content`/scope from `memories` as `lancedb_index.py:728-733` does. An id with no canonical row is skipped, so Lance keeps only canonical rows (`lancedb_index.py:419-423`). A Lance row with a NULL vector receives the vector (the `test_store_matrix.py:709` case).
- **Decision for the referee:** methods are sync. `ports.py:8-9` says every port method is `async def`. These run at startup or inside the adapters' `to_thread` bodies (`sqlite_vec_index.py:769-771`), so async would force a sync-to-async bridge. If refused, step 1 wraps each method in `async def` and nothing else changes.
- Update the `ports.py:1-10` module docstring with the storage exception and the VectorStorage section.

## 2. Move list

New files: `src/mem_core/vector/vec0_storage.py` (`Vec0Storage`), `src/mem_core/vector/lance_storage.py` (`LanceStorage`). Do not name a package `storage`: `mem_core.storage` is the relational store. Both import only `ports`, `types`, `vector/errors`.

**Vec0Storage absorbs** (all in `sqlite_vec_index.py` today):

| Member | Absorbs |
|---|---|
| constructor, `create: bool = True` | connection and pragmas `:212-215`, `_load_vec0` `:103-116`, `_ensure_schema` `:323-348`, `_check_scope_columns` `:307-321` |
| `declared_dim` | `_parse_vec0_dim` `:119-122`, `_vec0_declared_dim` `:265-276` |
| `has_vectors` | `vec0_has_rows` `:1081-1096` (missing file is `False`; an extension load failure is not swallowed, `:1077-1079`) |
| `read_vectors` | `iter_vec0_vectors` `:1132-1162` |
| `write_vectors` insert-missing | `:583-611` (setdefault, `INSERT OR IGNORE`, old-shape two-column path `:602-607`) |
| `write_vectors(replace_all=True)` | `:497-514` (compare is dropped; the caller decides), old-shape rebuild copy `:999-1019` |
| `vector_ids` | `_vector_ids_sync` `:926-929` |
| `recreate_for_dim` | `:955-959` |
| `has_scope_columns` | the `_scope_cols_available` flag: set at `:227`, reset to `True` at `:305`, `:514`, `:958`, `:1026` |

`create=False` opens without running `_ensure_schema`, for use as a feed on a database that may have no vec0 table (`:1139-1140` returns `(0, [])`).

**LanceStorage absorbs** (all in `lancedb_index.py` today): the dependency check and connect `:165-177`, `:192-195`; `_open_existing` `:280-293` with the source-key refusal; `read_vectors` from `iter_lance_vectors` `:932-971` (lazy import, source key `:950-955`, NULL skip `:965-967`); the `existing` map read `:374-379`; `write_vectors` insert-missing and NULL-fill as a `merge_insert("memory_id")` with `when_not_matched_insert_all` only (`:756-761` today also updates matched rows); `vector_ids` `:829-844`; `declared_dim` `:812-818`; `recreate_for_dim` `:884-896`; a `table_exists()` check `:284` for the home-copy directory guard at `sqlite_vec_index.py:549-556`.

**Stays engine-internal:** `LanceDBIndex._snapshot` canonical read and fingerprint (`lancedb_index.py:419-456`), `_synchronize` fast path (`:544-561`), the republish decision (`:594-607`), `_replace` (`:459`), ANN index code, `_index_memory` validation and normalization (`:722-743`). `SqliteVecIndex.synchronize` sequence (`:463-520`), the mirror comparison (`:497-506`), `_reconcile_vec0_dim` (`:278-305`), `_search` (`:644-726`), `index_memory` write order (`:791-872`), `index_path`/`table_name`/`add_overwrite_hook`/`_require_lance_side` (`:357-405`). The factory refusal and config validator stay (`factory.py:57-66`, `config.py:282-311`).

Keep `iter_vec0_vectors`, `vec0_has_rows`, `iter_lance_vectors` as module-level functions that delegate to the storage classes. 14 test sites import them by name (`test_store_matrix.py:364-365`, `test_storer.py:37`, `test_reembed.py:43`, `test_backend_integration.py:29`). Removing them is out of scope; record in `docs/PARKED.md`.

## 3. Composition and integration

Factory order (`factory.py:38-122`), replacing the body from `:67`:

1. Refusal for the lancedb engine under `store="sqlite"` stays first (`:57-66`).
2. Build the **store of record**: `Vec0Storage(db, dim)` under `store="sqlite"`, `LanceStorage(...)` under `store="lance"`. `:memory:` always takes `Vec0Storage` (`sqlite_vec_index.py:222-225`).
3. Build the **other side** only when it can hold vectors. Lance engine: `Vec0Storage(db, create=False)` as the feed only when file-backed and `has_vectors()` (replaces `:84-88`; the `:memory:` rule is `:86`). sqlite_vec engine under `store="lance"`: `LanceStorage` (lazy import, as `:239-260`). sqlite_vec engine under `store="sqlite"`: no Lance object is built at startup; the engine opens `LanceStorage` lazily only if the Lance directory exists (`:549-556` guard moves to the engine, the import stays behind it `:558-561`).
4. Construct the engine with `store` (of record) and `feed` (other side or `None`). `SqliteVecIndex` keeps building both itself when they are not passed, so direct construction in `test_sqlite_vec_index.py` is unchanged.
5. `synchronize()` and close-on-failure as today (`:116-121`).

Startup sequence in the engines, same order as today:

1. Lance store: `_synchronize` (`lancedb_index.py:532-621`). In `_snapshot` the union block `:380-416` becomes `written = self._feed.read_vectors()` then `self._store.write_vectors(rows)`; `union_added = written > 0` keeps the republish trigger at `:606`. The `existing` map comes from `self._store.read_vectors()`.
2. Lance store, vec0 engine: `synchronize` keeps steps (1) Lance reconcile and (2) one read of the store, then replaces the vec0 mirror through `vec0.write_vectors(rows, replace_all=True)` when the ordered lists differ (`sqlite_vec_index.py:471-517`). The sort at `:490` stays.
3. SQLite store: `_reconcile_vec0_dim` (`:451`), then the home copy. `_copy_lance_rows_home` `:522-611` becomes `vec0.write_vectors(lance.read_vectors()[1])` behind the directory guard. The port applies the width rule against the vec0 declared width, which replaces `:570-576`.
4. Engine change with the same store and store change both run only these paths. No engine writes into the non-record side except through `write_vectors`. The engines' own `index_memory` upsert into the store of record is unchanged (`:825-847`, `:756-761`).

The never-overwrite rule is enforced in one place: `write_vectors` computes the missing ids itself from `vector_ids()` and ignores ids that are present. Callers pass full source rows and cannot select ids to overwrite.

## 4. Steps, each one green commit

| # | Commit | Change | New tests | Safety net |
|---|---|---|---|---|
| 1 | `feat(ports): add VectorStorage protocol` | `ports.py` only | `tests/mem_core/vector/test_vector_storage_port.py`: a dict-backed `FakeStorage` passes `isinstance(fake, VectorStorage)` | plus an AST scan that `ports.py` imports no `mem_core.vector` / `mem_core.storage` module (cycle guard) | whole suite; `test_wiring.py` |
| 2 | `refactor(vector): extract Vec0Storage` | `vec0_storage.py`; `sqlite_vec_index.py` holds `self._vec0` and reads scope through `has_scope_columns()` | unit tests on a tmp db: read after write, insert-missing leaves a row untouched, width refusal, replace_all rollback on a forced failure, `has_vectors` with missing file and with a missing table | `test_sqlite_vec_index.py:463-780`, `:1039-1125`; `test_all_sqlite_acceptance.py` |
| 3 | `refactor(vector): extract LanceStorage` | `lance_storage.py`; `lancedb_index.py` union block uses the port | same unit tests on Lance; NULL-row fill; `replace_all` refuses; orphan id skipped | `test_store_matrix.py:350-783`; `test_lancedb_recovery.py:65-392` |
| 4 | `refactor(vector): engines use the storage port` | `_copy_lance_rows_home` body, `rebuild_for_scope` both branches (`:985-1059`), `stored_dim`, `vector_ids`, `recreate_for_dim` call the port | `vec0_has_rows` propagation (below); home copy refuses a width mismatch typed | `test_store_matrix.py:828-1023`; `test_reembed.py`; `test_storer.py` |
| 5 | `refactor(factory): compose store and feed` | `factory.py`, `wiring.py` unchanged unless a type needs it | third-storage openness (below) | `test_vector_config.py:148`; `test_all_sqlite_acceptance.py:58` |
| 6 | `test: extend the lazy-import scan` | test only | see below | n/a |

- **No-extra acceptance guard:** `test_all_sqlite_acceptance.py:58` must pass at every step. The AST scan at `:133-140` lists two modules (`:134-137`); step 6 adds `mem_core/vector/vec0_storage.py`, `mem_core/vector/lance_storage.py`, `mem_core/vector/sqlite_vec_index.py`, `mem_core/vector/lancedb_index.py`. `lance_storage.py` imports `lancedb` inside methods (`:932-938` pattern).
- **Third-storage openness proof:** `FakeStorage` is injected as the feed of a `LanceDBIndex` (needs the extra) and as the Lance-side source of a `SqliteVecIndex` under `store="sqlite"`. Assert the vectors reach the store of record and the mirror derives. The test names no concrete storage class.
- **`vec0_has_rows` propagation test** (reviewer follow-up): drive `build_vector_index` only. Cases: vec0 rows present gives `vec0_db_path` set and the rows published into Lance (`test_store_matrix.py:828` is the end-to-end form); `:memory:` gives no feed; a missing file gives no feed; an extension load failure raises instead of reporting no rows (`sqlite_vec_index.py:1077-1079`, untested today).
- Commits 2 to 5 touch private attributes that tests read: `vec_idx._lance` (`test_all_sqlite_acceptance.py:93`, `test_store_matrix.py:257`, `test_wiring.py:230`, `:447-448`, `test_reembed.py:723-724`) and `vec_idx._scope_cols_available = False` (`test_sqlite_vec_index.py:559`). Update those tests in the same commit as the attribute moves. The `_lance._overwrite_hooks` assertion at `test_wiring.py:448` must still hold after step 5.
- Gate per commit: `pytest tests/mem_core`, `ruff check`, `mypy` strict (`pyproject.toml:48-50`). Steps 3 and 5 also run with the `lancedb` extra installed; steps 2 and 4 run with it absent (`MEM_CORE_REQUIRE_LANCEDB`, `test_lancedb_recovery.py:40-44`).

## 5. Risks and referee checklist

- **Import cycle.** Today each adapter imports the other lazily (`sqlite_vec_index.py:240`, `:465`, `:561`, `:1032`; `lancedb_index.py:395`). After the move, storage modules import nothing from the engines, and engines import storage modules. `lance_storage` is imported lazily from `sqlite_vec_index.py` and from the factory only.
- **Lazy imports in the all-sqlite path.** `wiring.py:28-31` imports `lancedb_index` at module level inside `try`. Do not add a module-level storage import there. Any `lance_storage` import in `sqlite_vec_index.py` or `vec0_storage.py` stays inside a function.
- **Scope flag semantics.** The flag means "this vec0 table has the scope columns", not "the store is new". Two copies would drift when `recreate_for_dim` resets it (`:958`). One owner: `Vec0Storage`. `_search` keeps the JOIN fallback when it is `False` (`:686-709`).
- **Feed construction side effect.** `Vec0Storage(db)` with `create=True` creates `memories_vec` (`:226`). As a feed on a Lance-only database it must use `create=False`, or the "no vec0 table" state disappears and `test_store_matrix.py` standalone cases change meaning.
- **Double-buffered mirrors.** Under `store="lance"` the vec0 table is a mirror. A feed must never be set on that path, or the mirror would publish back into Lance and a dropped Lance row would return. The factory sets a feed only on the lancedb engine (`factory.py:67`). Mirror derivation stays `replace_all`, never insert-missing (`:416-417` drops rows Lance does not carry).
- **Transaction nesting.** A copy is read source (no transaction), then write target (one transaction). The Lance reconcile runs before the vec0 write (`:469-471`); keep that order in step 4. `write_vectors` is never called inside the other store's open transaction.
- **One `:memory:` connection.** `sqlite3.connect(":memory:")` twice gives two different databases. The `SqliteVecIndex` engine searches on the connection `Vec0Storage` opened (`:212-215`, search `:644-726`); `read_vectors` opens a private connection only for file paths (`:1132-1133`). `has_vectors` on a `:memory:` store reads its own connection and never resolves a path.
- **Store switch writes nothing when nothing is missing.** An engine change under the same store passes the same ids; `write_vectors` returns 0. Pin it with a spy `FakeStorage` (step 1 fake, `wraps` pattern) so the copy-first path cannot become a per-startup rewrite.
- **NULL rows.** Lance content-only rows must take a vector from a feed (`lancedb_index.py:375-379` reads only non-NULL into `existing`). `LanceStorage.write_vectors` must update a matched row when its vector is NULL and never when it is non-NULL.

Referee checklist:

1. `ports.py` imports no engine module; `VectorStorage` is the only addition with tests.
2. No engine module contains a vec0 `INSERT`/`DROP TABLE memories_vec` or a Lance `merge_insert` outside its own `index_memory` and `_replace`.
3. `grep -n "lancedb" src/mem_core/vector/vec0_storage.py` is empty; the AST scan passes with the four modules.
4. `test_all_sqlite_acceptance.py:58` and `test_lancedb_recovery.py:85` pass with the extra absent.
5. `test_store_matrix.py` passes unchanged in its assertions: E→A, A→E, B→E, E→B, round trip B-E-B (`:350-1023`).
6. Width refusals are raised only by `write_vectors`; the two old message sites (`:570-576`, `:403-412`) are gone or delegate.
7. Each commit is green on its own; no commit mixes a move with a behaviour change.
8. `rg -n "INSERT (OR REPLACE |OR IGNORE )?INTO memories_vec|merge_insert\(" src/mem_core` hits only `vec0_storage.py`, `lance_storage.py`, and the engine `index_memory` upsert until step 4; after step 4 the engines hit only through the port.
9. The in-memory engine still answers after an index (`:memory:` build, index, search, same process).

---

## Addendum — execution (2026-12-22, coordinator rulings and deviations)

- **Ruling, sync vs async:** the port methods are `async def` (`has_vectors`, `declared_dim`, `read_vectors`, `write_vectors`, `vector_ids`, `recreate_for_dim`, `has_scope_columns`), per `ports.py` house convention. The adapters keep their sync IO in `*_sync` twins with the same body and call those from code already running under `asyncio.to_thread`; a storage with no twin is driven through `asyncio.run` (`_storage_call`, `lancedb_index.py`, `sqlite_vec_index.py`). Semantics preserved, convention preserved. Section 1's "sync" text above is superseded.
- **Ruling, test count:** 1182 is the collected total across `tests/` (eval included); 628 is the CI-scoped PASSED count (`--ignore=tests/eval`, coverage floor). Both are correct; no discrepancy.
- **Deviation, composition (§3 step 2-4):** the Lance engine builds its own `LanceStorage` inside `LanceDBIndex.__init__`, because the storage shares the engine's write guard, lock and canonical connection. The factory injects only the feed (`feed=`). `SqliteVecIndex` still composes the Lance engine under `store="lance"` when none is passed, so direct construction is unchanged.
- **Deviation, Lance write:** `LanceStorage.write_vectors` publishes through `merge_insert(...).when_not_matched_insert_all()`; a content-only (NULL vector) row is deleted and re-inserted with its vector, since the builder cannot update matched rows conditionally.
- **Deviation, mirror transaction:** the vec0 mirror compare (`synchronize`, store="lance") now reads outside the write and calls `write_vectors(replace_all=True)` as one transaction. The single-writer rule covers the gap.
- **Shims kept:** `iter_vec0_vectors`, `vec0_has_rows`, `iter_lance_vectors`, `_load_vec0` remain as delegating functions for existing callers (14 test sites). Removal is parked.
