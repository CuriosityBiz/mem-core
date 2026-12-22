"""Store x engine matrix parity — the shipped cells answer identically.

Plan 2026-12-21 §3.5 (matrix parity skeleton): build each SHIPPED cell
over the same deterministic corpus and assert the vector search results
are identical across the engine choices:

* cell A — ``store=lance`` + ``sqlite_vec`` + ``fts5`` (needs extra:
  the vec0 mirror derives from the Lance table, plan §10.3);
* cell B — ``store=lance`` + ``lancedb`` + ``lancedb`` (needs extra);
* cell C — ``store=lance`` + ``sqlite_vec`` + ``lancedb`` (needs extra;
  the Lance FTS leg reads the Lance side composed inside SqliteVecIndex,
  wired in M4, plan §M4);
* cell D — ``store=lance`` + ``lancedb`` + ``fts5`` (needs extra);
* cell E — ``store=sqlite`` + ``sqlite_vec`` + ``fts5`` (the shipped
  all-sqlite default — needs NO extra).

Cells F/G/H are rejected by the config matrix (typed errors, pinned in
tests/mem_core/test_wiring.py).

The parity surface is the VECTOR leg: with flat exact search on every
engine, the ranked ``memory_id`` list must be identical across cells
(the score-level bit-identity gate lives in ``test_vec0_equivalence``).
The LEXICAL legs are not compared across engines — FTS5 and Lance
native FTS tokenize differently; each cell's lexical leg is asserted to
answer, not to match.

Gating: cells A/B/C/D need the ``lancedb`` extra (skip locally without
it, hard-fail under ``MEM_CORE_REQUIRE_LANCEDB=1`` — the
``test_backend_parity`` pattern).  Cell E never needs the extra and its
standalone test runs on both CI legs.
"""

from __future__ import annotations

import asyncio
import importlib.util
import math
import os
import random
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import sqlite_vec  # type: ignore[import-untyped]

from mem_core import config
from mem_core.config import load_settings
from mem_core.storage.relational_store import RelationalStore
from mem_core.types import Memory, Scope
from mem_core.wiring import build_store

DIM = 16
CORPUS_SIZE = 6


def _require_lance() -> None:
    """Skip optional tests locally, but fail a required-Lance CI environment."""
    if importlib.util.find_spec("lancedb") is None:
        if os.environ.get("MEM_CORE_REQUIRE_LANCEDB") == "1":
            pytest.fail("LanceDB tests require the installed lancedb extra")
        pytest.skip("Install the lancedb extra to run the Lance-store cells")


@dataclass(frozen=True)
class Cell:
    """One shipped cell of the store x engine matrix (plan §1.2)."""

    name: str
    store: str
    vector_backend: str
    lexical_backend: str
    needs_extra: bool


CELLS: tuple[Cell, ...] = (
    Cell("A", "lance", "sqlite_vec", "fts5", True),
    Cell("B", "lance", "lancedb", "lancedb", True),
    Cell("C", "lance", "sqlite_vec", "lancedb", True),
    Cell("D", "lance", "lancedb", "fts5", True),
    Cell("E", "sqlite", "sqlite_vec", "fts5", False),
)

_SETTINGS_TEMPLATE = """\
presets:
  test:
    model_id: fake
    dim: {dim}
    window_tokens: 512
    query_prefix: ''
active_preset: test
batch_size: 32
cache_dir: '~/.cache/mem-core-test'
fusion:
  k: 61
retrieval:
  k: 3
  fetch_max_chars: 2048
window_policy: full
chunk_cap: 8192
source_topics: {{}}
default_topic: uncategorized
vector_index:
  store: {store}
  backend: {vector_backend}
  lancedb_path: ''
  lancedb_table: memories
lexical_index:
  backend: {lexical_backend}
"""


def _corpus() -> list[tuple[str, str, list[float]]]:
    """Deterministic corpus: (memory_id, project, unit vector).

    Seeded Gaussians, L2-normalized — no two vectors are equidistant,
    so the top-k ordering is total (parity compares exact id lists).
    """
    rng = random.Random(20261221)
    records: list[tuple[str, str, list[float]]] = []
    for i in range(CORPUS_SIZE):
        vec = [rng.gauss(0, 1) for _ in range(DIM)]
        norm = math.sqrt(sum(v * v for v in vec))
        unit = [v / norm for v in vec] if norm else [0.0] * DIM
        project = "p1" if i % 2 == 0 else "p2"
        records.append((f"m{i}", project, unit))
    return records


def _query_vectors() -> list[tuple[str, list[float], Scope | None]]:
    """Deterministic queries: (label, vector, scope)."""
    rng = random.Random(7)
    corpus = _corpus()
    queries: list[tuple[str, list[float], Scope | None]] = [
        # A stored vector — its own memory must rank first.
        ("self", corpus[2][2], None),
        # An unscoped fresh query.
        ("fresh", [rng.gauss(0, 1) for _ in range(DIM)], None),
        # Scoped query inside p1.
        ("scoped-p1", [rng.gauss(0, 1) for _ in range(DIM)], Scope(project="p1")),
    ]
    return queries


def _use_cell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cell: Cell) -> None:
    """Make the cell's instance YAML the active settings for this test."""
    for name in list(os.environ):
        if name.startswith(("DYNACONF_VECTOR_INDEX", "DYNACONF_LEXICAL_INDEX")):
            monkeypatch.delenv(name)
    settings_path = tmp_path / f"settings-{cell.name}.yaml"
    settings_path.write_text(
        _SETTINGS_TEMPLATE.format(
            dim=DIM,
            store=cell.store,
            vector_backend=cell.vector_backend,
            lexical_backend=cell.lexical_backend,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "_settings", load_settings(settings_path))


def _build_cell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cell: Cell) -> Any:
    """Build the cell's fully-wired store and seed the deterministic corpus."""
    _use_cell(tmp_path, monkeypatch, cell)
    db = tmp_path / f"matrix-{cell.name}.db"
    store, vec_idx, lex_idx = build_store(db, DIM)
    try:
        asyncio.run(store.upsert_topic("t1", "p1", "Project one"))
        asyncio.run(store.upsert_topic("t2", "p2", "Project two"))
        for memory_id, project, unit in _corpus():
            word = "alpha" if project == "p1" else "beta"
            memory = Memory(
                memory_id=memory_id,
                project=project,
                topic_id="t1" if project == "p1" else "t2",
                content=f"content {memory_id} about {word}",
                embedding=unit,
                idempotency_key=f"idem-{memory_id}",
                embedding_model_id="fake-0",
            )
            asyncio.run(store.append(memory))
            asyncio.run(
                vec_idx.index_memory(
                    memory_id, unit, project=project, topic_id=memory.topic_id
                )
            )
        return store, vec_idx, lex_idx
    except Exception:
        vec_idx.close()
        lex_idx.close()
        store.close()
        raise


def _search_ids(store: RelationalStore) -> list[tuple[str, list[str]]]:
    """(query label, ranked memory_id list) for every deterministic query."""
    results: list[tuple[str, list[str]]] = []
    for label, vector, scope in _query_vectors():
        hits = asyncio.run(store.search_vectors(vector, k=3, scope=scope))
        results.append((label, [h.memory_id for h in hits]))
    return results


def test_shipped_cells_answer_identically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Vector search results are identical across the shipped cells.

    Same corpus, same queries, five cells (A/B/C/D on the Lance store,
    E on the all-sqlite store): the ranked ``memory_id`` list must
    match everywhere — the store and engine axes do not change what a
    search returns (plan 2026-12-21 §3.5).
    """
    for cell in CELLS:
        if cell.needs_extra:
            _require_lance()
    results: dict[str, list[tuple[str, list[str]]]] = {}
    for cell in CELLS:
        built = _build_cell(tmp_path, monkeypatch, cell)
        try:
            results[cell.name] = _search_ids(built[0])
            # Every cell's lexical leg answers (engine-only, store-agnostic).
            hits = asyncio.run(built[0].search_lexical("alpha", k=3))
            assert hits, f"cell {cell.name}: lexical leg returned nothing"
        finally:
            built[1].close()
            built[2].close()
            built[0].close()
    reference = results["E"]
    for name, got in results.items():
        assert got == reference, f"cell {name} diverges from cell E: {got}"
    # The self-query (corpus[2] = m2) ranks its own memory first in every
    # cell — the parity reference is anchored, not just mutually equal.
    for name, rows in results.items():
        assert rows[0][0] == "self" and rows[0][1][0] == "m2", (
            f"cell {name}: self-query did not rank its own memory first"
        )


def test_cell_e_stands_alone_without_the_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cell E builds, seeds and answers with no Lance involvement.

    Runs on both CI legs: the all-sqlite cell never composes a Lance
    side, so this test needs no extra and creates no ``.lancedb``
    directory (plan 2026-12-21 §M2).
    """
    cell = CELLS[-1]
    assert cell.name == "E" and cell.store == "sqlite"
    built = _build_cell(tmp_path, monkeypatch, cell)
    try:
        store, vec_idx, _lex = built
        assert vec_idx._store == "sqlite"
        assert vec_idx._lance is None
        assert not Path(f"{tmp_path / 'matrix-E.db'}.lancedb").exists()
        rows = _search_ids(store)
        assert rows[0][1][0] == "m2"  # the self-query's own memory
        assert "m2" in rows[2][1]  # scoped query inside p1 keeps m2
    finally:
        built[1].close()
        built[2].close()
        built[0].close()


# ---------------------------------------------------------------------------
# Store-switch rule (plan 2026-12-21 §3.4) — both directions
# ---------------------------------------------------------------------------


def _build_store_for(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    store: str,
    db_name: str,
    vector_backend: str = "sqlite_vec",
    lexical_backend: str = "fts5",
) -> Any:
    """build_store on a fixed db name under selectable engines.

    The defaults keep the cell-A/E engine pair (sqlite_vec + fts5) so
    the store axis is the variable under test and the switch is the only
    change; the Lance-engine cells (B/D) pass ``vector_backend=
    "lancedb"``.
    """
    for name in list(os.environ):
        if name.startswith(("DYNACONF_VECTOR_INDEX", "DYNACONF_LEXICAL_INDEX")):
            monkeypatch.delenv(name)
    settings_path = tmp_path / f"settings-{db_name}.yaml"
    settings_path.write_text(
        _SETTINGS_TEMPLATE.format(
            dim=DIM,
            store=store,
            vector_backend=vector_backend,
            lexical_backend=lexical_backend,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "_settings", load_settings(settings_path))
    return build_store(tmp_path / db_name, DIM)


def _append_and_index(
    store: RelationalStore,
    vec_idx: Any,
    memory_id: str,
    project: str,
    unit: list[float],
) -> None:
    """Canonical append + vector index for one memory."""
    memory = Memory(
        memory_id=memory_id,
        project=project,
        topic_id="t1" if project == "p1" else "t2",
        content=f"content {memory_id}",
        embedding=unit,
        idempotency_key=f"idem-{memory_id}",
        embedding_model_id="fake-0",
    )
    asyncio.run(store.append(memory))
    asyncio.run(
        vec_idx.index_memory(memory_id, unit, project=project, topic_id=memory.topic_id)
    )


def _seed_topics(store: RelationalStore) -> None:
    """Create the corpus's two topics (FK anchors for memories)."""
    asyncio.run(store.upsert_topic("t1", "p1", "Project one"))
    asyncio.run(store.upsert_topic("t2", "p2", "Project two"))


def _seed_corpus(store: RelationalStore, vec_idx: Any) -> None:
    """Seed the deterministic corpus: canonical rows + their vectors."""
    _seed_topics(store)
    for memory_id, project, unit in _corpus():
        _append_and_index(store, vec_idx, memory_id, project, unit)


def _extra_vector(seed: int) -> list[float]:
    """Deterministic unit vector outside the shared corpus."""
    rng = random.Random(seed)
    vec = [rng.gauss(0, 1) for _ in range(DIM)]
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm else [0.0] * DIM


def test_switch_e_to_a_builds_lance_from_vec0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§3.4 store switches in both directions: copy-first; rows not yet
    known to the target store are published from the source on switch
    (a switch never deletes a vector; re-embed only for dim changes),
    with NO model call (the vectors already exist), and idempotently
    (a second startup reconciles normally).  The E→A publish, the A→E
    return (vec0 already holds the mirror — nothing copied), a
    post-switch ingest on each store, and the union-fill switch back
    after an ingest taken on the vec0 store are all asserted here
    (§3.5 A↔E).
    """
    from mem_core.embedding.fake_provider import FakeEmbedder
    from mem_core.vector.lancedb_index import iter_lance_vectors
    from mem_core.vector.sqlite_vec_index import iter_vec0_vectors

    _require_lance()
    db = "matrix-switch.db"

    # No-model-call guard: the switch path copies stored vectors; any
    # reach for a provider fails the test (re-embed is an explicit user
    # action, plan §3.4 — "re-embed only if dims differ").
    def _no_model_call(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("model call during the store switch")

    monkeypatch.setattr(FakeEmbedder, "embed", _no_model_call)
    monkeypatch.setattr(FakeEmbedder, "embed_query", _no_model_call)

    query = _query_vectors()[0][1]  # the "self" query

    # Phase 1 — cell E: ingest under the all-sqlite store.
    store, vec_idx, lex_idx = _build_store_for(
        tmp_path, monkeypatch, store="sqlite", db_name=db
    )
    try:
        _seed_corpus(store, vec_idx)
        pre_ids = asyncio.run(vec_idx.vector_ids())
        pre_hits = [h.memory_id for h in asyncio.run(vec_idx.search(query, k=3))]
        assert pre_ids and pre_hits
    finally:
        lex_idx.close()
        vec_idx.close()
        store.close()

    # Phase 2 — the switch: reopen under store='lance'.  build_store
    # synchronizes at startup (the factory default) — the publish runs.
    store2, vec2, lex2 = _build_store_for(
        tmp_path, monkeypatch, store="lance", db_name=db
    )
    try:
        vec0_dim, vec0_rows = iter_vec0_vectors(tmp_path / db)
        lance_dim, lance_rows = iter_lance_vectors(tmp_path / db)
        assert lance_dim == DIM and vec0_dim == DIM
        # Lance BUILT from the vec0 rows: same ids, bit-equal vectors.
        assert len(lance_rows) == CORPUS_SIZE
        assert {r[0] for r in lance_rows} == {r[0] for r in vec0_rows}
        assert {r[0]: r[3] for r in lance_rows} == {r[0]: r[3] for r in vec0_rows}
        # A query returns the same ids as under the vec0 store.
        hits = [h.memory_id for h in asyncio.run(vec2.search(query, k=3))]
        assert hits == pre_hits
        # Idempotent: a second startup reconciles normally — the
        # authority already switched; nothing re-published, nothing lost.
        vec2.synchronize()
        _, lance_rows2 = iter_lance_vectors(tmp_path / db)
        assert {r[0]: r[3] for r in lance_rows2} == {r[0]: r[3] for r in lance_rows}
        # 🟡 Post-switch ingest under the no-model-call patch: indexing
        # while the database runs on the Lance store needs no model call
        # either (the vector is given) and lands in BOTH stores — and
        # survives the next reconcile as a canonical row.
        ingest_vec = _extra_vector(99)
        _append_and_index(store2, vec2, "m-ingest", "p1", ingest_vec)
        vec2.synchronize()
        _, lance_rows3 = iter_lance_vectors(tmp_path / db)
        assert "m-ingest" in {r[0] for r in lance_rows3}
        assert "m-ingest" in asyncio.run(vec2.vector_ids())
        ingest_hits = asyncio.run(vec2.search(ingest_vec, k=3))
        assert ingest_hits[0].memory_id == "m-ingest"
    finally:
        lex2.close()
        vec2.close()
        store2.close()

    # Phase 3 — the A→E return leg: vec0 already holds the mirror;
    # nothing is copied, the Lance directory stays a derived cache.
    # Then ingest a NEW memory on the vec0 store: its vector will exist
    # in vec0 but NOT in the Lance table when the next switch runs.
    store3, vec3, lex3 = _build_store_for(
        tmp_path, monkeypatch, store="sqlite", db_name=db
    )
    try:
        assert asyncio.run(vec3.vector_ids()) == pre_ids | {"m-ingest"}
        hits3 = [h.memory_id for h in asyncio.run(vec3.search(query, k=3))]
        assert hits3 == pre_hits
        m6_vec = _extra_vector(123)
        _append_and_index(store3, vec3, "m6", "p1", m6_vec)
    finally:
        lex3.close()
        vec3.close()
        store3.close()

    # Phase 4 — the switch back under store='lance': the UNION fill
    # publishes m6 (in vec0, not yet in the table) — the old
    # empty-table-only guard lost such vectors from BOTH stores; the
    # switch now never deletes one (plan 2026-12-21 §3.4).
    store4, vec4, lex4 = _build_store_for(
        tmp_path, monkeypatch, store="lance", db_name=db
    )
    try:
        _, vec0_rows4 = iter_vec0_vectors(tmp_path / db)
        _, lance_rows4 = iter_lance_vectors(tmp_path / db)
        assert {r[0] for r in lance_rows4} == pre_ids | {"m-ingest", "m6"}
        vec0_by_id = {r[0]: r[3] for r in vec0_rows4}
        assert {r[0]: r[3] for r in lance_rows4} == vec0_by_id
        m6_hits = [h.memory_id for h in asyncio.run(vec4.search(m6_vec, k=3))]
        assert m6_hits[0] == "m6"
        hits4 = [h.memory_id for h in asyncio.run(vec4.search(query, k=3))]
        assert hits4 == pre_hits
        vec4.synchronize()  # idempotent: nothing re-published, nothing lost
        _, lance_rows5 = iter_lance_vectors(tmp_path / db)
        assert {r[0]: r[3] for r in lance_rows5} == {r[0]: r[3] for r in lance_rows4}
    finally:
        lex4.close()
        vec4.close()
        store4.close()
    assert (tmp_path / f"{db}.lancedb").exists()


def test_switch_e_to_a_dim_mismatch_refuses_typed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§3.4: dims differ → the publish cannot happen.  The first
    store='lance' startup refuses with the re-embed contract instead of
    mixing widths or silently NULLing the vec0 vectors — and the vec0
    store survives the refusal intact.
    """
    from mem_core.vector.errors import VectorIndexError
    from mem_core.vector.sqlite_vec_index import SqliteVecIndex

    _require_lance()
    db = tmp_path / "matrix-switch-dim.db"
    vec = SqliteVecIndex(str(db), dim=DIM, store="sqlite")
    try:
        asyncio.run(vec.index_memory("m1", [0.1] * DIM, project="p1", topic_id="t1"))
    finally:
        vec.close()

    other_dim = DIM + 8
    vec2 = SqliteVecIndex(str(db), dim=other_dim, store="lance")
    try:
        with pytest.raises(VectorIndexError, match="re-embed"):
            vec2.synchronize()
    finally:
        vec2.close()

    # The vec0 store survived the refusal.
    vec3 = SqliteVecIndex(str(db), dim=DIM, store="sqlite")
    try:
        assert asyncio.run(vec3.vector_ids()) == {"m1"}
    finally:
        vec3.close()


def test_switch_union_fills_ids_missing_from_lance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reviewer FAIL scenario, pinned: a 5-row Lance store spends a
    phase on the vec0 store, the sixth memory is ingested THERE, and
    the switch back to store='lance' must publish it.  The vector was
    in vec0 but NOT in the table; the old empty-table-only guard
    published it NULL and the re-derive then dropped it from BOTH
    stores.  A config switch never deletes a vector
    (plan 2026-12-21 §3.4).
    """
    from mem_core.vector.lancedb_index import iter_lance_vectors
    from mem_core.vector.sqlite_vec_index import iter_vec0_vectors

    _require_lance()
    db = "union-fill.db"
    corpus = _corpus()

    # Phase A: five rows on the Lance store.
    store, vec_idx, lex_idx = _build_store_for(
        tmp_path, monkeypatch, store="lance", db_name=db
    )
    try:
        _seed_topics(store)
        for memory_id, project, unit in corpus[:5]:
            _append_and_index(store, vec_idx, memory_id, project, unit)
    finally:
        lex_idx.close()
        vec_idx.close()
        store.close()

    # Phase E: the sixth memory is ingested on the vec0 store.
    store2, vec2, lex2 = _build_store_for(
        tmp_path, monkeypatch, store="sqlite", db_name=db
    )
    try:
        _append_and_index(store2, vec2, *corpus[5])
    finally:
        lex2.close()
        vec2.close()
        store2.close()

    # Phase A': the switch back — m5 must be in the table with the real
    # vec0 vector, and every id must survive.
    store3, vec3, lex3 = _build_store_for(
        tmp_path, monkeypatch, store="lance", db_name=db
    )
    try:
        _, vec0_rows = iter_vec0_vectors(tmp_path / db)
        _, lance_rows = iter_lance_vectors(tmp_path / db)
        assert {r[0] for r in lance_rows} == {r[0] for r in vec0_rows}
        assert {r[0]: r[3] for r in lance_rows} == {r[0]: r[3] for r in vec0_rows}
        assert len(lance_rows) == 6
    finally:
        lex3.close()
        vec3.close()
        store3.close()


def test_switch_union_never_overwrites_lance_vectors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The union fills MISSING ids only: a vec0 row that diverges from
    the table for an id the table already carries must NOT replace the
    Lance vector (the table's own vectors stay authoritative), and the
    vec0 mirror then follows the source of record — the divergence
    heals on the same startup.
    """
    import sqlite_vec

    from mem_core.vector.lancedb_index import iter_lance_vectors
    from mem_core.vector.sqlite_vec_index import iter_vec0_vectors

    _require_lance()
    db = "union-nooverwrite.db"
    corpus = _corpus()
    m0_id, m0_project, m0_unit = corpus[0]
    m1_id, m1_project, m1_unit = corpus[1]

    # Phase A: two rows on the Lance store.
    store, vec_idx, lex_idx = _build_store_for(
        tmp_path, monkeypatch, store="lance", db_name=db
    )
    try:
        _seed_topics(store)
        _append_and_index(store, vec_idx, m0_id, m0_project, m0_unit)
        _append_and_index(store, vec_idx, m1_id, m1_project, m1_unit)
        _, lance_before = iter_lance_vectors(tmp_path / db)
        lance_m0 = next(r[3] for r in lance_before if r[0] == m0_id)
    finally:
        lex_idx.close()
        vec_idx.close()
        store.close()

    # Phase E: diverge m0's vec0 row with a different vector — the
    # table keeps the authoritative one.
    store2, vec2, lex2 = _build_store_for(
        tmp_path, monkeypatch, store="sqlite", db_name=db
    )
    try:
        diverged = _extra_vector(555)
        blob = sqlite_vec.serialize_float32(diverged)
        vec2._conn.execute("DELETE FROM memories_vec WHERE memory_id = ?", (m0_id,))
        vec2._conn.execute(
            "INSERT OR REPLACE INTO memories_vec "
            "(memory_id, embedding, project, topic_id) VALUES (?, ?, ?, ?)",
            (m0_id, blob, m0_project, "t1"),
        )
        vec2._conn.commit()
    finally:
        lex2.close()
        vec2.close()
        store2.close()

    # Phase A': the switch back — Lance keeps its vector; vec0 follows
    # the source of record (the divergence heals).
    store3, vec3, lex3 = _build_store_for(
        tmp_path, monkeypatch, store="lance", db_name=db
    )
    try:
        _, lance_after = iter_lance_vectors(tmp_path / db)
        lance_m0_after = next(r[3] for r in lance_after if r[0] == m0_id)
        assert lance_m0_after == lance_m0  # NOT the diverged vector
        _, vec0_after = iter_vec0_vectors(tmp_path / db)
        vec0_m0 = next(r[3] for r in vec0_after if r[0] == m0_id)
        assert vec0_m0 == lance_m0  # the mirror healed
    finally:
        lex3.close()
        vec3.close()
        store3.close()


def test_switch_union_stale_dim_vec0_does_not_block_self_heal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mixed-width refusal guards PUBLISHING: a stale vec0 at a
    different width whose ids the table already carries publishes
    nothing, so the refusal must not fire — the reconcile then
    re-derives vec0 at the configured width on the same startup.
    """
    import sqlite_vec

    from mem_core.vector.sqlite_vec_index import _load_vec0

    _require_lance()
    db = "stale-dim.db"
    corpus = _corpus()

    # Phase A: two rows on the Lance store.
    store, vec_idx, lex_idx = _build_store_for(
        tmp_path, monkeypatch, store="lance", db_name=db
    )
    try:
        _seed_topics(store)
        for memory_id, project, unit in corpus[:2]:
            _append_and_index(store, vec_idx, memory_id, project, unit)
    finally:
        lex_idx.close()
        vec_idx.close()
        store.close()

    # Degrade vec0 to a different declared width, same ids.
    stale_dim = DIM + 8
    conn = sqlite3.connect(str(tmp_path / db))
    _load_vec0(conn)
    conn.execute("DROP TABLE memories_vec")
    conn.execute(
        "CREATE VIRTUAL TABLE memories_vec USING vec0 ("
        f"memory_id TEXT PRIMARY KEY, embedding float[{stale_dim}], "
        "project TEXT, topic_id TEXT)"
    )
    wide = [0.0] * stale_dim
    wide[0] = 1.0
    wide_blob = sqlite_vec.serialize_float32(wide)
    for memory_id, project, _unit in corpus[:2]:
        conn.execute(
            "INSERT OR REPLACE INTO memories_vec "
            "(memory_id, embedding, project, topic_id) VALUES (?, ?, ?, ?)",
            (memory_id, wide_blob, project, "t1"),
        )
    conn.commit()
    conn.close()

    # Phase A': the switch must NOT refuse — vec0 re-derives at DIM.
    store2, vec2, lex2 = _build_store_for(
        tmp_path, monkeypatch, store="lance", db_name=db
    )
    try:
        assert vec2._vec0_declared_dim() == DIM
        assert asyncio.run(vec2.vector_ids()) == {r[0] for r in corpus[:2]}
    finally:
        lex2.close()
        vec2.close()
        store2.close()


def test_union_fill_triggers_replace_for_null_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round-3 reviewer yellow, pinned: the replace must fire on a union
    fill even when fingerprint and row count are unchanged.

    Scenario — no memory-row change anywhere: a canonical memory is
    appended WITHOUT its vector (the crash gap), so the Lance table
    carries a content-only NULL row; vec0 later gains the real vector
    (a direct vec0 write — the mirror-side arrival); the next startup's
    union fill computes the vector, but the fingerprint (identity/
    scope/text — NOT vectors) and the row count are unchanged, so the
    old replace condition dropped it: Lance kept the NULL row and the
    vec0 re-derive then dropped the id from BOTH stores.  With the fix
    the Lance row becomes real and the mirror keeps the id.
    """
    from mem_core.vector.lancedb_index import iter_lance_vectors
    from mem_core.vector.sqlite_vec_index import SqliteVecIndex, iter_vec0_vectors

    _require_lance()
    db = "union-null.db"
    m0_id, m0_project, m0_unit = _corpus()[0]
    topic = "t1" if m0_project == "p1" else "t2"

    # Phase A: one canonical memory WITHOUT its vector (the crash gap) —
    # the Lance table publishes a content-only NULL row.
    store, vec_idx, lex_idx = _build_store_for(
        tmp_path, monkeypatch, store="lance", db_name=db
    )
    try:
        _seed_topics(store)
        asyncio.run(
            store.append(
                Memory(
                    memory_id=m0_id,
                    project=m0_project,
                    topic_id=topic,
                    content=f"content {m0_id}",
                    embedding=m0_unit,
                    idempotency_key=f"idem-{m0_id}",
                    embedding_model_id="fake-0",
                )
            )
        )
        vec_idx.synchronize()
        # NULL rows are not vector-visible.
        assert iter_lance_vectors(tmp_path / db)[1] == []
    finally:
        lex_idx.close()
        vec_idx.close()
        store.close()

    # vec0 gains the real vector with NO memory-row change; the next
    # startup's union fill must make the Lance row real.
    vec2 = SqliteVecIndex(str(tmp_path / db), dim=DIM, store="lance")
    try:
        vec2.synchronize()  # settle the mirror (empty)
        blob = sqlite_vec.serialize_float32(m0_unit)
        vec2._conn.execute(
            "INSERT OR REPLACE INTO memories_vec "
            "(memory_id, embedding, project, topic_id) VALUES (?, ?, ?, ?)",
            (m0_id, blob, m0_project, topic),
        )
        vec2._conn.commit()

        vec2.synchronize()  # the union-fill startup
        _, lance_after = iter_lance_vectors(tmp_path / db)
        assert [r[0] for r in lance_after] == [m0_id]
        # The mirror keeps the id — the old condition dropped it from
        # BOTH stores; the widened float32 vectors are bit-equal.
        _, vec0_after = iter_vec0_vectors(tmp_path / db)
        assert {r[0]: r[3] for r in lance_after} == {r[0]: r[3] for r in vec0_after}
        assert [r[0] for r in vec0_after] == [m0_id]
    finally:
        vec2.close()


def test_store_sqlite_lance_lexical_refusal_is_typed() -> None:
    """M4 reviewer yellow, pinned: the composed-side refusal is TYPED.

    A hand-built ``store='sqlite'`` index that reaches the Lance lexical
    leg must raise the typed VectorIndexError — config load refuses the
    pair (cell F) and the factory refuses the Lance engine under
    ``store='sqlite'``; this accessor is the defense in depth for
    hand-built configs, and it must never surface an AttributeError or a
    silent FTS5 leg (plan 2026-12-21 §2.2/§M4).  Runs on both CI legs:
    ``store='sqlite'`` never touches the extra.
    """
    from mem_core.vector.errors import VectorIndexError
    from mem_core.vector.sqlite_vec_index import SqliteVecIndex

    idx = SqliteVecIndex(":memory:", dim=DIM, store="sqlite")
    try:
        with pytest.raises(VectorIndexError, match="store='sqlite'"):
            idx.index_path
        with pytest.raises(VectorIndexError, match="store='sqlite'"):
            idx.table_name
        with pytest.raises(VectorIndexError, match="store='sqlite'"):
            idx.add_overwrite_hook(lambda _table: None)
    finally:
        idx.close()


def _no_model_call_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """The switch paths copy stored vectors; any provider reach fails.

    Re-embed is an explicit user action (plan §3.4 — "re-embed only if
    dims differ"); a model call during a store switch is the bug class
    this guard exists for.
    """
    from mem_core.embedding.fake_provider import FakeEmbedder

    def _no_model_call(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("model call during the store switch")

    monkeypatch.setattr(FakeEmbedder, "embed", _no_model_call)
    monkeypatch.setattr(FakeEmbedder, "embed_query", _no_model_call)


def test_switch_e_to_b_publishes_vec0_into_lance_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E→B (the README opt-in recipe) — the factory vec0-feed pin.

    Reviewer 🔴, pinned: the Lance-engine cells composed the Lance side
    WITHOUT a vec0 source, so switching an all-sqlite database onto the
    Lance engines published an EMPTY Lance table — every stored vector
    lost recall until a model-calling re-embed.  The factory now feeds
    the vec0 mirror (``vec0_has_rows`` → ``vec0_db_path``) and the M3
    union machinery publishes it on first startup: Lance ids == vec0
    ids (incl. the E-phase ingests), bit-equal vectors, stable hits,
    no model call.
    """
    from mem_core.vector.lancedb_index import LanceDBIndex, iter_lance_vectors
    from mem_core.vector.sqlite_vec_index import iter_vec0_vectors

    _require_lance()
    _no_model_call_guard(monkeypatch)
    db = "e-to-b.db"
    corpus = _corpus()

    # Phase E: the all-sqlite cell — vec0 is the store of record.
    store, vec_idx, lex_idx = _build_store_for(
        tmp_path, monkeypatch, store="sqlite", db_name=db
    )
    try:
        _seed_topics(store)
        for memory_id, project, unit in corpus:
            _append_and_index(store, vec_idx, memory_id, project, unit)
        vec_ids_before = asyncio.run(vec_idx.vector_ids())
        query_hits = asyncio.run(store.search_vectors(corpus[0][2], k=3))
        query_ids_before = [h.memory_id for h in query_hits]
    finally:
        lex_idx.close()
        vec_idx.close()
        store.close()

    # Switch to cell B (store=lance + lancedb engines — the factory
    # path the fix touches).  The union machinery publishes the mirror.
    store2, vec2, lex2 = _build_store_for(
        tmp_path,
        monkeypatch,
        store="lance",
        db_name=db,
        vector_backend="lancedb",
        lexical_backend="lancedb",
    )
    try:
        assert isinstance(vec2, LanceDBIndex)
        _, lance_rows = iter_lance_vectors(tmp_path / db)
        lance_ids = {r[0] for r in lance_rows}
        _, vec0_rows = iter_vec0_vectors(tmp_path / db)
        vec0_ids = {r[0] for r in vec0_rows}
        assert lance_ids == vec0_ids == vec_ids_before
        # Bit-equal: the published float32 bytes match the mirror's.
        assert {r[0]: r[3] for r in lance_rows} == {r[0]: r[3] for r in vec0_rows}
        # Hits stable across the switch.
        hits = asyncio.run(store2.search_vectors(corpus[0][2], k=3))
        assert [h.memory_id for h in hits] == query_ids_before
    finally:
        lex2.close()
        vec2.close()
        store2.close()


def test_switch_b_to_e_copies_lance_rows_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B→E — the homegoing direction pin (the fix round's other leg).

    Rows ingested under cell B (store=lance + lancedb engines) live
    ONLY in the Lance table; switching back to the all-sqlite store
    must copy them into vec0 — the store of record — before serving,
    with no model call and bit-equal vectors (plan §3.4: a switch never
    loses vectors in EITHER direction).  The M3 ``iter_vec0_vectors``
    feed is the inverse precedent (same reader pair, mirrored).
    """
    from mem_core.vector.lancedb_index import iter_lance_vectors
    from mem_core.vector.sqlite_vec_index import SqliteVecIndex, iter_vec0_vectors

    _require_lance()
    _no_model_call_guard(monkeypatch)
    db = "b-to-e.db"
    corpus = _corpus()
    corpus_ids = {m for m, _, _ in corpus}

    # Phase B: the Lance-engine cells — vectors live only in Lance.
    store, vec_idx, lex_idx = _build_store_for(
        tmp_path,
        monkeypatch,
        store="lance",
        db_name=db,
        vector_backend="lancedb",
        lexical_backend="lancedb",
    )
    try:
        _seed_topics(store)
        for memory_id, project, unit in corpus:
            _append_and_index(store, vec_idx, memory_id, project, unit)
        _, lance_rows = iter_lance_vectors(tmp_path / db)
        assert {r[0] for r in lance_rows} == corpus_ids
    finally:
        lex_idx.close()
        vec_idx.close()
        store.close()

    # The vec0 table does not exist yet — cell B never built one.
    probe = sqlite3.connect(tmp_path / db)
    try:
        assert (
            probe.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memories_vec'"
            ).fetchone()
            is None
        )
    finally:
        probe.close()

    # Switch to cell E: vec0 must gain the Lance-only rows, copy-first.
    store2, vec2, lex2 = _build_store_for(
        tmp_path, monkeypatch, store="sqlite", db_name=db
    )
    try:
        assert isinstance(vec2, SqliteVecIndex)
        _, vec0_rows = iter_vec0_vectors(tmp_path / db)
        assert {r[0] for r in vec0_rows} == corpus_ids
        # Bit-equal: the copied float32 bytes match the Lance table's.
        assert {r[0]: r[3] for r in vec0_rows} == {r[0]: r[3] for r in lance_rows}
        # Recall restored without a model call.
        hits = asyncio.run(store2.search_vectors(corpus[0][2], k=3))
        assert hits and hits[0].memory_id == corpus[0][0]
    finally:
        lex2.close()
        vec2.close()
        store2.close()


def test_round_trip_b_e_b_keeps_every_vector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B → E → B: the Lance table still carries every id after the
    homegoing copy and the switch back (idempotent union fill — the
    ids the table already carries publish nothing)."""
    from mem_core.vector.lancedb_index import iter_lance_vectors
    from mem_core.vector.sqlite_vec_index import iter_vec0_vectors

    _require_lance()
    _no_model_call_guard(monkeypatch)
    db = "b-e-b.db"
    corpus = _corpus()
    corpus_ids = {m for m, _, _ in corpus}

    # Phase B: ingest under the Lance-engine cells.
    store, vec_idx, lex_idx = _build_store_for(
        tmp_path,
        monkeypatch,
        store="lance",
        db_name=db,
        vector_backend="lancedb",
        lexical_backend="lancedb",
    )
    try:
        _seed_topics(store)
        for memory_id, project, unit in corpus:
            _append_and_index(store, vec_idx, memory_id, project, unit)
    finally:
        lex_idx.close()
        vec_idx.close()
        store.close()

    # Phase E: the copy-home must not lose anything.
    store2, vec2, lex2 = _build_store_for(
        tmp_path, monkeypatch, store="sqlite", db_name=db
    )
    try:
        assert {r[0] for r in iter_vec0_vectors(tmp_path / db)[1]} == corpus_ids
    finally:
        lex2.close()
        vec2.close()
        store2.close()

    # Phase B': switching back — the Lance table is intact, bit-equal.
    store3, vec3, lex3 = _build_store_for(
        tmp_path,
        monkeypatch,
        store="lance",
        db_name=db,
        vector_backend="lancedb",
        lexical_backend="lancedb",
    )
    try:
        _, lance_rows = iter_lance_vectors(tmp_path / db)
        assert {r[0] for r in lance_rows} == corpus_ids
        assert {r[0]: r[3] for r in lance_rows} == {
            r[0]: r[3] for r in iter_vec0_vectors(tmp_path / db)[1]
        }
        hits = asyncio.run(store3.search_vectors(corpus[0][2], k=3))
        assert hits and hits[0].memory_id == corpus[0][0]
    finally:
        lex3.close()
        vec3.close()
        store3.close()


def test_ephemeral_memory_store_switch_refuses_typed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reviewer 5-row scenario: an ephemeral store cannot feed Lance.

    ``store='sqlite'`` on ``:memory:`` keeps 5 rows in the ephemeral
    database; the ``store='lance'`` build attempt must raise the TYPED
    VectorIndexError — never a silent recall loss, never a re-embed
    demand.  The failure is a typed refusal: the rows stay exactly where
    they are, nothing is silently lost, and the error carries the full
    file-backed copy-first repair (F1, plan 2026-12-21 §3.4 switch rule).
    """
    from mem_core.config import VectorIndexConfig
    from mem_core.vector.errors import VectorIndexError
    from mem_core.vector.factory import build_vector_index

    _require_lance()
    # Phase E on an ephemeral database: 5 rows, vectors in the ephemeral
    # vec0 store (the store of record under store='sqlite').
    store, vec_idx, _lex = _build_store_for(
        tmp_path, monkeypatch, store="sqlite", db_name=":memory:"
    )
    try:
        _seed_topics(store)
        for memory_id, project, unit in _corpus()[:5]:
            _append_and_index(store, vec_idx, memory_id, project, unit)
        assert len(asyncio.run(store.search_vectors(_corpus()[0][2], k=5))) == 5
    finally:
        vec_idx.close()
        store.close()

    # The Lance build attempt: typed refusal, full repair guidance — the
    # 5 rows are not lost silently and no re-embed is demanded.
    cfg = VectorIndexConfig(store="lance", backend="lancedb")
    with pytest.raises(
        VectorIndexError, match="vec0 store is not file-backed"
    ) as excinfo:
        build_vector_index(":memory:", dim=DIM, config=cfg)
    message = str(excinfo.value)
    for fragment in (
        "store='sqlite'",
        "mem-core exchange",
        "sqlite_vec",
        "'import'",
        "store='lance'",
        "copied into the Lance table on startup",
    ):
        assert fragment in message, f"refusal is missing repair fragment: {fragment}"
    assert "re-embed" not in message, "typed refusal must not demand a re-embed"
