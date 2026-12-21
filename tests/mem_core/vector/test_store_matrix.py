"""Store x engine matrix parity — the shipped cells answer identically.

Plan 2026-12-21 §3.5 (matrix parity skeleton): build each SHIPPED cell
over the same deterministic corpus and assert the vector search results
are identical across the engine choices:

* cell A — ``store=lance`` + ``sqlite_vec`` + ``fts5`` (needs extra:
  the vec0 mirror derives from the Lance table, plan §10.3);
* cell B — ``store=lance`` + ``lancedb`` + ``lancedb`` (needs extra);
* cell D — ``store=lance`` + ``lancedb`` + ``fts5`` (needs extra);
* cell E — ``store=sqlite`` + ``sqlite_vec`` + ``fts5`` (the shipped
  all-sqlite default — needs NO extra).

Cell C (``store=lance`` + ``sqlite_vec`` + ``lancedb``) is config-valid
from M1 on but its wiring lands in M4 (plan §4), so it is not a shipped
cell yet.  Cells F/G/H are rejected by the config matrix (typed errors,
pinned in tests/mem_core/test_wiring.py).

The parity surface is the VECTOR leg: with flat exact search on every
engine, the ranked ``memory_id`` list must be identical across cells
(the score-level bit-identity gate lives in ``test_vec0_equivalence``).
The LEXICAL legs are not compared across engines — FTS5 and Lance
native FTS tokenize differently; each cell's lexical leg is asserted to
answer, not to match.

Gating: cells A/B/D need the ``lancedb`` extra (skip locally without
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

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

    Same corpus, same queries, four cells (A/B/D on the Lance store,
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, store: str, db_name: str
) -> Any:
    """build_store under the sqlite_vec/fts5 engines on a fixed db name.

    The store axis is the variable under test; both phases keep the
    cell-A/E engine pair so the switch is the only change.
    """
    for name in list(os.environ):
        if name.startswith(("DYNACONF_VECTOR_INDEX", "DYNACONF_LEXICAL_INDEX")):
            monkeypatch.delenv(name)
    settings_path = tmp_path / f"settings-{db_name}.yaml"
    settings_path.write_text(
        _SETTINGS_TEMPLATE.format(
            dim=DIM, store=store, vector_backend="sqlite_vec", lexical_backend="fts5"
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "_settings", load_settings(settings_path))
    return build_store(tmp_path / db_name, DIM)


def _seed_corpus(store: RelationalStore, vec_idx: Any) -> None:
    """Seed the deterministic corpus: canonical rows + their vectors."""
    asyncio.run(store.upsert_topic("t1", "p1", "Project one"))
    asyncio.run(store.upsert_topic("t2", "p2", "Project two"))
    for memory_id, project, unit in _corpus():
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
            vec_idx.index_memory(
                memory_id, unit, project=project, topic_id=memory.topic_id
            )
        )


def test_switch_e_to_a_builds_lance_from_vec0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§3.4 sqlite→lance: the first startup under store='lance' builds
    the Lance table from the vec0 rows — copy first, then switch
    authority — with NO model call (the vectors already exist), and
    idempotently (a second startup reconciles normally).  The A→E
    return leg ships with M2: vec0 already holds the mirror, nothing is
    copied — asserted here as the round-trip's last phase (§3.5 A↔E).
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
    finally:
        lex2.close()
        vec2.close()
        store2.close()

    # Phase 3 — the A→E return leg: vec0 already holds the mirror;
    # nothing is copied, the Lance directory stays a derived cache.
    store3, vec3, lex3 = _build_store_for(
        tmp_path, monkeypatch, store="sqlite", db_name=db
    )
    try:
        assert asyncio.run(vec3.vector_ids()) == pre_ids
        hits3 = [h.memory_id for h in asyncio.run(vec3.search(query, k=3))]
        assert hits3 == pre_hits
    finally:
        lex3.close()
        vec3.close()
        store3.close()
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
