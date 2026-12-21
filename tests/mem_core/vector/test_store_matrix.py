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
