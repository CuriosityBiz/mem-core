"""Fragment-compaction policy tests for the Lance fast path (L5b).

Covers the zero-coverage policy in
:meth:`~mem_core.vector.lancedb_index.LanceDBIndex._maybe_compact`:
per-memory ``merge_insert`` writes each become their own Lance fragment;
past the configured threshold (production default 100,
``lancedb_compact_fragments``) the write path calls ``table.optimize()``.
These tests lower the threshold (3) so the policy fires fast, and pin:

* optimize FIRES when the fragment count crosses the threshold, and the
  count DROPS afterwards (``table.stats()`` → ``fragment_stats.num_fragments``),
* the native FTS index AND the ANN (IVF_PQ) index SURVIVE optimize —
  both still listed via ``table.list_indices()``, and both search legs
  still answer queries after compaction.

Synthetic vectors are deterministic (fixed seeds); no network involved.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import random
from pathlib import Path
from typing import Any

import pytest

from mem_core.config import VectorIndexConfig
from mem_core.lexical.lancedb_lexical import LanceLexicalIndex
from mem_core.storage.relational_store import RelationalStore
from mem_core.types import Memory
from mem_core.vector.factory import build_vector_index

DIM = 32
SEED = 20261220
THRESHOLD = 3  # lowered from the production default (100) to keep this fast
N_ROWS = 40  # > THRESHOLD by far; every write past 3 must fire optimize


def _require_lance() -> None:
    """Optional local skip becomes a required-extra failure in Lance CI."""
    if importlib.util.find_spec("lancedb") is None:
        if os.environ.get("MEM_CORE_REQUIRE_LANCEDB") == "1":
            pytest.fail("LanceDB is required by this test job")
        pytest.skip("Install the lancedb extra to exercise the real engine")


@pytest.fixture()
def lance_installed() -> None:
    _require_lance()


def _corpus(n: int, *, dim: int = DIM, seed: int = SEED) -> list[list[float]]:
    """Deterministic clustered rows (same shape as test_lancedb_ann)."""
    rng = random.Random(seed)
    centers = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(4)]
    return [
        [center + rng.gauss(0.0, 0.25) for center in centers[i % len(centers)]]
        for i in range(n)
    ]


def _populate(store: RelationalStore, rows: list[list[float]]) -> None:
    asyncio.run(store.upsert_topic("topic", "project", "Topic"))
    for i, vector in enumerate(rows):
        memory_id = f"m{i:05d}"
        asyncio.run(
            store.append(
                Memory(
                    memory_id=memory_id,
                    project="project",
                    topic_id="topic",
                    content=f"Verbatim content for {memory_id}: café 東京.",
                    embedding=vector,
                    idempotency_key=memory_id,
                    embedding_model_id="fake",
                )
            )
        )


def _num_fragments(index: Any) -> int:
    """Fragment count from the engine stats dict (the policy's own source)."""
    assert index._table is not None
    stats = index._table.stats()
    return int(stats.get("fragment_stats", {}).get("num_fragments", 0))


@pytest.mark.usefixtures("lance_installed")
def test_compact_fires_past_threshold_and_indices_survive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """>threshold single-row writes fire optimize; FTS + ANN survive it.

    Sequence: republish (content-only) creates the ANN index; a lexical
    search auto-creates the native FTS index; then every ``index_memory``
    merge_insert adds a fragment — past the lowered threshold each write
    must call ``table.optimize()``.  Optimize calls are counted by
    patching ``lancedb.table.LanceTable.optimize`` (class-level: the
    adapter re-opens the table handle per write).  After the run both
    indices are still listed and both search legs still answer.
    """
    from lancedb.table import LanceTable

    path = tmp_path / "frag.db"
    rows = _corpus(N_ROWS)
    store = RelationalStore(path)
    _populate(store, rows)

    config = VectorIndexConfig(
        store="lance",
        backend="lancedb",
        lancedb_ann="ivf_pq",
        lancedb_nprobes=4,
        lancedb_compact_fragments=THRESHOLD,
    )
    index = build_vector_index(path, dim=DIM, config=config)  # type: ignore[assignment]
    lexical = LanceLexicalIndex(f"{path}.lancedb")
    try:
        # ANN index exists from the reconcile republish.
        listed = [
            (c.name, c.index_type, list(c.columns))
            for c in index._table.list_indices()  # type: ignore[union-attr]
        ]
        assert any(
            index_type == "IvfPq" and cols == ["vector"]
            for _, index_type, cols in listed
        )

        # Native FTS index auto-creates on the first lexical search
        # (content rows are present after the republish).
        asyncio.run(lexical.search("verbatim"))
        listed = [
            (c.name, c.index_type, list(c.columns))
            for c in index._table.list_indices()  # type: ignore[union-attr]
        ]
        assert any(
            index_type == "FTS" and cols == ["content"]
            for _, index_type, cols in listed
        )

        # Spy on optimize: count calls and record the fragment count at
        # call time (must be past the threshold when it fires).
        calls: list[int] = []
        real_optimize = LanceTable.optimize

        def counted_optimize(self: Any, *args: Any, **kwargs: Any) -> Any:
            stats = self.stats()
            calls.append(int(stats.get("fragment_stats", {}).get("num_fragments", 0)))
            return real_optimize(self, *args, **kwargs)

        monkeypatch.setattr(LanceTable, "optimize", counted_optimize)

        # Every single-row write; past THRESHOLD fragments optimize must fire.
        for i, vector in enumerate(rows):
            asyncio.run(index.index_memory(f"m{i:05d}", vector))

        # optimize fired, and only past the threshold.
        assert calls, "optimize never fired past the fragment threshold"
        assert all(count > THRESHOLD for count in calls), (
            f"optimize fired at/below threshold: {calls}"
        )
        # Fragment count DROPPED after compaction (back to policy level).
        final_fragments = _num_fragments(index)
        assert final_fragments <= max(THRESHOLD, len(calls) + 1), (
            f"fragments did not drop after optimize: {final_fragments}"
        )
        assert final_fragments < N_ROWS, "no compaction happened at all"

        # Both indices survive optimize: still listed on a fresh handle.
        index._open_existing()  # type: ignore[attr-defined]
        listed = [
            (c.name, c.index_type, list(c.columns))
            for c in index._table.list_indices()  # type: ignore[union-attr]
        ]
        assert any(
            index_type == "IvfPq" and cols == ["vector"]
            for _, index_type, cols in listed
        ), f"ANN index lost across optimize: {listed}"
        assert any(
            index_type == "FTS" and cols == ["content"]
            for _, index_type, cols in listed
        ), f"FTS index lost across optimize: {listed}"

        # Both search legs still work post-optimize.
        vector_hits = asyncio.run(index.search(rows[0], k=5))
        assert [hit.memory_id for hit in vector_hits]
        lexical_hits = asyncio.run(lexical.search("verbatim m00007"))
        assert [hit.memory_id for hit in lexical_hits]
        assert final_fragments <= N_ROWS
    finally:
        lexical.close()
        index.close()
        store.close()
