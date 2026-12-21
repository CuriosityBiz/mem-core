"""ANN configuration tests for the optional LanceDB vector index.

Plan 2026-12-19 segment L1 (§3.3, §3.4): the Lance vector leg defaults to
exact flat search (``ann="none"``, no index, ``bypass_vector_index``) whose
parity with sqlite-vec / exact scan is a bit-identity gate.  ``ann="ivf_pq"``
is a quality-gated opt-in: an IVF_PQ index is created on the vector column,
kept present across every overwrite republish, and equivalence is reported
as **measured recall vs flat**, never as bit-identity.

Synthetic vectors are deterministic (fixed seeds) and clustered like real
embeddings; no network and no LLM is involved.  LanceDB IVF training is not
seeded upstream, so recall jitters slightly between index builds; the recall
floor below the observed band leaves margin for that.
"""

from __future__ import annotations

import asyncio
import importlib.util
import math
import os
import random
import shutil
from pathlib import Path
from typing import Any

import pytest

from mem_core.config import VectorIndexConfig
from mem_core.storage.relational_store import RelationalStore
from mem_core.types import Memory
from mem_core.vector.factory import build_vector_index
from mem_core.vector.lancedb_index import LanceDBIndex

DIM = 32
SEED = 20261219
CLUSTERS = 8
NOISE = 0.25
QUERY_NOISE = 0.1


def _require_lance() -> None:
    """Optional local skip becomes a required-extra failure in Lance CI."""
    if importlib.util.find_spec("lancedb") is None:
        if os.environ.get("MEM_CORE_REQUIRE_LANCEDB") == "1":
            pytest.fail("LanceDB is required by this test job")
        pytest.skip("Install the lancedb extra to exercise the real engine")


@pytest.fixture()
def lance_installed() -> None:
    """Same contract as the existing LanceDB recovery tests."""
    _require_lance()


def _corpus(
    n: int, *, dim: int = DIM, seed: int = SEED
) -> tuple[list[list[float]], list[list[float]]]:
    """Deterministic clustered rows plus queries near the cluster centers."""
    rng = random.Random(seed)
    centers = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(CLUSTERS)]
    rows = [
        [center + rng.gauss(0.0, NOISE) for center in centers[i % CLUSTERS]]
        for i in range(n)
    ]
    qrng = random.Random(seed + 1)
    queries = [
        [center + qrng.gauss(0.0, QUERY_NOISE) for center in centers[i % CLUSTERS]]
        for i in range(30)
    ]
    return rows, queries


async def _populate(store: RelationalStore, rows: list[list[float]]) -> None:
    """Append one canonical memory per deterministic row."""
    await store.upsert_topic("topic", "project", "Topic")
    for i, vector in enumerate(rows):
        memory_id = f"m{i:05d}"
        await store.append(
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


def _index_all(index: Any, rows: list[list[float]]) -> None:
    """Write every corpus row's vector through the adapter.

    Single-copy embeddings (plan §10, L5b): ``index_memory`` IS the
    vector write — appending canonical content alone stores no vector.
    """
    for i, vector in enumerate(rows):
        asyncio.run(index.index_memory(f"m{i:05d}", vector))


def _cosine_top_k(rows: list[list[float]], query: list[float], k: int) -> list[str]:
    """Pure-Python cosine top-k — the retired ExactScanIndex's oracle role.

    Rows are ``f"m{i:05d}"``-id'd corpus vectors; the query is
    normalized (cosine).  Ties break by memory_id for determinism.
    """
    import math as _math

    def _unit(vec: list[float]) -> list[float]:
        norm = _math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm > 0 else vec

    q = _unit(query)
    scored: list[tuple[float, str]] = []
    for i, vec in enumerate(rows):
        memory_id = f"m{i:05d}"
        similarity = sum(a * b for a, b in zip(q, _unit(vec), strict=True))
        scored.append((similarity, memory_id))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [memory_id for _, memory_id in scored[:k]]


def _lance(path: Path, dim: int, **overrides: Any) -> LanceDBIndex:
    """Build the Lance adapter with explicit ANN configuration."""
    config = VectorIndexConfig(store="lance", backend="lancedb", **overrides)
    return build_vector_index(path, dim=dim, config=config)  # type: ignore[return-value]


def _index_names(index: LanceDBIndex) -> list[tuple[str, str, list[str]]]:
    """List the derived table's indices as (name, type, columns) tuples."""
    assert index._table is not None
    return [
        (config.name, config.index_type, list(config.columns))
        for config in index._table.list_indices()
    ]


def _recall(ann_ids: list[set[str]], flat_ids: list[set[str]], k: int) -> float:
    """Mean recall@k of the ANN leg against the flat ground truth."""
    return sum(len(a & b) / len(b) for a, b in zip(ann_ids, flat_ids)) / len(flat_ids)


@pytest.mark.usefixtures("lance_installed")
def test_ann_none_is_bit_identical_flat_parity(tmp_path: Path) -> None:
    """ann=none reproduces today's outcomes: exact IDs and no index at all."""
    path = tmp_path / "none.db"
    rows, queries = _corpus(128)
    store = RelationalStore(path)
    asyncio.run(_populate(store, rows))
    lance = _lance(path, DIM, lancedb_ann="none")
    sqlite = build_vector_index(
        path, dim=DIM, config=VectorIndexConfig(store="lance", backend="sqlite_vec")
    )
    try:
        # The flat default never creates a vector index.
        assert _index_names(lance) == []
        # The vector write goes through the sqlite_vec adapter — its
        # double-write fills the shared Lance table AND its vec0 mirror,
        # so both legs search the same vectors.
        _index_all(sqlite, rows)
        for query_no, query in enumerate(queries):
            k = 1 + query_no % 10
            lance_hits = asyncio.run(lance.search(query, k=k))
            sqlite_hits = asyncio.run(sqlite.search(query, k=k))
            oracle_ids = _cosine_top_k(rows, query, k)
            # Bit-identity battery (unchanged from today's parity suite).
            assert (
                [hit.memory_id for hit in lance_hits]
                == [hit.memory_id for hit in sqlite_hits]
                == oracle_ids
            ), f"query {query_no}"
            assert [hit.score for hit in lance_hits] == pytest.approx(
                [hit.score for hit in sqlite_hits], abs=2e-6
            )
    finally:
        lance.close()
        sqlite.close()
        store.close()


@pytest.mark.usefixtures("lance_installed")
def test_ivf_pq_creates_and_lists_index(tmp_path: Path) -> None:
    """ann=ivf_pq builds exactly one IVF_PQ index on the vector column."""
    path = tmp_path / "ann.db"
    rows, _ = _corpus(256)
    store = RelationalStore(path)
    asyncio.run(_populate(store, rows))
    index = _lance(path, DIM, lancedb_ann="ivf_pq", lancedb_nprobes=4)
    try:
        _index_all(index, rows)
        listed = _index_names(index)
        assert len(listed) == 1
        name, index_type, columns = listed[0]
        assert name and index_type == "IvfPq"
        assert columns == ["vector"]
        # nprobes is accepted and the index answers queries.
        hits = asyncio.run(index.search(rows[0], k=3))
        assert [hit.memory_id for hit in hits]
        # ann=none on the same code path leaves a fresh table unindexed.
        other = tmp_path / "fresh.db"
        other_store = RelationalStore(other)
        asyncio.run(_populate(other_store, rows[:8]))
        flat = _lance(other, DIM)
        try:
            assert _index_names(flat) == []
        finally:
            flat.close()
            other_store.close()
    finally:
        index.close()
        store.close()


@pytest.mark.usefixtures("lance_installed")
def test_adapter_rejects_invalid_ann_configuration(tmp_path: Path) -> None:
    """Direct construction validates ANN inputs with typed ValueErrors."""
    path = tmp_path / "invalid.db"
    store = RelationalStore(path)
    try:
        with pytest.raises(ValueError, match="ANN mode"):
            LanceDBIndex(path, dim=4, ann="hnsw_flat")
        with pytest.raises(ValueError, match="nprobes"):
            LanceDBIndex(path, dim=4, ann="ivf_pq", nprobes=0)
    finally:
        store.close()


@pytest.mark.usefixtures("lance_installed")
def test_ivf_pq_recall_measured_against_flat(tmp_path: Path) -> None:
    """With an index, equivalence is measured recall — not bit-identity.

    512 rows clears LanceDB's small-table threshold, so the IVF_PQ index is
    actually exercised.  Observed recall on this deterministic corpus sits
    at 0.43-0.49 across index builds (IVF training is unseeded upstream);
    the floor leaves margin for that jitter while still failing on phantom
    rows, empty results, or an unused index.  The cap proves the index is
    really in use: a table that silently fell back to flat search would
    return recall 1.0.
    """
    rows, queries = _corpus(512)
    flat_path = tmp_path / "flat.db"
    ann_path = tmp_path / "ann.db"
    flat_store = RelationalStore(flat_path)
    ann_store = RelationalStore(ann_path)
    asyncio.run(_populate(flat_store, rows))
    asyncio.run(_populate(ann_store, rows))
    flat = _lance(flat_path, DIM, lancedb_ann="none")
    ann = _lance(ann_path, DIM, lancedb_ann="ivf_pq")
    corpus_ids = {f"m{i:05d}" for i in range(len(rows))}
    try:
        _index_all(flat, rows)
        _index_all(ann, rows)
        flat_ids: list[set[str]] = []
        ann_ids: list[set[str]] = []
        for query in queries:
            flat_hits = asyncio.run(flat.search(query, k=10))
            ann_hits = asyncio.run(ann.search(query, k=10))
            flat_ids.append({hit.memory_id for hit in flat_hits})
            ann_ids.append({hit.memory_id for hit in ann_hits})
            # Return path invariants hold in ANN mode too.
            assert len(ann_hits) <= 10
            assert {hit.memory_id for hit in ann_hits} <= corpus_ids
            scores = [hit.score for hit in ann_hits]
            assert all(math.isfinite(score) for score in scores)
            assert scores == sorted(scores, reverse=True)
            assert all(hit.rank == rank for rank, hit in enumerate(ann_hits, 1))
        recall = _recall(ann_ids, flat_ids, k=10)
        assert recall >= 0.30, f"measured recall@10 {recall:.3f} below floor"
        # Cap above the observed band (0.43-0.49 over independent builds of
        # this corpus): an index that went unused would score 1.000 here.
        assert recall < 0.95, f"measured recall@10 {recall:.3f} at/below flat"
    finally:
        flat.close()
        ann.close()
        flat_store.close()
        ann_store.close()


@pytest.mark.usefixtures("lance_installed")
def test_recreate_for_dim_and_overwrite_keep_index_fresh(tmp_path: Path) -> None:
    """Every overwrite republish leaves the table with a present, fresh index."""
    path = tmp_path / "upkeep.db"
    store = RelationalStore(path)
    rows, _ = _corpus(64)
    asyncio.run(_populate(store, rows))
    index = _lance(path, DIM, lancedb_ann="ivf_pq")
    try:
        _index_all(index, rows)
        assert asyncio.run(index.indexed()) == 64

        # Dimension transition, following the sanctioned re-embed order:
        # recreate_for_dim first, then write every converted vector —
        # no search may reconcile the mixed-dimension window (the recovery
        # suite pins that refusal).  The republished table keeps the index.
        asyncio.run(index.recreate_for_dim(16))
        assert _index_names(index)
        new_rows = [[value / 2.0 for value in row[:16]] for row in rows]
        # Single-copy embeddings (plan §10): the conversion IS the vector
        # write — index_memory per row (the store carries no blobs).
        for i, vector in enumerate(new_rows):
            asyncio.run(index.index_memory(f"m{i:05d}", vector))
        hits = asyncio.run(index.search(new_rows[0], k=8))
        assert asyncio.run(index.indexed()) == 64
        assert hits[0].memory_id == "m00000"
        # The dim transition republished the table: exactly one fresh index.
        assert len(_index_names(index)) == 1

        # Incremental write while the IvfPq index is present: index_memory
        # upserts a canonical row via merge_insert.  The row must be a top
        # hit (unindexed rows are covered by the flat fallback scan) and the
        # index must survive — exactly one IvfPq index still listed.
        asyncio.run(index.index_memory("m00000", new_rows[0]))
        hits = asyncio.run(index.search(new_rows[0], k=1))
        assert hits[0].memory_id == "m00000"
        listed = _index_names(index)
        assert len(listed) == 1
        assert listed[0][1] == "IvfPq"

        # Overwrite via slow-path reconcile: append externally, search, and
        # the republish must recreate the index and include the new row.
        store2 = RelationalStore(path)
        try:
            asyncio.run(store2.upsert_topic("topic", "project", "Topic"))
            asyncio.run(
                store2.append(
                    Memory(
                        memory_id="m-ext",
                        project="project",
                        topic_id="topic",
                        content="Verbatim content for m-ext: café 東京.",
                        embedding=[0.5] * 16,
                        idempotency_key="m-ext",
                        embedding_model_id="fake16",
                    )
                )
            )
        finally:
            store2.close()
        # The external write needs its vector too (single-copy: the
        # canonical append alone stores none) — an external adapter
        # performs it, simulating an out-of-process index write.
        ext = LanceDBIndex(path, dim=16)
        try:
            asyncio.run(ext.index_memory("m-ext", [0.5] * 16))
        finally:
            ext.close()
        hits = asyncio.run(index.search([0.5] * 16, k=1))
        assert hits[0].memory_id == "m-ext"
        assert asyncio.run(index.indexed()) == 65
        # The republish dropped and recreated the index — exactly one, fresh.
        assert len(_index_names(index)) == 1
    finally:
        index.close()
        store.close()


@pytest.mark.usefixtures("lance_installed")
def test_lost_ann_index_detected_and_rebuilt(tmp_path: Path) -> None:
    """A lost index is detected at open/sync and rebuilt; searches recover."""
    path = tmp_path / "lost.db"
    store = RelationalStore(path)
    rows, _ = _corpus(512)
    asyncio.run(_populate(store, rows))
    index = _lance(path, DIM, lancedb_ann="ivf_pq")
    try:
        _index_all(index, rows)
        query = rows[0]
        top_before = asyncio.run(index.search(query, k=1))[0].memory_id
        assert _index_names(index)
        # Simulate index loss with the data intact: drop only the index.
        name = _index_names(index)[0][0]
        assert index._table is not None
        index._table.drop_index(name)
        assert _index_names(index) == []
        # The next search syncs, detects the missing index, and rebuilds it.
        hits = asyncio.run(index.search(query, k=1))
        assert hits[0].memory_id == top_before
        assert len(_index_names(index)) == 1
    finally:
        index.close()

    # Whole derived directory lost: the vectors lived in the table alone
    # (single-copy, plan §10.2) — the rebuild carries canonical content
    # and a present (empty) ANN index, but the vectors are NOT
    # recoverable from SQLite; an explicit re-embed regenerates them.
    shutil.rmtree(Path(str(path) + ".lancedb"))
    rebuilt = _lance(path, DIM, lancedb_ann="ivf_pq")
    try:
        assert len(_index_names(rebuilt)) == 1
        assert asyncio.run(rebuilt.indexed()) == 0
        assert asyncio.run(rebuilt.search(rows[0], k=1)) == []
    finally:
        rebuilt.close()
        store.close()
