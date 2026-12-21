"""Vec0 equivalence battery and re-index idempotency tests.

Extends the shared parametrized suite with:

1. **vec0 ≡ brute-force cosine** — deterministic equivalence property
   test (200 queries, seeded RNG, no writes during comparisons).  The
   oracle is a pure-Python cosine top-k — the retired
   :class:`ExactScanIndex`'s role under single-copy embeddings (plan
   §10, L5b: SQLite holds no vectors to scan).
2. **Re-index idempotency** — index memory X twice with different
   embeddings → ``indexed()==1``, search returns X exactly once.

Deterministic fixtures only (fixed fake embeddings, never real model).
"""

from __future__ import annotations

import asyncio
import importlib.util
import math
import os
import random
import typing
from pathlib import Path

import pytest

from mem_core.storage.relational_store import RelationalStore
from mem_core.types import Memory
from mem_core.vector.sqlite_vec_index import SqliteVecIndex

_DIM = 10  # small dim for fast tests


# ---------------------------------------------------------------------------
# Optional-engine gate (same contract as tests/mem_core/vector)
# ---------------------------------------------------------------------------


@pytest.fixture()
def lance_installed() -> None:
    """Optional local skip becomes a required-extra failure in Lance CI.

    File-backed SqliteVecIndex adapters derive their vectors from the
    shared Lance table (plan §10.3), so the extra is required.
    """
    if importlib.util.find_spec("lancedb") is None:
        if os.environ.get("MEM_CORE_REQUIRE_LANCEDB") == "1":
            pytest.fail("LanceDB is required by this test job")
        pytest.skip("Install the lancedb extra to exercise the real engine")


# ---------------------------------------------------------------------------
# Fixtures: deterministic fake embeddings
# ---------------------------------------------------------------------------


def _fake_embedding(seed: int, dim: int = _DIM) -> list[float]:
    """Generate a deterministic fake embedding from a seed.

    Returns a unit vector so that cosine similarity is well-defined.

    Args:
        seed: Random seed.
        dim: Vector dimension.

    Returns:
        Unit-length list of floats.
    """
    rng = random.Random(seed)
    vec = [rng.gauss(0, 1) for _ in range(dim)]
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return [0.0] * dim
    return [v / norm for v in vec]


def _make_memory(
    memory_id: str = "mem-1",
    project: str = "proj",
    topic_id: str = "topic-1",
    content: str = "test content",
    embedding: list[float] | None = None,
    idempotency_key: str = "idem-1",
) -> Memory:
    """Build a deterministic Memory record for testing."""
    from datetime import UTC, datetime

    return Memory(
        memory_id=memory_id,
        project=project,
        topic_id=topic_id,
        content=content,
        embedding=embedding or [0.1] * _DIM,
        idempotency_key=idempotency_key,
        embedding_model_id="fake-0",
        event_from=datetime.now(UTC).isoformat(),
        created_at=datetime.now(UTC).isoformat(),
    )


# ---------------------------------------------------------------------------
# Pre-generate a fixed query battery with seeded RNG — no hypothesis
# decorator needed.  200 queries with unit vectors ensures clear
# float32 margins so ties can't flake.  All comparisons happen
# sequentially inside ONE asyncio.run() — no nested event loops,
# no writes during comparisons.
# ---------------------------------------------------------------------------

_QUERY_BATTERY: list[list[float]] = [_fake_embedding(i, _DIM) for i in range(200)]


# ---------------------------------------------------------------------------
# Test: Vec0 ≡ brute-force cosine property test (deterministic battery)
# ---------------------------------------------------------------------------


class TestVec0ExactEquivalence:
    """vec0 and a pure-Python cosine oracle produce identical rankings."""

    def test_vec0_exact_scan_rankings_identical(
        self, tmp_path: Path, lance_installed: None
    ) -> None:
        """For every query in the battery, vec0 and the brute-force cosine
        oracle yield the same memory_id ordering (rankings are bit-identical).

        Design:
        1. Build the fixture store ONCE via RelationalStore + SqliteVecIndex
           — its append() writes memories + calls index_memory.
        2. Open the adapter fresh — READS only from this point.
        3. Loop over the seeded query battery sequentially inside ONE
           asyncio.run() — reads only, no writes, each connection
           opened once before the loop.  The oracle ranks the known
           fixture vectors with cosine similarity (scope-free).
        """
        db_path = str(tmp_path / "vec0-exact-equivalence.db")
        try:
            # Build store once (writes: memories table + vec0 table).
            store = RelationalStore(db_path)
            vec_idx = SqliteVecIndex(db_path, dim=_DIM)
            try:
                asyncio.run(
                    store.upsert_topic(
                        "t1", "proj-a", "Topic A", category="c", subcategory="s"
                    )
                )
                asyncio.run(
                    store.upsert_topic(
                        "t2", "proj-b", "Topic B", category="c", subcategory="s"
                    )
                )
                asyncio.run(
                    store.upsert_topic(
                        "t3", "proj-a", "Topic C", category="c", subcategory="s"
                    )
                )
                configs = [
                    ("mem-a", "proj-a", "t1"),
                    ("mem-b", "proj-a", "t1"),
                    ("mem-c", "proj-a", "t3"),
                    ("mem-d", "proj-b", "t2"),
                    ("mem-e", "proj-a", "t3"),
                ]
                oracle_vectors: dict[str, list[float]] = {}
                for i, (mid, proj, tid) in enumerate(configs):
                    emb = _fake_embedding(i * 17 + 1, _DIM)
                    oracle_vectors[mid] = emb
                    mem = _make_memory(
                        memory_id=mid,
                        project=proj,
                        topic_id=tid,
                        content=f"content {mid}",
                        embedding=emb,
                        idempotency_key=f"idem-{mid}",
                    )
                    asyncio.run(store.append(mem))
                    # vec0 index: writes to memories_vec table.
                    asyncio.run(vec_idx.index_memory(mid, emb))
            finally:
                store.close()
                vec_idx.close()

            # Open the adapter fresh — READS only from this point.
            vec0_idx = SqliteVecIndex(db_path, dim=_DIM)
            try:
                # One asyncio.run: loops over battery sequentially.
                async def _compare_all() -> None:
                    for q in _QUERY_BATTERY:
                        vec0_hits = await vec0_idx.search(q, k=10)

                        # Oracle: cosine top-k over the unit fixture
                        # vectors (ties break by memory_id).
                        scored = sorted(
                            (
                                (-sum(a * b for a, b in zip(q, v, strict=True)), mid)
                                for mid, v in oracle_vectors.items()
                            ),
                            key=lambda item: (item[0], item[1]),
                        )
                        expected = [mid for _, mid in scored]

                        # Check identical rankings.
                        assert len(vec0_hits) == len(expected), (
                            f"Row count mismatch: vec0={len(vec0_hits)}, "
                            f"oracle={len(expected)}"
                        )
                        for i, (v, exp_id) in enumerate(zip(vec0_hits, expected)):
                            assert v.memory_id == exp_id, (
                                f"Rank {i + 1} mismatch: "
                                f"vec0={v.memory_id}, oracle={exp_id}"
                            )

                asyncio.run(_compare_all())
            finally:
                vec0_idx.close()
        finally:
            if os.path.exists(db_path):
                os.unlink(db_path)


# ---------------------------------------------------------------------------
# Test: Re-index idempotency
# ---------------------------------------------------------------------------


class TestReindexIdempotency:
    """Indexing the same memory_id twice with different embeddings
    replaces (indexed()==1, search returns the item exactly once)."""

    def test_reindex_replaces_and_searches_once(
        self, tmp_path: typing.Any, lance_installed: None
    ) -> None:
        """Index memory 'x' with embedding A, then re-index with embedding B.
        indexed() == 1 and search returns 'x' exactly once (with B's embedding).
        """
        db_path = str(tmp_path / "reindex.db")
        store = RelationalStore(db_path)
        try:
            # Create topic so FK constraint is satisfied.
            asyncio.run(
                store.upsert_topic(
                    "t1", "proj", "Test Topic", category="c", subcategory="s"
                )
            )
            mem = _make_memory(
                memory_id="x",
                topic_id="t1",
                idempotency_key="idem-x",
                embedding=[0.1] * _DIM,
            )
            asyncio.run(store.append(mem))
        finally:
            store.close()

        idx = SqliteVecIndex(db_path, dim=_DIM)
        try:
            emb_a = _fake_embedding(1, _DIM)
            emb_b = _fake_embedding(2, _DIM)

            # First index: embedding A
            asyncio.run(idx.index_memory("x", emb_a))
            assert asyncio.run(idx.indexed()) == 1

            # Re-index: embedding B
            asyncio.run(idx.index_memory("x", emb_b))
            assert asyncio.run(idx.indexed()) == 1

            # Search should return 'x' exactly once
            hits = asyncio.run(idx.search(emb_b, k=10))
            assert len(hits) == 1
            assert hits[0].memory_id == "x"
        finally:
            idx.close()

    def test_unique_constraint_enforced(
        self, tmp_path: typing.Any, lance_installed: None
    ) -> None:
        """The TEXT PRIMARY KEY constraint on memory_id is enforced.
        A second INSERT OR REPLACE triggers the IntegrityError →
        DELETE+INSERT fallback path.
        """
        db_path = str(tmp_path / "unique.db")
        store = RelationalStore(db_path)
        try:
            # Create topic so FK constraint is satisfied.
            asyncio.run(
                store.upsert_topic(
                    "t1", "proj", "Test Topic", category="c", subcategory="s"
                )
            )
            mem = _make_memory(
                memory_id="x",
                topic_id="t1",
                idempotency_key="idem-x",
                embedding=[0.1] * _DIM,
            )
            asyncio.run(store.append(mem))
        finally:
            store.close()

        idx = SqliteVecIndex(db_path, dim=_DIM)
        try:
            # First index
            asyncio.run(idx.index_memory("x", [0.1] * _DIM))
            # Second index should trigger the IntegrityError path
            asyncio.run(idx.index_memory("x", [0.9] * _DIM))
            # indexed() should still be 1
            assert asyncio.run(idx.indexed()) == 1
        finally:
            idx.close()
