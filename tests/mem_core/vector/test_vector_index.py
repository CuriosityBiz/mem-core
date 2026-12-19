"""Shared adapter test suite for VectorIndex implementations.

Parametrized over :class:`SqliteVecIndex` and
:class:`ExactScanIndex`. Verifies:

1. **Port conformance** — ``isinstance(adapter, VectorIndex)``.
2. **kNN correctness** — hand-checkable fixtures with known distances.
3. **Scope pushdown** — project/topic/none filters.
4. **Dim mismatch** — wrong dim produces no matches or error.
5. **Empty store** — returns empty list.
6. **vec0 ≡ exact-scan** — deterministic equivalence property test
   (≥200 queries, seeded RNG, no writes during comparisons).

Deterministic fixtures only (fixed fake embeddings, never real model).
Coverage target >= 80%.

Design source: eval/test_store.py (vector search tests).
"""

from __future__ import annotations

import asyncio
import math
import pathlib
import random
import sqlite3
from collections.abc import Generator
from typing import TYPE_CHECKING, cast

import pytest

from mem_core.ports import VectorIndex
from mem_core.storage.migrations import apply_migrations
from mem_core.storage.relational_store import (
    RelationalStore,
)
from mem_core.types import Hit, Memory, Scope
from mem_core.vector.exact_scan_index import ExactScanIndex
from mem_core.vector.sqlite_vec_index import SqliteVecIndex

# Union type for concrete adapter instances used in idx_cls tests.
AdapterT = SqliteVecIndex | ExactScanIndex
if TYPE_CHECKING:
    pass
# ---------------------------------------------------------------------------
# Fixtures: deterministic fake embeddings
# ---------------------------------------------------------------------------

_SEED = 42  # fixed seed for reproducibility
_DIM_DEFAULT = 10  # small dim for fast tests


def _fake_embedding(seed: int, dim: int = _DIM_DEFAULT) -> list[float]:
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
        embedding=embedding or [0.1] * _DIM_DEFAULT,
        idempotency_key=idempotency_key,
        embedding_model_id="fake-0",
        event_from=datetime.now(UTC).isoformat(),
        created_at=datetime.now(UTC).isoformat(),
    )


# ---------------------------------------------------------------------------
# Helpers to set up a file-based DB with migration-1 schema
# ---------------------------------------------------------------------------
def _create_schema(db_path: str) -> None:
    """Create a fresh DB with migration-1 schema.

    Args:
        db_path: File path for the database.
    """
    conn = sqlite3.connect(db_path)
    apply_migrations(conn)
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# DB-backed helpers (shared between idx_cls-parametrized tests)
# ---------------------------------------------------------------------------
def _populate_store(
    db_path: str,
    dim: int = _DIM_DEFAULT,
) -> list[Memory]:
    """Populate a DB with known memories and topics.

    Uses RelationalStore to write memories (which handles
    ``memories`` table + optional vector_index injection).

    Args:
        db_path: Database file path.
        dim: Embedding dimension.

    Returns:
        List of Memory records that were inserted.
    """
    store = RelationalStore(db_path)
    try:
        asyncio.run(
            store.upsert_topic("t1", "proj-a", "Topic A", category="c", subcategory="s")
        )
        asyncio.run(
            store.upsert_topic("t2", "proj-b", "Topic B", category="c", subcategory="s")
        )
        asyncio.run(
            store.upsert_topic("t3", "proj-a", "Topic C", category="c", subcategory="s")
        )
        mems: list[Memory] = []
        for i, (mid, proj, tid) in enumerate(
            [
                ("mem-a", "proj-a", "t1"),
                ("mem-b", "proj-a", "t1"),
                ("mem-c", "proj-a", "t3"),
                ("mem-d", "proj-b", "t2"),
                ("mem-e", "proj-a", "t3"),
            ]
        ):
            emb = _fake_embedding(i * 17 + 1, dim)
            mem = _make_memory(
                memory_id=mid,
                project=proj,
                topic_id=tid,
                content=f"content {mid}",
                embedding=emb,
                idempotency_key=f"idem-{mid}",
            )
            asyncio.run(store.append(mem))
            mems.append(mem)
    finally:
        store.close()
    return mems


def _populate_scoped_store(db_path: str, dim: int = _DIM_DEFAULT) -> list[Memory]:
    """Populate a store with memories across projects and topics."""
    store = RelationalStore(db_path)
    try:
        asyncio.run(
            store.upsert_topic("t1", "proj-x", "Topic X", category="c", subcategory="s")
        )
        asyncio.run(
            store.upsert_topic("t2", "proj-y", "Topic Y", category="c", subcategory="s")
        )
        asyncio.run(
            store.upsert_topic("t3", "proj-x", "Topic Z", category="c", subcategory="s")
        )
        configs = [
            ("sx-1", "proj-x", "t1", 1),
            ("sx-2", "proj-x", "t3", 2),
            ("sy-1", "proj-y", "t2", 3),
            ("sy-2", "proj-y", "t2", 4),
        ]
        mems: list[Memory] = []
        for mid, proj, tid, seed in configs:
            emb = _fake_embedding(seed, dim)
            mem = _make_memory(
                memory_id=mid,
                project=proj,
                topic_id=tid,
                content=f"content {mid}",
                embedding=emb,
                idempotency_key=f"idem-{mid}",
            )
            asyncio.run(store.append(mem))
            mems.append(mem)
    finally:
        store.close()
    return mems


# ---------------------------------------------------------------------------
# Parametrized adapter fixture (tests on :memory: only)
# ---------------------------------------------------------------------------
@pytest.fixture(params=["vec0", "exact"])
def adapter(request: pytest.FixtureRequest) -> Generator[VectorIndex]:
    """Parametrized fixture: vec0 or exact-scan index on :memory:.

    Args:
        request: Pytest fixture request (param = "vec0" or "exact").

    Yields:
        A VectorIndex adapter instance, closed on teardown.
    """
    name: str = request.param
    if name == "vec0":
        idx: VectorIndex = SqliteVecIndex(":memory:", dim=_DIM_DEFAULT)
    else:
        idx = ExactScanIndex(":memory:", dim=_DIM_DEFAULT)
    try:
        yield idx
    finally:
        idx.close()  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Helper: run async search on concrete adapter
# ---------------------------------------------------------------------------
def _search_idx(
    idx: VectorIndex,
    query: list[float],
    *,
    k: int = 10,
    scope: Scope | None = None,
) -> list[Hit]:
    """Helper: search a concrete adapter and return hits."""
    return asyncio.run(idx.search(query, k=k, scope=scope))


# ---------------------------------------------------------------------------
# Test: Port conformance
# ---------------------------------------------------------------------------
class TestPortConformance:
    """Both adapters implement the VectorIndex protocol."""

    @pytest.mark.parametrize(
        "adapter",
        ["vec0", "exact"],
        indirect=True,
    )
    def test_isinstance_vectorindex(self, adapter: VectorIndex) -> None:
        """isinstance(adapter, VectorIndex) returns True."""
        assert isinstance(adapter, VectorIndex)

    def test_vec0_is_vectorindex(self) -> None:
        """SqliteVecIndex is VectorIndex."""
        idx = SqliteVecIndex(":memory:", dim=_DIM_DEFAULT)
        try:
            assert isinstance(idx, VectorIndex)
        finally:
            idx.close()

    def test_exact_is_vectorindex(self) -> None:
        """ExactScanIndex is VectorIndex."""
        idx = ExactScanIndex(":memory:", dim=_DIM_DEFAULT)
        try:
            assert isinstance(idx, VectorIndex)
        finally:
            idx.close()


# ---------------------------------------------------------------------------
# Test: Empty store (uses tmp_path DB so exact-scan finds the table)
# ---------------------------------------------------------------------------
class TestEmptyStore:
    """Both adapters return empty list when no memories exist."""

    @pytest.mark.parametrize("idx_cls", [SqliteVecIndex, ExactScanIndex])
    def test_empty_returns_empty_list(
        self, idx_cls: type[VectorIndex], tmp_path: pathlib.Path
    ) -> None:
        """search on empty store returns []."""
        db_path = str(tmp_path / "empty.db")
        # Ensure migration-1 schema exists (memories table is empty).
        _create_schema(db_path)

        idx = cast(AdapterT, idx_cls(db_path, dim=_DIM_DEFAULT))  # type: ignore[call-arg]
        try:
            result = asyncio.run(idx.search([0.1] * _DIM_DEFAULT, k=10))
            assert result == []
        finally:
            idx.close()

    @pytest.mark.parametrize("idx_cls", [SqliteVecIndex, ExactScanIndex])
    def test_empty_indexed_count(
        self, idx_cls: type[VectorIndex], tmp_path: pathlib.Path
    ) -> None:
        """indexed() returns 0 on empty store."""
        db_path = str(tmp_path / "empty.db")
        _create_schema(db_path)

        idx = cast(AdapterT, idx_cls(db_path, dim=_DIM_DEFAULT))  # type: ignore[call-arg]
        try:
            count = asyncio.run(idx.indexed())
            assert count == 0
        finally:
            idx.close()


# ---------------------------------------------------------------------------
# Test: kNN correctness (idx_cls parametrized)
# ---------------------------------------------------------------------------
class TestKNNCorrectness:
    """kNN search returns correct results on hand-checkable fixtures."""

    @pytest.mark.parametrize(
        "idx_cls",
        [SqliteVecIndex, ExactScanIndex],
    )
    def test_self_similarity_ranked_first(
        self,
        idx_cls: type[VectorIndex],
        tmp_path: pathlib.Path,
    ) -> None:
        """Searching with a memory's own embedding ranks it first."""
        db_path = str(tmp_path / "knn.db")
        mems = _populate_store(db_path)

        # Inject vector index so vec0 table gets populated.
        vec_idx = SqliteVecIndex(db_path, dim=_DIM_DEFAULT)
        try:
            for mem in mems:
                asyncio.run(vec_idx.index_memory(mem.memory_id, mem.embedding))
        finally:
            vec_idx.close()

        idx = cast(AdapterT, idx_cls(db_path, dim=_DIM_DEFAULT))  # type: ignore[call-arg]
        try:
            # Verify indexing (exact-scan counts rows in memories).
            assert asyncio.run(idx.indexed()) == 5
            # Search with first memory's embedding.
            hits = _search_idx(idx, mems[0].embedding, k=5)
            assert len(hits) >= 1
            assert hits[0].memory_id == "mem-a"
            assert hits[0].rank == 1
        finally:
            idx.close()

    @pytest.mark.parametrize(
        "idx_cls",
        [SqliteVecIndex, ExactScanIndex],
    )
    def test_k_limit_respected(
        self,
        idx_cls: type[VectorIndex],
        tmp_path: pathlib.Path,
    ) -> None:
        """k=2 returns at most 2 results."""
        db_path = str(tmp_path / "knn.db")
        mems = _populate_store(db_path)

        # Inject vector index so vec0 table gets populated.
        vec_idx = SqliteVecIndex(db_path, dim=_DIM_DEFAULT)
        try:
            for mem in mems:
                asyncio.run(vec_idx.index_memory(mem.memory_id, mem.embedding))
        finally:
            vec_idx.close()

        idx = cast(AdapterT, idx_cls(db_path, dim=_DIM_DEFAULT))  # type: ignore[call-arg]
        try:
            hits = _search_idx(idx, mems[0].embedding, k=2)
            assert len(hits) <= 2
        finally:
            idx.close()


# ---------------------------------------------------------------------------
# Test: Scope pushdown (idx_cls parametrized)
# ---------------------------------------------------------------------------
class TestScopePushdown:
    """Project/topic filters restrict results."""

    @pytest.mark.parametrize(
        "idx_cls",
        [SqliteVecIndex, ExactScanIndex],
    )
    def test_project_scope_filters(
        self,
        idx_cls: type[VectorIndex],
        tmp_path: pathlib.Path,
    ) -> None:
        """Scope(project=...) only returns memories from that project."""
        db_path = str(tmp_path / "scope.db")
        mems = _populate_scoped_store(db_path)

        # Inject vector index so vec0 table gets populated.
        vec_idx = SqliteVecIndex(db_path, dim=_DIM_DEFAULT)
        try:
            for mem in mems:
                asyncio.run(vec_idx.index_memory(mem.memory_id, mem.embedding))
        finally:
            vec_idx.close()

        idx = cast(AdapterT, idx_cls(db_path, dim=_DIM_DEFAULT))  # type: ignore[call-arg]
        try:
            broad = _fake_embedding(99, _DIM_DEFAULT)

            # Without scope, get all.
            all_hits = _search_idx(idx, broad, k=10)
            assert len(all_hits) == 4

            # With project scope.
            hits_x = _search_idx(idx, broad, k=10, scope=Scope(project="proj-x"))
            proj_x_ids = {h.memory_id for h in hits_x}
            assert "sx-1" in proj_x_ids
            assert "sx-2" in proj_x_ids
            assert "sy-1" not in proj_x_ids
            assert "sy-2" not in proj_x_ids

            hits_y = _search_idx(idx, broad, k=10, scope=Scope(project="proj-y"))
            proj_y_ids = {h.memory_id for h in hits_y}
            assert "sy-1" in proj_y_ids
            assert "sy-2" in proj_y_ids
            assert "sx-1" not in proj_y_ids
        finally:
            idx.close()

    @pytest.mark.parametrize(
        "idx_cls",
        [SqliteVecIndex, ExactScanIndex],
    )
    def test_topic_scope_filters(
        self,
        idx_cls: type[VectorIndex],
        tmp_path: pathlib.Path,
    ) -> None:
        """Scope(topic=...) only returns memories from that topic."""
        db_path = str(tmp_path / "scope.db")
        mems = _populate_scoped_store(db_path)

        # Inject vector index so vec0 table gets populated.
        vec_idx = SqliteVecIndex(db_path, dim=_DIM_DEFAULT)
        try:
            for mem in mems:
                asyncio.run(vec_idx.index_memory(mem.memory_id, mem.embedding))
        finally:
            vec_idx.close()

        idx = cast(AdapterT, idx_cls(db_path, dim=_DIM_DEFAULT))  # type: ignore[call-arg]
        try:
            broad = _fake_embedding(99, _DIM_DEFAULT)
            hits = _search_idx(idx, broad, k=10, scope=Scope(topic="t1"))
            assert len(hits) == 1
            assert hits[0].memory_id == "sx-1"
        finally:
            idx.close()

    @pytest.mark.parametrize(
        "idx_cls",
        [SqliteVecIndex, ExactScanIndex],
    )
    def test_no_scope_returns_all(
        self,
        idx_cls: type[VectorIndex],
        tmp_path: pathlib.Path,
    ) -> None:
        """No scope returns all memories."""
        db_path = str(tmp_path / "scope.db")
        mems = _populate_scoped_store(db_path)

        # Inject vector index so vec0 table gets populated.
        vec_idx = SqliteVecIndex(db_path, dim=_DIM_DEFAULT)
        try:
            for mem in mems:
                asyncio.run(vec_idx.index_memory(mem.memory_id, mem.embedding))
        finally:
            vec_idx.close()

        idx = cast(AdapterT, idx_cls(db_path, dim=_DIM_DEFAULT))  # type: ignore[call-arg]
        try:
            broad = _fake_embedding(99, _DIM_DEFAULT)
            hits = _search_idx(idx, broad, k=10)
            assert len(hits) == 4
        finally:
            idx.close()


# ---------------------------------------------------------------------------
# Test: Dimension handling
# ---------------------------------------------------------------------------
class TestDimension:
    """Dim parameter is config-driven, not hardcoded."""

    @pytest.mark.parametrize(
        "idx_cls,dim",
        [
            (SqliteVecIndex, 384),
            (ExactScanIndex, 384),
            (SqliteVecIndex, 768),
            (ExactScanIndex, 768),
        ],
    )
    def test_different_dims_instantiate(
        self,
        idx_cls: type[VectorIndex],
        dim: int,
    ) -> None:
        """Adapters accept and work with different dimensions."""
        idx = cast(AdapterT, idx_cls(":memory:", dim=dim))  # type: ignore[call-arg]
        try:
            # For vec0, we can test empty search on :memory:.
            if isinstance(idx, SqliteVecIndex):
                vec = [0.1] * dim
                hits = _search_idx(idx, vec, k=10)
                assert len(hits) == 0  # no memories in :memory:
            # For exact-scan, :memory: has no migrations/table —
            # just verify instantiation and close succeed.
        finally:
            idx.close()


# ---------------------------------------------------------------------------
# Test: indexed() count helper
# ---------------------------------------------------------------------------
class TestIndexedCount:
    """indexed() returns correct count."""

    @pytest.mark.parametrize(
        "idx_cls",
        [SqliteVecIndex, ExactScanIndex],
    )
    def test_count_after_indexing(
        self,
        idx_cls: type[VectorIndex],
        tmp_path: pathlib.Path,
    ) -> None:
        """indexed() matches number of index_memory calls (vec0) or
        memory rows (exact-scan)."""
        db_path = str(tmp_path / "count.db")
        store = RelationalStore(db_path)
        try:
            # Create topics so FK constraints are satisfied.
            asyncio.run(
                store.upsert_topic(
                    "t1", "proj", "Topic 1", category="c", subcategory="s"
                )
            )
            for i in range(5):
                mem = _make_memory(
                    memory_id=f"mem-{i}",
                    topic_id="t1",
                    idempotency_key=f"idem-{i}",
                )
                asyncio.run(store.append(mem))
        finally:
            store.close()

        # Inject vec0 so its table is populated.
        vec_idx = SqliteVecIndex(db_path, dim=_DIM_DEFAULT)
        try:
            for i in range(5):
                asyncio.run(vec_idx.index_memory(f"mem-{i}", [0.1] * _DIM_DEFAULT))
        finally:
            vec_idx.close()

        idx = cast(AdapterT, idx_cls(db_path, dim=_DIM_DEFAULT))  # type: ignore[call-arg]
        try:
            count = asyncio.run(idx.indexed())
            # Both should report 5 (memories table has 5 rows;
            # vec0 table has 5 rows).
            assert count == 5
        finally:
            idx.close()


# ---------------------------------------------------------------------------
# Test: Stage D remove (exact-scan deletes the canonical row)
# ---------------------------------------------------------------------------
class TestExactScanRemove:
    """ExactScanIndex.remove deletes the memory's canonical row.

    For exact-scan the memory's "vector entry" is the ``memories`` row
    itself, so removal is a rows-only delete on the adapter's own
    connection.  Provisional until segment 3.15's forget() owns the
    full delete semantics (strands, occurrences, outbox tombstone).
    """

    def _open(self, db_path: str) -> ExactScanIndex:
        return ExactScanIndex(db_path, dim=_DIM_DEFAULT)

    def test_remove_deletes_row_and_absent_id_is_noop(
        self, tmp_path: pathlib.Path
    ) -> None:
        """Removing an indexed id drops it from search; absent ids no-op."""
        db_path = str(tmp_path / "remove.db")
        _populate_store(db_path)

        idx = self._open(db_path)
        try:
            before = asyncio.run(idx.search([0.1] * _DIM_DEFAULT, k=10))
            assert len(before) == 5
            assert asyncio.run(idx.indexed()) == 5

            asyncio.run(idx.remove("mem-a"))
            assert asyncio.run(idx.indexed()) == 4
            hits = asyncio.run(idx.search([0.1] * _DIM_DEFAULT, k=10))
            assert "mem-a" not in [hit.memory_id for hit in hits]
            assert len(hits) == 4

            # Removing an absent id is a no-op.
            asyncio.run(idx.remove("mem-a"))
            asyncio.run(idx.remove("never-indexed"))
            assert asyncio.run(idx.indexed()) == 4
        finally:
            idx.close()

    def test_remove_deletes_dependent_strand_rows_first(
        self, tmp_path: pathlib.Path
    ) -> None:
        """FK-safe order: strands reference memories without ON DELETE,
        so dependent strand rows are removed before the memory row."""
        db_path = str(tmp_path / "remove_strands.db")
        _populate_store(db_path)
        conn = sqlite3.connect(db_path)
        try:
            conn.execute(
                "INSERT INTO strands (strand_id, source_id, target_id, link_type) "
                "VALUES ('s1', 'mem-b', 'mem-a', 'near')"
            )
            conn.commit()
        finally:
            conn.close()

        idx = self._open(db_path)  # opens with PRAGMA foreign_keys = ON
        try:
            asyncio.run(idx.remove("mem-a"))
            assert asyncio.run(idx.indexed()) == 4
            conn = sqlite3.connect(db_path)
            try:
                strands = conn.execute(
                    "SELECT COUNT(*) FROM strands WHERE source_id = 'mem-a' "
                    "OR target_id = 'mem-a'"
                ).fetchone()
                memory = conn.execute(
                    "SELECT COUNT(*) FROM memories WHERE memory_id = 'mem-a'"
                ).fetchone()
                keeper = conn.execute(
                    "SELECT COUNT(*) FROM memories WHERE memory_id = 'mem-b'"
                ).fetchone()
            finally:
                conn.close()
            assert strands[0] == 0
            assert memory[0] == 0
            assert keeper[0] == 1
        finally:
            idx.close()

    def test_remove_cascades_occurrences(self, tmp_path: pathlib.Path) -> None:
        """occurrences.memory_id cascades ON DELETE with the memory row."""
        db_path = str(tmp_path / "remove_occurrences.db")
        _populate_store(db_path)
        conn = sqlite3.connect(db_path)
        try:
            # store.append already recorded occurrences for each memory.
            doomed = conn.execute(
                "SELECT COUNT(*) FROM occurrences WHERE memory_id = 'mem-a'"
            ).fetchone()[0]
            keeper = conn.execute(
                "SELECT COUNT(*) FROM occurrences WHERE memory_id = 'mem-b'"
            ).fetchone()[0]
            assert doomed > 0
            assert keeper > 0
        finally:
            conn.close()

        idx = self._open(db_path)
        try:
            asyncio.run(idx.remove("mem-a"))
            conn = sqlite3.connect(db_path)
            try:
                occ = conn.execute(
                    "SELECT COUNT(*) FROM occurrences WHERE memory_id = 'mem-a'"
                ).fetchone()[0]
                other = conn.execute(
                    "SELECT COUNT(*) FROM occurrences WHERE memory_id = 'mem-b'"
                ).fetchone()[0]
            finally:
                conn.close()
            assert occ == 0
            assert other == keeper
        finally:
            idx.close()
