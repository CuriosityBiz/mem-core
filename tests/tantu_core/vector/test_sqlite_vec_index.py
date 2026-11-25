"""Vec0-specific tests for tantu_core.vector.sqlite_vec_index.

Tests:

1. **Scoped KNN regression (20-B / 2-A)** — verifies the fix for the
   scoped-KNN bug where scope filters were applied *after* vec0's k
   nearest-neighbor selection, causing scopes whose members fell outside
   the global top-k to return zero hits.

2. **Scope-column pushdown equivalence** — verifies that scope filters
   applied inside vec0's MATCH produce identical results to
   ExactScanIndex (which applies scope before LIMIT).

3. **Rebuild upgrade** — verifies that ``rebuild_for_scope()`` upgrades
   an existing vec0 table (without scope columns) to include them and
   preserves all indexed data.

4. **Index memory with scope columns** — verifies that
   ``index_memory(memory_id, embedding, project=..., topic_id=...)``
   populates the scope columns and they are queryable via scoped search.

Deterministic fixtures only (fixed fake embeddings, never real model).
"""

from __future__ import annotations

import asyncio
import math
import random
import sqlite3
import typing

from tantu_core.storage.relational_store import RelationalStore
from tantu_core.types import Memory, Scope
from tantu_core.vector.exact_scan_index import ExactScanIndex
from tantu_core.vector.sqlite_vec_index import SqliteVecIndex

_DIM = 10  # small dim for fast tests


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
        valid_from=datetime.now(UTC).isoformat(),
        created_at=datetime.now(UTC).isoformat(),
    )


# ---------------------------------------------------------------------------
# Test: Scoped KNN regression (20-B / 2-A)
# ---------------------------------------------------------------------------


class TestScopedKNNRegression:
    """Regression for the scoped-KNN bug (PR-review blocker).

    Bug: scoped queries applied vec0's ``k`` *before* the scope join
    filter — scopes whose members fell outside the global top-k
    returned fewer/zero hits.

    Fix: scope columns (``project``, ``topic_id``) are now stored in
    the vec0 virtual table so scope filters are pushed into vec0's
    MATCH — applied *before* the ``k`` limit.

    Fixture: 20 memories in ``proj-b`` with embeddings close to the
    query, 2 memories in ``proj-a`` with embeddings far from the query.
    Query with ``k=5``, ``scope=Scope(project="proj-a")`` must return
    exactly 2 hits (both proj-a rows) — not 0 (the pre-fix bug).
    """

    def test_proj_a_scope_returns_hits_when_proj_b_dominates_knn(
        self, tmp_path: typing.Any
    ) -> None:
        """20 proj-b embeddings close to query; 2 proj-a embeddings far.
        Scoped k=5 → proj-a should return both A rows (not 0)."""
        db_path = str(tmp_path / "regression.db")

        store = RelationalStore(db_path)
        try:
            asyncio.run(
                store.upsert_topic(
                    "t-a", "proj-a", "Topic A", category="c", subcategory="s"
                )
            )
            asyncio.run(
                store.upsert_topic(
                    "t-b", "proj-b", "Topic B", category="c", subcategory="s"
                )
            )

            # 20 proj-b embeddings: close to query [0.5, 0.5, 0.0, ...]
            for i in range(20):
                emb = [
                    0.5 + i * 0.005,
                    0.5,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ]
                norm = math.sqrt(sum(v * v for v in emb))
                emb = [v / norm for v in emb]
                mem = _make_memory(
                    memory_id=f"pb-{i}",
                    project="proj-b",
                    topic_id="t-b",
                    content=f"proj-b content {i}",
                    embedding=emb,
                    idempotency_key=f"idem-pb-{i}",
                )
                asyncio.run(store.append(mem))

            # 2 proj-a embeddings: far from query [0.9, 0.9, ...]
            for i in range(2):
                emb = [0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
                norm = math.sqrt(sum(v * v for v in emb))
                emb = [v / norm for v in emb]
                mem = _make_memory(
                    memory_id=f"pa-{i}",
                    project="proj-a",
                    topic_id="t-a",
                    content=f"proj-a content {i}",
                    embedding=emb,
                    idempotency_key=f"idem-pa-{i}",
                )
                asyncio.run(store.append(mem))
        finally:
            store.close()

        vec_idx = SqliteVecIndex(db_path, dim=_DIM)
        try:
            # Index all memories with scope columns.
            for i in range(20):
                emb = [
                    0.5 + i * 0.005,
                    0.5,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ]
                norm = math.sqrt(sum(v * v for v in emb))
                emb = [v / norm for v in emb]
                asyncio.run(
                    vec_idx.index_memory(
                        f"pb-{i}", emb, project="proj-b", topic_id="t-b"
                    )
                )
            for i in range(2):
                emb = [0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
                norm = math.sqrt(sum(v * v for v in emb))
                emb = [v / norm for v in emb]
                asyncio.run(
                    vec_idx.index_memory(
                        f"pa-{i}", emb, project="proj-a", topic_id="t-a"
                    )
                )

            query = _fake_embedding(99, _DIM)

            # Scoped search: k=5, scope=proj-a.
            hits = asyncio.run(
                vec_idx.search(query, k=5, scope=Scope(project="proj-a"))
            )

            # Fix verified: both proj-a rows must be returned.
            assert len(hits) == 2, (
                f"Scoped k=5 proj-a should return 2 hits, got {len(hits)}"
            )
            hit_ids = {h.memory_id for h in hits}
            assert "pa-0" in hit_ids
            assert "pa-1" in hit_ids

            # Unscoped: all 22 returned (20 pb + 2 pa).
            all_hits = asyncio.run(vec_idx.search(query, k=30))
            assert len(all_hits) == 22
        finally:
            vec_idx.close()


# ---------------------------------------------------------------------------
# Test: Scope-column pushdown equivalence with ExactScanIndex
# ---------------------------------------------------------------------------


class TestScopePushdownEquivalence:
    """Scope filters applied inside vec0's MATCH produce identical
    results to ExactScanIndex (which applies scope before LIMIT)."""

    def test_project_scope_match_exact_scan(self, tmp_path: typing.Any) -> None:
        """Scoped search (project) on vec0 returns same hits as exact-scan."""
        db_path = str(tmp_path / "scope_equiv.db")

        store = RelationalStore(db_path)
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

            configs = [
                ("mem-0", "proj-a", "t1", 1),
                ("mem-1", "proj-a", "t1", 2),
                ("mem-2", "proj-b", "t2", 3),
                ("mem-3", "proj-b", "t2", 4),
                ("mem-4", "proj-a", "t1", 5),
                ("mem-5", "proj-b", "t2", 6),
            ]
            for mid, proj, tid, seed in configs:
                emb = _fake_embedding(seed, _DIM)
                mem = _make_memory(
                    memory_id=mid,
                    project=proj,
                    topic_id=tid,
                    content=f"content {mid}",
                    embedding=emb,
                    idempotency_key=f"idem-{mid}",
                )
                asyncio.run(store.append(mem))
        finally:
            store.close()

        vec_idx = SqliteVecIndex(db_path, dim=_DIM)
        try:
            for mid, proj, tid, seed in configs:
                emb = _fake_embedding(seed, _DIM)
                asyncio.run(vec_idx.index_memory(mid, emb, project=proj, topic_id=tid))

            exact_idx = ExactScanIndex(db_path, dim=_DIM)
            try:
                query = _fake_embedding(99, _DIM)

                # Unscoped: both should return all 6.
                v_hits = asyncio.run(vec_idx.search(query, k=10))
                e_hits = asyncio.run(exact_idx.search(query, k=10))
                assert [h.memory_id for h in v_hits] == [h.memory_id for h in e_hits]

                # Project scope proj-a: vec0 should match exact-scan.
                v_a = asyncio.run(
                    vec_idx.search(query, k=10, scope=Scope(project="proj-a"))
                )
                e_a = asyncio.run(
                    exact_idx.search(query, k=10, scope=Scope(project="proj-a"))
                )
                v_ids = [h.memory_id for h in v_a]
                e_ids = [h.memory_id for h in e_a]
                assert v_ids == e_ids, f"proj-a mismatch: vec0={v_ids}, exact={e_ids}"

                # Project scope proj-b.
                v_b = asyncio.run(
                    vec_idx.search(query, k=10, scope=Scope(project="proj-b"))
                )
                e_b = asyncio.run(
                    exact_idx.search(query, k=10, scope=Scope(project="proj-b"))
                )
                assert [h.memory_id for h in v_b] == [h.memory_id for h in e_b]
            finally:
                exact_idx.close()
        finally:
            vec_idx.close()

    def test_topic_scope_match_exact_scan(self, tmp_path: typing.Any) -> None:
        """Scoped search (topic) on vec0 returns same hits as exact-scan."""
        db_path = str(tmp_path / "topic_equiv.db")

        store = RelationalStore(db_path)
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
                ("mem-a", "proj-a", "t1", 1),
                ("mem-b", "proj-a", "t1", 2),
                ("mem-c", "proj-a", "t3", 3),
                ("mem-d", "proj-b", "t2", 4),
                ("mem-e", "proj-b", "t2", 5),
            ]
            for mid, proj, tid, seed in configs:
                emb = _fake_embedding(seed, _DIM)
                mem = _make_memory(
                    memory_id=mid,
                    project=proj,
                    topic_id=tid,
                    content=f"content {mid}",
                    embedding=emb,
                    idempotency_key=f"idem-{mid}",
                )
                asyncio.run(store.append(mem))
        finally:
            store.close()

        vec_idx = SqliteVecIndex(db_path, dim=_DIM)
        try:
            for mid, proj, tid, seed in configs:
                emb = _fake_embedding(seed, _DIM)
                asyncio.run(vec_idx.index_memory(mid, emb, project=proj, topic_id=tid))

            exact_idx = ExactScanIndex(db_path, dim=_DIM)
            try:
                query = _fake_embedding(99, _DIM)

                # Topic scope t1: should return mem-a, mem-b.
                v_t = asyncio.run(vec_idx.search(query, k=10, scope=Scope(topic="t1")))
                e_t = asyncio.run(
                    exact_idx.search(query, k=10, scope=Scope(topic="t1"))
                )
                v_ids = sorted(h.memory_id for h in v_t)
                e_ids = sorted(h.memory_id for h in e_t)
                assert v_ids == e_ids, f"topic-t1 mismatch: vec0={v_ids}, exact={e_ids}"

                # Both+topic scope.
                v_bt = asyncio.run(
                    vec_idx.search(
                        query,
                        k=10,
                        scope=Scope(project="proj-a", topic="t1"),
                    )
                )
                e_bt = asyncio.run(
                    exact_idx.search(
                        query,
                        k=10,
                        scope=Scope(project="proj-a", topic="t1"),
                    )
                )
                assert [h.memory_id for h in v_bt] == [h.memory_id for h in e_bt]
            finally:
                exact_idx.close()
        finally:
            vec_idx.close()


# ---------------------------------------------------------------------------
# Test: Rebuild upgrade (old-shape vec0 → scope columns)
# ---------------------------------------------------------------------------


class TestRebuildUpgrade:
    """rebuild_for_scope() upgrades an existing vec0 table (without scope
    columns) to include them and preserves all indexed data."""

    def test_rebuild_preserves_search_results(self, tmp_path: typing.Any) -> None:
        """Pre-rebuild: 2-col vec0 with indexed data → rebuild_for_scope →
        post-rebuild: 4-col vec0, same search results, scoped queries work."""
        db_path = str(tmp_path / "rebuild.db")

        # Step 1: Create DB with migration-1 schema only.
        conn = sqlite3.connect(db_path)
        from tantu_core.storage.migrations import apply_migrations

        apply_migrations(conn)
        conn.close()

        # Step 2: Index memories using old vec0 (2-col, no scope columns).
        vec_idx = SqliteVecIndex(db_path, dim=_DIM)
        try:
            # The _ensure_schema creates a 4-col table. We simulate
            # pre-1.26 by manually creating a 2-col table instead.
            vec_idx._conn.execute("DROP TABLE IF EXISTS memories_vec")
            vec_idx._conn.execute(
                f"""\
                CREATE VIRTUAL TABLE memories_vec
                USING vec0 (
                    memory_id   TEXT PRIMARY KEY,
                    embedding   float[{_DIM}]
                )
                """
            )
            vec_idx._scope_cols_available = False  # tell adapter: old style

            # Insert a topic so memories FK resolves.
            vec_idx._conn.execute(
                "INSERT OR IGNORE INTO topics "
                "(topic_id, project, name, category, sub_category, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                ("t1", "proj-x", "Topic 1", "c", "s", "2025-01-01T00:00:00+00:00"),
            )

            # Insert embeddings into old-style vec0 (2-col).
            embeddings = {
                "m1": [0.1] * _DIM,
                "m2": [0.2] * _DIM,
                "m3": [0.3] * _DIM,
            }
            for mid, emb in embeddings.items():
                blob = _serialize(emb)
                vec_idx._conn.execute(
                    "INSERT OR REPLACE INTO memories_vec "
                    "(memory_id, embedding) VALUES (?, ?)",
                    (mid, blob),
                )
                # Also populate the memories table so rebuild can
                # repopulate vec0 via INSERT ... SELECT from memories.
                vec_idx._conn.execute(
                    "INSERT OR IGNORE INTO memories "
                    "(memory_id, project, topic_id, content, embedding, "
                    "idempotency_key, embedding_model_id, source_uri, span, "
                    "observed_at, importance, event_from, event_to, "
                    "created_at, category, sub_category, room_id, expired_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        mid,
                        "proj-x",
                        "t1",
                        f"content {mid}",
                        blob,
                        f"idem-{mid}",
                        "fake-0",
                        None,
                        None,
                        None,
                        1.0,
                        None,  # event_from — NULL per spec 2.1
                        "2025-01-01T00:00:00+00:00",  # event_to
                        "2025-01-01T00:00:00+00:00",
                        None,
                        None,
                        "",
                        None,  # expired_at
                    ),
                )
            vec_idx._conn.commit()

            # Capture pre-rebuild search results.
            query = [0.15] * _DIM
            query_blob = _serialize(query)
            pre_rows = vec_idx._conn.execute(
                "SELECT mv.memory_id, 1.0 - mv.distance AS score "
                "FROM memories_vec mv "
                "WHERE mv.embedding MATCH ? AND mv.k = ? "
                "ORDER BY mv.distance ASC",
                (query_blob, 10),
            ).fetchall()
            pre_results = [(str(r[0]), float(r[1])) for r in pre_rows]
        finally:
            vec_idx.close()

        # Step 3: Rebuild with scope columns.
        vec_idx2 = SqliteVecIndex(db_path, dim=_DIM)
        try:
            count = asyncio.run(vec_idx2.rebuild_for_scope())
            assert count == 3, f"Expected 3 repopulated rows, got {count}"
            assert asyncio.run(vec_idx2.indexed()) == 3

            # Post-rebuild search results match pre-rebuild.
            post_results = []
            for hit in asyncio.run(vec_idx2.search(query, k=10)):
                post_results.append((hit.memory_id, hit.score))

            assert len(post_results) == len(pre_results), (
                f"Result count changed: "
                f"pre={len(pre_results)}, post={len(post_results)}"
            )
            for (pre_id, pre_score), (post_id, post_score) in zip(
                pre_results, post_results
            ):
                assert pre_id == post_id
                assert abs(pre_score - post_score) < 1e-6, (
                    f"Score changed for {pre_id}: {pre_score} → {post_score}"
                )

            # Scoped queries now work (new columns available).
            # Memories were repopulated with project="proj-x".
            scope_hits = asyncio.run(
                vec_idx2.search(query, k=10, scope=Scope(project="proj-x"))
            )
            assert len(scope_hits) == 3, (
                f"proj-x scope should return 3, got {len(scope_hits)}"
            )

            # Scope that matches no memories.
            empty_scope = asyncio.run(
                vec_idx2.search(query, k=10, scope=Scope(project="proj-z"))
            )
            assert len(empty_scope) == 0
        finally:
            vec_idx2.close()


# ---------------------------------------------------------------------------
# Test: Index memory with scope columns
# ---------------------------------------------------------------------------


class TestIndexMemoryWithScope:
    """index_memory(populates project/topic_id) and scoped search
    queries those columns correctly."""

    def test_index_memory_populates_scope_columns(self, tmp_path: typing.Any) -> None:
        """index_memory with project/topic_id → scoped search uses columns."""
        db_path = str(tmp_path / "scope_cols.db")

        vec_idx = SqliteVecIndex(db_path, dim=_DIM)
        try:
            # Index memories with scope columns.
            asyncio.run(
                vec_idx.index_memory(
                    "m1", [0.1] * _DIM, project="proj-x", topic_id="t1"
                )
            )
            asyncio.run(
                vec_idx.index_memory(
                    "m2", [0.2] * _DIM, project="proj-y", topic_id="t2"
                )
            )
            asyncio.run(
                vec_idx.index_memory(
                    "m3", [0.3] * _DIM, project="proj-x", topic_id="t3"
                )
            )

            assert asyncio.run(vec_idx.indexed()) == 3

            # Scoped search by project: proj-x returns m1, m3.
            hits_x = asyncio.run(
                vec_idx.search([0.15] * _DIM, k=10, scope=Scope(project="proj-x"))
            )
            x_ids = sorted(h.memory_id for h in hits_x)
            assert x_ids == ["m1", "m3"], f"proj-x scope returned {x_ids}"

            # Scoped search by project: proj-y returns m2.
            hits_y = asyncio.run(
                vec_idx.search([0.15] * _DIM, k=10, scope=Scope(project="proj-y"))
            )
            y_ids = [h.memory_id for h in hits_y]
            assert y_ids == ["m2"], f"proj-y scope returned {y_ids}"

            # Scoped search by topic: t1 returns m1.
            hits_t1 = asyncio.run(
                vec_idx.search([0.15] * _DIM, k=10, scope=Scope(topic="t1"))
            )
            assert len(hits_t1) == 1
            assert hits_t1[0].memory_id == "m1"

            # Both scope: proj-x + t1 returns m1 only.
            hits_bt = asyncio.run(
                vec_idx.search(
                    [0.15] * _DIM,
                    k=10,
                    scope=Scope(project="proj-x", topic="t1"),
                )
            )
            assert len(hits_bt) == 1
            assert hits_bt[0].memory_id == "m1"

            # Unscoped: all 3.
            all_hits = asyncio.run(vec_idx.search([0.15] * _DIM, k=10))
            assert len(all_hits) == 3

            # Backward compat: index_memory without scope cols works
            # (empty string for both, stored in scope columns).
            asyncio.run(vec_idx.index_memory("m4", [0.4] * _DIM))
            assert asyncio.run(vec_idx.indexed()) == 4
            # Unscoped search includes m4.
            all_hits = asyncio.run(vec_idx.search([0.15] * _DIM, k=10))
            assert len(all_hits) == 4
        finally:
            vec_idx.close()


# ---------------------------------------------------------------------------
# Test: KNN limit applied after scope in vec0
# ---------------------------------------------------------------------------


class TestKNNAfterScope:
    """Verify that the k limit is applied *after* scope filtering
    (not before, as the bug caused)."""

    def test_k_applied_after_scope_filtering(self, tmp_path: typing.Any) -> None:
        """Project-scope with k=3 on a scope with 2 members returns 2
        (not 0 due to global-top-k starvation)."""
        db_path = str(tmp_path / "k_scope.db")

        store = RelationalStore(db_path)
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

            # 5 proj-b embeddings very close to query [0.7, 0.7, ...]
            for i in range(5):
                emb = [0.7 + i * 0.01, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                norm = math.sqrt(sum(v * v for v in emb))
                emb = [v / norm for v in emb]
                mem = _make_memory(
                    memory_id=f"b-{i}",
                    project="proj-b",
                    topic_id="t2",
                    content=f"proj-b {i}",
                    embedding=emb,
                    idempotency_key=f"idem-b-{i}",
                )
                asyncio.run(store.append(mem))

            # 2 proj-a embeddings farther from query [0.9, 0.9, ...]
            for i in range(2):
                emb = [0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
                norm = math.sqrt(sum(v * v for v in emb))
                emb = [v / norm for v in emb]
                mem = _make_memory(
                    memory_id=f"a-{i}",
                    project="proj-a",
                    topic_id="t1",
                    content=f"proj-a {i}",
                    embedding=emb,
                    idempotency_key=f"idem-a-{i}",
                )
                asyncio.run(store.append(mem))
        finally:
            store.close()

        vec_idx = SqliteVecIndex(db_path, dim=_DIM)
        try:
            # Index with scope columns.
            for i in range(5):
                emb = [
                    0.7 + i * 0.01,
                    0.7,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ]
                norm = math.sqrt(sum(v * v for v in emb))
                emb = [v / norm for v in emb]
                asyncio.run(
                    vec_idx.index_memory(f"b-{i}", emb, project="proj-b", topic_id="t2")
                )
            for i in range(2):
                emb = [0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
                norm = math.sqrt(sum(v * v for v in emb))
                emb = [v / norm for v in emb]
                asyncio.run(
                    vec_idx.index_memory(f"a-{i}", emb, project="proj-a", topic_id="t1")
                )

            query = [0.7, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

            # Scoped k=3 on proj-a (only 2 members) → returns 2.
            hits = asyncio.run(
                vec_idx.search(query, k=3, scope=Scope(project="proj-a"))
            )
            assert len(hits) == 2, f"proj-a scoped k=3 should return 2, got {len(hits)}"

            # Scoped k=3 on proj-b (5 members) → returns 3.
            hits_b = asyncio.run(
                vec_idx.search(query, k=3, scope=Scope(project="proj-b"))
            )
            assert len(hits_b) == 3, (
                f"proj-b scoped k=3 should return 3, got {len(hits_b)}"
            )
        finally:
            vec_idx.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _serialize(embedding: list[float]) -> bytes:
    """Serialize embedding to float32 BLOB (same as relational_store)."""
    import math

    # Normalize (same as normalize_embedding).
    norm = math.sqrt(sum(v * v for v in embedding))
    if norm > 0:
        embedding = [v / norm for v in embedding]
    import sqlite_vec

    return sqlite_vec.serialize_float32(embedding)
