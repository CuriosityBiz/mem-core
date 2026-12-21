"""Vec0-specific tests for mem_core.vector.sqlite_vec_index.

Tests:

1. **Scoped KNN regression (20-B / 2-A)** — verifies the fix for the
   scoped-KNN bug where scope filters were applied *after* vec0's k
   nearest-neighbor selection, causing scopes whose members fell outside
   the global top-k to return zero hits.

2. **Scope-column pushdown equivalence** — verifies that scope filters
   applied inside vec0's MATCH produce identical results to a pure-Python
   brute-force cosine oracle (the retired :class:`ExactScanIndex`'s role;
   single-copy embeddings, plan §10 L5b).

3. **Rebuild upgrade** — verifies that ``rebuild_for_scope()`` upgrades
   an existing vec0 table (without scope columns) to include them and
   repopulates it FROM the shared Lance table (the vector store of
   record — SQLite holds no embedding blobs any more).

4. **Index memory with scope columns** — verifies that
   ``index_memory(memory_id, embedding, project=..., topic_id=...)``
   populates the scope columns and they are queryable via scoped search.

Single-copy embeddings (plan §10, L5b): file-backed SqliteVecIndex
adapters compose the shared Lance table, so every test in this module
needs the ``lancedb`` extra (skip locally, fail under
``MEM_CORE_REQUIRE_LANCEDB=1`` — the standard optional-engine contract).

Deterministic fixtures only (fixed fake embeddings, never real model).
"""

from __future__ import annotations

import asyncio
import importlib.util
import math
import os
import random
import sqlite3
import typing

import pytest

from mem_core.storage.relational_store import RelationalStore
from mem_core.types import Memory, Scope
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


def _brute_force_top_k(
    records: list[tuple[str, str, str, list[float]]],
    query: list[float],
    k: int,
    *,
    project: str | None = None,
    topic: str | None = None,
) -> list[str]:
    """Pure-Python cosine top-k — the retired ExactScanIndex's oracle role.

    Records are ``(memory_id, project, topic_id, unit_vector)``.  Scope
    filters apply BEFORE the k limit (the semantics the vec0 scope
    pushdown must match).  Ties break by memory_id for determinism.

    Args:
        records: The corpus to rank.
        query: Query vector.
        k: Result limit.
        project: Optional project scope filter.
        topic: Optional topic scope filter.

    Returns:
        memory_ids in ranked order (highest cosine first).
    """
    scored: list[tuple[float, str]] = []
    for memory_id, proj, tid, vec in records:
        if project is not None and proj != project:
            continue
        if topic is not None and tid != topic:
            continue
        similarity = sum(q * v for q, v in zip(query, vec, strict=True))
        scored.append((similarity, memory_id))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [memory_id for _, memory_id in scored[:k]]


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
        self, tmp_path: typing.Any, lance_installed: None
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
# Test: Scope-column pushdown equivalence with a brute-force oracle
# ---------------------------------------------------------------------------


class TestScopePushdownEquivalence:
    """Scope filters applied inside vec0's MATCH produce identical
    results to a pure-Python cosine oracle that applies scope before
    the k limit (the retired ExactScanIndex's role, plan §10 L5b)."""

    def test_project_scope_match_oracle(
        self, tmp_path: typing.Any, lance_installed: None
    ) -> None:
        """Scoped search (project) on vec0 returns same hits as the oracle."""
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
            records: list[tuple[str, str, str, list[float]]] = []
            for mid, proj, tid, seed in configs:
                emb = _fake_embedding(seed, _DIM)
                records.append((mid, proj, tid, emb))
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

            query = _fake_embedding(99, _DIM)

            # Unscoped: both should return all 6.
            v_hits = asyncio.run(vec_idx.search(query, k=10))
            expected = _brute_force_top_k(records, query, 10)
            assert [h.memory_id for h in v_hits] == expected

            # Project scope proj-a: vec0 should match the oracle.
            v_a = asyncio.run(
                vec_idx.search(query, k=10, scope=Scope(project="proj-a"))
            )
            expected_a = _brute_force_top_k(records, query, 10, project="proj-a")
            v_ids = [h.memory_id for h in v_a]
            assert v_ids == expected_a, (
                f"proj-a mismatch: vec0={v_ids}, oracle={expected_a}"
            )

            # Project scope proj-b.
            v_b = asyncio.run(
                vec_idx.search(query, k=10, scope=Scope(project="proj-b"))
            )
            expected_b = _brute_force_top_k(records, query, 10, project="proj-b")
            assert [h.memory_id for h in v_b] == expected_b
        finally:
            vec_idx.close()

    def test_topic_scope_match_oracle(
        self, tmp_path: typing.Any, lance_installed: None
    ) -> None:
        """Scoped search (topic) on vec0 returns same hits as the oracle."""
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
            records: list[tuple[str, str, str, list[float]]] = []
            for mid, proj, tid, seed in configs:
                emb = _fake_embedding(seed, _DIM)
                records.append((mid, proj, tid, emb))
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

            query = _fake_embedding(99, _DIM)

            # Topic scope t1: should return mem-a, mem-b.
            v_t = asyncio.run(vec_idx.search(query, k=10, scope=Scope(topic="t1")))
            expected_t = sorted(_brute_force_top_k(records, query, 10, topic="t1"))
            v_ids = sorted(h.memory_id for h in v_t)
            assert v_ids == expected_t, (
                f"topic-t1 mismatch: vec0={v_ids}, oracle={expected_t}"
            )

            # Both+topic scope.
            v_bt = asyncio.run(
                vec_idx.search(
                    query,
                    k=10,
                    scope=Scope(project="proj-a", topic="t1"),
                )
            )
            expected_bt = _brute_force_top_k(
                records, query, 10, project="proj-a", topic="t1"
            )
            assert [h.memory_id for h in v_bt] == expected_bt
        finally:
            vec_idx.close()


# ---------------------------------------------------------------------------
# Test: Rebuild upgrade (old-shape vec0 → scope columns, from Lance)
# ---------------------------------------------------------------------------


class TestRebuildUpgrade:
    """rebuild_for_scope() upgrades an existing vec0 table (without scope
    columns) to include them, repopulating FROM the shared Lance table
    (single-copy embeddings, plan §10.3 — SQLite holds no vectors)."""

    def test_rebuild_preserves_search_results(
        self, tmp_path: typing.Any, lance_installed: None
    ) -> None:
        """Index via the double-write path, degrade vec0 to the old 2-column
        shape, rebuild_for_scope → 4-col vec0 repopulated from Lance, same
        search results, scoped queries work."""
        db_path = str(tmp_path / "rebuild.db")

        # Step 1: Create DB with migration schema.
        conn = sqlite3.connect(db_path)
        from mem_core.storage.migrations import apply_migrations

        apply_migrations(conn)
        conn.close()

        # Step 2: Index memories through the adapter (double-write:
        # Lance first — the vector store of record — then vec0).
        vec_idx = SqliteVecIndex(db_path, dim=_DIM)
        try:
            # Insert a topic so memories FK resolves.
            vec_idx._conn.execute(
                "INSERT OR IGNORE INTO topics "
                "(topic_id, project, name, category, sub_category, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                ("t1", "proj-x", "Topic 1", "c", "s", "2025-01-01T00:00:00+00:00"),
            )

            # Insert canonical memories (no embedding column — the store
            # carries no vectors any more) and index their vectors.
            embeddings = {
                "m1": [0.1] * _DIM,
                "m2": [0.2] * _DIM,
                "m3": [0.3] * _DIM,
            }
            for mid, emb in embeddings.items():
                vec_idx._conn.execute(
                    "INSERT OR IGNORE INTO memories "
                    "(memory_id, project, topic_id, content, "
                    "idempotency_key, embedding_model_id, source_uri, span, "
                    "observed_at, importance, event_from, event_to, "
                    "created_at, category, sub_category, room_id, expired_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        mid,
                        "proj-x",
                        "t1",
                        f"content {mid}",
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
            for mid, emb in embeddings.items():
                asyncio.run(vec_idx.index_memory(mid, emb))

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

            # Degrade vec0 to the pre-1.26 shape: drop the 4-col table,
            # recreate a 2-col one, and insert blobs directly (the Lance
            # side — the vector store of record — keeps all rows).
            vec_idx._conn.execute("DROP TABLE memories_vec")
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
            for mid, emb in embeddings.items():
                blob = _serialize(emb)
                vec_idx._conn.execute(
                    "INSERT OR REPLACE INTO memories_vec "
                    "(memory_id, embedding) VALUES (?, ?)",
                    (mid, blob),
                )
            vec_idx._conn.commit()
        finally:
            vec_idx.close()

        # Step 3: Rebuild — upgrades to scope columns and repopulates
        # FROM the shared Lance table.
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

    def test_rebuild_derives_from_lance_not_sqlite(
        self, tmp_path: typing.Any, lance_installed: None
    ) -> None:
        """The derivation source is the Lance table: a vec0 row whose
        vector was never written to Lance does NOT survive a rebuild,
        and a Lance row missing from vec0 does (plan §10.3)."""
        db_path = str(tmp_path / "derive.db")

        conn = sqlite3.connect(db_path)
        from mem_core.storage.migrations import apply_migrations

        apply_migrations(conn)
        conn.close()

        vec_idx = SqliteVecIndex(db_path, dim=_DIM)
        try:
            vec_idx._conn.execute(
                "INSERT OR IGNORE INTO topics "
                "(topic_id, project, name, category, sub_category, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                ("t1", "proj-x", "Topic 1", "c", "s", "2025-01-01T00:00:00+00:00"),
            )
            vec_idx._conn.execute(
                "INSERT OR IGNORE INTO memories "
                "(memory_id, project, topic_id, content, idempotency_key, "
                "embedding_model_id, source_uri, span, observed_at, importance, "
                "event_from, event_to, created_at, category, sub_category, "
                "room_id, expired_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "m1",
                    "proj-x",
                    "t1",
                    "content m1",
                    "idem-m1",
                    "fake-0",
                    None,
                    None,
                    None,
                    1.0,
                    None,
                    "2025-01-01T00:00:00+00:00",
                    "2025-01-01T00:00:00+00:00",
                    None,
                    None,
                    "",
                    None,
                ),
            )
            vec_idx._conn.commit()
            # Canonical write through the adapter: Lance + vec0.
            asyncio.run(vec_idx.index_memory("m1", [0.1] * _DIM))
            # A vec0-only row (never written to Lance): the mirror must
            # not keep it after a rebuild — Lance is the source of record.
            blob = _serialize([0.9] * _DIM)
            vec_idx._conn.execute(
                "INSERT OR REPLACE INTO memories_vec "
                "(memory_id, embedding, project, topic_id) VALUES (?, ?, ?, ?)",
                ("ghost", blob, "proj-x", "t1"),
            )
            vec_idx._conn.commit()
            assert asyncio.run(vec_idx.indexed()) == 2
        finally:
            vec_idx.close()

        vec_idx2 = SqliteVecIndex(db_path, dim=_DIM)
        try:
            count = asyncio.run(vec_idx2.rebuild_for_scope())
            assert count == 1, f"Only the Lance row survives: got {count}"
            ids = {
                h.memory_id for h in asyncio.run(vec_idx2.search([0.1] * _DIM, k=10))
            }
            assert ids == {"m1"}
        finally:
            vec_idx2.close()


# ---------------------------------------------------------------------------
# Test: store=sqlite rebuild atomicity (review fix round, plan 2026-12-21)
# ---------------------------------------------------------------------------


class _CopyFailureConnection:
    """Connection proxy that fails mid-rebuild: the first INSERT after
    the vec0 DROP raises — a simulated copy failure between the DROP and
    the copy of the store of record."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._armed = False

    def execute(self, sql: str, *args: typing.Any, **kwargs: typing.Any) -> typing.Any:
        # The port's copy statement (plan 2026-12-22): INSERT OR IGNORE
        # under replace_all writes into the table the DROP just created.
        if self._armed and sql.startswith("INSERT OR IGNORE INTO memories_vec"):
            raise RuntimeError("simulated copy failure mid-rebuild")
        result = self._conn.execute(sql, *args, **kwargs)
        if sql.startswith("DROP TABLE"):
            self._armed = True
        return result

    def executemany(
        self, sql: str, *args: typing.Any, **kwargs: typing.Any
    ) -> typing.Any:
        # The port copies rows in ONE executemany (plan 2026-12-22).
        return self.execute(sql, *args, **kwargs)

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()

    def __getattr__(self, name: str) -> typing.Any:
        return getattr(self._conn, name)


class TestSqliteRebuildAtomicity:
    """rebuild_for_scope() under ``store="sqlite"`` runs the whole
    read + drop + rebuild + copy under ONE BEGIN IMMEDIATE: vec0 IS the
    store of record (plan 2026-12-21 §3.2), so a failure between the
    DROP and the copy must roll the table back — never lose it."""

    def _seed(self, db_path: str) -> SqliteVecIndex:
        """store=sqlite index over a migrated DB with two vec0 rows."""
        conn = sqlite3.connect(db_path)
        from mem_core.storage.migrations import apply_migrations

        apply_migrations(conn)
        conn.close()
        vec_idx = SqliteVecIndex(db_path, dim=_DIM, store="sqlite")
        for mid, emb in (("m1", [0.1] * _DIM), ("m2", [0.2] * _DIM)):
            vec_idx._conn.execute(
                "INSERT OR REPLACE INTO memories_vec "
                "(memory_id, embedding, project, topic_id) "
                "VALUES (?, ?, ?, ?)",
                (mid, _serialize(emb), "proj-x", "t1"),
            )
        vec_idx._conn.commit()
        return vec_idx

    def test_copy_failure_leaves_previous_store_intact(
        self, tmp_path: typing.Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A simulated copy failure rolls the DROP back: both rows
        survive, and the shape marker stays truthful."""
        db_path = str(tmp_path / "atomic.db")
        vec_idx = self._seed(db_path)
        try:
            real_conn = vec_idx._conn
            monkeypatch.setattr(vec_idx, "_conn", _CopyFailureConnection(real_conn))
            with pytest.raises(RuntimeError, match="simulated copy failure"):
                asyncio.run(vec_idx.rebuild_for_scope())

            # The DROP rolled back: the store of record is intact.
            rows = real_conn.execute(
                "SELECT memory_id FROM memories_vec ORDER BY memory_id"
            ).fetchall()
            assert [str(r[0]) for r in rows] == ["m1", "m2"]
        finally:
            vec_idx.close()

    def test_rebuild_success_copies_rows(self, tmp_path: typing.Any) -> None:
        """The happy path of the transactional rewrite: no failure, the
        rows are copied into the rebuilt table."""
        db_path = str(tmp_path / "atomic_ok.db")
        vec_idx = self._seed(db_path)
        try:
            count = asyncio.run(vec_idx.rebuild_for_scope())
            assert count == 2
            rows = vec_idx._conn.execute(
                "SELECT memory_id FROM memories_vec ORDER BY memory_id"
            ).fetchall()
            assert [str(r[0]) for r in rows] == ["m1", "m2"]
        finally:
            vec_idx.close()


# ---------------------------------------------------------------------------
# Test: Index memory with scope columns
# ---------------------------------------------------------------------------


class TestIndexMemoryWithScope:
    """index_memory(populates project/topic_id) and scoped search
    queries those columns correctly."""

    def test_index_memory_populates_scope_columns(
        self, tmp_path: typing.Any, lance_installed: None
    ) -> None:
        """index_memory with project/topic_id → scoped search uses columns."""
        db_path = str(tmp_path / "scope_cols.db")

        # Canonical rows first — index_memory reads content/scope from
        # the memories table (single-copy: the canonical row must exist).
        store = RelationalStore(db_path)
        try:
            for topic, project in (
                ("t1", "proj-x"),
                ("t2", "proj-y"),
                ("t3", "proj-x"),
            ):
                asyncio.run(
                    store.upsert_topic(
                        topic, project, topic, category="c", subcategory="s"
                    )
                )
            for mid, project, topic in (
                ("m1", "proj-x", "t1"),
                ("m2", "proj-y", "t2"),
                ("m3", "proj-x", "t3"),
                ("m4", "proj-x", "t1"),
            ):
                asyncio.run(
                    store.append(
                        _make_memory(
                            memory_id=mid,
                            project=project,
                            topic_id=topic,
                            content=f"content {mid}",
                            idempotency_key=f"idem-{mid}",
                        )
                    )
                )
        finally:
            store.close()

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
            # (looked up from the memories table, stored in scope columns).
            asyncio.run(vec_idx.index_memory("m4", [0.4] * _DIM))
            assert asyncio.run(vec_idx.indexed()) == 4
            # Unscoped search includes m4.
            all_hits = asyncio.run(vec_idx.search([0.15] * _DIM, k=10))
            assert len(all_hits) == 4
            # m4's scope came from the memories lookup (proj-x/t1).
            hits_m4 = asyncio.run(
                vec_idx.search(
                    [0.4] * _DIM, k=10, scope=Scope(project="proj-x", topic="t1")
                )
            )
            assert "m4" in {h.memory_id for h in hits_m4}
        finally:
            vec_idx.close()


# ---------------------------------------------------------------------------
# Test: KNN limit applied after scope in vec0
# ---------------------------------------------------------------------------


class TestKNNAfterScope:
    """Verify that the k limit is applied *after* scope filtering
    (not before, as the bug caused)."""

    def test_k_applied_after_scope_filtering(
        self, tmp_path: typing.Any, lance_installed: None
    ) -> None:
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


# ---------------------------------------------------------------------------
# Test: reconcile ordering (PR #21 wave A, item 2)
# ---------------------------------------------------------------------------


class TestSynchronizeOrdering:
    """``synchronize`` must not rebuild when only the ORDER differs.

    Bug: ``expected`` was built in Lance insertion order while ``indexed``
    was fetched ``ORDER BY memory_id`` — once a merge_insert fast-path
    write left the Lance table in non-lexicographic order, the two lists
    never compared equal and EVERY start fired a full vec0 rebuild.
    Fix: sort ``expected`` by memory_id (unique TEXT PK — a total order).

    The derivation order is pinned SYNTHETICALLY (the task's sanctioned
    alternative to waiting for the engine's scan order to drift): the
    real ``iter_lance_vectors`` rows are re-ordered into a forced
    non-lexicographic sequence before the reconcile compares them
    against the sorted vec0 mirror.  This is deterministic — Lance's
    physical scan order is an implementation detail that a republish can
    mask.
    """

    def test_non_lexical_derivation_order_does_not_trigger_rebuild(
        self,
        tmp_path: typing.Any,
        lance_installed: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Two memories, derivation order forced to m-z BEFORE m-a.

        Asserts (a) the forced derivation order is genuinely different
        from the sorted vec0 mirror (premise), (b) synchronize does NOT
        drop/rebuild the vec0 table (spy on ``_ensure_schema``, which
        only the rebuild path calls), and (c) the result is correct
        (both rows present, search works, mirror content unchanged).
        """
        db_path = str(tmp_path / "ordering.db")
        store = RelationalStore(db_path)
        try:
            asyncio.run(
                store.upsert_topic(
                    "t-a", "proj-a", "Topic A", category="c", subcategory="s"
                )
            )
            # Interleaved canonical appends: m-z FIRST, then m-a.
            for memory_id, key, seed in (("m-z", "idem-z", 1), ("m-a", "idem-a", 2)):
                asyncio.run(
                    store.append(
                        _make_memory(
                            memory_id=memory_id,
                            project="proj-a",
                            topic_id="t-a",
                            content=f"content {memory_id}",
                            embedding=_fake_embedding(seed),
                            idempotency_key=key,
                        )
                    )
                )
        finally:
            store.close()

        vec_idx = SqliteVecIndex(db_path, dim=_DIM)
        try:
            # Double-write in the interleaved order (Lance first).
            asyncio.run(
                vec_idx.index_memory(
                    "m-z", _fake_embedding(1), project="proj-a", topic_id="t-a"
                )
            )
            asyncio.run(
                vec_idx.index_memory(
                    "m-a", _fake_embedding(2), project="proj-a", topic_id="t-a"
                )
            )

            # Force the derivation read into a non-lexicographic order:
            # m-z BEFORE m-a, whatever the engine's physical order is.
            # synchronize() imports the reader lazily from the Lance
            # module (plan 2026-12-21 §3.2 — the sqlite_vec module loads
            # without the extra), so the patch target is that module.
            from mem_core.vector import lancedb_index as lbi

            real_reader = lbi.iter_lance_vectors

            def forced_order(db_path_arg: str, **kwargs: typing.Any):
                dim, rows = real_reader(db_path_arg, **kwargs)
                by_id = {row[0]: row for row in rows}
                assert {"m-z", "m-a"} <= set(by_id), "both rows must be in Lance"
                return dim, [by_id["m-z"], by_id["m-a"]]

            monkeypatch.setattr(lbi, "iter_lance_vectors", forced_order)

            # (a) Premise: the forced expected order differs from the
            #     sorted vec0 mirror the reconcile compares against.
            _dim, forced_rows = forced_order(db_path)
            indexed_ids = [
                r[0]
                for r in vec_idx._conn.execute(
                    "SELECT memory_id FROM memories_vec ORDER BY memory_id"
                ).fetchall()
            ]
            assert [r[0] for r in forced_rows] == ["m-z", "m-a"]
            assert indexed_ids == ["m-a", "m-z"]
            assert [r[0] for r in forced_rows] != indexed_ids

            # (b) synchronize must NOT rebuild — spy on _ensure_schema,
            #     which only the rebuild path calls (the spy is installed
            #     after construction, so init's call is not counted).
            calls = 0
            original = vec_idx._ensure_schema

            def counted() -> None:
                nonlocal calls
                calls += 1
                original()

            vec_idx._ensure_schema = counted  # type: ignore[method-assign]
            vec_idx.synchronize()
            assert calls == 0, (
                "synchronize rebuilt the vec0 table: non-lexical Lance "
                "order vs sorted vec0 order compared unequal"
            )
            vec_idx.synchronize()
            assert calls == 0, "second synchronize rebuilt the vec0 table"

            # (c) Correct result: both rows present, mirror intact,
            #     search works.
            rows = vec_idx._conn.execute(
                "SELECT memory_id FROM memories_vec ORDER BY memory_id"
            ).fetchall()
            assert [r[0] for r in rows] == ["m-a", "m-z"]
            hits = asyncio.run(vec_idx.search(_fake_embedding(2), k=5))
            assert {hit.memory_id for hit in hits} == {"m-a", "m-z"}
        finally:
            vec_idx.close()
