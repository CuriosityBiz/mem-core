"""Behavioral parity for configured SQLite and real LanceDB vector indexes.

The same contracts exercise both adapters.  The seeded evaluation additionally
compares 200 searches with a pure-Python cosine oracle (the retired
ExactScanIndex's role — single-copy embeddings, plan §10 L5b).  Only the
embedding inputs are synthetic; every vector database operation is real.

Single-copy embeddings (plan §10, L5b): BOTH backends run over the Lance
store (cells A/B, plan 2026-12-21 §1.2) — the sqlite_vec engine derives its
vec0 mirror from the shared Lance table (plan §10.3) — so every case in
this module is Lance-gated.
"""

from __future__ import annotations

import asyncio
import importlib.util
import math
import os
import random
import shutil
import sqlite3
import subprocess
import sys
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from mem_core.config import VectorIndexConfig
from mem_core.embedding.fake_provider import FakeEmbedder
from mem_core.ports import VectorIndex
from mem_core.reembed import run as reembed
from mem_core.storage.relational_store import RelationalStore
from mem_core.types import Memory, Scope
from mem_core.vector.factory import build_vector_index


def _require_lance() -> None:
    """Skip optional tests locally, but fail a required-Lance CI environment."""
    if importlib.util.find_spec("lancedb") is None:
        if os.environ.get("MEM_CORE_REQUIRE_LANCEDB") == "1":
            pytest.fail("LanceDB tests require the installed lancedb extra")
        pytest.skip("Install the lancedb extra to run actual LanceDB tests")


@pytest.fixture(params=["sqlite_vec", "lancedb"])
def backend(request: pytest.FixtureRequest) -> str:
    """Run each storage-independent behavior against both selected engines.

    Single-copy embeddings (plan §10.3): the sqlite_vec default engine
    derives its vectors from the shared Lance table, so BOTH backends
    require the extra — the gate applies to every case.
    """
    _require_lance()
    return str(request.param)


def _cosine_top_k(
    records: list[tuple[str, str, str, list[float]]],
    query: list[float],
    k: int,
    *,
    project: str | None = None,
    topic: str | None = None,
) -> list[str]:
    """Pure-Python cosine top-k — the retired ExactScanIndex's oracle role.

    Records are ``(memory_id, project, topic_id, vector)``; vectors are
    normalized here (cosine).  Scope applies before the k limit.  Ties
    break by memory_id for determinism.
    """

    def _unit(vec: list[float]) -> list[float]:
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm > 0 else vec

    q = _unit(query)
    scored: list[tuple[float, str]] = []
    for memory_id, proj, tid, vec in records:
        if project is not None and proj != project:
            continue
        if topic is not None and tid != topic:
            continue
        u = _unit(vec)
        similarity = sum(a * b for a, b in zip(q, u, strict=True))
        scored.append((similarity, memory_id))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [memory_id for _, memory_id in scored[:k]]


def _index(path: Path, backend: str, dim: int = 3) -> Any:
    """Construct the production configured vector adapter.

    Both engines run over the LANCE store (cells A/B, plan 2026-12-21
    §1.2): the sqlite_vec engine derives its vec0 mirror from the shared
    Lance table, the lancedb engine searches it directly — the parity
    surface of this module is the engine axis, not the store axis.
    """
    return build_vector_index(
        path, dim=dim, config=VectorIndexConfig(store="lance", backend=backend)
    )


@pytest.fixture()
def pair(tmp_path: Path, backend: str) -> Generator[tuple[RelationalStore, Any]]:
    """Return a canonical store and its selected index on a real local file."""
    path = tmp_path / "memory.db"
    store = RelationalStore(path)
    index = _index(path, backend)
    try:
        yield store, index
    finally:
        index.close()
        store.close()


async def _append(
    store: RelationalStore,
    memory_id: str,
    vector: list[float],
    *,
    project: str = "alpha",
    topic: str = "topic-alpha",
    model: str = "fake",
) -> Memory:
    """Append canonical content with a unique id and fully specified scope."""
    await store.upsert_topic(topic, project, topic)
    memory = Memory(
        memory_id=memory_id,
        project=project,
        topic_id=topic,
        content=f"Verbatim content for {memory_id}: café 東京.",
        embedding=vector,
        idempotency_key=memory_id,
        embedding_model_id=model,
        source_uri=f"fixture://{memory_id}",
        span="0-1",
        observed_at="2026-12-07T00:00:00+00:00",
    )
    await store.append(memory)
    return memory


def test_empty_store_and_port(pair: tuple[RelationalStore, Any]) -> None:
    """The configured adapter satisfies the port and searches empty stores."""
    _, index = pair
    assert isinstance(index, VectorIndex)
    assert asyncio.run(index.indexed()) == 0
    assert asyncio.run(index.search([1.0, 0.0, 0.0])) == []


def test_knn_normalization_scores_and_limit(
    pair: tuple[RelationalStore, Any],
) -> None:
    """Non-unit vectors retain the established normalized Euclidean scores."""
    store, index = pair

    async def check() -> None:
        rows = [
            ("same", [2.0, 0.0, 0.0]),
            ("near", [8.0, 6.0, 0.0]),
            ("orthogonal", [0.0, 3.0, 0.0]),
            ("opposite", [-7.0, 0.0, 0.0]),
        ]
        for memory_id, vector in rows:
            await _append(store, memory_id, vector)
            await index.index_memory(memory_id, vector)
        hits = await index.search([9.0, 0.0, 0.0], k=3)
        assert [hit.memory_id for hit in hits] == ["same", "near", "orthogonal"]
        assert [hit.rank for hit in hits] == [1, 2, 3]
        assert [hit.score for hit in hits] == pytest.approx(
            [1.0, 1.0 - math.sqrt(0.4), 1.0 - math.sqrt(2.0)], abs=2e-6
        )
        assert await index.indexed() == 4

    asyncio.run(check())


@pytest.mark.parametrize("scope_kind", ["project", "topic", "both", "missing"])
def test_scope_precedes_top_k(
    pair: tuple[RelationalStore, Any], scope_kind: str
) -> None:
    """Many nearer foreign vectors cannot starve the selected project/topic."""
    store, index = pair

    async def check() -> None:
        for i in range(12):
            memory_id = f"foreign-{i}"
            vector = [1.0, 0.01 * i, 0.0]
            await _append(
                store, memory_id, vector, project="foreign", topic="foreign-topic"
            )
            await index.index_memory(memory_id, vector)
        for memory_id, vector in [
            ("wanted-first", [0.0, 1.0, 0.0]),
            ("wanted-second", [-1.0, 0.0, 0.0]),
        ]:
            await _append(store, memory_id, vector)
            await index.index_memory(memory_id, vector)
        scopes = {
            "project": Scope(project="alpha"),
            "topic": Scope(topic="topic-alpha"),
            "both": Scope(project="alpha", topic="topic-alpha"),
            "missing": Scope(project="unknown"),
        }
        hits = await index.search([1.0, 0.0, 0.0], k=2, scope=scopes[scope_kind])
        assert [hit.memory_id for hit in hits] == (
            [] if scope_kind == "missing" else ["wanted-first", "wanted-second"]
        )

    asyncio.run(check())


def test_scope_values_are_literals(pair: tuple[RelationalStore, Any]) -> None:
    """Apostrophes, backslashes and SQL-looking scope names stay literal."""
    store, index = pair

    async def check() -> None:
        project = "team' OR 1=1 --"
        topic = "O'Reilly\\docs"
        await _append(store, "allowed", [0.0, 1.0, 0.0], project=project, topic=topic)
        await index.index_memory("allowed", [0.0, 1.0, 0.0])
        await _append(store, "foreign", [1.0, 0.0, 0.0])
        await index.index_memory("foreign", [1.0, 0.0, 0.0])
        hits = await index.search(
            [1.0, 0.0, 0.0], k=10, scope=Scope(project=project, topic=topic)
        )
        assert [hit.memory_id for hit in hits] == ["allowed"]

    asyncio.run(check())


def test_upsert_is_idempotent_and_replaces_old_vector(
    pair: tuple[RelationalStore, Any],
) -> None:
    """Retrying an index write cannot duplicate a memory or retain its old vector."""
    store, index = pair

    async def check() -> None:
        original = await _append(store, "changed", [-1.0, 0.0, 0.0])
        await _append(store, "other", [0.0, 1.0, 0.0])
        await index.index_memory("changed", original.embedding)
        await index.index_memory("other", [0.0, 1.0, 0.0])
        for _ in range(3):
            await index.index_memory("changed", original.embedding)
        assert await index.indexed() == 2
        assert (await index.search([1.0, 0.0, 0.0], k=1))[0].memory_id == "other"
        # Single-copy embeddings (plan §10): the ONLY vector write is
        # index_memory — replacing the vector replaces the stored copy.
        await index.index_memory("changed", [1.0, 0.0, 0.0])
        assert await index.indexed() == 2
        assert (await index.search([1.0, 0.0, 0.0], k=1))[0].memory_id == "changed"
        stored = await store.find_memory("changed")
        assert stored is not None
        assert stored.content == original.content
        assert stored.source_uri == original.source_uri

    asyncio.run(check())


def test_remove_deletes_entry_and_absent_id_is_noop(
    pair: tuple[RelationalStore, Any],
) -> None:
    """Stage D: removing an indexed id drops it from search on this backend.

    The index is reconciled (searched once) before removal so both
    adapters' sync caches reflect the canonical rows; no canonical write
    follows the removal, so the derived delete holds.  Durable removal
    across canonical writes is segment 3.15's forget(); see the adapter
    docstrings for the provisional window.
    """
    store, index = pair

    async def check() -> None:
        await _append(store, "doomed", [1.0, 0.0, 0.0])
        await _append(store, "keeper", [0.0, 1.0, 0.0])
        await index.index_memory("doomed", [1.0, 0.0, 0.0])
        await index.index_memory("keeper", [0.0, 1.0, 0.0])
        assert await index.indexed() == 2
        assert [hit.memory_id for hit in await index.search([1.0, 0.0, 0.0], k=10)] == [
            "doomed",
            "keeper",
        ]
        await index.remove("doomed")
        assert await index.indexed() == 1
        assert [hit.memory_id for hit in await index.search([1.0, 0.0, 0.0], k=10)] == [
            "keeper"
        ]
        # Removing an absent id is a no-op; counts stay consistent.
        await index.remove("doomed")
        await index.remove("never-indexed")
        assert await index.indexed() == 1
        assert [hit.memory_id for hit in await index.search([1.0, 0.0, 0.0], k=10)] == [
            "keeper"
        ]

    asyncio.run(check())


def test_query_dimension_mismatch_is_not_silently_accepted(
    pair: tuple[RelationalStore, Any],
) -> None:
    """Malformed query dimensions fail instead of producing unrelated matches."""
    store, index = pair

    async def check() -> None:
        await _append(store, "one", [1.0, 0.0, 0.0])
        await index.index_memory("one", [1.0, 0.0, 0.0])
        with pytest.raises((ValueError, RuntimeError, sqlite3.OperationalError)):
            await index.search([1.0, 0.0], k=1)
        assert (await index.search([1.0, 0.0, 0.0], k=1))[0].memory_id == "one"

    asyncio.run(check())


def test_zero_vectors_return_finite_scores(
    pair: tuple[RelationalStore, Any],
) -> None:
    """A zero vector follows Euclidean behavior without NaN scores."""
    store, index = pair

    async def check() -> None:
        await _append(store, "zero", [0.0, 0.0, 0.0])
        await index.index_memory("zero", [0.0, 0.0, 0.0])
        await _append(store, "nonzero", [1.0, 0.0, 0.0])
        await index.index_memory("nonzero", [1.0, 0.0, 0.0])
        hits = await index.search([0.0, 0.0, 0.0], k=2)
        assert [hit.memory_id for hit in hits] == ["zero", "nonzero"]
        assert [hit.score for hit in hits] == pytest.approx([1.0, 0.0])

    asyncio.run(check())


def test_existing_memories_backfill_and_persist(tmp_path: Path, backend: str) -> None:
    """Single-copy honesty: canonical content alone carries no vectors.

    Pre-L5b, opening a fresh backend backfilled vectors from the SQLite
    blobs.  Under single-copy embeddings (plan §10, L5b) the store keeps
    no vectors — a memory whose vector was never written is NOT
    vector-visible (it is reported, never invented), and the vectors that
    WERE written persist across reopens (the Lance table is the store of
    record).
    """
    _require_lance()
    path = tmp_path / "existing.db"
    store = RelationalStore(path)
    try:
        original = asyncio.run(_append(store, "existing", [4.0, 0.0, 0.0]))
        first = _index(path, backend)
        try:
            # No vector write happened — nothing is vector-visible.
            assert asyncio.run(first.indexed()) == 0
            assert asyncio.run(first.search([1.0, 0.0, 0.0])) == []
            # The canonical memory is intact.
            stored = asyncio.run(store.find_memory("existing"))
            assert stored is not None
            assert replace(stored, embedding=original.embedding) == original
            # The vector write makes it visible.
            asyncio.run(first.index_memory("existing", [4.0, 0.0, 0.0]))
            assert asyncio.run(first.indexed()) == 1
            assert asyncio.run(first.search([1.0, 0.0, 0.0]))[0].memory_id == "existing"
        finally:
            first.close()
        # Reopen — the stored vector persists (no re-embedding).
        second = _index(path, backend)
        try:
            assert asyncio.run(second.indexed()) == 1
            assert asyncio.run(second.search([1.0, 0.0, 0.0]))[0].score == 1.0
        finally:
            second.close()
    finally:
        store.close()


def test_reopen_recovers_committed_but_unindexed_updates(
    tmp_path: Path, backend: str
) -> None:
    """Committed vector writes survive a reopen (the Lance table is the store).

    Single-copy embeddings (plan §10): the store carries no blobs, so a
    "source-commit/index-write gap" is no longer healable from SQLite —
    the recovery contract that remains is that every COMMITTED vector
    write is durable and visible after reopen.  The commit→index crash
    window is healed by the re-embed heal pass (see the reembed tests).
    """
    _require_lance()
    path = tmp_path / "interrupted.db"
    store = RelationalStore(path)
    try:
        asyncio.run(_append(store, "first", [-1.0, 0.0, 0.0]))
        asyncio.run(_append(store, "second", [0.0, 1.0, 0.0]))
        index = _index(path, backend)
        asyncio.run(index.index_memory("first", [-1.0, 0.0, 0.0]))
        asyncio.run(index.index_memory("second", [0.0, 1.0, 0.0]))
        assert asyncio.run(index.search([1.0, 0.0, 0.0], k=1))[0].memory_id == "second"
        index.close()
        # A committed vector update plus a new memory — both written
        # through the index (the only vector write).
        asyncio.run(_append(store, "new", [0.0, 0.0, 1.0]))
        updater = _index(path, backend)
        try:
            asyncio.run(updater.index_memory("first", [1.0, 0.0, 0.0]))
            asyncio.run(updater.index_memory("new", [0.0, 0.0, 1.0]))
        finally:
            updater.close()
        reopened = _index(path, backend)
        try:
            assert asyncio.run(reopened.indexed()) == 3
            assert (
                asyncio.run(reopened.search([1.0, 0.0, 0.0], k=1))[0].memory_id
                == "first"
            )
            assert (
                asyncio.run(reopened.search([0.0, 0.0, 1.0], k=1))[0].memory_id == "new"
            )
        finally:
            reopened.close()
    finally:
        store.close()


def test_lost_derived_index_rebuilds_without_source_loss(
    tmp_path: Path, backend: str
) -> None:
    """Losing derived state leaves original memories recoverable.

    Single-copy embeddings (plan §10.2/§10.3) split the loss honestly:

    * ``sqlite_vec``: only the DERIVED vec0 mirror is deleted — the
      shared Lance table (the vector store of record) survives, and the
      mirror is reconciled back from it (``indexed()==1``, search works).
    * ``lancedb``: the Lance table WAS the only copy — deleting it loses
      the vectors honestly (``indexed()==0``); the canonical memories
      survive and an explicit re-embed regenerates the vectors.
    """
    _require_lance()
    path = tmp_path / "recover.db"
    store = RelationalStore(path)
    try:
        original = asyncio.run(_append(store, "recoverable", [1.0, 0.0, 0.0]))
        index = _index(path, backend)
        asyncio.run(index.index_memory("recoverable", [1.0, 0.0, 0.0]))
        assert asyncio.run(index.indexed()) == 1
        index.close()
        if backend == "lancedb":
            # The vector store of record is gone — the vectors are lost
            # honestly; canonical content survives.
            shutil.rmtree(Path(str(path) + ".lancedb"))
            rebuilt = _index(path, backend)
            try:
                assert asyncio.run(rebuilt.indexed()) == 0
                assert asyncio.run(rebuilt.search([1.0, 0.0, 0.0])) == []
            finally:
                rebuilt.close()
        else:
            # Only the derived mirror is lost — Lance still holds the
            # vectors; the next reconcile rebuilds vec0 FROM it.
            store._conn.enable_load_extension(True)
            import sqlite_vec

            try:
                sqlite_vec.load(store._conn)
            finally:
                store._conn.enable_load_extension(False)
            store._conn.execute("DROP TABLE memories_vec")
            store._conn.commit()
            rebuilt = _index(path, backend)
            try:
                assert asyncio.run(rebuilt.indexed()) == 1
                assert (
                    asyncio.run(rebuilt.search([1.0, 0.0, 0.0]))[0].memory_id
                    == "recoverable"
                )
            finally:
                rebuilt.close()
        stored = asyncio.run(store.find_memory("recoverable"))
        # find_memory carries no vector (single-copy) — the in-memory
        # fixture's vector is re-attached for the field comparison.
        assert stored is not None
        assert replace(stored, embedding=original.embedding) == original
    finally:
        store.close()


def test_source_transaction_rollback_does_not_add_a_hit(
    pair: tuple[RelationalStore, Any],
) -> None:
    """An uncommitted source memory cannot become a successful recalled hit."""
    store, index = pair

    async def check() -> None:
        with pytest.raises(RuntimeError, match="interrupt"):
            with store.tx():
                await _append(store, "aborted", [1.0, 0.0, 0.0])
                raise RuntimeError("interrupt")
        assert await store.find_memory("aborted") is None
        assert await index.search([1.0, 0.0, 0.0]) == []

    asyncio.run(check())


class ChangedFakeEmbedder(FakeEmbedder):
    """Deterministic replacement model for observable re-embedding changes."""

    async def model_id(self) -> str:
        """Return a distinct model identity for interrupted-run tests."""
        return "changed-fake"

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Perturb the vectors while leaving canonical text unchanged."""
        vectors = await super().embed(texts)
        return [[vector[0] + 0.5, *vector[1:]] for vector in vectors]


def test_reembedding_dimension_change_and_rollback(
    tmp_path: Path, backend: str
) -> None:
    """Both configured backends preserve source fields through model changes."""
    path = tmp_path / "reembed.db"
    store = RelationalStore(path)
    index = _index(path, backend, dim=4)

    async def check() -> None:
        old_provider = FakeEmbedder(dim=4)
        for i in range(4):
            memory_id = f"reembed-{i}"
            text = f"Verbatim content for {memory_id}: café 東京."
            vector = (await old_provider.embed([text]))[0]
            await _append(store, memory_id, vector)
            await index.index_memory(memory_id, vector)
        before = await store.list_memories()
        result = await reembed(store, index, ChangedFakeEmbedder(dim=6), batch_size=2)
        assert result.reembedded == 4
        assert result.dim_changed is True
        after = await store.list_memories()
        # The stored vectors are now 6-wide (the table schema is the
        # dim record — SQLite carries no blobs any more).
        assert await index.stored_dim() == 6
        new_provider = ChangedFakeEmbedder(dim=6)
        for old, new in zip(before, after, strict=True):
            assert new.embedding_model_id == "changed-fake"
            assert (
                replace(new, embedding=old.embedding, embedding_model_id="fake") == old
            )
        assert await index.indexed() == 4
        # Self-similarity: each memory's NEW vector ranks it first.
        new_vectors = await new_provider.embed([m.content for m in after])
        for memory, vector in zip(after, new_vectors, strict=True):
            assert (await index.search(vector, k=1))[0].memory_id == memory.memory_id
        rollback = await reembed(store, index, old_provider, batch_size=2)
        assert rollback.dim_changed is True
        assert await index.stored_dim() == 4
        restored = await store.list_memories()
        for old, new in zip(before, restored, strict=True):
            assert replace(new, embedding=old.embedding) == old
        restored_vectors = await old_provider.embed([m.content for m in restored])
        for memory, vector in zip(restored, restored_vectors, strict=True):
            assert (await index.search(vector, k=1))[0].memory_id == memory.memory_id

    try:
        asyncio.run(check())
    finally:
        index.close()
        store.close()


def test_interrupted_reembed_resumes_and_repairs_index(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An index-write failure leaves no partial state; resume converges.

    Single-copy embeddings (plan §10.4): the batch order is vector
    write FIRST, model-id commit second — an index-write failure leaves
    every row at the old model id (the model id never runs ahead of the
    stored vector), and the resumed run re-embeds the full set.  The
    committed-but-vector-missing window is the heal pass's safety net
    (tested directly in test_reembed.py).
    """
    _require_lance()
    path = tmp_path / "resume.db"
    store = RelationalStore(path)
    index = _index(path, backend, dim=4)

    async def check() -> None:
        provider = FakeEmbedder(dim=4)
        for i in range(3):
            memory_id = f"resume-{i}"
            text = f"Verbatim content for {memory_id}: café 東京."
            vector = (await provider.embed([text]))[0]
            await _append(store, memory_id, vector)
            await index.index_memory(memory_id, vector)
        original_index = index.index_memory

        async def fail_index(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("simulated index write interruption")

        monkeypatch.setattr(index, "index_memory", fail_index)
        with pytest.raises(RuntimeError, match="simulated"):
            await reembed(store, index, ChangedFakeEmbedder(dim=4), batch_size=1)
        # Vector-first ordering: nothing committed — every row is
        # still at the old model id.
        assert {m.embedding_model_id for m in await store.list_memories()} == {"fake"}
        monkeypatch.setattr(index, "index_memory", original_index)
        resumed = await reembed(store, index, ChangedFakeEmbedder(dim=4), batch_size=1)
        assert resumed.reembedded == 3
        assert resumed.healed == 0
        memories = await store.list_memories()
        assert {m.embedding_model_id for m in memories} == {"changed-fake"}
        assert await index.indexed() == 3
        assert await index.vector_ids() == {m.memory_id for m in memories}
        # Self-similarity with the deterministic new-provider vectors.
        vectors = await ChangedFakeEmbedder(dim=4).embed([m.content for m in memories])
        for memory, vector in zip(memories, vectors, strict=True):
            assert (await index.search(vector, k=1))[0].memory_id == memory.memory_id

    try:
        asyncio.run(check())
    finally:
        index.close()
        store.close()


def test_sqlite_lance_exact_scan_agree_for_200_queries(tmp_path: Path) -> None:
    """Reproducible rank evaluation: 128 vectors, 200 queries, varied scopes.

    Scores compared between lance and sqlite_vec (same convention).
    The oracle is a pure-Python cosine top-k (the retired ExactScanIndex's
    role — single-copy embeddings, plan §10 L5b); it uses cosine similarity
    so score assertions stay backend-only.
    """
    _require_lance()
    path = tmp_path / "equivalence.db"
    store = RelationalStore(path)
    rng = random.Random(20261207)
    dim = 16
    records: list[tuple[str, str, str, list[float]]] = []

    async def populate() -> None:
        # One adapter writes every vector (double-write for sqlite_vec:
        # the shared Lance table + its vec0 mirror); the second backend
        # opens the SAME table and is compared against it.
        writer = _index(path, "sqlite_vec", dim)
        try:
            for i in range(128):
                project = "alpha" if i % 2 == 0 else "beta"
                topic = f"{project}-{i % 4}"
                vector = [rng.gauss(0.0, 1.0) for _ in range(dim)]
                memory_id = f"memory-{i:03}"
                await _append(store, memory_id, vector, project=project, topic=topic)
                await writer.index_memory(memory_id, vector)
                records.append((memory_id, project, topic, vector))
        finally:
            writer.close()

    asyncio.run(populate())
    sqlite_index = _index(path, "sqlite_vec", dim)
    lance_index = _index(path, "lancedb", dim)

    async def evaluate() -> None:
        scopes = [
            None,
            Scope(project="alpha"),
            Scope(topic="beta-1"),
            Scope(project="beta", topic="beta-3"),
        ]
        for query_no in range(200):
            query = [rng.gauss(0.0, 1.0) for _ in range(dim)]
            scope = scopes[query_no % len(scopes)]
            k = 1 + query_no % 10
            sqlite_hits = await sqlite_index.search(query, k=k, scope=scope)
            lance_hits = await lance_index.search(query, k=k, scope=scope)
            oracle_ids = _cosine_top_k(
                records,
                query,
                k,
                project=scope.project if scope else None,
                topic=scope.topic if scope else None,
            )
            assert (
                [hit.memory_id for hit in lance_hits]
                == [hit.memory_id for hit in sqlite_hits]
                == oracle_ids
            ), f"query {query_no}"
            assert [hit.score for hit in lance_hits] == pytest.approx(
                [hit.score for hit in sqlite_hits], abs=2e-6
            )
            # The oracle uses cosine similarity; the backends convert
            # from squared L2 — score comparison is format-specific, so
            # only backend-vs-backend scores are asserted (same
            # convention); the oracle ranks memory_ids.

    try:
        asyncio.run(evaluate())
    finally:
        lance_index.close()
        sqlite_index.close()
        store.close()


def test_concurrent_processes_preserve_every_committed_memory(
    tmp_path: Path, backend: str
) -> None:
    """Independent processes can initialize and write one shared memory store."""
    path = tmp_path / "concurrent.db"
    store = RelationalStore(path)
    asyncio.run(store.upsert_topic("shared", "project", "Shared topic"))
    store.close()
    script = """
import asyncio
import sys
from mem_core.config import VectorIndexConfig
from mem_core.storage.relational_store import RelationalStore
from mem_core.types import Memory
from mem_core.vector.factory import build_vector_index

path, backend, prefix = sys.argv[1:]
store = RelationalStore(path)
index = build_vector_index(
    path, dim=3, config=VectorIndexConfig(store="lance", backend=backend)
)

async def write():
    for number in range(5):
        memory_id = f"{prefix}-{number}"
        vector = [1.0, number + 1.0, 0.5 if prefix == 'a' else -0.5]
        await store.append(Memory(
            memory_id=memory_id, project="project", topic_id="shared",
            content=f"Synthetic concurrent fixture {memory_id}",
            embedding=vector, idempotency_key=memory_id, embedding_model_id="fake",
        ))
        await index.index_memory(memory_id, vector)

try:
    asyncio.run(write())
finally:
    index.close()
    store.close()
"""
    env = dict(os.environ)
    src_dir = str(Path(__file__).resolve().parents[3] / "src")
    env["PYTHONPATH"] = src_dir + os.pathsep + env.get("PYTHONPATH", "")

    def writer(prefix: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-c", script, str(path), backend, prefix],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
            check=False,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(writer, ["a", "b"]))
    for result in results:
        assert result.returncode == 0, result.stderr
    reopened_store = RelationalStore(path)
    reopened_index = _index(path, backend)
    try:
        memories = asyncio.run(reopened_store.list_memories())
        assert {memory.memory_id for memory in memories} == {
            f"{prefix}-{number}" for prefix in ["a", "b"] for number in range(5)
        }
        assert asyncio.run(reopened_index.indexed()) == 10
        hits = asyncio.run(reopened_index.search([1.0, 1.0, 0.5], k=20))
        assert {hit.memory_id for hit in hits} == {
            memory.memory_id for memory in memories
        }
    finally:
        reopened_index.close()
        reopened_store.close()


def test_production_dim_500_rows_parity(
    tmp_path: Path,
) -> None:
    """Production-dim (1024) parity: 500 seeded rows, ~2 % exact duplicates.

    This approximates the gate-3 bar (real corpus is local-only; the
    exact-scale corpus test stays in tests/eval scope).  1 024-dimensional
    vectors exercise tie/duplicate floating-point behaviour that toy
    scales miss.  Scores at the query-boundary are compared to confirm
    both backends produce the same top-k ordering.

    Duration target: < 10 s wall time.
    """
    _require_lance()
    path = tmp_path / "prod_dim.db"
    store = RelationalStore(path)
    rng = random.Random(42)  # deterministic seed
    dim = 1024
    n_rows = 500
    n_dup = int(n_rows * 0.02)  # ~2 % exact duplicates
    records: list[tuple[str, str, str, list[float]]] = []

    async def populate() -> None:
        # One adapter writes every vector (the shared Lance table + the
        # sqlite_vec mirror); the second backend opens the same table.
        writer = _index(path, "sqlite_vec", dim)
        try:
            # Unique vectors.
            for i in range(n_rows - n_dup):
                memory_id = f"vec-{i:05d}"
                vector = [rng.gauss(0.0, 1.0) for _ in range(dim)]
                project = "prod" if i % 2 == 0 else "dev"
                topic = f"prod-{i % 16}" if i % 2 == 0 else f"dev-{i % 8}"
                await _append(store, memory_id, vector, project=project, topic=topic)
                await writer.index_memory(memory_id, vector)
                records.append((memory_id, project, topic, vector))
            # Inject exact-duplicate vectors (exercise tie /
            # floating-point path).
            for i in range(n_dup):
                # Copy vector from an earlier unique row.
                src_idx = rng.randint(0, n_rows - n_dup - 1)
                vector = records[src_idx][3][:]
                memory_id = f"dup-{i:05d}"
                await _append(
                    store,
                    memory_id,
                    vector,
                    project="dup-group",
                    topic=f"dup-{i % 4}",
                )
                await writer.index_memory(memory_id, vector)
                records.append((memory_id, "dup-group", f"dup-{i % 4}", vector))
        finally:
            writer.close()

    asyncio.run(populate())
    sqlite_index = _index(path, "sqlite_vec", dim)
    lance_index = _index(path, "lancedb", dim)

    async def evaluate() -> None:
        rng2 = random.Random(20261207)  # separate seed for queries
        for query_no in range(30):
            query = [rng2.gauss(0.0, 1.0) for _ in range(dim)]
            scope = None if query_no % 3 != 0 else Scope(project="prod")
            k = 1 + query_no % 10
            sqlite_hits = await sqlite_index.search(query, k=k, scope=scope)
            lance_hits = await lance_index.search(query, k=k, scope=scope)
            oracle_ids = _cosine_top_k(
                records,
                query,
                k,
                project=scope.project if scope else None,
            )
            # The cosine oracle is a valid ID oracle — memory_id ORDER
            # matches lance and sqlite_vec (scores use different
            # convention: cosine vs 1-sqrt(L2)).
            # With duplicates (~2 %), exact ties may be broken
            # differently between engines; use set equality per k.
            assert (
                {hit.memory_id for hit in lance_hits}
                == {hit.memory_id for hit in sqlite_hits}
                == set(oracle_ids)
            ), f"query {query_no}: ID set mismatch"
            # Score-order parity: the sorted score lists must match
            # (same values, same count).  Tied vectors (duplicates) may
            # differ in rank order between implementations.
            sqlite_scores = sorted(h.score for h in sqlite_hits)
            lance_scores = sorted(h.score for h in lance_hits)
            assert lance_scores == pytest.approx(sqlite_scores, abs=1e-6), (
                f"query {query_no}: score set mismatch"
            )
            # Score values must be near-identical (same convention).
            assert [hit.score for hit in lance_hits] == pytest.approx(
                [hit.score for hit in sqlite_hits], abs=2e-6
            )
            # The oracle uses cosine similarity; the backends convert
            # from squared L2 — score comparison is format-specific, so
            # only backend-vs-backend scores are asserted.

    try:
        asyncio.run(evaluate())
    finally:
        lance_index.close()
        sqlite_index.close()
        store.close()


class TestLanceDBExternalWriteReconcile:
    """LanceDB-only: external canonical write visible to an open index."""

    def test_external_write_sees_new_memory(self, tmp_path: Path) -> None:
        """A valid EXTERNAL write to canonical while an index is open must
        surface on the next search via data_version bump → slow-path
        reconcile.  This closes the hole where mutation data_version
        was ignored and the fingerprint cache stayed empty."""
        _require_lance()
        path = tmp_path / "external_write.db"
        store = RelationalStore(path)
        asyncio.run(store.upsert_topic("proj", "proj", "Topic"))
        store.close()

        dim = 4
        # First index: opens the table, performs a sync with the
        # canonical store (which currently has no memories).
        index_a = _index(path, "lancedb", dim=dim)
        assert asyncio.run(index_a.indexed()) == 0

        # External process (simulated in-process) writes a memory
        # to canonical SQLite without touching LanceDB, via a
        # second store instance.
        ext_vector = [1.0, 2.0, 3.0, 4.0]
        store2 = RelationalStore(path)
        asyncio.run(_append(store2, "external-mem", ext_vector))
        store2.close()

        # A second index instance indexes it (simulating what
        # _index_memory does).  This ensures the memory is in
        # both canonical SQLite and indexable.
        index_b = _index(path, "lancedb", dim=dim)
        index_b._index_memory("external-mem", ext_vector)
        index_b.close()

        # Now the first index (index_a) must detect the
        # data_version bump and reconcile via the slow path —
        # returning the new memory even though it never called
        # _index_memory for it.
        hits = asyncio.run(index_a.search(ext_vector, k=1))
        assert len(hits) == 1
        assert hits[0].memory_id == "external-mem"

        index_a.close()
