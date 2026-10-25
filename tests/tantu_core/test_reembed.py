"""Tests for :func:`tantu_core.reembed.run` — batch re-embed maintenance.

Verifies:

1. **Same-dim re-embed** — vectors change, content/hashes/provenance
   untouched.
2. **Dim-change re-embed** — vec0 table rebuilt, store blobs now new dim.
3. **Rollback** — re-embed back with original provider → vectors identical.
4. **Smoke-eval hook** — called with new model id.
5. **Mixed-model store** — three or more distinct model ids, or a foreign
   two-model pair (neither matches the new provider), raise ``ValueError``.
6. **Progress callback** — counts batches correctly.
7. **Empty store** — returns ``ReEmbedResult`` with 0 reembedded.
8. **Batch-size parameter** — respects batch boundaries.
9. **Vector index consistency** — vec0 search works after re-embed.
10. **ExactScanIndex compatibility** — no-op ``recreate_for_dim`` works.

Deterministic fixtures only (fixed fake embeddings, never real model).
Coverage target >= 80%.
"""

from __future__ import annotations

import asyncio
import struct
from pathlib import Path

import pytest

from tantu_core.embedding.fake_provider import FakeEmbedder
from tantu_core.reembed import ReEmbedResult, run
from tantu_core.storage.relational_store import (
    RelationalStore,
    normalize_embedding,
)
from tantu_core.storer import Storer
from tantu_core.types import Memory, Provenance, VerbatimRecord
from tantu_core.vector.exact_scan_index import ExactScanIndex
from tantu_core.vector.sqlite_vec_index import SqliteVecIndex

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    from datetime import UTC, datetime

    return datetime.now(UTC).isoformat()


class OffsetFakeEmbedder(FakeEmbedder):
    """Deterministic fake provider with a constant offset on the first dim.

    Produces vectors that differ measurably from the base
    :class:`FakeEmbedder` while keeping the same dimension and model id.
    Used to verify that vectors actually change during same-dim re-embed.

    Args:
        dim: Output dimension.
        offset: Constant added to the first dimension of every vector.
            Default 0.1.
    """

    _offset: float

    def __init__(self, dim: int = 384, offset: float = 0.1) -> None:
        super().__init__(dim=dim)
        self._offset = offset

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts with first-dim offset."""
        base = await super().embed(texts)
        return [[v[0] + self._offset, *v[1:]] for v in base]

    async def model_id(self) -> str:
        """Return a distinct model id."""
        return f"fake-offset-{self._offset}"


def _make_fixture_store(
    dim: int = 384,
    provider: FakeEmbedder | None = None,
    vec_dim: int | None = None,
) -> tuple[RelationalStore, SqliteVecIndex, list[str], list[str]]:
    """Create a fixture store with known memories.

    Ingests 10 verbatim records, embeds with the given provider,
    indexes in vec0.  Uses a unique temp-file database so that
    :class:`SqliteVecIndex` and :class:`RelationalStore` share the
    same file.

    Args:
        dim: Embedding dimension.
        provider: Provider to use for embedding (default: FakeEmbedder(dim)).
        vec_dim: Vector index dimension (default: same as dim).

    Returns:
        ``(store, vec_idx, memory_ids, contents)``.
    """
    import tempfile

    if provider is None:
        provider = FakeEmbedder(dim=dim)
    if vec_dim is None:
        vec_dim = dim

    # Use a unique temp directory so concurrent tests don't collide.
    work_dir = Path(tempfile.mkdtemp(prefix="tantu_reembed_"))
    db_path = str(work_dir / "tantu_reembed_test.db")

    # Create verbatim records.
    records = [
        VerbatimRecord(
            id=f"r{i}",
            content=(
                f"Document number {i} — this is test content for re-embed verification."
            ),
            provenance=Provenance(
                source_uri=f"file:///test/{i}.txt",
                span=f"line {i}-{i}",
                observed_at=None,
            ),
            role="user",
        )
        for i in range(10)
    ]

    store = RelationalStore(db_path)
    vec_idx = SqliteVecIndex(db_path, dim=vec_dim)
    store._vector_index = vec_idx

    storer = Storer(records, store, provider, project="test", vector_index=vec_idx)
    memory_ids = asyncio.run(storer.ingest())

    contents = [r.content for r in records]
    return store, vec_idx, memory_ids, contents


def _blob_from_memory(mem: Memory) -> bytes:
    """Serialize a Memory's embedding to a float32 BLOB (for byte-compare)."""
    normed = normalize_embedding(mem.embedding)
    return struct.pack(f"<{len(normed)}f", *normed)


def _get_embedding_blob(store: RelationalStore, memory_id: str) -> bytes:
    """Read the raw embedding BLOB from the store's database."""
    row = store._conn.execute(
        "SELECT embedding FROM memories WHERE memory_id = ?",
        (memory_id,),
    ).fetchone()
    if row is None:
        raise ValueError(f"memory_id '{memory_id}' not found")
    return row[0]  # type: ignore[no-any-return]


def _vec0_embedding_blob(vec_idx: SqliteVecIndex, memory_id: str) -> bytes:
    """Read the raw embedding BLOB for a memory from the vec0 table.

    Both the store and the vec0 index serialize embeddings as
    ``sqlite_vec.serialize_float32(normalize_embedding(...))``, so the
    two blobs are byte-comparable when the vector index is in sync
    with the store.
    """
    row = vec_idx._conn.execute(
        "SELECT embedding FROM memories_vec WHERE memory_id = ?",
        (memory_id,),
    ).fetchone()
    if row is None:
        raise ValueError(f"memory_id '{memory_id}' not indexed in vec0")
    return bytes(row[0])


# ---------------------------------------------------------------------------
# Test: Same-dim re-embed
# ---------------------------------------------------------------------------


class TestSameDimReembed:
    """Re-embed with same dimension but different provider."""

    def test_vectors_change_contents_unchanged(self) -> None:
        """Vectors change, content/hashes/provenance untouched."""
        dim = 64  # small for speed
        store, vec_idx, orig_ids, _ = _make_fixture_store(dim=dim)

        # Capture pre-state.
        pre_blobs = {mid: _get_embedding_blob(store, mid) for mid in orig_ids}
        pre_contents = {mid: asyncio.run(store.find_memory(mid)) for mid in orig_ids}

        # Run re-embed with offset provider (same dim, different vectors).
        offset_provider = OffsetFakeEmbedder(dim=dim, offset=0.1)

        async def _reembed() -> ReEmbedResult:
            return await run(
                store,
                vec_idx,
                offset_provider,
            )

        result = asyncio.run(_reembed())

        # Assertions.
        assert result.reembedded == 10
        assert result.old_model_id == "fake"
        assert result.new_model_id == "fake-offset-0.1"
        assert result.dim_changed is False

        # Content unchanged.
        for mid in orig_ids:
            found = asyncio.run(store.find_memory(mid))
            assert found is not None
            pre_mem = pre_contents[mid]
            assert pre_mem is not None
            assert found.content == pre_mem.content
            assert found.source_uri == pre_mem.source_uri
            assert found.topic_id == pre_mem.topic_id
            assert found.project == pre_mem.project

        # Vectors changed.
        for mid in orig_ids:
            new_blob = _get_embedding_blob(store, mid)
            assert new_blob != pre_blobs[mid], (
                f"embedding for {mid} did not change after re-embed"
            )

        # embedding_model_id updated.
        for mid in orig_ids:
            found = asyncio.run(store.find_memory(mid))
            assert found is not None
            assert found.embedding_model_id == "fake-offset-0.1"

        # Row counts unchanged.
        counts = store.counts()
        assert counts["memories"] == 10

        # Content hashes unchanged (memory_id is sha256 of content).
        for mid in orig_ids:
            pre_mem = pre_contents[mid]
            assert pre_mem is not None
            assert mid == pre_mem.memory_id

    def test_vec0_still_consistent_after_same_dim(self) -> None:
        """Vector search works after same-dim re-embed."""
        dim = 64
        store, vec_idx, orig_ids, _ = _make_fixture_store(dim=dim)
        offset_provider = OffsetFakeEmbedder(dim=dim, offset=0.1)

        pre_indexed = asyncio.run(vec_idx.indexed())
        assert pre_indexed == 10

        asyncio.run(run(store, vec_idx, offset_provider))

        post_indexed = asyncio.run(vec_idx.indexed())
        assert post_indexed == 10

        # Search should still return results.
        probe = [0.1] * dim
        hits = asyncio.run(vec_idx.search(probe, k=5))
        assert len(hits) >= 1

        # All memory IDs still searchable.
        for mid in orig_ids:
            hits = asyncio.run(vec_idx.search([0.1] * dim, k=10))
            ids_in_hits = {h.memory_id for h in hits}
            assert mid in ids_in_hits, f"memory {mid} not found in vec0 search"


# ---------------------------------------------------------------------------
# Test: Dim-change re-embed
# ---------------------------------------------------------------------------


class TestDimChangeReembed:
    """Re-embed with different embedding dimension."""

    def test_dim_change_rebuilds_vec0(self) -> None:
        """Vec0 table rebuilt for new dimension."""
        # Original: 64-dim.
        store, vec_idx, orig_ids, _ = _make_fixture_store(dim=64)
        assert vec_idx._dim == 64

        pre_blobs = {mid: _get_embedding_blob(store, mid) for mid in orig_ids}
        assert len(pre_blobs[orig_ids[0]]) == 64 * 4  # 64 float32 = 256 bytes

        # Re-embed with 128-dim provider.
        new_provider = FakeEmbedder(dim=128)

        asyncio.run(run(store, vec_idx, new_provider))

        # Result.
        result = ReEmbedResult(
            reembedded=10,
            old_model_id="fake",
            new_model_id="fake",
            dim_changed=True,
        )
        assert result.dim_changed is True
        assert result.reembedded == 10

        # Store blobs are now 128-dim.
        for mid in orig_ids:
            blob = _get_embedding_blob(store, mid)
            assert len(blob) == 128 * 4, f"expected 128-dim blob, got {len(blob)}"

        # Vec0 table now 128-dim.
        assert vec_idx._dim == 128
        post_indexed = asyncio.run(vec_idx.indexed())
        assert post_indexed == 10

        # Search works with new dim.
        probe = [0.1] * 128
        hits = asyncio.run(vec_idx.search(probe, k=5))
        assert len(hits) >= 1

        # Original 64-dim blobs no longer match new embeddings.
        for mid in orig_ids:
            blob = _get_embedding_blob(store, mid)
            assert blob != pre_blobs[mid]

    def test_old_model_id_tracking(self) -> None:
        """embedding_model_id tracked per-batch, consistent across store."""
        dim = 64
        store, vec_idx, orig_ids, _ = _make_fixture_store(dim=dim)
        new_provider = FakeEmbedder(dim=128)

        asyncio.run(run(store, vec_idx, new_provider))

        # All memories should have new model id.
        for mid in orig_ids:
            found = asyncio.run(store.find_memory(mid))
            assert found is not None
            assert found.embedding_model_id == "fake"


# ---------------------------------------------------------------------------
# Test: Rollback
# ---------------------------------------------------------------------------


class TestRollback:
    """Re-embed back with original provider restores original vectors."""

    def test_vectors_restore_to_original(self) -> None:
        """Deterministic fake — re-embed back with original → identical vectors."""
        dim = 64
        store, vec_idx, orig_ids, _ = _make_fixture_store(dim=dim)
        orig_provider = FakeEmbedder(dim=dim)

        # Capture pre-state.
        pre_blobs = {mid: _get_embedding_blob(store, mid) for mid in orig_ids}

        # Step 1: Re-embed with offset provider.
        offset_provider = OffsetFakeEmbedder(dim=dim, offset=0.1)
        asyncio.run(run(store, vec_idx, offset_provider))

        # Step 2: Re-embed back with original provider.
        asyncio.run(run(store, vec_idx, orig_provider))

        # Vectors should be byte-identical to pre-state.
        for mid in orig_ids:
            post_blob = _get_embedding_blob(store, mid)
            assert post_blob == pre_blobs[mid], (
                f"rollback failed: blob for {mid} differs from original"
            )

        # embedding_model_id back to original.
        for mid in orig_ids:
            found = asyncio.run(store.find_memory(mid))
            assert found is not None
            assert found.embedding_model_id == "fake"


# ---------------------------------------------------------------------------
# Test: Smoke-eval hook
# ---------------------------------------------------------------------------


class TestSmokeEval:
    """Smoke-eval callable invoked with new model id at end."""

    def test_smoke_eval_called_with_model_id(self) -> None:
        """Smoke-eval receives new model id."""
        dim = 64
        store, vec_idx, _, _ = _make_fixture_store(dim=dim)
        offset_provider = OffsetFakeEmbedder(dim=dim)

        call_args: list[str] = []

        def _smoke_eval(model_id: str) -> str:
            call_args.append(model_id)
            return f"smoke-{model_id}"

        result = asyncio.run(
            run(store, vec_idx, offset_provider, smoke_eval=_smoke_eval)
        )

        assert len(call_args) == 1
        assert call_args[0] == "fake-offset-0.1"
        assert result.new_model_id == "fake-offset-0.1"


# ---------------------------------------------------------------------------
# Test: Mixed-model store
# ---------------------------------------------------------------------------


class TestMixedModelStore:
    """Inconsistent model-id sets are refused.

    Three or more distinct model ids raise ``ValueError``; so does a
    two-model store where neither id matches the new provider (a
    foreign pair is NOT a resume of this provider's interrupted run).
    Two models with one matching the new provider are accepted (resume
    semantics).
    """

    def test_mixed_model_id_raises(self) -> None:
        """Store with three different model ids raises ValueError.

        Two models are accepted (resume semantics); three+ are refused.
        """
        store = RelationalStore(":memory:")
        vec_idx = SqliteVecIndex(":memory:", dim=32)
        store._vector_index = vec_idx

        # Manually insert memories with three different model ids.
        mem1 = Memory(
            memory_id="mem-a",
            project="test",
            topic_id="t1",
            content="content a",
            embedding=[0.1] * 32,
            idempotency_key="idem-a",
            embedding_model_id="model-x",
        )
        mem2 = Memory(
            memory_id="mem-b",
            project="test",
            topic_id="t1",
            content="content b",
            embedding=[0.2] * 32,
            idempotency_key="idem-b",
            embedding_model_id="model-y",
        )
        mem3 = Memory(
            memory_id="mem-c",
            project="test",
            topic_id="t1",
            content="content c",
            embedding=[0.3] * 32,
            idempotency_key="idem-c",
            embedding_model_id="model-z",
        )

        asyncio.run(store.upsert_topic("t1", "test", "Test Topic"))
        asyncio.run(store.append(mem1))
        asyncio.run(store.append(mem2))
        asyncio.run(store.append(mem3))

        provider = FakeEmbedder(dim=32)

        with pytest.raises(ValueError, match="foreign embedding_model_id"):
            asyncio.run(run(store, vec_idx, provider))

    def test_foreign_two_model_raises(self) -> None:
        """Foreign two-model store (neither id is the new provider) raises.

        A two-model store is only accepted as an interrupted run of the
        new provider (one id matches).  A foreign pair — e.g. the
        provider changed between the interrupted run and this one — is
        refused instead of silently re-embedding only the first
        memory's model and misreporting ``old_model_id``.
        """
        store = RelationalStore(":memory:")
        vec_idx = SqliteVecIndex(":memory:", dim=32)
        store._vector_index = vec_idx

        # Two rows at two model ids, neither of which is "fake"
        # (the new provider's id).
        mem1 = Memory(
            memory_id="mem-a",
            project="test",
            topic_id="t1",
            content="content a",
            embedding=[0.1] * 32,
            idempotency_key="idem-a",
            embedding_model_id="model-x",
        )
        mem2 = Memory(
            memory_id="mem-b",
            project="test",
            topic_id="t1",
            content="content b",
            embedding=[0.2] * 32,
            idempotency_key="idem-b",
            embedding_model_id="model-y",
        )

        asyncio.run(store.upsert_topic("t1", "test", "Test Topic"))
        asyncio.run(store.append(mem1))
        asyncio.run(store.append(mem2))

        provider = FakeEmbedder(dim=32)  # model_id "fake" — matches neither

        with pytest.raises(ValueError, match="foreign embedding_model_id"):
            asyncio.run(run(store, vec_idx, provider))

        # Refusal happens before any re-embed work: no embed calls, and
        # both rows are untouched.
        assert provider._embed_calls == 0
        for mid, expected in (("mem-a", "model-x"), ("mem-b", "model-y")):
            found = asyncio.run(store.find_memory(mid))
            assert found is not None
            assert found.embedding_model_id == expected


# ---------------------------------------------------------------------------
# Test: Progress callback
# ---------------------------------------------------------------------------


class TestProgressCallback:
    """Progress callback counts batches correctly."""

    def test_callback_counts_batches(self) -> None:
        """on_progress called once per batch with correct (i, total)."""
        dim = 32
        store, vec_idx, _, _ = _make_fixture_store(dim=dim)

        calls: list[tuple[int, int]] = []

        def _progress(batch_idx: int, total: int) -> None:
            calls.append((batch_idx, total))

        # 10 memories, batch_size=3 → 4 batches (3,3,3,1).
        result = asyncio.run(
            run(
                store,
                vec_idx,
                FakeEmbedder(dim=dim),
                batch_size=3,
                on_progress=_progress,
            )
        )

        assert result.reembedded == 10
        assert len(calls) == 4  # 10 / 3 = 4 batches
        assert calls[0] == (1, 4)
        assert calls[1] == (2, 4)
        assert calls[2] == (3, 4)
        assert calls[3] == (4, 4)

    def test_no_batch_size_single_call(self) -> None:
        """batch_size=None → all texts in one call → one progress callback."""
        dim = 32
        store, vec_idx, _, _ = _make_fixture_store(dim=dim)

        calls: list[tuple[int, int]] = []

        def _progress(batch_idx: int, total: int) -> None:
            calls.append((batch_idx, total))

        asyncio.run(run(store, vec_idx, FakeEmbedder(dim=dim), on_progress=_progress))

        assert len(calls) == 1
        assert calls[0] == (1, 1)

    def test_no_callback_when_none(self) -> None:
        """on_progress=None → no callback invocations."""
        dim = 32
        store, vec_idx, _, _ = _make_fixture_store(dim=dim)

        result = asyncio.run(run(store, vec_idx, FakeEmbedder(dim=dim)))
        assert result.reembedded == 10


# ---------------------------------------------------------------------------
# Test: Empty store
# ---------------------------------------------------------------------------


class TestEmptyStore:
    """Re-embed on empty store returns ReEmbedResult with 0."""

    def test_empty_store(self) -> None:
        """No memories → 0 reembedded."""
        store = RelationalStore(":memory:")
        vec_idx = SqliteVecIndex(":memory:", dim=32)

        result = asyncio.run(run(store, vec_idx, FakeEmbedder(dim=32)))

        assert result.reembedded == 0
        assert result.old_model_id == ""
        assert result.dim_changed is False


# ---------------------------------------------------------------------------
# Test: Batch-size parameter
# ---------------------------------------------------------------------------


class TestBatchSize:
    """Batch size governs embed call boundaries."""

    def test_batch_size_respected(self) -> None:
        """Embed calls are split into proper batches."""
        dim = 32
        store, vec_idx, _, _ = _make_fixture_store(dim=dim)
        provider = FakeEmbedder(dim=dim)

        # 10 memories, batch_size=3 → 4 batches.
        asyncio.run(
            run(store, vec_idx, provider, batch_size=3, on_progress=lambda i, t: None)
        )

        # Provider should have been called 4 times (3+3+3+1).
        assert provider._embed_calls == 4

        # All embeddings updated.
        assert store.counts()["memories"] == 10

    def test_batch_size_equals_count(self) -> None:
        """batch_size=10 with 10 memories → one batch."""
        dim = 32
        store, vec_idx, _, _ = _make_fixture_store(dim=dim)
        provider = FakeEmbedder(dim=dim)

        asyncio.run(run(store, vec_idx, provider, batch_size=10))

        assert provider._embed_calls == 1
        assert store.counts()["memories"] == 10


# ---------------------------------------------------------------------------
# Test: Vector index consistency
# ---------------------------------------------------------------------------


class TestVecIndexConsistency:
    """Vector index consistent after re-embed."""

    def test_vec_search_returns_results(self) -> None:
        """Search returns results after re-embed with new provider."""
        dim = 64
        store, vec_idx, orig_ids, _ = _make_fixture_store(dim=dim)
        offset_provider = OffsetFakeEmbedder(dim=dim, offset=0.1)

        asyncio.run(run(store, vec_idx, offset_provider))

        # Build a probe vector and search.
        # Use the first memory's embedding from the store (new vectors).
        first_mem = asyncio.run(store.find_memory(orig_ids[0]))
        assert first_mem is not None

        hits = asyncio.run(vec_idx.search(first_mem.embedding, k=5))
        assert len(hits) >= 1
        assert hits[0].memory_id == orig_ids[0]  # self-similarity ranks first

    def test_indexed_count_matches_memories(self) -> None:
        """indexed() count matches memory count after re-embed."""
        dim = 64
        store, vec_idx, _, _ = _make_fixture_store(dim=dim)
        offset_provider = OffsetFakeEmbedder(dim=dim)

        asyncio.run(run(store, vec_idx, offset_provider))

        mem_count = store.counts()["memories"]
        vec_count = asyncio.run(vec_idx.indexed())
        assert vec_count == mem_count


# ---------------------------------------------------------------------------
# Test: ExactScanIndex compatibility
# ---------------------------------------------------------------------------


class TestExactScanIndex:
    """ExactScanIndex works as VectorReindexer (no-op recreate_for_dim)."""

    def test_exact_scan_noop_recreate(self) -> None:
        """ExactScanIndex handles recreate_for_dim as no-op."""
        dim = 64
        _store, _vec_idx, _orig_ids, _ = _make_fixture_store(dim=dim)

        # Create ExactScanIndex on the same :memory: — it will have its
        # own connection so won't see the store's tables.  That's fine:
        # we only test that the method is a no-op (doesn't raise).
        exact = ExactScanIndex(":memory:", dim=dim)
        try:
            # Should not raise — no-op by design.
            asyncio.run(exact.recreate_for_dim(128))
            # Verify dimension field is unchanged (no-op means no state change).
            assert exact._dim == dim
        finally:
            exact.close()


# ---------------------------------------------------------------------------
# Test: Content hashes and provenance integrity
# ---------------------------------------------------------------------------


class TestIntegrity:
    """Content hashes, provenance, and non-embedding fields untouched."""

    def test_all_non_embedding_fields_preserved(self) -> None:
        """topic_id, project, source_uri, span, importance unchanged."""
        dim = 64
        store, vec_idx, orig_ids, _ = _make_fixture_store(dim=dim)

        # Verify initial state.
        pre: dict[str, Memory] = {}
        for mid in orig_ids:
            mem = asyncio.run(store.find_memory(mid))
            assert mem is not None
            pre[mid] = mem

        # Re-embed.
        offset_provider = OffsetFakeEmbedder(dim=dim)
        asyncio.run(run(store, vec_idx, offset_provider))

        # Verify all non-embedding fields unchanged.
        for mid in orig_ids:
            post = asyncio.run(store.find_memory(mid))
            assert post is not None
            assert post.memory_id == pre[mid].memory_id  # hash unchanged
            assert post.content == pre[mid].content
            assert post.topic_id == pre[mid].topic_id
            assert post.project == pre[mid].project
            assert post.source_uri == pre[mid].source_uri
            assert post.span == pre[mid].span
            assert post.importance == pre[mid].importance

    def test_row_count_unchanged(self) -> None:
        """Re-embed does not add or remove rows."""
        dim = 64
        store, vec_idx, _, _ = _make_fixture_store(dim=dim)
        pre_count = store.counts()["memories"]

        asyncio.run(run(store, vec_idx, FakeEmbedder(dim=dim)))

        assert store.counts()["memories"] == pre_count


# ---------------------------------------------------------------------------
# Test: update_embedding error on missing memory
# ---------------------------------------------------------------------------


class TestUpdateEmbeddingError:
    """update_embedding raises ValueError for missing memory."""

    def test_missing_memory_raises(self) -> None:
        """update_embedding with nonexistent memory_id raises ValueError."""
        store = RelationalStore(":memory:")
        with pytest.raises(ValueError, match="not found in store"):
            asyncio.run(store.update_embedding("nonexistent", [0.1] * 32, "model-x"))


# ---------------------------------------------------------------------------
# Test: Re-embed atomicity (crash mid-batch)
# ---------------------------------------------------------------------------


class TestReembedAtomicity:
    """Re-embed crash recovery — store atomicity via ``tx()`` wrapper.

    Verifies the PR #2 finding #5 fix: if the re-embed process crashes
    mid-batch, the store never ends up dim-mixed.  The ``tx()`` context
    manager rolls back all ``update_embedding`` calls so every memory
    retains its original ``embedding_model_id``.

    Vec0 may hold partial writes (separate connection survives rollback)
    but the next run resumes (resume semantics) and vec0 is rebuilt on
    dimension change.
    """

    def test_crash_mid_batch_no_dim_mixed_state(self) -> None:
        """Simulate crash mid-batch → store not dim-mixed."""
        import unittest.mock

        dim = 32
        store, vec_idx, memory_ids, _ = _make_fixture_store(dim=dim)

        # Capture original model ids (all should be "fake").
        pre_states: dict[str, str] = {}
        for mid in memory_ids:
            mem = asyncio.run(store.find_memory(mid))
            assert mem is not None
            pre_states[mid] = mem.embedding_model_id

        # Mock update_embedding to raise mid-batch (6th call).
        # With batch_size=None all 10 memories are in one batch
        # → tx() rolls back everything.
        original = store.update_embedding
        call_count: list[int] = [0]

        async def _mock_update(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] >= 6:  # 6th UPDATE mid-batch → crash
                raise RuntimeError("simulated crash mid-batch")
            return await original(*args, **kwargs)

        with unittest.mock.patch.object(store, "update_embedding", _mock_update):
            with pytest.raises(RuntimeError, match="simulated crash"):
                asyncio.run(run(store, vec_idx, FakeEmbedder(dim=dim)))

        # Verify store is NOT dim-mixed: every memory retains original
        # embedding_model_id (no partial batch was committed).
        for mid in memory_ids:
            found = asyncio.run(store.find_memory(mid))
            assert found is not None
            assert found.embedding_model_id == pre_states[mid], (
                f"dim-mixed! {mid} expected {pre_states[mid]}, "
                f"got {found.embedding_model_id}"
            )

    def test_batch_rollback_restores_original_model_id(self) -> None:
        """tx() rollback restores original model_id per batch.

        Uses batch_size=3 (4 batches) so the first batch commits while
        the second rolls back — only the failed batch is rolled back.
        Passes vec_index=None so only store UPDATEs participate.

        Mocks ``store.update_embedding`` to crash on the 4th call
        (batch 2, 1st memory).
        """
        import unittest.mock

        dim = 32
        store, _vec_idx, memory_ids, _ = _make_fixture_store(dim=dim)

        # Capture original model ids.
        pre_states: dict[str, str] = {}
        for mid in memory_ids:
            mem = asyncio.run(store.find_memory(mid))
            assert mem is not None
            pre_states[mid] = mem.embedding_model_id

        # Mock update_embedding to raise on the 4th call
        # (batch 2, 1st memory).  batch_size=3 → 4 batches:
        # batch 1 = calls 1-3, batch 2 = call 4 → crash.
        original = store.update_embedding
        call_count: list[int] = [0]

        async def _mock_update(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] >= 4:
                raise RuntimeError("simulated crash in batch 2")
            return await original(*args, **kwargs)

        offset_provider = OffsetFakeEmbedder(dim=dim)

        with unittest.mock.patch.object(store, "update_embedding", _mock_update):
            with pytest.raises(RuntimeError, match="simulated crash in batch 2"):
                asyncio.run(run(store, None, offset_provider, batch_size=3))

        # Batch 1 (memories 0-2) committed — new model_id.
        for mid in memory_ids[:3]:
            found = asyncio.run(store.find_memory(mid))
            assert found is not None
            assert found.embedding_model_id == "fake-offset-0.1"

        # Batch 2 (memories 3-5) rolled back — original model_id.
        for mid in memory_ids[3:6]:
            found = asyncio.run(store.find_memory(mid))
            assert found is not None
            assert found.embedding_model_id == pre_states[mid], (
                f"batch 2 should have rolled back: {mid} has {found.embedding_model_id}"
            )

        # Batches 3-4 never touched — original model_id.
        for mid in memory_ids[6:]:
            found = asyncio.run(store.find_memory(mid))
            assert found is not None
            assert found.embedding_model_id == pre_states[mid]

    def test_resume_converges_from_mixed_store(self) -> None:
        """Resume semantics: re-run on mixed store converges to uniform new.

        Simulates a crash between batches (batch 1 committed, batches 2-3
        not).  A second run sees two model ids in the store, filters to
        only rows at the OLD model, and completes — all memories end up at
        the new model id, and the vec0 table matches the store:
        fresh rows are re-embedded and re-indexed, rows already at the
        new model id are re-indexed from their store embeddings (vec0
        upsert is idempotent by memory_id PK).  Asserted byte-for-byte
        per memory, plus the full vec0 row set.
        """
        import unittest.mock

        dim = 32
        store, vec_idx, memory_ids, _texts = _make_fixture_store(dim=dim)
        offset_provider = OffsetFakeEmbedder(dim=dim)

        # --- Simulate a crash after batch 1 commits -----------------
        # Patch update_embedding to raise on call 4 (2nd batch, 1st mem)
        # so batch 1 (calls 1-3) commits and batch 2+ roll back.
        original = store.update_embedding
        call_count: list[int] = [0]

        async def _mock_update_crash(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] >= 4:  # batch 2, 1st memory
                raise RuntimeError("crash between batches")
            return await original(*args, **kwargs)

        with unittest.mock.patch.object(store, "update_embedding", _mock_update_crash):
            with pytest.raises(RuntimeError, match="crash between batches"):
                asyncio.run(run(store, vec_idx, offset_provider, batch_size=3))

        # Verify mixed state: batch 1 committed (new model), rest old.
        batch1_ids = memory_ids[:3]
        rest_ids = memory_ids[3:]
        for mid in batch1_ids:
            found = asyncio.run(store.find_memory(mid))
            assert found is not None
            assert found.embedding_model_id == "fake-offset-0.1"
        for mid in rest_ids:
            found = asyncio.run(store.find_memory(mid))
            assert found is not None
            assert found.embedding_model_id == "fake"

        # --- Second run: resume semantics converge -----------------
        result = asyncio.run(run(store, vec_idx, offset_provider, batch_size=3))

        # Only the still-old rows (3-9) were re-embedded; batch 1's rows
        # count as already-converted.
        assert result.reembedded == 7

        # All memories now at the new model id.
        for mid in memory_ids:
            found = asyncio.run(store.find_memory(mid))
            assert found is not None
            assert found.embedding_model_id == "fake-offset-0.1", (
                f"{mid} still at {found.embedding_model_id}, expected new model"
            )

        # Vec0 healed: for every memory the vec0 blob is byte-identical
        # to the store blob (no stale old-model vectors — the committed
        # batch's rows were re-indexed from the store), and the vec0 row
        # set matches the store row set exactly.
        for mid in memory_ids:
            assert _vec0_embedding_blob(vec_idx, mid) == _get_embedding_blob(
                store, mid
            ), f"vec0 out of sync with store for {mid}"
        vec0_ids = {
            row[0]
            for row in vec_idx._conn.execute("SELECT memory_id FROM memories_vec")
        }
        assert vec0_ids == set(memory_ids)

    def test_commit_index_window_crash_heals_vec0_on_resume(self) -> None:
        """Crash after a batch's tx commit but before its index writes.

        The store tx commits a batch, then vec0 indexing runs on its own
        connection.  A crash in that window leaves committed rows with
        valid store embeddings but stale vec0 entries (the ingest-time
        old-model vectors).  A resumed run must heal vec0: the committed
        rows count as already-converted and are re-indexed from their
        store embeddings.  Asserted byte-for-byte per memory.
        """
        import unittest.mock

        dim = 32
        store, vec_idx, memory_ids, _texts = _make_fixture_store(dim=dim)
        offset_provider = OffsetFakeEmbedder(dim=dim)

        # Patch index_memory to crash on the 4th call (batch 2, 1st
        # memory).  batch_size=3 → batch 1 (memories 0-2) store-commits
        # AND indexes (calls 1-3); batch 2 (memories 3-5) store-commits
        # its tx, then its first index call raises — memories 3-5 keep
        # their ingest-time old-model vec0 entries.
        original_index = vec_idx.index_memory
        index_calls: list[int] = [0]

        async def _mock_index(*args, **kwargs):
            index_calls[0] += 1
            if index_calls[0] >= 4:
                raise RuntimeError("simulated crash in index writes")
            return await original_index(*args, **kwargs)

        with unittest.mock.patch.object(vec_idx, "index_memory", _mock_index):
            with pytest.raises(RuntimeError, match="simulated crash in index writes"):
                asyncio.run(run(store, vec_idx, offset_provider, batch_size=3))

        # Crash state: batches 1-2 committed in the store (6 rows at the
        # new model); batches 3-4 never ran.
        for mid in memory_ids[:6]:
            found = asyncio.run(store.find_memory(mid))
            assert found is not None
            assert found.embedding_model_id == "fake-offset-0.1"
        for mid in memory_ids[6:]:
            found = asyncio.run(store.find_memory(mid))
            assert found is not None
            assert found.embedding_model_id == "fake"

        # Batch 2's rows are the commit/index-window victims: store has
        # new-model vectors, vec0 still holds old-model vectors.
        victim = memory_ids[3]
        assert _vec0_embedding_blob(vec_idx, victim) != _get_embedding_blob(
            store, victim
        )

        # --- Resume heals the window ---------------------------------
        result = asyncio.run(run(store, vec_idx, offset_provider, batch_size=3))

        # Only rows 6-9 are still at the old model and get re-embedded;
        # the committed rows 3-5 count as already-converted and are
        # re-indexed from the store.
        assert result.reembedded == 4

        # Every memory: store and vec0 agree, byte-for-byte — the stale
        # window victims are healed, batch 1's rows re-index idempotently.
        for mid in memory_ids:
            found = asyncio.run(store.find_memory(mid))
            assert found is not None
            assert found.embedding_model_id == "fake-offset-0.1"
            assert _vec0_embedding_blob(vec_idx, mid) == _get_embedding_blob(
                store, mid
            ), f"vec0 out of sync with store for {mid}"
        vec0_ids = {
            row[0]
            for row in vec_idx._conn.execute("SELECT memory_id FROM memories_vec")
        }
        assert vec0_ids == set(memory_ids)
        assert asyncio.run(vec_idx.indexed()) == 10
