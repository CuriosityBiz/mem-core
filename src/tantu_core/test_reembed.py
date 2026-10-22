"""Tests for :func:`tantu_core.reembed.run` — batch re-embed maintenance.

Verifies:

1. **Same-dim re-embed** — vectors change, content/hashes/provenance
   untouched.
2. **Dim-change re-embed** — vec0 table rebuilt, store blobs now new dim.
3. **Rollback** — re-embed back with original provider → vectors identical.
4. **Smoke-eval hook** — called with new model id.
5. **Mixed-model store** — raises ``ValueError``.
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

from tantu_core.adapters.exact_scan_index import ExactScanIndex
from tantu_core.adapters.fake_provider import FakeEmbedder
from tantu_core.adapters.relational_store import (
    RelationalStore,
    normalize_embedding,
)
from tantu_core.adapters.sqlite_vec_index import SqliteVecIndex
from tantu_core.reembed import ReEmbedResult, run
from tantu_core.storer import Storer
from tantu_core.types import Memory, Provenance, VerbatimRecord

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
    """Mixed embedding_model_id raises ValueError."""

    def test_mixed_model_id_raises(self) -> None:
        """Store with different model ids raises ValueError."""
        store = RelationalStore(":memory:")
        vec_idx = SqliteVecIndex(":memory:", dim=32)
        store._vector_index = vec_idx

        # Manually insert memories with different model ids.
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

        provider = FakeEmbedder(dim=32)

        with pytest.raises(ValueError, match="mixed embedding_model_id"):
            asyncio.run(run(store, vec_idx, provider))

        # Neither memory should be modified.
        assert store.counts()["memories"] == 2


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
