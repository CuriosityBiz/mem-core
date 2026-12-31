"""Tests for mem_core.storer — the write-path orchestration layer.

Covers:
* End-to-end ingest through real in-tmp RelationalStore + SqliteVecIndex
  + FakeEmbedder (dim=384, preset-independent constructor param).
* Content-derived id determinism: same fixture → same ids.
* Replay: ingest twice → same ids AND embed called only on first pass
  (counting wrapper around FakeEmbedder).
* Vec0 parity: after ingest, SqliteVecIndex search finds the chunks
  (kNN against fake embeddings).
* Window policy: default full succeeds; dual + split raise
  NotImplementedError.
* Span/source bridge: chunk spans → record provenance mapping.
* ensure_topic happened: topics table has rows.
* No LLM: reviewer-grepped (no LLM imports anywhere in storer.py).
* Batching: embed() called exactly once with ALL texts.
* mypy --strict clean.
"""

from __future__ import annotations

import asyncio
import importlib.util
import math
import os
import random
from pathlib import Path
from typing import Any, ClassVar

import pytest

from mem_core.chunking import chunk_records
from mem_core.embedding.fake_provider import FakeEmbedder
from mem_core.storage.relational_store import RelationalStore
from mem_core.storer import EmbeddingMismatchError, Storer
from mem_core.types import Provenance, VerbatimRecord
from mem_core.vector.lancedb_index import iter_lance_vectors
from mem_core.vector.sqlite_vec_index import SqliteVecIndex

# ---------------------------------------------------------------------------
# Test constants
# ---------------------------------------------------------------------------

_DIM = 384
_PROJECT = "test-proj"


def _require_lance() -> None:
    """Optional local skip becomes a required-extra failure in Lance CI.

    Single-copy embeddings (plan §10, L5b): file-backed SqliteVecIndex
    adapters compose the shared Lance table, so the extra is required.
    """
    if importlib.util.find_spec("lancedb") is None:
        if os.environ.get("MEM_CORE_REQUIRE_LANCEDB") == "1":
            pytest.fail("LanceDB is required by this test job")
        pytest.skip("Install the lancedb extra to exercise the real engine")


def _stored_vector(vec_index: SqliteVecIndex, memory_id: str) -> list[float]:
    """Read a memory's stored vector from the shared Lance table.

    Single-copy embeddings (plan §10, L5b): the store carries no
    vectors — the Lance table is the vector store of record.
    """
    _dim, rows = iter_lance_vectors(
        vec_index._db_path,
        lancedb_path=vec_index._lancedb_path,
        table_name=vec_index._table_name,
    )
    for mid, _project, _topic, vector in rows:
        if mid == memory_id:
            return vector
    raise ValueError(f"memory_id '{memory_id}' has no stored vector")


# ---------------------------------------------------------------------------
# Deterministic helper: fake embedding from seed (matches FakeEmbedder logic)
# ---------------------------------------------------------------------------


def _fake_embedding_from_seed(seed: int, dim: int = _DIM) -> list[float]:
    """Generate a deterministic unit vector from a seed.

    Matches the logic used by FakeEmbedder internally.

    Args:
        seed: Random seed derived from hash(text).
        dim: Vector dimension.

    Returns:
        Unit-length list of floats.
    """
    rng = random.Random(seed)
    vec = [rng.gauss(0, 1) for _ in range(dim)]
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm != 0.0 else [0.0] * dim


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def records() -> list[VerbatimRecord]:
    """Create deterministic verbatim records for testing.

    Two exchanges: (user0, assistant0) and (user1, assistant1).
    source_uri includes "claude" so assign_topic maps to "claude-session".
    """
    return [
        VerbatimRecord(
            id="r0",
            content="User message zero",
            provenance=Provenance(
                source_uri="file:///home/user/claude.txt",
                span="0-0",
                observed_at="2025-01-01T00:00:00+00:00",
            ),
            role="user",
        ),
        VerbatimRecord(
            id="r1",
            content="Assistant response zero",
            provenance=Provenance(
                source_uri="file:///home/user/claude.txt",
                span="0-0",
                observed_at="2025-01-01T00:00:00+00:00",
            ),
            role="assistant",
        ),
        VerbatimRecord(
            id="r2",
            content="User message one",
            provenance=Provenance(
                source_uri="file:///home/user/claude.txt",
                span="0-0",
                observed_at="2025-01-01T00:00:00+00:00",
            ),
            role="user",
        ),
        VerbatimRecord(
            id="r3",
            content="Assistant response one",
            provenance=Provenance(
                source_uri="file:///home/user/claude.txt",
                span="0-0",
                observed_at="2025-01-01T00:00:00+00:00",
            ),
            role="assistant",
        ),
    ]


@pytest.fixture
def store(tmp_path: str) -> RelationalStore:
    """Create an in-tmp RelationalStore and a topic for FK satisfaction."""
    db_path = str(tmp_path) + "/mem-core.db"
    st = RelationalStore(db_path)
    asyncio.run(
        st.upsert_topic(
            "claude-session",
            _PROJECT,
            name="claude-session",
            category=None,
            subcategory=None,
        )
    )
    return st


@pytest.fixture
def vec_index(tmp_path: str, store: RelationalStore) -> SqliteVecIndex:
    """Create a SqliteVecIndex on the same database as *store*.

    Single-copy embeddings (plan §10, L5b): file-backed adapters
    compose the shared Lance table, so the extra is required — the
    standard optional-engine skip/fail contract applies.
    """
    _require_lance()
    db_path = str(tmp_path) + "/mem-core.db"
    idx = SqliteVecIndex(db_path, dim=_DIM)
    return idx


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    """Create a FakeEmbedder with dim=384 (preset-independent)."""
    return FakeEmbedder(dim=_DIM)


# ---------------------------------------------------------------------------
# Test: End-to-end ingest
# ---------------------------------------------------------------------------


class TestIngest:
    """End-to-end ingest through real port chain."""

    def test_ingest_returns_memory_ids(
        self,
        records: list[VerbatimRecord],
        store: RelationalStore,
        vec_index: SqliteVecIndex,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """Storer.ingest returns exactly one memory id per chunk."""
        storer = Storer(
            records, store, fake_embedder, project=_PROJECT, vector_index=vec_index
        )
        ids = asyncio.run(storer.ingest())
        assert len(ids) > 0

        # Verify each id is a 64-char sha256 hex digest (content-derived).
        for mem_id in ids:
            assert len(mem_id) == 64
            int(mem_id, 16)  # should not raise — valid hex

    def test_ingest_stores_memories(
        self,
        records: list[VerbatimRecord],
        store: RelationalStore,
        vec_index: SqliteVecIndex,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """After ingest, find_memory retrieves all stored memories."""
        storer = Storer(
            records, store, fake_embedder, project=_PROJECT, vector_index=vec_index
        )
        ids = asyncio.run(storer.ingest())

        for mem_id in ids:
            found = asyncio.run(store.find_memory(mem_id))
            assert found is not None
            assert found.memory_id == mem_id
            assert found.project == _PROJECT
            assert found.topic_id == "claude-session"
            assert found.source_uri is not None
            assert found.span is not None

    def test_ingest_memory_model_id(
        self,
        records: list[VerbatimRecord],
        store: RelationalStore,
        vec_index: SqliteVecIndex,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """Each memory's embedding_model_id equals provider.model_id()."""
        storer = Storer(
            records, store, fake_embedder, project=_PROJECT, vector_index=vec_index
        )
        ids = asyncio.run(storer.ingest())

        model_id = asyncio.run(fake_embedder.model_id())
        for mem_id in ids:
            found = asyncio.run(store.find_memory(mem_id))
            assert found is not None, f"memory {mem_id} not found"
            assert found.embedding_model_id == model_id

    def test_ingest_two_byte_identical_chunks(
        self,
        store: RelationalStore,
        vec_index: SqliteVecIndex,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """One ingest with two byte-identical chunks succeeds, vec0 indexed.

        Regression for the reviewer-confirmed deadlock: the second
        chunk's INSERT hit ``ON CONFLICT(idempotency_key) DO NOTHING``
        and the no-op branch returned without committing, pinning the
        WAL write lock.  The follow-up ``index_memory`` write from the
        SqliteVecIndex's own connection then died with
        ``sqlite3.OperationalError: database is locked``.
        """
        provenance = Provenance(
            source_uri="file:///home/user/claude.txt",
            span="0-0",
            observed_at="2025-01-01T00:00:00+00:00",
        )
        dupe_records = [
            VerbatimRecord(
                id="dup-0",
                content="Duplicate byte-identical message",
                provenance=provenance,
                role="user",
            ),
            VerbatimRecord(
                id="dup-1",
                content="Duplicate byte-identical message",
                provenance=provenance,
                role="user",
            ),
        ]
        storer = Storer(
            dupe_records,
            store,
            fake_embedder,
            project=_PROJECT,
            vector_index=vec_index,
        )
        # Pre-fix: raises sqlite3.OperationalError("database is locked").
        ids = asyncio.run(storer.ingest())

        # Both chunks map to the same content-derived memory id.
        assert len(ids) == 2
        assert ids[0] == ids[1]

        # The memory is stored and vector-indexed (index_memory succeeded).
        found = asyncio.run(store.find_memory(ids[0]))
        assert found is not None
        assert found.content == "Duplicate byte-identical message"
        hits = asyncio.run(vec_index.search(_stored_vector(vec_index, ids[0]), k=10))
        assert len(hits) >= 1
        assert hits[0].memory_id == ids[0]

    def test_ingest_validity(
        self,
        records: list[VerbatimRecord],
        store: RelationalStore,
        vec_index: SqliteVecIndex,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """Memories have event_from=None at ingest time (unknown) and event_to=None.

        After 2.2 the never-write-time contract is now event_from=None
        when no explicit time is provided — this replaces the 2.1
        write-time assertion (valid_from was a timestamp on ingest).
        """
        storer = Storer(
            records, store, fake_embedder, project=_PROJECT, vector_index=vec_index
        )
        ids = asyncio.run(storer.ingest())

        for mem_id in ids:
            found = asyncio.run(store.find_memory(mem_id))
            assert found is not None, f"memory {mem_id} not found"
            assert found.event_from is None, (
                f"event_from should be None (unknown), got {found.event_from!r}"
            )
            assert found.event_to is None


# ---------------------------------------------------------------------------
# Test: Content-derived id determinism
# ---------------------------------------------------------------------------


class TestContentDerivedId:
    """Same fixture → same ids (deterministic content-derived hashing)."""

    def test_deterministic_ids(
        self,
        records: list[VerbatimRecord],
        store: RelationalStore,
        vec_index: SqliteVecIndex,
        fake_embedder: FakeEmbedder,
        tmp_path: Path,
    ) -> None:
        """Two independent ingest calls on fresh stores produce the same ids."""
        _require_lance()
        db_path = str(tmp_path / "deterministic.db")
        try:
            s1 = RelationalStore(db_path)
            v1 = SqliteVecIndex(db_path, dim=_DIM)
            asyncio.run(
                s1.upsert_topic(
                    "claude-session",
                    _PROJECT,
                    name="claude-session",
                    category=None,
                    subcategory=None,
                )
            )

            s2 = RelationalStore(db_path)
            v2 = SqliteVecIndex(db_path, dim=_DIM)
            asyncio.run(
                s2.upsert_topic(
                    "claude-session",
                    _PROJECT,
                    name="claude-session",
                    category=None,
                    subcategory=None,
                )
            )

            try:
                storer1 = Storer(
                    records, s1, fake_embedder, project=_PROJECT, vector_index=v1
                )
                ids1 = asyncio.run(storer1.ingest())

                storer2 = Storer(
                    records, s2, fake_embedder, project=_PROJECT, vector_index=v2
                )
                ids2 = asyncio.run(storer2.ingest())

                assert ids1 == ids2
            finally:
                s1.close()
                s2.close()
                v1.close()
                v2.close()
        finally:
            if os.path.exists(db_path):
                os.unlink(db_path)


# ---------------------------------------------------------------------------
# Test: Replay dedup
# ---------------------------------------------------------------------------


class TestReplayDedupe:
    """Ingest twice → same ids AND embed called only on first pass."""

    def test_replay_same_ids_and_no_reembed(
        self,
        records: list[VerbatimRecord],
        store: RelationalStore,
        vec_index: SqliteVecIndex,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """Second ingest returns identical ids; embed not called again."""
        storer = Storer(
            records, store, fake_embedder, project=_PROJECT, vector_index=vec_index
        )

        # First pass.
        ids_first = asyncio.run(storer.ingest())

        # Verify embed was called exactly once with ALL chunk texts.
        assert fake_embedder._embed_calls == 1

        # Second pass (replay).
        ids_second = asyncio.run(storer.ingest())

        # No re-embedding — find_memory hit for every chunk.
        assert fake_embedder._embed_calls == 1

        # Same ids returned.
        assert ids_first == ids_second

        # Verify store count hasn't changed.
        for mem_id in ids_first:
            found = asyncio.run(store.find_memory(mem_id))
            assert found is not None

    def test_replay_no_new_rows(
        self,
        records: list[VerbatimRecord],
        store: RelationalStore,
        vec_index: SqliteVecIndex,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """Replay does not create duplicate rows in the store."""
        storer = Storer(
            records, store, fake_embedder, project=_PROJECT, vector_index=vec_index
        )

        ids_first = asyncio.run(storer.ingest())
        first_count = len(ids_first)

        ids_second = asyncio.run(storer.ingest())

        assert len(ids_second) == first_count
        assert ids_first == ids_second


class _SwappedModelEmbedder(FakeEmbedder):
    """FakeEmbedder with a different model id (same dim) for guard tests."""

    async def model_id(self) -> str:
        """Return a swapped fake model identifier."""
        return "fake-swap"


# ---------------------------------------------------------------------------
# Test: dim/model compatibility guard (wave-B finding 1)
# ---------------------------------------------------------------------------


class TestEmbeddingCompatibilityGuard:
    """Ingest refuses providers that clash with the stored embeddings.

    Verified failure being guarded: a second ingest with a different
    dim used to die mid-path inside vec0 (``OperationalError``
    'Dimension mismatch') AFTER the store append had committed —
    leaving appended-but-unindexed rows — while a same-dim different
    model silently mixed incompatible embeddings into one recall
    corpus.
    """

    @staticmethod
    def _swapped_records() -> list[VerbatimRecord]:
        """Records with fresh content, ingested only by the swapped storer."""
        return [
            VerbatimRecord(
                id=f"s{i}",
                content=f"Swapped provider content {i}",
                provenance=Provenance(
                    source_uri="file:///home/user/claude.txt",
                    span="0-0",
                    observed_at="2025-01-02T00:00:00+00:00",
                ),
                role="user",
            )
            for i in range(2)
        ]

    def test_dim_mismatch_raises_before_mutation(
        self,
        records: list[VerbatimRecord],
        store: RelationalStore,
        vec_index: SqliteVecIndex,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """Dim mismatch raises typed error; store and vec0 untouched."""
        storer = Storer(
            records, store, fake_embedder, project=_PROJECT, vector_index=vec_index
        )
        ids_first = asyncio.run(storer.ingest())
        rows_before = store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        vec_before = asyncio.run(vec_index.indexed())
        assert rows_before > 0

        swapped = Storer(
            self._swapped_records(),
            store,
            FakeEmbedder(dim=768),
            project=_PROJECT,
            vector_index=vec_index,
        )
        with pytest.raises(EmbeddingMismatchError, match="dim 768"):
            asyncio.run(swapped.ingest())

        # Nothing appended, nothing indexed — no partial state.
        rows_after = store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        assert rows_after == rows_before
        assert asyncio.run(vec_index.indexed()) == vec_before

        # The original provider still works on the intact store.
        ids_again = asyncio.run(storer.ingest())
        assert ids_again == ids_first

    def test_model_mismatch_same_dim_raises(
        self,
        records: list[VerbatimRecord],
        store: RelationalStore,
        vec_index: SqliteVecIndex,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """Same-dim different-model provider is refused (no silent mixing)."""
        storer = Storer(
            records, store, fake_embedder, project=_PROJECT, vector_index=vec_index
        )
        asyncio.run(storer.ingest())
        rows_before = store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]

        swapped = Storer(
            self._swapped_records(),
            store,
            _SwappedModelEmbedder(dim=_DIM),
            project=_PROJECT,
            vector_index=vec_index,
        )
        with pytest.raises(EmbeddingMismatchError, match="fake-swap"):
            asyncio.run(swapped.ingest())

        rows_after = store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        assert rows_after == rows_before

    def test_empty_store_accepts_fresh_dim(
        self,
        store: RelationalStore,
        tmp_path: str,
    ) -> None:
        """No stored memories → any dim/model is accepted (no false positive)."""
        _require_lance()
        vec_768 = SqliteVecIndex(str(tmp_path) + "/mem-core.db", dim=768)
        try:
            storer = Storer(
                self._swapped_records(),
                store,
                FakeEmbedder(dim=768),
                project=_PROJECT,
                vector_index=vec_768,
            )
            ids = asyncio.run(storer.ingest())
            assert len(ids) == 2
        finally:
            vec_768.close()

    def test_pure_replay_skips_guard(
        self,
        records: list[VerbatimRecord],
        store: RelationalStore,
        vec_index: SqliteVecIndex,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """Replay-only ingest with a swapped provider mutates nothing, no raise."""
        storer = Storer(
            records, store, fake_embedder, project=_PROJECT, vector_index=vec_index
        )
        ids_first = asyncio.run(storer.ingest())

        replay = Storer(records, store, FakeEmbedder(dim=768), project=_PROJECT)
        ids_second = asyncio.run(replay.ingest())
        assert ids_second == ids_first

    def test_embedding_state_reader(
        self,
        records: list[VerbatimRecord],
        store: RelationalStore,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """RelationalStore.embedding_state returns the first memory's model id.

        Single-copy embeddings (plan §10, L5b): the store carries no
        vectors, so only the ``embedding_model_id`` metadata is read —
        the dimension lives in the Lance table schema.
        """
        assert asyncio.run(store.embedding_state()) is None
        storer = Storer(records, store, fake_embedder, project=_PROJECT)
        asyncio.run(storer.ingest())
        state = asyncio.run(store.embedding_state())
        assert state == "fake"


# ---------------------------------------------------------------------------
# Test: Vec0 parity
# ---------------------------------------------------------------------------


class TestVec0Parity:
    """After ingest, SqliteVecIndex search finds the chunks."""

    def test_vec0_search_finds_chunks(
        self,
        records: list[VerbatimRecord],
        store: RelationalStore,
        vec_index: SqliteVecIndex,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """Search vec0 with each chunk's stored embedding returns its memory_id."""
        storer = Storer(
            records, store, fake_embedder, project=_PROJECT, vector_index=vec_index
        )
        ids = asyncio.run(storer.ingest())

        # Search with each memory's stored vector (the Lance table —
        # the store carries no vectors).
        for mem_id in ids:
            found = asyncio.run(store.find_memory(mem_id))
            assert found is not None

            hits = asyncio.run(
                vec_index.search(_stored_vector(vec_index, mem_id), k=10)
            )
            assert len(hits) >= 1
            assert hits[0].memory_id == mem_id

    def test_vec0_reindex_idempotent(
        self,
        records: list[VerbatimRecord],
        store: RelationalStore,
        vec_index: SqliteVecIndex,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """Re-indexing produces exactly one result (INSERT OR REPLACE)."""
        storer = Storer(
            records, store, fake_embedder, project=_PROJECT, vector_index=vec_index
        )
        ids = asyncio.run(storer.ingest())

        # Index the first chunk's stored vector again.
        first_mem = asyncio.run(store.find_memory(ids[0]))
        assert first_mem is not None
        first_vector = _stored_vector(vec_index, first_mem.memory_id)

        asyncio.run(vec_index.index_memory(first_mem.memory_id, first_vector))
        assert asyncio.run(vec_index.indexed()) >= 1

        # Search should still return exactly one hit for this id.
        hits = asyncio.run(vec_index.search(first_vector, k=10))
        matching = [h for h in hits if h.memory_id == first_mem.memory_id]
        assert len(matching) == 1


# ---------------------------------------------------------------------------
# Test: Window policy
# ---------------------------------------------------------------------------


class TestWindowPolicy:
    """Default full OK; dual + split NotImplementedError."""

    def test_window_policy_full_succeeds(
        self,
        records: list[VerbatimRecord],
        store: RelationalStore,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """Window policy 'full' (default) succeeds — no error."""
        idx = SqliteVecIndex(":memory:", dim=_DIM)
        try:
            storer = Storer(
                records, store, fake_embedder, project=_PROJECT, vector_index=idx
            )
            asyncio.run(storer.ingest())
            # If we get here without error, full policy succeeded.
        finally:
            idx.close()

    def test_window_policy_dual_raises(
        self,
        records: list[VerbatimRecord],
        store: RelationalStore,
        fake_embedder: FakeEmbedder,
        monkeypatch: Any,
    ) -> None:
        """Window policy 'dual' raises NotImplementedError."""
        from mem_core import config as config_mod

        class FakeSettings:
            window_policy: str = "dual"
            source_topics: ClassVar[dict[str, str]] = {"claude": "claude-session"}
            default_topic: str = "uncategorized"

        monkeypatch.setattr(config_mod, "_settings", None)  # clear cache
        monkeypatch.setattr(config_mod, "get_settings", lambda: FakeSettings())
        idx = SqliteVecIndex(":memory:", dim=_DIM)
        try:
            storer = Storer(
                records, store, fake_embedder, project=_PROJECT, vector_index=idx
            )
            with pytest.raises(
                NotImplementedError, match="window policy 'dual' not implemented"
            ):
                asyncio.run(storer.ingest())
        finally:
            idx.close()

    def test_window_policy_split_raises(
        self,
        records: list[VerbatimRecord],
        store: RelationalStore,
        fake_embedder: FakeEmbedder,
        monkeypatch: Any,
    ) -> None:
        """Window policy 'split' raises NotImplementedError."""
        from mem_core import config as config_mod

        class FakeSettings:
            window_policy: str = "split"
            source_topics: ClassVar[dict[str, str]] = {"claude": "claude-session"}
            default_topic: str = "uncategorized"

        monkeypatch.setattr(config_mod, "_settings", None)  # clear cache
        monkeypatch.setattr(config_mod, "get_settings", lambda: FakeSettings())
        idx = SqliteVecIndex(":memory:", dim=_DIM)
        try:
            storer = Storer(
                records, store, fake_embedder, project=_PROJECT, vector_index=idx
            )
            with pytest.raises(
                NotImplementedError, match="window policy 'split' not implemented"
            ):
                asyncio.run(storer.ingest())
        finally:
            idx.close()


# ---------------------------------------------------------------------------
# Test: Span/source bridge
# ---------------------------------------------------------------------------


class TestSpanSourceBridge:
    """Chunk spans → record provenance mapping."""

    def test_span_matches_records(
        self,
        records: list[VerbatimRecord],
        store: RelationalStore,
        vec_index: SqliteVecIndex,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """Each chunk's spans map to the correct record contents."""
        chunks = chunk_records(records)
        storer = Storer(
            records, store, fake_embedder, project=_PROJECT, vector_index=vec_index
        )
        asyncio.run(storer.ingest())

        for chunk in chunks:
            expected_content = "\n\n".join(records[i].content for i in chunk.spans)
            assert chunk.content == expected_content

    def test_source_uri_bridged(
        self,
        records: list[VerbatimRecord],
        store: RelationalStore,
        vec_index: SqliteVecIndex,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """source_uri comes from the first covered record's provenance."""
        storer = Storer(
            records, store, fake_embedder, project=_PROJECT, vector_index=vec_index
        )
        ids = asyncio.run(storer.ingest())

        for mem_id in ids:
            found = asyncio.run(store.find_memory(mem_id))
            assert found is not None, f"memory {mem_id} not found"
            assert found.source_uri == records[0].provenance.source_uri

    def test_observed_at_bridged(
        self,
        records: list[VerbatimRecord],
        store: RelationalStore,
        vec_index: SqliteVecIndex,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """observed_at comes from the first covered record's provenance."""
        storer = Storer(
            records, store, fake_embedder, project=_PROJECT, vector_index=vec_index
        )
        ids = asyncio.run(storer.ingest())

        for mem_id in ids:
            found = asyncio.run(store.find_memory(mem_id))
            assert found is not None, f"memory {mem_id} not found"
            assert found.observed_at == records[0].provenance.observed_at

    def test_span_format(
        self,
        records: list[VerbatimRecord],
        store: RelationalStore,
        vec_index: SqliteVecIndex,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """span is '{first_span}-{last_span}' of record indices."""
        import hashlib as _hashlib

        chunks = chunk_records(records)
        storer = Storer(
            records, store, fake_embedder, project=_PROJECT, vector_index=vec_index
        )
        asyncio.run(storer.ingest())

        for i, chunk in enumerate(chunks):
            expected_span = f"{chunk.spans[0]}-{chunk.spans[-1]}"
            found = asyncio.run(
                store.find_memory(
                    _hashlib.sha256(chunk.content.encode("utf-8")).hexdigest()
                )
            )
            assert found is not None
            assert found.span == expected_span


# ---------------------------------------------------------------------------
# Test: ensure_topic happened
# ---------------------------------------------------------------------------


class TestEnsureTopic:
    """Topics table has rows after ingest."""

    def test_topics_created(
        self,
        records: list[VerbatimRecord],
        store: RelationalStore,
        vec_index: SqliteVecIndex,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """After ingest, the topics table contains the expected topic."""
        storer = Storer(
            records, store, fake_embedder, project=_PROJECT, vector_index=vec_index
        )
        asyncio.run(storer.ingest())

        topics = store._conn.execute(
            "SELECT topic_id, name FROM topics WHERE project = ?",
            (_PROJECT,),
        ).fetchall()

        assert len(topics) >= 1
        # Topic name is the topic_id set by ensure_topic (topic_id == name)
        assert topics[0][1] == "claude-session"


# ---------------------------------------------------------------------------
# Test: No LLM in storer.py (reviewer grep)
# ---------------------------------------------------------------------------


class TestNoLLM:
    """Reviewer greps: no LLM imports anywhere in storer.py."""

    def test_no_llm_imports(self) -> None:
        """storer.py must not import any LLM-related modules."""
        import mem_core.storer as storer_mod

        source = open(storer_mod.__file__).read()
        for forbidden in (
            "openai",
            "anthropic",
            "cohere",
            "llm",
            "transformers",
            "hf_hub",
            "huggingface",
        ):
            assert forbidden not in source.lower() or forbidden in (
                "# no LLM in write path"
            ), f"Found '{forbidden}' in storer.py"


# ---------------------------------------------------------------------------
# Test: Batching (embed called once with ALL texts)
# ---------------------------------------------------------------------------


class TestBatching:
    """Embedding provider called exactly once with ALL chunk texts."""

    def test_single_embed_call(
        self,
        records: list[VerbatimRecord],
        store: RelationalStore,
        vec_index: SqliteVecIndex,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """provider.embed() called exactly once with all chunk texts."""
        storer = Storer(
            records, store, fake_embedder, project=_PROJECT, vector_index=vec_index
        )
        asyncio.run(storer.ingest())

        assert fake_embedder._embed_calls == 1

        # The call should have included ALL chunk texts (not one-at-a-time).
        # _embed_texts is a list of calls; first (only) call has all texts.
        assert len(fake_embedder._embed_texts[0]) == len(chunk_records(records))


# ---------------------------------------------------------------------------
# Test: Settings chunk_cap → clamp wiring (R14)
# ---------------------------------------------------------------------------


class TestChunkCapClamp:
    """Settings ``chunk_cap`` is promoted + clamped and wired into ingest.

    Effective cap = min(settings.chunk_cap, active preset.window_tokens)
    — chunks are never embedded with silent model-side truncation.
    """

    @staticmethod
    def _exchange_over_tokens(n: int) -> list[VerbatimRecord]:
        """A user+assistant exchange whose joined content is > *n* tokens.

        The two record contents are distinct — identical contents would
        produce identical memory ids (content-derived), which is a
        deadlock in the store's ON CONFLICT no-op path (out of wave-C
        scope; reported separately).
        """
        words = " ".join(f"word{i}" for i in range(n))
        return [
            VerbatimRecord(
                id="cc:0",
                content=words,
                provenance=Provenance(
                    source_uri="file:///home/user/claude.txt",
                    span="0-0",
                    observed_at="2025-01-01T00:00:00+00:00",
                ),
                role="user",
            ),
            VerbatimRecord(
                id="cc:1",
                content=words + " assistant tail words",
                provenance=Provenance(
                    source_uri="file:///home/user/claude.txt",
                    span="0-1",
                    observed_at="2025-01-01T00:00:00+00:00",
                ),
                role="assistant",
            ),
        ]

    def test_ingest_honors_settings_chunk_cap(
        self,
        store: RelationalStore,
        fake_embedder: FakeEmbedder,
        vec_index: SqliteVecIndex,
        monkeypatch: Any,
    ) -> None:
        """chunk_cap=64 (env override) splits an ~80-token exchange."""
        from mem_core import config as config_mod

        os.environ["DYNACONF_CHUNK_CAP"] = "64"
        monkeypatch.setattr(config_mod, "_settings", None)  # force reload
        try:
            records = self._exchange_over_tokens(40)  # ~80 joined tokens
            storer = Storer(
                records, store, fake_embedder, project=_PROJECT, vector_index=vec_index
            )
            ids = asyncio.run(storer.ingest())
            assert len(ids) == 2, (
                "chunk_cap=64 must split the oversized exchange (cap 8192 "
                "would emit a single chunk)"
            )
        finally:
            os.environ.pop("DYNACONF_CHUNK_CAP", None)
            config_mod._settings = None

    def test_ingest_clamps_cap_to_active_preset_window(
        self,
        store: RelationalStore,
        fake_embedder: FakeEmbedder,
        vec_index: SqliteVecIndex,
        monkeypatch: Any,
    ) -> None:
        """Active preset window (10) clamps the 8192 settings cap."""
        from mem_core import config as config_mod

        settings = config_mod.load_settings()
        preset = settings.presets["mxbai"].model_copy(update={"window_tokens": 10})
        clamped_settings = settings.model_copy(
            update={"presets": {**settings.presets, "mxbai": preset}}
        )
        monkeypatch.setattr(config_mod, "get_settings", lambda: clamped_settings)
        records = self._exchange_over_tokens(20)  # ~42 joined tokens
        storer = Storer(
            records, store, fake_embedder, project=_PROJECT, vector_index=vec_index
        )
        ids = asyncio.run(storer.ingest())
        assert len(ids) == 2, (
            "effective cap must clamp to the active preset's window_tokens "
            "(10), splitting the oversized exchange"
        )


# ---------------------------------------------------------------------------
# Test: creator-supplied category and sub-category (3.1.2)
# ---------------------------------------------------------------------------


class TestCreatorCategory:
    """Category and sub-category pass through from the creator, verbatim.

    The storer copies both off the first record of each chunk into the
    memory it builds; the existing nullable ``category``/``sub_category``
    columns carry them and ``find_memory`` returns them. Nothing infers a
    category and nothing reads one from config. The write path still makes
    zero LLM calls — asserted by the ``TestNoLLM`` source-grep gate above.
    """

    @staticmethod
    def _provenance(span: str) -> Provenance:
        """Standard test provenance for *span* (topic maps to claude-session)."""
        return Provenance(
            source_uri="file:///home/user/claude.txt",
            span=span,
            observed_at="2025-01-01T00:00:00+00:00",
        )

    def test_category_roundtrip_first_record_of_chunk_wins(
        self,
        store: RelationalStore,
        vec_index: SqliteVecIndex,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """Category/sub-category reach the row and come back from find_memory.

        Both records of the exchange chunk carry values; the first record
        of the chunk is the one copied into the memory.
        """
        records_ = [
            VerbatimRecord(
                id="cat:0",
                content="User message about pasta",
                provenance=self._provenance("0-0"),
                role="user",
                category="recipes",
                subcategory="pasta",
            ),
            VerbatimRecord(
                id="cat:1",
                content="Assistant reply about recipes",
                provenance=self._provenance("0-1"),
                role="assistant",
                category="other",
                subcategory=None,
            ),
        ]
        storer = Storer(
            records_, store, fake_embedder, project=_PROJECT, vector_index=vec_index
        )

        ids = asyncio.run(storer.ingest())
        assert len(ids) == 1

        found = asyncio.run(store.find_memory(ids[0]))
        assert found is not None
        assert found.category == "recipes"
        assert found.subcategory == "pasta"

    def test_record_with_neither_stores_empty_values(
        self,
        store: RelationalStore,
        vec_index: SqliteVecIndex,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """A record carrying neither stores empty values (None, no conversion).

        The ``category``/``sub_category`` columns are nullable with no
        default; ``None`` passes through and ``find_memory`` returns None.
        """
        records_ = [
            VerbatimRecord(
                id="cat:none",
                content="User message with no category",
                provenance=self._provenance("0-0"),
                role="user",
            ),
        ]
        storer = Storer(
            records_, store, fake_embedder, project=_PROJECT, vector_index=vec_index
        )

        ids = asyncio.run(storer.ingest())
        assert len(ids) == 1

        found = asyncio.run(store.find_memory(ids[0]))
        assert found is not None
        assert found.category is None
        assert found.subcategory is None

    def test_replay_of_same_text_with_category_stays_noop(
        self,
        store: RelationalStore,
        vec_index: SqliteVecIndex,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """Replaying identical text is a no-op; the id hashes text alone.

        The second pass carries a different category on the same content —
        same memory id (content-only hash), embed not re-run, and the
        first-write category is preserved.
        """
        first = [
            VerbatimRecord(
                id="cat:r0",
                content="User message that gets replayed",
                provenance=self._provenance("0-0"),
                role="user",
                category="recipes",
                subcategory="pasta",
            ),
        ]
        replay = [
            VerbatimRecord(
                id="cat:r1",
                content="User message that gets replayed",
                provenance=self._provenance("0-0"),
                role="user",
                category="other",
                subcategory="salad",
            ),
        ]

        ids_first = asyncio.run(
            Storer(
                first, store, fake_embedder, project=_PROJECT, vector_index=vec_index
            ).ingest()
        )
        ids_second = asyncio.run(
            Storer(
                replay, store, fake_embedder, project=_PROJECT, vector_index=vec_index
            ).ingest()
        )

        # Id is the hash of the text alone — category never enters it.
        assert ids_first == ids_second
        # No re-embedding and no second row; first-write values preserved.
        assert fake_embedder._embed_calls == 1
        found = asyncio.run(store.find_memory(ids_first[0]))
        assert found is not None
        assert found.category == "recipes"
        assert found.subcategory == "pasta"


# ---------------------------------------------------------------------------
# Test: explicit topic at save time (taxonomy plumbing)
# ---------------------------------------------------------------------------


class TestExplicitTopic:
    """An explicit Storer ``topic`` argument wins over provenance derivation.

    The loci wrapper passes the saving agent's topic through; the
    provenance-derived ``assign_topic`` stays the fallback when the
    caller omits it.  Ids stay content-derived, so a re-save with a
    different topic is a replay: same id, first topic preserved, no
    fork (file-placed-once).
    """

    @staticmethod
    def _provenance() -> Provenance:
        """Provenance whose source maps to claude-session when derived."""
        return Provenance(
            source_uri="file:///home/user/claude.txt",
            span="0-0",
            observed_at="2025-01-01T00:00:00+00:00",
        )

    def test_explicit_topic_wins_over_provenance(
        self,
        store: RelationalStore,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """A set topic reaches the row even though provenance maps elsewhere."""
        records_ = [
            VerbatimRecord(
                id="top:0",
                content="User message filed under an explicit topic",
                provenance=self._provenance(),
                role="user",
            ),
        ]
        storer = Storer(
            records_,
            store,
            fake_embedder,
            project=_PROJECT,
            topic="kitchen-sink",
        )

        ids = asyncio.run(storer.ingest())
        assert len(ids) == 1

        found = asyncio.run(store.find_memory(ids[0]))
        assert found is not None
        assert found.topic_id == "kitchen-sink"

    def test_without_explicit_topic_provenance_derives(
        self,
        store: RelationalStore,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """Omitting the topic keeps the provenance-derived assignment."""
        records_ = [
            VerbatimRecord(
                id="top:1",
                content="User message filed without an explicit topic",
                provenance=self._provenance(),
                role="user",
            ),
        ]
        storer = Storer(records_, store, fake_embedder, project=_PROJECT)

        ids = asyncio.run(storer.ingest())
        assert len(ids) == 1

        found = asyncio.run(store.find_memory(ids[0]))
        assert found is not None
        assert found.topic_id == "claude-session"

    def test_replay_same_text_different_topic_same_id(
        self,
        store: RelationalStore,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """Re-saving identical text under a different topic is a replay.

        The id hashes text alone; the second pass raises no fork, runs
        no embed, and the first-save topic is preserved.
        """
        first = [
            VerbatimRecord(
                id="top:r0",
                content="User message that gets re-filed",
                provenance=self._provenance(),
                role="user",
            ),
        ]
        second = [
            VerbatimRecord(
                id="top:r1",
                content="User message that gets re-filed",
                provenance=self._provenance(),
                role="user",
            ),
        ]

        ids_first = asyncio.run(
            Storer(
                first, store, fake_embedder, project=_PROJECT, topic="alpha"
            ).ingest()
        )
        ids_second = asyncio.run(
            Storer(
                second, store, fake_embedder, project=_PROJECT, topic="beta"
            ).ingest()
        )

        assert ids_first == ids_second
        assert fake_embedder._embed_calls == 1
        found = asyncio.run(store.find_memory(ids_first[0]))
        assert found is not None
        assert found.topic_id == "alpha"

    def test_empty_or_whitespace_topic_falls_back_to_derivation(
        self,
        store: RelationalStore,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """An empty or whitespace-only topic never reaches the row.

        Both values are stripped to nothing, so the storer falls back to
        provenance derivation instead of storing a blank-looking topic
        (the codec would reject the empty one at cluster push).
        """
        for blank in ("", "   "):
            records_ = [
                VerbatimRecord(
                    id=f"top:blank:{len(blank)}",
                    content=f"User message with blank topic {len(blank)}",
                    provenance=self._provenance(),
                    role="user",
                ),
            ]
            storer = Storer(
                records_,
                store,
                fake_embedder,
                project=_PROJECT,
                topic=blank,
            )

            ids = asyncio.run(storer.ingest())
            assert len(ids) == 1

            found = asyncio.run(store.find_memory(ids[0]))
            assert found is not None
            assert found.topic_id == "claude-session"


# ---------------------------------------------------------------------------
# Test: Forget (segment 3.15)
# ---------------------------------------------------------------------------


class TestStorerForget:
    """Storer.forget delegates to the store; the store owns the vector step."""

    def test_forget_removes_ingested_memory(
        self,
        records: list[VerbatimRecord],
        store: RelationalStore,
        vec_index: SqliteVecIndex,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """After forget, the id is gone from the store and the vector leg;
        other ingested memories are untouched."""
        storer = Storer(
            records, store, fake_embedder, project=_PROJECT, vector_index=vec_index
        )
        # Production wiring (build_store) attaches the vector adapter to
        # the store — forget's vector step runs there, not on the Storer.
        store._vector_index = vec_index
        ids = asyncio.run(storer.ingest())
        assert len(ids) == 2
        target, keeper = ids

        mem = asyncio.run(store.find_memory(target))
        assert mem is not None
        # Single-copy embeddings (plan 2026-12-19 §10): the store read
        # carries no vector — re-derive the query the way the write
        # path did, from the verbatim content.
        query = asyncio.run(fake_embedder.embed([mem.content]))[0]
        hits = asyncio.run(vec_index.search(query, k=10))
        assert any(h.memory_id == target for h in hits)

        asyncio.run(storer.forget(target))

        assert asyncio.run(store.find_memory(target)) is None
        hits = asyncio.run(vec_index.search(query, k=10))
        assert all(h.memory_id != target for h in hits)
        assert asyncio.run(store.find_memory(keeper)) is not None

    def test_forget_unknown_id_is_noop(
        self, store: RelationalStore, fake_embedder: FakeEmbedder
    ) -> None:
        """Unknown ids delegate the store's silent no-op — no error."""
        storer = Storer([], store, fake_embedder, project=_PROJECT)
        asyncio.run(storer.forget("never-ingested"))  # must not raise
        assert store.counts()["memories"] == 0

    def test_forget_store_without_forget_skips(
        self, fake_embedder: FakeEmbedder
    ) -> None:
        """Alternate MemoryStore adapters without ``forget`` skip the call."""

        class _BareStore:
            """Minimal alternate store — no ``forget`` method."""

        storer = Storer([], _BareStore(), fake_embedder, project=_PROJECT)  # type: ignore[arg-type]
        asyncio.run(storer.forget("anything"))  # must not raise


def test_storer_created_at_override_survives_without_a_vector_index(
    tmp_path: Path,
) -> None:
    """An importer's timeline wins over the append-time clock (R6 seam).

    A dated source (a chat export) passes its own timestamp, so the stored
    timeline is the corpus's and not the import's.  The test wires no vector
    adapter on purpose: the override lives on the relational write, so it
    must hold on the engine-less path too, and a replay keeps the stored row
    untouched exactly like ``topic``.
    """
    db_path = str(tmp_path / "created.db")
    store = RelationalStore(db_path)
    asyncio.run(
        store.upsert_topic(
            "chat-01", "beam", name="chat-01", category=None, subcategory=None
        )
    )
    records = [
        VerbatimRecord(
            id="r0",
            content="The first sprint ends on March 29.",
            provenance=Provenance(
                source_uri="file:///export/chat.json",
                span="message/0",
                observed_at="2024-03-15T00:00:00Z",
            ),
            role="user",
        ),
        VerbatimRecord(
            id="r1",
            content="Noted: March 29.",
            provenance=Provenance(
                source_uri="file:///export/chat.json",
                span="message/1",
                observed_at="2024-03-15T00:00:00Z",
            ),
            role="assistant",
        ),
    ]
    storer = Storer(
        records,
        store,
        FakeEmbedder(dim=_DIM),
        project="beam",
        topic="chat-01",
        created_at="2024-03-15T00:00:00Z",
    )
    ids = asyncio.run(storer.ingest())
    assert len(ids) == 1
    found = asyncio.run(store.find_memory(ids[0]))
    assert found is not None
    assert found.created_at == "2024-03-15T00:00:00Z"
    assert found.topic_id == "chat-01"

    replay = Storer(
        records, store, FakeEmbedder(dim=_DIM), project="beam", topic="chat-01"
    )
    assert asyncio.run(replay.ingest()) == ids
    again = asyncio.run(store.find_memory(ids[0]))
    assert again is not None
    assert again.created_at == "2024-03-15T00:00:00Z"
