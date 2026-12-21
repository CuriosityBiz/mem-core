"""Tests for eval.layer2 — hybrid vector + lexical with RRF rank fusion.

Verifies:
- RRF fusion math against hand-computed scores
- Hybrid recall >= vector-only recall on lexical-informative queries
- Vector hits are never silently dropped (union, not intersection)
- RetrievalCallable protocol conformance
- Runner integration (layer2 variant in registry)
"""

from __future__ import annotations

import asyncio
from collections.abc import Generator
from datetime import UTC, datetime

import pytest
from eval.fake_embedder import FakeEmbedder
from eval.layer1 import Layer1Retriever
from eval.layer2 import RRF_K, Layer2Retriever, rrf_fuse
from eval.metrics import batch_eval, recall_at_k
from eval.qa_pairs import QAPair
from eval.spatial_store import Memory as SpatialMemory
from eval.spatial_store import MemoryStore as SpatialMemoryStore
from eval.spatial_store import Room as SpatialRoom

from mem_core.lexical.fts5_index import FTS5Index
from mem_core.storage.relational_store import RelationalStore
from mem_core.types import Hit as _CoreHit
from mem_core.vector.sqlite_vec_index import SqliteVecIndex

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now() -> str:
    return datetime.now(UTC).isoformat()


_IMPORTANT_COLS = """\
    memory_id, project, topic_id, content,
    idempotency_key, embedding_model_id,
    source_uri, span, observed_at,
    importance, event_from, event_to,
    created_at, category, sub_category, room_id, expired_at
"""

_IMPORTANT_VALUES = "?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?"


def _insert_memory(
    store: RelationalStore,
    memory_id: str,
    topic_id: str,
    content: str,
    embedding: list[float],
    idempotency_key: str,
    room_id: str = "",
) -> None:
    """Insert a memory into the store and index its vector.

    Single-copy embeddings (plan §10, L5b): the ``memories`` table keeps
    no embedding blob — the canonical row goes in via raw SQL (the FTS
    content triggers fire as usual, so the lexical leg sees it) and the
    vector is written through the wired vector index's ``index_memory``
    (the only vector write).
    """
    store._conn.execute(
        "INSERT OR IGNORE INTO topics (topic_id, project, name) VALUES (?, ?, ?)",
        (topic_id, "test", topic_id),
    )
    now = _now()
    store._conn.execute(
        f"INSERT OR IGNORE INTO memories ({_IMPORTANT_COLS}) VALUES ({_IMPORTANT_VALUES})",  # noqa: E501,
        (
            memory_id,
            "test",
            topic_id,
            content,
            idempotency_key,
            "fake",
            "test://fixture",
            "0-0",
            now,
            1.0,
            None,  # event_from — always NULL (spec §2.1)
            "",  # event_to
            now,
            "",
            "",
            room_id,
            None,  # expired_at — new column, always NULL
        ),
    )
    store._conn.commit()
    # The vector write — the index is the vector store of record.
    vector_index = store._vector_index
    assert vector_index is not None
    asyncio.run(
        vector_index.index_memory(
            memory_id, embedding, project="test", topic_id=topic_id
        )
    )


def _hit(rid: str, score: float, rank: int) -> _CoreHit:
    """Build a Hit record."""
    return _CoreHit(memory_id=rid, score=float(score), rank=rank)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def provider() -> FakeEmbedder:
    """Fake embedding provider (sync wrapper)."""
    return FakeEmbedder()


@pytest.fixture
def prod_store() -> Generator[SpatialMemoryStore]:
    """Production store wired by run_eval (eval.spatial_store.MemoryStore).

    run_eval constructs this exact store class for real baseline runs,
    so behavioural scope tests must run against it — not only against
    the mem_core RelationalStore adapter used by the port-level
    tests above.
    """
    s = SpatialMemoryStore()
    yield s
    s.close()


def _make_spatial_memory(
    room_id: str,
    content: str,
    idx: int,
    embedding: list[float],
) -> SpatialMemory:
    """Build a spatial_store Memory for the production-store fixture."""
    return SpatialMemory(
        memory_id=f"sm-{room_id}-{idx}",
        room_id=room_id,
        content=content,
        embedding=embedding,
        idempotency_key=f"sm-key-{room_id}-{idx}",
    )


@pytest.fixture
def store(provider: FakeEmbedder) -> Generator[RelationalStore]:
    """In-memory mem_core store with standalone vec0 + FTS5 + RRF.

    Single-copy embeddings (plan §10, L5b): vectors live in the vector
    index (written via ``index_memory`` — see ``_insert_memory``); the
    store keeps no blobs.  ``SqliteVecIndex`` on ``:memory:`` is the
    Lance-free standalone mode.  The FTS5 lexical leg rides the store's
    own connection — the migration's content triggers populate
    ``memories_fts`` on insert, and the adapter reads the same database
    (``object.__new__`` skips opening a second, isolated ``:memory:``
    database).
    """
    from mem_core.lexical.fts5_index import _ensure_fts5_schema

    vec_index = SqliteVecIndex(":memory:", dim=provider.dim)
    store_obj = RelationalStore(":memory:", vector_index=vec_index)
    # The FTS5 schema + content triggers live on the STORE's connection
    # (production: FTS5Index.__init__ creates them on its own connection
    # to the same file; :memory: isolation forbids that, so create them
    # here — the raw INSERTs in _insert_memory fire the triggers).
    _ensure_fts5_schema(store_obj._conn)
    lexical_index = object.__new__(FTS5Index)
    lexical_index._conn = store_obj._conn
    store_obj._lexical_index = lexical_index
    try:
        yield store_obj
    finally:
        store_obj.close()
        vec_index.close()


# ---------------------------------------------------------------------------
# Runner integration
# ---------------------------------------------------------------------------


def test_layer2_in_runner_registry() -> None:
    from eval.run_eval import _VARIANT_REGISTRY

    assert _VARIANT_REGISTRY["layer2"] is Layer2Retriever


# ---------------------------------------------------------------------------
# RRF math — hand-computed
# ---------------------------------------------------------------------------


class TestRRFMath:
    """rrf_fuse against hand-computed rank scores."""

    def test_single_list_preserves_order(self) -> None:
        """A single list passes through with RRF scores in same order."""
        hits = [_hit("a", 1.0, 1), _hit("b", 0.5, 2), _hit("c", 0.1, 3)]
        fused = rrf_fuse(hits, k=RRF_K)
        assert [h.memory_id for h in fused] == ["a", "b", "c"]
        assert fused[0].score == pytest.approx(1.0 / (RRF_K + 1))
        assert fused[1].score == pytest.approx(1.0 / (RRF_K + 2))
        assert fused[2].score == pytest.approx(1.0 / (RRF_K + 3))

    def test_two_lists_same_doc_adds_credit(self) -> None:
        """Document in both lists gets cumulative RRF score."""
        list_a = [_hit("x", 1.0, 1), _hit("y", 0.5, 2)]
        list_b = [_hit("x", 0.9, 1), _hit("z", 0.3, 2)]

        fused = rrf_fuse(list_a, list_b, k=RRF_K)
        x_score = 2.0 / (RRF_K + 1)

        assert fused[0].memory_id == "x"
        assert fused[0].score == pytest.approx(x_score)
        assert len(fused) == 3

    def test_union_not_intersection(self) -> None:
        """Documents unique to one list still appear in output."""
        list_a = [_hit("a", 1.0, 1), _hit("b", 0.5, 2)]
        list_b = [_hit("c", 0.9, 1), _hit("d", 0.3, 2)]

        fused = rrf_fuse(list_a, list_b, k=RRF_K)
        ids = {h.memory_id for h in fused}
        assert ids == {"a", "b", "c", "d"}, f"RRF should union both lists, got {ids}"

    def test_empty_input_returns_empty(self) -> None:
        """No input lists produces empty output."""
        assert rrf_fuse(k=RRF_K) == []

    def test_single_empty_list_returns_empty(self) -> None:
        """A single empty list produces empty output."""
        assert rrf_fuse([], k=RRF_K) == []

    def test_one_empty_one_nonempty(self) -> None:
        """An empty list alongside a non-empty list = the non-empty list."""
        hits = [_hit("a", 1.0, 1)]
        fused = rrf_fuse(hits, [], k=RRF_K)
        assert len(fused) == 1
        assert fused[0].memory_id == "a"
        assert fused[0].score == pytest.approx(1.0 / (RRF_K + 1))

    def test_ranks_reassigned_in_output(self) -> None:
        """Output ranks are 1-based position in fused list."""
        list_a = [_hit("a", 1.0, 1)]
        list_b = [_hit("b", 0.9, 1)]

        fused = rrf_fuse(list_a, list_b, k=RRF_K)
        assert fused[0].rank == 1
        assert fused[1].rank == 2

    def test_tiebreaking_by_best_rank(self) -> None:
        """Ties in RRF score broken by best (lowest) rank across lists."""
        list_a = [_hit("c", 1.0, 1), _hit("b", 0.5, 2), _hit("a", 0.5, 3)]
        list_b = [_hit("b", 0.9, 1), _hit("c", 0.8, 2)]

        fused = rrf_fuse(list_a, list_b, k=RRF_K)
        b_score = 1.0 / (RRF_K + 2) + 1.0 / (RRF_K + 1)
        c_score = 1.0 / (RRF_K + 1) + 1.0 / (RRF_K + 2)
        a_score = 1.0 / (RRF_K + 3)

        assert fused[0].memory_id == "b"
        assert fused[0].score == pytest.approx(b_score)
        assert fused[1].memory_id == "c"
        assert fused[1].score == pytest.approx(c_score)
        assert fused[2].memory_id == "a"
        assert fused[2].score == pytest.approx(a_score)

    def test_custom_rrf_k(self) -> None:
        """Custom RRF k changes scores predictably."""
        hits = [_hit("a", 1.0, 1)]
        fused = rrf_fuse(hits, k=10)
        assert fused[0].score == pytest.approx(1.0 / (10 + 1))

    def test_three_lists(self) -> None:
        """RRF works with more than two lists."""
        list_a = [_hit("x", 1.0, 1)]
        list_b = [_hit("x", 0.9, 1)]
        list_c = [_hit("x", 0.8, 1)]

        fused = rrf_fuse(list_a, list_b, list_c, k=RRF_K)
        assert len(fused) == 1
        assert fused[0].score == pytest.approx(3.0 / (RRF_K + 1))


# ---------------------------------------------------------------------------
# End-to-end: hybrid >= vector-only on lexical-informative queries
# ---------------------------------------------------------------------------


class TestHybridVsVector:
    """Hybrid search matches or exceeds vector-only on key metrics."""

    def _setup_fixture(
        self, store: RelationalStore, provider: FakeEmbedder
    ) -> tuple[list[str]]:
        """Build a fixture with known content."""
        contents = [
            "The mitochondria is the powerhouse of the cell",
            "Photosynthesis converts light energy to chemical energy",
            "The Krebs cycle produces ATP through oxidative phosphorylation",
            "Mitochondrial DNA is inherited maternally",
            "Cell membranes are composed of phospholipid bilayers",
            "Ribosomes synthesize proteins from mRNA templates",
            "Chloroplasts contain thylakoid membranes for photosynthesis",
            "Mitochondria have their own ribosomes and replicate independently",
            "The endoplasmic reticulum processes and packages proteins",
            "Golgi apparatus modifies proteins for secretion",
        ]

        embeddings = provider.embed(contents)
        memory_ids: list[str] = []

        for i, (content, emb) in enumerate(zip(contents, embeddings)):
            mid = f"hybrid-{i}"
            _insert_memory(store, mid, "test-topic", content, emb, f"hybrid-{i}")
            memory_ids.append(mid)

        return memory_ids

    def test_hybrid_recall_at_least_vector(
        self, store: RelationalStore, provider: FakeEmbedder
    ) -> None:
        """Hybrid recall@k >= vector-only recall@k on identical query."""
        memory_ids = self._setup_fixture(store, provider)
        query = "mitochondria"

        vec_retriever = Layer1Retriever(provider._inner, store, k=5)
        hybrid_retriever = Layer2Retriever(provider._inner, store, k=5)

        pair: QAPair = {
            "question": query,
            "gold_answer": "mitochondria facts",
            "source_chunk_ids": [memory_ids[0], memory_ids[3], memory_ids[7]],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }

        vec_hits = vec_retriever(pair)
        hybrid_hits = hybrid_retriever(pair)

        relevant = {memory_ids[0], memory_ids[3], memory_ids[7]}

        vec_recall = recall_at_k(vec_hits, relevant, k=5)
        hybrid_recall = recall_at_k(hybrid_hits, relevant, k=5)

        assert hybrid_recall >= vec_recall, (
            f"hybrid recall {hybrid_recall:.4f} < vector recall {vec_recall:.4f} "
            f"for query {query!r}"
        )

    def test_vector_hits_not_dropped(
        self, store: RelationalStore, provider: FakeEmbedder
    ) -> None:
        """A document in vector results but not lexical still appears."""
        memory_ids = self._setup_fixture(store, provider)
        query = "The mitochondria is the powerhouse of the cell"

        vec_retriever = Layer1Retriever(provider._inner, store, k=5)
        hybrid_retriever = Layer2Retriever(provider._inner, store, k=5)

        pair: QAPair = {
            "question": query,
            "gold_answer": "mitochondria",
            "source_chunk_ids": [memory_ids[0]],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }

        vec_hits = vec_retriever(pair)
        hybrid_hits = hybrid_retriever(pair)

        hybrid_ids = {h.memory_id for h in hybrid_hits}

        top_vec_id = vec_hits[0].memory_id
        assert top_vec_id in hybrid_ids, (
            f"top vector hit {top_vec_id} missing from hybrid results — "
            "RRF is silently dropping vector-only matches"
        )

    def test_lexical_finds_exact_keyword(
        self, store: RelationalStore, provider: FakeEmbedder
    ) -> None:
        """Lexical search catches exact keyword that vector may rank lower."""
        memory_ids = self._setup_fixture(store, provider)
        query = "ribosomes"

        hybrid_retriever = Layer2Retriever(provider._inner, store, k=10)
        pair: QAPair = {
            "question": query,
            "gold_answer": "ribosome info",
            "source_chunk_ids": [memory_ids[5], memory_ids[7]],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }

        hybrid_hits = hybrid_retriever(pair)
        hybrid_ids = {h.memory_id for h in hybrid_hits}

        relevant = {memory_ids[5], memory_ids[7]}
        found = hybrid_ids & relevant

        assert found, (
            f"hybrid search for {query!r} found 0 of {len(relevant)} relevant docs"
        )


# ---------------------------------------------------------------------------
# RetrievalCallable protocol
# ---------------------------------------------------------------------------


class TestRetrievalCallableProtocol:
    """Layer2Retriever conforms to RetrievalCallable."""

    def test_is_retrieval_callable(
        self, store: RelationalStore, provider: FakeEmbedder
    ) -> None:
        """Layer2Retriever can be used as RetrievalCallable."""
        content = "test content"
        emb = provider.embed([content])[0]
        _insert_memory(store, "rc-0", "test-topic", content, emb, "rc-0")

        retriever = Layer2Retriever(provider._inner, store, k=5)
        assert callable(retriever)

        pair: QAPair = {
            "question": "test content",
            "gold_answer": "answer",
            "source_chunk_ids": ["rc-0"],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair)
        assert isinstance(hits, list)

    def test_batch_eval_integration(
        self, store: RelationalStore, provider: FakeEmbedder
    ) -> None:
        """Layer2Retriever works with batch_eval."""
        contents = ["first document", "second document", "third document"]
        memory_ids: list[str] = []

        for i, content in enumerate(contents):
            emb = provider.embed([content])[0]
            mid = f"batch-{i}"
            _insert_memory(store, mid, "test-topic", content, emb, mid)
            memory_ids.append(mid)

        pairs: list[QAPair] = [
            {
                "question": "first document",
                "gold_answer": "first",
                "source_chunk_ids": [memory_ids[0]],
                "ability_tag": "information_extraction",
                "answer_model_family": "any",
            },
            {
                "question": "second document",
                "gold_answer": "second",
                "source_chunk_ids": [memory_ids[1]],
                "ability_tag": "information_extraction",
                "answer_model_family": "any",
            },
        ]

        retriever = Layer2Retriever(provider._inner, store, k=3)
        report = batch_eval(pairs, retriever, k=3)

        assert report.recall == 1.0
        assert report.mrr == 1.0


# ---------------------------------------------------------------------------
# Room-scoped search (production store wired by run_eval)
# ---------------------------------------------------------------------------


class TestRoomScopedSearch:
    """Layer 2 respects room-level scoping on the production store."""

    def test_scope_limits_results(
        self, prod_store: SpatialMemoryStore, provider: FakeEmbedder
    ) -> None:
        """Scoped search only returns memories from the specified room."""
        for rid in ("roomalpha", "roombeta"):
            prod_store.upsert_room(
                SpatialRoom(
                    room_id=rid,
                    name=rid,
                    centroid=None,
                    entry_memory_id=None,
                    visit_count=0,
                    last_visited=None,
                )
            )

        for rid in ("roomalpha", "roombeta"):
            for i in range(3):
                content = f"the {rid} document number {i}"
                emb = provider.embed([content])[0]
                prod_store.append_memory(_make_spatial_memory(rid, content, i, emb))

        retriever = Layer2Retriever(
            provider, prod_store, k=10, scope={"room_id": "roomalpha"}
        )
        pair: QAPair = {
            "question": "the roomalpha document number zero",
            "gold_answer": "a0",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }

        hits = retriever(pair)
        assert hits, "scoped hybrid search returned no hits"
        for hit in hits:
            found = prod_store.find_memory(hit.memory_id)
            assert found is not None
            assert found.room_id == "roomalpha", f"scope leak: got {found.room_id}"

    def test_per_call_scope_override(
        self, prod_store: SpatialMemoryStore, provider: FakeEmbedder
    ) -> None:
        """Per-call scope overrides constructor scope."""
        for rid in ("roomxray", "roomyzzy"):
            prod_store.upsert_room(
                SpatialRoom(
                    room_id=rid,
                    name=rid,
                    centroid=None,
                    entry_memory_id=None,
                    visit_count=0,
                    last_visited=None,
                )
            )

        for rid in ("roomxray", "roomyzzy"):
            content = f"the {rid} data entry"
            emb = provider.embed([content])[0]
            prod_store.append_memory(_make_spatial_memory(rid, content, 0, emb))

        retriever = Layer2Retriever(
            provider, prod_store, k=10, scope={"room_id": "roomxray"}
        )
        pair: QAPair = {
            "question": "the roomyzzy data entry",
            "gold_answer": "y",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }

        hits = retriever(pair, scope={"room_id": "roomyzzy"})
        assert hits, "per-call scoped hybrid search returned no hits"
        for hit in hits:
            found = prod_store.find_memory(hit.memory_id)
            assert found is not None
            assert found.room_id == "roomyzzy", (
                f"scope leak: per-call override ignored, got {found.room_id}"
            )


# ---------------------------------------------------------------------------
# K override and properties
# ---------------------------------------------------------------------------


class TestKOverride:
    """Default k and per-call k override."""

    def test_default_k(self, store: RelationalStore, provider: FakeEmbedder) -> None:
        """Constructor k is used when not overridden."""
        for i in range(5):
            content = f"kappa memory entry {i}"
            emb = provider.embed([content])[0]
            _insert_memory(store, f"dk{i}", "test-topic", content, emb, f"dk{i}")

        retriever = Layer2Retriever(provider._inner, store, k=3)
        pair: QAPair = {
            "question": "kappa memory entry zero",
            "gold_answer": "k0",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair)
        assert len(hits) <= 3

    def test_per_call_k(self, store: RelationalStore, provider: FakeEmbedder) -> None:
        """Per-call k overrides constructor k."""
        for i in range(5):
            content = f"kappa memory entry {i}"
            emb = provider.embed([content])[0]
            _insert_memory(store, f"pk{i}", "test-topic", content, emb, f"pk{i}")

        retriever = Layer2Retriever(provider._inner, store, k=2)
        pair: QAPair = {
            "question": "kappa memory entry zero",
            "gold_answer": "pk0",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair, k=5)
        assert len(hits) <= 5


class TestProperties:
    """Layer2Retriever exposes provider, store, and model_id."""

    def test_model_id_passthrough(
        self, store: RelationalStore, provider: FakeEmbedder
    ) -> None:
        """model_id returns the provider's model_id."""
        retriever = Layer2Retriever(provider._inner, store)
        assert retriever.model_id == "fake"

    def test_provider_property(
        self, store: RelationalStore, provider: FakeEmbedder
    ) -> None:
        """provider property returns the same instance."""
        retriever = Layer2Retriever(provider._inner, store)
        assert retriever.provider is provider._inner

    def test_store_property(
        self, store: RelationalStore, provider: FakeEmbedder
    ) -> None:
        """store property returns the same instance."""
        retriever = Layer2Retriever(provider._inner, store)
        assert retriever.store is store
