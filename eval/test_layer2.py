"""Tests for eval.layer2 — hybrid vector + lexical with RRF rank fusion.

Verifies:
- RRF fusion math against hand-computed scores
- Hybrid recall ≥ vector-only recall on lexical-informative queries
- Vector hits are never silently dropped (union, not intersection)
- RetrievalCallable protocol conformance
- Runner integration (layer2 variant in registry)
"""

from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime

import pytest

from eval._store.types import Hit, Memory, Room
from eval.embeddings import FakeEmbedder
from eval.layer2 import RRF_K, Layer2Retriever, rrf_fuse
from eval.metrics import batch_eval, recall_at_k
from eval.qa_pairs import QAPair
from eval.run_eval import _VARIANT_REGISTRY
from eval.store import MemoryStore

# — runner integration -----------------------------------------------


def test_layer2_in_runner_registry() -> None:
    assert _VARIANT_REGISTRY["layer2"] is Layer2Retriever


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _make_memory(
    room_id: str,
    content: str,
    idempotency_key: str,
    *,
    embedding: list[float] | None = None,
) -> Memory:
    """Build a Memory record for test insertion."""
    return Memory(
        memory_id="",
        room_id=room_id,
        content=content,
        embedding=embedding or [],
        idempotency_key=idempotency_key,
        temporal_rank=0.0,
        centroid_distance=0.0,
        importance=1.0,
        valid_from=_now(),
        valid_to=None,
        created_at=_now(),
        source_uri="test://fixture",
        span="0-0",
        observed_at=_now(),
    )


def _hit(rid: str, score: float, rank: int) -> Hit:
    """Build a Hit record."""
    return Hit(memory_id=rid, score=float(score), rank=rank)


@pytest.fixture
def store() -> Generator[MemoryStore]:  # type: ignore[misc]
    """In-memory store."""
    s = MemoryStore()
    yield s
    s.close()


@pytest.fixture
def provider() -> FakeEmbedder:
    """Fake embedding provider."""
    return FakeEmbedder()


# ---------------------------------------------------------------------------
# RRF math — hand-computed
# ---------------------------------------------------------------------------


class TestRRFMath:
    """rrf_fuse against hand-computed rank scores."""

    def test_single_list_preserves_order(self) -> None:
        """A single list passes through with RRF scores in same order."""
        hits = [_hit("a", 1.0, 1), _hit("b", 0.5, 2), _hit("c", 0.1, 3)]
        fused = rrf_fuse(hits, k=RRF_K)

        assert [h["memory_id"] for h in fused] == ["a", "b", "c"]
        assert fused[0]["score"] == pytest.approx(1.0 / (RRF_K + 1))
        assert fused[1]["score"] == pytest.approx(1.0 / (RRF_K + 2))
        assert fused[2]["score"] == pytest.approx(1.0 / (RRF_K + 3))

    def test_two_lists_same_doc_adds_credit(self) -> None:
        """Document in both lists gets cumulative RRF score."""
        list_a = [_hit("x", 1.0, 1), _hit("y", 0.5, 2)]
        list_b = [_hit("x", 0.9, 1), _hit("z", 0.3, 2)]

        fused = rrf_fuse(list_a, list_b, k=RRF_K)

        # "x" appears rank 1 in both → 1/(61+1) + 1/(61+1)
        x_score = 2.0 / (RRF_K + 1)
        # "y" rank 2 in list_a only -> 1/(61+2)
        # "z" rank 2 in list_b only -> 1/(61+2)

        assert fused[0]["memory_id"] == "x"
        assert fused[0]["score"] == pytest.approx(x_score)
        assert len(fused) == 3

    def test_union_not_intersection(self) -> None:
        """Documents unique to one list still appear in output."""
        list_a = [_hit("a", 1.0, 1), _hit("b", 0.5, 2)]
        list_b = [_hit("c", 0.9, 1), _hit("d", 0.3, 2)]

        fused = rrf_fuse(list_a, list_b, k=RRF_K)
        ids = {h["memory_id"] for h in fused}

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
        assert fused[0]["memory_id"] == "a"
        assert fused[0]["score"] == pytest.approx(1.0 / (RRF_K + 1))

    def test_ranks_reassigned_in_output(self) -> None:
        """Output ranks are 1-based position in fused list."""
        list_a = [_hit("a", 1.0, 1)]
        list_b = [_hit("b", 0.9, 1)]

        fused = rrf_fuse(list_a, list_b, k=RRF_K)
        assert fused[0]["rank"] == 1
        assert fused[1]["rank"] == 2

    def test_tiebreaking_by_best_rank(self) -> None:
        """Ties in RRF score broken by best (lowest) rank across lists.

        rrf_fuse uses list position (not Hit.rank field) as rank.
        """
        # list_a: c at pos 0 (rank 1), b at pos 1 (rank 2), a at pos 2 (rank 3)
        # list_b: b at pos 0 (rank 1), c at pos 1 (rank 2)
        #
        # b: 1/(61+2) + 1/(61+1) = 1/63 + 1/62 ≈ 0.0320
        # c: 1/(61+1) + 1/(61+2) = 1/62 + 1/63 ≈ 0.0320
        # a: 1/(61+3) = 1/64 ≈ 0.0156
        # b and c tied. Best rank: both have rank 1.
        # Tiebroken by memory_id -> b < c
        list_a = [_hit("c", 1.0, 1), _hit("b", 0.5, 2), _hit("a", 0.5, 3)]
        list_b = [_hit("b", 0.9, 1), _hit("c", 0.8, 2)]

        fused = rrf_fuse(list_a, list_b, k=RRF_K)

        b_score = 1.0 / (RRF_K + 2) + 1.0 / (RRF_K + 1)
        c_score = 1.0 / (RRF_K + 1) + 1.0 / (RRF_K + 2)
        a_score = 1.0 / (RRF_K + 3)

        assert fused[0]["memory_id"] == "b"
        assert fused[0]["score"] == pytest.approx(b_score)
        assert fused[1]["memory_id"] == "c"
        assert fused[1]["score"] == pytest.approx(c_score)
        assert fused[2]["memory_id"] == "a"
        assert fused[2]["score"] == pytest.approx(a_score)

    def test_custom_rrf_k(self) -> None:
        """Custom RRF k changes scores predictably."""
        hits = [_hit("a", 1.0, 1)]
        fused = rrf_fuse(hits, k=10)

        assert fused[0]["score"] == pytest.approx(1.0 / (10 + 1))

    def test_three_lists(self) -> None:
        """RRF works with more than two lists."""
        list_a = [_hit("x", 1.0, 1)]
        list_b = [_hit("x", 0.9, 1)]
        list_c = [_hit("x", 0.8, 1)]

        fused = rrf_fuse(list_a, list_b, list_c, k=RRF_K)

        assert len(fused) == 1
        # x at rank 1 in all three → 3/(61+1)
        assert fused[0]["score"] == pytest.approx(3.0 / (RRF_K + 1))


# ---------------------------------------------------------------------------
# End-to-end: hybrid ≥ vector-only on lexical-informative queries
# ---------------------------------------------------------------------------


class TestHybridVsVector:
    """Hybrid search matches or exceeds vector-only on key metrics."""

    def _setup_fixture(self, store: MemoryStore) -> tuple[FakeEmbedder, list[str]]:
        """Build a fixture with known content.

        Memories cover diverse topics so FakeEmbedder (MD5-seeded gauss)
        produces distinct vectors.  Contents chosen so that lexical search
        finds exact keyword matches that may not rank highly in vector
        space.

        Returns:
            (provider, memory_ids) — provider used to embed content,
            memory_ids are store-assigned ids.
        """
        provider = FakeEmbedder()
        store.upsert_room(
            Room(
                room_id="eval",
                name="EvalCorpus",
                centroid=None,
                entry_memory_id=None,
                visit_count=0,
                last_visited=None,
            )
        )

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

        for content, emb in zip(contents, embeddings):
            mem = _make_memory("eval", content, f"hybrid-{content[:8]}", embedding=emb)
            mid = store.append_memory(mem)
            memory_ids.append(mid)

        return provider, memory_ids

    def test_hybrid_recall_at_least_vector(self, store: MemoryStore) -> None:
        """Hybrid recall@k ≥ vector-only recall@k on identical query."""
        from eval.layer1 import Layer1Retriever

        provider, memory_ids = self._setup_fixture(store)

        # Query that matches multiple mitochondrial docs lexically
        query = "mitochondria"

        vec_retriever = Layer1Retriever(provider, store, k=5)
        hybrid_retriever = Layer2Retriever(provider, store, k=5)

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

    def test_vector_hits_not_dropped(self, store: MemoryStore) -> None:
        """A document in vector results but not lexical still appears."""
        provider, memory_ids = self._setup_fixture(store)

        # Query for the exact content of one memory.  Its vector will be
        # closest (identical embedding) but lexical search may or may not
        # match all terms.  The point is: vector hits must survive RRF.
        query = "The mitochondria is the powerhouse of the cell"

        from eval.layer1 import Layer1Retriever

        vec_retriever = Layer1Retriever(provider, store, k=5)
        hybrid_retriever = Layer2Retriever(provider, store, k=5)

        pair: QAPair = {
            "question": query,
            "gold_answer": "mitochondria",
            "source_chunk_ids": [memory_ids[0]],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }

        vec_hits = vec_retriever(pair)
        hybrid_hits = hybrid_retriever(pair)

        hybrid_ids = {h["memory_id"] for h in hybrid_hits}

        # The top vector hit (identical embedding -> rank 1) must appear
        # in hybrid results, even if lexical doesn't match it.
        top_vec_id = vec_hits[0]["memory_id"]
        assert top_vec_id in hybrid_ids, (
            f"top vector hit {top_vec_id} missing from hybrid results — "
            "RRF is silently dropping vector-only matches"
        )

    def test_lexical_finds_exact_keyword(self, store: MemoryStore) -> None:
        """Lexical search catches exact keyword that vector may rank lower."""
        provider, memory_ids = self._setup_fixture(store)

        # "ribosomes" appears in docs 5 and 7.
        query = "ribosomes"

        hybrid_retriever = Layer2Retriever(provider, store, k=10)
        pair: QAPair = {
            "question": query,
            "gold_answer": "ribosome info",
            "source_chunk_ids": [memory_ids[5], memory_ids[7]],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }

        hybrid_hits = hybrid_retriever(pair)
        hybrid_ids = {h["memory_id"] for h in hybrid_hits}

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

    def test_is_retrieval_callable(self, store: MemoryStore) -> None:
        """Layer2Retriever can be used as RetrievalCallable."""
        provider = FakeEmbedder()
        store.upsert_room(
            Room(
                room_id="r1",
                name="Rc",
                centroid=None,
                entry_memory_id=None,
                visit_count=0,
                last_visited=None,
            )
        )
        emb = provider.embed(["test content"])[0]
        mem = _make_memory("r1", "test content", "rc-0", embedding=emb)
        store.append_memory(mem)

        retriever = Layer2Retriever(provider, store, k=5)
        assert callable(retriever)

        pair: QAPair = {
            "question": "test content",
            "gold_answer": "answer",
            "source_chunk_ids": [mem["memory_id"]],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair)
        assert isinstance(hits, list)

    def test_batch_eval_integration(self, store: MemoryStore) -> None:
        """Layer2Retriever works with batch_eval."""
        provider = FakeEmbedder()
        store.upsert_room(
            Room(
                room_id="r1",
                name="Batch",
                centroid=None,
                entry_memory_id=None,
                visit_count=0,
                last_visited=None,
            )
        )

        contents = ["first document", "second document", "third document"]
        embeddings = provider.embed(contents)
        memory_ids: list[str] = []
        for i, (content, emb) in enumerate(zip(contents, embeddings)):
            mem = _make_memory("r1", content, f"batch-{i}", embedding=emb)
            memory_ids.append(store.append_memory(mem))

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

        retriever = Layer2Retriever(provider, store, k=3)
        report = batch_eval(pairs, retriever, k=3)

        # Both queries should find their target (exact text match in both
        # vector and lexical → strong RRF signal)
        assert report.recall == 1.0
        assert report.mrr == 1.0


# ---------------------------------------------------------------------------
# Room-scoped search
# ---------------------------------------------------------------------------


class TestRoomScopedSearch:
    """Layer 2 respects room-level scoping."""

    def test_scope_limits_results(self, store: MemoryStore) -> None:
        """Scoped search only returns memories from the specified room."""
        provider = FakeEmbedder()
        for rid in ("roomalpha", "roombeta"):
            store.upsert_room(
                Room(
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
                mem = _make_memory(rid, content, f"{rid}key{i}", embedding=emb)
                store.append_memory(mem)

        retriever = Layer2Retriever(
            provider, store, k=10, scope={"room_id": "roomalpha"}
        )
        pair: QAPair = {
            "question": "the roomalpha document number zero",
            "gold_answer": "a0",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }

        hits = retriever(pair)
        for hit in hits:
            found = store.find_memory(hit["memory_id"])
            assert found is not None
            assert found["room_id"] == "roomalpha", (
                f"scope leak: got {found['room_id']}"
            )

    def test_per_call_scope_override(self, store: MemoryStore) -> None:
        """Per-call scope overrides constructor scope."""
        provider = FakeEmbedder()
        for rid in ("roomxray", "roomyzzy"):
            store.upsert_room(
                Room(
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
            mem = _make_memory(rid, content, f"pc{rid}", embedding=emb)
            store.append_memory(mem)

        retriever = Layer2Retriever(
            provider, store, k=10, scope={"room_id": "roomxray"}
        )
        pair: QAPair = {
            "question": "the roomyzzy data entry",
            "gold_answer": "y",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }

        hits = retriever(pair, scope={"room_id": "roomyzzy"})
        for hit in hits:
            found = store.find_memory(hit["memory_id"])
            assert found is not None
            assert found["room_id"] == "roomyzzy"


# ---------------------------------------------------------------------------
# K override and properties
# ---------------------------------------------------------------------------


class TestKOverride:
    """Default k and per-call k override."""

    def test_default_k(self, store: MemoryStore) -> None:
        """Constructor k is used when not overridden."""
        provider = FakeEmbedder()
        store.upsert_room(
            Room(
                room_id="r1",
                name="K",
                centroid=None,
                entry_memory_id=None,
                visit_count=0,
                last_visited=None,
            )
        )

        for i in range(5):
            content = f"kappa memory entry {i}"
            emb = provider.embed([content])[0]
            mem = _make_memory("r1", content, f"dk{i}", embedding=emb)
            store.append_memory(mem)

        retriever = Layer2Retriever(provider, store, k=3)
        pair: QAPair = {
            "question": "kappa memory entry zero",
            "gold_answer": "k0",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair)
        assert len(hits) <= 3  # at most k=3

    def test_per_call_k(self, store: MemoryStore) -> None:
        """Per-call k overrides constructor k."""
        provider = FakeEmbedder()
        store.upsert_room(
            Room(
                room_id="r1",
                name="K",
                centroid=None,
                entry_memory_id=None,
                visit_count=0,
                last_visited=None,
            )
        )

        for i in range(5):
            content = f"kappa memory entry {i}"
            emb = provider.embed([content])[0]
            mem = _make_memory("r1", content, f"pk{i}", embedding=emb)
            store.append_memory(mem)

        retriever = Layer2Retriever(provider, store, k=2)
        pair: QAPair = {
            "question": "kappa memory entry zero",
            "gold_answer": "pk0",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair, k=5)
        assert len(hits) == 5  # k=5 overrides constructor k=2


class TestProperties:
    """Layer2Retriever exposes provider, store, and model_id."""

    def test_model_id_passthrough(self, store: MemoryStore) -> None:
        """model_id returns the provider's model_id."""
        provider = FakeEmbedder()
        retriever = Layer2Retriever(provider, store)
        assert retriever.model_id == "fake"

    def test_provider_property(self, store: MemoryStore) -> None:
        """provider property returns the same instance."""
        provider = FakeEmbedder()
        retriever = Layer2Retriever(provider, store)
        assert retriever.provider is provider

    def test_store_property(self, store: MemoryStore) -> None:
        """store property returns the same instance."""
        retriever = Layer2Retriever(FakeEmbedder(), store)
        assert retriever.store is store
