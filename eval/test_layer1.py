"""Tests for eval.layer1 — vector-only retrieval baseline.

Verifies:
- Layer 1 end-to-end: store → embed → search → ranked hits
- RetrievalCallable protocol conformance (plugs into batch_eval)
- recall@k on a hand-checkable fixture set
- Room-scoped search
- Default k and per-call k override
"""

from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime

import pytest

from eval._store.types import Hit, Memory, Room
from eval.embeddings import FakeEmbedder
from eval.layer1 import Layer1Retriever
from eval.metrics import batch_eval, recall_at_k
from eval.qa_pairs import QAPair
from eval.store import MemoryStore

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
# Hand-checkable fixture set
# ---------------------------------------------------------------------------


class TestEndToEndFixture:
    """End-to-end: store → embed → search → recall@k on known data.

    Fixture design:
    - 5 memories, each embedded from its content via FakeEmbedder.
    - Query is the exact content of memory 2.
    - Expected: memory 2 is rank 1 (identical embedding = cosine 1.0).
    - recall@1 over {memory_2_id} = 1.0 (perfect recall for k=1).
    """

    def test_identical_query_returns_same_memory_at_rank_1(
        self, store: MemoryStore
    ) -> None:
        """Query identical to stored content returns that memory at rank 1."""
        provider = FakeEmbedder()
        room = Room(
            room_id="r1",
            name="Fixture",
            centroid=None,
            entry_memory_id=None,
            visit_count=0,
            last_visited=None,
        )
        store.upsert_room(room)

        contents = [
            "The sky is blue",
            "Rust compiles fast",
            "Python is dynamically typed",
            "SQLite supports JSON",
            "Rust has ownership",
        ]
        embeddings = provider.embed(contents)

        memory_ids: list[str] = []
        for i, (content, emb) in enumerate(zip(contents, embeddings)):
            mem = _make_memory("r1", content, f"key-{i}", embedding=emb)
            mid = store.append_memory(mem)
            memory_ids.append(mid)

        # Query with exact content of memory index 2
        target_idx = 2
        query_content = contents[target_idx]

        retriever = Layer1Retriever(provider, store, k=5)
        pair: QAPair = {
            "question": query_content,
            "gold_answer": "Python is dynamically typed",
            "source_chunk_ids": [memory_ids[target_idx]],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }

        hits: list[Hit] = retriever(pair)
        assert len(hits) == 5, f"expected 5 hits, got {len(hits)}"

        # Memory with identical embedding must be rank 1.
        assert hits[0]["memory_id"] == memory_ids[target_idx], (
            f"rank 1 is {hits[0]['memory_id']}, expected {memory_ids[target_idx]}"
        )
        assert hits[0]["rank"] == 1

        # recall@1 = 1.0 (the only relevant id is in top 1)
        relevant = {memory_ids[target_idx]}
        rec = recall_at_k(hits, relevant, k=1)
        assert rec == 1.0

    def test_recall_at_k_on_multi_relevant(self, store: MemoryStore) -> None:
        """recall@k with multiple relevant documents in the store."""
        provider = FakeEmbedder()
        room = Room(
            room_id="r1",
            name="Multi",
            centroid=None,
            entry_memory_id=None,
            visit_count=0,
            last_visited=None,
        )
        store.upsert_room(room)

        contents = [
            "Alpha goes to one",
            "Beta goes to two",
            "Gamma goes to three",
        ]
        embeddings = provider.embed(contents)

        memory_ids: list[str] = []
        for i, (content, emb) in enumerate(zip(contents, embeddings)):
            mem = _make_memory("r1", content, f"key-{i}", embedding=emb)
            mid = store.append_memory(mem)
            memory_ids.append(mid)

        # Query is content of memory 0 — it should be rank 1.
        # Relevant set = {memory_0, memory_1} (suppose both are relevant).
        # recall@2 = |retrieved ∩ relevant| / |relevant|
        retriever = Layer1Retriever(provider, store, k=3)
        pair: QAPair = {
            "question": contents[0],
            "gold_answer": "Alpha",
            "source_chunk_ids": [memory_ids[0], memory_ids[1]],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }

        hits = retriever(pair)
        relevant = {memory_ids[0], memory_ids[1]}

        # Memory 0 is rank 1.  Whether memory 1 is in top 2 depends on
        # embedding proximity.  But recall@3 (all results) should include
        # at least memory 0.
        rec_at_1 = recall_at_k(hits, relevant, k=1)
        assert rec_at_1 >= 0.5  # at least 1 of 2 relevant found in top 1

        rec_at_3 = recall_at_k(hits, relevant, k=3)
        assert rec_at_3 >= 0.5  # at least 1 of 2 in top 3


# ---------------------------------------------------------------------------
# RetrievalCallable protocol
# ---------------------------------------------------------------------------


class TestRetrievalCallableProtocol:
    """Layer1Retriever conforms to RetrievalCallable."""

    def test_is_retrieval_callable(self, store: MemoryStore) -> None:
        """Layer1Retriever can be used as RetrievalCallable."""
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

        retriever = Layer1Retriever(provider, store, k=5)

        # Verify it has the callable signature
        assert callable(retriever)

        # Verify it can be passed to batch_eval (which expects RetrievalCallable)
        pair: QAPair = {
            "question": "test content",
            "gold_answer": "answer",
            "source_chunk_ids": [mem["memory_id"]],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        # Direct call
        hits = retriever(pair)
        assert isinstance(hits, list)

    def test_batch_eval_integration(self, store: MemoryStore) -> None:
        """Layer1Retriever works with batch_eval."""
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

        retriever = Layer1Retriever(provider, store, k=3)
        report = batch_eval(pairs, retriever, k=3)

        # Both queries should find their target at rank 1
        assert report.recall == 1.0
        assert report.mrr == 1.0


# ---------------------------------------------------------------------------
# Room-scoped search
# ---------------------------------------------------------------------------


class TestRoomScopedSearch:
    """Layer 1 respects room-level scoping."""

    def test_scope_limits_results(self, store: MemoryStore) -> None:
        """Scoped search only returns memories from the specified room."""
        provider = FakeEmbedder()
        for rid in ("room-a", "room-b"):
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

        for rid in ("room-a", "room-b"):
            for i in range(3):
                content = f"{rid}-content-{i}"
                emb = provider.embed([content])[0]
                mem = _make_memory(rid, content, f"{rid}-{i}", embedding=emb)
                store.append_memory(mem)

        retriever = Layer1Retriever(provider, store, k=10, scope={"room_id": "room-a"})
        pair: QAPair = {
            "question": "room-a-content-0",
            "gold_answer": "a0",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }

        hits = retriever(pair)
        for hit in hits:
            found = store.find_memory(hit["memory_id"])
            assert found is not None
            assert found["room_id"] == "room-a", f"scope leak: got {found['room_id']}"

    def test_per_call_scope_override(self, store: MemoryStore) -> None:
        """Per-call scope overrides constructor scope."""
        provider = FakeEmbedder()
        for rid in ("room-x", "room-y"):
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

        for rid in ("room-x", "room-y"):
            content = f"{rid}-data"
            emb = provider.embed([content])[0]
            mem = _make_memory(rid, content, f"pc-{rid}", embedding=emb)
            store.append_memory(mem)

        # Constructor scope = room-x
        retriever = Layer1Retriever(provider, store, k=10, scope={"room_id": "room-x"})
        pair: QAPair = {
            "question": "room-y-data",
            "gold_answer": "y",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }

        # Override to room-y
        hits = retriever(pair, scope={"room_id": "room-y"})
        for hit in hits:
            found = store.find_memory(hit["memory_id"])
            assert found is not None
            assert found["room_id"] == "room-y"


# ---------------------------------------------------------------------------
# K override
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
            emb = provider.embed([f"k-mem-{i}"])[0]
            mem = _make_memory("r1", f"k-mem-{i}", f"dk-{i}", embedding=emb)
            store.append_memory(mem)

        retriever = Layer1Retriever(provider, store, k=2)
        pair: QAPair = {
            "question": "k-mem-0",
            "gold_answer": "k0",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair)
        assert len(hits) == 2  # k=2 from constructor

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
            emb = provider.embed([f"pk-mem-{i}"])[0]
            mem = _make_memory("r1", f"pk-mem-{i}", f"pk-{i}", embedding=emb)
            store.append_memory(mem)

        retriever = Layer1Retriever(provider, store, k=2)
        pair: QAPair = {
            "question": "pk-mem-0",
            "gold_answer": "pk0",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair, k=5)
        assert len(hits) == 5  # k=5 overrides constructor k=2


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------


class TestProperties:
    """Layer1Retriever exposes provider, store, and model_id."""

    def test_model_id_passthrough(self, store: MemoryStore) -> None:
        """model_id returns the provider's model_id."""
        provider = FakeEmbedder()
        retriever = Layer1Retriever(provider, store)
        assert retriever.model_id == "fake"

    def test_provider_property(self, store: MemoryStore) -> None:
        """provider property returns the same instance."""
        provider = FakeEmbedder()
        retriever = Layer1Retriever(provider, store)
        assert retriever.provider is provider

    def test_store_property(self, store: MemoryStore) -> None:
        """store property returns the same instance."""
        retriever = Layer1Retriever(FakeEmbedder(), store)
        assert retriever.store is store
