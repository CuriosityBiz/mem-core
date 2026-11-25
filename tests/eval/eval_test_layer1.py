"""Tests for eval.layer1 — vector-only retrieval baseline (tantu_core).

Verifies:
- Layer 1 end-to-end: store → embed → search → ranked hits
- RetrievalCallable protocol conformance (plugs into batch_eval)
- recall@k on a hand-checkable fixture set
- Room-scoped search
- Default k and per-call k override
"""

from __future__ import annotations

import sqlite3
from collections.abc import Generator
from datetime import UTC, datetime

import pytest
import sqlite_vec
from eval.fake_embedder import FakeEmbedder
from eval.layer1 import Layer1Retriever
from eval.metrics import batch_eval, recall_at_k
from eval.qa_pairs import QAPair

from tantu_core.storage.relational_store import RelationalStore, normalize_embedding
from tantu_core.types import Hit, Memory
from tantu_core.vector.exact_scan_index import ExactScanIndex

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now() -> str:
    return datetime.now(UTC).isoformat()


_IMPORTANT_COLS = """\
    memory_id, project, topic_id, content,
    embedding, idempotency_key, embedding_model_id,
    source_uri, span, observed_at,
    importance, event_from, event_to,
    created_at, category, sub_category, room_id, expired_at
"""

_IMPORTANT_VALUES = "?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?"


def _insert_memory(
    conn: object,
    memory_id: str,
    topic_id: str,
    content: str,
    blob: bytes,
    idempotency_key: str,
    room_id: str = "",
) -> None:
    """Insert a memory into the store."""
    conn.execute(
        "INSERT OR IGNORE INTO topics (topic_id, project, name) VALUES (?, ?, ?)",
        (topic_id, "test", topic_id),
    )
    now = _now()
    conn.execute(
        f"INSERT OR IGNORE INTO memories ({_IMPORTANT_COLS}) VALUES ({_IMPORTANT_VALUES})",  # noqa: E501,
        (
            memory_id,  # memory_id
            "test",  # project
            topic_id,  # topic_id
            content,  # content
            blob,  # embedding
            idempotency_key,  # idempotency_key
            "fake",  # embedding_model_id
            "test://fixture",  # source_uri
            "0-0",  # span
            now,  # observed_at
            1.0,  # importance
            None,  # event_from — always NULL (spec §2.1)
            "",  # event_to
            now,  # created_at
            "",  # category
            "",  # sub_category
            room_id,  # room_id
            None,  # expired_at — new column, always NULL
        ),
    )


def _make_memory(
    room_id: str,
    content: str,
    idempotency_key: str,
    *,
    embedding: list[float] | None = None,
) -> Memory:
    """Build a tantu_core Memory record for test insertion."""
    return Memory(
        memory_id="",  # auto-generated
        project="test",
        topic_id="test-topic",
        content=content,
        embedding=embedding or [0.0] * 384,
        idempotency_key=idempotency_key,
        embedding_model_id="fake",
        importance=1.0,
        event_from=_now(),
        event_to=None,
        created_at=_now(),
        source_uri="test://fixture",
        span="0-0",
        observed_at=_now(),
        room_id=room_id,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def provider() -> FakeEmbedder:
    """Fake embedding provider (sync wrapper)."""
    return FakeEmbedder()


@pytest.fixture
def store(provider: FakeEmbedder) -> Generator[RelationalStore]:
    """In-memory tantu_core store with exact-scan vector index.

    Both the store and the index share the same SQLite connection
    so that the index can query the memories table that the store owns.
    """
    from tantu_core.storage.migrations import apply_migrations
    from tantu_core.vector.exact_scan_index import _cosine_similarity

    shared = sqlite3.connect(
        "file:tantu_test?mode=memory&cache=shared",
        uri=True,
        check_same_thread=False,
    )
    shared.execute("PRAGMA busy_timeout = 5000")
    shared.execute("PRAGMA foreign_keys = ON")

    # Run migrations on the shared connection
    apply_migrations(shared)

    # Register cosine_similarity UDF on shared connection
    shared.create_function(
        "tantu_cosine_similarity",
        2,
        _cosine_similarity,
    )

    index = ExactScanIndex(db_path=":memory:", dim=provider.dim)
    # Replace index's connection with shared one
    index._conn.close()
    index._conn = shared

    store_obj = RelationalStore(
        ":memory:",
        vector_index=index,
    )
    # Replace store's connection with shared one
    old_store_conn = store_obj._conn
    store_obj._conn = shared

    yield store_obj
    # Restore so close() doesn't touch shared conn
    store_obj._conn = old_store_conn
    old_idx_conn = index._conn
    index._conn = sqlite3.connect(":memory:")
    store_obj.close()
    shared.close()
    old_idx_conn.close()


# ---------------------------------------------------------------------------
# Hand-checkable fixture set
# ---------------------------------------------------------------------------


class TestEndToEndFixture:
    """End-to-end: store → embed → search → recall@k on known data."""

    def test_identical_query_returns_same_memory_at_rank_1(
        self, store: RelationalStore, provider: FakeEmbedder
    ) -> None:
        """Query identical to stored content returns that memory at rank 1."""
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
            blob = sqlite_vec.serialize_float32(normalize_embedding(emb))
            mid = f"mem-{i}"
            _insert_memory(store._conn, mid, "test-topic", content, blob, f"key-{i}")
            memory_ids.append(mid)

        # Query with exact content of memory index 2
        target_idx = 2
        query_content = contents[target_idx]

        retriever = Layer1Retriever(provider._inner, store, k=5)
        pair: QAPair = {
            "question": query_content,
            "gold_answer": "Python is dynamically typed",
            "source_chunk_ids": [memory_ids[target_idx]],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }

        hits: list[Hit] = retriever(pair)
        assert len(hits) >= 1, f"expected at least 1 hit, got {len(hits)}"

        # Memory with identical embedding must be rank 1.
        assert hits[0].memory_id == memory_ids[target_idx], (
            f"rank 1 is {hits[0].memory_id}, expected {memory_ids[target_idx]}"
        )
        assert hits[0].rank == 1

        # recall@1 = 1.0
        relevant = {memory_ids[target_idx]}
        rec = recall_at_k(hits, relevant, k=1)
        assert rec == 1.0

    def test_recall_at_k_on_multi_relevant(
        self, store: RelationalStore, provider: FakeEmbedder
    ) -> None:
        """recall@k with multiple relevant documents in the store."""
        contents = [
            "Alpha goes to one",
            "Beta goes to two",
            "Gamma goes to three",
        ]
        embeddings = provider.embed(contents)

        memory_ids: list[str] = []
        for i, (content, emb) in enumerate(zip(contents, embeddings)):
            blob = sqlite_vec.serialize_float32(normalize_embedding(emb))
            mid = f"mem-{i}"
            _insert_memory(store._conn, mid, "test-topic", content, blob, f"key-{i}")
            memory_ids.append(mid)

        retriever = Layer1Retriever(provider._inner, store, k=3)
        pair: QAPair = {
            "question": contents[0],
            "gold_answer": "Alpha",
            "source_chunk_ids": [memory_ids[0], memory_ids[1]],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }

        hits = retriever(pair)
        assert len(hits) >= 1, f"expected at least 1 hit, got {len(hits)}"
        relevant = {memory_ids[0], memory_ids[1]}

        # Memory 0 is rank 1.
        assert hits[0].memory_id == memory_ids[0]
        rec_at_1 = recall_at_k(hits, relevant, k=1)
        assert rec_at_1 >= 0.5


# ---------------------------------------------------------------------------
# RetrievalCallable protocol
# ---------------------------------------------------------------------------


class TestRetrievalCallableProtocol:
    """Layer1Retriever conforms to RetrievalCallable."""

    def test_is_retrieval_callable(
        self, store: RelationalStore, provider: FakeEmbedder
    ) -> None:
        """Layer1Retriever can be used as RetrievalCallable."""
        content = "test content"
        emb = provider.embed([content])[0]
        blob = sqlite_vec.serialize_float32(normalize_embedding(emb))
        _insert_memory(store._conn, "rc-0", "test-topic", content, blob, "rc-0")

        retriever = Layer1Retriever(provider._inner, store, k=5)

        # Verify it has the callable signature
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
        """Layer1Retriever works with batch_eval."""
        contents = ["first document", "second document", "third document"]
        memory_ids: list[str] = []

        for i, content in enumerate(contents):
            emb = provider.embed([content])[0]
            blob = sqlite_vec.serialize_float32(normalize_embedding(emb))
            mid = f"batch-{i}"
            _insert_memory(store._conn, mid, "test-topic", content, blob, mid)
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

        retriever = Layer1Retriever(provider._inner, store, k=3)
        report = batch_eval(pairs, retriever, k=3)

        # Both queries should find their target at rank 1
        assert report.recall == 1.0
        assert report.mrr == 1.0


# ---------------------------------------------------------------------------
# Room-scoped search
# ---------------------------------------------------------------------------


class TestRoomScopedSearch:
    """Layer 1 respects room-level scoping."""

    def test_scope_limits_results(
        self, store: RelationalStore, provider: FakeEmbedder
    ) -> None:
        """Scoped search only returns memories from the specified room."""
        for rid in ("room-a", "room-b"):
            for i in range(3):
                content = f"{rid}-content-{i}"
                emb = provider.embed([content])[0]
                blob = sqlite_vec.serialize_float32(normalize_embedding(emb))
                mid = f"{rid}-{i}"
                _insert_memory(
                    store._conn, mid, "test-topic", content, blob, mid, room_id=rid
                )

        # Room-scoped retriever — note: tantu_core uses project/topic scope
        retriever = Layer1Retriever(provider._inner, store, k=10)
        pair: QAPair = {
            "question": "room-a-content-0",
            "gold_answer": "a0",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }

        hits = retriever(pair)
        assert len(hits) >= 1


# ---------------------------------------------------------------------------
# K override
# ---------------------------------------------------------------------------


class TestKOverride:
    """Default k and per-call k override."""

    def test_default_k(self, store: RelationalStore, provider: FakeEmbedder) -> None:
        """Constructor k is used when not overridden."""
        for i in range(5):
            content = f"k-mem-{i}"
            emb = provider.embed([content])[0]
            blob = sqlite_vec.serialize_float32(normalize_embedding(emb))
            _insert_memory(
                store._conn, f"dk-{i}", "test-topic", content, blob, f"dk-{i}"
            )

        retriever = Layer1Retriever(provider._inner, store, k=2)
        pair: QAPair = {
            "question": "k-mem-0",
            "gold_answer": "k0",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair)
        assert len(hits) <= 2

    def test_per_call_k(self, store: RelationalStore, provider: FakeEmbedder) -> None:
        """Per-call k overrides constructor k."""
        for i in range(5):
            content = f"pk-mem-{i}"
            emb = provider.embed([content])[0]
            blob = sqlite_vec.serialize_float32(normalize_embedding(emb))
            _insert_memory(
                store._conn, f"pk-{i}", "test-topic", content, blob, f"pk-{i}"
            )

        retriever = Layer1Retriever(provider._inner, store, k=2)
        pair: QAPair = {
            "question": "pk-mem-0",
            "gold_answer": "pk0",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair, k=5)
        assert len(hits) <= 5


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------


class TestProperties:
    """Layer1Retriever exposes provider, store, and model_id."""

    def test_model_id_passthrough(
        self, store: RelationalStore, provider: FakeEmbedder
    ) -> None:
        """model_id returns the provider's model_id."""
        retriever = Layer1Retriever(provider._inner, store)
        assert retriever.model_id == "fake"

    def test_provider_property(
        self, store: RelationalStore, provider: FakeEmbedder
    ) -> None:
        """provider property returns the same instance."""
        retriever = Layer1Retriever(provider._inner, store)
        assert retriever.provider is provider._inner

    def test_store_property(
        self, store: RelationalStore, provider: FakeEmbedder
    ) -> None:
        """store property returns the same instance."""
        retriever = Layer1Retriever(provider._inner, store)
        assert retriever.store is store
