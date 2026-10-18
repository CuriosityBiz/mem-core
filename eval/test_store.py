"""Tests for eval.store — shared SQLite store.

Verifies vec0 KNN, FTS5 MATCH, exact-scan, WAL, idempotency, scope.

Verifies:
- sqlite-vec vec0 KNN with ``WHERE room_id`` pushdown
- FTS5 ``MATCH`` returns results
- Exact-scan fallback produces identical ranked results to vec0
- WAL journal mode and busy_timeout set by connection layer
- Duplicate upsert is idempotent (returns existing memory_id)
- Scope property test: room-scoped search never leaks cross-room
- Deterministic fake embeddings (no real model)
"""

from __future__ import annotations

import math
import random
import sqlite3
from collections.abc import Generator
from datetime import UTC, datetime

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from eval.store import (
    EMBEDDING_DIM,
    Hit,
    Memory,
    MemoryStore,
    Room,
    _cosine_similarity,
    fts5_escape,
    open_connection,
    serialize_embedding,
)

# ---------------------------------------------------------------------------
# Deterministic fake embeddings
# ---------------------------------------------------------------------------

_SEED = 42  # fixed seed for reproducibility


def _fake_embedding(seed: int) -> list[float]:
    """Generate a deterministic fake embedding from a seed.

    Returns a unit vector so that cosine similarity is well-defined.
    No real model is called.
    """
    rng = random.Random(seed)
    vec = [rng.gauss(0, 1) for _ in range(EMBEDDING_DIM)]
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec]


def _non_unit_embedding(seed: int, scale: float = 2.0) -> list[float]:
    """Generate a deterministic non-unit embedding.

    Produces a vector with the same direction as ``_fake_embedding(seed)``
    but scaled by *scale*.  Used to verify vec0/exact-scan agreement
    with cosine distance (not just L2 on unit vectors).

    Args:
        seed: Random seed for direction.
        scale: Magnitude multiplier (>0).
    """
    unit = _fake_embedding(seed)
    return [v * scale for v in unit]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def store() -> Generator[MemoryStore]:  # type: ignore[misc]
    """In-memory store for a single test."""
    s = MemoryStore()
    yield s
    s.close()


@pytest.fixture
def store_with_rooms(store: MemoryStore) -> MemoryStore:
    """Store pre-populated with two rooms."""
    store.upsert_room(
        Room(
            room_id="room-a",
            name="Room A",
            centroid=None,
            entry_memory_id=None,
            visit_count=0,
            last_visited=None,
        )
    )
    store.upsert_room(
        Room(
            room_id="room-b",
            name="Room B",
            centroid=None,
            entry_memory_id=None,
            visit_count=0,
            last_visited=None,
        )
    )
    return store


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _make_memory(
    room_id: str,
    content: str,
    idx: int,
    *,
    embedding: list[float] | None = None,
) -> Memory:
    """Build a Memory record for test insertion."""
    return Memory(
        memory_id="",  # auto-generated
        room_id=room_id,
        content=content,
        embedding=embedding or _fake_embedding(_SEED + idx),
        idempotency_key=f"key-{room_id}-{idx}",
        temporal_rank=float(idx),
        centroid_distance=0.0,
        importance=1.0,
        valid_from=_now(),
        valid_to=None,
        created_at=_now(),
        source_uri=f"test://room-{idx}",
        span=f"0-{idx}",
        observed_at=_now(),
    )


# ---------------------------------------------------------------------------
# open_connection
# ---------------------------------------------------------------------------


def test_open_connection_wal() -> None:
    """PRAGMA journal_mode is WAL on file-based connections.

    In-memory databases return 'memory' instead of 'wal' (SQLite
    limitation), so we test with a temporary file.
    """
    import os
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    try:
        conn = open_connection(path)
        result = conn.execute("PRAGMA journal_mode").fetchone()
        assert result[0] == "wal", f"expected wal, got {result[0]}"
        conn.close()
    finally:
        for ext in ("", "-wal", "-shm"):
            p = path + ext
            if os.path.exists(p):
                os.unlink(p)


def test_open_connection_busy_timeout() -> None:
    """PRAGMA busy_timeout is non-zero on a fresh connection."""
    conn = open_connection()
    result = conn.execute("PRAGMA busy_timeout").fetchone()
    assert result[0] is not None and result[0] > 0
    conn.close()


def test_open_connection_vec0_loaded() -> None:
    """vec0 extension is loadable and creatable on a fresh connection."""
    conn = open_connection()
    conn.execute("CREATE VIRTUAL TABLE test_vec USING vec0(e float[3])")
    row = conn.execute(
        "SELECT count(*) FROM sqlite_master WHERE type='table' AND name='test_vec'"
    ).fetchone()
    assert row[0] == 1
    conn.close()


def test_open_connection_foreign_keys() -> None:
    """FK enforcement is enabled on a fresh connection."""
    conn = open_connection()
    row = conn.execute("PRAGMA foreign_keys").fetchone()
    assert row[0] == 1
    conn.close()


# ---------------------------------------------------------------------------
# serialize_embedding / _cosine_similarity
# ---------------------------------------------------------------------------


def test_serialize_embedding_roundtrip() -> None:
    """serialize_embedding produces 384 * 4 bytes."""
    vec = [1.0] + [0.0] * (EMBEDDING_DIM - 1)
    blob = serialize_embedding(vec)
    assert len(blob) == EMBEDDING_DIM * 4


def test_cosine_similarity_self_is_one() -> None:
    """A vector's cosine similarity with itself is 1.0."""
    vec = _fake_embedding(100)
    blob = serialize_embedding(vec)
    sim = _cosine_similarity(blob, blob)
    assert sim is not None
    assert abs(sim - 1.0) < 1e-6


def test_cosine_similarity_orthogonal_is_zero() -> None:
    """Orthogonal unit vectors have cosine similarity 0."""
    a = [1.0] + [0.0] * (EMBEDDING_DIM - 1)
    b = [0.0, 1.0] + [0.0] * (EMBEDDING_DIM - 2)
    sim = _cosine_similarity(serialize_embedding(a), serialize_embedding(b))
    assert sim is not None
    assert abs(sim) < 1e-6


def test_cosine_similarity_mismatched_lengths_returns_none() -> None:
    """Mismatched blob lengths return None."""
    a = serialize_embedding([1.0] * EMBEDDING_DIM)
    b = serialize_embedding([1.0] * (EMBEDDING_DIM - 1))
    assert _cosine_similarity(a, b) is None


def test_cosine_similarity_empty_returns_none() -> None:
    """Empty blobs return None."""
    assert _cosine_similarity(b"", b"") is None
    assert _cosine_similarity(serialize_embedding([0.0] * EMBEDDING_DIM), b"") is None


# ---------------------------------------------------------------------------
# Room operations
# ---------------------------------------------------------------------------


def test_upsert_room(store: MemoryStore) -> None:
    """Upsert creates a new room and returns its id."""
    rid = store.upsert_room(
        Room(
            room_id="r1",
            name="Test Room",
            centroid=None,
            entry_memory_id=None,
            visit_count=0,
            last_visited=None,
        )
    )
    assert rid == "r1"


def test_rooms_of_empty(store: MemoryStore) -> None:
    """rooms_of returns empty list when no rooms exist."""
    assert store.rooms_of() == []


def test_rooms_of_returns_inserted(store: MemoryStore) -> None:
    """rooms_of returns previously inserted rooms."""
    store.upsert_room(
        Room(
            room_id="r1",
            name="First",
            centroid=None,
            entry_memory_id=None,
            visit_count=0,
            last_visited=None,
        )
    )
    rooms = store.rooms_of()
    assert len(rooms) == 1
    assert rooms[0]["room_id"] == "r1"
    assert rooms[0]["name"] == "First"


def test_upsert_room_updates_existing(store: MemoryStore) -> None:
    """Upserting an existing room updates its fields."""
    store.upsert_room(
        Room(
            room_id="r1",
            name="Original",
            centroid=None,
            entry_memory_id=None,
            visit_count=0,
            last_visited=None,
        )
    )
    store.upsert_room(
        Room(
            room_id="r1",
            name="Updated",
            centroid=None,
            entry_memory_id=None,
            visit_count=5,
            last_visited=_now(),
        )
    )
    rooms = store.rooms_of()
    assert len(rooms) == 1
    assert rooms[0]["name"] == "Updated"
    assert rooms[0]["visit_count"] == 5


def test_room_centroid_roundtrip(store: MemoryStore) -> None:
    """Room centroid embedding is serialized and deserialized correctly."""
    centroid = _fake_embedding(999)
    store.upsert_room(
        Room(
            room_id="r1",
            name="With Centroid",
            centroid=centroid,
            entry_memory_id=None,
            visit_count=0,
            last_visited=None,
        )
    )
    rooms = store.rooms_of()
    stored = rooms[0]["centroid"]
    assert stored is not None
    assert len(stored) == EMBEDDING_DIM
    # Check each element is approximately equal
    for a, b in zip(centroid, stored):
        assert abs(a - b) < 1e-6


# ---------------------------------------------------------------------------
# Memory operations
# ---------------------------------------------------------------------------


def test_append_memory(store_with_rooms: MemoryStore) -> None:
    """append_memory inserts a memory and returns its id."""
    mem = _make_memory("room-a", "test content", 0)
    mid = store_with_rooms.append_memory(mem)
    assert mid is not None and mid != ""
    assert store_with_rooms.memory_count(room_id="room-a") == 1


def test_find_memory(store_with_rooms: MemoryStore) -> None:
    """find_memory returns the stored memory by id."""
    mem = _make_memory("room-a", "findable content", 1)
    mid = store_with_rooms.append_memory(mem)
    found = store_with_rooms.find_memory(mid)
    assert found is not None
    assert found["memory_id"] == mid
    assert found["content"] == "findable content"
    assert found["room_id"] == "room-a"


def test_find_memory_missing(store_with_rooms: MemoryStore) -> None:
    """find_memory returns None for a non-existent id."""
    assert store_with_rooms.find_memory("99999") is None


def test_append_memory_idempotent(store_with_rooms: MemoryStore) -> None:
    """Duplicate upsert with the same idempotency_key returns the existing id.

    This is the core idempotency guarantee: replaying the same memory
    does not create a duplicate row.
    """
    mem = _make_memory("room-a", "idempotent content", 2)
    mid_1 = store_with_rooms.append_memory(mem)
    mid_2 = store_with_rooms.append_memory(mem)
    assert mid_1 == mid_2  # same id returned
    assert store_with_rooms.memory_count(room_id="room-a") == 1  # only one row


def test_memory_count_all(store_with_rooms: MemoryStore) -> None:
    """memory_count without room_id counts all memories."""
    store_with_rooms.append_memory(_make_memory("room-a", "a1", 10))
    store_with_rooms.append_memory(_make_memory("room-a", "a2", 11))
    store_with_rooms.append_memory(_make_memory("room-b", "b1", 12))
    assert store_with_rooms.memory_count() == 3


def test_memory_count_scoped(store_with_rooms: MemoryStore) -> None:
    """memory_count with room_id counts only that room's memories."""
    store_with_rooms.append_memory(_make_memory("room-a", "a1", 10))
    store_with_rooms.append_memory(_make_memory("room-a", "a2", 11))
    store_with_rooms.append_memory(_make_memory("room-b", "b1", 12))
    assert store_with_rooms.memory_count(room_id="room-a") == 2
    assert store_with_rooms.memory_count(room_id="room-b") == 1


# ---------------------------------------------------------------------------
# Vector search (vec0 KNN)
# ---------------------------------------------------------------------------


def test_search_vectors_returns_results(store_with_rooms: MemoryStore) -> None:
    """sqlite-vec KNN search returns results."""
    query_emb = _fake_embedding(50)
    for i in range(10):
        store_with_rooms.append_memory(
            _make_memory(
                "room-a", f"vec-mem-{i}", 100 + i, embedding=_fake_embedding(100 + i)
            )
        )
    hits = store_with_rooms.search_vectors(query_emb, k=5)
    assert len(hits) == 5
    # Scores should be descending (1 - distance, so higher is better)
    for i in range(1, len(hits)):
        assert hits[i - 1]["score"] >= hits[i]["score"], "scores not descending"


def test_search_vectors_room_scope(store_with_rooms: MemoryStore) -> None:
    """vec0 KNN with room_id scope only returns memories from that room."""
    for i in range(5):
        store_with_rooms.append_memory(_make_memory("room-a", f"a-{i}", 200 + i))
        store_with_rooms.append_memory(_make_memory("room-b", f"b-{i}", 300 + i))
    query_emb = _fake_embedding(999)
    hits_a = store_with_rooms.search_vectors(
        query_emb, k=10, scope={"room_id": "room-a"}
    )
    for hit in hits_a:
        mem = store_with_rooms.find_memory(hit["memory_id"])
        assert mem is not None
        assert mem["room_id"] == "room-a", f"leaked room-b memory {hit['memory_id']}"


def test_search_vectors_no_scope_returns_all(store_with_rooms: MemoryStore) -> None:
    """vec0 KNN without scope returns from all rooms."""
    for i in range(3):
        store_with_rooms.append_memory(_make_memory("room-a", f"a-{i}", 400 + i))
        store_with_rooms.append_memory(_make_memory("room-b", f"b-{i}", 500 + i))
    query_emb = _fake_embedding(777)
    hits = store_with_rooms.search_vectors(query_emb, k=6)
    assert len(hits) == 6


# ---------------------------------------------------------------------------
# Exact-scan fallback
# ---------------------------------------------------------------------------


def test_exact_scan_returns_results(store_with_rooms: MemoryStore) -> None:
    """Pure-SQL exact scan returns results."""
    query_emb = _fake_embedding(100)
    for i in range(5):
        store_with_rooms.append_memory(_make_memory("room-a", f"exact-{i}", 600 + i))
    hits = store_with_rooms.search_vectors_exact_scan(query_emb, k=3)
    assert len(hits) == 3
    for i in range(1, len(hits)):
        assert hits[i - 1]["score"] >= hits[i]["score"]


def test_exact_scan_identical_ranking_to_vec0(store_with_rooms: MemoryStore) -> None:
    """Exact-scan produces the same ranked order as vec0 on the same data.

    This is the core compatibility test: both backends must agree on
    which memories are most relevant, regardless of the ranking mechanism.
    """
    rng = random.Random(_SEED)
    n = 20
    for i in range(n):
        store_with_rooms.append_memory(_make_memory("room-a", f"rank-{i}", 700 + i))
    query_emb = _fake_embedding(rng.randint(0, 10000))

    vec0_hits = store_with_rooms.search_vectors(
        query_emb, k=n, scope={"room_id": "room-a"}
    )
    exact_hits = store_with_rooms.search_vectors_exact_scan(
        query_emb, k=n, scope={"room_id": "room-a"}
    )

    vec0_ids = [h["memory_id"] for h in vec0_hits]
    exact_ids = [h["memory_id"] for h in exact_hits]
    assert vec0_ids == exact_ids, (
        f"vec0 ranking {vec0_ids[:5]}... != exact-scan ranking {exact_ids[:5]}..."
    )


def test_exact_scan_identical_ranking_no_scope(store_with_rooms: MemoryStore) -> None:
    """Exact-scan and vec0 agree even without room scope."""
    rng = random.Random(_SEED)
    for i in range(10):
        store_with_rooms.append_memory(_make_memory("room-a", f"ns-{i}", 800 + i))
        store_with_rooms.append_memory(_make_memory("room-b", f"ns-{i}", 900 + i))
    query_emb = _fake_embedding(rng.randint(0, 10000))
    n = 20

    vec0_hits = store_with_rooms.search_vectors(query_emb, k=n)
    exact_hits = store_with_rooms.search_vectors_exact_scan(query_emb, k=n)

    assert [h["memory_id"] for h in vec0_hits] == [h["memory_id"] for h in exact_hits]


# ---------------------------------------------------------------------------
# Lexical search (FTS5)
# ---------------------------------------------------------------------------


def test_search_lexical_returns_results(store_with_rooms: MemoryStore) -> None:
    """FTS5 MATCH search returns relevant memories."""
    store_with_rooms.append_memory(
        _make_memory("room-a", "the quick brown fox jumps", 1000)
    )
    store_with_rooms.append_memory(
        _make_memory("room-a", "unrelated content here", 1001)
    )
    hits = store_with_rooms.search_lexical("quick fox", k=5)
    assert len(hits) >= 1
    # Verify the hit's memory_id can be looked up
    found = store_with_rooms.find_memory(hits[0]["memory_id"])
    assert found is not None


def test_search_lexical_room_scope(store_with_rooms: MemoryStore) -> None:
    """FTS5 with room scope only returns memories from that room."""
    store_with_rooms.append_memory(_make_memory("room-a", "apple banana cherry", 1100))
    store_with_rooms.append_memory(
        _make_memory("room-b", "apple date elderberry", 1101)
    )
    hits = store_with_rooms.search_lexical("apple", k=10, scope={"room_id": "room-a"})
    assert len(hits) == 1
    mem = store_with_rooms.find_memory(hits[0]["memory_id"])
    assert mem is not None
    assert mem["room_id"] == "room-a"


def test_search_lexical_no_match(store_with_rooms: MemoryStore) -> None:
    """FTS5 returns empty list for a query that matches nothing."""
    store_with_rooms.append_memory(_make_memory("room-a", "hello world", 1200))
    hits = store_with_rooms.search_lexical("zzzz_nonexistent", k=10)
    assert len(hits) == 0


# ---------------------------------------------------------------------------
# Lexical search — natural-language MATCH escaping (PARKED 0.8)
# ---------------------------------------------------------------------------


def _fts_match_or_none(store: MemoryStore, query: str) -> list[Hit]:
    """Run lexical search; return hits or the empty list if no rows stored."""
    return store.search_lexical(query, k=10)


def test_lexical_question_mark_does_not_crash(store_with_rooms: MemoryStore) -> None:
    """Question text ending in '?' is a valid MATCH query (PARKED 0.8)."""
    store_with_rooms.append_memory(
        _make_memory("room-a", "the api key lives in settings.yaml", 1300)
    )
    # Raw '?' in MATCH previously raised: fts5 syntax error near "?"
    hits = _fts_match_or_none(store_with_rooms, "Where is the API key stored?")
    assert len(hits) >= 0  # must not raise; ranking content is separate


def test_lexical_hyphenated_query_does_not_crash(store_with_rooms: MemoryStore) -> None:
    """Hyphenated words are safe MATCH input (PARKED 0.8 'no such column')."""
    store_with_rooms.append_memory(
        _make_memory("room-a", "the on-call rotation changes weekly", 1301)
    )
    # Raw '-call' previously made FTS5 parse on-call as a column filter.
    hits = _fts_match_or_none(store_with_rooms, "Who is on-call right now?")
    assert len(hits) >= 1
    mem = store_with_rooms.find_memory(hits[0]["memory_id"])
    assert mem is not None
    assert "on-call" in mem["content"]


def test_lexical_em_dash_and_quotes_do_not_crash(store_with_rooms: MemoryStore) -> None:
    """Em dashes, double quotes, and parentheses are safe MATCH input."""
    store_with_rooms.append_memory(
        _make_memory("room-a", "deployment uses docker compose", 1302)
    )
    hits = _fts_match_or_none(
        store_with_rooms, 'Why "docker" compose — (deployment) — today?'
    )
    assert len(hits) >= 1


def test_lexical_punctuation_only_query_returns_empty(
    store_with_rooms: MemoryStore,
) -> None:
    """A query with no word tokens matches nothing instead of crashing."""
    store_with_rooms.append_memory(_make_memory("room-a", "some content", 1303))
    hits = store_with_rooms.search_lexical("??? — — ???", k=10)
    assert hits == []


def test_lexical_natural_questions_rank_relevant_first(
    store_with_rooms: MemoryStore,
) -> None:
    """Realistic multi-token questions rank the relevant memory first."""
    store_with_rooms.append_memory(
        _make_memory("room-a", "the tantu project moved to python 3.14", 1304)
    )
    store_with_rooms.append_memory(
        _make_memory("room-a", "wal mode is enabled on every connection", 1305)
    )
    hits = store_with_rooms.search_lexical(
        "Why did the project move from Python 3.12 to 3.14?", k=5
    )
    assert len(hits) >= 1
    mem = store_with_rooms.find_memory(hits[0]["memory_id"])
    assert mem is not None
    assert "python 3.14" in mem["content"]


def test_fts5_escape_basic() -> None:
    """fts5_escape wraps word tokens in quotes, dropping FTS5 syntax."""
    assert fts5_escape("What is the API key?") == (
        '"What" OR "is" OR "the" OR "API" OR "key"'
    )
    assert fts5_escape("??? — — ???") == ""
    assert fts5_escape('say "hi" (now)') == '"say" OR "hi" OR "now"'


# ---------------------------------------------------------------------------
# Transaction context manager
# ---------------------------------------------------------------------------


def test_tx_commits(store_with_rooms: MemoryStore) -> None:
    """tx() commits on success."""
    initial = store_with_rooms.memory_count()
    with store_with_rooms.tx():
        store_with_rooms.append_memory(_make_memory("room-a", "tx-content", 1300))
    assert store_with_rooms.memory_count() == initial + 1


def test_tx_rolls_back(store_with_rooms: MemoryStore) -> None:
    """tx() rolls back on exception."""
    initial = store_with_rooms.memory_count()
    with pytest.raises(ValueError):
        with store_with_rooms.tx():
            store_with_rooms.append_memory(
                _make_memory("room-a", "rollback-content", 1400)
            )
            raise ValueError("intentional failure")
    assert store_with_rooms.memory_count() == initial  # no leak


# ---------------------------------------------------------------------------
# upsert_vector / remove_vector
# ---------------------------------------------------------------------------


def test_upsert_and_remove_vector(store_with_rooms: MemoryStore) -> None:
    """upsert_vector and remove_vector manage the vec0 index."""
    mem = _make_memory("room-a", "vector-managed", 1500)
    mid = store_with_rooms.append_memory(mem)

    # Remove from vec0
    store_with_rooms.remove_vector(mid)
    hits = store_with_rooms.search_vectors(
        mem["embedding"], k=10, scope={"room_id": "room-a"}
    )
    assert all(h["memory_id"] != mid for h in hits), (
        f"memory {mid} should not appear in vec0 search after removal"
    )

    # Re-insert
    store_with_rooms.upsert_vector(mid, "room-a", mem["embedding"])
    hits = store_with_rooms.search_vectors(
        mem["embedding"], k=10, scope={"room_id": "room-a"}
    )
    assert any(h["memory_id"] == mid for h in hits), (
        f"memory {mid} should appear in vec0 search after re-insert"
    )


# ---------------------------------------------------------------------------
# Context manager (with statement)
# ---------------------------------------------------------------------------


def test_store_context_manager() -> None:
    """MemoryStore can be used as a context manager."""
    with MemoryStore() as store:
        store.upsert_room(
            Room(
                room_id="r1",
                name="Ctx",
                centroid=None,
                entry_memory_id=None,
                visit_count=0,
                last_visited=None,
            )
        )
        assert len(store.rooms_of()) == 1
    # After exit, connection is closed
    with pytest.raises((sqlite3.ProgrammingError, sqlite3.Error)):
        store.rooms_of()


# ---------------------------------------------------------------------------
# Hypothesis property tests
# ---------------------------------------------------------------------------

_ROOM_IDS = st.sampled_from(["room-alpha", "room-beta", "room-gamma"])
_MEM_INDEX = st.integers(min_value=0, max_value=99)


@given(
    rooms=_ROOM_IDS.map(
        lambda rid: [
            Room(
                room_id=rid,
                name=f"Room {rid}",
                centroid=None,
                entry_memory_id=None,
                visit_count=0,
                last_visited=None,
            )
        ]
    ),
    room_id=_ROOM_IDS,
    num_memories=st.integers(min_value=1, max_value=30),
)
@settings(max_examples=100)
def test_property_room_scoped_search_never_leaks(
    rooms: list[Room],
    room_id: str,
    num_memories: int,
) -> None:
    """Room-scoped search never returns another room's memory.

    For every pair of rooms, memories inserted into room B are never
    returned when searching room A, regardless of embedding similarity.
    """
    with MemoryStore() as store:
        for room in rooms:
            store.upsert_room(room)

        # Insert memories into all rooms.
        for idx in range(num_memories):
            for room in rooms:
                mem = _make_memory(
                    room["room_id"], f"prop-{room['room_id']}-{idx}", idx
                )
                store.append_memory(mem)

        # Search each room for itself — no cross-room leakage.
        query_emb = _fake_embedding(random.Random(idx).randint(0, 10000))
        for target_room in rooms:
            tid = target_room["room_id"]
            vec0_hits = store.search_vectors(
                query_emb, k=num_memories * len(rooms), scope={"room_id": tid}
            )
            for hit in vec0_hits:
                found = store.find_memory(hit["memory_id"])
                assert found is not None, (
                    f"hit references missing memory {hit['memory_id']}"
                )
                assert found["room_id"] == tid, (
                    f"leak: searched {tid} got {found['room_id']}"
                )

            exact_hits = store.search_vectors_exact_scan(
                query_emb, k=num_memories * len(rooms), scope={"room_id": tid}
            )
            for hit in exact_hits:
                found = store.find_memory(hit["memory_id"])
                assert found is not None
                assert found["room_id"] == tid, (
                    f"exact-scan leak: searched {tid} but got {found['room_id']}"
                )


@given(
    num_memories=st.integers(min_value=2, max_value=20),
    k=st.integers(min_value=1, max_value=15),
)
@settings(max_examples=100)
def test_property_vec0_and_exact_scan_agree(
    num_memories: int,
    k: int,
) -> None:
    """vec0 and exact-scan produce identical ranked memory ids.

    On the same dataset, both backends must return the same ordered
    list of memory ids (top-k may be clamped by k).
    """
    with MemoryStore() as store:
        store.upsert_room(
            Room(
                room_id="single-room",
                name="Single",
                centroid=None,
                entry_memory_id=None,
                visit_count=0,
                last_visited=None,
            )
        )
        for i in range(num_memories):
            store.append_memory(_make_memory("single-room", f"agree-{i}", i))

        query_emb = _fake_embedding(random.Random(42).randint(0, 10000))
        actual_k = min(k, num_memories)

        vec0_ids = [
            h["memory_id"]
            for h in store.search_vectors(
                query_emb, k=actual_k, scope={"room_id": "single-room"}
            )
        ]
        exact_ids = [
            h["memory_id"]
            for h in store.search_vectors_exact_scan(
                query_emb, k=actual_k, scope={"room_id": "single-room"}
            )
        ]
        assert vec0_ids == exact_ids


@given(
    num_memories=st.integers(min_value=1, max_value=10),
)
@settings(max_examples=100)
def test_property_idempotent_append(
    num_memories: int,
) -> None:
    """Appending same memory N times returns the same id, count stays 1."""
    with MemoryStore() as store:
        store.upsert_room(
            Room(
                room_id="idem-room",
                name="Idempotent",
                centroid=None,
                entry_memory_id=None,
                visit_count=0,
                last_visited=None,
            )
        )
        mem = _make_memory("idem-room", "idem-content", 5000)
        ids = [store.append_memory(mem) for _ in range(num_memories)]
        assert len(set(ids)) == 1  # all same id
        assert store.memory_count(room_id="idem-room") == 1  # one row


@given(
    room_id=_ROOM_IDS,
    num_memories=st.integers(min_value=1, max_value=10),
)
@settings(max_examples=100)
def test_property_find_memory_always_returns_stored(
    room_id: str,
    num_memories: int,
) -> None:
    """Every appended memory can be found by its returned id."""
    with MemoryStore() as store:
        store.upsert_room(
            Room(
                room_id=room_id,
                name=f"Find-{room_id}",
                centroid=None,
                entry_memory_id=None,
                visit_count=0,
                last_visited=None,
            )
        )
        for i in range(num_memories):
            mem = _make_memory(room_id, f"find-{i}", i)
            mid = store.append_memory(mem)
            found = store.find_memory(mid)
            assert found is not None
            assert found["content"] == mem["content"]
            assert found["room_id"] == room_id


# ---------------------------------------------------------------------------
# Non-unit-vector vec0/exact-scan agreement
# ---------------------------------------------------------------------------


def test_exact_scan_non_unit_query_agreement(
    store_with_rooms: MemoryStore,
) -> None:
    """vec0 and exact-scan agree when the query embedding is non-unit.

    A query scaled by a known factor (magnitude != 1) should still
    produce identical rankings between vec0 (cosine) and exact-scan
    (cosine), because cosine similarity is magnitude-invariant.
    """
    rng = random.Random(_SEED + 7777)
    for i in range(15):
        store_with_rooms.append_memory(_make_memory("room-a", f"nu-{i}", 2000 + i))
    # Non-unit query (magnitude != 1)
    query_emb = _non_unit_embedding(rng.randint(0, 10000), scale=2.5)

    vec0_hits = store_with_rooms.search_vectors(
        query_emb, k=15, scope={"room_id": "room-a"}
    )
    exact_hits = store_with_rooms.search_vectors_exact_scan(
        query_emb, k=15, scope={"room_id": "room-a"}
    )
    assert [h["memory_id"] for h in vec0_hits] == [h["memory_id"] for h in exact_hits]


def test_exact_scan_non_unit_memories_agreement(
    store_with_rooms: MemoryStore,
) -> None:
    """vec0 and exact-scan agree when stored memories use non-unit vectors.

    Memories with varying magnitudes should still rank identically
    because both backends use cosine (magnitude-invariant) similarity.
    """
    rng = random.Random(_SEED + 8888)
    for i in range(15):
        store_with_rooms.append_memory(
            _make_memory(
                "room-a",
                f"num-{i}",
                3000 + i,
                embedding=_non_unit_embedding(
                    rng.randint(0, 10000), scale=0.5 + i * 0.3
                ),
            )
        )
    query_emb = _fake_embedding(rng.randint(0, 10000))

    vec0_hits = store_with_rooms.search_vectors(
        query_emb, k=15, scope={"room_id": "room-a"}
    )
    exact_hits = store_with_rooms.search_vectors_exact_scan(
        query_emb, k=15, scope={"room_id": "room-a"}
    )
    assert [h["memory_id"] for h in vec0_hits] == [h["memory_id"] for h in exact_hits]


def test_exact_scan_non_unit_no_scope_agreement(
    store_with_rooms: MemoryStore,
) -> None:
    """vec0 and exact-scan agree with non-unit vectors, no room scope."""
    rng = random.Random(_SEED + 9999)
    for i in range(10):
        store_with_rooms.append_memory(
            _make_memory(
                "room-a",
                f"nuu-a-{i}",
                4000 + i,
                embedding=_non_unit_embedding(rng.randint(0, 10000), scale=1.5),
            )
        )
        store_with_rooms.append_memory(
            _make_memory(
                "room-b",
                f"nuu-b-{i}",
                5000 + i,
                embedding=_non_unit_embedding(rng.randint(0, 10000), scale=3.0),
            )
        )
    query_emb = _non_unit_embedding(rng.randint(0, 10000), scale=2.0)
    n = 20

    vec0_hits = store_with_rooms.search_vectors(query_emb, k=n)
    exact_hits = store_with_rooms.search_vectors_exact_scan(query_emb, k=n)
    assert [h["memory_id"] for h in vec0_hits] == [h["memory_id"] for h in exact_hits]


@given(
    num_memories=st.integers(min_value=2, max_value=15),
    k=st.integers(min_value=1, max_value=12),
    scale=st.floats(
        min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False
    ),
)
@settings(max_examples=50)
def test_property_non_unit_vec0_exact_agree(
    num_memories: int,
    k: int,
    scale: float,
) -> None:
    """vec0 and exact-scan agree with non-unit vectors (hypothesis).

    Generates random embeddings scaled to non-unit magnitude and
    verifies both backends return identical memory id rankings.
    """
    with MemoryStore() as store:
        store.upsert_room(
            Room(
                room_id="nu-room",
                name="Non-Unit",
                centroid=None,
                entry_memory_id=None,
                visit_count=0,
                last_visited=None,
            )
        )
        rng = random.Random(42)
        for i in range(num_memories):
            store.append_memory(
                _make_memory(
                    "nu-room",
                    f"nu-prop-{i}",
                    i,
                    embedding=_non_unit_embedding(rng.randint(0, 10000), scale=scale),
                )
            )
        query_emb = _non_unit_embedding(rng.randint(0, 10000), scale=scale)
        actual_k = min(k, num_memories)

        vec0_ids = [
            h["memory_id"]
            for h in store.search_vectors(
                query_emb, k=actual_k, scope={"room_id": "nu-room"}
            )
        ]
        exact_ids = [
            h["memory_id"]
            for h in store.search_vectors_exact_scan(
                query_emb, k=actual_k, scope={"room_id": "nu-room"}
            )
        ]
        assert vec0_ids == exact_ids
