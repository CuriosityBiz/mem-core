"""Tests for eval.spatial_store — the production store wired by run_eval.

run_eval constructs ``eval.spatial_store.MemoryStore`` for every real
baseline run, so this file exercises exactly that store (not the
tantu_core RelationalStore/FTS5Index adapters). Focus: the FTS5 lexical
path, whose ``MATCH`` input must be escaped — raw natural-language
questions previously raised ``fts5: syntax error`` and crashed real-model
layer2/layer3 runs.

Verifies:
- FTS5 ``MATCH`` returns results and respects room scoping
- Raw punctuation in queries (``?``, hyphens, commas, apostrophes, em
  dashes, quotes, parentheses) never crashes the store
- Punctuation-only queries return an empty list instead of crashing
- BM25 relevance ordering (more matching terms ranks first)
- fts5_escape helper output (imported from tantu_core)
- Layer 2 hybrid retrieval recall through the production store
- Deterministic fake embeddings (no real model)
"""

from __future__ import annotations

import math
import random
from collections.abc import Generator
from datetime import UTC, datetime

import pytest
from eval.fake_embedder import FakeEmbedder
from eval.layer2 import Layer2Retriever
from eval.metrics import recall_at_k
from eval.qa_pairs import QAPair
from eval.spatial_store import Memory, MemoryStore, Room

from tantu_core.lexical.fts5_index import fts5_escape

# ---------------------------------------------------------------------------
# Deterministic fake embeddings
# ---------------------------------------------------------------------------

_DIM = 8
"""Embedding dimension for the test store (small — no real model)."""

_SEED = 42
"""Fixed seed for reproducible fake embeddings."""


def _fake_embedding(seed: int) -> list[float]:
    """Generate a deterministic unit embedding from a seed.

    No real model is called; the same seed always yields the same
    vector, so vec0/exact-scan/lexical fixtures are reproducible.
    """
    rng = random.Random(seed)
    vec = [rng.gauss(0, 1) for _ in range(_DIM)]
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def store() -> Generator[MemoryStore]:
    """In-memory production store for a single test."""
    s = MemoryStore(dim=_DIM)
    yield s
    s.close()


@pytest.fixture
def store_with_rooms(store: MemoryStore) -> MemoryStore:
    """Store pre-populated with two rooms."""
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
    return store


def _now() -> str:
    """Fresh UTC timestamp for memory records."""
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
        memory_id=f"mem-{room_id}-{idx}",
        room_id=room_id,
        content=content,
        embedding=embedding or _fake_embedding(_SEED + idx),
        idempotency_key=f"key-{room_id}-{idx}",
        temporal_rank=float(idx),
        centroid_distance=0.0,
        importance=1.0,
        event_from=_now(),
        event_to=None,
        created_at=_now(),
        source_uri=f"test://{room_id}-{idx}",
        span=f"0-{idx}",
        observed_at=_now(),
    )


# ---------------------------------------------------------------------------
# Lexical search — basic behaviour
# ---------------------------------------------------------------------------


def test_search_lexical_returns_results(store_with_rooms: MemoryStore) -> None:
    """FTS5 MATCH search returns relevant memories."""
    store_with_rooms.append_memory(
        _make_memory("room-a", "the quick brown fox jumps", 0)
    )
    store_with_rooms.append_memory(_make_memory("room-a", "unrelated content here", 1))
    hits = store_with_rooms.search_lexical("quick fox", k=5)
    assert len(hits) >= 1
    found = store_with_rooms.find_memory(hits[0].memory_id)
    assert found is not None


def test_search_lexical_room_scope(store_with_rooms: MemoryStore) -> None:
    """FTS5 with room scope only returns memories from that room."""
    store_with_rooms.append_memory(_make_memory("room-a", "apple banana cherry", 0))
    store_with_rooms.append_memory(_make_memory("room-b", "apple date elderberry", 1))
    hits = store_with_rooms.search_lexical("apple", k=10, scope={"room_id": "room-a"})
    assert len(hits) == 1
    mem = store_with_rooms.find_memory(hits[0].memory_id)
    assert mem is not None
    assert mem.room_id == "room-a"


def test_search_lexical_no_match(store_with_rooms: MemoryStore) -> None:
    """FTS5 returns an empty list for a query that matches nothing."""
    store_with_rooms.append_memory(_make_memory("room-a", "hello world", 0))
    hits = store_with_rooms.search_lexical("zzzz_nonexistent", k=10)
    assert len(hits) == 0


def test_lexical_ranks_by_bm25_relevance(store_with_rooms: MemoryStore) -> None:
    """More matching terms rank higher (BM25 relevance, not rowid order)."""
    store_with_rooms.append_memory(_make_memory("room-a", "alpha beta", 0))
    store_with_rooms.append_memory(_make_memory("room-a", "alpha alpha alpha gamma", 1))
    store_with_rooms.append_memory(_make_memory("room-a", "alpha delta", 2))
    hits = store_with_rooms.search_lexical("alpha gamma", k=10)
    assert [h.memory_id for h in hits] == [
        "mem-room-a-1",
        "mem-room-a-0",
        "mem-room-a-2",
    ]
    assert hits[0].score > hits[1].score


# ---------------------------------------------------------------------------
# Lexical search — natural-language MATCH escaping (crash regression)
#
# Raw '?' / ',' / '-' / quotes previously raised:
#   sqlite3.OperationalError: fts5: syntax error near "?"
# on the production store (run_eval layer2/layer3 real-model runs).
# ---------------------------------------------------------------------------


def test_lexical_question_mark_does_not_crash(store_with_rooms: MemoryStore) -> None:
    """Question text ending in '?' is a valid MATCH query."""
    store_with_rooms.append_memory(
        _make_memory("room-a", "the api key lives in settings.yaml", 0)
    )
    # Raw '?' in MATCH previously raised: fts5 syntax error near "?"
    hits = store_with_rooms.search_lexical("Where is the API key stored?", k=10)
    assert len(hits) >= 1
    mem = store_with_rooms.find_memory(hits[0].memory_id)
    assert mem is not None
    assert "settings.yaml" in mem.content


def test_lexical_comma_query_does_not_crash(store_with_rooms: MemoryStore) -> None:
    """Comma-containing questions are safe MATCH input.

    The real-model layer2 crash signature was ``fts5: syntax error
    near ","`` — real qa_pairs questions contain commas.
    """
    store_with_rooms.append_memory(
        _make_memory("room-a", "deployment uses docker compose files", 0)
    )
    hits = store_with_rooms.search_lexical(
        "Which files, exactly, does deployment use?", k=10
    )
    assert len(hits) >= 1
    mem = store_with_rooms.find_memory(hits[0].memory_id)
    assert mem is not None
    assert "docker compose" in mem.content


def test_lexical_hyphenated_query_does_not_crash(store_with_rooms: MemoryStore) -> None:
    """Hyphenated words are safe MATCH input (no column-filter parsing)."""
    store_with_rooms.append_memory(
        _make_memory("room-a", "the on-call rotation changes weekly", 0)
    )
    # Raw '-call' previously made FTS5 parse on-call as a column filter.
    hits = store_with_rooms.search_lexical("Who is on-call right now?", k=10)
    assert len(hits) >= 1
    mem = store_with_rooms.find_memory(hits[0].memory_id)
    assert mem is not None
    assert "on-call" in mem.content


def test_lexical_apostrophe_query_does_not_crash(store_with_rooms: MemoryStore) -> None:
    """Apostrophes in questions are safe MATCH input."""
    store_with_rooms.append_memory(
        _make_memory("room-a", "the projects deadline moved to friday", 0)
    )
    # Raw apostrophe would terminate the FTS5 quoted string early.
    hits = store_with_rooms.search_lexical(
        "Where is the project's deadline documented?", k=10
    )
    assert len(hits) >= 1
    mem = store_with_rooms.find_memory(hits[0].memory_id)
    assert mem is not None
    assert "deadline" in mem.content


def test_lexical_em_dash_and_quotes_do_not_crash(store_with_rooms: MemoryStore) -> None:
    """Em dashes, double quotes, and parentheses are safe MATCH input."""
    store_with_rooms.append_memory(
        _make_memory("room-a", "deployment uses docker compose", 0)
    )
    hits = store_with_rooms.search_lexical(
        'Why "docker" compose — (deployment) — today?', k=10
    )
    assert len(hits) >= 1


def test_lexical_punctuation_only_query_returns_empty(
    store_with_rooms: MemoryStore,
) -> None:
    """A query with no word tokens matches nothing instead of crashing."""
    store_with_rooms.append_memory(_make_memory("room-a", "some content", 0))
    hits = store_with_rooms.search_lexical("??? — — ???", k=10)
    assert hits == []


def test_lexical_natural_questions_rank_relevant_first(
    store_with_rooms: MemoryStore,
) -> None:
    """Realistic multi-token questions rank the relevant memory first."""
    store_with_rooms.append_memory(
        _make_memory("room-a", "the tantu project moved to python 3.14", 0)
    )
    store_with_rooms.append_memory(
        _make_memory("room-a", "wal mode is enabled on every connection", 1)
    )
    hits = store_with_rooms.search_lexical(
        "Why did the project move from Python 3.12 to 3.14?", k=5
    )
    assert len(hits) >= 1
    mem = store_with_rooms.find_memory(hits[0].memory_id)
    assert mem is not None
    assert "python 3.14" in mem.content


# ---------------------------------------------------------------------------
# fts5_escape helper (imported from tantu_core by spatial_store)
# ---------------------------------------------------------------------------


def test_fts5_escape_basic() -> None:
    """fts5_escape wraps word tokens in quotes, dropping FTS5 syntax."""
    assert fts5_escape("What is the API key?") == (
        '"What" OR "is" OR "the" OR "API" OR "key"'
    )
    assert fts5_escape("??? — — ???") == ""
    assert fts5_escape('say "hi" (now)') == '"say" OR "hi" OR "now"'
    assert fts5_escape("Who's on-call, right?") == (
        '"Who" OR "s" OR "on" OR "call" OR "right"'
    )


# ---------------------------------------------------------------------------
# Layer 2 hybrid recall through the production store
# ---------------------------------------------------------------------------


def test_layer2_hybrid_recall_on_production_store(
    store_with_rooms: MemoryStore,
) -> None:
    """Hybrid layer2 retrieval finds the lexical-relevant memory.

    Runs Layer2Retriever over the production MemoryStore wired by
    run_eval — vector KNN + escaped FTS5 lexical + RRF fusion — and
    checks recall on a query with punctuation (production crash path).
    """
    provider = FakeEmbedder(dim=_DIM)
    contents = [
        "the mitochondria is the powerhouse of the cell",
        "photosynthesis converts light energy to chemical energy",
        "the ribosomes synthesize proteins from mrna templates",
    ]
    memory_ids: list[str] = []
    for i, content in enumerate(contents):
        emb = provider.embed([content])[0]
        mem = _make_memory("room-a", content, i, embedding=emb)
        store_with_rooms.append_memory(mem)
        memory_ids.append(mem.memory_id)

    retriever = Layer2Retriever(provider, store_with_rooms, k=3)
    pair: QAPair = {
        "question": "Which organelle synthesizes proteins, exactly?",
        "gold_answer": "ribosomes",
        "source_chunk_ids": [memory_ids[2]],
        "ability_tag": "information_extraction",
        "answer_model_family": "any",
    }

    hits = retriever(pair)
    relevant = {memory_ids[2]}
    assert recall_at_k(hits, relevant, k=3) == 1.0, (
        f"hybrid retrieval on production store missed {relevant}; "
        f"got {[h.memory_id for h in hits]}"
    )


# ---------------------------------------------------------------------------
# Regression: Bug 2 — find_memory returns rowid instead of memory_id
# ---------------------------------------------------------------------------


def test_find_memory_returns_correct_memory_id(
    store_with_rooms: MemoryStore,
) -> None:
    """find_memory(memory_id).memory_id == memory_id (not rowid).

    Bug: the old SQL selected ``rowid`` and bound ``str(row[0])`` as
    memory_id, so ``find_memory`` returned the SQLite internal rowid
    instead of the stored memory_id string.
    """
    known_id = "mem-aaa-42"
    # Build memory with the known_id directly
    test_mem = Memory(
        memory_id=known_id,
        room_id="room-a",
        content="test content for memory id check",
        embedding=_fake_embedding(42),
        idempotency_key="key-aaa-42",
        temporal_rank=42.0,
        centroid_distance=0.0,
        importance=1.0,
        event_from=_now(),
        event_to=None,
        created_at=_now(),
        source_uri="test://aaa-42",
        span="0-42",
        observed_at=_now(),
    )
    store_with_rooms.append_memory(test_mem)

    found = store_with_rooms.find_memory(known_id)
    assert found is not None
    assert found.memory_id == known_id, (
        f"find_memory returned memory_id={found.memory_id!r} "
        f"instead of {known_id!r} — likely returning rowid"
    )
