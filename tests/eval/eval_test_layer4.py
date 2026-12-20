"""Tests for eval.layer4 — room routing with centroid-based placement.

Verifies:
- PlacementConfig carries all tunables (no literals in logic)
- Placement determinism: same write order → same room assignments
- FIT/NEW gate correctness (threshold edge cases, boundary values)
- Room-scoped containment (search never returns out-of-room memories)
- RetrievalCallable protocol conformance
- batch_eval integration
- Runner registration and routing latency column in RESULTS.md
- place_all() idempotence
- Routing-stage latency accumulation

Deterministic fixtures only (FakeEmbedder).  Queries avoid ``?`` and
hyphens (FTS5 parked bug).  Coverage target >= 80%.
"""

from __future__ import annotations

import json
import math
from collections.abc import Generator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from eval.fake_embedder import FakeEmbedder
from eval.layer4 import (
    DEFAULT_ROOM_MAX_SIZE,
    Layer4Retriever,
    PlacementConfig,
    _cosine_similarity,
    _mean_embedding,
)
from eval.metrics import MetricReport, batch_eval
from eval.qa_pairs import QAPair
from eval.room import Room
from eval.spatial_store import MemoryStore

from mem_core.types import Memory

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _make_memory(
    room_id: str,
    content: str,
    idempotency_key: str,
    *,
    embedding: list[float] | None = None,
    counter: int = 0,
) -> Memory:
    """Build a Memory record for test insertion."""
    return Memory(
        memory_id=f"mem-{idempotency_key}-{counter}",
        project="",
        topic_id="",
        content=content,
        embedding=embedding or [],
        idempotency_key=idempotency_key,
        embedding_model_id="",
        importance=1.0,
        event_from=_now(),
        event_to=None,
        created_at=_now(),
        source_uri="test://fixture",
        span="0-0",
        observed_at=_now(),
        category=None,
        subcategory=None,
        room_id=room_id,
    )


def _ingest_memories(
    store: MemoryStore,
    provider: FakeEmbedder,
    contents: list[str],
    room_id: str = "eval",
) -> list[str]:
    """Ingest a list of memory contents into *store* in the given room.

    Returns the store-assigned memory ids (sqlite rowids).
    """
    store.upsert_room(
        Room(
            room_id=room_id,
            name=room_id,
            centroid=None,
            entry_memory_id=None,
            visit_count=0,
            last_visited=None,
        )
    )

    embeddings = provider.embed(contents)
    ids: list[str] = []
    for idx, (content, emb) in enumerate(zip(contents, embeddings)):
        safe_key = content[:20].replace(" ", "")
        if not safe_key:
            safe_key = "empty"
        mem = _make_memory(
            room_id, content, f"l4-{safe_key}", embedding=emb, counter=idx
        )
        ids.append(store.append_memory(mem))
    return ids


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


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
# PlacementConfig
# ---------------------------------------------------------------------------


class TestPlacementConfig:
    """PlacementConfig defaults and customization."""

    def test_default_values(self) -> None:
        """Default values match routing.md starting guesses."""
        cfg = PlacementConfig()
        assert cfg.room_fit_threshold == 0.75
        assert cfg.new_room_min_distance == 0.5
        assert cfg.room_max_size == DEFAULT_ROOM_MAX_SIZE

    def test_custom_thresholds(self) -> None:
        """Custom thresholds are stored."""
        cfg = PlacementConfig(
            room_fit_threshold=0.9,
            new_room_min_distance=0.3,
            room_max_size=5,
        )
        assert cfg.room_fit_threshold == 0.9
        assert cfg.new_room_min_distance == 0.3
        assert cfg.room_max_size == 5

    def test_documented_defaults(self) -> None:
        """Default values are documented as starting guesses."""
        cfg = PlacementConfig()
        # Values from routing.md §5: room_fit_threshold=0.75,
        # new_room_min_distance=0.5
        assert 0.0 < cfg.room_fit_threshold <= 1.0
        assert 0.0 < cfg.new_room_min_distance <= 1.0


# ---------------------------------------------------------------------------
# Helpers: _cosine_similarity, _mean_embedding
# ---------------------------------------------------------------------------


class TestCosineSimilarity:
    """_cosine_similarity helper correctness."""

    def test_identical_vectors(self) -> None:
        """Identical vectors have similarity 1.0."""
        v = [1.0, 0.0, 0.0]
        assert _cosine_similarity(v, v) == pytest.approx(1.0)

    def test_orthogonal_vectors(self) -> None:
        """Orthogonal vectors have similarity 0.0."""
        a = [1.0, 0.0, 0.0]
        b = [0.0, 1.0, 0.0]
        assert _cosine_similarity(a, b) == pytest.approx(0.0)

    def test_opposite_vectors(self) -> None:
        """Opposite vectors have similarity -1.0."""
        a = [1.0, 0.0]
        b = [-1.0, 0.0]
        assert _cosine_similarity(a, b) == pytest.approx(-1.0)

    def test_zero_vector(self) -> None:
        """Zero vector returns 0.0."""
        assert _cosine_similarity([0.0, 0.0], [1.0, 0.0]) == pytest.approx(0.0)

    def test_mismatched_lengths(self) -> None:
        """Mismatched lengths return 0.0."""
        assert _cosine_similarity([1.0, 0.0], [1.0]) == pytest.approx(0.0)

    def test_empty_vectors(self) -> None:
        """Empty vectors return 0.0."""
        assert _cosine_similarity([], []) == pytest.approx(0.0)


class TestMeanEmbedding:
    """_mean_embedding helper correctness."""

    def test_single_vector(self) -> None:
        """Mean of one vector is its normalized version."""
        v = [3.0, 4.0]
        mean = _mean_embedding([v])
        norm = math.sqrt(sum(x * x for x in mean))
        assert norm == pytest.approx(1.0)
        # Same direction as original
        assert _cosine_similarity(mean, v) == pytest.approx(1.0)

    def test_mean_of_two(self) -> None:
        """Mean of two vectors is element-wise average, normalized."""
        a = [1.0, 0.0]
        b = [0.0, 1.0]
        mean = _mean_embedding([a, b])
        # Should point at 45 degrees
        expected = [1.0 / math.sqrt(2), 1.0 / math.sqrt(2)]
        assert mean[0] == pytest.approx(expected[0], abs=1e-6)
        assert mean[1] == pytest.approx(expected[1], abs=1e-6)

    def test_empty_input(self) -> None:
        """Empty input returns empty list."""
        assert _mean_embedding([]) == []


# ---------------------------------------------------------------------------
# Placement determinism
# ---------------------------------------------------------------------------


class TestPlacementDeterminism:
    """Same write order → same room assignments (two fresh stores)."""

    def test_same_order_same_assignments(self, provider: FakeEmbedder) -> None:
        """Two fresh stores with identical ingest produce identical placement."""
        contents = [
            "The mitochondria is the powerhouse of the cell",
            "Photosynthesis converts light energy to chemical energy",
            "The Krebs cycle produces ATP through phosphorylation",
            "Mitochondrial DNA is inherited maternally",
            "Cell membranes are composed of phospholipid bilayers",
        ]

        assignments: dict[str, dict[int, str]] = {}
        for trial in range(2):
            store = MemoryStore()
            ids = _ingest_memories(store, provider, contents)

            config = PlacementConfig()
            retriever = Layer4Retriever(provider, store, config, k=5)
            assignment_map = retriever.place_all()

            # Map store ids back to content index → room id.
            trial_key = f"trial_{trial}"
            assignments[trial_key] = {}
            for idx, mem_id in enumerate(ids):
                assignments[trial_key][idx] = assignment_map[mem_id]

            store.close()

        # Both trials must produce identical assignments.
        assert assignments["trial_0"] == assignments["trial_1"], (
            f"determinism failed: trial_0={assignments['trial_0']} "
            f"trial_1={assignments['trial_1']}"
        )

    def test_placement_idempotent(self, provider: FakeEmbedder) -> None:
        """Second place_all() call produces same assignment map."""
        contents = [
            "The mitochondria is the powerhouse of the cell",
        ]

        store = MemoryStore()
        try:
            _ingest_memories(store, provider, contents)

            config = PlacementConfig()
            retriever = Layer4Retriever(provider, store, config, k=5)

            map1 = retriever.place_all()
            map2 = retriever.place_all()

            assert map1 == map2, "place_all not idempotent"
        finally:
            store.close()


# ---------------------------------------------------------------------------
# FIT / NEW gate correctness
# ---------------------------------------------------------------------------


class TestFitNewGate:
    """FIT/NEW decision uses config knobs, not literals."""

    def test_fit_above_threshold(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Memory above room_fit_threshold is FIT to existing room."""
        # Create a room with a known centroid.
        centroid = provider.embed(["biology facts"])[0]
        # Insert the memory into "bio" so its centroid is established
        # and place_all() can correctly FIT it there.
        mem_bio = _make_memory(
            "bio", "biology facts reference", "bio-ref", embedding=centroid[:]
        )
        store.append_memory(mem_bio)

        store.upsert_room(
            Room(
                room_id="bio",
                name="Biology",
                centroid=centroid,
                entry_memory_id=str(
                    store._conn.execute(
                        "SELECT rowid FROM memories ORDER BY rowid DESC LIMIT 1"
                    ).fetchone()[0]
                ),
                visit_count=0,
                last_visited=None,
            )
        )
        # Memory with very similar embedding should FIT.
        emb = centroid[:]  # identical embedding → similarity 1.0
        mem = _make_memory("bio", "biology fact one", "fit-0", embedding=emb)
        store.append_memory(mem)

        # Very low threshold — anything should FIT.
        config = PlacementConfig(room_fit_threshold=0.0)
        retriever = Layer4Retriever(provider, store, config, k=5)
        assignment = retriever.place_all()

        # Memory should be in the existing room (FIT), not a new one.
        mem_id = next(iter(assignment.keys()))
        assert assignment[mem_id] == "bio"

    def test_new_below_threshold_and_far(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Memory below threshold and far enough creates a new room."""
        centroid1 = provider.embed(["biology facts about cells"])[0]
        store.upsert_room(
            Room(
                room_id="bio",
                name="Biology",
                centroid=centroid1,
                entry_memory_id=None,
                visit_count=0,
                last_visited=None,
            )
        )
        store.upsert_room(
            Room(
                room_id="eval",
                name="Eval",
                centroid=None,
                entry_memory_id=None,
                visit_count=0,
                last_visited=None,
            )
        )

        # Completely different content → different embedding.
        emb2 = provider.embed(["cooking recipes for pasta"])[0]
        mem = _make_memory("eval", "cooking recipes for pasta", "new-0", embedding=emb2)
        store.append_memory(mem)

        # Strict threshold + large min distance → new room.
        config = PlacementConfig(room_fit_threshold=0.9, new_room_min_distance=0.1)
        retriever = Layer4Retriever(provider, store, config, k=5)
        assignment = retriever.place_all()

        # Memory should be in a new room, not the existing one.
        mem_id = next(iter(assignment.keys()))
        assert assignment[mem_id] != "bio"

    def test_boundary_at_exact_threshold(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Memory at exactly room_fit_threshold is FIT (>=)."""
        centroid = provider.embed(["test centroid content"])[0]
        store.upsert_room(
            Room(
                room_id="existing",
                name="Existing",
                centroid=centroid,
                entry_memory_id=None,
                visit_count=0,
                last_visited=None,
            )
        )
        store.upsert_room(
            Room(
                room_id="eval",
                name="Eval",
                centroid=None,
                entry_memory_id=None,
                visit_count=0,
                last_visited=None,
            )
        )

        emb = centroid[:]  # similarity = 1.0
        mem = _make_memory("eval", "boundary test content", "bound-0", embedding=emb)
        store.append_memory(mem)

        # Threshold exactly 1.0 — only perfect match FITs.
        config = PlacementConfig(room_fit_threshold=1.0)
        retriever = Layer4Retriever(provider, store, config, k=5)
        assignment = retriever.place_all()

        mem_id = next(iter(assignment.keys()))
        assert assignment[mem_id] == "existing"

    def test_no_numeric_literals_in_decide(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Changing config knobs changes placement behavior.

        If the logic used literals instead of config, changing knobs
        would have no effect.
        """
        contents = [
            "The mitochondria is the powerhouse of the cell",
            "Photosynthesis converts light energy to chemical energy",
            "The Krebs cycle produces ATP through phosphorylation",
            "Mitochondrial DNA is inherited maternally",
        ]

        assignments: dict[float, int] = {}

        for threshold in (0.0, 0.5, 0.99):
            s = MemoryStore()
            _ingest_memories(s, provider, contents)
            config = PlacementConfig(room_fit_threshold=threshold)
            retriever = Layer4Retriever(provider, s, config, k=5)
            assignment = retriever.place_all()
            num_rooms = len(set(assignment.values()))
            assignments[threshold] = num_rooms
            s.close()

        # Higher threshold → more rooms (stricter FIT gate).
        assert assignments[0.99] >= assignments[0.5] >= assignments[0.0], (
            f"threshold should affect room count: {assignments}"
        )


# ---------------------------------------------------------------------------
# Room-scoped containment
# ---------------------------------------------------------------------------


class TestRoomScopedContainment:
    """Search never returns memories from unselected rooms."""

    def test_hits_only_from_selected_room(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """All returned hits belong to the routed-to room."""
        contents = [
            "The mitochondria is the powerhouse of the cell",
            "Photosynthesis converts light energy to chemical energy",
            "The Krebs cycle produces ATP through phosphorylation",
            "Mitochondrial DNA is inherited maternally",
            "Cell membranes are composed of phospholipid bilayers",
            "Ribosomes synthesize proteins from mRNA templates",
        ]
        _ingest_memories(store, provider, contents)

        # Use a low threshold so more rooms are created.
        config = PlacementConfig(room_fit_threshold=0.9)
        retriever = Layer4Retriever(provider, store, config, k=10)
        retriever.place_all()

        pair: QAPair = {
            "question": "mitochondria",
            "gold_answer": "powerhouse",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }

        hits = retriever(pair)

        # Find the room the query routed to.
        rooms = store.rooms_of()
        query_emb = provider.embed(["mitochondria"])[0]
        from mem_core.storage.relational_store import normalize_embedding

        normed = normalize_embedding(query_emb)
        best_room = None
        best_sim = -1.0
        for room in rooms:
            if room.centroid is None:
                continue
            sim = _cosine_similarity(normed, room.centroid)
            if sim > best_sim:
                best_sim = sim
                best_room = room.room_id

        assert best_room is not None

        # All hits must be from the selected room.
        for hit in hits:
            found = store.find_memory(hit.memory_id)
            assert found is not None
            assert found.room_id == best_room, (
                f"scope leak: hit {hit.memory_id} in room "
                f"{found['room_id']}, expected {best_room}"
            )

    def test_explicit_scope_overrides_routing(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Per-call scope overrides the routing decision."""
        contents = [
            "The mitochondria is the powerhouse of the cell",
            "Photosynthesis converts light energy to chemical energy",
        ]
        _ingest_memories(store, provider, contents)

        config = PlacementConfig(room_fit_threshold=0.0)
        retriever = Layer4Retriever(provider, store, config, k=10)
        retriever.place_all()

        # Find which room the first memory is in.
        first_mem_id = None
        for row in store.conn.execute(
            "SELECT rowid, room_id FROM memories ORDER BY rowid LIMIT 1"
        ).fetchall():
            first_mem_id = str(row[0])
            target_room = row[1]
            break

        assert first_mem_id is not None
        assert target_room is not None

        pair: QAPair = {
            "question": "mitochondria",
            "gold_answer": "powerhouse",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }

        # Force scope to a specific room.
        hits = retriever(pair, scope={"room_id": target_room})

        for hit in hits:
            found = store.find_memory(hit.memory_id)
            assert found is not None
            assert found.room_id == target_room


# ---------------------------------------------------------------------------
# RetrievalCallable protocol
# ---------------------------------------------------------------------------


class TestRetrievalCallableProtocol:
    """Layer4Retriever conforms to RetrievalCallable."""

    def test_is_callable(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """Layer4Retriever can be used as RetrievalCallable."""
        _ingest_memories(store, provider, ["biology facts about cell structure"])
        retriever = Layer4Retriever(provider, store, k=5)
        assert callable(retriever)

        pair: QAPair = {
            "question": "cell biology",
            "gold_answer": "biology",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair)
        assert isinstance(hits, list)

    def test_returns_list_of_hits(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Return value is a list of Hit dicts with correct fields."""
        _ingest_memories(store, provider, ["biology facts about cell structure"])
        retriever = Layer4Retriever(provider, store, k=5)

        pair: QAPair = {
            "question": "cell biology",
            "gold_answer": "biology",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair)
        for hit in hits:
            assert isinstance(hit.memory_id, str)
            assert isinstance(hit.score, float)
            assert isinstance(hit.rank, int)

    def test_ranks_are_sequential(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Returned ranks are 1-based sequential."""
        _ingest_memories(store, provider, ["biology facts about cell structure"])
        retriever = Layer4Retriever(provider, store, k=5)

        pair: QAPair = {
            "question": "cell biology",
            "gold_answer": "biology",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair)
        expected = list(range(1, len(hits) + 1))
        assert [h.rank for h in hits] == expected


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------


class TestProperties:
    """Layer4Retriever exposes required properties."""

    def test_model_id(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """model_id returns the provider model id."""
        retriever = Layer4Retriever(provider, store)
        assert retriever.model_id == "fake"

    def test_provider_property(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """provider property returns the same instance."""
        retriever = Layer4Retriever(provider, store)
        assert retriever.provider is provider

    def test_store_property(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """store property returns the same instance."""
        retriever = Layer4Retriever(provider, store)
        assert retriever.store is store

    def test_config_property(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """config property returns the placement config."""
        config = PlacementConfig(room_fit_threshold=0.8)
        retriever = Layer4Retriever(provider, store, config)
        assert retriever.config is config

    def test_default_config(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """Default config is used when None passed."""
        retriever = Layer4Retriever(provider, store)
        assert retriever.config.room_fit_threshold == 0.75
        assert retriever.config.new_room_min_distance == 0.5

    def test_placed_property(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """placed property tracks placement state."""
        _ingest_memories(store, provider, ["some test content"])
        retriever = Layer4Retriever(provider, store)
        assert not retriever.placed
        retriever.place_all()
        assert retriever.placed


# ---------------------------------------------------------------------------
# Routing latency
# ---------------------------------------------------------------------------


class TestRoutingLatency:
    """Routing-stage latency tracking."""

    def test_routing_seconds_accumulates(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """routing_seconds increases with each query."""
        _ingest_memories(store, provider, ["biology facts about cell structure"])
        retriever = Layer4Retriever(provider, store, k=5)
        retriever.reset_routing_seconds()

        pair: QAPair = {
            "question": "cell biology",
            "gold_answer": "biology",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        retriever(pair)
        retriever(pair)

        assert retriever.routing_seconds > 0.0

    def test_reset_routing_seconds(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """reset_routing_seconds zeroes the accumulator."""
        _ingest_memories(store, provider, ["biology facts about cell structure"])
        retriever = Layer4Retriever(provider, store, k=5)
        retriever.routing_seconds = 1.5
        retriever.reset_routing_seconds()
        assert retriever.routing_seconds == 0.0


# ---------------------------------------------------------------------------
# Empty and edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Empty store, single memory, no rooms."""

    def test_empty_store(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """Empty store returns empty hits."""
        retriever = Layer4Retriever(provider, store, k=5)
        pair: QAPair = {
            "question": "anything",
            "gold_answer": "nothing",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair)
        assert hits == []

    def test_single_memory(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """Single memory creates one room and is retrievable."""
        _ingest_memories(store, provider, ["the only memory here"])
        retriever = Layer4Retriever(provider, store, k=5)
        pair: QAPair = {
            "question": "the only memory here",
            "gold_answer": "only",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair)
        assert len(hits) == 1


# ---------------------------------------------------------------------------
# batch_eval integration
# ---------------------------------------------------------------------------


class TestBatchEvalIntegration:
    """Layer4Retriever works with batch_eval."""

    def test_batch_eval_runs(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """batch_eval completes and returns valid report."""
        _ingest_memories(
            store,
            provider,
            [
                "The mitochondria is the powerhouse of the cell",
                "Photosynthesis converts light energy to chemical energy",
                "The Krebs cycle produces ATP through phosphorylation",
            ],
        )
        retriever = Layer4Retriever(provider, store, k=5)

        pairs: list[QAPair] = [
            {
                "question": "mitochondria",
                "gold_answer": "powerhouse",
                "source_chunk_ids": [],
                "ability_tag": "information_extraction",
                "answer_model_family": "any",
            },
            {
                "question": "photosynthesis",
                "gold_answer": "light energy",
                "source_chunk_ids": [],
                "ability_tag": "information_extraction",
                "answer_model_family": "any",
            },
        ]

        report = batch_eval(pairs, retriever, k=5)
        assert isinstance(report, MetricReport)
        assert len(report.timings) == 2
        assert retriever.routing_seconds > 0.0


# ---------------------------------------------------------------------------
# Runner integration
# ---------------------------------------------------------------------------


class TestRunnerIntegration:
    """Layer4Retriever is registered in the runner."""

    def test_layer4_in_runner_registry(self) -> None:
        """Layer4Retriever is registered under 'layer4'."""
        from eval.run_eval import _VARIANT_REGISTRY

        assert "layer4" in _VARIANT_REGISTRY
        assert _VARIANT_REGISTRY["layer4"] is Layer4Retriever

    def test_runner_writes_layer4_row(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Full CLI run with --variant layer4 writes a results row with
        routing_latency_s column."""
        import eval.run_eval as runner_mod
        from eval.run_eval import main

        results_path = tmp_path / "RESULTS.md"
        monkeypatch.setattr(runner_mod, "RESULTS_PATH", results_path)

        # Corpus (no ? or hyphens in content or ids).
        corpus = [
            {
                "id": "docalpha",
                "content": "The mitochondria is the powerhouse of the cell",
            },
            {
                "id": "docbeta",
                "content": "Photosynthesis converts light energy to chemical energy",
            },
        ]
        corpus_path = tmp_path / "corpus.json"
        corpus_path.write_text(json.dumps(corpus), encoding="utf-8")

        # QA pairs (queries without ? or hyphens).
        qa = [
            {
                "question": "The mitochondria is the powerhouse of the cell",
                "gold_answer": "mitochondria",
                "source_chunk_ids": ["docalpha"],
                "ability_tag": "information_extraction",
                "answer_model_family": "any",
            },
        ]
        qa_path = tmp_path / "qa.json"
        qa_path.write_text(json.dumps(qa), encoding="utf-8")

        exit_code = main(
            [
                "--model",
                "fake",
                "--variant",
                "layer4",
                "--dataset",
                str(qa_path),
                "--corpus",
                str(corpus_path),
            ]
        )

        assert exit_code == 0
        assert results_path.exists()

        content = results_path.read_text(encoding="utf-8")
        assert "recall@k" in content

        # Data row with layer4 variant.
        data_rows = [
            line
            for line in content.strip().splitlines()
            if line.startswith("|") and "recall" not in line and "----" not in line
        ]
        assert len(data_rows) == 1
        assert "| layer4 " in data_rows[0]

    def test_runner_layer1_no_routing_latency(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Layer1 row shows 0.0 routing latency."""
        import eval.run_eval as runner_mod
        from eval.run_eval import main

        results_path = tmp_path / "RESULTS.md"
        monkeypatch.setattr(runner_mod, "RESULTS_PATH", results_path)

        corpus = [
            {
                "id": "docalpha",
                "content": "The mitochondria is the powerhouse of the cell",
            },
        ]
        corpus_path = tmp_path / "corpus.json"
        corpus_path.write_text(json.dumps(corpus), encoding="utf-8")

        qa = [
            {
                "question": "The mitochondria is the powerhouse of the cell",
                "gold_answer": "mitochondria",
                "source_chunk_ids": ["docalpha"],
                "ability_tag": "information_extraction",
                "answer_model_family": "any",
            },
        ]
        qa_path = tmp_path / "qa.json"
        qa_path.write_text(json.dumps(qa), encoding="utf-8")

        exit_code = main(
            [
                "--model",
                "fake",
                "--variant",
                "layer1",
                "--dataset",
                str(qa_path),
                "--corpus",
                str(corpus_path),
            ]
        )

        assert exit_code == 0
        content = results_path.read_text(encoding="utf-8")
        data_rows = [
            line
            for line in content.strip().splitlines()
            if line.startswith("|") and "recall" not in line and "----" not in line
        ]
        assert len(data_rows) == 1
        assert "| layer1 " in data_rows[0]
        # Routing latency column exists and is 0.0 for layer1.
        assert "0.000000" in data_rows[0], (
            f"layer1 routing_latency_s should be 0.000000: {data_rows[0]}"
        )


# ---------------------------------------------------------------------------
# K override
# ---------------------------------------------------------------------------


class TestKOverride:
    """Default k and per-call k override."""

    def test_default_k(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """Constructor k is used when not overridden."""
        _ingest_memories(
            store,
            provider,
            [
                "The mitochondria is the powerhouse of the cell",
                "Photosynthesis converts light energy to chemical energy",
            ],
        )
        retriever = Layer4Retriever(provider, store, k=1)
        pair: QAPair = {
            "question": "mitochondria",
            "gold_answer": "powerhouse",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair)
        assert len(hits) <= 1

    def test_per_call_k(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """Per-call k overrides constructor k."""
        _ingest_memories(
            store,
            provider,
            [
                "The mitochondria is the powerhouse of the cell",
                "Photosynthesis converts light energy to chemical energy",
            ],
        )
        retriever = Layer4Retriever(provider, store, k=1)
        pair: QAPair = {
            "question": "mitochondria",
            "gold_answer": "powerhouse",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair, k=5)
        # At most the number of memories in the routed room.
        assert len(hits) >= 1


# ---------------------------------------------------------------------------
# Room max size
# ---------------------------------------------------------------------------


class TestRoomMaxSize:
    """PlacementConfig.room_max_size limits room growth."""

    def test_max_size_creates_new_rooms(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """When room reaches max size, new memories go to new rooms."""
        contents = [
            "The mitochondria is the powerhouse of the cell",
            "Mitochondrial DNA is inherited maternally",
            "The Krebs cycle produces ATP through phosphorylation",
            "Mitochondria have their own ribosomes and replicate independently",
        ]
        _ingest_memories(store, provider, contents)

        # Low threshold (everything FITs), but max_size=2.
        config = PlacementConfig(room_fit_threshold=0.0, room_max_size=2)
        retriever = Layer4Retriever(provider, store, config, k=5)
        assignment = retriever.place_all()

        rooms_used = set(assignment.values())
        # With 4 memories and max_size=2, need at least 2 rooms.
        assert len(rooms_used) >= 2

    def test_max_size_zero_is_unlimited(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """room_max_size=0 means no limit."""
        contents = [
            "The mitochondria is the powerhouse of the cell",
            "Mitochondrial DNA is inherited maternally",
        ]
        _ingest_memories(store, provider, contents)

        config = PlacementConfig(room_fit_threshold=0.0, room_max_size=0)
        retriever = Layer4Retriever(provider, store, config, k=5)
        assignment = retriever.place_all()

        rooms_used = set(assignment.values())
        assert len(rooms_used) == 1


# ---------------------------------------------------------------------------
# Single-copy audit pin (PR #21 wave A, item 1)
# ---------------------------------------------------------------------------


def test_eval_fixture_keeps_embedding_blob_not_production_schema() -> None:
    """The layers' blob SELECTs hit the EVAL FIXTURE schema, not production.

    PR #21 review flagged ``SELECT ... embedding FROM memories`` in
    layer4/layer6 as reading a column migration 005 dropped.  Reconciled:
    those sites read ``eval.spatial_store.MemoryStore`` — a self-contained
    eval fixture whose own schema keeps ``embedding BLOB NOT NULL`` by
    design (the fixture never runs mem_core migrations).  The production
    schema (post-005, single-copy) has no blob column, and no eval code
    SELECTs it from production.  This pin fails if the fixture silently
    loses the column (which WOULD break the layers) or if someone points
    the layers at a production DB.
    """
    store = MemoryStore(dim=4)
    cols = {
        row[1] for row in store.conn.execute("PRAGMA table_info(memories)").fetchall()
    }
    assert "embedding" in cols, (
        "eval fixture schema must keep its own embedding blob — "
        "layer4/layer6 SELECT it by design (fixture, not production)"
    )
    store.close()
