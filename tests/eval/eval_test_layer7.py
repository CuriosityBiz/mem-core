"""Tests for eval.layer7 — trajectory prior (room transition model).

Verifies:
- TrajectoryConfig carries all tunables (no literals in logic)
- Transition model derivation: counts over walk edges, per-source
  probability distributions sum to 1 within float tolerance
  (hypothesis property)
- Cold-room explicitness: source rooms with zero outgoing
  transitions yield ``None`` from ``transition_distribution`` (never
  a silent zero) and zero prior influence (hypothesis property)
- Empty trajectory / no walk state: output equals the wrapped Layer
  6's output exactly — same ids, same ranks, scores within float
  tolerance for Layer 5's wall-clock recency (hypothesis property,
  THE gate)
- Warm trajectory: additive boost ``λ * P(next_room | current_room)``
  applied per hit room, recorded in a cleared, sum-checkable
  breakdown (``total == base_score + boost``)
- No new hits: Layer 7 output ids ⊆ Layer 6 base ids (prior only
  re-weights)
- Determinism: repeated calls identical, cross-instance identical
  (hypothesis property; floats exact except Layer 5 wall-clock touch)
- RetrievalCallable protocol conformance, properties, k override
- routing_seconds forwarding through the three-wrapper chain
- batch_eval integration, runner registration + RESULTS.md row

Deterministic fixtures only: FakeEmbedder for queries; room geometry
on disjoint coordinate blocks (cross-room cosine exactly 0.0);
``_FORCED_RETENTION`` pins lazy re-placement.  Queries/content avoid
``?`` and hyphens (FTS5 parked bug).  Coverage target >= 80%.
"""

from __future__ import annotations

import dataclasses
import json
import math
import random
from collections.abc import Generator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from eval.fake_embedder import FakeEmbedder
from eval.layer4 import Layer4Retriever, PlacementConfig
from eval.layer5 import Layer5Retriever
from eval.layer6 import Layer6Retriever
from eval.layer7 import (
    Layer7Retriever,
    TrajectoryBreakdown,
    TrajectoryConfig,
)
from eval.metrics import MetricReport, batch_eval
from eval.qa_pairs import QAPair
from eval.room import Room, normalize_embedding
from eval.spatial_store import MemoryStore
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tantu_core.types import Hit, Memory, Scope

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_FORCED_RETENTION = PlacementConfig(room_fit_threshold=0.0, new_room_min_distance=2.0)
"""Forces every memory to FIT the closest room at placement time, so
controlled hand-built rooms survive the wrapped Layer 4's lazy
re-placement (same pattern as the layer 5/6 tests)."""

_BLOCK = 8
"""Coordinate-block width for controlled room geometry."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _make_memory(
    room_id: str,
    content: str,
    idempotency_key: str,
    *,
    embedding: list[float],
) -> Memory:
    """Build a Memory record for test insertion."""
    return Memory(
        memory_id=idempotency_key,
        project="test",
        topic_id="test-topic",
        content=content,
        embedding=embedding,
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


def _append_memories(
    store: MemoryStore,
    room_id: str,
    template: list[float],
    contents: list[str],
    variants: list[list[float]],
) -> list[str]:
    """Ingest memories with hand-built embeddings into one room.

    Room centroid is stored as ``template``.  Returns store-assigned
    memory ids (sqlite rowids).
    """
    store.upsert_room(
        Room(
            room_id=room_id,
            name=room_id,
            centroid=template,
            entry_memory_id=None,
            visit_count=0,
            last_visited=None,
        )
    )
    ids: list[str] = []
    for content, emb in zip(contents, variants):
        mem = _make_memory(room_id, content, f"l7:{content}", embedding=emb)
        ids.append(store.append_memory(mem))
    return ids


def _unit_block(dim: int, block_index: int) -> list[float]:
    """Unit vector with support on one coordinate block only.

    Blocks of distinct rooms are disjoint, so cross-room cosine
    similarity between template-anchored vectors is exactly 0.0.
    """
    vec = [0.0] * dim
    for i in range(block_index * _BLOCK, (block_index + 1) * _BLOCK):
        vec[i] = 1.0 / math.sqrt(_BLOCK)
    return normalize_embedding(vec)


def _blend(
    provider: FakeEmbedder, weights_texts: list[tuple[float, str]]
) -> list[float]:
    """Weighted blend of FakeEmbedder vectors, L2-normalized."""
    dim = provider.dim
    acc = [0.0] * dim
    for weight, text in weights_texts:
        vec = provider.embed([text])[0]
        for i, value in enumerate(vec):
            acc[i] += weight * value
    return normalize_embedding(acc)


def _three_room_fixture(
    store: MemoryStore, provider: FakeEmbedder
) -> dict[str, list[str]]:
    """Three rooms built from FakeEmbedder content embeddings.

    Rooms ``alpha``, ``beta``, ``gamma`` each hold memories embedded
    from their own distinct FakeEmbedder texts, with the room centroid
    as the first content's vector.  A query with one room's own text
    routes deterministically to that room (cosine 1.0 against its
    centroid; distinct texts give lower cross-room cosine).

    Returns mapping room_id -> memory ids.
    """
    room_specs = {
        "alpha": [
            "alpha storage protocol notes",
            "alpha storage protocol appendix",
        ],
        "beta": [
            "beta network routing notes",
            "beta network routing appendix",
        ],
        "gamma": [
            "gamma visual design notes",
            "gamma visual design appendix",
        ],
    }
    ids_by_room: dict[str, list[str]] = {}
    for room_id, contents in room_specs.items():
        embeddings = provider.embed(contents)
        ids_by_room[room_id] = _append_memories(
            store, room_id, embeddings[0], contents, embeddings
        )
    return ids_by_room


def _pair(question: str, answer: str = "any") -> QAPair:
    return {
        "question": question,
        "gold_answer": answer,
        "source_chunk_ids": [],
        "ability_tag": "information_extraction",
        "answer_model_family": "any",
    }


def _rooms_in_hit_order(store: MemoryStore, hits: list[Hit]) -> list[str]:
    """Room id of each hit (store metadata only)."""
    rooms: list[str] = []
    for hit in hits:
        mem = store.find_memory(hit.memory_id)
        assert mem is not None
        rooms.append(mem.room_id)
    return rooms


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def store() -> Generator[MemoryStore]:  # type: ignore[misc]
    """In-memory store (default 384 dims)."""
    s = MemoryStore()
    yield s
    s.close()


@pytest.fixture
def small_store() -> Generator[MemoryStore]:  # type: ignore[misc]
    """In-memory store with 64-dim embeddings for controlled geometry."""
    s = MemoryStore(dim=64)
    yield s
    s.close()


@pytest.fixture
def provider() -> FakeEmbedder:
    """Fake embedding provider (default dims)."""
    return FakeEmbedder()


@pytest.fixture
def small_provider() -> FakeEmbedder:
    """Fake embedding provider matching the 64-dim store."""
    return FakeEmbedder(dim=64)


# ---------------------------------------------------------------------------
# TrajectoryConfig / TrajectoryBreakdown
# ---------------------------------------------------------------------------


class TestTrajectoryConfig:
    """TrajectoryConfig defaults and customization."""

    def test_default_values(self) -> None:
        """Default prior_weight matches the routing.md §5 sketch (0.3)."""
        cfg = TrajectoryConfig()
        assert cfg.prior_weight == 0.3

    def test_custom_values(self) -> None:
        """Custom values are stored."""
        cfg = TrajectoryConfig(prior_weight=0.7)
        assert cfg.prior_weight == 0.7


class TestTrajectoryBreakdown:
    """TrajectoryBreakdown structure."""

    def test_breakdown_fields(self) -> None:
        """TrajectoryBreakdown has all required fields."""
        breakdown = TrajectoryBreakdown(
            base_score=0.8,
            prior_probability=0.5,
            boost=0.15,
            total=0.95,
        )
        assert breakdown.base_score == pytest.approx(0.8)
        assert breakdown.prior_probability == pytest.approx(0.5)
        assert breakdown.boost == pytest.approx(0.15)
        assert breakdown.total == pytest.approx(0.95)


# ---------------------------------------------------------------------------
# Transition model derivation — sum-to-1, cold-room explicitness
# ---------------------------------------------------------------------------


class TestTransitionModel:
    """Walk-edge counts normalized per source room; cold rooms explicit."""

    def warm_walk(self) -> list[str]:
        """Walk whose last room has two outgoing edges."""
        return ["alpha", "beta", "alpha", "gamma", "alpha", "beta"]

    def test_counts_and_probabilities(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Edges counted verbatim; per-source distributions normalized."""
        walk = self.warm_walk()
        retriever = Layer7Retriever(provider, store, trajectory=walk)

        assert retriever.current_room == "beta"
        assert retriever.transition_probabilities == {
            "alpha": {"beta": 2 / 3, "gamma": 1 / 3},
            "beta": {"alpha": 1.0},
            "gamma": {"alpha": 1.0},
        }
        for from_room, row in retriever.transition_probabilities.items():
            assert sum(row.values()) == pytest.approx(1.0, abs=1e-12)

    def test_cold_room_explicit(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """A source room with no outgoing edges yields None, not zero."""
        retriever = Layer7Retriever(provider, store, trajectory=["alpha", "beta"])
        assert retriever.current_room == "beta"
        # beta is cold: no outgoing transitions -> prior undefined.
        assert retriever.transition_distribution("beta") is None
        # alpha has exactly one outgoing edge.
        assert retriever.transition_distribution("alpha") == {"beta": 1.0}
        # Unknown rooms are cold too.
        assert retriever.transition_distribution("ghost") is None

    def test_empty_trajectory_no_walk_state(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """None and [] both mean 'no walk state'."""
        walk_options: tuple[list[str] | None, ...] = (None, [])
        for trajectory in walk_options:
            retriever = Layer7Retriever(provider, store, trajectory=trajectory)
            assert retriever.current_room is None
            assert retriever.transition_probabilities == {}
            assert retriever.transition_distribution("alpha") is None

    def test_self_transition(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """Staying in a room counts as a self-transition edge."""
        retriever = Layer7Retriever(provider, store, trajectory=["alpha", "alpha"])
        assert retriever.transition_distribution("alpha") == {"alpha": 1.0}

    def test_distribution_is_a_copy(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Mutating the returned distribution cannot corrupt the model."""
        retriever = Layer7Retriever(
            provider, store, trajectory=["alpha", "beta", "alpha"]
        )
        row = retriever.transition_distribution("alpha")
        assert row is not None
        row["beta"] = 42.0
        assert retriever.transition_distribution("alpha") == {"beta": 1.0}

    @settings(
        max_examples=25, suppress_health_check=[HealthCheck.function_scoped_fixture]
    )
    @given(
        walk=st.lists(
            st.sampled_from(["alpha", "beta", "gamma"]), min_size=1, max_size=15
        ),
    )
    def test_sum_to_one_and_cold_rooms(
        self, store: MemoryStore, provider: FakeEmbedder, walk: list[str]
    ) -> None:
        """Property: warm sources sum to 1; walk rooms without outgoing
        edges are explicitly cold (``None``), never a silent zero."""
        retriever = Layer7Retriever(provider, store, trajectory=walk)

        probabilities = retriever.transition_probabilities
        for from_room, dist_row in probabilities.items():
            assert from_room in walk, "warm rooms must appear in the walk"
            assert sum(dist_row.values()) == pytest.approx(1.0, abs=1e-12), (
                f"distribution for {from_room} does not sum to 1"
            )
        # Every room visited in the walk is either warm (a distribution
        # summing to 1) or explicitly cold (None) — no third state.
        for room in set(walk):
            cold_row = retriever.transition_distribution(room)
            if room in probabilities:
                assert cold_row is not None
                assert sum(cold_row.values()) == pytest.approx(1.0, abs=1e-12)
            else:
                assert cold_row is None

    @settings(
        max_examples=25, suppress_health_check=[HealthCheck.function_scoped_fixture]
    )
    @given(
        walk=st.lists(
            st.sampled_from(["alpha", "beta", "gamma"]), min_size=1, max_size=15
        ),
    )
    def test_counts_match_reference(
        self, store: MemoryStore, provider: FakeEmbedder, walk: list[str]
    ) -> None:
        """Property: probabilities equal test-side normalized edge counts."""
        retriever = Layer7Retriever(provider, store, trajectory=walk)

        reference: dict[str, dict[str, int]] = {}
        for i in range(len(walk) - 1):
            row = reference.setdefault(walk[i], {})
            row[walk[i + 1]] = row.get(walk[i + 1], 0) + 1
        for from_room, counts in reference.items():
            total = sum(counts.values())
            expected = {to_room: c / total for to_room, c in counts.items()}
            actual = retriever.transition_distribution(from_room)
            assert actual is not None
            assert set(actual) == set(expected)
            for to_room, probability in expected.items():
                assert actual[to_room] == pytest.approx(probability, abs=1e-12)
        # Walk rooms absent from the reference are cold.
        for room in set(walk):
            if room not in reference:
                assert retriever.transition_distribution(room) is None


# ---------------------------------------------------------------------------
# Empty trajectory / cold room — identity with Layer 6 (THE gate)
# ---------------------------------------------------------------------------


def _assert_matches_layer6(
    retriever: Layer7Retriever,
    standalone: Layer6Retriever,
    pair: QAPair,
) -> None:
    """Compare a Layer 7 result with a standalone Layer 6 result.

    Identifiers and ranks must match exactly; scores within float
    tolerance (the wrapped Layer 5 reads the wall clock for recency).
    """
    l7_hits = retriever(pair)
    l6_hits = standalone(pair)
    assert [h.memory_id for h in l7_hits] == [h.memory_id for h in l6_hits]
    assert [h.rank for h in l7_hits] == [h.rank for h in l6_hits]
    for a, b in zip(l7_hits, l6_hits):
        assert a.score == pytest.approx(b.score, abs=1e-6)
    assert retriever.last_trajectory == {}


class TestEmptyTrajectoryIdentity:
    """No walk state or cold current room == pure Layer 6 behaviour."""

    def test_no_trajectory_identity(
        self, small_store: MemoryStore, small_provider: FakeEmbedder
    ) -> None:
        """trajectory=None: Layer 7 output equals Layer 6 output."""
        _three_room_fixture(small_store, small_provider)
        retriever = Layer7Retriever(
            small_provider,
            small_store,
            k=3,
            placement_config=_FORCED_RETENTION,
        )
        standalone = Layer6Retriever(
            small_provider,
            small_store,
            k=3,
            placement_config=_FORCED_RETENTION,
        )
        _assert_matches_layer6(
            retriever, standalone, _pair("alpha storage protocol notes")
        )
        assert retriever.last_current_room is None

    def test_empty_list_identity(
        self, small_store: MemoryStore, small_provider: FakeEmbedder
    ) -> None:
        """trajectory=[]: Layer 7 output equals Layer 6 output."""
        _three_room_fixture(small_store, small_provider)
        retriever = Layer7Retriever(
            small_provider,
            small_store,
            k=3,
            placement_config=_FORCED_RETENTION,
            trajectory=[],
        )
        standalone = Layer6Retriever(
            small_provider,
            small_store,
            k=3,
            placement_config=_FORCED_RETENTION,
        )
        _assert_matches_layer6(
            retriever, standalone, _pair("beta network routing notes")
        )
        assert retriever.last_current_room is None

    def test_cold_current_room_identity(
        self, small_store: MemoryStore, small_provider: FakeEmbedder
    ) -> None:
        """Single-visit walk: current room is cold, prior undefined."""
        _three_room_fixture(small_store, small_provider)
        retriever = Layer7Retriever(
            small_provider,
            small_store,
            k=3,
            placement_config=_FORCED_RETENTION,
            trajectory=["alpha"],
        )
        standalone = Layer6Retriever(
            small_provider,
            small_store,
            k=3,
            placement_config=_FORCED_RETENTION,
        )
        _assert_matches_layer6(
            retriever, standalone, _pair("alpha storage protocol notes")
        )
        assert retriever.last_current_room == "alpha"

    def test_cold_walk_tail_identity(
        self, small_store: MemoryStore, small_provider: FakeEmbedder
    ) -> None:
        """Walk whose last room has no outgoing edges: identity holds."""
        _three_room_fixture(small_store, small_provider)
        retriever = Layer7Retriever(
            small_provider,
            small_store,
            k=3,
            placement_config=_FORCED_RETENTION,
            trajectory=["alpha", "gamma"],
        )
        standalone = Layer6Retriever(
            small_provider,
            small_store,
            k=3,
            placement_config=_FORCED_RETENTION,
        )
        _assert_matches_layer6(
            retriever, standalone, _pair("gamma visual design notes")
        )
        assert retriever.last_current_room == "gamma"

    @settings(
        max_examples=15, suppress_health_check=[HealthCheck.function_scoped_fixture]
    )
    @given(
        room_spec=st.lists(
            st.tuples(
                st.integers(min_value=0, max_value=2**30),
                st.integers(min_value=2, max_value=3),
            ),
            min_size=2,
            max_size=3,
        ),
    )
    def test_identity_property(
        self, small_store: MemoryStore, room_spec: list[tuple[int, int]]
    ) -> None:
        """Property: with no walk state, Layer 7 == Layer 6 on random
        multi-room stores (disjoint coordinate blocks)."""
        provider = FakeEmbedder(dim=64)

        for room_index, (room_seed, mem_count) in enumerate(room_spec):
            room_id = f"room_{room_index}"
            template = _unit_block(64, room_index)
            contents: list[str] = []
            variants: list[list[float]] = []
            for mem_index in range(mem_count):
                rng = random.Random(room_seed * 1_000_003 + mem_index * 7919 + 1)
                noise = [rng.gauss(0, 1) for _ in range(_BLOCK)]
                start = room_index * _BLOCK
                emb = [0.0] * 64
                for offset in range(_BLOCK):
                    emb[start + offset] = (
                        template[start + offset] + 0.05 * noise[offset]
                    )
                contents.append(f"Room text {room_index} note {mem_index} fact")
                variants.append(normalize_embedding(emb))
            _append_memories(small_store, room_id, template, contents, variants)

        retriever = Layer7Retriever(
            provider,
            small_store,
            k=2,
            placement_config=_FORCED_RETENTION,
        )
        standalone = Layer6Retriever(
            provider,
            small_store,
            k=2,
            placement_config=_FORCED_RETENTION,
        )
        _assert_matches_layer6(
            retriever, standalone, _pair("probe question for retrieval")
        )


# ---------------------------------------------------------------------------
# Warm trajectory — boosts, breakdowns, no new hits
# ---------------------------------------------------------------------------


class TestWarmTrajectory:
    """Warm current room: λ-weighted prior boost per hit room."""

    def test_self_transition_boost_recorded(
        self, small_store: MemoryStore, small_provider: FakeEmbedder
    ) -> None:
        """Every alpha hit gets exactly ``λ * P(alpha | alpha)``.

        Walk ``["alpha", "alpha", "beta", "alpha", "alpha"]``: edges
        alpha to alpha (2), alpha to beta (1), beta to alpha (1);
        current room alpha, ``P(alpha | alpha) = 2/3``.  The alpha
        query routes to room alpha, so every hit receives a uniform
        boost (order preserved by the uniform shift).
        """
        _three_room_fixture(small_store, small_provider)
        retriever = Layer7Retriever(
            small_provider,
            small_store,
            TrajectoryConfig(prior_weight=0.3),
            k=5,
            placement_config=_FORCED_RETENTION,
            trajectory=["alpha", "alpha", "beta", "alpha", "alpha"],
        )

        pair = _pair("alpha storage protocol notes")
        hits = retriever(pair)
        assert hits, "expected at least one hit"
        rooms = set(_rooms_in_hit_order(small_store, hits))
        assert rooms == {"alpha"}

        expected_probability = 2 / 3
        expected_boost = 0.3 * expected_probability
        for hit in hits:
            breakdown = retriever.last_trajectory.get(hit.memory_id)
            assert breakdown is not None, "every hit must carry a breakdown"
            assert breakdown.prior_probability == pytest.approx(
                expected_probability, abs=1e-12
            )
            assert breakdown.boost == pytest.approx(expected_boost, abs=1e-12)
            assert breakdown.total == pytest.approx(
                breakdown.base_score + breakdown.boost, abs=1e-12
            )
            assert hit.score == pytest.approx(breakdown.total, abs=1e-12)

    def test_zero_probability_room_unboosted(
        self, small_store: MemoryStore, small_provider: FakeEmbedder
    ) -> None:
        """Hits in rooms outside the current room's distribution get 0.

        Walk ``["alpha", "beta", "beta"]``: edges alpha to beta and
        beta to beta (self-transition); current room beta with
        ``P(beta | beta) = 1.0``.  The query routes to room alpha,
        where ``P(alpha | beta) = 0`` — boosts vanish and adjusted
        scores equal base scores, but breakdowns are still recorded.
        """
        _three_room_fixture(small_store, small_provider)
        retriever = Layer7Retriever(
            small_provider,
            small_store,
            k=5,
            placement_config=_FORCED_RETENTION,
            trajectory=["alpha", "beta", "beta"],
        )

        pair = _pair("alpha storage protocol notes")
        hits = retriever(pair)
        assert hits
        assert set(_rooms_in_hit_order(small_store, hits)) == {"alpha"}

        for hit in hits:
            breakdown = retriever.last_trajectory[hit.memory_id]
            assert breakdown.prior_probability == 0.0
            assert breakdown.boost == 0.0
            assert breakdown.total == pytest.approx(breakdown.base_score, abs=1e-12)
            assert hit.score == pytest.approx(breakdown.base_score, abs=1e-9)

    def test_no_new_hits_introduced(
        self, small_store: MemoryStore, small_provider: FakeEmbedder
    ) -> None:
        """Layer 7 output ids are always a subset of Layer 6 base ids."""
        _three_room_fixture(small_store, small_provider)
        retriever = Layer7Retriever(
            small_provider,
            small_store,
            k=5,
            placement_config=_FORCED_RETENTION,
            trajectory=["alpha", "alpha", "beta", "alpha", "alpha"],
        )

        pair = _pair("alpha storage protocol notes")
        hits = retriever(pair)
        base_hits = retriever.base(pair, k=5)
        base_ids = {h.memory_id for h in base_hits}
        assert {h.memory_id for h in hits} <= base_ids

    def test_ranks_sequential_descending(
        self, small_store: MemoryStore, small_provider: FakeEmbedder
    ) -> None:
        """Adjusted output is re-ranked 1-based sequential, descending."""
        _three_room_fixture(small_store, small_provider)
        retriever = Layer7Retriever(
            small_provider,
            small_store,
            k=5,
            placement_config=_FORCED_RETENTION,
            trajectory=["alpha", "alpha", "beta", "alpha", "alpha"],
        )
        hits = retriever(_pair("alpha storage protocol notes"))

        assert [h.rank for h in hits] == list(range(1, len(hits) + 1))
        scores = [h.score for h in hits]
        assert scores == sorted(scores, reverse=True)

    def test_last_trajectory_cleared_per_call(
        self, small_store: MemoryStore, small_provider: FakeEmbedder
    ) -> None:
        """A warm call overwrites, an empty- store call clears."""
        _three_room_fixture(small_store, small_provider)
        retriever = Layer7Retriever(
            small_provider,
            small_store,
            k=5,
            placement_config=_FORCED_RETENTION,
            trajectory=["alpha", "alpha", "beta", "alpha", "alpha"],
        )

        pair = _pair("alpha storage protocol notes")
        retriever(pair)
        assert retriever.last_trajectory

        empty_pair = _pair("totally unrelated probe text")
        # Scope to a nonexistent room: base returns nothing, prior
        # record must be cleared even though the walk state is warm.
        scope_ghost: Scope = {"room_id": "ghost"}
        retriever(empty_pair, scope=scope_ghost)
        assert retriever.last_trajectory == {}


# ---------------------------------------------------------------------------
# Scope and no-phantom-hit properties
# ---------------------------------------------------------------------------


class TestScopeSafety:
    """Prior re-weighting cannot break scope isolation."""

    def test_scoped_warm_call_stays_in_scope(
        self, small_store: MemoryStore, small_provider: FakeEmbedder
    ) -> None:
        """Under scope, all hits (re-weighted) remain in the scope room."""
        _three_room_fixture(small_store, small_provider)
        retriever = Layer7Retriever(
            small_provider,
            small_store,
            k=5,
            placement_config=_FORCED_RETENTION,
            trajectory=["gamma", "alpha", "gamma", "alpha"],
        )
        scope: Scope = {"room_id": "alpha"}
        pair = _pair("probe question for retrieval")

        hits = retriever(pair, scope=scope)
        base_hits = retriever.base(pair, k=5, scope=scope)
        base_ids = {h.memory_id for h in base_hits}

        assert {h.memory_id for h in hits} <= base_ids
        for hit in hits:
            mem = small_store.find_memory(hit.memory_id)
            assert mem is not None
            assert mem.room_id == "alpha"
            breakdown = retriever.last_trajectory[hit.memory_id]
            assert breakdown.total == pytest.approx(
                breakdown.base_score + breakdown.boost, abs=1e-12
            )
        assert [h.rank for h in hits] == list(range(1, len(hits) + 1))


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


class TestDeterminism:
    """Same store + same pair + same walk -> identical output; no
    randomness in L7's own math."""

    def _ready_retriever(
        self, small_store: MemoryStore, small_provider: FakeEmbedder
    ) -> tuple[Layer7Retriever, QAPair]:
        _three_room_fixture(small_store, small_provider)
        retriever = Layer7Retriever(
            small_provider,
            small_store,
            TrajectoryConfig(prior_weight=0.3),
            k=3,
            placement_config=_FORCED_RETENTION,
            trajectory=["alpha", "alpha", "beta", "alpha", "alpha"],
        )
        return retriever, _pair("alpha storage protocol notes")

    def test_repeat_calls_identical(
        self, small_store: MemoryStore, small_provider: FakeEmbedder
    ) -> None:
        """Repeated calls on one instance produce the same result."""
        retriever, pair = self._ready_retriever(small_store, small_provider)

        first = retriever(pair)
        priors_first = {
            mem_id: dataclasses.asdict(bd)
            for mem_id, bd in retriever.last_trajectory.items()
        }
        second = retriever(pair)

        assert [h.memory_id for h in first] == [h.memory_id for h in second]
        assert [h.rank for h in first] == [h.rank for h in second]
        for a, b in zip(first, second):
            assert a.score == pytest.approx(b.score, abs=1e-6)
        assert set(priors_first) == set(retriever.last_trajectory)
        for mem_id, bd in priors_first.items():
            # Prior math is clock-free and exact.
            assert (
                retriever.last_trajectory[mem_id].prior_probability
                == (bd["prior_probability"])
            )
            assert retriever.last_trajectory[mem_id].boost == bd["boost"]
            assert retriever.last_trajectory[mem_id].total == pytest.approx(
                bd["total"], abs=1e-6
            )

    def test_two_instances_identical(
        self, small_store: MemoryStore, small_provider: FakeEmbedder
    ) -> None:
        """Separate instances over the same store agree."""
        retriever1, pair = self._ready_retriever(small_store, small_provider)
        retriever2, _ = self._ready_retriever(small_store, small_provider)

        hits_one = retriever1(pair)
        hits_two = retriever2(pair)
        assert [h.memory_id for h in hits_one] == [h.memory_id for h in hits_two]
        assert [h.rank for h in hits_one] == [h.rank for h in hits_two]
        for a, b in zip(hits_one, hits_two):
            assert a.score == pytest.approx(b.score, abs=1e-6)
        assert set(retriever1.last_trajectory) == set(retriever2.last_trajectory)
        for mem_id in retriever1.last_trajectory:
            assert retriever1.last_trajectory[mem_id].prior_probability == (
                retriever2.last_trajectory[mem_id].prior_probability
            )
            assert retriever1.last_trajectory[mem_id].boost == (
                retriever2.last_trajectory[mem_id].boost
            )

    @settings(
        max_examples=15, suppress_health_check=[HealthCheck.function_scoped_fixture]
    )
    @given(
        walk=st.lists(
            st.sampled_from(["alpha", "beta", "gamma"]), min_size=2, max_size=10
        ),
        question=st.sampled_from(
            [
                "alpha storage protocol notes",
                "beta network routing notes",
                "gamma visual design notes",
            ]
        ),
    )
    def test_determinism_property(
        self,
        small_store: MemoryStore,
        small_provider: FakeEmbedder,
        walk: list[str],
        question: str,
    ) -> None:
        """Property: any (store, walk, question) pair is deterministic."""
        _three_room_fixture(small_store, small_provider)
        retriever = Layer7Retriever(
            small_provider,
            small_store,
            k=3,
            placement_config=_FORCED_RETENTION,
            trajectory=walk,
        )

        first = retriever(_pair(question))
        second = retriever(_pair(question))
        # Ids and ranks exact; scores within tolerance (the wrapped
        # Layer 5 reads the wall clock for recency).
        assert [h.memory_id for h in first] == [h.memory_id for h in second]
        assert [h.rank for h in first] == [h.rank for h in second]
        for a, b in zip(first, second):
            assert a.score == pytest.approx(b.score, abs=1e-6)


# ---------------------------------------------------------------------------
# Empty context
# ---------------------------------------------------------------------------


class TestEmptyCases:
    """Empty seeds -> base result unchanged, last_trajectory empty."""

    def test_empty_store(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """Empty store -> empty list, empty last_trajectory."""
        retriever = Layer7Retriever(provider, store, trajectory=["alpha", "beta"])
        hits = retriever(_pair("anything at all"))
        assert hits == []
        assert retriever.last_trajectory == {}

    def test_scope_unknown_room(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Scoped call on a nonexistent room -> empty, empty last_trajectory."""
        retriever = Layer7Retriever(provider, store, k=5, trajectory=["alpha", "beta"])
        scope: Scope = {"room_id": "ghost"}
        hits = retriever(_pair("anything at all"), scope=scope)
        assert hits == []
        assert retriever.last_trajectory == {}


# ---------------------------------------------------------------------------
# RetrievalCallable protocol + properties
# ---------------------------------------------------------------------------


class TestRetrievalCallableProtocol:
    """Layer7Retriever conforms to RetrievalCallable."""

    def test_is_callable(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """Layer7Retriever can be used as RetrievalCallable."""
        retriever = Layer7Retriever(provider, store, k=5)
        assert callable(retriever)

    def test_returns_list_of_hits(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Return value is a list of Hit dicts with correct fields."""
        retriever = Layer7Retriever(provider, store, k=5)
        hits = retriever(_pair("cell biology", "biology"))
        assert isinstance(hits, list)
        for hit in hits:
            assert isinstance(hit.memory_id, str)
            assert isinstance(hit.score, float)
            assert isinstance(hit.rank, int)


class TestProperties:
    """Layer7Retriever exposes required properties."""

    def test_model_id(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """model_id returns the provider model id."""
        retriever = Layer7Retriever(provider, store)
        assert retriever.model_id == "fake"

    def test_provider_property(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """provider property returns the same instance."""
        retriever = Layer7Retriever(provider, store)
        assert retriever.provider is provider

    def test_store_property(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """store property returns the same instance."""
        retriever = Layer7Retriever(provider, store)
        assert retriever.store is store

    def test_config_property(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """config property returns the trajectory config."""
        config = TrajectoryConfig(prior_weight=0.5)
        retriever = Layer7Retriever(provider, store, config)
        assert retriever.config is config

    def test_default_config(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """Default TrajectoryConfig is used when None passed."""
        retriever = Layer7Retriever(provider, store)
        assert retriever.config.prior_weight == 0.3

    def test_base_property(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """base property returns the wrapped Layer 6 retriever."""
        retriever = Layer7Retriever(provider, store)
        assert isinstance(retriever.base, Layer6Retriever)
        assert isinstance(retriever.base.base, Layer5Retriever)
        assert isinstance(retriever.base.base.base, Layer4Retriever)


# ---------------------------------------------------------------------------
# Routing latency forwarding
# ---------------------------------------------------------------------------


class TestRoutingLatency:
    """routing_seconds forwarded through the three-wrapper chain."""

    def test_routing_seconds_forwarded(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """routing_seconds reflects Layer 4 routing time."""
        retriever = Layer7Retriever(provider, store, k=5)
        retriever.reset_routing_seconds()

        retriever(_pair("cell biology", "biology"))
        retriever(_pair("cell biology", "biology"))

        assert retriever.routing_seconds > 0.0
        assert retriever.routing_seconds == (retriever.base.base.base.routing_seconds)

    def test_reset_routing_seconds(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """reset_routing_seconds zeroes the forwarded accumulator."""
        retriever = Layer7Retriever(provider, store, k=5)
        retriever.base.base.base.routing_seconds = 1.5
        retriever.reset_routing_seconds()
        assert retriever.routing_seconds == 0.0


# ---------------------------------------------------------------------------
# K override
# ---------------------------------------------------------------------------


def _ingest_texts(
    store: MemoryStore,
    provider: FakeEmbedder,
    contents: list[str],
    room_id: str = "eval",
) -> list[str]:
    """Ingest FakeEmbedder-embedded memories (room centroid = first text)."""
    embeddings = provider.embed(contents)
    return _append_memories(store, room_id, embeddings[0], contents, embeddings)


class TestKOverride:
    """Default k and per-call k override (Layer 7 adds no hits)."""

    def test_default_k(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """Constructor k bounds the hit count (prior adds nothing)."""
        _ingest_texts(
            store,
            provider,
            [
                "The mitochondria is the powerhouse of the cell",
                "Photosynthesis converts light energy to chemical energy",
            ],
        )
        retriever = Layer7Retriever(
            provider,
            store,
            k=1,
            placement_config=_FORCED_RETENTION,
            trajectory=["eval", "eval"],
        )
        hits = retriever(
            _pair("The mitochondria is the powerhouse of the cell", "mitochondria")
        )
        assert len(hits) <= 1

    def test_per_call_k(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """Per-call k overrides constructor k."""
        _ingest_texts(
            store,
            provider,
            [
                "The mitochondria is the powerhouse of the cell",
                "Photosynthesis converts light energy to chemical energy",
            ],
        )
        retriever = Layer7Retriever(
            provider,
            store,
            k=1,
            placement_config=_FORCED_RETENTION,
            trajectory=["eval", "eval"],
        )
        hits = retriever(
            _pair("The mitochondria is the powerhouse of the cell", "mitochondria"),
            k=5,
        )
        assert 1 <= len(hits) <= 5


# ---------------------------------------------------------------------------
# batch_eval integration
# ---------------------------------------------------------------------------


class TestBatchEvalIntegration:
    """Layer7Retriever works with batch_eval."""

    def test_batch_eval_runs(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """batch_eval completes and returns a valid report."""
        retriever = Layer7Retriever(provider, store, k=5, trajectory=["eval", "eval"])

        pairs: list[QAPair] = [
            _pair("mitochondria", "powerhouse"),
            _pair("photosynthesis", "light energy"),
        ]

        report = batch_eval(pairs, retriever, k=5)
        assert isinstance(report, MetricReport)
        assert len(report.timings) == 2
        # Routing seconds forwarded from the wrapped chain.
        assert retriever.routing_seconds > 0.0


# ---------------------------------------------------------------------------
# Runner integration
# ---------------------------------------------------------------------------


class TestRunnerIntegration:
    """Layer7Retriever is registered in the runner."""

    def test_layer7_in_runner_registry(self) -> None:
        """Layer7Retriever is registered under 'layer7'."""
        from eval.run_eval import _VARIANT_REGISTRY

        assert "layer7" in _VARIANT_REGISTRY
        assert _VARIANT_REGISTRY["layer7"] is Layer7Retriever

    def test_runner_writes_layer7_row(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Full CLI run with --variant layer7 writes a results row."""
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
                "layer7",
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

        # Data row with layer7 variant.
        data_rows = [
            line
            for line in content.strip().splitlines()
            if line.startswith("|") and "recall" not in line and "----" not in line
        ]
        assert len(data_rows) == 1
        assert "| layer7 " in data_rows[0]
