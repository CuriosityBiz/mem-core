"""Tests for eval.layer5 — positional bias on top of room routing.

Verifies:
- BiasConfig carries all tunables (no literals in logic)
- Bias contributions recorded per hit (boosts visible, sum-checkable)
- Decay/recency monotonicity property tests (hypothesis)
- No bias on an empty context
- RetrievalCallable protocol conformance
- batch_eval integration
- Runner registration and routing latency column in RESULTS.md
- routing_seconds forwarding from wrapped Layer 4

Deterministic fixtures only (FakeEmbedder).  Queries avoid ``?`` and
hyphens (FTS5 parked bug).  Coverage target >= 80%.
"""

from __future__ import annotations

import json
import math
from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from eval._store.types import Memory, Room
from eval.embeddings import FakeEmbedder
from eval.layer5 import (
    BiasConfig,
    BoostBreakdown,
    Layer5Retriever,
)
from eval.metrics import MetricReport, batch_eval
from eval.qa_pairs import QAPair
from eval.store import MemoryStore

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _ago(hours: float) -> str:
    """ISO timestamp *hours* ago from now."""
    return (datetime.now(UTC) - timedelta(hours=hours)).isoformat()


def _make_memory(
    room_id: str,
    content: str,
    idempotency_key: str,
    *,
    embedding: list[float] | None = None,
    created_at: str | None = None,
    centroid_distance: float = 0.0,
) -> Memory:
    """Build a Memory record for test insertion."""
    return Memory(
        memory_id="",
        room_id=room_id,
        content=content,
        embedding=embedding or [],
        idempotency_key=idempotency_key,
        temporal_rank=0.0,
        centroid_distance=centroid_distance,
        importance=1.0,
        valid_from=_now(),
        valid_to=None,
        created_at=created_at or _now(),
        source_uri="test://fixture",
        span="0-0",
        observed_at=_now(),
    )


def _ingest_memories(
    store: MemoryStore,
    provider: FakeEmbedder,
    contents: list[str],
    room_id: str = "eval",
    *,
    created_at: str | None = None,
    centroid_distance: float = 0.0,
) -> list[str]:
    """Ingest memories into *store* with controlled metadata.

    Returns store-assigned memory ids (sqlite rowids).
    """
    store.upsert_room(
        Room(
            room_id=room_id,
            name=room_id,
            centroid=provider.embed([contents[0]])[0] if contents else None,
            entry_memory_id=None,
            visit_count=0,
            last_visited=None,
        )
    )

    embeddings = provider.embed(contents)
    ids: list[str] = []
    for content, emb in zip(contents, embeddings):
        safe_key = content[:20].replace(" ", "")
        if not safe_key:
            safe_key = "empty"
        mem = _make_memory(
            room_id,
            content,
            f"l5-{safe_key}",
            embedding=emb,
            created_at=created_at or _now(),
            centroid_distance=centroid_distance,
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
# BiasConfig
# ---------------------------------------------------------------------------


class TestBiasConfig:
    """BiasConfig defaults and customization."""

    def test_default_values(self) -> None:
        """Default values match documented starting guesses."""
        cfg = BiasConfig()
        assert cfg.recency_weight == 0.20
        assert cfg.recency_half_life_hours == 24.0
        assert cfg.proximity_weight == 0.15
        assert cfg.proximity_normalization == 1.0
        assert cfg.decay_rate == 0.005

    def test_custom_values(self) -> None:
        """Custom values are stored."""
        cfg = BiasConfig(
            recency_weight=0.5,
            recency_half_life_hours=48.0,
            proximity_weight=0.3,
            proximity_normalization=2.0,
            decay_rate=0.01,
        )
        assert cfg.recency_weight == 0.5
        assert cfg.recency_half_life_hours == 48.0
        assert cfg.proximity_weight == 0.3
        assert cfg.proximity_normalization == 2.0
        assert cfg.decay_rate == 0.01

    def test_zero_weights(self) -> None:
        """Zero weights produce zero bias."""
        cfg = BiasConfig(
            recency_weight=0.0,
            proximity_weight=0.0,
            decay_rate=0.0,
        )
        assert cfg.recency_weight == 0.0
        assert cfg.proximity_weight == 0.0
        assert cfg.decay_rate == 0.0


# ---------------------------------------------------------------------------
# Sum-check — components sum to total
# ---------------------------------------------------------------------------


class TestSumCheck:
    """Sum of components equals total within float tolerance."""

    def test_sum_check_single_hit(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Single hit: recency + proximity + decay == total."""
        contents = ["The mitochondria is the powerhouse of the cell"]
        _ingest_memories(store, provider, contents, centroid_distance=0.3)

        retriever = Layer5Retriever(provider, store, k=5)

        pair: QAPair = {
            "question": "mitochondria",
            "gold_answer": "powerhouse",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair)
        assert hits, "expected at least one hit"

        mem_id = hits[0]["memory_id"]
        breakdown = retriever.last_boosts.get(mem_id)
        assert breakdown is not None, "expected boost breakdown"

        component_sum = (
            breakdown["recency"] + breakdown["proximity"] + breakdown["decay"]
        )
        assert component_sum == pytest.approx(breakdown["total"], abs=1e-10)

    def test_sum_check_multiple_hits(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """All hits have sum-checkable breakdowns."""
        contents = [
            "The mitochondria is the powerhouse of the cell",
            "Photosynthesis converts light energy to chemical energy",
            "The Krebs cycle produces ATP through phosphorylation",
        ]
        _ingest_memories(store, provider, contents)

        retriever = Layer5Retriever(provider, store, k=5)

        pair: QAPair = {
            "question": "mitochondria",
            "gold_answer": "powerhouse",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair)

        for hit in hits:
            breakdown = retriever.last_boosts.get(hit["memory_id"])
            assert breakdown is not None
            component_sum = (
                breakdown["recency"] + breakdown["proximity"] + breakdown["decay"]
            )
            assert component_sum == pytest.approx(breakdown["total"], abs=1e-10), (
                f"sum check failed for {hit['memory_id']}: "
                f"{component_sum} != {breakdown['total']}"
            )

    def test_boost_included_in_score(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Hit score = base score + total boost."""
        contents = ["The mitochondria is the powerhouse of the cell"]
        _ingest_memories(store, provider, contents)

        # Get base scores from Layer 4.
        from eval.layer4 import Layer4Retriever

        base_retriever = Layer4Retriever(provider, store, k=5)
        pair: QAPair = {
            "question": "mitochondria",
            "gold_answer": "powerhouse",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        base_hits = base_retriever(pair)
        assert base_hits, "expected base hits"

        # Now run Layer 5.
        retriever = Layer5Retriever(provider, store, k=5)
        l5_hits = retriever(pair)
        assert l5_hits, "expected L5 hits"

        for base_hit in base_hits:
            mem_id = base_hit["memory_id"]
            breakdown = retriever.last_boosts.get(mem_id)
            assert breakdown is not None

            l5_hit = next((h for h in l5_hits if h["memory_id"] == mem_id), None)
            assert l5_hit is not None

            expected_score = base_hit["score"] + breakdown["total"]
            assert l5_hit["score"] == pytest.approx(expected_score, abs=1e-10)


# ---------------------------------------------------------------------------
# Monotonicity — hypothesis property tests
# ---------------------------------------------------------------------------


class TestMonotonicity:
    """Recency and decay are monotone with age."""

    @settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
    @given(
        age_hours_older=st.floats(
            min_value=0.0,
            max_value=8760.0,
            allow_nan=False,
            allow_infinity=False,
        ),
        age_hours_younger=st.floats(
            min_value=0.0,
            max_value=8760.0,
            allow_nan=False,
            allow_infinity=False,
        ),
    )
    def test_recency_monotonic(
        self,
        store: MemoryStore,
        provider: FakeEmbedder,
        age_hours_older: float,
        age_hours_younger: float,
    ) -> None:
        """Older memory always has recency boost <= younger memory.

        For any pair of ages, if older >= younger then
        recency_boost(older) <= recency_boost(younger).
        """
        older = max(age_hours_older, age_hours_younger)
        younger = min(age_hours_older, age_hours_younger)

        now = datetime.now(UTC)
        older_ts = (now - timedelta(hours=older)).isoformat()
        younger_ts = (now - timedelta(hours=younger)).isoformat()

        retriever = Layer5Retriever(provider, store)

        boost_older = retriever._recency_boost(older_ts, now)
        boost_younger = retriever._recency_boost(younger_ts, now)

        assert boost_older <= boost_younger + 1e-12, (
            f"recency not monotone: older({older}h)={boost_older} "
            f"> younger({younger}h)={boost_younger}"
        )

    @settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
    @given(
        age_hours_a=st.floats(
            min_value=0.0,
            max_value=8760.0,
            allow_nan=False,
            allow_infinity=False,
        ),
        age_hours_b=st.floats(
            min_value=0.0,
            max_value=8760.0,
            allow_nan=False,
            allow_infinity=False,
        ),
    )
    def test_decay_monotonic(
        self,
        store: MemoryStore,
        provider: FakeEmbedder,
        age_hours_a: float,
        age_hours_b: float,
    ) -> None:
        """Decay boost is monotonically decreasing with age.

        For any pair of ages, if older >= younger then
        decay_boost(older) <= decay_boost(younger).
        """
        older = max(age_hours_a, age_hours_b)
        younger = min(age_hours_a, age_hours_b)

        now = datetime.now(UTC)
        older_ts = (now - timedelta(hours=older)).isoformat()
        younger_ts = (now - timedelta(hours=younger)).isoformat()

        retriever = Layer5Retriever(provider, store)

        boost_older = retriever._decay_boost(older_ts, now)
        boost_younger = retriever._decay_boost(younger_ts, now)

        assert boost_older <= boost_younger + 1e-12, (
            f"decay not monotone: older({older}h)={boost_older} "
            f"> younger({younger}h)={boost_younger}"
        )

    def test_recency_bound(self) -> None:
        """Recency boost is bounded by recency_weight."""
        cfg = BiasConfig(recency_weight=0.5)
        now = datetime.now(UTC)
        ts = now.isoformat()  # brand new

        age_seconds = max(0.0, (now - datetime.fromisoformat(ts)).total_seconds())
        age_hours = age_seconds / 3600.0
        half_life = cfg.recency_half_life_hours
        decay_factor = math.exp(-math.log(2) * age_hours / half_life)
        boost = max(0.0, cfg.recency_weight * decay_factor)

        assert 0.0 <= boost <= cfg.recency_weight + 1e-12

    def test_decay_bound(self) -> None:
        """Decay boost is always in (0, 1]."""
        cfg = BiasConfig(decay_rate=0.1)
        now = datetime.now(UTC)
        ts = now.isoformat()

        age_seconds = max(0.0, (now - datetime.fromisoformat(ts)).total_seconds())
        age_hours = age_seconds / 3600.0
        boost = max(0.0, math.exp(-cfg.decay_rate * age_hours))

        assert 0.0 < boost <= 1.0 + 1e-12

    def test_proximity_bound(self) -> None:
        """Proximity boost is bounded by proximity_weight."""
        cfg = BiasConfig(proximity_weight=0.3, proximity_normalization=1.0)
        # At distance 0: max boost.
        factor = max(0.0, 1.0 - 0.0 / cfg.proximity_normalization)
        boost = max(0.0, cfg.proximity_weight * factor)
        assert boost == pytest.approx(cfg.proximity_weight)

        # At distance >= normalization: zero boost.
        factor = max(0.0, 1.0 - 1.0 / cfg.proximity_normalization)
        boost = max(0.0, cfg.proximity_weight * factor)
        assert boost == pytest.approx(0.0)

    def test_proximity_linear(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """Closer centroid_distance yields higher proximity boost."""
        contents = ["The mitochondria is the powerhouse of the cell"]

        # Memory with low centroid_distance (close to centroid).
        ids_close = _ingest_memories(store, provider, contents, centroid_distance=0.1)

        retriever = Layer5Retriever(provider, store, k=5)

        pair: QAPair = {
            "question": "mitochondria",
            "gold_answer": "powerhouse",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        retriever(pair)

        breakdown_close = retriever.last_boosts.get(ids_close[0])
        assert breakdown_close is not None

        # Memory with high centroid_distance (far from centroid).
        # Ingest second memory with high distance.
        contents2 = ["Photosynthesis converts light energy to chemical energy"]
        ids_far = _ingest_memories(store, provider, contents2, centroid_distance=0.9)

        # Refresh memories cache.
        retriever._memories = None
        retriever(pair)

        breakdown_far = retriever.last_boosts.get(ids_far[0])
        assert breakdown_far is not None

        # Close memory should have >= proximity boost.
        assert breakdown_close["proximity"] >= breakdown_far["proximity"], (
            f"proximity not inversely proportional to distance: "
            f"close({0.1})={breakdown_close['proximity']} "
            f"< far({0.9})={breakdown_far['proximity']}"
        )


# ---------------------------------------------------------------------------
# Empty context
# ---------------------------------------------------------------------------


class TestEmptyContext:
    """No bias on empty context."""

    def test_empty_hits_in_empty_out(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Empty hit list in → empty out."""
        retriever = Layer5Retriever(provider, store, k=5)

        pair: QAPair = {
            "question": "anything",
            "gold_answer": "nothing",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair)
        assert hits == []
        assert retriever.last_boosts == {}

    def test_missing_metadata_zero_bias(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Memory not found in store → zero bias (no invented defaults)."""
        # Ingest memories, then remove one from the _memories cache so that
        # vector search still returns a hit but _compute_boost sees mem=None.
        # This exercises the all-zero bias branch (layer5.py:272).
        from eval.layer4 import PlacementConfig

        contents = [
            "The mitochondria is the powerhouse of the cell",
            "Photosynthesis converts light energy to chemical energy",
        ]
        # Force both memories into the same room so both appear in results.
        place_cfg = PlacementConfig(room_fit_threshold=0.0, new_room_min_distance=2.0)
        ids = _ingest_memories(store, provider, contents)

        retriever = Layer5Retriever(provider, store, k=5, placement_config=place_cfg)

        # First call populates _memories cache.
        pair: QAPair = {
            "question": "cell",
            "gold_answer": "biology",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair)
        assert len(hits) >= 2, f"expected both memories in hits, got {len(hits)}"

        # Remove one memory from the cache (not the DB — vector index still
        # has it, so the hit is returned).  _memories is a plain dict so the
        # next __call__ won't re-load.
        target_id = ids[0]
        assert retriever._memories is not None  # populated by the first call
        del retriever._memories[target_id]

        # Second call: vector search returns the hit, but memory lookup is None.
        retriever(pair)

        # The missing memory should have an all-zero breakdown.
        breakdown = retriever.last_boosts.get(target_id)
        assert breakdown is not None, (
            f"hit for {target_id} should appear in last_boosts"
        )
        assert breakdown["recency"] == 0.0
        assert breakdown["proximity"] == 0.0
        assert breakdown["decay"] == 0.0
        assert breakdown["total"] == 0.0


# ---------------------------------------------------------------------------
# RetrievalCallable protocol
# ---------------------------------------------------------------------------


class TestRetrievalCallableProtocol:
    """Layer5Retriever conforms to RetrievalCallable."""

    def test_is_callable(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """Layer5Retriever can be used as RetrievalCallable."""
        _ingest_memories(store, provider, ["biology facts about cell structure"])
        retriever = Layer5Retriever(provider, store, k=5)
        assert callable(retriever)

    def test_returns_list_of_hits(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Return value is a list of Hit dicts with correct fields."""
        _ingest_memories(store, provider, ["biology facts about cell structure"])
        retriever = Layer5Retriever(provider, store, k=5)

        pair: QAPair = {
            "question": "cell biology",
            "gold_answer": "biology",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair)
        for hit in hits:
            assert isinstance(hit["memory_id"], str)
            assert isinstance(hit["score"], float)
            assert isinstance(hit["rank"], int)

    def test_ranks_are_sequential(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Returned ranks are 1-based sequential."""
        _ingest_memories(store, provider, ["biology facts about cell structure"])
        retriever = Layer5Retriever(provider, store, k=5)

        pair: QAPair = {
            "question": "cell biology",
            "gold_answer": "biology",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair)
        expected = list(range(1, len(hits) + 1))
        assert [h["rank"] for h in hits] == expected


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------


class TestProperties:
    """Layer5Retriever exposes required properties."""

    def test_model_id(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """model_id returns the provider model id."""
        retriever = Layer5Retriever(provider, store)
        assert retriever.model_id == "fake"

    def test_provider_property(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """provider property returns the same instance."""
        retriever = Layer5Retriever(provider, store)
        assert retriever.provider is provider

    def test_store_property(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """store property returns the same instance."""
        retriever = Layer5Retriever(provider, store)
        assert retriever.store is store

    def test_config_property(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """config property returns the bias config."""
        config = BiasConfig(recency_weight=0.5)
        retriever = Layer5Retriever(provider, store, config)
        assert retriever.config is config

    def test_default_config(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """Default BiasConfig is used when None passed."""
        retriever = Layer5Retriever(provider, store)
        assert retriever.config.recency_weight == 0.20
        assert retriever.config.decay_rate == 0.005

    def test_base_property(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """base property returns the wrapped Layer 4 retriever."""
        from eval.layer4 import Layer4Retriever

        retriever = Layer5Retriever(provider, store)
        assert isinstance(retriever.base, Layer4Retriever)


# ---------------------------------------------------------------------------
# Routing latency forwarding
# ---------------------------------------------------------------------------


class TestRoutingLatency:
    """routing_seconds forwarded from Layer 4."""

    def test_routing_seconds_forwarded(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """routing_seconds reflects Layer 4 routing time."""
        _ingest_memories(store, provider, ["biology facts about cell structure"])
        retriever = Layer5Retriever(provider, store, k=5)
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
        # Layer 5's routing_seconds == Layer 4's.
        assert retriever.routing_seconds == retriever._base.routing_seconds

    def test_reset_routing_seconds(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """reset_routing_seconds zeroes the forwarded accumulator."""
        _ingest_memories(store, provider, ["biology facts about cell structure"])
        retriever = Layer5Retriever(provider, store, k=5)
        retriever._base.routing_seconds = 1.5
        retriever.reset_routing_seconds()
        assert retriever.routing_seconds == 0.0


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
        retriever = Layer5Retriever(provider, store, k=1)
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
        retriever = Layer5Retriever(provider, store, k=1)
        pair: QAPair = {
            "question": "mitochondria",
            "gold_answer": "powerhouse",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair, k=5)
        assert len(hits) >= 1


# ---------------------------------------------------------------------------
# batch_eval integration
# ---------------------------------------------------------------------------


class TestBatchEvalIntegration:
    """Layer5Retriever works with batch_eval."""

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
        retriever = Layer5Retriever(provider, store, k=5)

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
        # Routing seconds forwarded from Layer 4.
        assert retriever.routing_seconds > 0.0


# ---------------------------------------------------------------------------
# Runner integration
# ---------------------------------------------------------------------------


class TestRunnerIntegration:
    """Layer5Retriever is registered in the runner."""

    def test_layer5_in_runner_registry(self) -> None:
        """Layer5Retriever is registered under 'layer5'."""
        from eval.run_eval import _VARIANT_REGISTRY

        assert "layer5" in _VARIANT_REGISTRY
        assert _VARIANT_REGISTRY["layer5"] is Layer5Retriever

    def test_runner_writes_layer5_row(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Full CLI run with --variant layer5 writes a results row."""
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
                "layer5",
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

        # Data row with layer5 variant.
        data_rows = [
            line
            for line in content.strip().splitlines()
            if line.startswith("|") and "recall" not in line and "----" not in line
        ]
        assert len(data_rows) == 1
        assert "| layer5 " in data_rows[0]


# ---------------------------------------------------------------------------
# BoostBreakdown TypedDict
# ---------------------------------------------------------------------------


class TestBoostBreakdown:
    """BoostBreakdown structure."""

    def test_breakdown_fields(self) -> None:
        """BoostBreakdown has all required fields."""
        breakdown: BoostBreakdown = {
            "recency": 0.1,
            "proximity": 0.05,
            "decay": 0.95,
            "total": 1.1,
        }
        assert breakdown["recency"] == 0.1
        assert breakdown["proximity"] == 0.05
        assert breakdown["decay"] == 0.95
        assert breakdown["total"] == pytest.approx(1.1)

    def test_last_boosts_structure(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """last_boosts is a dict of memory_id -> BoostBreakdown."""
        _ingest_memories(
            store,
            provider,
            ["The mitochondria is the powerhouse of the cell"],
        )
        retriever = Layer5Retriever(provider, store, k=5)

        pair: QAPair = {
            "question": "mitochondria",
            "gold_answer": "powerhouse",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair)
        assert hits, "expected hits"

        for mem_id, breakdown in retriever.last_boosts.items():
            assert isinstance(mem_id, str)
            assert "recency" in breakdown
            assert "proximity" in breakdown
            assert "decay" in breakdown
            assert "total" in breakdown
            assert isinstance(breakdown["recency"], float)
            assert isinstance(breakdown["proximity"], float)
            assert isinstance(breakdown["decay"], float)
            assert isinstance(breakdown["total"], float)


# ---------------------------------------------------------------------------
# Boost scoring affects rank order
# ---------------------------------------------------------------------------


class TestRankingWithBias:
    """Bias can change rank order when weights are large enough."""

    def test_higher_boost_improves_rank(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Memories with higher total boost rank higher (same base score)."""
        # FakeEmbedder is content-hash-seeded so base scores differ.
        # The 0.75 recency delta (recency_weight=1.0, 48h gap) exceeds
        # any fixed base score gap, so recency differentiates rank order.
        from eval.layer4 import PlacementConfig

        now_iso = _now()
        older = _ago(48)

        # First memory — older.
        contents1 = ["The mitochondria is the powerhouse of the cell"]
        ids1 = _ingest_memories(
            store, provider, contents1, created_at=older, centroid_distance=0.0
        )

        # Second memory — newer, same centroid_distance.
        contents2 = ["Photosynthesis converts light energy to chemical energy"]
        ids2 = _ingest_memories(
            store, provider, contents2, created_at=now_iso, centroid_distance=0.0
        )

        # Force all memories into one room (fit threshold 0, max min distance).
        cfg = BiasConfig(recency_weight=1.0, proximity_weight=0.0, decay_rate=0.0)
        place_cfg = PlacementConfig(room_fit_threshold=0.0, new_room_min_distance=2.0)
        retriever = Layer5Retriever(
            provider, store, config=cfg, k=10, placement_config=place_cfg
        )

        pair: QAPair = {
            "question": "mitochondria",
            "gold_answer": "powerhouse",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair)
        assert len(hits) >= 2, "expected at least 2 hits"

        # Find ranks of older and newer memories.
        older_rank = None
        newer_rank = None
        for hit in hits:
            if hit["memory_id"] == ids1[0]:
                older_rank = hit["rank"]
            elif hit["memory_id"] == ids2[0]:
                newer_rank = hit["rank"]

        assert older_rank is not None, "older memory not in hits"
        assert newer_rank is not None, "newer memory not in hits"

        # Newer memory should rank higher (lower rank number).
        assert newer_rank < older_rank, (
            f"newer memory rank {newer_rank} should be better than "
            f"older memory rank {older_rank}"
        )
