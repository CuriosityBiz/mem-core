"""Tests for eval.metrics — metric computation.

Hand-computed fixtures verified against standard IR definitions:
- Recall@k = |retrieved ∩ relevant| / |relevant|
- MRR = mean(1 / rank_of_first_relevant)
- Tokens loaded = sum of tiktoken-encoded content
- Latency = wall-clock timing per retrieval call
- Write-path cost = accumulated per variant

Deterministic fixtures only — no real model, no database.
"""

from __future__ import annotations

import time
from collections.abc import Generator

import pytest
import tiktoken
from eval.metrics import (
    DEFAULT_K,
    RetrievalTiming,
    batch_eval,
    first_reciprocal_rank,
    mean_reciprocal_rank,
    recall_at_k,
    reset_write_costs,
    tokens_loaded,
    write_cost,
)
from eval.qa_pairs import QAPair

from tantu_core.types import Hit

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_ENCODER = tiktoken.get_encoding("cl100k_base")

# Three hits: m1 (rank 1), m2 (rank 2), m3 (rank 3)
_HITS_3 = [
    Hit(memory_id="m1", score=0.95, rank=1),
    Hit(memory_id="m2", score=0.80, rank=2),
    Hit(memory_id="m3", score=0.65, rank=3),
]

# Relevant set includes m1 and m3
_RELEVANT_2 = {"m1", "m3"}

# Relevant set includes only m1
_RELEVANT_1 = {"m1"}

# Relevant set with no overlap
_RELEVANT_NONE = {"m9", "m10"}

# ---------------------------------------------------------------------------
# recall_at_k
# ---------------------------------------------------------------------------


def test_recall_at_k_perfect() -> None:
    """All relevant in top-k gives recall 1.0."""
    relevant = {"m1"}
    assert recall_at_k(_HITS_3, relevant, k=3) == 1.0


def test_recall_at_k_both_relevant() -> None:
    """Both relevant ids in top-3 gives recall 1.0."""
    # m1 in top-3, m3 in top-3 — both found
    assert recall_at_k(_HITS_3, _RELEVANT_2, k=3) == 1.0


def test_recall_at_k_partial_2of3() -> None:
    """2 of 3 relevant in top-3 gives recall 2/3."""
    relevant = {"m1", "m2", "m4"}
    assert recall_at_k(_HITS_3, relevant, k=3) == pytest.approx(2 / 3)


def test_recall_at_k_zero() -> None:
    """No overlap gives recall 0.0."""
    assert recall_at_k(_HITS_3, _RELEVANT_NONE, k=3) == 0.0


def test_recall_at_k_strict_default() -> None:
    """Default k=3 is stricter than 5."""
    assert DEFAULT_K == 3


def test_recall_at_k_empty_hits() -> None:
    """Empty hit list gives recall 0.0."""
    assert recall_at_k([], _RELEVANT_1, k=3) == 0.0


def test_recall_at_k_empty_relevant() -> None:
    """Empty relevant set returns 0.0 (nothing to recall)."""
    assert recall_at_k(_HITS_3, set(), k=3) == 0.0


def test_recall_at_k_custom_k() -> None:
    """Configurable k truncates the hit list."""
    # Only m1 in top-1, m3 is at rank 3
    assert recall_at_k(_HITS_3, _RELEVANT_2, k=1) == 0.5
    # m1 and m3 both in top-2? No, m3 is rank 3.
    # Top-2: {m1, m2}. Intersection with {m1, m3} = {m1}.
    assert recall_at_k(_HITS_3, _RELEVANT_2, k=2) == 0.5


def test_recall_at_k_k_larger_than_hits() -> None:
    """k larger than hit list uses all available hits."""
    assert recall_at_k(_HITS_3, _RELEVANT_2, k=10) == 1.0


# ---------------------------------------------------------------------------
# first_reciprocal_rank
# ---------------------------------------------------------------------------


def test_frr_first_hit_relevant() -> None:
    """First hit at rank 1 gives RR = 1.0."""
    assert first_reciprocal_rank(_HITS_3, _RELEVANT_1) == 1.0


def test_frr_second_hit_relevant() -> None:
    """First relevant at rank 2 gives RR = 0.5."""
    relevant = {"m2"}
    assert first_reciprocal_rank(_HITS_3, relevant) == 0.5


def test_frr_third_hit_relevant() -> None:
    """First relevant at rank 3 gives RR = 1/3."""
    relevant = {"m3"}
    assert first_reciprocal_rank(_HITS_3, relevant) == pytest.approx(1 / 3)


def test_frr_no_relevant() -> None:
    """No relevant hit gives RR = 0.0."""
    assert first_reciprocal_rank(_HITS_3, _RELEVANT_NONE) == 0.0


def test_frr_empty_hits() -> None:
    """Empty hit list gives RR = 0.0."""
    assert first_reciprocal_rank([], _RELEVANT_1) == 0.0


def test_frr_mixed_relevant() -> None:
    """Returns RR of the *first* relevant hit, not the best."""
    # m1 (rank 1) and m3 (rank 3) both relevant; first is rank 1
    assert first_reciprocal_rank(_HITS_3, _RELEVANT_2) == 1.0


# ---------------------------------------------------------------------------
# mean_reciprocal_rank
# ---------------------------------------------------------------------------


def test_mrr_single_perfect() -> None:
    """Single query with perfect RR gives MRR 1.0."""
    assert mean_reciprocal_rank([1.0]) == 1.0


def test_mrr_multiple() -> None:
    """Mean of known RR values."""
    # (1.0 + 0.5 + 0.0) / 3 = 0.5
    assert mean_reciprocal_rank([1.0, 0.5, 0.0]) == 0.5


def test_mrr_all_zero() -> None:
    """All zero RR gives MRR 0.0."""
    assert mean_reciprocal_rank([0.0, 0.0, 0.0]) == 0.0


def test_mrr_empty() -> None:
    """Empty list returns 0.0."""
    assert mean_reciprocal_rank([]) == 0.0


def test_mrr_fractions() -> None:
    """MRR with fractional RR values."""
    # (1.0 + 1/3 + 0.5) / 3
    expected = (1.0 + 1 / 3 + 0.5) / 3
    assert mean_reciprocal_rank([1.0, 1 / 3, 0.5]) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# tokens_loaded
# ---------------------------------------------------------------------------


def test_tokens_loaded_single() -> None:
    """Token count of a single string matches tiktoken."""
    text = "hello world"
    expected = len(_ENCODER.encode(text))
    assert tokens_loaded([text]) == expected


def test_tokens_loaded_multiple() -> None:
    """Total tokens is sum of individual token counts."""
    texts = ["hello", "world"]
    expected = len(_ENCODER.encode("hello")) + len(_ENCODER.encode("world"))
    assert tokens_loaded(texts) == expected


def test_tokens_loaded_empty_list() -> None:
    """Empty list returns 0 tokens."""
    assert tokens_loaded([]) == 0


def test_tokens_loaded_empty_string() -> None:
    """List of empty strings returns 0 tokens."""
    assert tokens_loaded(["", ""]) == 0


# ---------------------------------------------------------------------------
# RetrievalTiming
# ---------------------------------------------------------------------------


def test_retrieval_timing_stages() -> None:
    """Timing captures stage latencies in order."""
    t = RetrievalTiming()
    time.sleep(0.01)
    t.mark_routing()
    time.sleep(0.01)
    t.mark_search()
    time.sleep(0.01)
    t.mark_ranking()
    time.sleep(0.01)
    t.finalize()

    assert t.total > 0
    assert t.routing > 0
    assert t.search > t.routing
    assert t.ranking > t.search
    assert t.total >= t.ranking


def test_retrieval_timing_elapsed() -> None:
    """elapsed property returns time since construction."""
    t = RetrievalTiming()
    time.sleep(0.05)
    assert t.elapsed >= 0.04


def test_retrieval_timing_no_intermediate() -> None:
    """Timing works with no intermediate marks."""
    t = RetrievalTiming()
    time.sleep(0.01)
    t.finalize()
    assert t.total > 0
    assert t.routing == 0.0
    assert t.search == 0.0
    assert t.ranking == 0.0


# ---------------------------------------------------------------------------
# WriteCost
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clear_write_costs() -> Generator[None]:
    """Reset write costs before and after each test."""
    reset_write_costs()
    yield
    reset_write_costs()


def test_write_cost_create() -> None:
    """write_cost creates a new entry for a variant."""
    wc = write_cost("test-variant")
    assert wc.variant == "test-variant"
    assert wc.time == 0.0
    assert wc.count == 0


def test_write_cost_accrue() -> None:
    """write_cost with seconds > 0 accrues time and count."""
    write_cost("v1", 0.5)
    write_cost("v1", 0.3)
    wc = write_cost("v1")
    assert wc.time == 0.8
    assert wc.count == 2


def test_write_cost_separate_variants() -> None:
    """Different variants accumulate independently."""
    write_cost("v1", 0.5)
    write_cost("v2", 0.3)
    assert write_cost("v1").time == 0.5
    assert write_cost("v2").time == 0.3


def test_write_cost_reset() -> None:
    """reset_write_costs clears all accumulated costs."""
    write_cost("v1", 1.0)
    reset_write_costs()
    assert write_cost("v1").time == 0.0
    assert write_cost("v1").count == 0


# ---------------------------------------------------------------------------
# batch_eval
# ---------------------------------------------------------------------------


def _make_qa_pair(
    question: str = "test?",
    gold_answer: str = "answer",
    source_chunk_ids: list[str] | None = None,
    ability_tag: str = "information_extraction",
) -> QAPair:
    """Build a QAPair dict for testing."""
    return QAPair(
        question=question,
        gold_answer=gold_answer,
        source_chunk_ids=source_chunk_ids or ["m1"],
        ability_tag=ability_tag,
        answer_model_family="test",
    )


def test_batch_eval_perfect_recall() -> None:
    """Batch eval with all relevant in top-k gives recall 1.0."""
    pairs = [_make_qa_pair(source_chunk_ids=["m1", "m2"])]

    def retrieve(pair: QAPair) -> list[Hit]:
        return [
            Hit(memory_id="m1", score=0.9, rank=1),
            Hit(memory_id="m2", score=0.8, rank=2),
            Hit(memory_id="m3", score=0.5, rank=3),
        ]

    report = batch_eval(pairs, retrieve)
    assert report.recall == 1.0
    assert report.mrr == 1.0
    assert len(report.timings) == 1


def test_batch_eval_partial_recall() -> None:
    """Batch eval with partial recall computes correct fraction."""
    pairs = [_make_qa_pair(source_chunk_ids=["m1", "m3"])]

    def retrieve(pair: QAPair) -> list[Hit]:
        return [
            Hit(memory_id="m1", score=0.9, rank=1),
            Hit(memory_id="m2", score=0.5, rank=2),
            Hit(memory_id="m4", score=0.3, rank=3),
        ]

    report = batch_eval(pairs, retrieve)
    # Top-3: {m1, m2, m4}. Intersection with {m1, m3} = {m1}.
    # Recall = 1/2 = 0.5
    assert report.recall == 0.5
    # First relevant at rank 1, RR = 1.0
    assert report.mrr == 1.0


def test_batch_eval_zero_recall() -> None:
    """Batch eval with no relevant hits gives 0.0 recall and 0.0 MRR."""
    pairs = [_make_qa_pair(source_chunk_ids=["m9", "m10"])]

    def retrieve(pair: QAPair) -> list[Hit]:
        return [
            Hit(memory_id="m1", score=0.9, rank=1),
            Hit(memory_id="m2", score=0.5, rank=2),
        ]

    report = batch_eval(pairs, retrieve)
    assert report.recall == 0.0
    assert report.mrr == 0.0


def test_batch_eval_mrr_rank_2() -> None:
    """MRR correctly handles first relevant at rank > 1."""
    pairs = [_make_qa_pair(source_chunk_ids=["m2"])]

    def retrieve(pair: QAPair) -> list[Hit]:
        return [
            Hit(memory_id="m1", score=0.9, rank=1),
            Hit(memory_id="m2", score=0.8, rank=2),
        ]

    report = batch_eval(pairs, retrieve)
    assert report.mrr == pytest.approx(0.5)


def test_batch_eval_tokens_loaded() -> None:
    """tokens_loaded sums tiktoken counts of retrieved content."""
    pairs = [_make_qa_pair(source_chunk_ids=["m1"])]

    def retrieve(pair: QAPair) -> list[Hit]:
        return [
            Hit(memory_id="m1", score=0.9, rank=1),
            Hit(memory_id="m2", score=0.5, rank=2),
        ]

    content_map = {"m1": "hello world", "m2": "foo bar baz"}
    expected = len(_ENCODER.encode("hello world")) + len(_ENCODER.encode("foo bar baz"))

    report = batch_eval(
        pairs,
        retrieve,
        content_lookup=content_map.get,
    )
    assert report.tokens_loaded == expected


def test_batch_eval_custom_k() -> None:
    """batch_eval respects custom k parameter."""
    pairs = [_make_qa_pair(source_chunk_ids=["m1", "m3"])]

    def retrieve(pair: QAPair) -> list[Hit]:
        return [
            Hit(memory_id="m1", score=0.9, rank=1),
            Hit(memory_id="m2", score=0.8, rank=2),
            Hit(memory_id="m3", score=0.6, rank=3),
        ]

    # k=1: only m1 in top-1. Intersection with {m1, m3} = {m1}.
    report1 = batch_eval(pairs, retrieve, k=1)
    assert report1.recall == 0.5

    # k=3: m1 and m3 in top-3. Full recall.
    report3 = batch_eval(pairs, retrieve, k=3)
    assert report3.recall == 1.0


def test_batch_eval_write_costs() -> None:
    """Write costs are captured in the report."""
    pairs = [_make_qa_pair(source_chunk_ids=["m1"])]

    # Pre-accumulate some write costs
    write_cost("vec", 0.1)
    write_cost("lexical", 0.05)

    def retrieve(pair: QAPair) -> list[Hit]:
        return [Hit(memory_id="m1", score=0.9, rank=1)]

    report = batch_eval(pairs, retrieve)
    assert "vec" in report.write_costs
    assert "lexical" in report.write_costs
    assert report.write_costs["vec"].time == 0.1


def test_batch_eval_multiple_queries() -> None:
    """Aggregated metrics across multiple queries are correct."""
    pairs = [
        _make_qa_pair(source_chunk_ids=["m1"]),  # perfect
        _make_qa_pair(source_chunk_ids=["m2"]),  # partial
    ]

    def retrieve(pair: QAPair) -> list[Hit]:
        if pair["source_chunk_ids"] == ["m1"]:
            return [
                Hit(memory_id="m1", score=0.9, rank=1),
                Hit(memory_id="m3", score=0.5, rank=2),
            ]
        else:
            return [
                Hit(memory_id="m1", score=0.9, rank=1),
                Hit(memory_id="m2", score=0.8, rank=2),
            ]

    report = batch_eval(pairs, retrieve)
    # Query 1: recall@3 = 1/1 = 1.0, RR = 1.0
    # Query 2: recall@3 = 1/1 = 1.0, RR = 0.5 (m2 at rank 2)
    # Mean recall = (1.0 + 1.0) / 2 = 1.0
    # MRR = (1.0 + 0.5) / 2 = 0.75
    assert report.recall == 1.0
    assert report.mrr == 0.75
    assert len(report.timings) == 2


def test_batch_eval_per_ability() -> None:
    """per_ability breaks down metrics by ability tag."""

    def retrieve(pair: QAPair) -> list[Hit]:
        return [Hit(memory_id="m1", score=0.9, rank=1)]

    pairs = [
        _make_qa_pair(
            source_chunk_ids=["m1"],
            ability_tag="information_extraction",
        ),
        _make_qa_pair(
            source_chunk_ids=["m2"],  # m1 retrieved, m2 not in top-1
            ability_tag="temporal_reasoning",
        ),
    ]

    report = batch_eval(pairs, retrieve, k=1)
    assert "information_extraction" in report.per_ability
    assert "temporal_reasoning" in report.per_ability
    # information_extraction: m1 in top-1, recall = 1.0
    assert report.per_ability["information_extraction"].recall == 1.0
    # temporal_reasoning: m2 not in top-1, recall = 0.0
    assert report.per_ability["temporal_reasoning"].recall == 0.0


def test_batch_eval_empty_pairs() -> None:
    """Empty pair list produces zero metrics."""
    report = batch_eval([], lambda p: [])
    assert report.recall == 0.0
    assert report.mrr == 0.0
    assert report.tokens_loaded == 0
    assert len(report.timings) == 0


def test_batch_eval_empty_hits() -> None:
    """Retrieve function returning empty hits gives zero metrics."""

    def retrieve(pair: QAPair) -> list[Hit]:
        return []

    pairs = [_make_qa_pair(source_chunk_ids=["m1"])]
    report = batch_eval(pairs, retrieve)
    assert report.recall == 0.0
    assert report.mrr == 0.0


# ---------------------------------------------------------------------------
# Abstention metrics (segment 1.20)
# ---------------------------------------------------------------------------


def _make_abstention_pair(
    source_chunk_ids: list[str] | None = None,
) -> QAPair:
    """Build an abstention-type QAPair for testing."""
    return QAPair(
        question="abstain?",
        gold_answer="n/a",
        source_chunk_ids=source_chunk_ids or ["m99"],  # won't be retrieved
        ability_tag="abstention",
        answer_model_family="test",
    )


def test_abstention_no_refuting_hit_bucket_recall_1() -> None:
    """Abstention + no evidence retrieved → bucket recall = 1.0 (correct abstention)."""
    pairs = [_make_abstention_pair(source_chunk_ids=["m99"])]

    def retrieve(pair: QAPair) -> list[Hit]:
        return [
            Hit(memory_id="m1", score=0.9, rank=1),
        ]  # m99 not in hits

    report = batch_eval(pairs, retrieve)
    # abstention: recall_at_k(m99 in top-1) = 0 → inverted = 1.0
    assert report.per_ability["abstention"].recall == pytest.approx(1.0)
    # MRR: first_reciprocal_rank(m99) = 0 → inverted = 1.0
    assert report.per_ability["abstention"].mrr == pytest.approx(1.0)


def test_abstention_all_refuting_hit_bucket_recall_0() -> None:
    """Abstention + all evidence retrieved → bucket recall = 0.0 (failed to abstain)."""
    pairs = [_make_abstention_pair(source_chunk_ids=["m1"])]

    def retrieve(pair: QAPair) -> list[Hit]:
        return [
            Hit(memory_id="m1", score=0.9, rank=1),
        ]

    report = batch_eval(pairs, retrieve)
    # abstention: recall_at_k(m1 in top-1) = 1.0 → inverted = 0.0
    assert report.per_ability["abstention"].recall == pytest.approx(0.0)
    # MRR: first relevant at rank 1, RR=1.0 → inverted = 0.0
    assert report.per_ability["abstention"].mrr == pytest.approx(0.0)


def test_abstention_partial_bucket_recall() -> None:
    """Abstention + partial hit → bucket recall = 1 - fraction."""
    pairs = [_make_abstention_pair(source_chunk_ids=["m1", "m2"])]

    def retrieve(pair: QAPair) -> list[Hit]:
        return [
            Hit(memory_id="m1", score=0.9, rank=1),  # only 1 of 2 relevant
            Hit(memory_id="m3", score=0.5, rank=2),
        ]

    report = batch_eval(pairs, retrieve)
    # recall_at_k = 1/2 = 0.5 → inverted = 0.5
    assert report.per_ability["abstention"].recall == pytest.approx(0.5)
    # RR = 1.0 (m1 at rank 1) → inverted = 0.0
    assert report.per_ability["abstention"].mrr == pytest.approx(0.0)


def test_abstention_mrr_inversion() -> None:
    """Abstention MRR inversion: RR at rank 2 → inverted MRR."""
    pairs = [_make_abstention_pair(source_chunk_ids=["m2"])]

    def retrieve(pair: QAPair) -> list[Hit]:
        return [
            Hit(memory_id="m1", score=0.9, rank=1),
            Hit(memory_id="m2", score=0.8, rank=2),
        ]

    report = batch_eval(pairs, retrieve)
    # RR = 0.5 (m2 at rank 2) → inverted = 0.5
    assert report.per_ability["abstention"].mrr == pytest.approx(0.5)


def test_abstention_excluded_from_global_recall() -> None:
    """Abstention pairs excluded from global recall/mrr.

    Fixture: 1 abstention pair + 2 normal pairs.
    Global recall computed from the 2 normal pairs only.
    Abstention bucket has its own (inverted) value.
    """
    pairs = [
        _make_qa_pair(source_chunk_ids=["m1"]),  # normal, perfect recall
        _make_abstention_pair(source_chunk_ids=["m99"]),  # abstention, no hit
        _make_qa_pair(source_chunk_ids=["m2"]),  # normal, recall 0
    ]

    def retrieve(pair: QAPair) -> list[Hit]:
        if pair["source_chunk_ids"] == ["m1"]:
            return [Hit(memory_id="m1", score=0.9, rank=1)]
        elif pair["ability_tag"] == "abstention":
            return [Hit(memory_id="m3", score=0.5, rank=1)]  # no gold
        else:
            return [Hit(memory_id="m4", score=0.5, rank=1)]  # no gold (m2)

    report = batch_eval(pairs, retrieve)

    # Global: only the 2 normal pairs count.
    # Normal pair 1: recall = 1.0, RR = 1.0.
    # Normal pair 2: recall = 0.0, RR = 0.0.
    # Global recall = (1.0 + 0.0) / 2 = 0.5
    assert report.recall == pytest.approx(0.5)
    # Global MRR = (1.0 + 0.0) / 2 = 0.5
    assert report.mrr == pytest.approx(0.5)

    # Abstention bucket: recall inverted.
    # abstention pair: recall_at_k(m99) = 0 → inverted = 1.0
    assert report.per_ability["abstention"].recall == pytest.approx(1.0)
    # MRR inverted: RR=0 → inverted=1.0
    assert report.per_ability["abstention"].mrr == pytest.approx(1.0)


def test_abstention_tokens_and_timings_included() -> None:
    """Tokens and timings include abstention pairs (cost is real)."""
    pairs = [
        _make_qa_pair(source_chunk_ids=["m1"]),
        _make_abstention_pair(source_chunk_ids=["m99"]),
    ]

    def retrieve(pair: QAPair) -> list[Hit]:
        if pair["ability_tag"] == "abstention":
            return [Hit(memory_id="m4", score=0.5, rank=1)]
        return [Hit(memory_id="m1", score=0.9, rank=1)]

    content_map = {"m1": "hello", "m4": "world world world"}

    report = batch_eval(
        pairs,
        retrieve,
        content_lookup=content_map.get,
    )

    # Both pairs' hits counted in tokens.
    tokens_normal = len(_ENCODER.encode("hello"))
    tokens_abstention = len(_ENCODER.encode("world world world"))
    assert report.tokens_loaded == tokens_normal + tokens_abstention

    # Both pairs have timings.
    assert len(report.timings) == 2


def test_no_abstention_pairs_unchanged_global() -> None:
    """Without abstention pairs, global recall is unchanged (all pairs)."""
    pairs = [
        _make_qa_pair(source_chunk_ids=["m1"]),
        _make_qa_pair(source_chunk_ids=["m2"]),
    ]

    def retrieve(pair: QAPair) -> list[Hit]:
        return [Hit(memory_id=pair["source_chunk_ids"][0], score=0.9, rank=1)]

    report = batch_eval(pairs, retrieve)
    # Both pairs hit their own chunk.
    assert report.recall == pytest.approx(1.0)
    assert report.mrr == pytest.approx(1.0)
    # No abstention bucket.
    assert "abstention" not in report.per_ability
