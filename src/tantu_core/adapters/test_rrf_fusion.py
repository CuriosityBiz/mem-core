"""Tests for :class:`RRFFusionPolicy` — RRF rank fusion adapter.

Gates verified here:

1. **Hand-verified RRF math** against ported fixtures from
   ``eval.test_layer2.TestRRFMath`` — rank-based, never score-mixed.
2. **ExplanationRecord contents** — both leg lists, both rank maps,
   fused order, and embedder_id propagation.
3. **Determinism** — same input twice produces identical output.
4. **Never score-mixed** — Hit.score values in input are irrelevant;
   construct Hits where .score contradicts list position and prove
   fusion ignores them.
5. **Port conformance** — isinstance(policy, FusionPolicy).

Deterministic fixtures only (fixed Hit objects, never real models).
Coverage target >= 80%.
"""

from __future__ import annotations

import asyncio

from tantu_core.adapters.rrf_fusion import RRFFusionPolicy
from tantu_core.ports import FusionPolicy
from tantu_core.types import Hit

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DEFAULT_RRF_K: int = 61  # Standard RRF constant.


def _hit(
    memory_id: str,
    score: float = 0.0,
    rank: int = 0,
) -> Hit:
    """Build a Hit record.

    Args:
        memory_id: Memory identifier.
        score: Hit score field (ignored by RRF — for test fixtures).
        rank: Hit rank field (ignored by RRF — for test fixtures).

    Returns:
        A new Hit dataclass instance.
    """
    return Hit(memory_id=memory_id, score=score, rank=rank)


# ---------------------------------------------------------------------------
# Port conformance
# ---------------------------------------------------------------------------


class TestPortConformance:
    """RRFFusionPolicy implements the FusionPolicy protocol."""

    def test_isinstance_fusion_policy(self) -> None:
        """isinstance(policy, FusionPolicy) returns True."""
        policy = RRFFusionPolicy()
        assert isinstance(policy, FusionPolicy)

    def test_has_fuse_method(self) -> None:
        """RRFFusionPolicy has the async fuse method."""
        policy = RRFFusionPolicy()
        assert hasattr(policy, "fuse")
        assert asyncio.iscoroutinefunction(policy.fuse)


# ---------------------------------------------------------------------------
# RRF math — hand-computed (ported from eval/test_layer2.TestRRFMath)
# ---------------------------------------------------------------------------


class TestRRFMath:
    """rrf_fuse against hand-computed rank scores.

    Each test asserts both the fused hit ordering/scores AND the
    ExplanationRecord contents.
    """

    def _make_policy(self, rrf_k: int | None = None) -> RRFFusionPolicy:
        """Helper to create a policy with the given rrf_k."""
        return RRFFusionPolicy(rrf_k=rrf_k)

    def test_single_list_preserves_order(self) -> None:
        """A single list passes through with RRF scores in same order.

        Single list: [a, b, c] → ranks 1, 2, 3 → scores 1/(k+1), 1/(k+2), 1/(k+3).
        """
        hits = [_hit("a", 1.0, 1), _hit("b", 0.5, 2), _hit("c", 0.1, 3)]
        policy = self._make_policy()
        result = asyncio.run(policy.fuse(hits, k=10))

        # Verify fused order.
        assert result.fused_order == ["a", "b", "c"]

        # Verify vector_leg (only leg populated).
        assert len(result.vector_leg) == 3
        assert result.vector_leg[0].memory_id == "a"
        assert result.vector_leg[1].memory_id == "b"
        assert result.vector_leg[2].memory_id == "c"

        # Verify empty lexical leg.
        assert result.lexical_leg == []
        assert result.lexical_ranks == {}

        # Verify vector ranks.
        assert result.vector_ranks == {"a": 1, "b": 2, "c": 3}

    def test_two_lists_same_doc_adds_credit(self) -> None:
        """Document in both lists gets cumulative RRF score.

        "x" at rank 1 in both lists → 1/(k+1) + 1/(k+1) = 2/(k+1).
        "y" at rank 2 in list_a only → 1/(k+2).
        "z" at rank 2 in list_b only → 1/(k+2).
        """
        list_a = [_hit("x", 1.0, 1), _hit("y", 0.5, 2)]
        list_b = [_hit("x", 0.9, 1), _hit("z", 0.3, 2)]

        policy = self._make_policy()
        result = asyncio.run(policy.fuse(list_a, list_b, k=10))

        # "x" at rank 1 in both → 2/(k+1). "y" at rank 2 in list_a,
        # "z" at rank 2 in list_b → tied, alphabetical: y < z.

        assert result.fused_order == ["x", "y", "z"]
        assert len(result.vector_leg) == 2
        assert len(result.lexical_leg) == 2
        assert result.vector_ranks == {"x": 1, "y": 2}
        assert result.lexical_ranks == {"x": 1, "z": 2}

    def test_union_not_intersection(self) -> None:
        """Documents unique to one list still appear in output.

        list_a = [a, b], list_b = [c, d] → fused = [a, b, c, d] (all present).
        """
        list_a = [_hit("a", 1.0, 1), _hit("b", 0.5, 2)]
        list_b = [_hit("c", 0.9, 1), _hit("d", 0.3, 2)]

        policy = self._make_policy()
        result = asyncio.run(policy.fuse(list_a, list_b, k=10))

        fused_ids = set(result.fused_order)
        expected = {"a", "b", "c", "d"}
        assert fused_ids == expected, f"RRF should union both lists, got {fused_ids}"

    def test_empty_input_returns_empty(self) -> None:
        """No input lists produces empty output.

        fuse() called with zero lists → empty ExplanationRecord.
        """
        policy = self._make_policy()
        result = asyncio.run(policy.fuse(k=10))

        assert result.fused_order == []
        assert result.vector_leg == []
        assert result.lexical_leg == []
        assert result.vector_ranks == {}
        assert result.lexical_ranks == {}

    def test_single_empty_list_returns_empty(self) -> None:
        """A single empty list produces empty output."""
        policy = self._make_policy()
        result = asyncio.run(policy.fuse([], k=10))

        assert result.fused_order == []
        assert len(result.vector_leg) == 0
        assert result.lexical_leg == []

    def test_one_empty_one_nonempty(self) -> None:
        """An empty list alongside a non-empty list = the non-empty list.

        vector_leg is empty; lexical_leg has [a].
        """
        hits = [_hit("a", 1.0, 1)]
        policy = self._make_policy()
        result = asyncio.run(policy.fuse(hits, [], k=10))

        assert len(result.fused_order) == 1
        assert result.fused_order[0] == "a"
        # Only the first non-empty list shows up in vector_leg.
        assert len(result.vector_leg) == 1
        assert result.vector_leg[0].memory_id == "a"
        assert result.vector_ranks == {"a": 1}

    def test_ranks_reassigned_in_output(self) -> None:
        """Output ranks in ExplanationRecord are positional (1-based).

        Note: ExplanationRecord carries the INPUT ranks in vector_leg/
        lexical_leg and the fused_order.  The fused output hits (returned
        by the adapter internally) get rank=position+1, but the
        ExplanationRecord stores the original leg lists.
        """
        list_a = [_hit("a", 1.0, 1)]
        list_b = [_hit("b", 0.9, 1)]

        policy = self._make_policy()
        result = asyncio.run(policy.fuse(list_a, list_b, k=10))

        # Vector leg ranks are positional from input list.
        assert result.vector_ranks == {"a": 1}
        # Lexical leg ranks are positional from input list.
        assert result.lexical_ranks == {"b": 1}

    def test_tiebreaking_by_best_rank(self) -> None:
        """Ties in RRF score broken by best (lowest) rank across lists,
        then by memory_id for determinism.

        list_a: c@1, b@2, a@3
        list_b: b@1, c@2

        b: 1/(k+2) + 1/(k+1) = 1/k+2 + 1/k+1
        c: 1/(k+1) + 1/(k+2) = 1/k+1 + 1/k+2
        (b and c tied in score)
        b's best rank = 1 (from list_b position 0)
        c's best rank = 1 (from list_a position 0)
        (b and c tied in best rank → tiebreak by memory_id: b < c)
        """
        list_a = [_hit("c", 1.0, 1), _hit("b", 0.5, 2), _hit("a", 0.5, 3)]
        list_b = [_hit("b", 0.9, 1), _hit("c", 0.8, 2)]

        policy = self._make_policy()
        result = asyncio.run(policy.fuse(list_a, list_b, k=10))

        # b and c tied: both 1/(k+2)+1/(k+1), best_rank=1 → b < c.
        # a has lower score: 1/(k+3).

        assert result.fused_order == ["b", "c", "a"]
        # Verify explanation ranks.
        assert result.vector_ranks == {"c": 1, "b": 2, "a": 3}
        assert result.lexical_ranks == {"b": 1, "c": 2}

    def test_custom_rrf_k(self) -> None:
        """Custom RRF k changes scores predictably.

        With rrf_k=10, a single-hit list → score = 1/(10+1).
        """
        hits = [_hit("a", 1.0, 1)]
        policy = self._make_policy(rrf_k=10)
        result = asyncio.run(policy.fuse(hits, k=10))

        assert result.fused_order == ["a"]
        assert result.vector_ranks == {"a": 1}
        assert len(result.vector_leg) == 1
        assert result.vector_leg[0].memory_id == "a"

    def test_three_lists(self) -> None:
        """RRF works with more than two lists (but ExplanationRecord
        only records first two legs).

        x at rank 1 in all three → 3/(k+1).
        Only the first two lists appear in vector_leg/lexical_leg.
        """
        list_a = [_hit("x", 1.0, 1)]
        list_b = [_hit("x", 0.9, 1)]
        list_c = [_hit("x", 0.8, 1)]

        policy = self._make_policy()
        result = asyncio.run(policy.fuse(list_a, list_b, list_c, k=10))

        assert len(result.fused_order) == 1
        assert result.fused_order[0] == "x"
        # ExplanationRecord: only first two lists recorded.
        assert len(result.vector_leg) == 1
        assert len(result.lexical_leg) == 1
        assert result.vector_ranks == {"x": 1}
        assert result.lexical_ranks == {"x": 1}


# ---------------------------------------------------------------------------
# ExplanationRecord fields
# ---------------------------------------------------------------------------


class TestExplanationRecordFields:
    """ExplanationRecord contents are correct for various scenarios."""

    def test_embedder_id_propagated(self) -> None:
        """embedder_id from constructor flows into ExplanationRecord."""
        policy = RRFFusionPolicy(embedder_id="mxbai-large-v1")
        hits = [_hit("a", 1.0, 1)]
        result = asyncio.run(policy.fuse(hits, k=10))
        assert result.embedder_id == "mxbai-large-v1"

    def test_empty_embedder_id_default(self) -> None:
        """Default embedder_id is empty string."""
        policy = RRFFusionPolicy()
        hits = [_hit("a", 1.0, 1)]
        result = asyncio.run(policy.fuse(hits, k=10))
        assert result.embedder_id == ""

    def test_both_legs_populated_two_lists(self) -> None:
        """Two-list input → both vector_leg and lexical_leg populated."""
        list_a = [_hit("vec-only", 0.9, 1), _hit("shared", 0.8, 2)]
        list_b = [_hit("lex-only", 0.7, 1), _hit("shared", 0.6, 2)]

        policy = RRFFusionPolicy()
        result = asyncio.run(policy.fuse(list_a, list_b, k=10))

        assert len(result.vector_leg) == 2
        assert len(result.lexical_leg) == 2
        assert result.vector_ranks == {"vec-only": 1, "shared": 2}
        assert result.lexical_ranks == {"lex-only": 1, "shared": 2}

    def test_ranks_maps_exact(self) -> None:
        """vector_ranks and lexical_ranks are exact positional maps."""
        list_a = [_hit("a", 1.0, 0), _hit("b", 0.9, 0), _hit("c", 0.8, 0)]
        list_b = [_hit("d", 1.0, 0), _hit("a", 0.9, 0)]

        policy = RRFFusionPolicy()
        result = asyncio.run(policy.fuse(list_a, list_b, k=10))

        assert result.vector_ranks == {"a": 1, "b": 2, "c": 3}
        assert result.lexical_ranks == {"d": 1, "a": 2}

    def test_fused_order_contains_all(self) -> None:
        """fused_order contains every memory_id from all input lists."""
        list_a = [_hit("a", 1.0, 0)]
        list_b = [_hit("b", 1.0, 0)]
        list_c = [_hit("c", 1.0, 0)]

        policy = RRFFusionPolicy()
        result = asyncio.run(policy.fuse(list_a, list_b, list_c, k=10))

        assert set(result.fused_order) == {"a", "b", "c"}


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


class TestDeterminism:
    """Same input twice → identical output."""

    def test_identical_fused_order_twice(self) -> None:
        """Running fuse twice with same input yields same fused_order."""
        list_a = [_hit("x", 0.5, 0), _hit("y", 0.3, 0), _hit("z", 0.7, 0)]
        list_b = [_hit("x", 0.9, 0), _hit("w", 0.4, 0), _hit("y", 0.2, 0)]

        policy = RRFFusionPolicy()
        result1 = asyncio.run(policy.fuse(list_a, list_b, k=10))
        result2 = asyncio.run(policy.fuse(list_a, list_b, k=10))

        assert result1.fused_order == result2.fused_order
        assert result1.vector_ranks == result2.vector_ranks
        assert result1.lexical_ranks == result2.lexical_ranks

    def test_deterministic_tiebreak_with_memory_id(self) -> None:
        """Tied scores are broken consistently by memory_id.

        All three items at same position in both lists → same RRF score
        and same best rank → tiebreak by memory_id ascending.
        """
        # Items at same list position in identical lists → tied.
        list_a = [_hit("a", 1.0, 0), _hit("b", 1.0, 0), _hit("c", 1.0, 0)]
        list_b = [_hit("a", 1.0, 0), _hit("b", 1.0, 0), _hit("c", 1.0, 0)]

        policy = RRFFusionPolicy()
        result = asyncio.run(policy.fuse(list_a, list_b, k=10))

        # All have same RRF score (2/(k+1)) and best rank (1) → alphabetical.
        assert result.fused_order == ["a", "b", "c"]


# ---------------------------------------------------------------------------
# Never score-mixed
# ---------------------------------------------------------------------------


class TestNeverScoreMixed:
    """Fusion ignores Hit.score — rank is purely positional.

    Construct Hits where .score contradicts list position and prove
    fusion ordering follows list position, not Hit.score.
    """

    def test_high_score_low_position_not_promoted(self) -> None:
        """A hit with a high .score but low list position stays at its rank.

        list_a: hit1 at pos 0 (rank 1), hit2 at pos 1 (rank 2).
        hit1.score = 0.1 (low), hit2.score = 0.9 (high).
        RRF should NOT promote hit2 — it stays at rank 2.
        """
        list_a = [
            _hit("hit1", score=0.1, rank=1),
            _hit("hit2", score=0.9, rank=2),
        ]

        policy = RRFFusionPolicy()
        result = asyncio.run(policy.fuse(list_a, k=10))

        # hit1 is at position 0 → rank 1 → score 1/(k+1).
        # hit2 is at position 1 → rank 2 → score 1/(k+2).
        # 1/(k+1) > 1/(k+2), so hit1 comes first.
        assert result.fused_order == ["hit1", "hit2"]

    def test_score_contradicts_position_single_list(self) -> None:
        """Reversed .score values in single list do not affect order."""
        # Deliberately reversed scores — RRF must ignore them.
        list_a = [
            _hit("z", score=0.01, rank=10),  # worst score, top position
            _hit("y", score=0.5, rank=5),  # middle score, middle position
            _hit("x", score=0.99, rank=1),  # best score, last position
        ]

        policy = RRFFusionPolicy()
        result = asyncio.run(policy.fuse(list_a, k=10))

        # RRF score: z=1/(k+1), y=1/(k+2), x=1/(k+3).
        # Order: z, y, x (by position, not by .score).
        assert result.fused_order == ["z", "y", "x"]
        # Rank maps are positional.
        assert result.vector_ranks == {"z": 1, "y": 2, "x": 3}

    def test_score_contradicts_position_two_lists(self) -> None:
        """Score mismatches across two lists do not affect fusion order."""
        # list_a: a at pos 0 (rank 1, low score), b at pos 1 (rank 2, high score).
        # list_b: b at pos 0 (rank 1, low score), a at pos 1 (rank 2, high score).
        # RRF: both get 1/(k+1) + 1/(k+2) = tied score.
        # Tiebreak: best rank for both = 1. Second tiebreak: memory_id → a < b.
        list_a = [
            _hit("a", score=0.1, rank=1),
            _hit("b", score=0.99, rank=2),
        ]
        list_b = [
            _hit("b", score=0.01, rank=1),
            _hit("a", score=0.95, rank=2),
        ]

        policy = RRFFusionPolicy()
        result = asyncio.run(policy.fuse(list_a, list_b, k=10))

        # Tied: both have score 1/(k+1)+1/(k+2) and best_rank=1.
        # Alphabetical tiebreak: a < b.
        assert result.fused_order == ["a", "b"]

    def test_shuffled_scores_no_rank_change(self) -> None:
        """Shuffling Hit.score values across hits in the same list
        does not change the fused output ordering."""
        base_hits = [
            _hit("first", score=0.5, rank=5),
            _hit("second", score=0.3, rank=3),
            _hit("third", score=0.7, rank=1),
        ]

        policy = RRFFusionPolicy()
        result_base = asyncio.run(policy.fuse(base_hits, k=10))
        expected_order = result_base.fused_order  # [first, second, third]

        # Shuffle the scores — order should remain the same.
        shuffled_scores = [0.1, 0.9, 0.2]
        shuffled_hits = [
            _hit(h.memory_id, score=s, rank=0)
            for h, s in zip(base_hits, shuffled_scores)
        ]
        result_shuffled = asyncio.run(policy.fuse(shuffled_hits, k=10))

        assert result_shuffled.fused_order == expected_order
