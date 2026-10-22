"""RRF fusion adapter for tantu_core.

Implements the :class:`~tantu_core.ports.FusionPolicy` port using
Reciprocal Rank Fusion (RRF) — rank-based, never score-mixed.

RRF formula::

    score(d) = Σ 1 / (rrf_k + rank_in_list)   for each list containing d

where *rank_in_list* is the 1-based position of *d* within that list
(position 0 → rank 1, position 1 → rank 2, …), **never** the
``Hit.score`` or ``Hit.rank`` fields.  Ties are broken by best (lowest)
rank across all lists, then by ``memory_id`` for determinism.

ExplanationRecord shape
-----------------------
The port accepts ``*lists: list[Hit]`` — any number of ranked lists.
The ``ExplanationRecord`` that is returned is **2-leg-shaped**:
``vector_leg`` and ``lexical_leg`` are populated from the **first two**
lists only (empty when a leg is absent).  If more than two lists are
passed, the fused result still includes all of them, but only the first
two are recorded in the explanation.  The production path uses exactly
two lists (vector leg + lexical leg).

``ExplanationRecord.vector_ranks`` and ``ExplanationRecord.lexical_ranks``
contain ``{memory_id: rank}`` maps for the first two lists respectively;
memory_ids absent from a leg are absent from that leg's rank map.

Embedder id
-----------
This adapter does not know which embedding model produced the vector leg.
Accept an ``embedder_id: str`` constructor parameter (default ``""``,
LocalSearch 1.14 supplies the real id).
"""

from __future__ import annotations

import asyncio
import typing

from tantu_core.config import get_settings
from tantu_core.ports import FusionPolicy
from tantu_core.types import ExplanationRecord, Hit

if typing.TYPE_CHECKING:
    pass


def _rrf_fuse_sync(
    *lists: list[Hit],
    rrf_k: int,
    top_k: int,
    embedder_id: str = "",
    leg0_label: str = "vector_leg",
    leg1_label: str = "lexical_leg",
) -> tuple[list[Hit], ExplanationRecord]:
    """Pure RRF fusion — synchronous core math.

    Args:
        *lists: Ranked result lists, each ordered best-first.
        rrf_k: RRF constant (denominator offset, default 61).
        top_k: Number of fused results to return.
        embedder_id: Embedding model id for the ExplanationRecord.
        leg0_label: Key label for the first list in ExplanationRecord.
        leg1_label: Key label for the second list in ExplanationRecord.

    Returns:
        (fused_hits, explanation_record).
    """
    # Accumulate scores per memory_id, using list position (not Hit fields).
    scores: dict[str, float] = {}
    best_ranks: dict[str, int] = {}

    for lst in lists:
        for rank_idx, hit in enumerate(lst):
            rid = hit.memory_id
            rank = rank_idx + 1  # 1-based position
            contribution = 1.0 / (rrf_k + rank)

            scores[rid] = scores.get(rid, 0.0) + contribution
            if rid not in best_ranks or rank < best_ranks[rid]:
                best_ranks[rid] = rank

    # Sort: descending RRF score, ascending best rank, ascending memory_id.
    fused_order = sorted(
        scores.keys(),
        key=lambda rid: (-scores[rid], best_ranks[rid], rid),
    )

    # Build output hits: rank = position+1, score = RRF score.
    fused = [
        Hit(memory_id=rid, score=scores[rid], rank=i + 1)
        for i, rid in enumerate(fused_order[:top_k])
    ]

    # ExplanationRecord: first two lists populate legs.
    # Use fixed leg names matching ExplanationRecord field names.
    vector_leg = lists[0] if len(lists) > 0 else []
    lexical_leg = lists[1] if len(lists) > 1 else []

    vector_ranks: dict[str, int] = {}
    for idx, hit in enumerate(vector_leg):
        vector_ranks[hit.memory_id] = idx + 1

    lexical_ranks: dict[str, int] = {}
    for idx, hit in enumerate(lexical_leg):
        lexical_ranks[hit.memory_id] = idx + 1

    explanation = ExplanationRecord(
        embedder_id=embedder_id,
        vector_leg=vector_leg,
        lexical_leg=lexical_leg,
        vector_ranks=vector_ranks,
        lexical_ranks=lexical_ranks,
        fused_order=fused_order,
    )

    return fused, explanation


class RRFFusionPolicy(FusionPolicy):
    """RRF (Reciprocal Rank Fusion) adapter for the FusionPolicy port.

    Combines ranked result lists from different retrieval legs into a
    single fused ranking.  Operates purely on list positions — never
    touches Hit.score or Hit.rank.

    Args:
        rrf_k: RRF constant (denominator offset).  Defaults to
            ``get_settings().fusion.k`` (61).
        embedder_id: Embedding model identifier passed through to the
            ``ExplanationRecord``.  Defaults to ``""`` — the LocalSearch
            1.14 caller supplies the real id at runtime.

    Usage:
        >>> import asyncio
        >>> from tantu_core.adapters.rrf_fusion import RRFFusionPolicy
        >>> policy = RRFFusionPolicy()
        >>> result = asyncio.run(policy.fuse(vec_hits, lex_hits))
        >>> result.fused_order
        ['mem-1', 'mem-3', ...]
    """

    _rrf_k: int
    _embedder_id: str

    def __init__(
        self,
        *,
        rrf_k: int | None = None,
        embedder_id: str = "",
    ) -> None:
        """Create an RRF fusion policy.

        Args:
            rrf_k: RRF constant.  Defaults to settings fusion.k (61).
            embedder_id: Embedding model id for explanation records.
        """
        if rrf_k is not None:
            self._rrf_k = rrf_k
        else:
            self._rrf_k = get_settings().fusion.k
        self._embedder_id = embedder_id

    async def fuse(
        self,
        *lists: list[Hit],
        k: int = 10,
    ) -> ExplanationRecord:
        """Fuse ranked lists using Reciprocal Rank Fusion.

        Combines multiple ranked result lists into a single ranking.
        Uses RRF constant ``rrf_k`` from the constructor (defaults to
        ``get_settings().fusion.k``) for scoring.  The ``k`` argument
        controls the **result count** (top-k of fused output), not the
        RRF constant.

        Produces an ``ExplanationRecord`` with legs populated from the
        first two lists (vector and lexical legs in the production path).

        Args:
            *lists: Ranked result lists, each ordered best-first.
                The first list is the vector leg; the second is the
                lexical leg (both populate ExplanationRecord fields).
            k: Maximum number of results in the fused output.

        Returns:
            Fused ranking with explanation record.
        """
        _, explanation = await asyncio.to_thread(
            _rrf_fuse_sync,
            *lists,
            rrf_k=self._rrf_k,
            top_k=k,
            embedder_id=self._embedder_id,
        )
        return explanation
