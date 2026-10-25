"""Metric computation for the tantu eval harness.

Pure math — no async, no LLM, no network, no tantu_core imports.
Metric definitions from PLAN.md Phase 0:

* Recall@k (default k=3, stricter than "any in top 5")
* Mean Reciprocal Rank (MRR)
* Tokens loaded (sum of tiktoken-encoded content of retrieved memories)
* Latency (wall-clock timing with routing-stage split)
* Write-path cost per variant

Abstention accuracy (segment 1.20):

    The ``ability_tag == "abstention"`` bucket carries **abstention accuracy**
    (inverted recall/MRR), NOT raw retrieval recall.  Definition:

      abstention_recall  = mean(1 - recall_at_k)   # i.e. 1.0 when no evidence
                           is retrieved (correct abstention), 0.0 when all
                           gold chunks are found (failed-to-abstain).
      abstention_mrr     = mean(1 - first_reciprocal_rank)

    A higher value is better: the harness rewards *not finding* the evidence.
    The per-ability column in run_eval.py's output (``tag: recall``) renders
    these inverted values without any code change — no run_eval.py edits
    required.

    Threshold-based abstention scoring is simply a threshold reading of the
    rendered accuracy value (e.g. ``abstention_recall > 0.9``).  There is no
    retrieval-score cutoff mechanism in this harness.

    Global recall and MRR in :func:`batch_eval` **exclude** abstention pairs
    entirely — retrieving refuting evidence is a failure to abstain, not a
    recall success.  Tokens_loaded and timings still include abstention pairs
    (cost is real).  Non-abstention metrics are byte-identical to the
    pre-1.20 behaviour.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from eval._store.types import Hit
from eval.qa_pairs import QAPair

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_K: int = 3
"""Default k for recall@k.  Stricter than 5 per PLAN.md language."""

# ---------------------------------------------------------------------------
# Lazy tiktoken encoder (imported on first use)
# ---------------------------------------------------------------------------

_encoding: Any = None


def _get_encoding() -> Any:
    """Return the cl100k_base encoder, importing tiktoken lazily."""
    global _encoding
    if _encoding is None:
        import tiktoken  # type: ignore[import-not-found]

        _encoding = tiktoken.get_encoding("cl100k_base")
    return _encoding


# ---------------------------------------------------------------------------
# Retrieval callable protocol
# ---------------------------------------------------------------------------


class RetrievalCallable(Protocol):
    """A retrieval function used by :func:`batch_eval`."""

    def __call__(self, pair: QAPair) -> list[Hit]: ...


# ---------------------------------------------------------------------------
# Recall@k
# ---------------------------------------------------------------------------


def recall_at_k(
    hits: list[Hit],
    relevant_ids: set[str],
    *,
    k: int = DEFAULT_K,
) -> float:
    """Compute recall@k for a single query.

    Recall@k = |retrieved \\cap relevant| / |relevant|,
    where *retrieved* is restricted to the top-k hits.

    Args:
        hits: Ranked search results.
        relevant_ids: Ground-truth relevant memory ids.
        k: Cut-off rank (default :data:`DEFAULT_K`).

    Returns:
        Recall value in ``[0, 1]``.  Returns 0.0 if *relevant_ids* is
        empty (nothing to recall).
    """
    if not relevant_ids:
        return 0.0

    retrieved_in_top_k = {h["memory_id"] for h in hits[:k]}
    hits_relevant = retrieved_in_top_k & relevant_ids
    return len(hits_relevant) / len(relevant_ids)


# ---------------------------------------------------------------------------
# Mean Reciprocal Rank
# ---------------------------------------------------------------------------


def first_reciprocal_rank(
    hits: list[Hit],
    relevant_ids: set[str],
) -> float:
    """Reciprocal rank of the first relevant hit for a single query.

    Iterates *hits* in rank order and returns ``1 / rank`` of the first
    hit whose ``memory_id`` is in *relevant_ids*.

    Args:
        hits: Ranked search results.
        relevant_ids: Ground-truth relevant memory ids.

    Returns:
        Reciprocal rank in ``(0, 1]``, or 0.0 if no relevant hit appears.
    """
    for i, hit in enumerate(hits):
        if hit["memory_id"] in relevant_ids:
            return 1.0 / (i + 1)
    return 0.0


def mean_reciprocal_rank(
    per_query_rr: list[float],
) -> float:
    """Mean Reciprocal Rank across a set of queries.

    Args:
        per_query_rr: Reciprocal rank for each query
                      (from :func:`first_reciprocal_rank`).

    Returns:
        Arithmetic mean, or 0.0 if the list is empty.
    """
    if not per_query_rr:
        return 0.0
    return sum(per_query_rr) / len(per_query_rr)


# ---------------------------------------------------------------------------
# Tokens loaded
# ---------------------------------------------------------------------------


def tokens_loaded(
    contents: list[str],
) -> int:
    """Sum of tiktoken token counts for retrieved memory contents.

    Uses ``cl100k_base`` encoding, consistent with the rest of the eval
    harness.

    Args:
        contents: Text content of retrieved memories.

    Returns:
        Total token count across all contents (0 for empty input).
    """
    if not contents:
        return 0
    encoder = _get_encoding()
    return sum(len(encoder.encode(c)) for c in contents)


# ---------------------------------------------------------------------------
# Latency timing
# ---------------------------------------------------------------------------


@dataclass
class RetrievalTiming:
    """Wall-clock timing for a single retrieval call.

    Captures routing-stage latency split out as required by PLAN.md.
    Stages:

    * ``total`` — overall retrieval wall-clock time.
    * ``routing`` — time spent in the routing decision.
    * ``search`` — time spent in the vector/lexical search.
    * ``ranking`` — time spent combining / ranking results.

    All values are seconds (float) after :meth:`finalize` is called.
    """

    _start: float = field(default=0.0, init=False, repr=False)

    total: float = 0.0
    routing: float = 0.0
    search: float = 0.0
    ranking: float = 0.0

    def __post_init__(self) -> None:
        self._start = time.monotonic()

    @property
    def elapsed(self) -> float:
        """Time since construction (before finalization)."""
        return time.monotonic() - self._start

    def mark_routing(self) -> None:
        """Mark the end of the routing stage."""
        self.routing = time.monotonic() - self._start

    def mark_search(self) -> None:
        """Mark the end of the search stage."""
        self.search = time.monotonic() - self._start

    def mark_ranking(self) -> None:
        """Mark the end of the ranking stage."""
        self.ranking = time.monotonic() - self._start

    def finalize(self) -> None:
        """Finalize timing, recording total wall-clock time."""
        self.total = time.monotonic() - self._start


# ---------------------------------------------------------------------------
# Write-path cost per variant
# ---------------------------------------------------------------------------


@dataclass
class WriteCost:
    """Accumulated write-path cost for a single retrieval variant.

    Cost is accumulated during the Scribe write path (embed + store)
    and reported per variant for comparison.

    Attributes:
        variant: Retrieval variant identifier.
        time: Cumulative wall-clock time in seconds.
        count: Number of write operations accumulated.
    """

    variant: str
    time: float = 0.0
    count: int = 0


# Global accumulator — reset between eval runs.
_costs: dict[str, WriteCost] = {}


def write_cost(variant: str, seconds: float = 0.0) -> WriteCost:
    """Record or accumulate write-path cost for *variant*.

    If called with *seconds* > 0, adds to the running total.
    If called with *seconds* == 0 (default), creates or returns the
    existing accumulator entry.

    Args:
        variant: Retrieval variant identifier.
        seconds: Time to accrue (default 0, i.e. no-op accrual).

    Returns:
        The :class:`WriteCost` entry for *variant*.
    """
    if variant not in _costs:
        _costs[variant] = WriteCost(variant=variant)
    if seconds > 0:
        _costs[variant].time += seconds
        _costs[variant].count += 1
    return _costs[variant]


def get_write_costs() -> dict[str, WriteCost]:
    """Return a snapshot of accumulated write-path costs."""
    return dict(_costs)


def reset_write_costs() -> None:
    """Clear all accumulated write-path costs."""
    _costs.clear()


# ---------------------------------------------------------------------------
# Aggregated report
# ---------------------------------------------------------------------------


@dataclass
class _AbilityAccum:
    """Per-ability metric accumulator for :func:`batch_eval`."""

    recalls: list[float] = field(default_factory=list)
    rrs: list[float] = field(default_factory=list)
    timings: list[RetrievalTiming] = field(default_factory=list)
    tokens: int = 0


@dataclass
class MetricReport:
    """Aggregated evaluation metrics for a full run.

    Attributes:
        recall: Overall recall@k.
        mrr: Overall mean reciprocal rank.
        tokens_loaded: Total tokens across all retrieved memories.
        timings: Per-query retrieval timing records.
        write_costs: Accumulated write-path costs per variant.
        per_ability: Breakdown of metrics by ability tag.
    """

    recall: float
    mrr: float
    tokens_loaded: int
    timings: list[RetrievalTiming]
    write_costs: dict[str, WriteCost]
    per_ability: dict[str, MetricReport]


# ---------------------------------------------------------------------------
# Batch evaluation runner
# ---------------------------------------------------------------------------


def batch_eval(
    qa_pairs: list[QAPair],
    retrieve_fn: RetrievalCallable,
    content_lookup: Any | None = None,
    *,
    k: int = DEFAULT_K,
) -> MetricReport:
    """Evaluate a full set of QA pairs through a retrieval function.

    Runs each QA pair through *retrieve_fn*, computes recall@k and
    first_reciprocal_rank against the pair's ``source_chunk_ids``,
    measures latency per pair, and optionally counts tokens loaded.

    Args:
        qa_pairs: Ground-truth question-answer pairs.
        retrieve_fn: Callable that returns ranked hits for a pair.
        content_lookup: Optional callable ``memory_id -> str`` for
            counting tokens loaded.  If ``None``, token count is 0.
        k: Cut-off rank for recall@k.

    Returns:
        Aggregated :class:`MetricReport`.
    """
    recall_scores: list[float] = []
    rr_scores: list[float] = []
    all_timings: list[RetrievalTiming] = []
    total_tokens = 0

    ability_data: dict[str, _AbilityAccum] = {}
    # Abstention tracks inverted metrics separately (R2: accuracy, not recall).
    abstention_scores: list[float] = []
    abstention_rrs: list[float] = []

    for pair in qa_pairs:
        timing = RetrievalTiming()
        timing.mark_routing()
        hits = retrieve_fn(pair)
        timing.mark_search()
        timing.mark_ranking()
        timing.finalize()

        relevant = set(pair["source_chunk_ids"])
        tag = pair["ability_tag"]
        is_abstention = tag == "abstention"

        if hits:
            recall_scores.append(recall_at_k(hits, relevant, k=k))
            rr_scores.append(first_reciprocal_rank(hits, relevant))
        else:
            recall_scores.append(0.0)
            rr_scores.append(0.0)

        # R2: abstention pairs store inverted metrics (accuracy, not recall).
        if is_abstention:
            abstention_scores.append(1.0 - recall_scores[-1])
            abstention_rrs.append(1.0 - rr_scores[-1])

        if content_lookup is not None:
            contents = [
                content_lookup(h["memory_id"])
                for h in hits
                if content_lookup(h["memory_id"]) is not None
            ]
            total_tokens += tokens_loaded(contents)

        all_timings.append(timing)

        # R1: abstention excluded from global recall/mrr.
        # Per-ability: abstention gets inverted metrics (accuracy).
        if is_abstention:
            if "abstention" not in ability_data:
                ability_data["abstention"] = _AbilityAccum()
            ability_data["abstention"].recalls.append(abstention_scores[-1])
            ability_data["abstention"].rrs.append(abstention_rrs[-1])
            ability_data["abstention"].timings.append(timing)
        else:
            if tag not in ability_data:
                ability_data[tag] = _AbilityAccum()
            ability_data[tag].recalls.append(recall_scores[-1])
            ability_data[tag].rrs.append(rr_scores[-1])
            ability_data[tag].timings.append(timing)

        if content_lookup is not None and hits:
            tag_key = "abstention" if is_abstention else tag
            tag_contents = [
                content_lookup(h["memory_id"])
                for h in hits
                if content_lookup(h["memory_id"]) is not None
            ]
            ability_data[tag_key].tokens += tokens_loaded(tag_contents)

    # R1: global recall/mrr exclude abstention pairs entirely.
    # abstention_pairs seen flag controls whether to filter.
    global_recall_scores = recall_scores
    global_rr_scores = rr_scores
    if abstention_scores:  # at least one abstention pair was processed
        # Build a parallel abstention-flag list to filter.
        abstention_flags = []
        for pair in qa_pairs:
            abstention_flags.append(pair["ability_tag"] == "abstention")
        global_recall_scores = [
            s for s, f in zip(recall_scores, abstention_flags) if not f
        ]
        global_rr_scores = [s for s, f in zip(rr_scores, abstention_flags) if not f]

    overall_recall = (
        sum(global_recall_scores) / len(global_recall_scores)
        if global_recall_scores
        else 0.0
    )
    overall_mrr = mean_reciprocal_rank(global_rr_scores)

    per_ability: dict[str, MetricReport] = {}
    for tag, data in ability_data.items():
        per_ability[tag] = MetricReport(
            recall=sum(data.recalls) / len(data.recalls) if data.recalls else 0.0,
            mrr=mean_reciprocal_rank(data.rrs),
            tokens_loaded=data.tokens,
            timings=data.timings,
            write_costs={},
            per_ability={},
        )

    return MetricReport(
        recall=overall_recall,
        mrr=overall_mrr,
        tokens_loaded=total_tokens,
        timings=all_timings,
        write_costs=get_write_costs(),
        per_ability=per_ability,
    )
