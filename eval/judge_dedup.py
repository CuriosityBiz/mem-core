"""Stage gate J calibration runner (segment 3.20).

Calibrates judge candidates against the hand-labelled fixture at
``tests/mem_core/sync/judge/fixtures/pairs.jsonl`` and records the
result in ``eval/RESULTS.md`` **before** the pin (append-only).

The runner calls :class:`~mem_core.sync.judge.openai_judge.OpenAIJudge`
directly — it bypasses the sync pipeline on purpose (plan §3.20: one
request per judged memory per call shape, i.e. one pair per request).
Each fixture pair is judged as a single memory against a single
candidate; verdict labels are compared against the hand label.

Scoring interpretation (recorded in RESULTS.md):

- Overall **precision** of ``same`` — of every pair the model calls
  ``same``, the share whose gold label is ``same``.
- Overall **recall** of ``same`` — of every gold-``same`` pair, the
  share the model calls ``same``.
- **Per-category scores** — recall of ``same`` on the two positive
  categories (``same-meaning-different-words``,
  ``same-fact-different-detail``); correct-non-``same`` rate on the two
  negative categories (``related-but-distinct``, ``contradictory``).
  A missing verdict (wholly unparseable response) counts as
  non-``same`` and is reported separately as a parse failure.

Gate floor: precision(``same``) >= 0.90 with **no** category score
below 0.80 — the floor treats a false ``same`` as worse than a false
``distinct``, because a verdict only links.

Cost guard: if a run's cost at either price column exceeds roughly
$0.15, stop that model, record, move on (segment 3.20 budget rule).

Key handling: one env-name convention for every hosted candidate —
``OLLAMA_API_KEY`` (:data:`DEFAULT_API_KEY_ENV`), passed to
:class:`~mem_core.config.JudgePreset` as ``api_key_env`` so the key is
read from the environment at request time and never appears on the
command line or in RESULTS.md.  Local presets use an empty
``api_key_env`` (no auth header).

Usage::

    python -m eval.judge_dedup \
        --label "candidate 2: ollama-cloud glm-5.3-flash" \
        --model-id glm-5.3-flash \
        --base-url https://ollama.com/v1 \
        --api-key-env OLLAMA_API_KEY \
        --plan-price-in 0.074 --plan-price-out 0.24 \
        --gen-price-in 0.15 --gen-price-out 0.50
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx

from mem_core.config import JudgePreset
from mem_core.ports import JudgeCandidate
from mem_core.sync.judge.openai_judge import (
    EngineRequestError,
    JudgeParseError,
    OpenAIJudge,
)

_LOG = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_FIXTURE: Path = (
    REPO_ROOT / "tests" / "mem_core" / "sync" / "judge" / "fixtures" / "pairs.jsonl"
)
DEFAULT_RESULTS: Path = REPO_ROOT / "eval" / "RESULTS.md"

SECTION_HEADER = "## Segment 3.20 — Stage gate J"
DEFAULT_API_KEY_ENV = "OLLAMA_API_KEY"

# Fixture categories and their hand-labelled gold verdicts.  The two
# positive categories are gold ``same``; ``related-but-distinct`` is
# gold ``related``; ``contradictory`` is gold ``distinct`` — the
# verdict schema has no "contradicts" label, and linking two
# contradictory memories is the worst outcome the gate guards against,
# so the safe non-``same`` label is ``distinct``.
CATEGORY_SAME_WORDS = "same-meaning-different-words"
CATEGORY_SAME_FACT = "same-fact-different-detail"
CATEGORY_RELATED = "related-but-distinct"
CATEGORY_CONTRADICTORY = "contradictory"

POSITIVE_CATEGORIES: tuple[str, ...] = (CATEGORY_SAME_WORDS, CATEGORY_SAME_FACT)
NEGATIVE_CATEGORIES: tuple[str, ...] = (CATEGORY_RELATED, CATEGORY_CONTRADICTORY)
ALL_CATEGORIES: tuple[str, ...] = POSITIVE_CATEGORIES + NEGATIVE_CATEGORIES

GOLD_BY_CATEGORY: dict[str, str] = {
    CATEGORY_SAME_WORDS: "same",
    CATEGORY_SAME_FACT: "same",
    CATEGORY_RELATED: "related",
    CATEGORY_CONTRADICTORY: "distinct",
}

# Gate floor (plan §3.20): precision(same) >= 0.90, no category < 0.80.
PRECISION_FLOOR = 0.90
CATEGORY_FLOOR = 0.80

# Transient HTTP statuses worth exactly one retry (segment 3.20:
# "retry once per model on transient errors" — implemented per pair).
_TRANSIENT_STATUSES = frozenset((408, 425, 429, 500, 502, 503, 504))
_RETRY_DELAY_SECONDS = 2.0

# Per-run cost guard (budget rule): ~$0.15 per single model run.
_COST_GUARD_USD = 0.15


@dataclass(frozen=True, slots=True)
class Pair:
    """One hand-labelled fixture pair (plan §3.20 fixture).

    Attributes:
        id: Unique pair id — also the candidate memory_id the judge
            files its verdict under.
        category: One of :data:`ALL_CATEGORIES`.
        memory: The stored memory's text.
        candidate: The candidate memory's text.
        gold: The hand-labelled verdict the judge should produce —
            ``same``, ``related`` or ``distinct``.
    """

    id: str
    category: str
    memory: str
    candidate: str
    gold: str


@dataclass(slots=True)
class PairResult:
    """Outcome of judging one fixture pair.

    Attributes:
        pair_id: The fixture pair's id.
        category: The fixture pair's category.
        gold: The hand label.
        predicted: The verdict label the model produced, or ``None``
            when no schema-conforming verdict came back (parse
            failure, exhausted transient retries, or non-transient
            HTTP error).
        parse_failed: True when no schema-conforming verdict came back.
        retries: Transient retries spent on this pair (0 or 1).
    """

    pair_id: str
    category: str
    gold: str
    predicted: str | None
    parse_failed: bool = False
    retries: int = 0


@dataclass(slots=True)
class Metrics:
    """Precision/recall of ``same`` and per-category scores.

    Attributes:
        pairs: Number of judged pairs.
        true_positives: Gold ``same`` predicted ``same``.
        false_positives: Gold not ``same`` predicted ``same`` — the
            failure the floor weights worst (a verdict only links).
        false_negatives: Gold ``same`` predicted not ``same`` (or no
            verdict at all).
        precision_same: ``same`` precision — TP / (TP + FP); 0.0 when
            the model never predicts ``same``.
        recall_same: ``same`` recall — TP / (TP + FN); 0.0 when no
            gold-``same`` pair exists.
        category_scores: Per-category score — recall of ``same`` on
            the positive categories, correct-non-``same`` rate on the
            negative ones.
        predicted_same: Total ``same`` predictions across categories.
        parse_failures: Pairs with no schema-conforming verdict.
        retries: Total transient retries spent.
    """

    pairs: int
    true_positives: int
    false_positives: int
    false_negatives: int
    precision_same: float
    recall_same: float
    category_scores: dict[str, float]
    predicted_same: int
    parse_failures: int
    retries: int


def load_pairs(path: Path) -> list[Pair]:
    """Load and validate the hand-labelled fixture.

    Args:
        path: JSONL fixture — one pair object per line.

    Returns:
        The pairs, in file order.

    Raises:
        ValueError: On a malformed line, an unknown category, a gold
            label that disagrees with the category's gold mapping, an
            empty text, or a duplicate id.
    """
    pairs: list[Pair] = []
    seen: set[str] = set()
    text = path.read_text(encoding="utf-8")
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON — {exc}") from exc
        pair = Pair(
            id=str(obj["id"]),
            category=str(obj["category"]),
            memory=str(obj["memory"]),
            candidate=str(obj["candidate"]),
            gold=str(obj["gold"]),
        )
        if pair.category not in ALL_CATEGORIES:
            raise ValueError(f"{path}:{lineno}: unknown category {pair.category!r}")
        if pair.gold != GOLD_BY_CATEGORY[pair.category]:
            raise ValueError(
                f"{path}:{lineno}: gold {pair.gold!r} disagrees with "
                f"category {pair.category!r} gold "
                f"{GOLD_BY_CATEGORY[pair.category]!r}"
            )
        if not pair.memory.strip() or not pair.candidate.strip():
            raise ValueError(f"{path}:{lineno}: empty memory or candidate text")
        if pair.id in seen:
            raise ValueError(f"{path}:{lineno}: duplicate pair id {pair.id!r}")
        seen.add(pair.id)
        pairs.append(pair)
    return pairs


def compute_metrics(results: Sequence[PairResult]) -> Metrics:
    """Compute precision/recall of ``same`` and per-category scores.

    A ``None`` prediction (no schema-conforming verdict) counts as
    non-``same`` everywhere — it is a miss for recall and a non-link
    for the negative categories — and is tallied separately as a parse
    failure so a broken harness cannot masquerade as a careful one.
    """
    tp = sum(1 for r in results if r.predicted == "same" and r.gold == "same")
    fp = sum(1 for r in results if r.predicted == "same" and r.gold != "same")
    fn = sum(1 for r in results if r.predicted != "same" and r.gold == "same")

    category_scores: dict[str, float] = {}
    for category in ALL_CATEGORIES:
        in_category = [r for r in results if r.category == category]
        if not in_category:
            category_scores[category] = 0.0
            continue
        if category in POSITIVE_CATEGORIES:
            score = sum(1 for r in in_category if r.predicted == "same") / len(
                in_category
            )
        else:
            score = sum(1 for r in in_category if r.predicted != "same") / len(
                in_category
            )
        category_scores[category] = score

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return Metrics(
        pairs=len(results),
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision_same=precision,
        recall_same=recall,
        category_scores=category_scores,
        predicted_same=tp + fp,
        parse_failures=sum(1 for r in results if r.parse_failed),
        retries=sum(r.retries for r in results),
    )


def gate_meets_floor(metrics: Metrics) -> bool:
    """True when precision(same) >= 0.90 and no category is below 0.80."""
    if metrics.precision_same < PRECISION_FLOOR:
        return False
    return all(score >= CATEGORY_FLOOR for score in metrics.category_scores.values())


async def judge_pair(judge: OpenAIJudge, pair: Pair) -> PairResult:
    """Judge one fixture pair — one request per judged memory.

    Transient errors (5xx/408/425/429 HTTP statuses, transport errors)
    are retried exactly once after a short pause; a non-transient HTTP
    error or a wholly unparseable response is recorded as a failed
    prediction (``predicted=None``) instead of aborting the run.
    """
    candidate = JudgeCandidate(memory_id=pair.id, content=pair.candidate)
    retries = 0

    def failed(reason: str) -> PairResult:
        _LOG.warning("judge_dedup: pair=%s %s", pair.id, reason)
        return PairResult(
            pair_id=pair.id,
            category=pair.category,
            gold=pair.gold,
            predicted=None,
            parse_failed=True,
            retries=retries,
        )

    for attempt in range(2):
        try:
            verdicts = await judge.judge_duplicates(pair.id, pair.memory, [candidate])
            predicted = verdicts[0].label if verdicts else None
            return PairResult(
                pair_id=pair.id,
                category=pair.category,
                gold=pair.gold,
                predicted=predicted,
                parse_failed=not verdicts,
                retries=retries,
            )
        except httpx.TransportError as exc:
            # Connection-level failure — transient by definition.
            if attempt == 0:
                retries += 1
                await asyncio.sleep(_RETRY_DELAY_SECONDS)
                continue
            return failed(f"transport error after retry: {type(exc).__name__}")
        except EngineRequestError as exc:
            if exc.status_code in _TRANSIENT_STATUSES and attempt == 0:
                retries += 1
                await asyncio.sleep(_RETRY_DELAY_SECONDS)
                continue
            return failed(f"HTTP {exc.status_code} (no retry)")
        except JudgeParseError:
            # The model answered but wholly unparseable — not transient.
            return failed("wholly unparseable response")
    raise AssertionError("unreachable — every loop path returns")


async def run_pairs(judge: OpenAIJudge, pairs: Sequence[Pair]) -> list[PairResult]:
    """Judge every pair sequentially — one request per pair.

    Sequential on purpose: the local endpoint is single-tenant and the
    hosted free tier allows 3 concurrent requests; a calibration run
    should not race either.
    """
    return [await judge_pair(judge, pair) for pair in pairs]


def compute_cost(
    prompt_tokens: int, completion_tokens: int, price_in: float, price_out: float
) -> float:
    """USD cost of a token count at per-million-token prices."""
    return (
        prompt_tokens / 1_000_000 * price_in + completion_tokens / 1_000_000 * price_out
    )


def render_section(
    *,
    label: str,
    model_id: str,
    host: str,
    timestamp: str,
    metrics: Metrics,
    counts: object,
    plan_prices: tuple[float, float],
    gen_prices: tuple[float, float],
    cost_plan: float,
    cost_gen: float,
) -> str:
    """Render one model's RESULTS.md subsection (facts only).

    The pin decision and the overall gate verdict are recorded
    separately, after every candidate has run — this section reports
    measurements, not decisions.
    """
    prompt_tokens = getattr(counts, "prompt_tokens", 0)
    completion_tokens = getattr(counts, "completion_tokens", 0)
    total_tokens = getattr(counts, "total_tokens", 0)
    calls = getattr(counts, "calls", 0)
    floor_ok = gate_meets_floor(metrics)
    lines = [
        f"### {label} — `{model_id}` ({host}) — {timestamp}",
        "",
        f"- Fixture: {metrics.pairs} pairs (12 per category), one request per pair",
        f"- Calls: {calls} | prompt tokens: {prompt_tokens} | "
        f"completion tokens: {completion_tokens} | total tokens: {total_tokens}",
        f"- **precision(same): {metrics.precision_same:.4f}** "
        f"(TP={metrics.true_positives}, FP={metrics.false_positives}) | "
        f"**recall(same): {metrics.recall_same:.4f}** "
        f"(FN={metrics.false_negatives})",
    ]
    for category in ALL_CATEGORIES:
        kind = "recall(same)" if category in POSITIVE_CATEGORIES else "non-same correct"
        lines.append(f"- {category}: {metrics.category_scores[category]:.4f} ({kind})")
    lines += [
        f"- Parse failures (no schema verdict): {metrics.parse_failures} | "
        f"transient retries: {metrics.retries}",
        f"- Cost at plan prices (${plan_prices[0]}/${plan_prices[1]} per M): "
        f"${cost_plan:.4f}",
        f"- Cost at generated prices (${gen_prices[0]}/${gen_prices[1]} per M): "
        f"${cost_gen:.4f}",
        f"- Floor check (precision >= {PRECISION_FLOOR}, every category >= "
        f"{CATEGORY_FLOOR}): {'MEETS FLOOR' if floor_ok else 'BELOW FLOOR'}",
        "",
    ]
    return "\n".join(lines)


def append_section(results_path: Path, body: str) -> None:
    """Append the segment header (once) plus *body* to RESULTS.md.

    RESULTS.md is append-only (segment 3.20): the ``## Segment 3.20 —
    Stage gate J`` header is written the first time and never repeated;
    every later invocation appends its subsection below.
    """
    existing = results_path.read_text(encoding="utf-8") if results_path.exists() else ""
    prefix = "" if SECTION_HEADER in existing else f"\n\n{SECTION_HEADER}\n"
    with results_path.open("a", encoding="utf-8") as handle:
        handle.write(f"{prefix}\n{body}\n")


def build_parser() -> argparse.ArgumentParser:
    """The runner's command-line surface."""
    parser = argparse.ArgumentParser(
        description=(
            "Stage gate J calibration: judge the labelled fixture with one "
            "model and append the result to eval/RESULTS.md (append-only)."
        )
    )
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument(
        "--label",
        required=True,
        help="human label for this run (candidate N / reference)",
    )
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--base-url", required=True, help="e.g. https://ollama.com/v1")
    parser.add_argument(
        "--api-key-env",
        default=DEFAULT_API_KEY_ENV,
        help=f"env var carrying the API key (default {DEFAULT_API_KEY_ENV}; "
        'use "" for keyless local endpoints)',
    )
    parser.add_argument(
        "--host", default="", help="short host description for the record"
    )
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument(
        "--plan-price-in", type=float, default=0.0, help="plan $/M input tokens"
    )
    parser.add_argument(
        "--plan-price-out", type=float, default=0.0, help="plan $/M output tokens"
    )
    parser.add_argument(
        "--gen-price-in", type=float, default=0.0, help="generated $/M input tokens"
    )
    parser.add_argument(
        "--gen-price-out", type=float, default=0.0, help="generated $/M output tokens"
    )
    return parser


async def _run_async(
    args: argparse.Namespace, pairs: list[Pair]
) -> tuple[object, object]:
    preset = JudgePreset(
        model_id=args.model_id,
        engine="openai",
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        timeout=args.timeout,
    )
    judge = OpenAIJudge(preset)
    try:
        results = await run_pairs(judge, pairs)
        return results, judge.counts
    finally:
        await judge.close()


def main(argv: Sequence[str] | None = None) -> int:
    """Run one calibration and append its record to RESULTS.md."""
    args = build_parser().parse_args(argv)
    pairs = load_pairs(args.fixture)
    started = time.monotonic()
    results, counts = asyncio.run(_run_async(args, pairs))
    elapsed = time.monotonic() - started
    metrics = compute_metrics(results)

    prompt_tokens = getattr(counts, "prompt_tokens", 0)
    completion_tokens = getattr(counts, "completion_tokens", 0)
    cost_plan = compute_cost(
        prompt_tokens, completion_tokens, args.plan_price_in, args.plan_price_out
    )
    cost_gen = compute_cost(
        prompt_tokens, completion_tokens, args.gen_price_in, args.gen_price_out
    )
    timestamp = datetime.now(UTC).isoformat(timespec="seconds")
    section = render_section(
        label=args.label,
        model_id=args.model_id,
        host=args.host or args.base_url,
        timestamp=timestamp,
        metrics=metrics,
        counts=counts,
        plan_prices=(args.plan_price_in, args.plan_price_out),
        gen_prices=(args.gen_price_in, args.gen_price_out),
        cost_plan=cost_plan,
        cost_gen=cost_gen,
    )
    append_section(args.results, section)

    print(section)
    print(
        f"[judge_dedup] {args.model_id}: precision(same)="
        f"{metrics.precision_same:.4f} recall(same)={metrics.recall_same:.4f} "
        f"tokens={getattr(counts, 'total_tokens', 0)} "
        f"cost_plan=${cost_plan:.4f} cost_gen=${cost_gen:.4f} "
        f"elapsed={elapsed:.1f}s -> appended to {args.results}"
    )
    guard_hit = max(cost_plan, cost_gen) > _COST_GUARD_USD
    if guard_hit:
        print(
            f"[judge_dedup] WARNING: cost guard (~${_COST_GUARD_USD}) exceeded "
            f"for {args.model_id} — stop this model per the budget rule.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
