"""Report tables and statistics for the usefulness eval (B7).

Segment B7 of the loci usefulness evaluation (plan
``docs/plan/2026-12-30-loci-usefulness-eval.md`` §1 pass thresholds, §2
metrics, §3.3 two-axis layout, §7 steps 7-9, §9 table row B7).  It reads the
two artifacts the earlier segments already write — B5's raw suite summary
(``smoke-summary.json``: turns, tool calls, the four token counters, wall
clock, marks, violations, store audit) and B6's blind grades
(``grades.json``: score, abstained, hallucinated, id_hit per answer) — joins
them per ``(task_id, condition)`` cell and renders §7 step 9's report shape:

* paired differences ``ON - OFF`` for accuracy, ``T`` (turns), ``K`` (tool
  calls), ``in_billed``, the cached-in fraction, ``out`` and wall-clock;
* each difference as median and mean with a 10 000-sample paired bootstrap
  95 % percentile interval (the Phase 0 convention of ``eval/RESULTS.md``:
  10k resamples, percentile 2.5/97.5, seed 42 — the same method as
  ``eval/bench_lancedb_evidence.py``);
* McNemar ``b``/``c`` discordant counts on accuracy with the exact two-sided
  binomial p-value;
* the §1 threshold table with pass/fail per row, and an explicit
  *not applicable* verdict for every row this batch does not measure (FILES
  arm, C subset, frozen families, handoff, public-dataset evidence rows);
* the per-model/per-arm cost table priced from the §2 ``models.dev`` rows,
  with grader and agreement cost kept in their own rows;
* abstention and hallucination rates beside accuracy, plus the mechanical
  ``id_hit`` count;
* the "memory reached" split — briefed, recalled-only, never reached — and
  the recall-usage counts;
* timeout, cap, protocol-violation and isolation-label counts, because §4.4
  marks a violating cell invalid and §7 step 9 keeps invalid and timed-out
  cells visible with their reasons;
* the R0 hard exclusion (strategy review 2026-12-31, G1/G3): a cell carrying a
  hard code (``store_access``, ``store_written``, ``workspace_changed``,
  ``credential_in_output``) leaves every paired statistic, McNemar count, arm
  mean and cost row and is counted in the ``excluded`` row of its arm, while a
  soft code (an image path, the run's own agent home) only labels it.  The old
  as-scored numbers stay printed beside the new ones, so the delta the
  exclusion makes is visible rather than asserted.

The report always states its own size: this batch is five M pairs, so the
intervals are wide by construction and no row is a product verdict.

Everything is deterministic Python over files: no network, no model calls, no
clock.  The bootstrap is seeded and resamples the sorted task pairs, so one
batch renders the same intervals on every machine; the cost table is an
estimate from the §2 price snapshot, never a bill; unknown models are
reported as unpriced instead of scored at zero.  The private inputs stay
private (§8 rule 7): the report carries aggregates and booleans, never a
candidate answer, a memory id or a gold answer.

CLI::

    python -m eval.usefulness.report \
        --summary eval/data/usefulness/smoke-batch/smoke-summary.json \
        --grades eval/data/usefulness/smoke-batch/grades.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from eval.usefulness.grader import GRADER_SCHEMA
from eval.usefulness.launchers.pi import (
    HARD_VIOLATION_CODES,
    SOFT_VIOLATION_CODES,
)
from eval.usefulness.run import (
    BATCH_SCHEMA,
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_TASKS_PATH,
    CellRow,
    Task,
    load_tasks_file,
)

#: Schema tag of ``report.json``.
REPORT_SCHEMA = "eval-usefulness/report/1"

#: Paired-bootstrap resample count and seed (§7 step 9; the Phase 0
#: convention of ``eval/RESULTS.md`` and ``bootstrap_chain.py``).
BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 42

#: Percentile interval of every bootstrap statistic.
CONFIDENCE = 0.95

#: §1 pass thresholds that a five-pair M smoke can speak to.
ACCURACY_MIN_DELTA = 0.30
TURNS_MIN_MARGIN = 1.0
TURNS_MIN_FRACTION = 0.25
BILLED_MAX_FACTOR = 1.10

#: Binary accuracy for McNemar: a full pass is score 1.0.  A 0.5 partial answer
#: is not a pass for the discordant counts, while the accuracy mean keeps it
#: (the two instruments are reported side by side, never merged).
MCNEMAR_PASS_SCORE = 1.0

#: The arm ON is measured against (§1): ``off`` is memory-versus-nothing,
#: ``files`` is memory-versus-the-same-facts-as-dated-text-files.
COMPARATOR_OFF = "off"
COMPARATOR_FILES = "files"
COMPARATOR_ON = "on"

#: The C (control) caveat carried by every C row until R2 stages the pinned
#: checkout: ``run.py`` forces ``workspace="empty"``, so no C cell ever saw the
#: checkout the C tasks are written against.
C_CAVEAT = (
    "C remains an invalid control: the driver forces workspace=empty, so no "
    "C cell got the pinned checkout and the row measures guessing or "
    "pretraining, not recall harm (R2 stages the read-only checkout)."
)

#: The R0 caveat carried by the as-scored columns.
HARD_EXCLUSION_CAVEAT = (
    "as-scored keeps every graded cell (the old, unsupported headline); "
    "hard-exclusion drops each cell carrying a hard code — store_access, "
    "store_written, workspace_changed, credential_in_output — from every "
    "paired statistic, McNemar count, arm mean and cost row (G1/G3)."
)

#: §1 threshold that only the FILES comparator can speak to.
ACCURACY_MIN_DELTA_FILES = 0.15

#: §2 price snapshot of ``models.dev`` (provider ``ollama-cloud``), USD per
#: 1M tokens: input, cache-read, output.  Pulled 2026-12-29 by the design;
#: embedded here because B7's file budget carries no separate ``pricing.json``
#: (recorded as a deviation).
PRICING_SNAPSHOT = "models.dev ollama-cloud, pulled 2026-12-29 (§2)"

#: Tool names whose results count as recall usage (§2 "Recall usage").
RECALL_SUFFIXES: tuple[str, ...] = ("loci_recall", "loci_fetch")

#: The one sentence every report carries (§7 step 9: a smoke is not a verdict).
SMOKE_CAVEAT_TEMPLATE = (
    "n={pairs} pairs: this is a smoke, not a verdict — the paired bootstrap "
    "intervals are wide by construction and no threshold row is a product "
    "claim."
)


def smoke_caveat(pairs: int) -> str:
    """Return the smoke caveat, sized to the batch that is being reported."""
    return SMOKE_CAVEAT_TEMPLATE.format(pairs=pairs)


#: Deviations of this report from the design text, printed with every report.
DEVIATIONS: tuple[str, ...] = (
    "The bootstrap is pure-Python random.Random(42) over the sorted task "
    "pairs, the same 10k resamples and percentile 2.5/97.5 as "
    "bootstrap_chain.py; the RNG differs from numpy's default_rng(42), so the "
    "bounds match in method, not bit for bit.",
    "McNemar's binary pass is score 1.0; a 0.5 partial answer is not a pass "
    "for the discordant counts, while the accuracy mean keeps it.  Both "
    "instruments are reported side by side and never merged.",
    "Cost uses the §2 price rows embedded in this module (models.dev "
    "snapshot 2026-12-29) instead of a checked-in pricing.json; cache-read is "
    "priced at the cache-read row, and B6's un-discounted grader figure is "
    "quoted beside it.  A model absent from the table is reported unpriced, "
    "never costed at zero.",
    "The memory-reached split is by delivered memory (briefing ids, recall "
    "calls) with gold-id membership only when the private corpus is readable; "
    "memory ids, questions and answers are never printed (§8 rule 7).",
    "Batch-level store fingerprints live in the batch manifest and B5's raw "
    "report; this report's store-integrity row reads each cell's own store "
    "audit.",
    "The FILES arm, the C subset, the frozen families, the handoff row and "
    "the public-dataset evidence rows were not run in this batch, so their "
    "threshold rows are marked not applicable — never passed.",
)


class ReportError(ValueError):
    """Raised when the artifacts cannot be joined into a report.

    A missing or mismatched schema, a duplicate cell, or a grade whose task
    never ran means the tables would silently disagree with the batch;
    failing loudly beats printing a plausible report.
    """


# ---------------------------------------------------------------------------
# Prices
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PriceRow:
    """One ``models.dev`` price row, USD per 1M tokens (§2)."""

    input: float
    cache_read: float
    output: float

    def to_dict(self) -> dict[str, float]:
        """Return the row as a JSON mapping."""
        return {
            "input": self.input,
            "cache_read": self.cache_read,
            "output": self.output,
        }


#: §2 price table.  Cache-read is a real price, not a discount applied after.
PRICES_USD_PER_MTOK: dict[str, PriceRow] = {
    "glm-5.4": PriceRow(input=1.40, cache_read=0.26, output=4.40),
    "glm-5.3-flash": PriceRow(input=0.15, cache_read=0.03, output=0.50),
    "gemma4:31b": PriceRow(input=0.14, cache_read=0.05, output=0.40),
    "deepseek-v4.1-flash": PriceRow(input=0.15, cache_read=0.003, output=0.60),
    "gpt-oss:120b": PriceRow(input=0.15, cache_read=0.014, output=0.60),
    "kimi-k2.6": PriceRow(input=0.95, cache_read=0.16, output=4.00),
}


def bare_model_id(model: str) -> str:
    """Return ``model`` without its provider prefix (``ollama-cloud/x`` → ``x``)."""
    return model.rsplit("/", 1)[-1].strip()


def price_row(model: str) -> PriceRow | None:
    """Return the price row of ``model``, ``None`` when it is not in §2."""
    return PRICES_USD_PER_MTOK.get(bare_model_id(model))


def estimate_cost(
    model: str,
    *,
    in_uncached: int,
    cached_in: int,
    out: int,
) -> float | None:
    """Return the estimated USD cost of one usage, ``None`` when unpriced.

    Args:
        model: ``provider/model`` id (or the bare id).
        in_uncached: Prompt tokens billed at the input price.
        cached_in: Prompt tokens served from cache, billed at the cache-read
            price.
        out: Generated tokens.

    Returns:
        The estimate in USD, or ``None`` for a model absent from §2 — such a
        row is reported as unpriced, never costed at zero.
    """
    row = price_row(model)
    if row is None:
        return None
    per_million = (
        in_uncached * row.input + cached_in * row.cache_read + out * row.output
    )
    return per_million / 1_000_000


# ---------------------------------------------------------------------------
# Bootstrap and McNemar
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Interval:
    """A percentile confidence interval (low, high)."""

    low: float
    high: float

    def to_dict(self) -> dict[str, float]:
        """Return the interval as a JSON mapping."""
        return {"low": self.low, "high": self.high}


def _percentile(sorted_values: Sequence[float], quantile: float) -> float:
    """Return the linear-interpolated ``quantile`` of sorted values.

    ``quantile`` is a fraction in [0, 1]; the position is ``q * (n - 1)`` and
    the value is interpolated between the two neighbours, which reproduces
    numpy's default percentile method for the same inputs.

    Raises:
        ValueError: When the sequence is empty.
    """
    if not sorted_values:
        raise ValueError("percentile of no values")
    position = quantile * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


@dataclass(frozen=True, slots=True)
class BootstrapStat:
    """Paired-bootstrap summary of one sequence of ON - OFF differences."""

    pairs: int
    mean: float
    median: float
    mean_ci: Interval
    median_ci: Interval
    p_le_zero: float

    def to_dict(self) -> dict[str, Any]:
        """Return the statistic as a JSON mapping."""
        return {
            "pairs": self.pairs,
            "mean": self.mean,
            "median": self.median,
            "mean_ci": self.mean_ci.to_dict(),
            "median_ci": self.median_ci.to_dict(),
            "p_le_zero": self.p_le_zero,
        }


def paired_bootstrap(
    differences: Sequence[float],
    *,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
    confidence: float = CONFIDENCE,
) -> BootstrapStat:
    """Resample one batch's paired differences and summarise them.

    The resample draws ``pairs`` indices with replacement, ``samples`` times
    (10 000 by default, §7 step 9), and records the mean and median of each
    draw.  The interval is the percentile band of those draws, and
    ``p_le_zero`` is the share of draws whose mean is at or below zero — the
    paired-bootstrap companion of "the CI excludes 0".

    Args:
        differences: Per-task ``ON - OFF`` differences, one per pair.  The
            order is fixed by the caller (sorted task ids), so the seed alone
            reproduces the interval.
        samples: Resample count.
        seed: Resample seed (the repo's Phase 0 seed, 42).
        confidence: Two-sided confidence level, e.g. 0.95.

    Returns:
        The :class:`BootstrapStat`.

    Raises:
        ReportError: When there is no difference or the settings are invalid.
    """
    values = [float(value) for value in differences]
    if not values:
        raise ReportError("no paired differences to bootstrap")
    if samples < 1:
        raise ReportError(f"bootstrap samples must be >= 1, got {samples}")
    if not 0.0 < confidence < 1.0:
        raise ReportError(f"confidence must be in (0, 1), got {confidence}")
    rng = random.Random(seed)
    count = len(values)
    means: list[float] = []
    medians: list[float] = []
    for _ in range(samples):
        draw = [values[rng.randrange(count)] for _ in range(count)]
        means.append(statistics.fmean(draw))
        medians.append(statistics.median(draw))
    means.sort()
    medians.sort()
    tail = (1.0 - confidence) / 2.0
    return BootstrapStat(
        pairs=count,
        mean=statistics.fmean(values),
        median=statistics.median(values),
        mean_ci=Interval(
            low=_percentile(means, tail),
            high=_percentile(means, 1.0 - tail),
        ),
        median_ci=Interval(
            low=_percentile(medians, tail),
            high=_percentile(medians, 1.0 - tail),
        ),
        p_le_zero=sum(1 for value in means if value <= 0.0) / samples,
    )


@dataclass(frozen=True, slots=True)
class McNemar:
    """McNemar's discordant counts on binary accuracy and the exact p-value."""

    b: int
    c: int
    pass_score: float
    p_value: float

    @property
    def discordant(self) -> int:
        """Return the number of discordant pairs (b + c)."""
        return self.b + self.c

    def to_dict(self) -> dict[str, Any]:
        """Return the counts as a JSON mapping."""
        return {
            "b_off_fail_on_pass": self.b,
            "c_off_pass_on_fail": self.c,
            "discordant": self.discordant,
            "pass_score": self.pass_score,
            "exact_p_two_sided": self.p_value,
        }


def mcnemar_exact(b: int, c: int, *, pass_score: float = MCNEMAR_PASS_SCORE) -> McNemar:
    """Return the exact two-sided McNemar test of ``b`` against ``c``.

    With no discordant pair the test is undefined; it is reported with
    ``p = 1.0`` and the zero counts rather than dropped, so a table never
    looks like a missing row.

    Args:
        b: Pairs where OFF failed and ON passed.
        c: Pairs where OFF passed and ON failed.
        pass_score: The score that counts as a binary pass (recorded).

    Returns:
        The :class:`McNemar`.

    Raises:
        ReportError: When a count is negative.
    """
    if b < 0 or c < 0:
        raise ReportError(f"McNemar counts cannot be negative: b={b}, c={c}")
    total = b + c
    if total == 0:
        return McNemar(b=0, c=0, pass_score=pass_score, p_value=1.0)
    smaller = min(b, c)
    tail = sum(math.comb(total, index) for index in range(smaller + 1))
    p_value = min(1.0, 2.0 * tail / (2**total))
    return McNemar(b=b, c=c, pass_score=pass_score, p_value=p_value)


# ---------------------------------------------------------------------------
# Joined cells
# ---------------------------------------------------------------------------


def _mapping(value: object) -> Mapping[str, Any]:
    """Return ``value`` as a mapping, an empty one when it is not."""
    return value if isinstance(value, Mapping) else {}


def _int_or_none(value: object) -> int | None:
    """Return ``value`` as an int, ``None`` when absent or non-numeric."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(float(value))
        except ValueError:
            return None
    return None


def _float_or_none(value: object) -> float | None:
    """Return ``value`` as a float, ``None`` when absent or non-numeric."""
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _bool_or_none(value: object) -> bool | None:
    """Return ``value`` as a bool, ``None`` when it is not a boolean."""
    return value if isinstance(value, bool) else None


@dataclass(frozen=True, slots=True)
class RunMemory:
    """What one run's ``run.json`` says about memory delivery (§2)."""

    recorded: bool
    briefed_ids: tuple[str, ...] = ()
    recall_calls: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return the delivery facts as a JSON mapping (ids stay private)."""
        return {
            "recorded": self.recorded,
            "briefed_count": len(self.briefed_ids),
            "recall_calls": self.recall_calls,
        }


def read_run_memory(run_json: str | Path) -> RunMemory:
    """Read briefing ids and recall calls from one cell's ``run.json``.

    Missing, unreadable or record-less files are not an error: the batch may
    have been reported from copied artifacts, and a cell with no record has
    nothing to report.  The caller shows the gap as "not recorded" instead of
    inventing a zero.
    """
    path = Path(run_json).expanduser()
    try:
        document: Any = json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return RunMemory(recorded=False)
    data = _mapping(document)
    record = _mapping(_mapping(data.get("post_run")).get("record"))
    if not record:
        return RunMemory(recorded=False)
    raw_ids = record.get("briefed_ids")
    briefed = (
        tuple(str(value) for value in raw_ids) if isinstance(raw_ids, list) else ()
    )
    counts = _mapping(record.get("tool_counts"))
    recall_calls = 0
    for name, count in counts.items():
        suffix = str(name).rsplit("__", 1)[-1]
        if suffix in RECALL_SUFFIXES:
            recall_calls += _int_or_none(count) or 0
    return RunMemory(recorded=True, briefed_ids=briefed, recall_calls=recall_calls)


@dataclass(frozen=True, slots=True)
class CellFacts:
    """One ``(task, condition)`` cell: the instruments of §2, joined."""

    task_id: str
    subset: str
    condition: str
    order_index: int
    valid: bool
    isolation: str
    turns: int | None
    tool_calls: int | None
    in_uncached: int | None
    cached_in: int | None
    in_billed: int | None
    out: int | None
    wall_clock_s: float | None
    cached_in_fraction: float | None
    score: float | None
    abstained: bool | None
    hallucinated: bool | None
    id_hit: bool | None
    briefed_count: int
    recall_calls: int
    gold_delivered: bool | None
    marks: tuple[str, ...]
    violations: tuple[str, ...]
    store_written: bool
    memory_recorded: bool
    grep_calls: int | None = None
    """``bash`` commands that ran ``grep``, ``rg`` or ``find`` (R5, transcript)."""
    model: str = ""
    """The cell's model id.

    A pair is matched on model *and* task before any exclusion runs (R3/R4
    paired coverage): two readers' batches must never be paired with each
    other, so the pair key carries the model the cell ran under.
    """

    @property
    def hard_violations(self) -> tuple[str, ...]:
        """Return the cell's hard violation codes (they exclude it, G1/G3)."""
        return tuple(code for code in self.violations if code in HARD_VIOLATION_CODES)

    @property
    def soft_violations(self) -> tuple[str, ...]:
        """Return the cell's soft violation codes (they label it, never exclude)."""
        return tuple(code for code in self.violations if code in SOFT_VIOLATION_CODES)

    @property
    def excluded(self) -> bool:
        """Return whether a hard code removes the cell from every statistic."""
        return bool(self.hard_violations)

    def to_dict(self) -> dict[str, Any]:
        """Return the cell as a JSON mapping (aggregates and flags only)."""
        return {
            "task_id": self.task_id,
            "subset": self.subset,
            "condition": self.condition,
            "order_index": self.order_index,
            "valid": self.valid,
            "isolation": self.isolation,
            "turns": self.turns,
            "tool_calls": self.tool_calls,
            "grep_calls": self.grep_calls,
            "in_uncached": self.in_uncached,
            "cached_in": self.cached_in,
            "in_billed": self.in_billed,
            "out": self.out,
            "wall_clock_s": self.wall_clock_s,
            "cached_in_fraction": self.cached_in_fraction,
            "score": self.score,
            "abstained": self.abstained,
            "hallucinated": self.hallucinated,
            "id_hit": self.id_hit,
            "briefed_count": self.briefed_count,
            "recall_calls": self.recall_calls,
            "gold_delivered": self.gold_delivered,
            "marks": list(self.marks),
            "violations": list(self.violations),
            "store_written": self.store_written,
            "memory_recorded": self.memory_recorded,
            "hard_violations": list(self.hard_violations),
            "soft_violations": list(self.soft_violations),
            "excluded": self.excluded,
        }


def _scored_cells(
    cells: Sequence[CellFacts], *, hard_exclusion: bool
) -> list[CellFacts]:
    """Return the cells that stay in the statistics under the chosen rule.

    ``hard_exclusion`` is the R0 rule: a cell carrying any hard code (store
    access, store write, workspace change, credential echo) leaves every
    paired statistic, McNemar count, arm mean and cost row.  ``False`` keeps
    the as-scored batch so the old numbers can be printed beside the new ones.
    """
    if not hard_exclusion:
        return list(cells)
    return [cell for cell in cells if not cell.excluded]


def hard_excluded(cells: Sequence[CellFacts]) -> list[CellFacts]:
    """Return the cells a hard code removes from the statistics."""
    return [cell for cell in cells if cell.excluded]


#: The paired metrics of §7 step 9, in table order.
PAIRED_METRICS: tuple[tuple[str, str], ...] = (
    ("score", "accuracy"),
    ("turns", "T turns"),
    ("tool_calls", "K tool calls"),
    ("grep_calls", "grep calls"),
    ("in_billed", "in_billed"),
    ("cached_in_fraction", "cached-in fraction"),
    ("out", "out"),
    ("wall_clock_s", "wall-clock s"),
)


def _metric_value(cell: CellFacts, metric: str) -> float | None:
    """Return the numeric value of ``metric`` on one cell, ``None`` if absent."""
    value = getattr(cell, metric)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _pair_tasks(
    cells: Sequence[CellFacts],
    comparator: str = COMPARATOR_OFF,
    arm: str = COMPARATOR_ON,
    *,
    hard_exclusion: bool = True,
) -> tuple[tuple[str, CellFacts | None, CellFacts | None], ...]:
    """Group cells into sorted ``(task, comparator, arm)`` triples.

    The comparator is the arm the other arm is measured against: ``off`` for
    the memory-versus-nothing question, ``files`` for the
    memory-versus-the-same-facts-as-text-files question of §1, and ``off``
    again with ``arm="files"`` for the FILES - OFF read.  Under the default
    ``hard_exclusion`` every cell carrying a hard violation code leaves the
    group, so it is absent from every paired statistic and McNemar count.
    """
    kept = _scored_cells(cells, hard_exclusion=hard_exclusion)
    tasks = sorted({cell.task_id for cell in kept})
    pairs: list[tuple[str, CellFacts | None, CellFacts | None]] = []
    for task_id in tasks:
        group = [cell for cell in kept if cell.task_id == task_id]
        base = next((cell for cell in group if cell.condition == comparator), None)
        other = next((cell for cell in group if cell.condition == arm), None)
        pairs.append((task_id, base, other))
    return tuple(pairs)


@dataclass(frozen=True, slots=True)
class Coverage:
    """PAIRED COVERAGE of one comparison: how many tasks both arms keep.

    ``scheduled`` counts the tasks a cell exists for at all (either arm) after
    matching on **model and task**, before any exclusion; ``base_unflagged`` and
    ``arm_unflagged`` count the tasks each arm alone has a cell for that carries
    no hard code; ``both`` counts the tasks both arms keep, which is exactly the
    set a paired delta can rest on.  ``both / scheduled`` is the column the report
    prints beside every paired delta, so a comparison that rests on three of
    twenty-four tasks cannot read as a whole-batch result.
    """

    base: str
    arm: str
    scheduled: int
    base_unflagged: int
    arm_unflagged: int
    both: int

    @property
    def render(self) -> str:
        """Return ``both/scheduled`` for a table cell."""
        return f"{self.both}/{self.scheduled}"

    def to_dict(self) -> dict[str, Any]:
        """Return the coverage as a JSON mapping."""
        return {
            "base": self.base,
            "arm": self.arm,
            "scheduled": self.scheduled,
            "base_unflagged": self.base_unflagged,
            "arm_unflagged": self.arm_unflagged,
            "both": self.both,
            "ratio": self.render,
        }


def paired_coverage(
    cells: Sequence[CellFacts],
    *,
    comparator: str = COMPARATOR_OFF,
    arm: str = COMPARATOR_ON,
    hard_exclusion: bool = True,
) -> Coverage:
    """Return the paired coverage of one comparison (R4, issue #30).

    ``hard_exclusion=False`` keeps every cell, so the as-scored coverage can be
    printed beside the new one.

    The key is ``(model, task_id)`` and it is formed *before* the hard exclusion
    runs: a cell of another model never pairs with this arm's, and a task whose
    only cell carries a hard code is still ``scheduled`` — it simply is not
    unflagged in that arm, and not in both.  A task one arm alone covers is
    counted in that arm and not in ``both``, so the two per-arm numbers can each
    read 1/2 while the paired coverage is 0/2.
    """
    scheduled: set[tuple[str, str]] = set()
    base_clean: set[tuple[str, str]] = set()
    arm_clean: set[tuple[str, str]] = set()
    for cell in cells:
        key = (cell.model, cell.task_id)
        if cell.condition not in (comparator, arm):
            continue
        scheduled.add(key)
        if hard_exclusion and cell.excluded:
            continue
        if cell.condition == comparator:
            base_clean.add(key)
        else:
            arm_clean.add(key)
    return Coverage(
        base=comparator,
        arm=arm,
        scheduled=len(scheduled),
        base_unflagged=len(base_clean),
        arm_unflagged=len(arm_clean),
        both=len(base_clean & arm_clean),
    )


@dataclass(frozen=True, slots=True)
class PairedStat:
    """One metric's paired ON - OFF summary (§7 step 9)."""

    metric: str
    label: str
    off_median: float | None
    on_median: float | None
    off_mean: float | None
    on_mean: float | None
    bootstrap: BootstrapStat
    coverage: Coverage | None = None
    """PAIRED COVERAGE: the tasks both arms keep, out of those scheduled.

    Printed in its own column beside every paired delta, so a delta that rests
    on a handful of unflagged tasks cannot read as a batch result (R4).
    """

    def to_dict(self) -> dict[str, Any]:
        """Return the statistic as a JSON mapping."""
        return {
            "metric": self.metric,
            "label": self.label,
            "off_median": self.off_median,
            "on_median": self.on_median,
            "off_mean": self.off_mean,
            "on_mean": self.on_mean,
            "paired_coverage": None
            if self.coverage is None
            else self.coverage.to_dict(),
            **self.bootstrap.to_dict(),
        }


def paired_stats(
    cells: Sequence[CellFacts],
    *,
    comparator: str = COMPARATOR_OFF,
    arm: str = COMPARATOR_ON,
    hard_exclusion: bool = True,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[PairedStat, ...]:
    """Return the paired arm - comparator statistic of every §7 metric.

    A metric with fewer than one complete pair is omitted: a row of dashes
    would read like a measured zero.  Under ``hard_exclusion`` (the default)
    a cell with a hard violation code is in no pair at all, so it can move
    neither the medians, nor the means, nor the bootstrap interval.
    """
    coverage = paired_coverage(cells, comparator=comparator, arm=arm)
    stats: list[PairedStat] = []
    for metric, label in PAIRED_METRICS:
        offs: list[float] = []
        ons: list[float] = []
        differences: list[float] = []
        for _task_id, off, on in _pair_tasks(
            cells, comparator, arm, hard_exclusion=hard_exclusion
        ):
            if off is None or on is None:
                continue
            off_value = _metric_value(off, metric)
            on_value = _metric_value(on, metric)
            if off_value is None or on_value is None:
                continue
            offs.append(off_value)
            ons.append(on_value)
            differences.append(on_value - off_value)
        if not differences:
            continue
        stats.append(
            PairedStat(
                metric=metric,
                label=label,
                off_median=statistics.median(offs),
                on_median=statistics.median(ons),
                off_mean=statistics.fmean(offs),
                on_mean=statistics.fmean(ons),
                bootstrap=paired_bootstrap(differences, samples=samples, seed=seed),
                coverage=coverage,
            )
        )
    return tuple(stats)


def cell_accuracy(cell: CellFacts | None) -> float | None:
    """Return a cell's graded accuracy, ``None`` when it was not graded."""
    return None if cell is None else cell.score


def mcnemar_for(
    cells: Sequence[CellFacts],
    *,
    comparator: str = COMPARATOR_OFF,
    arm: str = COMPARATOR_ON,
    hard_exclusion: bool = True,
    pass_score: float = MCNEMAR_PASS_SCORE,
) -> McNemar:
    """Return the McNemar counts of the graded pairs of one batch.

    ``b`` counts a comparator fail with the other arm passing, ``c`` the
    reverse.  A hard-violation cell is in no pair, so it can add neither.
    """
    b = 0
    c = 0
    for _task_id, off, on in _pair_tasks(
        cells, comparator, arm, hard_exclusion=hard_exclusion
    ):
        off_score = cell_accuracy(off)
        on_score = cell_accuracy(on)
        if off_score is None or on_score is None:
            continue
        off_pass = off_score >= pass_score
        on_pass = on_score >= pass_score
        if off_pass == on_pass:
            continue
        if on_pass:
            b += 1
        else:
            c += 1
    return mcnemar_exact(b, c, pass_score=pass_score)


# ---------------------------------------------------------------------------
# Costs, flags, memory reach
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ArmCost:
    """One model/arm row of the §7 cost table."""

    model: str
    arm: str
    cells: int
    in_uncached: int
    cached_in: int
    in_billed: int
    out: int
    cache_read_fraction: float
    cost_usd: float | None
    excluded: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return the row as a JSON mapping."""
        return {
            "model": self.model,
            "arm": self.arm,
            "cells": self.cells,
            "excluded": self.excluded,
            "in_uncached": self.in_uncached,
            "cached_in": self.cached_in,
            "in_billed": self.in_billed,
            "out": self.out,
            "cache_read_fraction": self.cache_read_fraction,
            "cost_usd": self.cost_usd,
        }


def arm_costs(
    cells: Sequence[CellFacts], model: str, *, hard_exclusion: bool = True
) -> tuple[ArmCost, ...]:
    """Return the per-arm token and cost rows of one model (§7 step 9).

    A hard-violation cell is left out of the sums and counted in the row's
    ``excluded`` field, so an arm's cost is the cost of the cells that could
    be scored (G1: the 24 store-touching ON cells must not price the arm).
    """
    kept = _scored_cells(cells, hard_exclusion=hard_exclusion)
    arms = sorted({cell.condition for cell in cells})
    rows: list[ArmCost] = []
    for arm in arms:
        group = [cell for cell in kept if cell.condition == arm]
        excluded = (
            sum(1 for cell in cells if cell.condition == arm and cell.excluded)
            if hard_exclusion
            else 0
        )
        in_uncached = sum(cell.in_uncached or 0 for cell in group)
        cached_in = sum(cell.cached_in or 0 for cell in group)
        in_billed = sum(cell.in_billed or 0 for cell in group)
        out = sum(cell.out or 0 for cell in group)
        rows.append(
            ArmCost(
                model=model,
                arm=arm,
                cells=len(group),
                in_uncached=in_uncached,
                cached_in=cached_in,
                in_billed=in_billed,
                out=out,
                cache_read_fraction=(cached_in / in_billed if in_billed else 0.0),
                cost_usd=estimate_cost(
                    model,
                    in_uncached=in_uncached,
                    cached_in=cached_in,
                    out=out,
                ),
                excluded=excluded,
            )
        )
    return tuple(rows)


@dataclass(frozen=True, slots=True)
class GraderCost:
    """Grader (or agreement) cost, kept out of the agent's token saving (§2)."""

    role: str
    model: str
    calls: int
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    cost_usd: float | None
    recorded_usd: float | None

    def to_dict(self) -> dict[str, Any]:
        """Return the row as a JSON mapping."""
        return {
            "role": self.role,
            "model": self.model,
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.completion_tokens,
            "cost_usd": self.cost_usd,
            "recorded_usd": self.recorded_usd,
        }


def _grader_cost(role: str, entry: Mapping[str, Any]) -> GraderCost | None:
    """Build one grader cost row from a grades-file section, ``None`` if empty."""
    usage = _mapping(entry.get("usage"))
    model = str(entry.get("model") or "")
    if not model or not usage:
        return None
    prompt_tokens = _int_or_none(usage.get("prompt_tokens")) or 0
    cached_tokens = _int_or_none(usage.get("cached_tokens")) or 0
    completion_tokens = _int_or_none(usage.get("completion_tokens")) or 0
    uncached = max(0, prompt_tokens - cached_tokens)
    return GraderCost(
        role=role,
        model=model,
        calls=_int_or_none(usage.get("calls")) or 0,
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        completion_tokens=completion_tokens,
        cost_usd=estimate_cost(
            model,
            in_uncached=uncached,
            cached_in=cached_tokens,
            out=completion_tokens,
        ),
        recorded_usd=_float_or_none(entry.get("cost_usd_estimate")),
    )


@dataclass(frozen=True, slots=True)
class ArmFlags:
    """Abstention, hallucination and id-hit counts of one arm (§2)."""

    arm: str
    cells: int
    abstained: int
    hallucinated: int
    id_hits: int
    excluded: int = 0

    @property
    def abstained_rate(self) -> float:
        """Return the share of cells that abstained."""
        return self.abstained / self.cells if self.cells else 0.0

    @property
    def hallucinated_rate(self) -> float:
        """Return the share of cells that hallucinated."""
        return self.hallucinated / self.cells if self.cells else 0.0

    def to_dict(self) -> dict[str, Any]:
        """Return the counts as a JSON mapping."""
        return {
            "arm": self.arm,
            "cells": self.cells,
            "excluded": self.excluded,
            "abstained": self.abstained,
            "abstained_rate": self.abstained_rate,
            "hallucinated": self.hallucinated,
            "hallucinated_rate": self.hallucinated_rate,
            "id_hits": self.id_hits,
        }


def arm_flags(
    cells: Sequence[CellFacts], *, hard_exclusion: bool = True
) -> tuple[ArmFlags, ...]:
    """Return the verdict-flag counts per arm (§2 accuracy instruments)."""
    kept = _scored_cells(cells, hard_exclusion=hard_exclusion)
    rows: list[ArmFlags] = []
    for arm in sorted({cell.condition for cell in cells}):
        group = [cell for cell in kept if cell.condition == arm]
        excluded = (
            sum(1 for cell in cells if cell.condition == arm and cell.excluded)
            if hard_exclusion
            else 0
        )
        rows.append(
            ArmFlags(
                arm=arm,
                cells=len(group),
                abstained=sum(1 for cell in group if cell.abstained is True),
                hallucinated=sum(1 for cell in group if cell.hallucinated is True),
                id_hits=sum(1 for cell in group if cell.id_hit is True),
                excluded=excluded,
            )
        )
    return tuple(rows)


@dataclass(frozen=True, slots=True)
class MemoryReachRow:
    """One group of the memory-reached split (§2 "Recall usage")."""

    group: str
    cells: int
    passed: int
    mean_score: float | None

    def to_dict(self) -> dict[str, Any]:
        """Return the row as a JSON mapping."""
        return {
            "group": self.group,
            "cells": self.cells,
            "passed": self.passed,
            "mean_score": self.mean_score,
        }


def memory_reach(
    cells: Sequence[CellFacts], *, hard_exclusion: bool = True
) -> tuple[MemoryReachRow, ...]:
    """Split the batch by whether memory reached the agent (§2).

    ``briefed`` is a cell whose session briefing carried at least one memory
    id, ``recalled only`` one that called ``loci_recall``/``loci_fetch``
    without a briefing, ``never`` one with neither, ``unrecorded`` one whose
    run record could not be read, and ``off`` the no-memory arm.  Each group
    carries its pass count and mean score, which is the difference between a
    retrieval failure and a usage failure.
    """
    buckets: dict[str, list[CellFacts]] = {}
    for cell in _scored_cells(cells, hard_exclusion=hard_exclusion):
        if cell.condition == COMPARATOR_FILES:
            group = "files (the same facts as text files)"
        elif cell.condition != "on":
            group = "off (no memory by design)"
        elif not cell.memory_recorded:
            group = "unrecorded"
        elif cell.briefed_count > 0:
            group = "briefed"
        elif cell.recall_calls > 0:
            group = "recalled only"
        else:
            group = "never reached"
        buckets.setdefault(group, []).append(cell)
    rows: list[MemoryReachRow] = []
    for group in sorted(buckets):
        bucket = buckets[group]
        scores = [cell.score for cell in bucket if cell.score is not None]
        rows.append(
            MemoryReachRow(
                group=group,
                cells=len(bucket),
                passed=sum(1 for score in scores if score >= 1.0),
                mean_score=statistics.fmean(scores) if scores else None,
            )
        )
    return tuple(rows)


def recall_usage(
    cells: Sequence[CellFacts], *, hard_exclusion: bool = True
) -> dict[str, int]:
    """Return the recall-usage counts of §2 for the memory arm."""
    on_cells = [
        cell
        for cell in _scored_cells(cells, hard_exclusion=hard_exclusion)
        if cell.condition == "on"
    ]
    return {
        "on_cells": len(on_cells),
        "recall_calls": sum(cell.recall_calls for cell in on_cells),
        "cells_with_recall": sum(1 for cell in on_cells if cell.recall_calls > 0),
        "cells_briefed": sum(1 for cell in on_cells if cell.briefed_count > 0),
        "recorded_cells": sum(1 for cell in on_cells if cell.memory_recorded),
        "gold_delivered": sum(1 for cell in on_cells if cell.gold_delivered is True),
        "gold_checkable": sum(
            1 for cell in on_cells if cell.gold_delivered is not None
        ),
    }


# ---------------------------------------------------------------------------
# Hard exclusion (R0, G1/G3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ExclusionRow:
    """One arm's excluded-cell count: the ``excluded`` row of the report."""

    arm: str
    cells: int
    scored: int
    excluded: int
    hard_codes: tuple[tuple[str, int], ...]
    soft_codes: tuple[tuple[str, int], ...]

    def to_dict(self) -> dict[str, Any]:
        """Return the row as a JSON mapping."""
        return {
            "arm": self.arm,
            "cells": self.cells,
            "scored": self.scored,
            "excluded": self.excluded,
            "hard_codes": dict(self.hard_codes),
            "soft_codes": dict(self.soft_codes),
        }


def exclusion_rows(cells: Sequence[CellFacts]) -> tuple[ExclusionRow, ...]:
    """Return the per-arm excluded counts and the codes behind them.

    A cell is counted once under ``excluded`` when it carries at least one
    hard code; the hard and soft code columns show every code the arm hit, so
    a soft label (`/`, `/home`, the run's own agent home) is never read as a
    reason for exclusion.
    """
    rows: list[ExclusionRow] = []
    for arm in sorted({cell.condition for cell in cells}):
        group = [cell for cell in cells if cell.condition == arm]
        removed = [cell for cell in group if cell.excluded]
        rows.append(
            ExclusionRow(
                arm=arm,
                cells=len(group),
                scored=len(group) - len(removed),
                excluded=len(removed),
                hard_codes=tuple(
                    sorted(
                        Counter(
                            code for cell in removed for code in cell.hard_violations
                        ).items()
                    )
                ),
                soft_codes=tuple(
                    sorted(
                        Counter(
                            code for cell in group for code in cell.soft_violations
                        ).items()
                    )
                ),
            )
        )
    return tuple(rows)


@dataclass(frozen=True, slots=True)
class Comparison:
    """One arm - comparator comparison, as scored and hard-excluded."""

    label: str
    subset: str
    base: str
    arm: str
    pairs: int
    pairs_as_scored: int
    accuracy: PairedStat | None
    accuracy_as_scored: PairedStat | None
    mcnemar: McNemar
    mcnemar_as_scored: McNemar
    coverage: Coverage | None = None
    """PAIRED COVERAGE under the hard exclusion (R4)."""
    coverage_as_scored: Coverage | None = None
    """PAIRED COVERAGE with every cell kept, for comparison."""

    @property
    def excluded_pairs(self) -> int:
        """Return how many graded pairs the hard exclusion removed."""
        return self.pairs_as_scored - self.pairs

    def to_dict(self) -> dict[str, Any]:
        """Return the comparison as a JSON mapping."""
        return {
            "label": self.label,
            "subset": self.subset,
            "base": self.base,
            "arm": self.arm,
            "pairs": self.pairs,
            "pairs_as_scored": self.pairs_as_scored,
            "excluded_pairs": self.excluded_pairs,
            "accuracy": self.accuracy.to_dict() if self.accuracy else None,
            "accuracy_as_scored": (
                self.accuracy_as_scored.to_dict() if self.accuracy_as_scored else None
            ),
            "mcnemar": self.mcnemar.to_dict(),
            "mcnemar_as_scored": self.mcnemar_as_scored.to_dict(),
            "paired_coverage": None
            if self.coverage is None
            else self.coverage.to_dict(),
            "paired_coverage_as_scored": (
                None
                if self.coverage_as_scored is None
                else self.coverage_as_scored.to_dict()
            ),
        }


def _graded_pairs(
    cells: Sequence[CellFacts],
    comparator: str,
    arm: str,
    *,
    hard_exclusion: bool,
) -> int:
    """Return the number of pairs with a grade on both sides."""
    return sum(
        1
        for _task, base, other in _pair_tasks(
            cells, comparator, arm, hard_exclusion=hard_exclusion
        )
        if base is not None
        and other is not None
        and base.score is not None
        and other.score is not None
    )


def compare(
    cells: Sequence[CellFacts],
    *,
    label: str,
    subset: str,
    base: str,
    arm: str,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> Comparison:
    """Return one comparison with its as-scored and hard-excluded numbers."""
    return Comparison(
        label=label,
        subset=subset,
        base=base,
        arm=arm,
        pairs=_graded_pairs(cells, base, arm, hard_exclusion=True),
        pairs_as_scored=_graded_pairs(cells, base, arm, hard_exclusion=False),
        accuracy=_stat(
            paired_stats(
                cells,
                comparator=base,
                arm=arm,
                hard_exclusion=True,
                samples=samples,
                seed=seed,
            ),
            "score",
        ),
        accuracy_as_scored=_stat(
            paired_stats(
                cells,
                comparator=base,
                arm=arm,
                hard_exclusion=False,
                samples=samples,
                seed=seed,
            ),
            "score",
        ),
        mcnemar=mcnemar_for(cells, comparator=base, arm=arm, hard_exclusion=True),
        mcnemar_as_scored=mcnemar_for(
            cells, comparator=base, arm=arm, hard_exclusion=False
        ),
        coverage=paired_coverage(cells, comparator=base, arm=arm),
        coverage_as_scored=paired_coverage(
            cells, comparator=base, arm=arm, hard_exclusion=False
        ),
    )


def batch_comparisons(
    cells: Sequence[CellFacts],
    *,
    subset: str = "m",
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[Comparison, ...]:
    """Return the M comparisons (ON - OFF, ON - FILES, FILES - OFF) and C.

    The C comparison is ON - OFF over the C tasks and carries the
    invalid-control caveat in every render until R2 stages the checkout.
    """
    m_cells = _subset_cells(cells, "m") or list(cells)
    c_cells = _subset_cells(cells, "c")
    plan: list[tuple[str, str, str, str, Sequence[CellFacts]]] = [
        ("ON - OFF", "m", COMPARATOR_OFF, COMPARATOR_ON, m_cells),
        ("ON - FILES", "m", COMPARATOR_FILES, COMPARATOR_ON, m_cells),
        ("FILES - OFF", "m", COMPARATOR_OFF, COMPARATOR_FILES, m_cells),
    ]
    if c_cells:
        plan.append(("ON - OFF", "c", COMPARATOR_OFF, COMPARATOR_ON, c_cells))
    return tuple(
        compare(
            group_slice,
            label=label,
            subset=group,
            base=base,
            arm=arm,
            samples=samples,
            seed=seed,
        )
        for label, group, base, arm, group_slice in plan
    )


# ---------------------------------------------------------------------------
# Threshold table (§1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ThresholdRow:
    """One row of the §1 pass-threshold table."""

    name: str
    subset: str
    rule: str
    measured: str
    verdict: str

    def to_dict(self) -> dict[str, Any]:
        """Return the row as a JSON mapping."""
        return {
            "row": self.name,
            "subset": self.subset,
            "rule": self.rule,
            "measured": self.measured,
            "verdict": self.verdict,
        }


def _verdict(condition: bool) -> str:
    """Return ``pass`` for a satisfied threshold, ``fail`` otherwise."""
    return "pass" if condition else "fail"


def _stat(stats: Sequence[PairedStat], metric: str) -> PairedStat | None:
    """Return the statistic of ``metric``, ``None`` when it was not measured."""
    return next((stat for stat in stats if stat.metric == metric), None)


def _subset_cells(cells: Sequence[CellFacts], subset: str) -> list[CellFacts]:
    """Return the cells of one task subset (``m`` or ``c``)."""
    return [cell for cell in cells if (cell.subset or "").lower() == subset]


def _m_rows(
    name: str,
    rule: str,
    measured: str,
    verdict: str,
    subset: str,
) -> ThresholdRow:
    """Return one threshold row."""
    return ThresholdRow(
        name=name, subset=subset, rule=rule, measured=measured, verdict=verdict
    )


def _files_accuracy_row(
    stats_files: Sequence[PairedStat], *, subset: str
) -> ThresholdRow:
    """Build the §1 ON - FILES accuracy row from the FILES pairs."""
    accuracy = _stat(stats_files, "score")
    rule = (
        f">= +{ACCURACY_MIN_DELTA_FILES:.2f} absolute and the paired bootstrap "
        "95% CI excludes 0"
    )
    if accuracy is None:
        return _m_rows(
            "M accuracy ON - FILES",
            rule,
            "not measured in this batch (no graded FILES pair)",
            "not applicable",
            subset,
        )
    band = accuracy.bootstrap
    return _m_rows(
        "M accuracy ON - FILES",
        rule,
        (
            f"mean {band.mean:+.2f}, 95% CI "
            f"[{band.mean_ci.low:+.2f}, {band.mean_ci.high:+.2f}], "
            f"{band.pairs} pairs"
        ),
        _verdict(band.mean >= ACCURACY_MIN_DELTA_FILES and band.mean_ci.low > 0.0),
        subset,
    )


def _files_cost_row(stats_files: Sequence[PairedStat], *, subset: str) -> ThresholdRow:
    """Build the §1 ON - FILES turns and tokens row."""
    rule = (
        "median ON <= median FILES - 1 or >= 25% fewer completions, and "
        "in_billed ON <= FILES x 1.10"
    )
    turns = _stat(stats_files, "turns")
    billed = _stat(stats_files, "in_billed")
    if turns is None or turns.off_median is None or turns.on_median is None:
        return _m_rows(
            "M turns, tokens against FILES",
            rule,
            "not measured in this batch (no graded FILES pair)",
            "not applicable",
            subset,
        )
    base_median = turns.off_median
    on_median = turns.on_median
    reduction = (base_median - on_median) / base_median if base_median else 0.0
    turns_ok = (
        on_median <= base_median - TURNS_MIN_MARGIN or reduction >= TURNS_MIN_FRACTION
    )
    factor: float | None = None
    if (
        billed is not None
        and billed.off_mean
        and billed.on_mean is not None
        and billed.off_mean > 0
    ):
        factor = billed.on_mean / billed.off_mean
    tokens_ok = factor is not None and factor <= BILLED_MAX_FACTOR
    measured = (
        f"median FILES {base_median:.0f} -> ON {on_median:.0f} "
        f"(reduction {reduction:.1%}); in_billed x"
        + (f"{factor:.2f}" if factor is not None else "-")
    )
    return _m_rows(
        "M turns, tokens against FILES",
        rule,
        measured,
        _verdict(turns_ok and tokens_ok),
        subset,
    )


def _threshold_rows(
    cells: Sequence[CellFacts],
    stats: Sequence[PairedStat],
    *,
    stats_files: Sequence[PairedStat] = (),
    subset: str,
) -> tuple[ThresholdRow, ...]:
    """Build the §1 threshold table for the rows this batch can speak to."""
    rows: list[ThresholdRow] = []
    accuracy = _stat(stats, "score")
    if accuracy is None:
        accuracy_measured = "no graded pair"
        accuracy_verdict = "not applicable"
    else:
        band = accuracy.bootstrap
        accuracy_measured = (
            f"mean {band.mean:+.2f}, 95% CI "
            f"[{band.mean_ci.low:+.2f}, {band.mean_ci.high:+.2f}]"
        )
        accuracy_verdict = _verdict(
            band.mean >= ACCURACY_MIN_DELTA and band.mean_ci.low > 0.0
        )
    rows.append(
        ThresholdRow(
            name="M accuracy ON - OFF",
            subset=subset,
            rule=(
                f">= +{ACCURACY_MIN_DELTA:.2f} absolute and the paired "
                "bootstrap 95% CI excludes 0"
            ),
            measured=accuracy_measured,
            verdict=accuracy_verdict,
        )
    )

    turns = _stat(stats, "turns")
    if turns is None or turns.off_median is None or turns.on_median is None:
        rows.append(
            ThresholdRow(
                name="M turns to final",
                subset=subset,
                rule=(
                    f"median ON <= median OFF - {TURNS_MIN_MARGIN:.0f}, or >= "
                    f"{TURNS_MIN_FRACTION:.0%} fewer completions"
                ),
                measured="no paired turn count",
                verdict="not applicable",
            )
        )
    else:
        off_median = turns.off_median
        on_median = turns.on_median
        reduction = (off_median - on_median) / off_median if off_median else 0.0
        rows.append(
            ThresholdRow(
                name="M turns to final",
                subset=subset,
                rule=(
                    f"median ON <= median OFF - {TURNS_MIN_MARGIN:.0f}, or >= "
                    f"{TURNS_MIN_FRACTION:.0%} fewer completions"
                ),
                measured=(
                    f"median OFF {off_median:.0f} -> ON {on_median:.0f}; "
                    f"reduction {reduction:.1%}"
                ),
                verdict=_verdict(
                    on_median <= off_median - TURNS_MIN_MARGIN
                    or reduction >= TURNS_MIN_FRACTION
                ),
            )
        )

    billed = _stat(stats, "in_billed")
    if (
        billed is None
        or billed.off_mean is None
        or billed.on_mean is None
        or not billed.off_mean
    ):
        rows.append(
            ThresholdRow(
                name="M billed input tokens",
                subset=subset,
                rule=f"ON mean <= OFF mean x {BILLED_MAX_FACTOR:.2f}",
                measured="no paired token count",
                verdict="not applicable",
            )
        )
    else:
        mean_off = billed.off_mean
        mean_on = billed.on_mean
        factor = mean_on / mean_off if mean_off else 0.0
        rows.append(
            ThresholdRow(
                name="M billed input tokens",
                subset=subset,
                rule=f"ON mean <= OFF mean x {BILLED_MAX_FACTOR:.2f}",
                measured=(
                    f"mean OFF {mean_off:,.0f} -> ON {mean_on:,.0f} (x{factor:.2f})"
                ),
                verdict=_verdict(factor <= BILLED_MAX_FACTOR),
            )
        )

    rows.append(_files_accuracy_row(stats_files, subset=subset))
    rows.append(_files_cost_row(stats_files, subset=subset))

    m_cells = _subset_cells(cells, "m")
    c_cells = _subset_cells(cells, "c")
    if m_cells:
        invalid_m = sum(1 for cell in m_cells if not cell.valid)
        rows.append(
            _m_rows(
                "M cells valid (§4.4)",
                "zero protocol violations on the M subset",
                f"{invalid_m} of {len(m_cells)} M cells carry a violation code",
                _verdict(invalid_m == 0),
                subset,
            )
        )
    if not c_cells:
        for name, rule in (
            ("C accuracy ON - OFF", ">= -0.05 (one-sided 90% lower bound > -0.10)"),
            ("C turns, tokens", "delta turns <= +0.5 mean, delta tokens <= +15% mean"),
        ):
            rows.append(
                _m_rows(
                    name,
                    rule,
                    "not measured in this batch (no C tasks)",
                    "not applicable",
                    subset,
                )
            )
    if c_cells:
        c_stats = paired_stats(c_cells, samples=BOOTSTRAP_SAMPLES, seed=BOOTSTRAP_SEED)
        c_accuracy = _stat(c_stats, "score")
        c_rule = ">= -0.05 (one-sided 90% lower bound > -0.10)"
        if c_accuracy is None:
            rows.append(
                _m_rows(
                    "C accuracy ON - OFF",
                    c_rule,
                    "no graded C pair",
                    "not applicable",
                    subset,
                )
            )
        else:
            band = c_accuracy.bootstrap
            rows.append(
                _m_rows(
                    "C accuracy ON - OFF",
                    c_rule,
                    (
                        f"mean {band.mean:+.2f}, 95% CI "
                        f"[{band.mean_ci.low:+.2f}, {band.mean_ci.high:+.2f}], "
                        f"{band.pairs} pairs"
                    ),
                    _verdict(band.mean >= -0.05 and band.mean_ci.low > -0.10),
                    subset,
                )
            )
        c_turns = _stat(c_stats, "turns")
        c_billed = _stat(c_stats, "in_billed")
        c_cost_rule = "delta turns <= +0.5 mean, delta tokens <= +15% mean"
        if c_turns is None:
            rows.append(
                _m_rows(
                    "C turns, tokens",
                    c_cost_rule,
                    "no paired turn count",
                    "not applicable",
                    subset,
                )
            )
        else:
            d_turns = (c_turns.on_mean or 0.0) - (c_turns.off_mean or 0.0)
            c_factor = (
                (c_billed.on_mean or 0.0) / c_billed.off_mean
                if c_billed is not None and c_billed.off_mean
                else None
            )
            rows.append(
                _m_rows(
                    "C turns, tokens",
                    c_cost_rule,
                    (
                        f"mean d turns {d_turns:+.2f}; tokens x"
                        + (f"{c_factor:.2f}" if c_factor is not None else "-")
                    ),
                    _verdict(
                        d_turns <= 0.5 and (c_factor is not None and c_factor <= 1.15)
                    ),
                    subset,
                )
            )
    for name, rule, measured in (
        (
            "F frozen families ON - FILES",
            ">= +0.15 pooled on the six pilot cases",
            "not measured in this batch (no F tasks)",
        ),
        (
            "H handoff transfer",
            "every reader's off-diagonal pass count >= its diagonal - 1",
            "not measured in this batch (no handoff cells)",
        ),
    ):
        rows.append(
            ThresholdRow(
                name=name,
                subset=subset,
                rule=rule,
                measured=measured,
                verdict="not applicable",
            )
        )

    staged = sum(1 for cell in cells if cell.store_written)
    rows.append(
        ThresholdRow(
            name="Any store integrity",
            subset=subset,
            rule="zero runs with a changed sandbox store fingerprint",
            measured=f"{len(cells)} cell store audits, {staged} written",
            verdict=_verdict(staged == 0),
        )
    )
    violations = sum(len(cell.violations) for cell in cells)
    invalid = sum(1 for cell in cells if not cell.valid)
    rows.append(
        ThresholdRow(
            name="Any isolation",
            subset=subset,
            rule="zero runs with a sandbox violation (§4.4)",
            measured=(
                f"{violations} violation codes, {invalid} of {len(cells)} cells invalid"
            ),
            verdict=_verdict(violations == 0),
        )
    )
    return tuple(rows)


# ---------------------------------------------------------------------------
# Batch input
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BatchReport:
    """Everything the report needs, joined and computed."""

    suite: str
    model: str
    seed: int
    subset: str
    thinking: str | None
    summary_path: Path
    grades_path: Path
    cells: tuple[CellFacts, ...]
    stats: tuple[PairedStat, ...]
    stats_files: tuple[PairedStat, ...]
    mcnemar: McNemar
    mcnemar_files: McNemar | None
    thresholds: tuple[ThresholdRow, ...]
    costs: tuple[ArmCost, ...]
    grader_costs: tuple[GraderCost, ...]
    flags: tuple[ArmFlags, ...]
    reach: tuple[MemoryReachRow, ...]
    recall: Mapping[str, int]
    violation_codes: tuple[tuple[str, int], ...]
    isolation_labels: tuple[tuple[str, int], ...]
    capped: int
    timeouts: int
    crashed: int
    pairs: int
    unpaired: int
    samples: int
    bootstrap_seed: int
    deviations: tuple[str, ...] = DEVIATIONS
    notes: tuple[str, ...] = ()
    excluded: int = 0
    pairs_as_scored: int = 0
    exclusions: tuple[ExclusionRow, ...] = ()
    comparisons: tuple[Comparison, ...] = ()
    stats_as_scored: tuple[PairedStat, ...] = ()
    mcnemar_as_scored: McNemar | None = None
    stats_files_as_scored: tuple[PairedStat, ...] = ()
    mcnemar_files_as_scored: McNemar | None = None
    costs_as_scored: tuple[ArmCost, ...] = ()

    @property
    def violations(self) -> int:
        """Return the total number of protocol violations."""
        return sum(count for _code, count in self.violation_codes)

    @property
    def hard_codes(self) -> tuple[tuple[str, int], ...]:
        """Return the hard violation codes of the batch, counted by cell."""
        hard = Counter(code for cell in self.cells for code in cell.hard_violations)
        return tuple(sorted(hard.items()))

    @property
    def pairs_c(self) -> int:
        """Return the graded ON - OFF pairs of the C (control) subset."""
        return sum(
            1
            for _task, off, on in _pair_tasks(
                [cell for cell in self.cells if (cell.subset or "").lower() == "c"]
            )
            if off is not None
            and on is not None
            and off.score is not None
            and on.score is not None
        )

    @property
    def pairs_files(self) -> int:
        """Return the number of graded ON - FILES pairs (0 without the arm)."""
        return sum(
            1
            for _task, base, on in _pair_tasks(self.cells, COMPARATOR_FILES)
            if base is not None
            and on is not None
            and base.score is not None
            and on.score is not None
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the report as the JSON document written beside the tables."""
        return {
            "schema": REPORT_SCHEMA,
            "suite": self.suite,
            "model": self.model,
            "batch_seed": self.seed,
            "subset": self.subset,
            "thinking": self.thinking,
            "sources": {
                "summary": str(self.summary_path),
                "grades": str(self.grades_path),
            },
            "caveat": smoke_caveat(self.pairs),
            "caveat_c": C_CAVEAT,
            "caveat_hard_exclusion": HARD_EXCLUSION_CAVEAT,
            "pairs": self.pairs,
            "pairs_as_scored": self.pairs_as_scored,
            "pairs_c": self.pairs_c,
            "pairs_files": self.pairs_files,
            "excluded": self.excluded,
            "hard_codes": dict(self.hard_codes),
            "exclusions": [row.to_dict() for row in self.exclusions],
            "comparisons": [row.to_dict() for row in self.comparisons],
            "unpaired": self.unpaired,
            "cells": [cell.to_dict() for cell in self.cells],
            "paired": [stat.to_dict() for stat in self.stats],
            "paired_as_scored": [stat.to_dict() for stat in self.stats_as_scored],
            "paired_files": [stat.to_dict() for stat in self.stats_files],
            "paired_files_as_scored": [
                stat.to_dict() for stat in self.stats_files_as_scored
            ],
            "mcnemar": self.mcnemar.to_dict(),
            "mcnemar_as_scored": (
                self.mcnemar_as_scored.to_dict() if self.mcnemar_as_scored else None
            ),
            "mcnemar_files": (
                self.mcnemar_files.to_dict() if self.mcnemar_files else None
            ),
            "mcnemar_files_as_scored": (
                self.mcnemar_files_as_scored.to_dict()
                if self.mcnemar_files_as_scored
                else None
            ),
            "thresholds": [row.to_dict() for row in self.thresholds],
            "costs": [row.to_dict() for row in self.costs],
            "costs_as_scored": [row.to_dict() for row in self.costs_as_scored],
            "grader_costs": [row.to_dict() for row in self.grader_costs],
            "flags": [row.to_dict() for row in self.flags],
            "memory_reach": [row.to_dict() for row in self.reach],
            "recall_usage": dict(self.recall),
            "violations": dict(self.violation_codes),
            "isolation_labels": dict(self.isolation_labels),
            "caps": {
                "capped": self.capped,
                "timeouts": self.timeouts,
                "crashed": self.crashed,
            },
            "bootstrap": {
                "samples": self.samples,
                "seed": self.bootstrap_seed,
                "confidence": CONFIDENCE,
            },
            "pricing": {
                "snapshot": PRICING_SNAPSHOT,
                "rows": {
                    model: row.to_dict() for model, row in PRICES_USD_PER_MTOK.items()
                },
            },
            "deviations": list(self.deviations),
            "notes": list(self.notes),
        }


def _read_json(path: Path) -> dict[str, Any]:
    """Read one JSON document, raising :class:`ReportError` on failure."""
    try:
        document: Any = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ReportError(f"cannot read {path}: {exc}") from exc
    except ValueError as exc:
        raise ReportError(f"{path} is not JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise ReportError(f"{path} does not hold a JSON object")
    return document


def _grades_by_cell(
    grades: Mapping[str, Any],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Index the grades file's cells by ``(task_id, condition)``."""
    raw = grades.get("cells")
    if not isinstance(raw, list) or not raw:
        raise ReportError("grades file carries no cells")
    indexed: dict[tuple[str, str], dict[str, Any]] = {}
    for record in raw:
        entry = _mapping(record)
        key = (str(entry.get("task_id") or ""), str(entry.get("condition") or ""))
        if not key[0] or not key[1]:
            raise ReportError("a grades cell has no task or condition")
        if key in indexed:
            raise ReportError(f"grades file repeats the cell {key[0]} {key[1]}")
        indexed[key] = dict(entry)
    return indexed


def _summary_cells(summary: Mapping[str, Any]) -> tuple[CellRow, ...]:
    """Read the suite summary's cells, refusing a foreign schema."""
    if summary.get("schema") != BATCH_SCHEMA:
        raise ReportError(
            f"unknown batch schema: {summary.get('schema')!r} (expected {BATCH_SCHEMA})"
        )
    raw = summary.get("cells")
    if not isinstance(raw, list) or not raw:
        raise ReportError("suite summary carries no cells")
    return tuple(CellRow.from_dict(_mapping(record)) for record in raw)


def _cell_facts(
    row: CellRow,
    grade: Mapping[str, Any],
    task: Task | None,
    *,
    read_runs: bool,
    notes: list[str],
    model: str = "",
) -> CellFacts:
    """Join one summary cell with its grade and, when readable, its run record."""
    metrics = row.metrics
    memory = read_run_memory(row.run_json) if read_runs else RunMemory(recorded=False)
    if not memory.recorded:
        briefed_count = _int_or_none(metrics.get("briefed_ids")) or 0
        memory_recorded = False
    else:
        briefed_count = len(memory.briefed_ids)
        memory_recorded = True
    gold_delivered: bool | None = None
    if task is not None and task.source_memory_id:
        gold_delivered = (
            task.source_memory_id in memory.briefed_ids if memory.recorded else None
        )
    in_billed = _int_or_none(metrics.get("in_billed"))
    cached_in = _int_or_none(metrics.get("cached_in"))
    fraction = cached_in / in_billed if in_billed and cached_in is not None else None
    if read_runs and not memory_recorded:
        notes.append(
            f"{row.task_id} {row.condition}: run record unreadable, memory "
            "delivery shown as unrecorded"
        )
    return CellFacts(
        task_id=row.task_id,
        subset=row.subset,
        condition=row.condition,
        order_index=row.order_index,
        valid=row.valid,
        isolation=str(metrics.get("isolation") or "unrecorded"),
        turns=_int_or_none(metrics.get("turns")),
        tool_calls=_int_or_none(metrics.get("tool_calls")),
        in_uncached=_int_or_none(metrics.get("in_uncached")),
        cached_in=cached_in,
        in_billed=in_billed,
        out=_int_or_none(metrics.get("out")),
        wall_clock_s=_float_or_none(metrics.get("wall_clock_s")),
        cached_in_fraction=fraction,
        score=_float_or_none(grade.get("score")),
        abstained=_bool_or_none(grade.get("abstained")),
        hallucinated=_bool_or_none(grade.get("hallucinated")),
        id_hit=_bool_or_none(grade.get("id_hit")),
        briefed_count=briefed_count,
        recall_calls=memory.recall_calls,
        gold_delivered=gold_delivered,
        marks=row.marks,
        violations=row.violations,
        store_written=bool(_mapping(row.store).get("written")),
        memory_recorded=memory_recorded,
        grep_calls=_int_or_none(metrics.get("grep_calls")),
        model=model,
    )


def load_batch(
    summary_path: str | Path,
    grades_path: str | Path,
    *,
    tasks_path: str | Path | None = None,
    read_runs: bool = True,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> BatchReport:
    """Join a B5 suite summary with a B6 grades file into the §7 report model.

    Args:
        summary_path: The suite summary (``smoke-summary.json``).
        grades_path: The blind grades (``grades.json``).
        tasks_path: The private audited corpus, read for the gold memory id of
            each task when it is available; ``None`` skips the gold-id check.
        read_runs: Read each cell's ``run.json`` for briefing ids and recall
            calls.  ``False`` shows memory delivery as unrecorded.
        samples: Bootstrap resample count.
        seed: Bootstrap seed.

    Returns:
        The :class:`BatchReport`, joined and computed.

    Raises:
        ReportError: When a schema, a duplicate cell or the model/suite pairing
            disagrees between the two artifacts.
    """
    summary_file = Path(summary_path).expanduser()
    grades_file = Path(grades_path).expanduser()
    summary = _read_json(summary_file)
    grades = _read_json(grades_file)
    if grades.get("schema") != GRADER_SCHEMA:
        raise ReportError(
            f"unknown grades schema: {grades.get('schema')!r} "
            f"(expected {GRADER_SCHEMA})"
        )
    rows = _summary_cells(summary)
    indexed = _grades_by_cell(grades)
    suite = str(summary.get("suite") or "smoke")
    model = str(summary.get("model") or "")
    if grades.get("suite") != suite or grades.get("model") != model:
        raise ReportError(
            "grades file belongs to another batch: "
            f"{grades.get('suite')!r}/{grades.get('model')!r} != "
            f"{suite!r}/{model!r}"
        )
    tasks: dict[str, Task] = {}
    if tasks_path is not None:
        corpus = load_tasks_file(tasks_path, expected_sha256=None)
        tasks = {task.task_id: task for task in corpus.tasks}
    notes: list[str] = []
    cells: list[CellFacts] = []
    seen: set[tuple[str, str]] = set()
    for row in rows:
        key = (row.task_id, row.condition)
        if key in seen:
            raise ReportError(
                f"suite summary repeats the cell {row.task_id} {row.condition}"
            )
        seen.add(key)
        grade = indexed.get(key)
        if grade is None:
            raise ReportError(
                f"cell {row.task_id} {row.condition} has no grade; "
                "grade the batch before reporting it"
            )
        cells.append(
            _cell_facts(
                row,
                grade,
                tasks.get(row.task_id),
                read_runs=read_runs,
                notes=notes,
                model=model,
            )
        )
    orphaned = sorted(set(indexed) - seen)
    if orphaned:
        raise ReportError(
            "grades file holds cells the summary never ran: "
            + ", ".join(f"{task} {condition}" for task, condition in orphaned)
        )
    ordered = tuple(sorted(cells, key=lambda cell: (cell.task_id, cell.order_index)))
    missing_usage = sum(
        1 for cell in ordered if cell.in_billed is None or cell.out is None
    )
    if missing_usage:
        notes.append(
            f"{missing_usage} cells carry no token usage; the cost rows treat "
            "their tokens as zero"
        )
    pairs = _pair_tasks(ordered)
    # The M subset is the subset the §1 thresholds are written for; a batch with
    # C tasks reports its ON - OFF summary on M alone and scores C in its own rows.
    m_cells = [cell for cell in ordered if (cell.subset or "").lower() == "m"]
    base_cells: Sequence[CellFacts] = m_cells or ordered
    stats = paired_stats(base_cells, samples=samples, seed=seed)
    mcnemar = mcnemar_for(base_cells)
    has_files = any(cell.condition == COMPARATOR_FILES for cell in base_cells)
    stats_files = (
        paired_stats(
            base_cells, comparator=COMPARATOR_FILES, samples=samples, seed=seed
        )
        if has_files
        else ()
    )
    mcnemar_files = (
        mcnemar_for(base_cells, comparator=COMPARATOR_FILES) if has_files else None
    )
    # The R0 rescan keeps both readings of the same grades: the old as-scored
    # pair (every graded cell) and the hard-exclusion pair (no cell with a hard
    # code), so the delta the exclusion makes is visible instead of asserted.
    stats_as_scored = paired_stats(
        base_cells, hard_exclusion=False, samples=samples, seed=seed
    )
    mcnemar_as_scored = mcnemar_for(base_cells, hard_exclusion=False)
    stats_files_as_scored = (
        paired_stats(
            base_cells,
            comparator=COMPARATOR_FILES,
            hard_exclusion=False,
            samples=samples,
            seed=seed,
        )
        if has_files
        else ()
    )
    mcnemar_files_as_scored = (
        mcnemar_for(base_cells, comparator=COMPARATOR_FILES, hard_exclusion=False)
        if has_files
        else None
    )
    exclusions = exclusion_rows(ordered)
    subset = str(summary.get("subset") or (ordered[0].subset if ordered else "m"))
    marks = Counter(mark for cell in ordered for mark in cell.marks)
    capped = marks.get("capped", 0) + marks.get("timeout", 0)
    timeouts = marks.get("timeout", 0)
    crashed = sum(count for mark, count in marks.items() if mark.startswith("exit_"))
    grader_section = _mapping(grades.get("grader"))
    agreement_section = _mapping(grades.get("agreement"))
    grader_costs = tuple(
        cost
        for cost in (
            _grader_cost("grader", grader_section),
            _grader_cost("agreement", agreement_section),
        )
        if cost is not None
    )
    report = BatchReport(
        suite=suite,
        model=model,
        seed=_int_or_none(summary.get("seed")) or 0,
        subset=subset,
        thinking=(
            str(summary["thinking"])
            if isinstance(summary.get("thinking"), str)
            else None
        ),
        summary_path=summary_file,
        grades_path=grades_file,
        cells=ordered,
        stats=stats,
        stats_files=stats_files,
        mcnemar=mcnemar,
        mcnemar_files=mcnemar_files,
        thresholds=(),
        costs=arm_costs(ordered, model),
        grader_costs=grader_costs,
        flags=arm_flags(ordered),
        reach=memory_reach(ordered),
        recall=recall_usage(ordered),
        violation_codes=tuple(
            sorted(
                Counter(code for cell in ordered for code in cell.violations).items()
            )
        ),
        isolation_labels=tuple(
            sorted(Counter(cell.isolation for cell in ordered).items())
        ),
        capped=capped,
        timeouts=timeouts,
        crashed=crashed,
        pairs=sum(
            1
            for _task, off, on in _pair_tasks(base_cells)
            if off is not None
            and on is not None
            and off.score is not None
            and on.score is not None
        ),
        unpaired=sum(1 for _task, off, on in pairs if off is None or on is None),
        samples=samples,
        bootstrap_seed=seed,
        notes=tuple(notes),
        excluded=sum(1 for cell in ordered if cell.excluded),
        pairs_as_scored=sum(
            1
            for _task, off, on in _pair_tasks(base_cells, hard_exclusion=False)
            if off is not None
            and on is not None
            and off.score is not None
            and on.score is not None
        ),
        exclusions=exclusions,
        comparisons=batch_comparisons(
            ordered, subset=subset, samples=samples, seed=seed
        ),
        stats_as_scored=stats_as_scored,
        mcnemar_as_scored=mcnemar_as_scored,
        stats_files_as_scored=stats_files_as_scored,
        mcnemar_files_as_scored=mcnemar_files_as_scored,
        costs_as_scored=arm_costs(ordered, model, hard_exclusion=False),
    )
    return replace(
        report,
        thresholds=_threshold_rows(
            ordered, stats, stats_files=stats_files, subset=subset
        ),
    )


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Return a fixed-width text table with a rule under the header."""
    widths: list[int] = []
    for index in range(len(headers)):
        width = len(headers[index])
        for row in rows:
            width = max(width, len(row[index]))
        widths.append(width)
    lines = [
        "  ".join(headers[index].ljust(widths[index]) for index in range(len(headers))),
        "-" * (sum(widths) + 2 * (len(widths) - 1)),
    ]
    for row in rows:
        lines.append(
            "  ".join(
                row[index].rjust(widths[index])
                if index and _is_number(row[index])
                else row[index].ljust(widths[index])
                for index in range(len(headers))
            )
        )
    return "\n".join(lines)


def _is_number(text: str) -> bool:
    """Report whether a rendered cell looks like a number or a signed number."""
    stripped = text.strip().replace(",", "")
    if stripped.startswith(("+", "-")):
        stripped = stripped[1:]
    return stripped.replace(".", "", 1).isdigit()


def _number(value: float | None, digits: int = 0) -> str:
    """Render one number, ``-`` when it is missing."""
    if value is None:
        return "-"
    return f"{value:,.{digits}f}"


def _signed(value: float | None, digits: int = 2) -> str:
    """Render one signed number, ``-`` when it is missing."""
    if value is None:
        return "-"
    return f"{value:+,.{digits}f}"


def _cost_cell(value: float | None) -> str:
    """Render one USD estimate, ``unpriced`` when the model has no price row."""
    if value is None:
        return "unpriced"
    return f"${value:.4f}"


def render_exclusion_table(report: BatchReport) -> str:
    """Render the ``excluded`` row per arm with the codes behind it."""
    headers = [
        "arm",
        "cells",
        "scored",
        "excluded",
        "hard codes",
        "soft labels",
    ]
    rows = [
        [
            row.arm,
            str(row.cells),
            str(row.scored),
            str(row.excluded),
            ", ".join(f"{code} x{count}" for code, count in row.hard_codes) or "-",
            ", ".join(f"{code} x{count}" for code, count in row.soft_codes) or "-",
        ]
        for row in report.exclusions
    ]
    return _table(headers, rows)


def _band(stat: PairedStat | None) -> str:
    """Render one accuracy statistic as ``mean [low, high]``, ``-`` if absent."""
    if stat is None:
        return "-"
    band = stat.bootstrap
    return (
        f"{_signed(band.mean, 2)} "
        f"[{_signed(band.mean_ci.low, 2)}, {_signed(band.mean_ci.high, 2)}]"
    )


def _mcnemar_cell(stat: McNemar | None) -> str:
    """Render McNemar as ``b/c p``, ``-`` when the comparison never ran."""
    if stat is None:
        return "-"
    return f"{stat.b} / {stat.c}  p={stat.p_value:.4f}"


def render_comparison_table(report: BatchReport) -> str:
    """Render accuracy and McNemar as-scored beside the hard-exclusion read."""
    headers = [
        "comparison",
        "paired coverage both/scheduled",
        "pairs as-scored -> new",
        "accuracy as-scored [95% CI]",
        "accuracy hard-exclusion [95% CI]",
        "d accuracy",
        "McNemar as-scored b/c p",
        "McNemar hard-exclusion b/c p",
    ]
    rows: list[list[str]] = []
    for row in report.comparisons:
        old = row.accuracy_as_scored.bootstrap.mean if row.accuracy_as_scored else None
        new = row.accuracy.bootstrap.mean if row.accuracy else None
        rows.append(
            [
                f"{row.label} ({row.subset.upper()})",
                "-" if row.coverage is None else row.coverage.render,
                f"{row.pairs_as_scored} -> {row.pairs}",
                _band(row.accuracy_as_scored),
                _band(row.accuracy),
                _signed(None if old is None or new is None else new - old, 2),
                _mcnemar_cell(row.mcnemar_as_scored),
                _mcnemar_cell(row.mcnemar),
            ]
        )
    return _table(headers, rows)


def render_cost_comparison(report: BatchReport) -> str:
    """Render each arm's cost as-scored beside its hard-exclusion cost."""
    scored = {row.arm: row for row in report.costs_as_scored}
    kept = {row.arm: row for row in report.costs}
    headers = [
        "arm",
        "cells as-scored",
        "excluded",
        "cells scored",
        "cost as-scored",
        "cost hard-exclusion",
        "delta",
    ]
    rows: list[list[str]] = []
    for arm in sorted(scored):
        before = scored[arm]
        after = kept.get(arm)
        delta: float | None = None
        if (
            before.cost_usd is not None
            and after is not None
            and after.cost_usd is not None
        ):
            delta = after.cost_usd - before.cost_usd
        rows.append(
            [
                arm,
                str(before.cells),
                str(after.excluded if after is not None else 0),
                str(after.cells if after is not None else 0),
                _cost_cell(before.cost_usd),
                _cost_cell(after.cost_usd if after is not None else None),
                (
                    "-"
                    if delta is None
                    else f"{'+' if delta >= 0 else '-'}${abs(delta):.2f}"
                ),
            ]
        )
    return _table(headers, rows)


def render_paired_table(report: BatchReport, comparator: str = COMPARATOR_OFF) -> str:
    """Render the per-task ON - comparator table of every §7 metric."""
    base = comparator.upper()
    headers = [
        "task",
        f"{base} score",
        "d_score",
        f"T {comparator}->on",
        f"K {comparator}->on",
        f"in_billed {comparator}->on",
        "d_in_billed",
        f"cached-in {comparator}->on",
        f"out {comparator}->on",
        f"wall s {comparator}->on",
    ]
    rows: list[list[str]] = []
    for task_id, off, on in _pair_tasks(report.cells, comparator):
        if off is None or on is None:
            rows.append(
                [
                    task_id,
                    "-",
                    "-",
                    "unpaired",
                    "-",
                    "-",
                    "-",
                    "-",
                    "-",
                    "-",
                ]
            )
            continue
        rows.append(
            [
                task_id,
                _number(off.score, 2),
                _signed(
                    None
                    if off.score is None or on.score is None
                    else on.score - off.score,
                    2,
                ),
                f"{_number(off.turns)}->{_number(on.turns)}",
                f"{_number(off.tool_calls)}->{_number(on.tool_calls)}",
                f"{_number(off.in_billed)}->{_number(on.in_billed)}",
                _signed(
                    None
                    if off.in_billed is None or on.in_billed is None
                    else on.in_billed - off.in_billed,
                    0,
                ),
                f"{_pct(off.cached_in_fraction)}->{_pct(on.cached_in_fraction)}",
                f"{_number(off.out)}->{_number(on.out)}",
                f"{_number(off.wall_clock_s, 1)}->{_number(on.wall_clock_s, 1)}",
            ]
        )
    return _table(headers, rows)


def _pct(value: float | None) -> str:
    """Render a fraction as a percentage, ``-`` when it is missing."""
    if value is None:
        return "-"
    return f"{value:.0%}"


def render_paired_summary(
    report: BatchReport, stats: Sequence[PairedStat] | None = None
) -> str:
    """Render the median/mean table with the paired bootstrap intervals."""
    headers = [
        "metric",
        "paired coverage both/scheduled",
        "pairs",
        "OFF median",
        "ON median",
        "mean d [95% CI]",
        "median d [95% CI]",
        "P(d <= 0)",
    ]
    rows: list[list[str]] = []
    for stat in report.stats if stats is None else stats:
        band = stat.bootstrap
        digits = 2 if stat.metric in {"score", "cached_in_fraction"} else 0
        rows.append(
            [
                stat.label,
                "-" if stat.coverage is None else stat.coverage.render,
                str(band.pairs),
                _number(stat.off_median, digits),
                _number(stat.on_median, digits),
                (
                    f"{_signed(band.mean, digits)} "
                    f"[{_signed(band.mean_ci.low, digits)}, "
                    f"{_signed(band.mean_ci.high, digits)}]"
                ),
                (
                    f"{_signed(band.median, digits)} "
                    f"[{_signed(band.median_ci.low, digits)}, "
                    f"{_signed(band.median_ci.high, digits)}]"
                ),
                f"{band.p_le_zero:.3f}",
            ]
        )
    return _table(headers, rows)


def render_threshold_table(report: BatchReport) -> str:
    """Render the §1 threshold table with pass/fail/not-applicable per row."""
    headers = ["row", "rule", "measured", "verdict"]
    rows = [
        [row.name, row.rule, row.measured, row.verdict.upper()]
        for row in report.thresholds
    ]
    return _table(headers, rows)


def render_cost_table(report: BatchReport) -> str:
    """Render the per-model/per-arm cost table and the grader rows beside it."""
    headers = [
        "model",
        "arm",
        "cells",
        "excluded",
        "in_uncached",
        "cached_in",
        "in_billed",
        "out",
        "cache read",
        "cost",
    ]
    rows = [
        [
            row.model,
            row.arm,
            str(row.cells),
            str(row.excluded),
            _number(row.in_uncached),
            _number(row.cached_in),
            _number(row.in_billed),
            _number(row.out),
            _pct(row.cache_read_fraction),
            _cost_cell(row.cost_usd),
        ]
        for row in report.costs
    ]
    grader_headers = [
        "role",
        "model",
        "calls",
        "prompt tokens",
        "cached",
        "completion",
        "cost",
        "B6 upper bound",
    ]
    grader_rows = [
        [
            row.role,
            row.model,
            str(row.calls),
            _number(row.prompt_tokens),
            _number(row.cached_tokens),
            _number(row.completion_tokens),
            _cost_cell(row.cost_usd),
            _cost_cell(row.recorded_usd),
        ]
        for row in report.grader_costs
    ]
    return "\n\n".join(
        (
            _table(headers, rows),
            "grader and agreement calls (outside the agent's token saving):",
            _table(grader_headers, grader_rows),
        )
    )


def render_flags_table(report: BatchReport) -> str:
    """Render the abstention/hallucination/id-hit counts per arm."""
    headers = ["arm", "cells", "abstained", "rate", "hallucinated", "rate", "id_hit"]
    rows = [
        [
            row.arm,
            str(row.cells),
            str(row.abstained),
            _pct(row.abstained_rate),
            str(row.hallucinated),
            _pct(row.hallucinated_rate),
            f"{row.id_hits}/{row.cells}",
        ]
        for row in report.flags
    ]
    return _table(headers, rows)


def render_reach_table(report: BatchReport) -> str:
    """Render the memory-reached split and the recall-usage counts."""
    headers = ["group", "cells", "passed", "mean score"]
    rows = [
        [
            row.group,
            str(row.cells),
            str(row.passed),
            _number(row.mean_score, 2),
        ]
        for row in report.reach
    ]
    recall = report.recall
    counter = (
        f"recall usage: {recall['recall_calls']} loci_recall/loci_fetch calls in "
        f"{recall['cells_with_recall']} of {recall['on_cells']} ON cells; "
        f"{recall['cells_briefed']} briefed; gold id delivered in "
        f"{recall['gold_delivered']}/{recall['gold_checkable']} checkable ON cells"
    )
    return "\n\n".join((_table(headers, rows), counter))


def render_hygiene(report: BatchReport) -> str:
    """Render caps, violations, isolation labels and the store audit counts."""
    lines = [
        f"cells {len(report.cells)} · pairs (M, ON - OFF) {report.pairs} · "
        f"pairs (ON - FILES) {report.pairs_files} · pairs (C) {report.pairs_c} · "
        f"unpaired {report.unpaired}",
        f"timeouts {report.timeouts} · capped {report.capped} · "
        f"crashed exits {report.crashed}",
        f"protocol violations {report.violations} "
        f"({len(report.violation_codes)} codes): "
        + (
            ", ".join(f"{code} x{count}" for code, count in report.violation_codes)
            or "-"
        ),
        "isolation labels: "
        + (
            ", ".join(f"{label} x{count}" for label, count in report.isolation_labels)
            or "-"
        ),
        "invalid cells: "
        + str(sum(1 for cell in report.cells if not cell.valid))
        + f" of {len(report.cells)} (§4.4: a violating cell is invalid, not scored)",
        "store audits: "
        f"{len(report.cells)} cells, "
        f"{sum(1 for cell in report.cells if cell.store_written)} written",
    ]
    return "\n".join(lines)


def render_report(report: BatchReport) -> str:
    """Return the §7 report markdown (aggregates only, §8 rule 7)."""
    return "\n".join(
        [
            f"# {report.suite} — report (B7)",
            "",
            f"model `{report.model}` · suite `{report.suite}` · subset "
            f"`{report.subset}` · {len(report.cells)} cells · "
            f"{report.pairs} M pairs (ON - OFF), {report.pairs_files} "
            f"(ON - FILES), {report.pairs_c} C pairs · batch seed {report.seed}"
            + (f" · thinking `{report.thinking}`" if report.thinking else ""),
            "",
            f"> {smoke_caveat(report.pairs)}",
            "",
            "## Paired differences (ON - OFF), per task",
            "",
            "```",
            render_paired_table(report),
            "```",
            "",
            "## Paired summary (M subset) — median and mean with 10,000-sample "
            "paired bootstrap 95 % CIs",
            "",
            "```",
            render_paired_summary(report),
            "```",
            "",
            "## McNemar (accuracy; binary pass = score 1.0)",
            "",
            "```",
            f"b (OFF fail, ON pass) {report.mcnemar.b} · "
            f"c (OFF pass, ON fail) {report.mcnemar.c} · "
            f"discordant {report.mcnemar.discordant} · "
            f"exact two-sided p {report.mcnemar.p_value:.4f}",
            "```",
            "",
            *(
                [
                    "## Memory versus files (ON - FILES, the §1 comparator arm)",
                    "",
                    "```",
                    render_paired_table(report, COMPARATOR_FILES),
                    "```",
                    "",
                    "```",
                    render_paired_summary(report, report.stats_files),
                    "```",
                    "",
                    "```",
                    (
                        f"b (FILES fail, ON pass) {report.mcnemar_files.b} · "
                        f"c (FILES pass, ON fail) {report.mcnemar_files.c} · "
                        f"discordant {report.mcnemar_files.discordant} · "
                        f"exact two-sided p {report.mcnemar_files.p_value:.4f}"
                        if report.mcnemar_files
                        else "no FILES arm in this batch"
                    ),
                    "```",
                    "",
                ]
                if report.mcnemar_files is not None
                else []
            ),
            "",
            "## Hard exclusion (R0, G1/G3) — as-scored versus hard-exclusion",
            "",
            f"> {HARD_EXCLUSION_CAVEAT}",
            "",
            "```",
            render_comparison_table(report),
            "```",
            "",
            "Excluded cells per arm (a hard code removes the cell; a soft code "
            "labels it):",
            "",
            "```",
            render_exclusion_table(report),
            "```",
            "",
            "Cost per arm, as-scored versus hard-exclusion (agent tokens only; "
            "the grader stays outside):",
            "",
            "```",
            render_cost_comparison(report),
            "```",
            "",
            *(
                [f"> {C_CAVEAT}", ""]
                if any(row.subset == "c" for row in report.comparisons)
                else []
            ),
            "## Threshold table (§1 rows this batch can speak to)",
            "",
            "```",
            render_threshold_table(report),
            "```",
            "",
            "## Cost (per model and arm; grader and agreement separate)",
            "",
            f"price snapshot: {PRICING_SNAPSHOT}",
            "",
            "```",
            render_cost_table(report),
            "```",
            "",
            "## Verdict flags per arm",
            "",
            "```",
            render_flags_table(report),
            "```",
            "",
            "## Recall usage and memory-reached split",
            "",
            "```",
            render_reach_table(report),
            "```",
            "",
            "## Caps, timeouts, protocol violations, isolation",
            "",
            "```",
            render_hygiene(report),
            "```",
            "",
            "## Two-axis layout (§3.3)",
            "",
            "The answer table above is the agentic axis of this batch.  The "
            "evidence (retrieval-quality) axis is not measured here: the "
            "scorecard rows come from B9's vendored scorer over the pinned "
            "public questions, and the answer and evidence columns are never "
            "pooled into one number.",
            "",
            "## Deviations",
            "",
            *[f"- {line}" for line in report.deviations],
            "",
            *[f"- note: {line}" for line in report.notes],
        ]
    )


def render_console(report: BatchReport) -> str:
    """Return the short console summary printed by the CLI."""
    accuracy = _stat(report.stats, "score")
    if accuracy is None:
        accuracy_line = "accuracy unmeasured"
    else:
        band = accuracy.bootstrap
        accuracy_line = (
            f"accuracy ON - OFF {band.mean:+.2f} "
            f"[{band.mean_ci.low:+.2f}, {band.mean_ci.high:+.2f}]"
        )
    files_accuracy = _stat(report.stats_files, "score")
    files_line = (
        f"accuracy ON - FILES {files_accuracy.bootstrap.mean:+.2f} "
        f"[{files_accuracy.bootstrap.mean_ci.low:+.2f}, "
        f"{files_accuracy.bootstrap.mean_ci.high:+.2f}]"
        if files_accuracy is not None
        else "no FILES arm"
    )
    return "\n".join(
        (
            f"{report.suite} · {report.model} · {report.pairs} pairs "
            f"({report.pairs_as_scored} as scored) · {accuracy_line}",
            files_line,
            f"McNemar b/c {report.mcnemar.b}/{report.mcnemar.c} "
            f"p {report.mcnemar.p_value:.4f} (as scored "
            f"{_mcnemar_cell(report.mcnemar_as_scored)}) · "
            f"violations {report.violations} · excluded {report.excluded} · "
            f"capped {report.capped}",
            smoke_caveat(report.pairs),
        )
    )


def write_artifacts(
    report: BatchReport, *, out: str | Path, report_path: str | Path
) -> dict[str, str]:
    """Write ``report.json`` and the rendered report markdown."""
    out_path = Path(out).expanduser()
    markdown_path = Path(report_path).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(render_report(report), encoding="utf-8")
    return {"report_json": str(out_path), "report": str(markdown_path)}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

#: Default artifacts of this segment (git-ignored, beside B5's and B6's).
DEFAULT_SUMMARY_PATH = DEFAULT_ARTIFACTS_DIR / "smoke-summary.json"
DEFAULT_GRADES_PATH = DEFAULT_ARTIFACTS_DIR / "grades.json"
DEFAULT_REPORT_JSON_PATH = DEFAULT_ARTIFACTS_DIR / "report.json"
DEFAULT_REPORT_PATH = DEFAULT_ARTIFACTS_DIR / "report.md"


def _build_parser() -> argparse.ArgumentParser:
    """Build the parser of the one B7 command."""
    parser = argparse.ArgumentParser(
        prog="python -m eval.usefulness.report",
        description="Render the usefulness report tables and statistics (B7).",
    )
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--grades", type=Path, default=DEFAULT_GRADES_PATH)
    parser.add_argument("--tasks-file", type=Path, default=DEFAULT_TASKS_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT_JSON_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--samples", type=int, default=BOOTSTRAP_SAMPLES)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument(
        "--no-run-records",
        action="store_true",
        help="do not read run.json files (memory delivery shows unrecorded)",
    )
    parser.add_argument("--json", action="store_true", help="print report.json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Render the batch report.

    Returns:
        0 on success, 2 on a usage or artifact error.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    tasks_path = args.tasks_file if Path(args.tasks_file).is_file() else None
    try:
        report = load_batch(
            args.summary,
            args.grades,
            tasks_path=tasks_path,
            read_runs=not args.no_run_records,
            samples=args.samples,
            seed=args.seed,
        )
    except ReportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    artifacts = write_artifacts(report, out=args.out, report_path=args.report)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        print(render_console(report))
        print()
        print(render_threshold_table(report))
        print()
        print(f"report {artifacts['report']} · json {artifacts['report_json']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
