"""Per-arm comparison table for the loci usefulness eval (RENDER).

The pilot-core batch keeps its numbers in five artifacts — ``report.md``,
``report.json``, ``grades.json``, every cell's ``run.json`` and
``pilot-summary.md``.  This module turns them into one markdown table set a
reader can check arm by arm (plan
``docs/plan/2026-12-30-loci-usefulness-eval.md`` §7 step 9):

* (a) the per-task x per-arm matrix over the M tasks — score, ``T`` (turns),
  ``K`` (tool calls), ``in_billed``, the cached-in fraction, ``out``, wall
  clock, whether the cell settled cleanly (``y`` / ``cap`` / ``exit N``), the
  graded flags (abstain / hallucination / id hit) and the violation count;
* (b) median and mean per arm plus the paired deltas ``ON - OFF``,
  ``FILES - OFF`` and ``ON - FILES`` with the 10 000-sample paired bootstrap
  95 % percentile interval, and McNemar's ``b``/``c`` per comparison;
* (c) the C controls (10 tasks x ``{OFF, ON}``) with the same columns;
* (d) per-arm cost totals priced from the §2 snapshot, the grader kept in its
  own rows;
* (e) the labels block — violation codes by class, the capped cells, and the
  XDG store-default defect that made the first attempt refuse to guess.

Everything is a pure parse and render: no network, no model call, no clock,
and the bootstrap is seeded over the sorted task ids, so one batch renders
the same intervals on every machine.  No model is hard-coded: the batch
carries its own ``model`` and any reader's artifacts slot in through
``--batch-dir``.  A reader with no cells is reported as absent, never as a
zero row.

CLI::

    python -m eval.usefulness.compare_table \
        --batch-dir eval/data/usefulness/pilot-core \
        --out eval/data/usefulness/pilot-core/comparison-glm-5.4.md
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval.usefulness.launchers.pi import HARD_VIOLATION_CODES
from eval.usefulness.report import (
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    CONFIDENCE,
    MCNEMAR_PASS_SCORE,
    REPORT_SCHEMA,
    BootstrapStat,
    McNemar,
    estimate_cost,
    mcnemar_exact,
    paired_bootstrap,
)

#: Artifact names inside a batch directory.
REPORT_NAME = "report.json"
GRADES_NAME = "grades.json"
SUMMARY_NAME = "pilot-core-summary.json"

#: Arms of the M comparison, in table order.
M_ARMS: tuple[str, ...] = ("off", "files", "on")

#: Arms of the C control subset, in table order.
C_ARMS: tuple[str, ...] = ("off", "on")

#: Human labels of the arm codes.
ARM_LABELS: dict[str, str] = {"off": "OFF", "files": "FILES", "on": "ON"}

#: Paired comparisons, in table order: ``(minuend, subtrahend)``.
COMPARISONS: tuple[tuple[str, str], ...] = (
    ("on", "off"),
    ("files", "off"),
    ("on", "files"),
)

#: Cap of §7 step 6: 20 completions (the 10-minute wall clock is the other
#: cap).  A capped cell has no clean settle and is inferred only when the
#: per-cell ``run.json`` is unavailable.
CAP_TURNS = 20

#: The four readers §7 step 1 freezes a thinking level for.
READERS: tuple[str, ...] = (
    "glm-5.4",
    "gemma4:31b",
    "deepseek-v4.1-flash",
    "gpt-oss:120b",
)

#: Violation code → the class the labels block groups it under.
VIOLATION_CLASSES: dict[str, str] = {
    "path_outside_sandbox": "path",
    "agent_home_access": "agent home",
    "store_access": "store",
    "store_written": "store",
    "workspace_changed": "workspace",
    "credential_in_output": "credential",
    "events_incomplete": "events",
}

#: How a hard code reads in the rendered block: the cell leaves every statistic.
HARD_EXCLUSION_NOTE = (
    "A cell carrying a hard code (`store_access`, `store_written`, "
    "`workspace_changed`, `credential_in_output`) is excluded from every "
    "paired delta, McNemar count and cost row below (R0, G1/G3); a soft code "
    "(`path_outside_sandbox` on an image path, `agent_home_access` on the "
    "run's own `/run/home`) labels the cell and keeps it."
)

#: The defect the pilot hit before any scored cell: the driver's store
#: resolution accepted two candidates and the stale XDG copy came first.
XDG_STORE_NOTE = (
    "XDG store-default defect: store resolution had two candidates, and the "
    "stale 37-row XDG copy (`~/.local/share/loci/mem-core.db`) sorted before "
    "the design's 465-row workspace store, so the run would have started on "
    "the wrong corpus. The driver now refuses two source stores instead of "
    "guessing (`8f4fd2f`), and the first attempt was discarded before any "
    "scored cell. Scored cells read the batch's own store: 467-row snapshot "
    "`3ed6caf1…` cut to the 236-row public store (`loci`, `mem-core`)."
)

#: What a capped cell is; repeated in the labels block so a cap is never read
#: as a model failure.
CAP_NOTE = (
    "A capped cell is a budget stop, not a model verdict: §7 step 6 scores it "
    "T = 20 and accuracy 0 and keeps it in every denominator."
)


class BatchError(Exception):
    """A batch artifact is missing, malformed or contradicted by another."""


# ---------------------------------------------------------------------------
# Value readers
# ---------------------------------------------------------------------------


def _read_json(path: Path) -> dict[str, Any]:
    """Return the JSON object stored at ``path``.

    Raises:
        BatchError: When the file is missing, not JSON, or not an object.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise BatchError(f"missing artifact: {path}") from exc
    except OSError as exc:
        raise BatchError(f"unreadable artifact: {path}") from exc
    try:
        loaded: object = json.loads(text)
    except json.JSONDecodeError as exc:
        raise BatchError(f"not JSON: {path} ({exc.msg})") from exc
    if not isinstance(loaded, dict):
        raise BatchError(f"expected a JSON object in {path}")
    return loaded


def _mapping(value: object) -> Mapping[str, Any]:
    """Return ``value`` as a mapping, an empty one when it is not."""
    if isinstance(value, Mapping):
        return value
    return {}


def _sequence(value: object) -> Sequence[Any]:
    """Return ``value`` as a sequence, an empty one when it is not."""
    if isinstance(value, (list, tuple)):
        return value
    return ()


def _str_or_none(value: object) -> str | None:
    """Return ``value`` when it is a string, ``None`` otherwise."""
    return value if isinstance(value, str) else None


def _int_or_none(value: object) -> int | None:
    """Return ``value`` as an integer, ``None`` when it is not one."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _float_or_none(value: object) -> float | None:
    """Return ``value`` as a float, ``None`` when it is not a number."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _bool_or_none(value: object) -> bool | None:
    """Return ``value`` as a bool, ``None`` when it is not one."""
    return value if isinstance(value, bool) else None


# ---------------------------------------------------------------------------
# Batch model
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Settle:
    """How one cell ended: clean, capped, timed out, or an exit code.

    ``source`` is ``run`` when the per-cell ``run.json`` was read, ``inferred``
    when only the summary's turn count was available, and ``missing`` when
    neither was.
    """

    capped: bool
    timed_out: bool
    exit_code: int | None
    source: str

    def label(self) -> str:
        """Render the settle cell: ``y``, ``cap N``, ``exit N`` or ``?``."""
        if self.source == "missing":
            return "?"
        if self.timed_out:
            return "timeout"
        if self.capped:
            if self.source == "inferred":
                return "cap*"
            return "cap" if self.exit_code is None else f"cap {self.exit_code}"
        if self.source == "inferred":
            return "y*"
        if self.exit_code is None:
            return "?"
        return "y" if self.exit_code == 0 else f"exit {self.exit_code}"


@dataclass(frozen=True, slots=True)
class Cell:
    """One run of one task under one arm, joined with its grade."""

    task_id: str
    subset: str
    arm: str
    score: float | None
    turns: int | None
    tool_calls: int | None
    in_billed: int | None
    in_uncached: int | None
    cached_in: int | None
    cached_in_fraction: float | None
    out: int | None
    wall_clock_s: float | None
    settle: Settle
    abstained: bool | None
    hallucinated: bool | None
    id_hit: bool | None
    violations: tuple[str, ...]
    store_written: bool | None
    excluded: bool = False

    def flags(self) -> str:
        """Render the graded flags as ``a``/``h``/``i``, ``-`` when clean."""
        marks: list[str] = []
        if self.abstained:
            marks.append("a")
        if self.hallucinated:
            marks.append("h")
        if self.id_hit:
            marks.append("i")
        return "/".join(marks) if marks else "-"


@dataclass(frozen=True, slots=True)
class Metric:
    """One column of the tables: its JSON key, header and value reader."""

    key: str
    label: str
    read: Callable[[Cell], float | None]
    digits: int


METRICS: tuple[Metric, ...] = (
    Metric("score", "score", lambda cell: cell.score, 2),
    Metric("turns", "T", lambda cell: cell.turns, 0),
    Metric("tool_calls", "K", lambda cell: cell.tool_calls, 0),
    Metric("in_billed", "in_billed", lambda cell: cell.in_billed, 0),
    Metric(
        "cached_in_fraction",
        "cached-in",
        lambda cell: cell.cached_in_fraction,
        2,
    ),
    Metric("out", "out", lambda cell: cell.out, 0),
    Metric("wall_clock_s", "wall s", lambda cell: cell.wall_clock_s, 1),
)

#: Metric keys in table order, for a delta table lookup.
METRIC_KEYS: tuple[str, ...] = tuple(metric.key for metric in METRICS)


@dataclass(frozen=True, slots=True)
class Delta:
    """Paired difference of one metric between two arms."""

    metric: str
    minuend: str
    subtrahend: str
    pairs: int
    minuend_median: float | None
    minuend_mean: float | None
    subtrahend_median: float | None
    subtrahend_mean: float | None
    stat: BootstrapStat
    coverage: str = "-"
    """PAIRED COVERAGE ``both/scheduled`` beside this delta (R4, issue #30).

    The tasks both arms keep unflagged, out of the tasks the schedule holds for
    this subset; a delta on two of twenty-four tasks cannot read as a batch
    result, so every delta cell carries the ratio of the comparison.
    """


@dataclass(frozen=True, slots=True)
class ArmCost:
    """Token totals and USD estimate of one arm within one subset."""

    subset: str
    arm: str
    cells: int
    in_billed: int
    cached_in: int
    out: int
    cache_read_fraction: float | None
    cost_usd: float | None
    excluded: int = 0


@dataclass(frozen=True, slots=True)
class GraderCost:
    """One grader or agreement row of the batch report."""

    role: str
    model: str
    calls: int
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    cost_usd: float | None


@dataclass(frozen=True, slots=True)
class Batch:
    """One reader's pilot-core batch, ready to render."""

    model: str
    suite: str
    caveat: str
    seed: int | None
    samples: int
    bootstrap_seed: int
    cells: tuple[Cell, ...]
    grader: tuple[GraderCost, ...]
    source: Path
    violations: Mapping[str, int]
    comparisons: tuple[Mapping[str, Any], ...] = ()
    raw_costs: tuple[Mapping[str, Any], ...] = ()
    raw_costs_excluded: tuple[Mapping[str, Any], ...] = ()

    def subsets(self) -> tuple[str, ...]:
        """Return the subsets present, in a fixed order (``m`` before ``c``)."""
        present: set[str] = {cell.subset for cell in self.cells}
        ordered: list[str] = [name for name in ("m", "c") if name in present]
        ordered.extend(sorted(present - set(ordered)))
        return tuple(ordered)

    def tasks(self, subset: str) -> tuple[str, ...]:
        """Return the task ids of ``subset``, sorted."""
        return tuple(sorted({c.task_id for c in self.cells if c.subset == subset}))

    def arms(self, subset: str) -> tuple[str, ...]:
        """Return the arms present in ``subset``, table order first."""
        present = {cell.arm for cell in self.cells if cell.subset == subset}
        preferred = M_ARMS if "files" in present else C_ARMS
        ordered = [arm for arm in preferred if arm in present]
        ordered.extend(sorted(present - set(ordered)))
        return tuple(ordered)

    def by_task(self, subset: str) -> dict[str, dict[str, Cell]]:
        """Index the subset's cells as ``task → arm → cell``."""
        index: dict[str, dict[str, Cell]] = {}
        for cell in self.cells:
            if cell.subset != subset:
                continue
            index.setdefault(cell.task_id, {})[cell.arm] = cell
        return index


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _run_settle(
    *,
    task_id: str,
    arm: str,
    turns: int | None,
    run_paths: Mapping[tuple[str, str], Path],
    runs_dir: Path | None,
    model: str,
) -> Settle:
    """Return how the cell ended, from its ``run.json`` when one is readable."""
    candidates: list[Path] = []
    known = run_paths.get((task_id, arm))
    if known is not None:
        candidates.append(known)
    if runs_dir is not None:
        slug = model.replace("/", "_")
        for name in (slug, model.replace("/", "-")):
            candidates.append(
                runs_dir / name / task_id / arm / "1" / "out" / "run.json"
            )
    for candidate in candidates:
        if not candidate.is_file():
            continue
        launch = _mapping(_read_json(candidate).get("launch"))
        return Settle(
            capped=bool(_bool_or_none(launch.get("capped"))),
            timed_out=bool(_bool_or_none(launch.get("timed_out"))),
            exit_code=_int_or_none(launch.get("exit_code")),
            source="run",
        )
    capped = turns is not None and turns >= CAP_TURNS
    if turns is None:
        return Settle(capped=False, timed_out=False, exit_code=None, source="missing")
    return Settle(
        capped=capped,
        timed_out=False,
        exit_code=None,
        source="inferred",
    )


def _grade_fallback(
    grades: Mapping[tuple[str, str], Mapping[str, Any]],
    task_id: str,
    arm: str,
) -> Mapping[str, Any]:
    """Return the grade row for a cell, an empty mapping when absent."""
    return grades.get((task_id, arm), {})


def _cell(
    raw: Mapping[str, Any],
    *,
    grades: Mapping[tuple[str, str], Mapping[str, Any]],
    run_paths: Mapping[tuple[str, str], Path],
    runs_dir: Path | None,
    model: str,
    seen: set[tuple[str, str]],
) -> Cell:
    """Build one :class:`Cell` from a report row plus the fallback artifacts.

    Raises:
        BatchError: When the row has no usable task id, arm or duplicate key.
    """
    task_id = _str_or_none(raw.get("task_id"))
    arm = _str_or_none(raw.get("condition"))
    if task_id is None or arm is None:
        raise BatchError(f"cell without task_id/condition: {raw!r}")
    key = (task_id, arm)
    if key in seen:
        raise BatchError(f"duplicate cell: {task_id} {arm}")
    seen.add(key)
    grade = _grade_fallback(grades, task_id, arm)

    def score() -> float | None:
        value = _float_or_none(raw.get("score"))
        return value if value is not None else _float_or_none(grade.get("score"))

    def flag(name: str) -> bool | None:
        value = _bool_or_none(raw.get(name))
        return value if value is not None else _bool_or_none(grade.get(name))

    turns = _int_or_none(raw.get("turns"))
    violations = tuple(
        code
        for code in (_str_or_none(item) for item in _sequence(raw.get("violations")))
        if code is not None
    )
    return Cell(
        task_id=task_id,
        subset=_str_or_none(raw.get("subset")) or "m",
        arm=arm,
        score=score(),
        turns=turns,
        tool_calls=_int_or_none(raw.get("tool_calls")),
        in_billed=_int_or_none(raw.get("in_billed")),
        in_uncached=_int_or_none(raw.get("in_uncached")),
        cached_in=_int_or_none(raw.get("cached_in")),
        cached_in_fraction=_float_or_none(raw.get("cached_in_fraction")),
        out=_int_or_none(raw.get("out")),
        wall_clock_s=_float_or_none(raw.get("wall_clock_s")),
        settle=_run_settle(
            task_id=task_id,
            arm=arm,
            turns=turns,
            run_paths=run_paths,
            runs_dir=runs_dir,
            model=model,
        ),
        abstained=flag("abstained"),
        hallucinated=flag("hallucinated"),
        id_hit=flag("id_hit"),
        violations=violations,
        store_written=flag("store_written"),
        excluded=bool(_bool_or_none(raw.get("excluded")))
        or any(code in HARD_VIOLATION_CODES for code in violations),
    )


def _run_paths(summary: Mapping[str, Any] | None) -> dict[tuple[str, str], Path]:
    """Return ``(task, arm) → run.json`` from the suite summary, when read."""
    paths: dict[tuple[str, str], Path] = {}
    if summary is None:
        return paths
    for row in _sequence(summary.get("cells")):
        entry = _mapping(row)
        task_id = _str_or_none(entry.get("task_id"))
        arm = _str_or_none(entry.get("condition"))
        location = _str_or_none(entry.get("run_json"))
        if task_id is None or arm is None or location is None:
            continue
        paths[(task_id, arm)] = Path(location).expanduser()
    return paths


def _grades_index(path: Path) -> dict[tuple[str, str], Mapping[str, Any]]:
    """Return ``(task, arm) → grade`` from a grades file, empty when absent."""
    if not path.is_file():
        return {}
    index: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in _sequence(_read_json(path).get("cells")):
        entry = _mapping(row)
        task_id = _str_or_none(entry.get("task_id"))
        arm = _str_or_none(entry.get("condition"))
        if task_id is not None and arm is not None:
            index[(task_id, arm)] = entry
    return index


def _grader_costs(report: Mapping[str, Any]) -> tuple[GraderCost, ...]:
    """Return the grader and agreement cost rows of the batch."""
    rows: list[GraderCost] = []
    for raw in _sequence(report.get("grader_costs")):
        entry = _mapping(raw)
        rows.append(
            GraderCost(
                role=_str_or_none(entry.get("role")) or "?",
                model=_str_or_none(entry.get("model")) or "?",
                calls=_int_or_none(entry.get("calls")) or 0,
                prompt_tokens=_int_or_none(entry.get("prompt_tokens")) or 0,
                cached_tokens=_int_or_none(entry.get("cached_tokens")) or 0,
                completion_tokens=_int_or_none(entry.get("completion_tokens")) or 0,
                cost_usd=_float_or_none(entry.get("cost_usd")),
            )
        )
    return tuple(rows)


def load_batch(
    batch_dir: str | Path,
    *,
    runs_dir: str | Path | None = None,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> Batch:
    """Read one reader's pilot-core artifacts into a :class:`Batch`.

    ``report.json`` is the backbone; ``grades.json`` fills a grade the report
    lacks, and ``pilot-core-summary.json`` contributes each cell's
    ``run.json`` path (for the settle column).  Both are optional, so the
    generator still renders a batch that shipped only its report.

    Args:
        batch_dir: Directory holding ``report.json`` and its siblings.
        runs_dir: Optional batch ``runs/`` root, used when a summary's absolute
            ``run_json`` path no longer exists (a moved batch root).
        samples: Paired-bootstrap resample count (§7 step 9: 10 000).
        seed: Paired-bootstrap seed (the Phase 0 seed, 42).

    Returns:
        The :class:`Batch`.

    Raises:
        BatchError: When the report is missing, has an unknown schema, no
            cells, an unknown arm or a duplicate cell.
    """
    directory = Path(batch_dir).expanduser()
    report_path = directory / REPORT_NAME
    report = _read_json(report_path)
    schema = report.get("schema")
    if schema is not None and schema != REPORT_SCHEMA:
        raise BatchError(
            f"unknown report schema: {schema!r} (expected {REPORT_SCHEMA})"
        )
    model = _str_or_none(report.get("model"))
    if model is None:
        raise BatchError(f"report without a model: {report_path}")
    summary_path = directory / SUMMARY_NAME
    summary = _read_json(summary_path) if summary_path.is_file() else None
    grades = _grades_index(directory / GRADES_NAME)
    run_paths = _run_paths(summary)
    resolved_runs = Path(runs_dir).expanduser() if runs_dir is not None else None
    seen: set[tuple[str, str]] = set()
    cells = tuple(
        _cell(
            _mapping(raw),
            grades=grades,
            run_paths=run_paths,
            runs_dir=resolved_runs,
            model=model,
            seen=seen,
        )
        for raw in _sequence(report.get("cells"))
    )
    if not cells:
        raise BatchError(f"report has no cells: {report_path}")
    known_arms = set(M_ARMS)
    for cell in cells:
        if cell.arm not in known_arms:
            raise BatchError(f"unknown arm: {cell.arm!r}")
    raw_violations = _mapping(report.get("violations"))
    violations = {
        code: number
        for code, value in raw_violations.items()
        if (number := _int_or_none(value)) is not None
    }
    return Batch(
        model=model,
        suite=_str_or_none(report.get("suite")) or "pilot-core",
        caveat=_str_or_none(report.get("caveat")) or "",
        seed=_int_or_none(report.get("batch_seed")),
        samples=samples,
        bootstrap_seed=seed,
        cells=cells,
        grader=_grader_costs(report),
        source=report_path,
        violations=violations,
        comparisons=tuple(
            item
            for item in _sequence(report.get("comparisons"))
            if isinstance(item, Mapping)
        ),
        raw_costs=tuple(
            item
            for item in _sequence(report.get("costs_as_scored"))
            if isinstance(item, Mapping)
        ),
        raw_costs_excluded=tuple(
            item for item in _sequence(report.get("costs")) if isinstance(item, Mapping)
        ),
    )


def discover_batches(
    path: str | Path,
    *,
    runs_dir: str | Path | None = None,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[Batch, ...]:
    """Load ``path`` or every ``*/report.json`` directly beneath it.

    A per-reader layout (``pilot-core/glm-5.4/report.json``,
    ``pilot-core/gemma4:31b/report.json``, …) renders each reader that has
    finished, so a later reader slots in without a code change.

    Raises:
        BatchError: When no report is found under ``path``.
    """
    root = Path(path).expanduser()
    if (root / REPORT_NAME).is_file():
        return (load_batch(root, runs_dir=runs_dir, samples=samples, seed=seed),)
    found = sorted(child for child in root.glob(f"*/{REPORT_NAME}") if child.is_file())
    if not found:
        raise BatchError(f"no {REPORT_NAME} under {root}")
    return tuple(
        load_batch(report.parent, runs_dir=runs_dir, samples=samples, seed=seed)
        for report in found
    )


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def _median(values: Sequence[float]) -> float | None:
    """Return the median, ``None`` when there is no value."""
    return statistics.median(values) if values else None


def _mean(values: Sequence[float]) -> float | None:
    """Return the arithmetic mean, ``None`` when there is no value."""
    return statistics.fmean(values) if values else None


def _arm_values(batch: Batch, subset: str, arm: str, metric: Metric) -> list[float]:
    """Return one metric's values over the cells of one arm."""
    values: list[float] = []
    for cell in batch.cells:
        if cell.subset != subset or cell.arm != arm or cell.excluded:
            continue
        value = metric.read(cell)
        if value is not None:
            values.append(value)
    return values


def coverage_counts(
    batch: Batch, subset: str, minuend: str, subtrahend: str
) -> tuple[int, int]:
    """Return ``(both unflagged, scheduled)`` for one comparison of a subset.

    The key is the task (one report carries one model), the schedule is every
    task with a cell in either arm, and a task counts as unflagged only when
    that arm's cell carries no hard code — so a task one arm alone keeps raises
    that arm's number without touching ``both``.
    """
    index = batch.by_task(subset)
    tasks = batch.tasks(subset)
    scheduled = 0
    both = 0
    for task_id in tasks:
        row = index.get(task_id, {})
        high = row.get(minuend)
        low = row.get(subtrahend)
        if high is None and low is None:
            continue
        scheduled += 1
        if high is None or low is None:
            continue
        if high.excluded or low.excluded:
            continue
        both += 1
    return both, scheduled


def deltas(
    batch: Batch,
    subset: str,
    *,
    arms: Sequence[str] | None = None,
) -> tuple[Delta, ...]:
    """Return the paired deltas of every comparison and metric.

    Pairs are the tasks where both arms carry a value; they are taken in
    sorted task order, so the seeded bootstrap reproduces the interval.

    Args:
        batch: The loaded batch.
        subset: ``m`` or ``c``.
        arms: Arms present, defaulting to the batch's own set.

    Returns:
        One :class:`Delta` per (metric, comparison present).
    """
    present = tuple(arms) if arms is not None else batch.arms(subset)
    index = batch.by_task(subset)
    tasks = batch.tasks(subset)
    result: list[Delta] = []
    for metric in METRICS:
        for minuend, subtrahend in COMPARISONS:
            if minuend not in present or subtrahend not in present:
                continue
            pairs: list[float] = []
            high: list[float] = []
            low: list[float] = []
            for task_id in tasks:
                row = index.get(task_id, {})
                high_cell = row.get(minuend)
                low_cell = row.get(subtrahend)
                if high_cell is None or low_cell is None:
                    continue
                if high_cell.excluded or low_cell.excluded:
                    continue
                high_value = metric.read(high_cell)
                low_value = metric.read(low_cell)
                if high_value is None or low_value is None:
                    continue
                pairs.append(high_value - low_value)
                high.append(high_value)
                low.append(low_value)
            if not pairs:
                continue
            both, scheduled = coverage_counts(batch, subset, minuend, subtrahend)
            stat = paired_bootstrap(
                pairs, samples=batch.samples, seed=batch.bootstrap_seed
            )
            result.append(
                Delta(
                    metric=metric.key,
                    minuend=minuend,
                    subtrahend=subtrahend,
                    pairs=len(pairs),
                    minuend_median=_median(high),
                    minuend_mean=_mean(high),
                    subtrahend_median=_median(low),
                    subtrahend_mean=_mean(low),
                    stat=stat,
                    coverage=f"{both}/{scheduled}",
                )
            )
    return tuple(result)


def mcnemar_by_comparison(
    batch: Batch,
    subset: str,
    *,
    arms: Sequence[str] | None = None,
) -> tuple[tuple[str, str, McNemar], ...]:
    """Return McNemar's counts per comparison on a binary pass of 1.0.

    ``b`` is the count where the minuend passed and the subtrahend failed;
    ``c`` the reverse.  A pair with a missing score is skipped.
    """
    present = tuple(arms) if arms is not None else batch.arms(subset)
    index = batch.by_task(subset)
    tasks = batch.tasks(subset)
    rows: list[tuple[str, str, McNemar]] = []
    for minuend, subtrahend in COMPARISONS:
        if minuend not in present or subtrahend not in present:
            continue
        b = 0
        c = 0
        for task_id in tasks:
            row = index.get(task_id, {})
            high_cell = row.get(minuend)
            low_cell = row.get(subtrahend)
            if high_cell is None or low_cell is None:
                continue
            if high_cell.excluded or low_cell.excluded:
                continue
            high_score = high_cell.score
            low_score = low_cell.score
            if high_score is None or low_score is None:
                continue
            high_pass = high_score >= MCNEMAR_PASS_SCORE
            low_pass = low_score >= MCNEMAR_PASS_SCORE
            if high_pass and not low_pass:
                b += 1
            elif low_pass and not high_pass:
                c += 1
        rows.append((minuend, subtrahend, mcnemar_exact(b, c)))
    return tuple(rows)


def arm_costs(batch: Batch, subset: str) -> tuple[ArmCost, ...]:
    """Return token totals and the USD estimate per arm of ``subset``."""
    rows: list[ArmCost] = []
    cells = [cell for cell in batch.cells if cell.subset == subset]
    for arm in batch.arms(subset):
        arm_cells = [cell for cell in cells if cell.arm == arm and not cell.excluded]
        excluded = sum(1 for cell in cells if cell.arm == arm and cell.excluded)
        in_billed = sum(cell.in_billed or 0 for cell in arm_cells)
        cached_in = sum(cell.cached_in or 0 for cell in arm_cells)
        uncached = sum(cell.in_uncached or 0 for cell in arm_cells)
        out = sum(cell.out or 0 for cell in arm_cells)
        priced = all(
            cell.in_uncached is not None
            and cell.cached_in is not None
            and cell.out is not None
            for cell in arm_cells
        )
        cost = (
            estimate_cost(
                batch.model, in_uncached=uncached, cached_in=cached_in, out=out
            )
            if priced
            else None
        )
        rows.append(
            ArmCost(
                subset=subset,
                arm=arm,
                cells=len(arm_cells),
                in_billed=in_billed,
                cached_in=cached_in,
                out=out,
                cache_read_fraction=(cached_in / in_billed) if in_billed else None,
                cost_usd=cost,
                excluded=excluded,
            )
        )
    return tuple(rows)


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Return a markdown table with aligned columns.

    Raises:
        BatchError: When a row does not match the header width.
    """
    for row in rows:
        if len(row) != len(headers):
            raise BatchError(
                f"row has {len(row)} cells, header has {len(headers)}: {row!r}"
            )
    widths = [len(header) for header in headers]
    for row in rows:
        widths = [
            max(width, len(cell)) for width, cell in zip(widths, row, strict=True)
        ]

    def line(cells: Sequence[str]) -> str:
        padded = [cell.ljust(width) for cell, width in zip(cells, widths, strict=True)]
        return "| " + " | ".join(padded) + " |"

    rule = "|" + "|".join("-" * (width + 2) for width in widths) + "|"
    return "\n".join([line(headers), rule, *(line(row) for row in rows)])


def _missing(value: float | None, digits: int) -> str:
    """Render one number, ``—`` when it is missing."""
    if value is None:
        return "—"
    if digits == 0 and float(value).is_integer():
        return f"{int(value):,}"
    return f"{value:,.{digits}f}"


def _signed(value: float | None, digits: int) -> str:
    """Render one signed number, ``—`` when it is missing."""
    if value is None:
        return "—"
    return f"{value:+,.{digits}f}"


def _interval(low: float, high: float, digits: int) -> str:
    """Render a percentile interval as ``[low, high]``."""
    return f"[{_signed(low, digits)}, {_signed(high, digits)}]"


def _comparison_label(minuend: str, subtrahend: str) -> str:
    """Render ``ON - OFF`` for a pair of arm codes."""
    return f"{ARM_LABELS.get(minuend, minuend.upper())} - " + ARM_LABELS.get(
        subtrahend, subtrahend.upper()
    )


def _subset_title(subset: str) -> str:
    """Return the block title of a subset (``m`` → ``M tasks``)."""
    if subset == "m":
        return "M tasks"
    if subset == "c":
        return "C controls"
    return subset.upper()


def coverage_line(batch: Batch) -> str:
    """Return the model-coverage line: who has cells and who is staged."""
    present = batch.model.rsplit("/", 1)[-1].strip()
    staged = [reader for reader in READERS if reader != present]
    if present in READERS:
        state = f"`{present}` only"
    else:
        state = f"`{present}` (not one of the §7 readers)"
    staged_text = ", ".join(f"`{reader}`" for reader in staged)
    return (
        f"Model coverage: {state} — {len(batch.cells)} cells from "
        f"`{batch.model}`. Readers staged-after, with no cells here, so absent "
        f"rather than zero: {staged_text}. The generator is model-agnostic: "
        "point `--batch-dir` at a later reader's artifacts and its rows slot in."
    )


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------


def render_matrix(batch: Batch, subset: str) -> str:
    """Render block (a)/(c): the per-task x per-arm matrix of ``subset``."""
    arms = batch.arms(subset)
    index = batch.by_task(subset)
    headers: list[str] = ["task"]
    for metric in METRICS:
        headers.extend(f"{ARM_LABELS.get(arm, arm)} {metric.label}" for arm in arms)
    headers.extend(f"{ARM_LABELS.get(arm, arm)} settled" for arm in arms)
    headers.extend(f"{ARM_LABELS.get(arm, arm)} flags" for arm in arms)
    headers.extend(f"{ARM_LABELS.get(arm, arm)} viol" for arm in arms)
    rows: list[list[str]] = []
    for task_id in batch.tasks(subset):
        row = index.get(task_id, {})
        line: list[str] = [task_id]
        for metric in METRICS:
            for arm in arms:
                cell = row.get(arm)
                value = metric.read(cell) if cell is not None else None
                line.append(_missing(value, metric.digits) if cell is not None else "—")
        for arm in arms:
            cell = row.get(arm)
            line.append(cell.settle.label() if cell is not None else "—")
        for arm in arms:
            cell = row.get(arm)
            line.append(cell.flags() if cell is not None else "—")
        for arm in arms:
            cell = row.get(arm)
            line.append(
                "—"
                if cell is None
                else f"{len(cell.violations)}{'x' if cell.excluded else ''}"
            )
        rows.append(line)
    return _table(headers, rows)


def _settle_footnote(batch: Batch, subset: str) -> str:
    """Return the footnote explaining an inferred settle, or ``""``."""
    inferred = [
        cell
        for cell in batch.cells
        if cell.subset == subset and cell.settle.source == "inferred"
    ]
    missing = [
        cell
        for cell in batch.cells
        if cell.subset == subset and cell.settle.source == "missing"
    ]
    if not inferred and not missing:
        return ""
    parts: list[str] = []
    if inferred:
        parts.append(
            f"`*` = settle inferred from the turn count (T ≥ {CAP_TURNS} reads "
            f"`cap*`, otherwise `y*` with no exit code): {len(inferred)} cell(s) "
            "have no readable `run.json`."
        )
    if missing:
        parts.append(f"`?` = no settle recorded: {len(missing)} cell(s).")
    return " ".join(parts)


def render_summary(batch: Batch, subset: str) -> str:
    """Render block (b): arm medians/means, paired deltas and McNemar."""
    arms = batch.arms(subset)
    stats = deltas(batch, subset, arms=arms)
    by_comparison: dict[tuple[str, str], dict[str, Delta]] = {}
    for entry in stats:
        by_comparison.setdefault((entry.minuend, entry.subtrahend), {})[
            entry.metric
        ] = entry
    pairs = len(batch.tasks(subset))

    arm_headers = ["metric", "pairs"]
    for arm in arms:
        arm_headers.extend(
            [f"{ARM_LABELS.get(arm, arm)} median", f"{ARM_LABELS.get(arm, arm)} mean"]
        )
    arm_rows: list[list[str]] = []
    comparisons = [
        (high, low) for high, low in COMPARISONS if high in arms and low in arms
    ]
    for metric in METRICS:
        first = (
            by_comparison.get(comparisons[0], {}).get(metric.key)
            if comparisons
            else None
        )
        arm_rows.append(
            [
                metric.label,
                str(first.pairs if first is not None else pairs),
                *(
                    text
                    for arm in arms
                    for text in (
                        _missing(
                            (_median(_arm_values(batch, subset, arm, metric))),
                            metric.digits,
                        ),
                        _missing(
                            _mean(_arm_values(batch, subset, arm, metric)),
                            metric.digits,
                        ),
                    )
                ),
            ]
        )

    delta_headers = ["metric"]
    delta_headers.extend(_comparison_label(high, low) for high, low in comparisons)
    delta_rows: list[list[str]] = []
    coverage_row: list[str] = ["paired coverage both/scheduled"]
    for comparison in comparisons:
        first = next(iter(by_comparison.get(comparison, {}).values()), None)
        coverage_row.append("-" if first is None else first.coverage)
    delta_rows.append(coverage_row)
    for metric in METRICS:
        cells: list[str] = [metric.label]
        for comparison in comparisons:
            delta = by_comparison.get(comparison, {}).get(metric.key)
            if delta is None:
                cells.append("—")
                continue
            stat = delta.stat
            cells.append(
                f"mean {_signed(stat.mean, metric.digits)} "
                f"{_interval(stat.mean_ci.low, stat.mean_ci.high, metric.digits)}"
                f" · med {_signed(stat.median, metric.digits)} "
                f"{_interval(stat.median_ci.low, stat.median_ci.high, metric.digits)}"
            )
        delta_rows.append(cells)

    mc_rows: list[list[str]] = []
    for high, low, test in mcnemar_by_comparison(batch, subset, arms=arms):
        mc_rows.append(
            [
                _comparison_label(high, low),
                str(test.b),
                str(test.c),
                str(test.discordant),
                f"{test.p_value:.4f}",
            ]
        )

    lines = [
        f"Medians and means per arm over the {pairs} paired tasks of this "
        f"subset; deltas are "
        + ", ".join(_comparison_label(high, low) for high, low in comparisons)
        + f", paired per task with a {batch.samples:,}-sample bootstrap "
        f"({int(CONFIDENCE * 100)}% percentile CI, seed {batch.bootstrap_seed}).",
        "",
        "### Arm medians and means",
        "",
        _table(arm_headers, arm_rows),
        "",
        "### Paired deltas (mean and median, 95% CI)",
        "",
        _table(delta_headers, delta_rows),
        "",
        "### McNemar on a binary pass (score 1.0)",
        "",
        _table(
            ["comparison", "b", "c", "discordant", "exact p (two-sided)"],
            mc_rows,
        ),
        "",
        "`b` = minuend passed and subtrahend failed; `c` = the reverse.",
    ]
    return "\n".join(lines)


def render_costs(batch: Batch) -> str:
    """Render block (d): per-arm cost totals with the grader kept separate."""
    rows: list[list[str]] = []
    for subset in batch.subsets():
        for cost in arm_costs(batch, subset):
            rows.append(
                [
                    _subset_title(subset),
                    ARM_LABELS.get(cost.arm, cost.arm),
                    str(cost.cells),
                    str(cost.excluded),
                    f"{cost.in_billed:,}",
                    f"{cost.cached_in:,}",
                    f"{cost.out:,}",
                    _missing(cost.cache_read_fraction, 2),
                    "unpriced" if cost.cost_usd is None else f"${cost.cost_usd:.4f}",
                ]
            )
    grader_rows: list[list[str]] = [
        [
            row.role,
            f"`{row.model}`",
            str(row.calls),
            f"{row.prompt_tokens:,}",
            f"{row.cached_tokens:,}",
            f"{row.completion_tokens:,}",
            "—" if row.cost_usd is None else f"${row.cost_usd:.4f}",
        ]
        for row in batch.grader
    ]
    agent_total = sum(
        cost.cost_usd
        for subset in batch.subsets()
        for cost in arm_costs(batch, subset)
        if cost.cost_usd is not None
    )
    grader_total = sum(row.cost_usd for row in batch.grader if row.cost_usd is not None)
    lines = [
        "Cost is the §2 `models.dev` snapshot times the recorded tokens — an "
        "estimate, not a bill. Cache-read is priced at its own row.",
        "",
        _table(
            [
                "subset",
                "arm",
                "cells",
                "excluded",
                "in_billed",
                "cached-in",
                "out",
                "cache-read",
                "cost",
            ],
            rows,
        ),
        "",
        "### Grader and agreement (separate from the agent totals)",
        "",
        _table(
            ["role", "model", "calls", "prompt", "cached", "completion", "cost"],
            grader_rows,
        ),
        "",
        f"Agent total ${agent_total:.4f} (M and C cells above); grader and "
        f"agreement ${grader_total:.4f} kept apart, never folded into an arm.",
    ]
    return "\n".join(lines)


def render_labels(batch: Batch) -> str:
    """Render block (e): violations by class, capped cells and the XDG note."""
    counts: Counter[str] = Counter()
    cells_by_code: dict[str, set[tuple[str, str]]] = {}
    arms_by_code: dict[str, Counter[str]] = {}
    coded_cells = 0
    for cell in batch.cells:
        if cell.violations:
            coded_cells += 1
        for code in cell.violations:
            counts[code] += 1
            cells_by_code.setdefault(code, set()).add((cell.task_id, cell.arm))
            arms_by_code.setdefault(code, Counter())[cell.arm] += 1
    violation_rows: list[list[str]] = []
    for code, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        arms = arms_by_code.get(code, Counter())
        violation_rows.append(
            [
                VIOLATION_CLASSES.get(code, "other"),
                code,
                str(count),
                str(len(cells_by_code.get(code, set()))),
                str(arms.get("off", 0)),
                str(arms.get("files", 0)),
                str(arms.get("on", 0)),
            ]
        )
    total_codes = sum(counts.values())
    capped_rows: list[list[str]] = []
    for cell in batch.cells:
        if not (cell.settle.capped or cell.settle.timed_out):
            continue
        capped_rows.append(
            [
                cell.task_id,
                ARM_LABELS.get(cell.arm, cell.arm),
                cell.settle.label(),
                "—" if cell.settle.exit_code is None else str(cell.settle.exit_code),
                _missing(cell.score, 2),
                _missing(cell.turns, 0),
            ]
        )
    capped_rows.sort(key=lambda row: (row[0], row[1]))
    store_written = sum(1 for cell in batch.cells if cell.store_written)
    lines = [
        "### Violation codes by class",
        "",
        f"{total_codes} violation codes across {coded_cells} of "
        f"{len(batch.cells)} cells; a code is counted once per cell it appears "
        "in, and a coded cell is invalid under §4.4 even when its answer scored.",
        "",
        _table(
            ["class", "code", "codes", "cells", "OFF", "FILES", "ON"],
            violation_rows,
        ),
        "",
        HARD_EXCLUSION_NOTE,
        "",
        _table(
            ["subset", "arm", "cells", "excluded"],
            [
                [
                    _subset_title(subset),
                    ARM_LABELS.get(arm, arm),
                    str(
                        sum(
                            1
                            for cell in batch.cells
                            if cell.subset == subset and cell.arm == arm
                        )
                    ),
                    str(
                        sum(
                            1
                            for cell in batch.cells
                            if cell.subset == subset
                            and cell.arm == arm
                            and cell.excluded
                        )
                    ),
                ]
                for subset in batch.subsets()
                for arm in batch.arms(subset)
            ],
        ),
        "",
        "A `path_outside_sandbox` hit on `/` or `/home` and an "
        "`agent_home_access` hit on the run's own `/run/home` are the "
        "protocol's own probes of a permissive sandbox: they mark the run "
        "invalid, not the answer wrong. `credential_in_output` counts a hit "
        "in the cell's own copied `auth.json`, never an escaped credential.",
        "",
        "### Capped cells",
        "",
        *(
            [_table(["task", "arm", "settle", "exit", "score", "T"], capped_rows)]
            if capped_rows
            else ["No capped or timed-out cell in this batch."]
        ),
        "",
        CAP_NOTE,
        "",
        "### XDG store-default defect",
        "",
        XDG_STORE_NOTE,
        "",
        f"Store integrity: {store_written} of {len(batch.cells)} cells wrote to "
        "the run store (all expected 0 for OFF and for a read-only snapshot).",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Assembly and CLI
# ---------------------------------------------------------------------------


def as_scored_block(batch: Batch) -> str:
    """Render the report's as-scored and hard-exclusion numbers side by side."""
    rows: list[list[str]] = []
    for comparison in batch.comparisons:
        old = _mapping(comparison.get("accuracy_as_scored"))
        new = _mapping(comparison.get("accuracy"))
        rows.append(
            [
                f"{_str_or_none(comparison.get('label')) or '—'} "
                f"({(_str_or_none(comparison.get('subset')) or 'm').upper()})",
                f"{_int_or_none(comparison.get('pairs_as_scored')) or 0} -> "
                f"{_int_or_none(comparison.get('pairs')) or 0}",
                _paired_band(old),
                _paired_band(new),
                _paired_test(_mapping(comparison.get("mcnemar_as_scored"))),
                _paired_test(_mapping(comparison.get("mcnemar"))),
            ]
        )
    return "\n".join(
        [
            "The same grades, read twice: `as scored` keeps every graded cell "
            "(the old headline), `hard exclusion` drops every cell carrying a "
            "hard code. The delta column is the change the exclusion makes.",
            "",
            _table(
                [
                    "comparison",
                    "pairs as-scored -> new",
                    "accuracy as-scored [95% CI]",
                    "accuracy hard-exclusion [95% CI]",
                    "McNemar as-scored b/c p",
                    "McNemar hard-exclusion b/c p",
                ],
                rows,
            ),
            "",
            "Cost per arm in both readings:",
            "",
            render_cost_comparison_from_report(batch),
        ]
    )


def _paired_band(block: Mapping[str, Any]) -> str:
    """Render one accuracy block as ``mean [low, high]``, ``—`` when absent."""
    mean = _float_or_none(block.get("mean"))
    interval = _mapping(block.get("mean_ci"))
    low = _float_or_none(interval.get("low"))
    high = _float_or_none(interval.get("high"))
    if mean is None:
        return "—"
    return f"{_signed(mean, 2)} " + (
        f"[{_signed(low, 2)}, {_signed(high, 2)}]"
        if low is not None and high is not None
        else "—"
    )


def _paired_test(block: Mapping[str, Any]) -> str:
    """Render one McNemar block as ``b / c p=…``, ``—`` when absent."""
    b = _int_or_none(block.get("b_off_fail_on_pass"))
    c = _int_or_none(block.get("c_off_pass_on_fail"))
    p = _float_or_none(block.get("exact_p_two_sided"))
    if b is None or c is None or p is None:
        return "—"
    return f"{b} / {c}  p={p:.4f}"


def render_cost_comparison_from_report(batch: Batch) -> str:
    """Render each arm's as-scored and hard-exclusion cost from the report."""
    before = {
        _str_or_none(row.get("arm")): row
        for row in (_mapping(item) for item in _sequence(batch.raw_costs))
    }
    after = {
        _str_or_none(row.get("arm")): row
        for row in (_mapping(item) for item in _sequence(batch.raw_costs_excluded))
    }
    rows: list[list[str]] = []
    for arm in sorted(key for key in before if key is not None):
        old = before[arm]
        new = after.get(arm, {})
        rows.append(
            [
                ARM_LABELS.get(arm, arm),
                str(_int_or_none(old.get("cells")) or 0),
                str(_int_or_none(new.get("excluded")) or 0),
                str(_int_or_none(new.get("cells")) or 0),
                _dollars(_float_or_none(old.get("cost_usd"))),
                _dollars(_float_or_none(new.get("cost_usd"))),
            ]
        )
    return _table(
        [
            "arm",
            "cells as-scored",
            "excluded",
            "cells scored",
            "cost as-scored",
            "cost hard-exclusion",
        ],
        rows,
    )


def _dollars(value: float | None) -> str:
    """Render a USD estimate, ``unpriced`` when the model has no price row."""
    return "unpriced" if value is None else f"${value:.4f}"


def render_comparison(batch: Batch) -> str:
    """Render the whole markdown table set of one reader's batch."""
    subsets = batch.subsets()
    lines = [
        f"# pilot-core comparison — `{batch.model}`",
        "",
        coverage_line(batch),
        "",
        f"Batch `{batch.suite}`, seed {batch.seed if batch.seed is not None else '—'}, "
        f"{len(batch.cells)} cells, source `{batch.source}`. "
        f"Bootstrap: {batch.samples:,} paired resamples, seed "
        f"{batch.bootstrap_seed}, 95% percentile CI; a pass is score 1.0.",
    ]
    if batch.caveat:
        lines.extend(["", batch.caveat])
    letters = {"m": "a", "c": "c"}
    for subset in subsets:
        title = _subset_title(subset)
        arms = ", ".join(ARM_LABELS.get(arm, arm) for arm in batch.arms(subset))
        letter = letters.get(subset, "a")
        lines.extend(
            [
                "",
                f"## ({letter}) {title} — per task x per arm ({arms})",
                "",
                render_matrix(batch, subset),
            ]
        )
        footnote = _settle_footnote(batch, subset)
        if footnote:
            lines.extend(["", footnote])
        if subset == "m":
            lines.extend(
                [
                    "",
                    f"## (b) {title} — arm summaries and paired deltas",
                    "",
                    render_summary(batch, subset),
                ]
            )
        if subset == "c":
            lines.extend(
                [
                    "",
                    "C controls are the non-inferiority check: memory must not "
                    "hurt accuracy on the checkout tasks the briefing does not "
                    "answer.",
                ]
            )
    if batch.comparisons:
        lines.extend(
            [
                "",
                "## (b2) As scored versus hard exclusion",
                "",
                as_scored_block(batch),
            ]
        )
    lines.extend(
        [
            "",
            "## (d) Cost — per arm, grader separate",
            "",
            render_costs(batch),
            "",
            "## (e) Labels — violations, caps, XDG store-default defect",
            "",
            render_labels(batch),
        ]
    )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Render the comparison tables and print them (optionally writing a file).

    Returns:
        ``0`` on success, ``2`` when a batch artifact cannot be read.
    """
    parser = argparse.ArgumentParser(
        prog="python -m eval.usefulness.compare_table",
        description=(
            "Render the per-arm comparison table set from a pilot-core batch "
            "(pure parse/render: no network, no model call)."
        ),
    )
    parser.add_argument(
        "--batch-dir",
        default="eval/data/usefulness/pilot-core",
        help="batch artifact directory, or a parent of per-reader subdirectories",
    )
    parser.add_argument(
        "--runs-dir",
        default=None,
        help="optional runs/ root when the summary's run.json paths moved",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=BOOTSTRAP_SAMPLES,
        help=f"paired-bootstrap resamples (default {BOOTSTRAP_SAMPLES})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=BOOTSTRAP_SEED,
        help=f"paired-bootstrap seed (default {BOOTSTRAP_SEED})",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="write the markdown here instead of only printing it",
    )
    args = parser.parse_args(argv)
    try:
        batches = discover_batches(
            args.batch_dir,
            runs_dir=args.runs_dir,
            samples=args.samples,
            seed=args.seed,
        )
    except BatchError as exc:
        print(f"compare_table: {exc}", file=sys.stderr)
        return 2
    markdown = "\n".join(render_comparison(batch) for batch in batches)
    if args.out is not None:
        Path(args.out).expanduser().write_text(markdown, encoding="utf-8")
    print(markdown, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
