"""The bridge's three-arm table and paired deltas.

Reads the driver's ``summary.json`` and the judge's ``grades.json`` and joins
them per ``(question_id, condition)``.  It prints exactly what the task
pre-registered and nothing else:

* **per arm** — accuracy (mean rubric score), turns to final (median), billed
  input tokens (median), cost (estimate), plus the flags that make accuracy
  readable: abstention, hallucination, the mechanical ``id_hit`` and
  gold-delivered rate;
* **per pair** (``ON - OFF``, ``ON - FILES``, ``FILES - OFF``) - the paired
  difference of accuracy with a 10 000-sample paired bootstrap 95 % interval
  (seed 42, the repo's Phase 0 convention), the McNemar discordant counts and
  exact two-sided p-value on binary pass, and the **paired coverage** column
  (questions both arms keep, over questions scheduled) beside every delta;
* **exclusions** — a cell with a hard protocol code (store access, a written
  store, a changed workspace, a credential in the output) leaves the arm mean
  and the paired statistics and is counted in its arm's ``excluded`` row; a
  soft code only labels the cell.

Everything is deterministic Python over the two files: no network, no clock,
no model call.  The report carries aggregates, ids of questions and booleans —
never a candidate answer, an ideal answer or a memory's text.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

from eval.bridge import judge as bridge_judge
from eval.usefulness.report import (
    BootstrapStat,
    McNemar,
    mcnemar_exact,
    paired_bootstrap,
)

#: The comparisons the task pre-registers, in report order.
COMPARISONS: Final = (
    ("on", "off"),
    ("on", "files"),
    ("files", "off"),
)

#: The two cohorts the plan groups the ten abilities into.  A *policy-matched*
#: ability asks for something the chat's own policy decides (what is current,
#: what changed, what a preference is), so the store's briefing is the shape
#: that should carry it.  A *keep-everything* ability asks for the chat's own
#: content, so the arm that keeps every message is the natural one.
POLICY_MATCHED: Final = (
    "knowledge_update",
    "temporal_reasoning",
    "multi_session_reasoning",
    "preference_following",
)
KEEP_EVERYTHING: Final = (
    "information_extraction",
    "summarization",
    "event_ordering",
    "abstention",
    "contradiction_resolution",
    "instruction_following",
)

#: Report schema.
REPORT_SCHEMA: Final = "eval-bridge/report/1"


class ReportError(ValueError):
    """The two artifacts do not join: a schema, a model or a panel mismatch."""


@dataclass(frozen=True, slots=True)
class CellFacts:
    """One cell's reportable numbers (grades joined with run metrics)."""

    question_id: str
    chat: int
    ability: str
    condition: str
    excluded: bool
    score: float | None
    turns: int | None
    in_billed: int | None
    out: int | None
    cost: float | None
    gold_delivered: bool
    abstained: bool
    hallucinated: bool
    id_hit: bool
    hard: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ArmRow:
    """One arm's aggregate row."""

    arm: str
    cells: int
    excluded: int
    accuracy: float | None
    turns_median: float | None
    in_billed_median: float | None
    out_median: float | None
    cost: float | None
    unpriced: int
    abstention_rate: float | None
    hallucination_rate: float | None
    id_hit_rate: float | None
    gold_delivered_rate: float | None

    def to_dict(self) -> dict[str, Any]:
        """Return the row as a JSON mapping."""
        return {
            "arm": self.arm,
            "cells": self.cells,
            "excluded": self.excluded,
            "accuracy": self.accuracy,
            "turns_median": self.turns_median,
            "in_billed_median": self.in_billed_median,
            "out_median": self.out_median,
            "cost_usd": self.cost,
            "unpriced": self.unpriced,
            "abstention_rate": self.abstention_rate,
            "hallucination_rate": self.hallucination_rate,
            "id_hit_rate": self.id_hit_rate,
            "gold_delivered_rate": self.gold_delivered_rate,
        }


@dataclass(frozen=True, slots=True)
class PairRow:
    """One paired comparison: its size, its deltas and its coverage."""

    arm: str
    base: str
    pairs: int
    scheduled: int
    coverage: str
    accuracy: BootstrapStat | None
    mcnemar: McNemar
    turns: BootstrapStat | None
    in_billed: BootstrapStat | None

    def to_dict(self) -> dict[str, Any]:
        """Return the comparison as a JSON mapping."""
        return {
            "arm": self.arm,
            "base": self.base,
            "pairs": self.pairs,
            "scheduled": self.scheduled,
            "coverage": self.coverage,
            "accuracy": None if self.accuracy is None else self.accuracy.to_dict(),
            "mcnemar": self.mcnemar.to_dict(),
            "turns": None if self.turns is None else self.turns.to_dict(),
            "in_billed": (None if self.in_billed is None else self.in_billed.to_dict()),
        }


@dataclass(frozen=True, slots=True)
class AbilityRow:
    """One ability's accuracy per arm, labelled with its cohort."""

    ability: str
    cohort: str
    cells: int
    accuracy: Mapping[str, float | None]

    def to_dict(self) -> dict[str, Any]:
        """Return the row as a JSON mapping."""
        return {
            "ability": self.ability,
            "cohort": self.cohort,
            "cells": self.cells,
            "accuracy": dict(self.accuracy),
        }


@dataclass(frozen=True, slots=True)
class CrossRow:
    """One arm of two batches on the questions both batches ran."""

    arm: str
    left: str
    right: str
    pairs: int
    scheduled: int
    coverage: str
    left_accuracy: float | None
    right_accuracy: float | None
    accuracy: BootstrapStat | None
    mcnemar: McNemar

    def to_dict(self) -> dict[str, Any]:
        """Return the comparison as a JSON mapping."""
        return {
            "arm": self.arm,
            "left": self.left,
            "right": self.right,
            "pairs": self.pairs,
            "scheduled": self.scheduled,
            "coverage": self.coverage,
            "left_accuracy": self.left_accuracy,
            "right_accuracy": self.right_accuracy,
            "accuracy": None if self.accuracy is None else self.accuracy.to_dict(),
            "mcnemar": self.mcnemar.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class Report:
    """The whole report: arm rows, pair rows and the batch's own facts."""

    model: str
    batch: str
    panel_sha256: str
    panel_size: int
    arms: tuple[ArmRow, ...]
    pairs: tuple[PairRow, ...]
    abilities: tuple[AbilityRow, ...]
    uncovered: tuple[str, ...]
    agreement: Mapping[str, Any]
    grader_cost_usd: float | None
    spend_usd_by_arm: Mapping[str, float]
    cost_stopped: tuple[str, ...]
    deviations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return the report as a JSON mapping."""
        return {
            "schema": REPORT_SCHEMA,
            "batch": self.batch,
            "model": self.model,
            "panel_sha256": self.panel_sha256,
            "panel_size": self.panel_size,
            "arms": [arm.to_dict() for arm in self.arms],
            "pairs": [pair.to_dict() for pair in self.pairs],
            "abilities": [row.to_dict() for row in self.abilities],
            "uncovered": list(self.uncovered),
            "agreement": dict(self.agreement),
            "grader_cost_usd": self.grader_cost_usd,
            "spend_usd_by_arm": dict(self.spend_usd_by_arm),
            "cost_stopped": list(self.cost_stopped),
            "deviations": list(self.deviations),
        }


def _mapping(value: object) -> Mapping[str, Any]:
    """Return ``value`` as a mapping, an empty one when it is not."""
    return value if isinstance(value, Mapping) else {}


def _float(value: object) -> float | None:
    """Return ``value`` as a float, ``None`` when absent or non-numeric."""
    return float(value) if isinstance(value, (int, float)) else None


def _int(value: object) -> int | None:
    """Return ``value`` as an int, ``None`` when absent or non-numeric."""
    return (
        int(value) if isinstance(value, int) and not isinstance(value, bool) else None
    )


def join(
    summary: Mapping[str, Any], grades: Mapping[str, Any]
) -> tuple[CellFacts, ...]:
    """Join a summary's cells with the grades by ``(question_id, condition)``.

    Raises:
        ReportError: The two artifacts name different models or panels, or a
            cell has no grade.
    """
    if summary.get("schema") != "eval-bridge/summary/1":
        raise ReportError("summary is not an eval-bridge summary")
    if grades.get("schema") != "eval-bridge/grades/1":
        raise ReportError("grades are not eval-bridge grades")
    if summary.get("panel_sha256") != grades.get("panel_sha256"):
        raise ReportError("summary and grades were built from different panels")
    graded: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in grades.get("rows", []):
        if isinstance(row, Mapping):
            graded[(str(row["task_id"]), str(row["condition"]))] = row
    model = str(summary.get("model", ""))
    price_row = bridge_judge.price_for(model)
    cells: list[CellFacts] = []
    for cell in summary.get("cells", []):
        if not isinstance(cell, Mapping):
            continue
        question_id = str(cell.get("question_id", ""))
        condition = str(cell.get("condition", ""))
        metrics = _mapping(cell.get("metrics"))
        grade = graded.get((question_id, condition))
        if grade is None:
            raise ReportError(f"cell {question_id}|{condition} has no grade")
        in_billed = _int(metrics.get("in_billed"))
        out = _int(metrics.get("out"))
        cost = (
            None
            if price_row is None or in_billed is None or out is None
            else in_billed / 1_000_000 * price_row[0] + out / 1_000_000 * price_row[1]
        )
        hard = tuple(str(code) for code in cell.get("hard", []))
        cells.append(
            CellFacts(
                question_id=question_id,
                chat=int(cell.get("chat", 0)),
                ability=str(cell.get("ability", "")),
                condition=condition,
                excluded=bool(hard),
                score=_float(grade.get("score")),
                turns=_int(metrics.get("turns")),
                in_billed=in_billed,
                out=out,
                cost=cost,
                gold_delivered=bool(cell.get("gold_delivered")),
                abstained=bool(grade.get("abstained")),
                hallucinated=bool(grade.get("hallucinated")),
                id_hit=bool(grade.get("id_hit")),
                hard=hard,
            )
        )
    return tuple(cells)


def _rate(values: Sequence[bool]) -> float | None:
    """Return the share of true values, ``None`` over an empty sequence."""
    return sum(1 for value in values if value) / len(values) if values else None


def _median(values: Sequence[float]) -> float | None:
    """Return the median, ``None`` over an empty sequence."""
    return statistics.median(values) if values else None


def arm_rows(cells: Sequence[CellFacts]) -> tuple[ArmRow, ...]:
    """Return one aggregate row per arm, in the plan's arm order."""
    rows: list[ArmRow] = []
    for arm in ("off", "files", "on"):
        scoped = [cell for cell in cells if cell.condition == arm]
        kept = [cell for cell in scoped if not cell.excluded]
        scores = [cell.score for cell in kept if cell.score is not None]
        rows.append(
            ArmRow(
                arm=arm,
                cells=len(scoped),
                excluded=len(scoped) - len(kept),
                accuracy=sum(scores) / len(scores) if scores else None,
                turns_median=_median(
                    [float(cell.turns) for cell in kept if cell.turns is not None]
                ),
                in_billed_median=_median(
                    [
                        float(cell.in_billed)
                        for cell in kept
                        if cell.in_billed is not None
                    ]
                ),
                out_median=_median(
                    [float(cell.out) for cell in kept if cell.out is not None]
                ),
                cost=(
                    sum(cell.cost for cell in kept if cell.cost is not None)
                    if any(cell.cost is not None for cell in kept)
                    else None
                ),
                unpriced=sum(1 for cell in kept if cell.cost is None),
                abstention_rate=_rate([cell.abstained for cell in kept]),
                hallucination_rate=_rate([cell.hallucinated for cell in kept]),
                id_hit_rate=_rate([cell.id_hit for cell in kept]),
                gold_delivered_rate=_rate([cell.gold_delivered for cell in kept]),
            )
        )
    return tuple(rows)


def _paired(cells: Sequence[CellFacts], arm: str, base: str) -> PairRow:
    """Return one paired comparison's deltas, McNemar counts and coverage."""
    by_key: dict[tuple[str, str], CellFacts] = {
        (cell.question_id, cell.condition): cell for cell in cells
    }
    scheduled = {cell.question_id for cell in cells if cell.condition in (arm, base)}
    pairs: list[tuple[CellFacts, CellFacts]] = []
    for question_id in sorted(scheduled):
        one = by_key.get((question_id, arm))
        other = by_key.get((question_id, base))
        if one is None or other is None:
            continue
        if one.excluded or other.excluded:
            continue
        pairs.append((one, other))
    accuracy_diffs: list[float] = []
    turns_diffs: list[float] = []
    billed_diffs: list[float] = []
    b = c = 0
    for one, other in pairs:
        if one.score is not None and other.score is not None:
            accuracy_diffs.append(one.score - other.score)
            one_pass = one.score >= 1.0
            other_pass = other.score >= 1.0
            b += 1 if (one_pass and not other_pass) else 0
            c += 1 if (other_pass and not one_pass) else 0
        if one.turns is not None and other.turns is not None:
            turns_diffs.append(float(one.turns - other.turns))
        if one.in_billed is not None and other.in_billed is not None:
            billed_diffs.append(float(one.in_billed - other.in_billed))
    return PairRow(
        arm=arm,
        base=base,
        pairs=len(pairs),
        scheduled=len(scheduled),
        coverage=f"{len(pairs)}/{len(scheduled)}",
        accuracy=paired_bootstrap(accuracy_diffs) if accuracy_diffs else None,
        mcnemar=mcnemar_exact(b, c),
        turns=paired_bootstrap(turns_diffs) if turns_diffs else None,
        in_billed=paired_bootstrap(billed_diffs) if billed_diffs else None,
    )


def _mean(scores: Sequence[float]) -> float | None:
    """Return the mean, ``None`` over an empty sequence."""
    return sum(scores) / len(scores) if scores else None


def ability_rows(cells: Sequence[CellFacts]) -> tuple[AbilityRow, ...]:
    """Return one accuracy row per ability the panel carries, by cohort.

    Abilities the panel never asks (the plan's other six) are left out of the
    table and named in :func:`uncovered_abilities` instead, so a table row is
    always backed by cells.
    """
    rows: list[AbilityRow] = []
    for cohort, abilities in (
        ("policy-matched", POLICY_MATCHED),
        ("keep-everything", KEEP_EVERYTHING),
    ):
        for ability in abilities:
            kept = [
                cell for cell in cells if cell.ability == ability and not cell.excluded
            ]
            if not kept:
                continue
            accuracy: dict[str, float | None] = {}
            for arm in ("off", "files", "on"):
                accuracy[arm] = _mean(
                    [
                        cell.score
                        for cell in kept
                        if cell.condition == arm and cell.score is not None
                    ]
                )
            rows.append(
                AbilityRow(
                    ability=ability, cohort=cohort, cells=len(kept), accuracy=accuracy
                )
            )
    return tuple(rows)


def uncovered_abilities(cells: Sequence[CellFacts]) -> tuple[str, ...]:
    """Return the plan's abilities the panel asks no question of."""
    present = {cell.ability for cell in cells}
    return tuple(
        ability
        for ability in POLICY_MATCHED + KEEP_EVERYTHING
        if ability not in present
    )


def cross_batch(
    left_summary: Mapping[str, Any],
    left_grades: Mapping[str, Any],
    right_summary: Mapping[str, Any],
    right_grades: Mapping[str, Any],
    *,
    arm: str = "on",
) -> CrossRow:
    """Compare one arm of two batches on the questions both of them ran.

    Both batches are joined the same way the arm table joins them, so the same
    grader, the same panel and the same pre-registered rules apply; only the
    reader model differs.  Pairs are (left, right) on the shared questions, and
    the bootstrap interval is the same 10 000-sample paired one the arm
    comparisons use.
    """
    left = join(left_summary, left_grades)
    right = join(right_summary, right_grades)
    left_by = {(cell.question_id, cell.condition): cell for cell in left}
    right_by = {(cell.question_id, cell.condition): cell for cell in right}
    shared = sorted(
        {cell.question_id for cell in left if cell.condition == arm}
        & {cell.question_id for cell in right if cell.condition == arm}
    )
    pairs: list[tuple[CellFacts, CellFacts]] = []
    for question_id in shared:
        one = left_by.get((question_id, arm))
        other = right_by.get((question_id, arm))
        if one is None or other is None:
            continue
        if one.excluded or other.excluded:
            continue
        pairs.append((one, other))
    diffs = [
        one.score - other.score
        for one, other in pairs
        if one.score is not None and other.score is not None
    ]
    b = sum(
        1
        for one, other in pairs
        if one.score is not None
        and other.score is not None
        and one.score >= 1.0
        and other.score < 1.0
    )
    c = sum(
        1
        for one, other in pairs
        if one.score is not None
        and other.score is not None
        and other.score >= 1.0
        and one.score < 1.0
    )
    return CrossRow(
        arm=arm,
        left=str(left_summary.get("model", "")),
        right=str(right_summary.get("model", "")),
        pairs=len(pairs),
        scheduled=len(shared),
        coverage=f"{len(pairs)}/{len(shared)}",
        left_accuracy=_mean([one.score for one, _ in pairs if one.score is not None]),
        right_accuracy=_mean(
            [other.score for _, other in pairs if other.score is not None]
        ),
        accuracy=paired_bootstrap(diffs) if diffs else None,
        mcnemar=mcnemar_exact(b, c),
    )


def build_report(summary: Mapping[str, Any], grades: Mapping[str, Any]) -> Report:
    """Join the artifacts and build the whole report."""
    cells = join(summary, grades)
    pairs = tuple(_paired(cells, arm, base) for arm, base in COMPARISONS)
    grader_block = _mapping(grades.get("grader_usage"))
    spend = {
        str(key): float(value)
        for key, value in _mapping(summary.get("spend_usd_by_arm")).items()
        if isinstance(value, (int, float))
    }
    return Report(
        model=str(summary.get("model", "")),
        batch=str(summary.get("batch", "")),
        panel_sha256=str(summary.get("panel_sha256", "")),
        panel_size=int(summary.get("panel_size", 0)),
        arms=arm_rows(cells),
        pairs=pairs,
        abilities=ability_rows(cells),
        uncovered=uncovered_abilities(cells),
        agreement=_mapping(grades.get("agreement")),
        grader_cost_usd=_float(grader_block.get("cost_usd")),
        spend_usd_by_arm=spend,
        cost_stopped=tuple(str(item) for item in summary.get("cost_stopped", [])),
        deviations=tuple(str(item) for item in grades.get("deviations", [])),
    )


def _number(value: float | None, digits: int = 3) -> str:
    """Return a float for a table cell, ``-`` when absent."""
    return "-" if value is None else f"{value:.{digits}f}"


def _diff(stat: BootstrapStat | None) -> str:
    """Return ``mean [low, high]`` for one bootstrap statistic."""
    if stat is None:
        return "-"
    return (
        f"{stat.mean:+.3f} [{stat.mean_ci.low:+.3f}, {stat.mean_ci.high:+.3f}]"
        f" p(<=0)={stat.p_le_zero:.3f}"
    )


def render_per_ability(report: Report) -> str:
    """Render the per-ability accuracy table, grouped by cohort."""
    lines = [
        "| ability | cohort | cells | off | files | on |",
        "|---|---|---|---|---|---|",
    ]
    for row in report.abilities:
        lines.append(
            f"| {row.ability} | {row.cohort} | {row.cells} |"
            f" {_number(row.accuracy.get('off'))} |"
            f" {_number(row.accuracy.get('files'))} |"
            f" {_number(row.accuracy.get('on'))} |"
        )
    covered = [row.ability for row in report.abilities]
    lines.append("")
    lines.append(
        f"Panel covers {len(covered)} of {len(POLICY_MATCHED) + len(KEEP_EVERYTHING)}"
        f" abilities ({', '.join(covered)})."
    )
    if report.uncovered:
        lines.append(f"Not covered by this panel: {', '.join(report.uncovered)}.")
    return "\n".join(lines) + "\n"


def render_cross(row: CrossRow) -> str:
    """Render the two-reader row on the questions both batches ran."""
    accuracy = _diff(row.accuracy)
    return (
        f"| {row.arm} | {row.pairs} | {row.coverage} |"
        f" `{row.left}` {_number(row.left_accuracy)} |"
        f" `{row.right}` {_number(row.right_accuracy)} |"
        f" {accuracy} | {row.mcnemar.b}/{row.mcnemar.c},"
        f" p={row.mcnemar.p_value:.4f} |\n"
    )


def render(report: Report) -> str:
    """Render the report as the task's markdown shape (<=40 lines)."""
    lines: list[str] = []
    lines.append(f"# BEAM bridge — {report.panel_size} questions, model {report.model}")
    lines.append(
        f"batch `{report.batch}`, panel sha256 `{report.panel_sha256[:16]}`,"
        f" grader cost ${_number(report.grader_cost_usd, 4)}"
    )
    lines.append("")
    lines.append(
        "| arm | cells | excl | accuracy | turns (med) | in_billed (med) |"
        " out (med) | cost $ | abstain | halluc | id_hit | gold-deliv |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in report.arms:
        lines.append(
            f"| {arm.arm} | {arm.cells} | {arm.excluded} |"
            f" {_number(arm.accuracy)} | {_number(arm.turns_median, 1)} |"
            f" {_number(arm.in_billed_median, 0)} | {_number(arm.out_median, 0)} |"
            f" {_number(arm.cost, 2)} | {_number(arm.abstention_rate)} |"
            f" {_number(arm.hallucination_rate)} | {_number(arm.id_hit_rate)} |"
            f" {_number(arm.gold_delivered_rate)} |"
        )
    lines.append("")
    lines.append(
        "| comparison | pairs | coverage | d accuracy (mean [CI]) |"
        " McNemar b/c, p | d turns (mean [CI]) | d in_billed (mean [CI]) |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for pair in report.pairs:
        lines.append(
            f"| {pair.arm} - {pair.base} | {pair.pairs} | {pair.coverage} |"
            f" {_diff(pair.accuracy)} | {pair.mcnemar.b}/{pair.mcnemar.c},"
            f" p={pair.mcnemar.p_value:.4f} | {_diff(pair.turns)} |"
            f" {_diff(pair.in_billed)} |"
        )
    lines.append("")
    lines.append(render_per_ability(report).rstrip("\n"))
    lines.append("")
    agreement = report.agreement
    lines.append(
        "Agreement: "
        f"{agreement.get('agree', 0)}/{agreement.get('answers', 0)}"
        f" ({_number(_float(agreement.get('rate')))})"
        f" on `{agreement.get('model', '-')}`"
        " at temperature 0; the primary verdict is the scored one."
    )
    spend = ", ".join(
        f"{key} ${_number(value, 2)}" for key, value in report.spend_usd_by_arm.items()
    )
    lines.append(f"Agent spend (estimate): {spend or '-'}.")
    if report.cost_stopped:
        lines.append(f"Cost stop tripped: {', '.join(report.cost_stopped)}.")
    for deviation in report.deviations:
        lines.append(f"- deviation: {deviation}")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: render the report from a summary and its grades."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--grades", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--vs-summary",
        default=None,
        help="second batch's summary: adds the two-reader row on shared questions",
    )
    parser.add_argument("--vs-grades", default=None)
    parser.add_argument("--arm", default="on")
    parser.add_argument(
        "--grader-cost-usd",
        type=float,
        default=None,
        help=(
            "override the header's grader cost, for a resumed pass that only"
            " made the batch's tail calls"
        ),
    )
    args = parser.parse_args(argv)
    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    grades = json.loads(Path(args.grades).read_text(encoding="utf-8"))
    report = build_report(summary, grades)
    if args.grader_cost_usd is not None:
        report = replace(report, grader_cost_usd=args.grader_cost_usd)
    cross: CrossRow | None = None
    if args.vs_summary and args.vs_grades:
        cross = cross_batch(
            summary,
            grades,
            json.loads(Path(args.vs_summary).read_text(encoding="utf-8")),
            json.loads(Path(args.vs_grades).read_text(encoding="utf-8")),
            arm=args.arm,
        )
    if args.json:
        payload = report.to_dict()
        payload["cross_batch"] = None if cross is None else cross.to_dict()
        print(json.dumps(payload, indent=2))
        return 0
    text = render(report)
    if cross is not None:
        text += (
            "\n| arm | pairs | coverage | primary | second | d accuracy"
            " (mean [CI]) | McNemar b/c, p |\n"
            "|---|---|---|---|---|---|---|\n" + render_cross(cross)
        )
    if args.out:
        Path(args.out).write_text(text)
    print(text, end="")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
