"""Tests for :mod:`eval.usefulness.report` — the B7 report tables and statistics.

Gate of segment B7 (plan §1 thresholds, §2 metrics, §7 steps 7-9, §9 row B7):
the paired ON - OFF statistics with a seeded 10 000-sample paired bootstrap,
a known interval reproduced by construction, McNemar's exact counts, the
threshold table with its not-applicable rows, the per-arm cost rows with the
grader kept separate, the memory-reached split, the cap/violation counts, the
joined batch loader and the CLI.

Every batch here is synthetic and built in ``tmp_path``: no network, no model
call, no clock, no real run directory.  Two tests reproduce an interval by
construction rather than by re-running the implementation:

* five identical +2 differences must give the closed interval [2, 2];
* the two-pair differences {0, 10} resample to means {0, 5, 10} with
  probabilities 1/4, 1/2, 1/4, so both percentile bounds are the extremes
  [0, 10] whatever the interpolation rule.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from eval.usefulness.report import (
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    C_CAVEAT,
    COMPARATOR_FILES,
    COMPARATOR_OFF,
    DEVIATIONS,
    PRICES_USD_PER_MTOK,
    REPORT_SCHEMA,
    ArmCost,
    BatchReport,
    BootstrapStat,
    CellFacts,
    GraderCost,
    Interval,
    McNemar,
    PairedStat,
    ReportError,
    _bool_or_none,
    _cost_cell,
    _float_or_none,
    _int_or_none,
    _is_number,
    _mapping,
    _number,
    _pct,
    _percentile,
    _signed,
    _stat,
    _table,
    arm_costs,
    arm_flags,
    bare_model_id,
    estimate_cost,
    load_batch,
    main,
    mcnemar_exact,
    mcnemar_for,
    memory_reach,
    paired_bootstrap,
    paired_coverage,
    paired_stats,
    price_row,
    read_run_memory,
    recall_usage,
    render_comparison_table,
    render_console,
    render_cost_comparison,
    render_cost_table,
    render_exclusion_table,
    render_flags_table,
    render_hygiene,
    render_paired_summary,
    render_paired_table,
    render_reach_table,
    render_report,
    render_threshold_table,
    smoke_caveat,
    write_artifacts,
)

TASKS_SCHEMA = "usefulness-tasks-v1"

#: Five tasks, so the batch looks like the smoke and the caveat reads n=5.
TASK_IDS = ("m-01", "m-02", "m-03", "m-04", "m-05")


# ---------------------------------------------------------------------------
# Synthetic batch builders
# ---------------------------------------------------------------------------


def _usage(
    *,
    in_uncached: int,
    cached_in: int,
    out: int,
) -> dict[str, int]:
    """Return a B5-shaped token block, cache_write folded into in_billed."""
    return {
        "in_uncached": in_uncached,
        "cached_in": cached_in,
        "cache_write": 0,
        "in_billed": in_uncached + cached_in,
        "out": out,
    }


def _metrics(
    *,
    turns: int,
    tool_calls: int,
    in_uncached: int,
    cached_in: int,
    out: int,
    wall_clock_s: float,
    isolation: str = "in-container-headless",
    briefed_ids: int = 0,
) -> dict[str, Any]:
    """Return a B5-shaped cell metrics block."""
    return {
        "turns": turns,
        "tool_calls": tool_calls,
        **_usage(in_uncached=in_uncached, cached_in=cached_in, out=out),
        "cache_reported": True,
        "wall_clock_s": wall_clock_s,
        "wall_clock_source": "last_assistant",
        "launch_wall_clock_s": wall_clock_s + 1.0,
        "final_text": "Answer: synthetic",
        "briefed_ids": briefed_ids,
        "isolation": isolation,
        "image": "eval-usefulness:000000000000",
        "stop_reasons": {"stop": 1},
    }


def _summary_cell(
    task_id: str,
    condition: str,
    *,
    run_json: Path,
    subset: str = "m",
    metrics: dict[str, Any] | None = None,
    marks: tuple[str, ...] = (),
    violations: tuple[str, ...] = (),
    store_written: bool = False,
    valid: bool = True,
    order_index: int = 0,
) -> dict[str, Any]:
    """Return one B5 summary cell."""
    return {
        "task_id": task_id,
        "subset": subset,
        "condition": condition,
        "order_index": order_index,
        "run_dir": str(run_json.parent.parent),
        "run_json": str(run_json),
        "valid": valid,
        "reused": False,
        "metrics": metrics
        or _metrics(
            turns=2,
            tool_calls=1,
            in_uncached=100,
            cached_in=20,
            out=10,
            wall_clock_s=1.0,
        ),
        "marks": list(marks),
        "violations": list(violations),
        "store": {"staged": condition != "off", "written": store_written},
        "prompt_sha256": "0" * 64,
    }


def _grade_cell(
    task_id: str,
    condition: str,
    *,
    score: float,
    abstained: bool = False,
    hallucinated: bool = False,
    id_hit: bool = False,
    subset: str = "m",
    mechanical: bool = False,
) -> dict[str, Any]:
    """Return one B6 grades cell."""
    return {
        "task_id": task_id,
        "condition": condition,
        "subset": subset,
        "candidate_chars": 0 if mechanical else 120,
        "score": score,
        "abstained": abstained,
        "hallucinated": hallucinated,
        "id_hit": id_hit,
        "id_token": "token",
        "grader": "mechanical" if mechanical else "ollama-cloud/glm-5.4",
        "mechanical": mechanical,
        "note": "no_final_answer" if mechanical else "",
    }


def _write_run_json(
    path: Path,
    *,
    briefed: tuple[str, ...] = (),
    tool_counts: dict[str, int] | None = None,
    turns: int = 2,
) -> None:
    """Write a cell's ``run.json`` with the parts the report reads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "turns": turns,
        "tool_calls": sum((tool_counts or {}).values()),
        "tool_counts": tool_counts or {},
        "briefed_ids": list(briefed),
    }
    path.write_text(json.dumps({"post_run": {"record": record}}), encoding="utf-8")


def _write_artifacts(
    tmp_path: Path,
    cells: list[dict[str, Any]],
    grades: list[dict[str, Any]],
    *,
    model: str = "ollama-cloud/glm-5.4",
    suite: str = "smoke",
    seed: int = 42813,
    subset: str = "m",
    grader: dict[str, Any] | None = None,
    agreement: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write a synthetic summary and grades pair and return their paths."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    summary_path = tmp_path / "smoke-summary.json"
    grades_path = tmp_path / "grades.json"
    summary = {
        "schema": "eval-usefulness/batch/1",
        "suite": suite,
        "model": model,
        "seed": seed,
        "subset": subset,
        "cells": cells,
        "violations": sum(len(cell["violations"]) for cell in cells),
    }
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    grades_doc: dict[str, Any] = {
        "schema": "eval-usefulness/grades/1",
        "suite": suite,
        "model": model,
        "batch_seed": seed,
        "cells": grades,
        "pairs": [],
        "deviations": [],
    }
    if grader is not None:
        grades_doc["grader"] = grader
    if agreement is not None:
        grades_doc["agreement"] = agreement
    grades_path.write_text(json.dumps(grades_doc), encoding="utf-8")
    return summary_path, grades_path


def _pair(
    tmp_path: Path,
    task_id: str,
    *,
    off: dict[str, Any],
    on: dict[str, Any],
    briefed: tuple[str, ...] = (),
    tool_counts: dict[str, int] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build the summary and grades rows of one OFF/ON pair."""
    run_json = tmp_path / "runs" / task_id / "on" / "out" / "run.json"
    _write_run_json(
        run_json,
        briefed=briefed,
        tool_counts=tool_counts,
        turns=int(on["metrics"].get("turns") or 0),
    )
    cells = [
        _summary_cell(
            task_id,
            "off",
            run_json=tmp_path / "runs" / task_id / "off" / "out" / "run.json",
            metrics=off["metrics"],
            marks=off.get("marks", ()),
            violations=off.get("violations", ()),
            store_written=off.get("store_written", False),
            valid=off.get("valid", True),
        ),
        _summary_cell(
            task_id,
            "on",
            run_json=run_json,
            metrics=on["metrics"],
            marks=on.get("marks", ()),
            violations=on.get("violations", ()),
            store_written=on.get("store_written", False),
            valid=on.get("valid", True),
            order_index=1,
        ),
    ]
    grades = [
        _grade_cell(
            task_id,
            "off",
            score=off["score"],
            abstained=off.get("abstained", False),
            hallucinated=off.get("hallucinated", False),
            id_hit=off.get("id_hit", False),
        ),
        _grade_cell(
            task_id,
            "on",
            score=on["score"],
            abstained=on.get("abstained", False),
            hallucinated=on.get("hallucinated", False),
            id_hit=on.get("id_hit", False),
        ),
    ]
    return cells, grades


def _smoke_like(tmp_path: Path) -> tuple[Path, Path]:
    """Build a five-pair batch shaped like the graded smoke (small numbers)."""
    cells: list[dict[str, Any]] = []
    grades: list[dict[str, Any]] = []
    plan = (
        (16, 7, 1000, 400, 200, 100, 10.0, 5.0, 0.0, 1.0),
        (10, 8, 900, 800, 190, 90, 8.0, 4.0, 0.0, 1.0),
        (21, 7, 1200, 500, 210, 95, 12.0, 6.0, 0.0, 1.0),
        (21, 4, 1500, 300, 220, 80, 14.0, 3.0, 0.0, 0.0),
        (4, 6, 100, 200, 30, 20, 2.0, 2.5, 0.0, 1.0),
    )
    for index, task_id in enumerate(TASK_IDS):
        (
            off_turns,
            on_turns,
            off_in,
            on_in,
            off_out,
            on_out,
            off_wall,
            on_wall,
            off_score,
            on_score,
        ) = plan[index]
        pair_cells, pair_grades = _pair(
            tmp_path,
            task_id,
            off={
                "metrics": _metrics(
                    turns=off_turns,
                    tool_calls=off_turns * 2,
                    in_uncached=off_in // 2,
                    cached_in=off_in - off_in // 2,
                    out=off_out,
                    wall_clock_s=off_wall,
                    briefed_ids=0,
                ),
                "score": off_score,
                "abstained": True,
                "id_hit": index == 0,
            },
            on={
                "metrics": _metrics(
                    turns=on_turns,
                    tool_calls=on_turns * 2,
                    in_uncached=on_in // 2,
                    cached_in=on_in - on_in // 2,
                    out=on_out,
                    wall_clock_s=on_wall,
                    briefed_ids=2,
                ),
                "score": on_score,
                "hallucinated": index == 3,
                "id_hit": True,
            },
            briefed=(f"gold-{index}", "other-memory"),
            tool_counts={"bash": 3},
        )
        cells.extend(pair_cells)
        grades.extend(pair_grades)
    return _write_artifacts(
        tmp_path,
        cells,
        grades,
        grader={
            "model": "ollama-cloud/glm-5.4",
            "cost_usd_estimate": 0.0165,
            "usage": {
                "calls": 8,
                "prompt_tokens": 6_479,
                "completion_tokens": 1_678,
                "cached_tokens": 6_208,
            },
        },
        agreement={
            "model": "ollama-cloud/gemma4:31b",
            "cost_usd_estimate": 0.0003,
            "usage": {
                "calls": 2,
                "prompt_tokens": 1_743,
                "completion_tokens": 38,
                "cached_tokens": 1_728,
            },
        },
    )


def _write_tasks(tmp_path: Path, *, subset: str = "m") -> Path:
    """Write a synthetic audited corpus with a source memory id per task."""
    path = tmp_path / "tasks.json"
    records = [
        {
            "task_id": task_id,
            "subset": subset,
            "question": f"question {task_id}",
            "gold_answer": f"gold {task_id}",
            "id_token": "token",
            "source_memory_id": f"gold-{index}",
            "recall_rank": 1,
            "generator_model": "ollama-cloud/glm-5.4",
            "provenance": {"project": "mem-core", "stratum": "seeded"},
            "audit": {"by": None, "at": None, "verdict": None},
        }
        for index, task_id in enumerate(TASK_IDS)
    ]
    path.write_text(
        json.dumps(
            {
                "schema": TASKS_SCHEMA,
                "prompt_template": "Question: {question}\n",
                "tasks": records,
            }
        ),
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# Prices
# ---------------------------------------------------------------------------


def test_price_rows_are_the_section_2_snapshot() -> None:
    assert set(PRICES_USD_PER_MTOK) == {
        "glm-5.4",
        "glm-5.3-flash",
        "gemma4:31b",
        "deepseek-v4.1-flash",
        "gpt-oss:120b",
        "kimi-k2.6",
    }
    row = PRICES_USD_PER_MTOK["deepseek-v4.1-flash"]
    assert (row.input, row.cache_read, row.output) == (0.15, 0.003, 0.60)


def test_bare_model_id_strips_only_the_provider_prefix() -> None:
    assert bare_model_id("ollama-cloud/glm-5.4") == "glm-5.4"
    assert bare_model_id("Lemonade/Qwen4-35B") == "Qwen4-35B"
    assert bare_model_id("gemma4:31b") == "gemma4:31b"
    assert bare_model_id("  ollama-cloud/x  ") == "x"


def test_price_row_and_estimate_cost_price_every_bucket() -> None:
    assert price_row("ollama-cloud/glm-5.4") is PRICES_USD_PER_MTOK["glm-5.4"]
    assert price_row("ollama-cloud/nope") is None
    cost = estimate_cost(
        "ollama-cloud/glm-5.4", in_uncached=1_000_000, cached_in=1_000_000, out=0
    )
    assert cost == pytest.approx(1.40 + 0.26)
    assert (
        estimate_cost("ollama-cloud/nope", in_uncached=10, cached_in=10, out=10) is None
    )


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------


def test_percentile_interpolates_between_neighbours() -> None:
    values = [0.0, 10.0]
    assert _percentile(values, 0.0) == 0.0
    assert _percentile(values, 1.0) == 10.0
    assert _percentile(values, 0.25) == 2.5
    assert _percentile([5.0], 0.5) == 5.0
    with pytest.raises(ValueError):
        _percentile([], 0.5)


def test_bootstrap_of_identical_differences_is_the_closed_interval() -> None:
    stat = paired_bootstrap([2.0, 2.0, 2.0, 2.0, 2.0])
    assert stat.pairs == 5
    assert stat.mean == 2.0
    assert stat.median == 2.0
    assert (stat.mean_ci.low, stat.mean_ci.high) == (2.0, 2.0)
    assert (stat.median_ci.low, stat.median_ci.high) == (2.0, 2.0)
    assert stat.p_le_zero == 0.0
    assert stat.to_dict()["mean_ci"] == {"low": 2.0, "high": 2.0}


def test_bootstrap_of_two_extreme_pairs_is_known_by_construction() -> None:
    # Resampling {0, 10} gives means {0, 5, 10} with probabilities 1/4, 1/2,
    # 1/4: neither 2.5 % nor 97.5 % can fall inside the mass, so the bounds
    # are the extremes under any percentile convention.
    stat = paired_bootstrap([0.0, 10.0], samples=1000, seed=7)
    assert stat.median_ci.low == 0.0
    assert stat.median_ci.high == 10.0
    assert stat.mean_ci.low == 0.0
    assert stat.mean_ci.high == 10.0
    assert stat.mean == 5.0
    assert stat.median == 5.0


def test_bootstrap_is_seeded_and_reproducible() -> None:
    values = [-3.0, -1.0, 0.5, 4.0, 9.0]
    first = paired_bootstrap(values, samples=500, seed=BOOTSTRAP_SEED)
    second = paired_bootstrap(values, samples=500, seed=BOOTSTRAP_SEED)
    other = paired_bootstrap(values, samples=500, seed=BOOTSTRAP_SEED + 1)
    assert first == second
    assert first.mean_ci != other.mean_ci
    assert first.mean_ci.low <= first.mean <= first.mean_ci.high
    assert first.median_ci.low <= first.median <= first.median_ci.high


def test_bootstrap_reports_the_share_of_resamples_at_or_below_zero() -> None:
    assert paired_bootstrap([-2.0, -2.0], samples=100).p_le_zero == 1.0
    assert paired_bootstrap([1.0, 1.0], samples=100).p_le_zero == 0.0


def test_bootstrap_refuses_an_empty_or_invalid_request() -> None:
    with pytest.raises(ReportError):
        paired_bootstrap([])
    with pytest.raises(ReportError):
        paired_bootstrap([1.0], samples=0)
    with pytest.raises(ReportError):
        paired_bootstrap([1.0], confidence=1.0)
    with pytest.raises(ReportError):
        paired_bootstrap([1.0], confidence=0.0)


def test_default_sample_count_is_the_phase_0_convention() -> None:
    assert BOOTSTRAP_SAMPLES == 10_000
    assert BOOTSTRAP_SEED == 42


# ---------------------------------------------------------------------------
# McNemar
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("b", "c", "expected"),
    [
        (4, 0, 0.125),
        (0, 4, 0.125),
        (3, 1, 0.625),
        (1, 3, 0.625),
        (5, 0, 0.0625),
        (2, 2, 1.0),
        (10, 0, 2 / 1024),
    ],
)
def test_mcnemar_exact_matches_the_binomial_tail(
    b: int, c: int, expected: float
) -> None:
    result = mcnemar_exact(b, c)
    assert result.p_value == pytest.approx(expected)
    assert result.discordant == b + c
    assert result.to_dict()["b_off_fail_on_pass"] == b


def test_mcnemar_without_discordant_pairs_is_defined() -> None:
    result = mcnemar_exact(0, 0)
    assert result.p_value == 1.0
    assert result.discordant == 0
    with pytest.raises(ReportError):
        mcnemar_exact(-1, 0)


def test_mcnemar_counts_use_the_binary_pass_score() -> None:
    cells = _cells_from(
        [
            ("m-01", 0.0, 1.0),
            ("m-02", 1.0, 0.0),
            ("m-03", 0.5, 0.5),
            ("m-04", 0.5, 1.0),
        ]
    )
    result = mcnemar_for(cells)
    assert (result.b, result.c) == (2, 1)
    assert result.pass_score == 1.0
    partial = mcnemar_for(cells, pass_score=0.5)
    assert (partial.b, partial.c) == (1, 1)


def _cells_from(
    plan: list[tuple[str, float, float]],
) -> tuple[CellFacts, ...]:
    """Build paired cells from ``(task, off score, on score)`` triples."""
    cells: list[CellFacts] = []
    for task_id, off_score, on_score in plan:
        for condition, score in (("off", off_score), ("on", on_score)):
            cells.append(
                CellFacts(
                    task_id=task_id,
                    subset="m",
                    condition=condition,
                    order_index=0 if condition == "off" else 1,
                    valid=True,
                    isolation="in-container-headless",
                    turns=None,
                    tool_calls=None,
                    in_uncached=None,
                    cached_in=None,
                    in_billed=None,
                    out=None,
                    wall_clock_s=None,
                    cached_in_fraction=None,
                    score=score,
                    abstained=False,
                    hallucinated=False,
                    id_hit=False,
                    briefed_count=0,
                    recall_calls=0,
                    gold_delivered=None,
                    marks=(),
                    violations=(),
                    store_written=False,
                    memory_recorded=False,
                )
            )
    return tuple(cells)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def test_the_paired_coverage_counts_only_tasks_both_arms_keep() -> None:
    """OFF clean only on task 1, ON clean only on task 2: paired coverage 0/2.

    The per-arm numbers each read 1/2 — one arm alone covers a task the other
    does not — while the set a paired delta can rest on is empty.  The key is
    ``(model, task)`` and it is formed before the exclusion runs, so a cell of
    another model never pairs in and a task whose only cell carries a hard code
    still counts as scheduled.
    """
    cells = (
        _one("t1", "off", violations=()),
        _one("t1", "on", violations=("credential_in_output",)),
        _one("t2", "off", violations=("store_access",)),
        _one("t2", "on", violations=()),
    )
    coverage = paired_coverage(cells)
    assert coverage.base_unflagged == 1
    assert coverage.arm_unflagged == 1
    assert coverage.both == 0 and coverage.scheduled == 2
    assert coverage.render == "0/2"
    assert coverage.to_dict()["ratio"] == "0/2"
    # no delta exists at all when no task is kept by both arms
    assert paired_stats(cells, samples=200, seed=1) == ()
    # with a third task both arms keep, the delta carries the column
    pairable = (*cells, _one("t3", "off"), _one("t3", "on"))
    stats = paired_stats(pairable, samples=200, seed=1)
    assert stats and all(stat.coverage is not None for stat in stats)
    assert stats[0].coverage is not None and stats[0].coverage.render == "1/3"
    assert stats[0].to_dict()["paired_coverage"]["both"] == 1
    # as-scored keeps both arms, so the same tasks do pair there
    loose = paired_coverage(cells, hard_exclusion=False)
    assert loose.both == 2 and loose.scheduled == 2
    # matching on the model: another reader's cell of the same task never pairs
    mixed = (
        _one("t1", "off", violations=(), model="glm-5.4"),
        _one("t1", "on", violations=(), model="gemma4:31b"),
    )
    cross = paired_coverage(mixed)
    assert cross.scheduled == 2 and cross.both == 0


def _one(
    task_id: str,
    condition: str,
    *,
    violations: tuple[str, ...] = (),
    model: str = "glm-5.4",
) -> CellFacts:
    """Return one cell with the given violations and model."""
    return CellFacts(
        task_id=task_id,
        subset="m",
        condition=condition,
        order_index=0,
        valid=True,
        isolation="in-container-headless",
        turns=None,
        tool_calls=None,
        in_uncached=None,
        cached_in=None,
        in_billed=None,
        out=None,
        wall_clock_s=None,
        cached_in_fraction=None,
        score=1.0 if condition == "on" else 0.0,
        abstained=False,
        hallucinated=False,
        id_hit=False,
        briefed_count=0,
        recall_calls=0,
        gold_delivered=None,
        marks=(),
        violations=violations,
        store_written=False,
        memory_recorded=False,
        model=model,
    )


def test_typed_field_helpers_accept_or_refuse_the_right_shapes() -> None:
    assert _int_or_none(7) == 7
    assert _int_or_none(7.9) == 7
    assert _int_or_none("12") == 12
    assert _int_or_none(True) == 1
    assert _int_or_none("x") is None
    assert _int_or_none(None) is None
    assert _float_or_none(7) == 7.0
    assert _float_or_none("1.5") == 1.5
    assert _float_or_none(False) == 0.0
    assert _float_or_none("x") is None
    assert _float_or_none(object()) is None
    assert _bool_or_none(True) is True
    assert _bool_or_none("yes") is None
    assert _mapping({"a": 1}) == {"a": 1}
    assert _mapping([1, 2]) == {}


def test_render_helpers_format_numbers_and_gaps() -> None:
    assert _number(None) == "-"
    assert _number(1234.5) == "1,234"
    assert _number(1234.56, 1) == "1,234.6"
    assert _signed(None) == "-"
    assert _signed(1.5) == "+1.50"
    assert _pct(None) == "-"
    assert _pct(0.725) == "72%"
    assert _cost_cell(None) == "unpriced"
    assert _cost_cell(0.0094) == "$0.0094"
    assert _is_number("1,234") is True
    assert _is_number("-12") is True
    assert _is_number("10->20") is False


def test_table_aligns_numbers_right_and_labels_left() -> None:
    rendered = _table(["metric", "value"], [["turns", "12"], ["score", "+0.50"]])
    lines = rendered.splitlines()
    assert lines[0].startswith("metric")
    assert lines[1] == "-" * len(lines[0])
    assert lines[2].rstrip().endswith("12")
    assert lines[3].rstrip().endswith("+0.50")
    assert _table(["a"], []).startswith("a")


# ---------------------------------------------------------------------------
# run.json memory delivery
# ---------------------------------------------------------------------------


def test_read_run_memory_counts_briefed_ids_and_recall_tools(tmp_path: Path) -> None:
    run = tmp_path / "run.json"
    _write_run_json(
        run,
        briefed=("a", "b"),
        tool_counts={
            "bash": 3,
            "loci_recall": 2,
            "mcp__loci__loci_fetch": 1,
            "mcp__loci__loci_status": 4,
        },
    )
    memory = read_run_memory(run)
    assert memory.recorded is True
    assert memory.briefed_ids == ("a", "b")
    assert memory.recall_calls == 3
    assert memory.to_dict() == {
        "recorded": True,
        "briefed_count": 2,
        "recall_calls": 3,
    }


@pytest.mark.parametrize(
    "payload",
    [
        None,
        "not json",
        json.dumps({"post_run": None}),
        json.dumps({"post_run": {"record": {}}}),
    ],
)
def test_read_run_memory_reports_unrecorded_cells(
    tmp_path: Path, payload: str | None
) -> None:
    run = tmp_path / "run.json"
    if payload is not None:
        run.write_text(payload, encoding="utf-8")
    memory = read_run_memory(run)
    assert memory.recorded is False
    assert memory.briefed_ids == ()
    assert memory.recall_calls == 0


def test_read_run_memory_accepts_a_record_without_delivery_fields(
    tmp_path: Path,
) -> None:
    run = tmp_path / "run.json"
    run.write_text(json.dumps({"post_run": {"record": {"turns": 1}}}), encoding="utf-8")
    memory = read_run_memory(run)
    assert memory.recorded is True
    assert memory.briefed_ids == ()
    assert memory.recall_calls == 0


# ---------------------------------------------------------------------------
# The joined batch
# ---------------------------------------------------------------------------


def test_load_batch_joins_the_two_artifacts(tmp_path: Path) -> None:
    summary, grades = _smoke_like(tmp_path)
    report = load_batch(summary, grades)
    assert report.suite == "smoke"
    assert report.model == "ollama-cloud/glm-5.4"
    assert report.seed == 42813
    assert report.subset == "m"
    assert len(report.cells) == 10
    assert report.pairs == 5
    assert report.unpaired == 0
    assert report.samples == BOOTSTRAP_SAMPLES
    assert report.bootstrap_seed == BOOTSTRAP_SEED
    accuracy = _stat(report.stats, "score")
    assert accuracy is not None
    assert accuracy.off_mean == 0.0
    assert accuracy.on_mean == pytest.approx(0.8)
    assert accuracy.bootstrap.mean == pytest.approx(0.8)
    on_cell = next(
        cell
        for cell in report.cells
        if cell.task_id == "m-01" and cell.condition == "on"
    )
    assert on_cell.briefed_count == 2
    assert on_cell.memory_recorded is True
    assert on_cell.score == 1.0
    assert on_cell.cached_in is not None
    assert on_cell.in_billed is not None
    assert on_cell.cached_in_fraction == pytest.approx(
        on_cell.cached_in / on_cell.in_billed
    )
    assert report.recall["on_cells"] == 5
    assert report.recall["cells_briefed"] == 5


def test_load_batch_reads_the_gold_id_when_the_corpus_is_available(
    tmp_path: Path,
) -> None:
    summary, grades = _smoke_like(tmp_path)
    tasks = _write_tasks(tmp_path)
    report = load_batch(summary, grades, tasks_path=tasks)
    assert report.recall["gold_checkable"] == 5
    assert report.recall["gold_delivered"] == 5
    assert all(
        cell.gold_delivered is True for cell in report.cells if cell.condition == "on"
    )
    reach = {row.group: row for row in report.reach}
    assert reach["briefed"].cells == 5
    assert reach["briefed"].passed == 4
    assert reach["briefed"].mean_score == pytest.approx(0.8)


def test_load_batch_falls_back_when_run_records_are_absent(tmp_path: Path) -> None:
    summary, grades = _smoke_like(tmp_path)
    # Remove every run.json the summary points at.
    for path in tmp_path.glob("runs/*/*/out/run.json"):
        path.unlink()
    report = load_batch(summary, grades)
    on_cell = next(
        cell
        for cell in report.cells
        if cell.task_id == "m-01" and cell.condition == "on"
    )
    assert on_cell.memory_recorded is False
    assert on_cell.briefed_count == 2  # the summary's count survives
    assert on_cell.recall_calls == 0
    assert any("run record unreadable" in note for note in report.notes)
    reach = {row.group: row for row in report.reach}
    assert reach["unrecorded"].cells == 5


def test_load_batch_can_skip_run_records(tmp_path: Path) -> None:
    summary, grades = _smoke_like(tmp_path)
    report = load_batch(summary, grades, read_runs=False)
    assert all(not cell.memory_recorded for cell in report.cells)
    assert report.notes == ()


def test_load_batch_counts_marks_violations_and_isolation(tmp_path: Path) -> None:
    cells = [
        _summary_cell(
            "m-01",
            "off",
            run_json=tmp_path / "a" / "run.json",
            marks=("capped", "exit_137"),
            violations=("path_outside_sandbox", "store_access"),
            store_written=True,
            valid=False,
        ),
        _summary_cell(
            "m-01",
            "on",
            run_json=tmp_path / "b" / "run.json",
            marks=("timeout",),
            violations=("path_outside_sandbox",),
            valid=False,
        ),
    ]
    summary, grades = _write_artifacts(
        tmp_path,
        cells,
        [
            _grade_cell("m-01", "off", score=0.0),
            _grade_cell("m-01", "on", score=1.0),
        ],
        subset="m",
    )
    report = load_batch(summary, grades)
    assert report.capped == 2  # one capped, one timed out (the cap counter)
    assert report.timeouts == 1
    assert report.crashed == 1
    assert report.violations == 3
    assert report.violation_codes == (
        ("path_outside_sandbox", 2),
        ("store_access", 1),
    )
    assert report.isolation_labels == (("in-container-headless", 2),)
    assert sum(1 for cell in report.cells if not cell.valid) == 2


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        ("summary_schema", "unknown batch schema"),
        ("grades_schema", "unknown grades schema"),
        ("foreign_batch", "another batch"),
        ("missing_grade", "has no grade"),
        ("orphan_grade", "never ran"),
    ],
)
def test_load_batch_refuses_inconsistent_artifacts(
    tmp_path: Path, mutate: str, message: str
) -> None:
    cells, grades = _pair(
        tmp_path,
        "m-01",
        off={
            "metrics": _metrics(
                turns=4,
                tool_calls=2,
                in_uncached=1,
                cached_in=0,
                out=1,
                wall_clock_s=1.0,
            ),
            "score": 0.0,
        },
        on={
            "metrics": _metrics(
                turns=2,
                tool_calls=1,
                in_uncached=1,
                cached_in=0,
                out=1,
                wall_clock_s=1.0,
            ),
            "score": 1.0,
        },
    )
    summary_path, grades_path = _write_artifacts(tmp_path, cells, grades)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    grades_doc = json.loads(grades_path.read_text(encoding="utf-8"))
    if mutate == "summary_schema":
        summary["schema"] = "other/1"
    elif mutate == "grades_schema":
        grades_doc["schema"] = "other/1"
    elif mutate == "foreign_batch":
        grades_doc["suite"] = "pilot"
    elif mutate == "missing_grade":
        grades_doc["cells"] = grades_doc["cells"][:1]
    elif mutate == "orphan_grade":
        grades_doc["cells"].append(_grade_cell("m-99", "on", score=1.0))
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    grades_path.write_text(json.dumps(grades_doc), encoding="utf-8")
    with pytest.raises(ReportError, match=message):
        load_batch(summary_path, grades_path)


@pytest.mark.parametrize(
    ("cells", "grades_cells", "message"),
    [
        ([], [], "carries no cells"),
        (
            [
                _summary_cell(
                    "m-01",
                    "off",
                    run_json=Path("/tmp/never/run.json"),
                )
            ],
            [],
            "grades file carries no cells",
        ),
        (
            [
                _summary_cell(
                    "m-01",
                    "off",
                    run_json=Path("/tmp/never/run.json"),
                )
            ],
            [{"condition": "off", "score": 0.0}],
            "no task or condition",
        ),
        (
            [
                _summary_cell(
                    "m-01",
                    "off",
                    run_json=Path("/tmp/never/run.json"),
                )
            ],
            [
                _grade_cell("m-01", "off", score=0.0),
                _grade_cell("m-01", "off", score=1.0),
            ],
            "repeats the cell",
        ),
    ],
)
def test_load_batch_refuses_a_degenerate_grades_file(
    tmp_path: Path,
    cells: list[dict[str, Any]],
    grades_cells: list[dict[str, Any]],
    message: str,
) -> None:
    summary, grades = _write_artifacts(tmp_path, cells, grades_cells)
    with pytest.raises(ReportError, match=message):
        load_batch(summary, grades)


def test_load_batch_refuses_a_duplicate_summary_cell(tmp_path: Path) -> None:
    cells, grades = _pair(
        tmp_path,
        "m-01",
        off={
            "metrics": _metrics(
                turns=4,
                tool_calls=2,
                in_uncached=1,
                cached_in=0,
                out=1,
                wall_clock_s=1.0,
            ),
            "score": 0.0,
        },
        on={
            "metrics": _metrics(
                turns=2,
                tool_calls=1,
                in_uncached=1,
                cached_in=0,
                out=1,
                wall_clock_s=1.0,
            ),
            "score": 1.0,
        },
    )
    summary_path, grades_path = _write_artifacts(tmp_path, [*cells, cells[0]], grades)
    with pytest.raises(ReportError, match="repeats the cell"):
        load_batch(summary_path, grades_path)


def test_load_batch_reports_an_unpaired_task_and_missing_metrics(
    tmp_path: Path,
) -> None:
    run_json = tmp_path / "on" / "run.json"
    _write_run_json(run_json, briefed=("gold-0",), tool_counts={"loci_recall": 1})
    cells = [
        _summary_cell(
            "m-01",
            "on",
            run_json=run_json,
            metrics={
                "turns": None,
                "tool_calls": None,
                "in_billed": None,
                "cached_in": None,
                "out": None,
                "wall_clock_s": None,
                "isolation": "in-container-headless",
                "briefed_ids": 1,
            },
        )
    ]
    summary, grades = _write_artifacts(
        tmp_path, cells, [_grade_cell("m-01", "on", score=1.0)]
    )
    report = load_batch(summary, grades)
    assert report.pairs == 0
    assert report.unpaired == 1
    assert report.stats == ()
    assert report.mcnemar.discordant == 0
    assert report.thresholds[0].verdict == "not applicable"
    rendered = render_paired_table(report)
    assert "unpaired" in rendered


def test_load_batch_reports_unreadable_artifacts(tmp_path: Path) -> None:
    missing = tmp_path / "nope.json"
    with pytest.raises(ReportError, match="cannot read"):
        load_batch(missing, missing)
    bad = tmp_path / "bad.json"
    bad.write_text("not json", encoding="utf-8")
    with pytest.raises(ReportError, match="is not JSON"):
        load_batch(bad, bad)
    array = tmp_path / "array.json"
    array.write_text("[]", encoding="utf-8")
    with pytest.raises(ReportError, match="JSON object"):
        load_batch(array, array)


# ---------------------------------------------------------------------------
# Statistics and tables
# ---------------------------------------------------------------------------


def test_paired_stats_cover_the_section_7_metrics(tmp_path: Path) -> None:
    summary, grades = _smoke_like(tmp_path)
    report = load_batch(summary, grades)
    assert [stat.metric for stat in report.stats] == [
        "score",
        "turns",
        "tool_calls",
        "in_billed",
        "cached_in_fraction",
        "out",
        "wall_clock_s",
    ]
    turns = _stat(report.stats, "turns")
    assert turns is not None
    assert turns.off_median == 16
    assert turns.on_median == 7
    assert turns.bootstrap.mean == pytest.approx(
        sum(
            on - off
            for off, on in zip((16, 10, 21, 21, 4), (7, 8, 7, 4, 6), strict=True)
        )
        / 5
    )
    assert turns.to_dict()["metric"] == "turns"


def test_paired_stats_skip_a_metric_with_no_complete_pair() -> None:
    cells = _cells_from([("m-01", 0.0, 1.0)])
    stats = paired_stats(cells)
    assert [stat.metric for stat in stats] == ["score"]


def test_arm_costs_sum_tokens_and_price_them(tmp_path: Path) -> None:
    summary, grades = _smoke_like(tmp_path)
    report = load_batch(summary, grades)
    rows = {row.arm: row for row in report.costs}
    assert rows["off"].cells == 5
    assert rows["off"].in_billed == 1000 + 900 + 1200 + 1500 + 100
    assert rows["off"].out == 200 + 190 + 210 + 220 + 30
    assert rows["off"].cost_usd == pytest.approx(
        (
            rows["off"].in_uncached * 1.40
            + rows["off"].cached_in * 0.26
            + rows["off"].out * 4.40
        )
        / 1_000_000
    )
    assert rows["off"].cache_read_fraction == pytest.approx(
        rows["off"].cached_in / rows["off"].in_billed
    )


def test_arm_costs_report_an_unpriced_model_instead_of_zero(tmp_path: Path) -> None:
    summary, grades = _smoke_like(tmp_path)
    report = load_batch(summary, grades)
    unpriced = arm_costs(report.cells, "ollama-cloud/unknown-9")
    assert all(row.cost_usd is None for row in unpriced)
    table = _table(["cost"], [[_cost_cell(row.cost_usd)] for row in unpriced])
    assert "unpriced" in table
    assert "unpriced" in render_cost_table(replace(report, costs=unpriced))
    assert (
        ArmCost(
            model="x",
            arm="off",
            cells=1,
            in_uncached=0,
            cached_in=0,
            in_billed=0,
            out=0,
            cache_read_fraction=0.0,
            cost_usd=None,
        ).to_dict()["cost_usd"]
        is None
    )


def test_grader_costs_stay_out_of_the_arm_rows(tmp_path: Path) -> None:
    summary, grades = _smoke_like(tmp_path)
    report = load_batch(summary, grades)
    grader = report.grader_costs[0]
    assert grader.role == "grader"
    assert grader.calls == 8
    assert grader.recorded_usd == pytest.approx(0.0165)
    assert grader.cost_usd == pytest.approx(
        ((6_479 - 6_208) * 1.40 + 6_208 * 0.26 + 1_678 * 4.40) / 1_000_000
    )
    assert report.grader_costs[1].role == "agreement"
    assert all(row.model != "ollama-cloud/gemma4:31b" for row in report.costs)


def test_grader_costs_are_absent_without_a_grader_section(tmp_path: Path) -> None:
    cells, grades = _pair(
        tmp_path,
        "m-01",
        off={
            "metrics": _metrics(
                turns=4,
                tool_calls=2,
                in_uncached=1,
                cached_in=0,
                out=1,
                wall_clock_s=1.0,
            ),
            "score": 0.0,
        },
        on={
            "metrics": _metrics(
                turns=2,
                tool_calls=1,
                in_uncached=1,
                cached_in=0,
                out=1,
                wall_clock_s=1.0,
            ),
            "score": 1.0,
        },
    )
    summary, grades_path = _write_artifacts(tmp_path, cells, grades)
    report = load_batch(summary, grades_path)
    assert report.grader_costs == ()
    assert (
        GraderCost(
            role="grader",
            model="m",
            calls=0,
            prompt_tokens=0,
            cached_tokens=0,
            completion_tokens=0,
            cost_usd=None,
            recorded_usd=None,
        ).to_dict()["cost_usd"]
        is None
    )


def test_arm_flags_and_rates(tmp_path: Path) -> None:
    summary, grades = _smoke_like(tmp_path)
    report = load_batch(summary, grades)
    assert arm_flags(report.cells) == report.flags
    flags = {row.arm: row for row in report.flags}
    assert flags["off"].abstained == 5
    assert flags["off"].abstained_rate == 1.0
    assert flags["off"].id_hits == 1
    assert flags["on"].hallucinated == 1
    assert flags["on"].hallucinated_rate == pytest.approx(0.2)
    assert flags["on"].id_hits == 5
    assert flags["on"].to_dict()["abstained"] == 0


def test_memory_reach_splits_briefed_recalled_never_and_off() -> None:
    cells = _cells_from([("m-01", 0.0, 1.0), ("m-02", 0.0, 0.0)])
    base_on = next(
        cell for cell in cells if cell.task_id == "m-01" and cell.condition == "on"
    )
    briefed = replace(
        base_on,
        briefed_count=2,
        recall_calls=0,
        memory_recorded=True,
        score=1.0,
    )
    recalled = replace(
        base_on,
        task_id="m-02",
        briefed_count=0,
        recall_calls=1,
        memory_recorded=True,
        score=0.0,
    )
    never = replace(recalled, task_id="m-03", recall_calls=0)
    rows = memory_reach((briefed, recalled, never, *cells))
    groups = {row.group: row for row in rows}
    assert groups["briefed"].passed == 1
    assert groups["recalled only"].cells == 1
    assert groups["never reached"].cells == 1
    assert groups["off (no memory by design)"].cells == 2
    usage = recall_usage((briefed, recalled, never, *cells))
    assert usage["recall_calls"] == 1
    assert usage["cells_with_recall"] == 1
    assert usage["cells_briefed"] == 1
    assert usage["gold_delivered"] == 0
    assert usage["gold_checkable"] == 0


# ---------------------------------------------------------------------------
# Threshold table
# ---------------------------------------------------------------------------


def _thresholds(tmp_path: Path) -> dict[str, str]:
    summary, grades = _smoke_like(tmp_path)
    report = load_batch(summary, grades)
    return {row.name: row.verdict for row in report.thresholds}


def test_threshold_table_passes_the_smoke_rows_it_can_measure(
    tmp_path: Path,
) -> None:
    verdicts = _thresholds(tmp_path)
    assert verdicts["M accuracy ON - OFF"] == "pass"
    assert verdicts["M turns to final"] == "pass"
    assert verdicts["M billed input tokens"] == "pass"
    assert verdicts["Any store integrity"] == "pass"
    assert verdicts["Any isolation"] == "pass"
    for name in (
        "M accuracy ON - FILES",
        "M turns, tokens against FILES",
        "C accuracy ON - OFF",
        "C turns, tokens",
        "F frozen families ON - FILES",
        "H handoff transfer",
    ):
        assert verdicts[name] == "not applicable"


def _judge_batch(
    tmp_path: Path,
    *,
    off_score: float,
    on_score: float,
    off_turns: int,
    on_turns: int,
    off_in: int,
    on_in: int,
    store_written: bool = False,
    violations: tuple[str, ...] = (),
) -> BatchReport:
    """Build a one-pair batch with the thresholds under test."""
    cells, grades = _pair(
        tmp_path,
        "m-01",
        off={
            "metrics": _metrics(
                turns=off_turns,
                tool_calls=1,
                in_uncached=off_in,
                cached_in=0,
                out=10,
                wall_clock_s=1.0,
            ),
            "score": off_score,
            "violations": violations,
            "store_written": store_written,
        },
        on={
            "metrics": _metrics(
                turns=on_turns,
                tool_calls=1,
                in_uncached=on_in,
                cached_in=0,
                out=10,
                wall_clock_s=1.0,
            ),
            "score": on_score,
        },
    )
    summary, grades_path = _write_artifacts(tmp_path, cells, grades)
    return load_batch(summary, grades_path)


def test_threshold_table_fails_every_regressed_row(tmp_path: Path) -> None:
    report = _judge_batch(
        tmp_path,
        off_score=0.0,
        on_score=0.0,
        off_turns=2,
        on_turns=5,
        off_in=100,
        on_in=500,
        store_written=True,
        violations=("path_outside_sandbox",),
    )
    verdicts = {row.name: row.verdict for row in report.thresholds}
    assert verdicts["M accuracy ON - OFF"] == "fail"
    assert verdicts["M turns to final"] == "fail"
    assert verdicts["M billed input tokens"] == "fail"
    assert verdicts["Any store integrity"] == "fail"
    assert verdicts["Any isolation"] == "fail"


def test_turns_row_passes_either_by_median_margin_or_by_twenty_five_percent(
    tmp_path: Path,
) -> None:
    margin = _judge_batch(
        tmp_path / "a",
        off_score=0.0,
        on_score=0.0,
        off_turns=5,
        on_turns=4,
        off_in=100,
        on_in=100,
    )
    fraction = _judge_batch(
        tmp_path / "b",
        off_score=0.0,
        on_score=0.0,
        off_turns=8,
        on_turns=6,
        off_in=100,
        on_in=100,
    )
    assert {row.name: row.verdict for row in margin.thresholds}[
        "M turns to final"
    ] == "pass"
    assert {row.name: row.verdict for row in fraction.thresholds}[
        "M turns to final"
    ] == "pass"
    measured = {row.name: row.measured for row in fraction.thresholds}[
        "M turns to final"
    ]
    assert "reduction 25.0%" in measured


def test_accuracy_row_requires_the_interval_to_exclude_zero(tmp_path: Path) -> None:
    # One pair with a +1 delta cannot produce a lower bound above zero unless
    # every resample is positive, which it is; two pairs 0/1 and 1/0 cannot.
    one_sided = _judge_batch(
        tmp_path / "a",
        off_score=0.0,
        on_score=1.0,
        off_turns=2,
        on_turns=2,
        off_in=100,
        on_in=100,
    )
    assert {row.name: row.verdict for row in one_sided.thresholds}[
        "M accuracy ON - OFF"
    ] == "pass"
    mixed = _pair(
        tmp_path / "b",
        "m-01",
        off={
            "metrics": _metrics(
                turns=2,
                tool_calls=1,
                in_uncached=1,
                cached_in=0,
                out=1,
                wall_clock_s=1.0,
            ),
            "score": 0.0,
        },
        on={
            "metrics": _metrics(
                turns=2,
                tool_calls=1,
                in_uncached=1,
                cached_in=0,
                out=1,
                wall_clock_s=1.0,
            ),
            "score": 1.0,
        },
    )
    mixed_second = _pair(
        tmp_path / "b",
        "m-02",
        off={
            "metrics": _metrics(
                turns=2,
                tool_calls=1,
                in_uncached=1,
                cached_in=0,
                out=1,
                wall_clock_s=1.0,
            ),
            "score": 1.0,
        },
        on={
            "metrics": _metrics(
                turns=2,
                tool_calls=1,
                in_uncached=1,
                cached_in=0,
                out=1,
                wall_clock_s=1.0,
            ),
            "score": 0.0,
        },
    )
    summary, grades = _write_artifacts(
        tmp_path / "b",
        [*mixed[0], *mixed_second[0]],
        [*mixed[1], *mixed_second[1]],
    )
    report = load_batch(summary, grades)
    verdicts = {row.name: row.verdict for row in report.thresholds}
    assert verdicts["M accuracy ON - OFF"] == "fail"


# ---------------------------------------------------------------------------
# Rendering, artifacts and the CLI
# ---------------------------------------------------------------------------


def test_rendered_report_carries_every_section_and_the_caveat(
    tmp_path: Path,
) -> None:
    summary, grades = _smoke_like(tmp_path)
    report = load_batch(summary, grades)
    markdown = render_report(report)
    assert "this is a smoke, not a verdict" in markdown
    assert "n=5 pairs" in markdown
    for heading in (
        "## Paired differences (ON - OFF), per task",
        "## Paired summary",
        "## McNemar",
        "## Threshold table",
        "## Cost (per model and arm; grader and agreement separate)",
        "## Verdict flags per arm",
        "## Recall usage and memory-reached split",
        "## Caps, timeouts, protocol violations, isolation",
        "## Two-axis layout",
        "## Deviations",
    ):
        assert heading in markdown
    assert "b (OFF fail, ON pass) 4 · c (OFF pass, ON fail) 0" in markdown
    assert "NOT APPLICABLE" in markdown
    assert "grader and agreement calls" in markdown
    for line in DEVIATIONS:
        assert line[:40] in markdown


def test_rendered_tables_name_the_unpriced_and_unpaired_cases(
    tmp_path: Path,
) -> None:
    summary, grades = _smoke_like(tmp_path)
    report = load_batch(summary, grades)
    unpriced = arm_costs(report.cells, "ollama-cloud/unknown-9")
    assert "unpriced" in render_cost_table(
        BatchReport(
            **{
                **{field: getattr(report, field) for field in report.__slots__},
                "costs": unpriced,
            }
        )
    )
    assert "n=5 pairs" in render_console(report)
    assert "accuracy unmeasured" in render_console(replace(report, stats=()))
    assert "McNemar b/c" in render_console(report)
    assert "in-container-headless x10" in render_hygiene(report)
    assert "abstained" in render_flags_table(report)
    assert "recall usage" in render_reach_table(report)
    assert "accuracy" in render_paired_summary(report)
    assert "M accuracy ON - OFF" in render_threshold_table(report)
    assert "d_score" in render_paired_table(report)


def _has_key(value: Any, keys: set[str]) -> bool:
    """Report whether a nested JSON document carries any of ``keys``."""
    if isinstance(value, dict):
        return any(key in keys or _has_key(item, keys) for key, item in value.items())
    if isinstance(value, list):
        return any(_has_key(item, keys) for item in value)
    return False


def test_write_artifacts_writes_aggregates_only(tmp_path: Path) -> None:
    summary, grades = _smoke_like(tmp_path)
    report = load_batch(summary, grades)
    out = tmp_path / "out" / "report.json"
    markdown = tmp_path / "out" / "report.md"
    artifacts = write_artifacts(report, out=out, report_path=markdown)
    assert artifacts["report_json"] == str(out)
    assert artifacts["report"] == str(markdown)
    document = json.loads(out.read_text(encoding="utf-8"))
    assert document["schema"] == REPORT_SCHEMA
    assert document["pairs"] == 5
    assert document["caveat"].startswith("n=5 pairs")
    assert document["bootstrap"]["samples"] == BOOTSTRAP_SAMPLES
    assert document["pricing"]["snapshot"].startswith("models.dev")
    assert len(document["cells"]) == 10
    assert document["mcnemar"]["b_off_fail_on_pass"] == 4
    assert not _has_key(
        document, {"gold_answer", "question", "final_text", "candidate_answer"}
    )
    assert markdown.read_text(encoding="utf-8").startswith("# smoke — report (B7)")


def test_cli_renders_the_report_and_its_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    summary, grades = _smoke_like(tmp_path)
    out = tmp_path / "report.json"
    markdown = tmp_path / "report.md"
    code = main(
        [
            "--summary",
            str(summary),
            "--grades",
            str(grades),
            "--tasks-file",
            str(tmp_path / "absent-tasks.json"),
            "--out",
            str(out),
            "--report",
            str(markdown),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "this is a smoke, not a verdict" in captured.out
    assert "M accuracy ON - OFF" in captured.out
    assert out.is_file()
    assert markdown.is_file()


def test_cli_json_prints_the_document(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    summary, grades = _smoke_like(tmp_path)
    code = main(
        [
            "--summary",
            str(summary),
            "--grades",
            str(grades),
            "--out",
            str(tmp_path / "report.json"),
            "--report",
            str(tmp_path / "report.md"),
            "--json",
            "--samples",
            "200",
            "--seed",
            "9",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    document = json.loads(captured.out)
    assert document["bootstrap"] == {"samples": 200, "seed": 9, "confidence": 0.95}


def test_cli_returns_two_on_a_missing_batch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [
            "--summary",
            str(tmp_path / "missing.json"),
            "--grades",
            str(tmp_path / "missing.json"),
        ]
    )
    assert code == 2
    assert "error:" in capsys.readouterr().err


def test_smoke_caveat_is_sized_to_the_batch() -> None:
    assert smoke_caveat(5).startswith("n=5 pairs")
    assert smoke_caveat(12).startswith("n=12 pairs")


def test_dataclass_helpers_to_dict_round_trip() -> None:
    stat = BootstrapStat(
        pairs=1,
        mean=1.0,
        median=1.0,
        mean_ci=Interval(1.0, 1.0),
        median_ci=Interval(1.0, 1.0),
        p_le_zero=0.0,
    )
    paired = PairedStat(
        metric="score",
        label="accuracy",
        off_median=0.0,
        on_median=1.0,
        off_mean=0.0,
        on_mean=1.0,
        bootstrap=stat,
    )
    assert paired.to_dict()["off_mean"] == 0.0
    assert McNemar(b=1, c=0, pass_score=1.0, p_value=1.0).discordant == 1
    assert ReportError("x")
    assert DEVIATIONS


# ---------------------------------------------------------------------------
# The FILES comparator (§1: memory versus the same facts as dated text files)
# ---------------------------------------------------------------------------


def _files_batch(tmp_path: Path) -> tuple[Path, Path]:
    """Build a two-task batch with all three arms of the reduced core."""
    cells: list[dict[str, Any]] = []
    grades: list[dict[str, Any]] = []
    plan = {
        # task: (off score, files score, on score)
        "m-01": (0.0, 1.0, 1.0),
        "m-02": (0.0, 0.0, 1.0),
    }
    for task_id, (off_score, files_score, on_score) in plan.items():
        for order_index, condition in enumerate(("off", "files", "on")):
            run_json = tmp_path / "runs" / task_id / condition / "out" / "run.json"
            _write_run_json(run_json, briefed=("gold",) if condition == "on" else ())
            cells.append(
                _summary_cell(
                    task_id,
                    condition,
                    run_json=run_json,
                    metrics=_metrics(
                        turns={"off": 6, "files": 5, "on": 3}[condition],
                        tool_calls=4,
                        in_uncached=1000 if condition != "on" else 400,
                        cached_in=0,
                        out=100,
                        wall_clock_s=5.0,
                        briefed_ids=1 if condition == "on" else 0,
                    ),
                    order_index=order_index,
                )
            )
            grades.append(
                _grade_cell(
                    task_id,
                    condition,
                    score={"off": off_score, "files": files_score, "on": on_score}[
                        condition
                    ],
                )
            )
    return _write_artifacts(tmp_path, cells, grades, suite="pilot-core")


class TestFilesComparator:
    """The ON - FILES arm the §1 thresholds ask for."""

    def test_pairs_are_built_against_each_comparator(self, tmp_path: Path) -> None:
        """OFF pairs and FILES pairs are separate, from the same three arms."""
        summary, grades = _files_batch(tmp_path)
        report = load_batch(summary, grades, tasks_path=None, read_runs=False)

        off_accuracy = _stat(report.stats, "score")
        files_accuracy = _stat(report.stats_files, "score")
        assert off_accuracy is not None and files_accuracy is not None
        assert (off_accuracy.off_median, off_accuracy.on_median) == (0.0, 1.0)
        assert (files_accuracy.off_median, files_accuracy.on_median) == (0.5, 1.0)
        assert report.pairs == 2
        assert report.pairs_files == 2

    def test_mcnemar_files_counts_discordant_files_pairs(self, tmp_path: Path) -> None:
        """One FILES fail turned into an ON pass, one tie: b=1, c=0."""
        summary, grades = _files_batch(tmp_path)
        report = load_batch(summary, grades, tasks_path=None, read_runs=False)

        assert report.mcnemar_files is not None
        assert (report.mcnemar_files.b, report.mcnemar_files.c) == (1, 0)

    def test_threshold_rows_are_measured_against_files(self, tmp_path: Path) -> None:
        """The two ON - FILES rows report a verdict, not 'not applicable'."""
        summary, grades = _files_batch(tmp_path)
        report = load_batch(summary, grades, tasks_path=None, read_runs=False)
        rows = {row.name: row for row in report.thresholds}

        accuracy = rows["M accuracy ON - FILES"]
        assert accuracy.verdict in {"pass", "fail"}
        assert "pairs" in accuracy.measured
        cost = rows["M turns, tokens against FILES"]
        assert cost.verdict in {"pass", "fail"}
        assert "median FILES" in cost.measured

    def test_report_markdown_carries_the_files_section(self, tmp_path: Path) -> None:
        """The rendered report shows the comparator arm and both McNemar counts."""
        summary, grades = _files_batch(tmp_path)
        report = load_batch(summary, grades, tasks_path=None, read_runs=False)
        markdown = render_report(report)

        assert "## Memory versus files (ON - FILES" in markdown
        assert "b (FILES fail, ON pass) 1" in markdown
        assert "FILES score" in markdown
        payload = report.to_dict()
        assert payload["pairs_files"] == 2
        assert payload["mcnemar_files"] is not None

    def test_files_arm_labels_the_reach_split(self, tmp_path: Path) -> None:
        """The FILES cells are labelled for what they are, not as OFF."""
        summary, grades = _files_batch(tmp_path)
        report = load_batch(summary, grades, tasks_path=None, read_runs=False)
        groups = {row.group: row.cells for row in report.reach}

        assert groups["files (the same facts as text files)"] == 2

    def test_render_console_names_both_comparators(self, tmp_path: Path) -> None:
        """The console line carries the ON - OFF and the ON - FILES interval."""
        summary, grades = _files_batch(tmp_path)
        report = load_batch(summary, grades, tasks_path=None, read_runs=False)
        console = render_console(report)

        assert "accuracy ON - OFF" in console
        assert "accuracy ON - FILES" in console


# ---------------------------------------------------------------------------
# Hard exclusion (R0, strategy review G1/G3)
# ---------------------------------------------------------------------------


def _exclusion_batch(
    tmp_path: Path, *, violations: tuple[str, ...]
) -> tuple[Path, Path]:
    """Build three M pairs whose second ON cell carries ``violations``."""
    cells: list[dict[str, Any]] = []
    grades: list[dict[str, Any]] = []
    for index, task_id in enumerate(("m-01", "m-02", "m-03")):
        pair_cells, pair_grades = _pair(
            tmp_path,
            task_id,
            off={
                "metrics": _metrics(
                    turns=6,
                    tool_calls=4,
                    in_uncached=500,
                    cached_in=100,
                    out=90,
                    wall_clock_s=8.0,
                ),
                "score": 0.0,
            },
            on={
                "metrics": _metrics(
                    turns=4,
                    tool_calls=2,
                    in_uncached=200,
                    cached_in=50,
                    out=40,
                    wall_clock_s=4.0,
                ),
                "score": 1.0,
                "violations": violations if task_id == "m-02" else (),
                "store_written": "store_written" in violations,
            },
            briefed=("gold",),
        )
        cells.extend(pair_cells)
        grades.extend(pair_grades)
    return _write_artifacts(tmp_path, cells, grades)


def test_hard_violation_cell_leaves_every_paired_stat(tmp_path: Path) -> None:
    """One store_access cell is absent from every statistic and counted."""
    summary, grades = _exclusion_batch(tmp_path, violations=("store_access",))
    report = load_batch(summary, grades, tasks_path=None, read_runs=False)

    assert report.pairs_as_scored == 3
    assert report.pairs == 2
    assert report.excluded == 1
    accuracy = _stat(report.stats, "score")
    assert accuracy is not None and accuracy.bootstrap.pairs == 2
    assert report.mcnemar.b + report.mcnemar.c == 2
    assert report.mcnemar_as_scored.b + report.mcnemar_as_scored.c == 3
    costs = {row.arm: row for row in report.costs}
    assert (costs["on"].cells, costs["on"].excluded) == (2, 1)
    assert (costs["off"].cells, costs["off"].excluded) == (3, 0)
    assert (
        costs["on"].in_billed
        < {row.arm: row for row in report.costs_as_scored}["on"].in_billed
    )
    flags = {row.arm: row for row in report.flags}
    assert (flags["on"].cells, flags["on"].excluded) == (2, 1)
    reach = {row.group: row.cells for row in report.reach}
    assert reach["unrecorded"] == 2
    rows = {row.arm: row for row in report.exclusions}
    assert (rows["on"].cells, rows["on"].scored, rows["on"].excluded) == (3, 2, 1)
    assert rows["on"].hard_codes == (("store_access", 1),)
    assert rows["on"].to_dict()["excluded"] == 1
    assert report.hard_codes == (("store_access", 1),)
    payload = report.to_dict()
    assert payload["pairs"] == 2 and payload["pairs_as_scored"] == 3
    assert payload["excluded"] == 1
    assert payload["paired_as_scored"][0]["pairs"] == 3


def test_soft_codes_keep_the_cell_in_every_statistic(tmp_path: Path) -> None:
    """An image-path or agent-home label never removes a cell (G3)."""
    summary, grades = _exclusion_batch(
        tmp_path, violations=("path_outside_sandbox", "agent_home_access")
    )
    report = load_batch(summary, grades, tasks_path=None, read_runs=False)

    assert report.excluded == 0
    assert report.pairs == report.pairs_as_scored == 3
    accuracy = _stat(report.stats, "score")
    assert accuracy is not None and accuracy.bootstrap.pairs == 3
    rows = {row.arm: row for row in report.exclusions}
    assert rows["on"].excluded == 0
    assert rows["on"].hard_codes == ()
    assert ("path_outside_sandbox", 1) in rows["on"].soft_codes


def test_report_prints_the_excluded_row_and_both_numbers(tmp_path: Path) -> None:
    """The report carries the as-scored and the hard-exclusion read side by side."""
    summary, grades = _exclusion_batch(tmp_path, violations=("store_access",))
    report = load_batch(summary, grades, tasks_path=None, read_runs=False)
    markdown = render_report(report)

    assert "## Hard exclusion (R0, G1/G3)" in markdown
    assert "as-scored" in markdown and "hard-exclusion" in markdown
    assert "3 -> 2" in render_comparison_table(report)
    exclusion_table = render_exclusion_table(report)
    assert "excluded" in exclusion_table
    assert "store_access x1" in exclusion_table
    assert "path_outside_sandbox" not in exclusion_table.split("on")[1].split("\n")[0]
    cost_table = render_cost_comparison(report)
    assert "cost as-scored" in cost_table and "cost hard-exclusion" in cost_table
    assert "excluded" in render_cost_table(report)
    assert "as scored" in render_console(report)


def test_comparisons_add_files_minus_off_and_the_c_caveat(tmp_path: Path) -> None:
    """The comparison set is ON-OFF, ON-FILES, FILES-OFF, plus C when it ran."""
    summary, grades = _files_batch(tmp_path)
    report = load_batch(summary, grades, tasks_path=None, read_runs=False)
    labels = {(row.label, row.subset) for row in report.comparisons}

    assert labels == {
        ("ON - OFF", "m"),
        ("ON - FILES", "m"),
        ("FILES - OFF", "m"),
    }
    files_off = next(row for row in report.comparisons if row.label == "FILES - OFF")
    assert files_off.base == COMPARATOR_OFF
    assert files_off.arm == COMPARATOR_FILES
    assert files_off.accuracy is not None
    assert files_off.accuracy.bootstrap.mean > 0.0
    assert C_CAVEAT not in render_report(report)
    assert report.to_dict()["comparisons"][0]["label"] == "ON - OFF"

    cells: list[dict[str, Any]] = []
    grades_cells: list[dict[str, Any]] = []
    for index, condition in enumerate(("off", "on")):
        run_json = tmp_path / "c" / condition / "out" / "run.json"
        _write_run_json(run_json)
        cells.append(
            _summary_cell(
                "c-01",
                condition,
                run_json=run_json,
                subset="c",
                order_index=index,
            )
        )
        grades_cells.append(
            _grade_cell("c-01", condition, score=float(index), subset="c")
        )
    summary, grades = _write_artifacts(
        tmp_path / "c_batch", cells, grades_cells, suite="pilot-core", subset="c"
    )
    c_report = load_batch(summary, grades, tasks_path=None, read_runs=False)
    assert ("ON - OFF", "c") in {
        (row.label, row.subset) for row in c_report.comparisons
    }
    assert C_CAVEAT in render_report(c_report)
