"""Tests for :mod:`eval.usefulness.compare_table` — the per-arm comparison (RENDER).

Every batch here is synthetic and built in ``tmp_path``: no network, no model
call, no clock, no real run directory.  The bootstrap is checked against
:func:`eval.usefulness.report.paired_bootstrap` on the same differences and
settings, and one case reproduces an interval by construction (three equal
differences give a closed interval).  The renderer is checked block by block:
the matrix columns, the three paired comparisons, McNemar's b/c, the C
controls, the cost rows with the grader separate, the labels block, and the
CLI's file output.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from eval.usefulness.compare_table import (
    BatchError,
    Cell,
    Delta,
    Settle,
    _bool_or_none,
    _comparison_label,
    _float_or_none,
    _int_or_none,
    _interval,
    _mapping,
    _missing,
    _sequence,
    _signed,
    _str_or_none,
    _table,
    arm_costs,
    coverage_line,
    deltas,
    discover_batches,
    load_batch,
    mcnemar_by_comparison,
    render_comparison,
    render_costs,
    render_labels,
    render_matrix,
    render_summary,
)
from eval.usefulness.compare_table import main as compare_main
from eval.usefulness.report import paired_bootstrap

MODEL = "ollama-cloud/glm-5.4"

#: Bootstrap settings of the synthetic batch: small enough to be fast.
SAMPLES = 200
SEED = 42


# ---------------------------------------------------------------------------
# Synthetic artifact builders
# ---------------------------------------------------------------------------


def _cell_row(
    task_id: str,
    subset: str,
    arm: str,
    *,
    score: float | None = 1.0,
    turns: int | None = 5,
    tool_calls: int | None = 4,
    in_billed: int | None = 1000,
    in_uncached: int | None = 400,
    cached_in: int | None = 600,
    out: int | None = 100,
    wall_clock_s: float | None = 10.0,
    violations: tuple[str, ...] = (),
    abstained: bool = False,
    hallucinated: bool = False,
    id_hit: bool = True,
    store_written: bool = False,
) -> dict[str, Any]:
    """Return one report.json cell row."""
    fraction = (
        None
        if in_billed is None or cached_in is None or in_billed == 0
        else cached_in / in_billed
    )
    return {
        "task_id": task_id,
        "subset": subset,
        "condition": arm,
        "score": score,
        "turns": turns,
        "tool_calls": tool_calls,
        "in_billed": in_billed,
        "in_uncached": in_uncached,
        "cached_in": cached_in,
        "cached_in_fraction": fraction,
        "out": out,
        "wall_clock_s": wall_clock_s,
        "abstained": abstained,
        "hallucinated": hallucinated,
        "id_hit": id_hit,
        "violations": list(violations),
        "store_written": store_written,
    }


def _report(
    cells: list[dict[str, Any]],
    *,
    model: str = MODEL,
    violations: dict[str, int] | None = None,
    schema: str | None = "eval-usefulness/report/1",
) -> dict[str, Any]:
    """Return a report.json object holding ``cells``."""
    report: dict[str, Any] = {
        "schema": schema,
        "suite": "pilot-core",
        "model": model,
        "batch_seed": 42813,
        "caveat": "synthetic smoke, not a verdict",
        "cells": cells,
        "bootstrap": {"confidence": 0.95, "samples": SAMPLES, "seed": SEED},
        "grader_costs": [
            {
                "role": "grader",
                "model": model,
                "calls": 17,
                "prompt_tokens": 5000,
                "cached_tokens": 1000,
                "completion_tokens": 1200,
                "cost_usd": 0.25,
            },
            {
                "role": "agreement",
                "model": "ollama-cloud/gemma4:31b",
                "calls": 2,
                "prompt_tokens": 600,
                "cached_tokens": 0,
                "completion_tokens": 60,
                "cost_usd": 0.001,
            },
        ],
        "violations": violations if violations is not None else {},
    }
    if schema is None:
        report.pop("schema")
    return report


def _standard_cells() -> list[dict[str, Any]]:
    """Return three M tasks x three arms and two C tasks x two arms."""
    cells: list[dict[str, Any]] = []
    scores = {
        ("m-01", "off"): 0.0,
        ("m-01", "files"): 1.0,
        ("m-01", "on"): 1.0,
        ("m-02", "off"): 0.0,
        ("m-02", "files"): 1.0,
        ("m-02", "on"): 1.0,
        ("m-03", "off"): 1.0,
        ("m-03", "files"): 1.0,
        ("m-03", "on"): 0.0,
    }
    for (task_id, arm), score in scores.items():
        cells.append(
            _cell_row(
                task_id,
                "m",
                arm,
                score=score,
                turns={"off": 10, "files": 5, "on": 7}[arm],
                tool_calls={"off": 12, "files": 6, "on": 8}[arm],
                in_billed={"off": 2000, "files": 1000, "on": 1500}[arm],
                out={"off": 300, "files": 100, "on": 150}[arm],
                wall_clock_s={"off": 40.0, "files": 15.0, "on": 20.0}[arm],
                violations=("path_outside_sandbox",) if arm == "off" else (),
                abstained=score == 0.0,
                id_hit=score == 1.0,
            )
        )
    for task_id in ("c-01", "c-02"):
        for arm, score in (("off", 0.0), ("on", 1.0)):
            cells.append(
                _cell_row(
                    task_id,
                    "c",
                    arm,
                    score=score,
                    turns=6,
                    tool_calls=5,
                    in_billed=900,
                    cached_in=500,
                    out=120,
                    wall_clock_s=12.0,
                    abstained=score == 0.0,
                    id_hit=score == 1.0,
                )
            )
    return cells


def _write_batch(
    root: Path,
    report: dict[str, Any],
    *,
    with_grades: bool = False,
    with_summary: bool = False,
    run_json_exists: bool = False,
    run_launch: dict[str, Any] | None = None,
) -> Path:
    """Write a synthetic batch directory and return it."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    if with_grades:
        grades = {
            "schema": "eval-usefulness/grades/1",
            "cells": [
                {
                    "task_id": row["task_id"],
                    "condition": row["condition"],
                    "score": 0.5,
                    "abstained": True,
                    "hallucinated": True,
                    "id_hit": False,
                }
                for row in report["cells"]
            ],
        }
        (root / "grades.json").write_text(json.dumps(grades), encoding="utf-8")
    if with_summary or run_json_exists:
        summary_cells: list[dict[str, Any]] = []
        for index, row in enumerate(report["cells"]):
            run_json = root / "runs" / row["task_id"] / row["condition"] / "run.json"
            if run_json_exists:
                run_json.parent.mkdir(parents=True, exist_ok=True)
                launch = run_launch or {
                    "capped": False,
                    "timed_out": False,
                    "exit_code": 0,
                }
                run_json.write_text(json.dumps({"launch": launch}), encoding="utf-8")
            summary_cells.append(
                {
                    "task_id": row["task_id"],
                    "condition": row["condition"],
                    "run_json": str(run_json),
                    "order_index": index,
                }
            )
        summary = {
            "suite": "pilot-core",
            "model": report.get("model"),
            "cells": summary_cells,
        }
        (root / "pilot-core-summary.json").write_text(
            json.dumps(summary), encoding="utf-8"
        )
    return root


def _batch(root: Path, **kwargs: Any) -> Any:
    """Load the synthetic batch at ``root`` with the small bootstrap."""
    return load_batch(root, samples=SAMPLES, seed=SEED)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


def test_load_batch_joins_cells_and_metadata(tmp_path: Path) -> None:
    root = _write_batch(tmp_path / "batch", _report(_standard_cells()))
    batch = _batch(root)
    assert batch.model == MODEL
    assert batch.suite == "pilot-core"
    assert batch.seed == 42813
    assert len(batch.cells) == 13
    assert batch.subsets() == ("m", "c")
    assert batch.arms("m") == ("off", "files", "on")
    assert batch.arms("c") == ("off", "on")
    assert batch.tasks("m") == ("m-01", "m-02", "m-03")
    assert batch.source == root / "report.json"
    assert batch.grader[0].role == "grader"
    assert batch.grader[1].model == "ollama-cloud/gemma4:31b"


def test_load_batch_reads_run_json_for_the_settle_column(tmp_path: Path) -> None:
    root = _write_batch(
        tmp_path / "batch",
        _report(_standard_cells()),
        run_json_exists=True,
        run_launch={"capped": True, "timed_out": False, "exit_code": 137},
    )
    batch = _batch(root)
    settle = batch.cells[0].settle
    assert settle.source == "run"
    assert settle.capped is True
    assert settle.exit_code == 137
    assert settle.label() == "cap 137"


def test_load_batch_infers_settle_without_run_json(tmp_path: Path) -> None:
    cells = [
        _cell_row("m-01", "m", "off", turns=20),
        _cell_row("m-02", "m", "off", turns=4),
    ]
    root = _write_batch(tmp_path / "batch", _report(cells))
    batch = _batch(root)
    assert batch.cells[0].settle.label() == "cap*"
    assert batch.cells[1].settle.label() == "y*"


def test_load_batch_grades_fill_a_missing_score(tmp_path: Path) -> None:
    row = _cell_row("m-01", "m", "off", score=None, abstained=False)
    row["abstained"] = None
    row["hallucinated"] = None
    row["id_hit"] = None
    root = _write_batch(tmp_path / "batch", _report([row]), with_grades=True)
    batch = _batch(root)
    assert batch.cells[0].score == 0.5
    assert batch.cells[0].abstained is True
    assert batch.cells[0].hallucinated is True
    assert batch.cells[0].id_hit is False


def test_load_batch_remaps_run_dirs(tmp_path: Path) -> None:
    root = _write_batch(
        tmp_path / "batch", _report(_standard_cells()), with_summary=True
    )
    moved = tmp_path / "moved-runs"
    run_json = (
        moved / "ollama-cloud_glm-5.4" / "m-01" / "off" / "1" / "out" / "run.json"
    )
    run_json.parent.mkdir(parents=True, exist_ok=True)
    run_json.write_text(
        json.dumps({"launch": {"capped": False, "timed_out": True, "exit_code": 143}}),
        encoding="utf-8",
    )
    batch = load_batch(root, runs_dir=moved, samples=SAMPLES, seed=SEED)
    settle = batch.by_task("m")["m-01"]["off"].settle
    assert settle.source == "run"
    assert settle.timed_out is True
    assert settle.label() == "timeout"


def test_load_batch_rejects_a_duplicate_cell(tmp_path: Path) -> None:
    row = _cell_row("m-01", "m", "off")
    root = _write_batch(tmp_path / "batch", _report([row, dict(row)]))
    with pytest.raises(BatchError, match="duplicate cell"):
        _batch(root)


def test_load_batch_rejects_an_unknown_arm(tmp_path: Path) -> None:
    root = _write_batch(tmp_path / "batch", _report([_cell_row("m-01", "m", "bogus")]))
    with pytest.raises(BatchError, match="unknown arm"):
        _batch(root)


def test_load_batch_rejects_an_unknown_schema(tmp_path: Path) -> None:
    root = _write_batch(tmp_path / "batch", _report([], schema="other/1"))
    with pytest.raises(BatchError, match="unknown report schema"):
        _batch(root)


def test_load_batch_accepts_a_report_without_a_schema(tmp_path: Path) -> None:
    root = _write_batch(tmp_path / "batch", _report(_standard_cells(), schema=None))
    assert len(_batch(root).cells) == 13


def test_load_batch_rejects_a_report_without_a_model(tmp_path: Path) -> None:
    report = _report(_standard_cells())
    report.pop("model")
    root = _write_batch(tmp_path / "batch", report)
    with pytest.raises(BatchError, match="without a model"):
        _batch(root)


def test_load_batch_rejects_a_report_without_cells(tmp_path: Path) -> None:
    root = _write_batch(tmp_path / "batch", _report([]))
    with pytest.raises(BatchError, match="no cells"):
        _batch(root)


def test_load_batch_rejects_a_missing_report(tmp_path: Path) -> None:
    with pytest.raises(BatchError, match="missing artifact"):
        load_batch(tmp_path / "nothing")


def test_load_batch_rejects_a_non_json_report(tmp_path: Path) -> None:
    root = tmp_path / "batch"
    root.mkdir()
    (root / "report.json").write_text("not json", encoding="utf-8")
    with pytest.raises(BatchError, match="not JSON"):
        _batch(root)


def test_load_batch_rejects_a_non_object_report(tmp_path: Path) -> None:
    root = tmp_path / "batch"
    root.mkdir()
    (root / "report.json").write_text("[]", encoding="utf-8")
    with pytest.raises(BatchError, match="expected a JSON object"):
        _batch(root)


def test_discover_batches_reads_every_reader(tmp_path: Path) -> None:
    root = tmp_path / "pilot-core"
    _write_batch(root / "glm-5.4", _report(_standard_cells()))
    _write_batch(
        root / "gemma4", _report(_standard_cells(), model="ollama-cloud/gemma4:31b")
    )
    batches = discover_batches(root, samples=SAMPLES, seed=SEED)
    assert [batch.model for batch in batches] == [
        "ollama-cloud/gemma4:31b",
        "ollama-cloud/glm-5.4",
    ]


def test_discover_batches_reads_a_single_reader_directory(tmp_path: Path) -> None:
    root = _write_batch(tmp_path / "batch", _report(_standard_cells()))
    assert len(discover_batches(root, samples=SAMPLES, seed=SEED)) == 1


def test_discover_batches_rejects_an_empty_directory(tmp_path: Path) -> None:
    with pytest.raises(BatchError, match=r"no report\.json"):
        discover_batches(tmp_path / "empty")


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def test_deltas_match_the_report_bootstrap(tmp_path: Path) -> None:
    root = _write_batch(tmp_path / "batch", _report(_standard_cells()))
    batch = _batch(root)
    found = {(d.metric, d.minuend, d.subtrahend): d for d in deltas(batch, "m")}
    on_off = found[("score", "on", "off")]
    expected = paired_bootstrap([1.0, 1.0, -1.0], samples=SAMPLES, seed=SEED)
    assert on_off.stat == expected
    assert on_off.pairs == 3
    files_off = found[("score", "files", "off")]
    assert files_off.stat.mean == pytest.approx(2.0 / 3.0)
    on_files = found[("score", "on", "files")]
    assert on_files.stat.mean == pytest.approx(-1.0 / 3.0)


def test_deltas_are_closed_for_identical_differences(tmp_path: Path) -> None:
    cells = [
        _cell_row(task, "m", arm, turns=turns)
        for task, turns in (("m-01", 8), ("m-02", 8), ("m-03", 8))
        for arm, offset in (("off", 0), ("on", 0))
    ]
    root = _write_batch(tmp_path / "batch", _report(cells))
    batch = _batch(root)
    turns = {(d.minuend, d.subtrahend): d for d in deltas(batch, "m")}["on", "off"]
    assert turns.stat.mean == 0.0
    assert turns.stat.mean_ci.low == 0.0
    assert turns.stat.mean_ci.high == 0.0


def test_deltas_skip_an_unpaired_or_missing_value(tmp_path: Path) -> None:
    cells = [
        _cell_row("m-01", "m", "off", turns=10),
        _cell_row("m-01", "m", "on", turns=5),
        _cell_row("m-02", "m", "off", turns=4),
        _cell_row("m-02", "m", "on", turns=None),
    ]
    root = _write_batch(tmp_path / "batch", _report(cells))
    batch = _batch(root)
    turns = [d for d in deltas(batch, "m") if d.metric == "turns"]
    assert len(turns) == 1
    assert turns[0].pairs == 1


def test_c_subset_has_only_the_on_off_comparison(tmp_path: Path) -> None:
    root = _write_batch(tmp_path / "batch", _report(_standard_cells()))
    batch = _batch(root)
    comparisons = {(d.minuend, d.subtrahend) for d in deltas(batch, "c")}
    assert comparisons == {("on", "off")}


def test_mcnemar_counts_discordant_pairs(tmp_path: Path) -> None:
    root = _write_batch(tmp_path / "batch", _report(_standard_cells()))
    batch = _batch(root)
    rows = {
        f"{high}|{low}": test for high, low, test in mcnemar_by_comparison(batch, "m")
    }
    assert rows["on|off"].b == 2
    assert rows["on|off"].c == 1
    assert rows["files|off"].b == 2
    assert rows["files|off"].c == 0
    assert rows["on|files"].b == 0
    assert rows["on|files"].c == 1


def test_mcnemar_skips_a_pair_with_a_missing_score(tmp_path: Path) -> None:
    cells = [
        _cell_row("m-01", "m", "off", score=1.0),
        _cell_row("m-01", "m", "on", score=None),
        _cell_row("m-02", "m", "off", score=0.0),
        _cell_row("m-02", "m", "on", score=1.0),
    ]
    root = _write_batch(tmp_path / "batch", _report(cells))
    batch = _batch(root)
    test = mcnemar_by_comparison(batch, "m")[0][2]
    assert (test.b, test.c) == (1, 0)


def test_arm_costs_sum_tokens_and_price_the_arm(tmp_path: Path) -> None:
    root = _write_batch(tmp_path / "batch", _report(_standard_cells()))
    batch = _batch(root)
    costs = {row.arm: row for row in arm_costs(batch, "m")}
    assert costs["off"].cells == 3
    assert costs["off"].in_billed == 6000
    assert costs["off"].cached_in == 1800
    assert costs["off"].out == 900
    assert costs["off"].cache_read_fraction == pytest.approx(0.3)
    # glm-5.4: input 1.40, cache-read 0.26, output 4.40 USD per 1M tokens.
    expected = (3 * 400 * 1.40 + 3 * 600 * 0.26 + 3 * 300 * 4.40) / 1_000_000
    assert costs["off"].cost_usd == pytest.approx(expected)


def test_arm_costs_report_an_unpriced_model(tmp_path: Path) -> None:
    root = _write_batch(
        tmp_path / "batch", _report(_standard_cells(), model="ollama-cloud/unknown:1b")
    )
    batch = _batch(root)
    assert all(row.cost_usd is None for row in arm_costs(batch, "m"))


def test_arm_costs_report_no_cache_fraction_without_input(tmp_path: Path) -> None:
    cells = [
        _cell_row("m-01", "m", "off", in_billed=0, in_uncached=0, cached_in=0, out=0)
    ]
    batch = _batch(_write_batch(tmp_path / "batch", _report(cells)))
    row = arm_costs(batch, "m")[0]
    assert row.cache_read_fraction is None
    assert row.cost_usd == 0.0


# ---------------------------------------------------------------------------
# Matrix and summaries
# ---------------------------------------------------------------------------


def test_matrix_has_one_column_group_per_metric_and_arm(tmp_path: Path) -> None:
    root = _write_batch(tmp_path / "batch", _report(_standard_cells()))
    batch = _batch(root)
    table = render_matrix(batch, "m")
    header = table.splitlines()[0]
    assert header.count("|") == 32
    for text in ("OFF score", "FILES T", "ON in_billed", "ON settled", "ON viol"):
        assert text in header
    assert "| m-01" in table
    assert "cap" in render_matrix(batch, "m") or "y" in table


def test_matrix_shows_a_missing_arm_as_a_dash(tmp_path: Path) -> None:
    cells = [
        _cell_row("m-01", "m", "off"),
        _cell_row("m-01", "m", "files"),
        _cell_row("m-01", "m", "on"),
        _cell_row("m-02", "m", "off"),
    ]
    batch = _batch(_write_batch(tmp_path / "batch", _report(cells)))
    table = render_matrix(batch, "m")
    row = next(line for line in table.splitlines() if line.startswith("| m-02"))
    assert "—" in row
    assert "FILES settled" in table.splitlines()[0]


def test_matrix_footnote_explains_an_inferred_settle(tmp_path: Path) -> None:
    batch = _batch(_write_batch(tmp_path / "batch", _report(_standard_cells())))
    page = render_comparison(batch)
    assert "settle inferred from the turn count" in page
    assert "`y*` with no exit code" in page


def test_summary_renders_three_comparisons_and_mcnemar(tmp_path: Path) -> None:
    root = _write_batch(tmp_path / "batch", _report(_standard_cells()))
    batch = _batch(root)
    summary = render_summary(batch, "m")
    for label in ("ON - OFF", "FILES - OFF", "ON - FILES"):
        assert label in summary
    assert "McNemar" in summary
    assert "seed 42" in summary
    assert "10,000" not in summary  # the synthetic batch uses 200 resamples
    assert f"{SAMPLES:,}-sample bootstrap" in summary


def test_costs_block_keeps_the_grader_separate(tmp_path: Path) -> None:
    root = _write_batch(tmp_path / "batch", _report(_standard_cells()))
    batch = _batch(root)
    costs = render_costs(batch)
    assert "M tasks" in costs and "C controls" in costs
    assert "grader" in costs and "agreement" in costs
    assert "kept apart" in costs
    assert "$0.2500" in costs
    assert "$0.0010" in costs


def test_labels_block_lists_codes_caps_and_the_xdg_note(tmp_path: Path) -> None:
    cells = _standard_cells()
    cells[0]["violations"] = ["path_outside_sandbox", "agent_home_access"]
    root = _write_batch(
        tmp_path / "batch",
        _report(cells, violations={"path_outside_sandbox": 1, "agent_home_access": 1}),
        run_json_exists=False,
    )
    batch = _batch(root)
    labels = render_labels(batch)
    assert "| path       | path_outside_sandbox" in labels
    assert "agent home" in labels
    assert "XDG store-default defect" in labels
    assert "37-row XDG copy" in labels
    assert "Capped cells" in labels
    assert "No capped or timed-out cell" in labels


def test_labels_lists_a_capped_cell_with_its_exit_code(tmp_path: Path) -> None:
    cells = [_cell_row("m-01", "m", "off", turns=20, score=0.0)]
    root = _write_batch(
        tmp_path / "batch",
        _report(cells),
        run_json_exists=True,
        run_launch={"capped": True, "timed_out": False, "exit_code": 137},
    )
    labels = render_labels(_batch(root))
    assert "| m-01" in labels
    assert "cap 137" in labels
    assert "| 137  |" in labels


def test_labels_says_so_when_nothing_was_capped(tmp_path: Path) -> None:
    cells = [_cell_row("m-01", "m", "off", turns=4)]
    labels = render_labels(_batch(_write_batch(tmp_path / "batch", _report(cells))))
    assert "No capped or timed-out cell" in labels


def test_coverage_line_names_the_staged_readers(tmp_path: Path) -> None:
    batch = _batch(_write_batch(tmp_path / "batch", _report(_standard_cells())))
    line = coverage_line(batch)
    assert "`glm-5.4` only" in line
    for staged in ("gemma4:31b", "deepseek-v4.1-flash", "gpt-oss:120b"):
        assert f"`{staged}`" in line
    assert "absent rather than zero" in line


def test_coverage_line_marks_a_non_reader_model(tmp_path: Path) -> None:
    batch = _batch(
        _write_batch(
            tmp_path / "batch",
            _report(_standard_cells(), model="ollama-cloud/kimi-k2.6"),
        )
    )
    assert "not one of the §7 readers" in coverage_line(batch)
    assert "`glm-5.4`" in coverage_line(batch)


def test_render_comparison_has_every_block_and_is_deterministic(tmp_path: Path) -> None:
    root = _write_batch(tmp_path / "batch", _report(_standard_cells()))
    batch = _batch(root)
    first = render_comparison(batch)
    second = render_comparison(_batch(root))
    assert first == second
    for heading in (
        "# pilot-core comparison",
        "## (a) M tasks",
        "## (b) M tasks",
        "## (c) C controls",
        "## (d) Cost",
        "## (e) Labels",
    ):
        assert heading in first
    assert first.endswith("\n")
    assert "synthetic smoke, not a verdict" in first


def test_render_comparison_drops_a_missing_subset(tmp_path: Path) -> None:
    cells = [row for row in _standard_cells() if row["subset"] == "m"]
    page = render_comparison(_batch(_write_batch(tmp_path / "batch", _report(cells))))
    assert "(c) C controls" not in page
    assert "(a) M tasks" in page


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def test_table_rejects_a_row_of_the_wrong_width() -> None:
    with pytest.raises(BatchError, match="header has"):
        _table(["a", "b"], [["1"]])


def test_value_helpers_are_tolerant() -> None:
    assert _str_or_none("x") == "x"
    assert _str_or_none(3) is None
    assert _int_or_none(3) == 3
    assert _int_or_none(3.0) == 3
    assert _int_or_none(True) is None
    assert _int_or_none("3") is None
    assert _float_or_none(1) == 1.0
    assert _float_or_none(True) is None
    assert _float_or_none("1") is None
    assert _bool_or_none(True) is True
    assert _bool_or_none("yes") is None
    assert _mapping({"a": 1}) == {"a": 1}
    assert _mapping([]) == {}
    assert _sequence([1]) == [1]
    assert _sequence("ab") == ()


def test_number_helpers_mark_a_missing_value() -> None:
    assert _missing(None, 0) == "—"
    assert _missing(1234.0, 0) == "1,234"
    assert _missing(0.5, 2) == "0.50"
    assert _signed(None, 2) == "—"
    assert _signed(0.3958, 2) == "+0.40"
    assert _interval(-0.2, 0.3, 2) == "[-0.20, +0.30]"


def test_comparison_label_uses_the_arm_labels() -> None:
    assert _comparison_label("on", "files") == "ON - FILES"


def test_settle_labels_cover_every_source() -> None:
    assert Settle(False, False, 0, "run").label() == "y"
    assert Settle(False, False, 2, "run").label() == "exit 2"
    assert Settle(False, False, None, "run").label() == "?"
    assert Settle(True, False, 137, "run").label() == "cap 137"
    assert Settle(True, False, None, "run").label() == "cap"
    assert Settle(True, False, None, "inferred").label() == "cap*"
    assert Settle(False, True, 143, "run").label() == "timeout"
    assert Settle(False, False, None, "missing").label() == "?"


def test_cell_flags_render_the_marks() -> None:
    cell = Cell(
        task_id="m-01",
        subset="m",
        arm="on",
        score=0.0,
        turns=1,
        tool_calls=1,
        in_billed=1,
        in_uncached=1,
        cached_in=0,
        cached_in_fraction=0.0,
        out=1,
        wall_clock_s=1.0,
        settle=Settle(False, False, 0, "run"),
        abstained=True,
        hallucinated=False,
        id_hit=True,
        violations=(),
        store_written=False,
    )
    assert cell.flags() == "a/i"


def test_delta_carries_the_arm_statistics(tmp_path: Path) -> None:
    batch = _batch(_write_batch(tmp_path / "batch", _report(_standard_cells())))
    on_off: Delta = next(
        d for d in deltas(batch, "m") if d.metric == "turns" and d.minuend == "on"
    )
    assert on_off.subtrahend_mean == 10.0
    assert on_off.minuend_mean == 7.0
    assert on_off.subtrahend_median == 10.0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_main_prints_markdown_and_writes_the_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _write_batch(tmp_path / "batch", _report(_standard_cells()))
    out = tmp_path / "comparison.md"
    code = compare_main(
        [
            "--batch-dir",
            str(root),
            "--samples",
            str(SAMPLES),
            "--seed",
            str(SEED),
            "--out",
            str(out),
        ]
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert "# pilot-core comparison" in printed
    assert out.read_text(encoding="utf-8") == printed


def test_main_reports_a_batch_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = compare_main(["--batch-dir", str(tmp_path / "nothing")])
    assert code == 2
    assert "compare_table: no report.json" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Hard exclusion (R0, strategy review G1/G3)
# ---------------------------------------------------------------------------


def _excluded_report() -> dict[str, Any]:
    """Return the standard batch with one ON cell carrying a hard code."""
    cells = _standard_cells()
    for cell in cells:
        if (cell["task_id"], cell["condition"]) == ("m-01", "on"):
            cell["violations"] = ["store_access"]
    report = _report(cells)
    report["comparisons"] = [
        {
            "label": "ON - OFF",
            "subset": "m",
            "pairs_as_scored": 3,
            "pairs": 2,
            "accuracy_as_scored": {
                "mean": 0.3333,
                "mean_ci": {"low": -0.3333, "high": 1.0},
            },
            "accuracy": {"mean": 0.0, "mean_ci": {"low": -0.5, "high": 0.5}},
            "mcnemar_as_scored": {
                "b_off_fail_on_pass": 1,
                "c_off_pass_on_fail": 1,
                "exact_p_two_sided": 1.0,
            },
            "mcnemar": {
                "b_off_fail_on_pass": 1,
                "c_off_pass_on_fail": 0,
                "exact_p_two_sided": 1.0,
            },
        }
    ]
    report["costs_as_scored"] = [
        {"arm": "on", "cells": 3, "cost_usd": 0.5, "excluded": 0},
        {"arm": "off", "cells": 3, "cost_usd": 0.7, "excluded": 0},
    ]
    report["costs"] = [
        {"arm": "on", "cells": 2, "cost_usd": 0.3, "excluded": 1},
        {"arm": "off", "cells": 3, "cost_usd": 0.7, "excluded": 0},
    ]
    return report


def test_hard_code_cell_leaves_the_deltas_mcnemar_and_costs(tmp_path: Path) -> None:
    """The table's own statistics drop a hard-coded cell and count it."""
    root = _write_batch(tmp_path / "batch", _excluded_report())
    batch = _batch(root)

    on_cell = next(
        cell for cell in batch.cells if (cell.task_id, cell.arm) == ("m-01", "on")
    )
    assert on_cell.excluded is True
    soft = next(cell for cell in batch.cells if cell.arm == "off")
    assert soft.excluded is False  # path_outside_sandbox only labels
    accuracy = next(
        entry
        for entry in deltas(batch, "m")
        if entry.metric == "score"
        and (entry.minuend, entry.subtrahend) == ("on", "off")
    )
    assert accuracy.pairs == 2
    counts = {
        (high, low): (test.b, test.c)
        for high, low, test in mcnemar_by_comparison(batch, "m")
    }
    assert counts[("on", "off")] == (1, 1)  # m-02 up, m-03 down; m-01 excluded
    costs = {cost.arm: cost for cost in arm_costs(batch, "m")}
    assert (costs["on"].cells, costs["on"].excluded) == (2, 1)
    assert (costs["off"].cells, costs["off"].excluded) == (3, 0)
    labels = render_labels(batch)
    assert "excluded" in labels and "store_access" in labels
    assert "1x" in render_matrix(batch, "m")  # the excluded cell is marked


def test_comparison_table_renders_as_scored_beside_the_exclusion(
    tmp_path: Path,
) -> None:
    """Block (b2) carries both readings and the per-arm cost either way."""
    root = _write_batch(tmp_path / "batch", _excluded_report())
    batch = _batch(root)
    markdown = render_comparison(batch)

    assert "## (b2) As scored versus hard exclusion" in markdown
    assert "3 -> 2" in markdown
    assert "+0.00 [-0.50, +0.50]" in markdown
    assert "1 / 1  p=1.0000" in markdown and "1 / 0  p=1.0000" in markdown
    assert "cost as-scored" in markdown
    assert "$0.5000" in markdown and "$0.3000" in markdown
    assert "ON - OFF (M)" in markdown
