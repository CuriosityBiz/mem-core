"""The bridge's cell schedule and launch loop (per question x {OFF, FILES, ON}).

One cell is one headless pi run in its own sandbox, exactly as the pilot's
B5 driver launches them — this module adds the bridge's arming and nothing
else about the runner:

* **Schedule.**  One seeded coin per question decides the arm order
  (:func:`seeded_order`, the pilot's own rule), so a seed reproduces the
  schedule and the arms are not systematically ordered.  Resume-safe:
  ``cells.json`` is rewritten after every cell.
* **Pool.**  ``concurrency`` cells run at once (default 1, the serial slice's
  setting).  Every cell owns its run directory, its arm store, its workspace
  and its container name, and the launcher reaps that container in the cell's
  own ``finally``, so the pool needs no shared teardown; the summary records
  the width it ran at, because a parallel wall clock is not comparable with a
  serial batch's.
* **ON.**  The mined store is copied and pruned to the question's chat
  (:func:`eval.bridge.arms.chat_store`), the copy lives *beside* the run
  directory (the run directory is the sandbox's writable mount), and the
  launcher talks to it through its own endpoint.  The cell uses the product's
  on-brief arm: the extension's session briefing is what an operator sees.
* **FILES.**  The chat's two raw files are copied verbatim into
  ``cwd/<slug>/history/``; the cell reads files only.
* **OFF.**  Empty workspace, no store, no MCP server: the abstention baseline.
* **Caps (§7 step 6).**  20 completions and 600 s per cell; a cell over either
  is recorded, not silently rerun.  The cost meter is an estimate from the
  §9 price rows; an arm that reaches twice its share of the budget stops and
  the reason is written (`cost_stop`), so a run cannot quietly overspend.
* **Gold delivery.**  Every cell records whether the arm actually carried the
  gold exchange (:mod:`eval.bridge.arms`), because an ON miss is otherwise
  indistinguishable from a model miss.

The batch root is outside every git checkout and git-ignored
(``eval/data/bridge``), and the answers (transcript-derived) stay there: the
report carries aggregates and booleans only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from eval.bridge import arms as bridge_arms
from eval.bridge import corpus as bridge_corpus
from eval.bridge import judge as bridge_judge
from eval.bridge import mining
from eval.scale import fetch as beam
from eval.usefulness.launchers.pi import (
    DEFAULT_MAX_COMPLETIONS,
    DEFAULT_THINKING,
    DEFAULT_TIMEOUT_S,
    RunSpec,
    default_batch_dir,
    run_cell,
    violation_class,
)
from eval.usefulness.run import cell_metrics, default_agent_dir, store_audit

#: The three arms of the bridge, in the plan's order.
CONDITIONS: Final = ("off", "files", "on")

#: Schema tag of the batch summary.
SUMMARY_SCHEMA: Final = "eval-bridge/summary/1"

#: Default model (the ladder's deepseek build/ops runner is the driver, the
#: live cells run on the reviewer-class reader).
DEFAULT_MODEL: Final = "ollama-cloud/glm-5.4"

#: Seed of the schedule and of the agreement sample.
DEFAULT_SEED: Final = 42813

#: §7 step 6 caps, one cell.
MAX_COMPLETIONS: Final = DEFAULT_MAX_COMPLETIONS
TIMEOUT_S: Final = DEFAULT_TIMEOUT_S

#: Budget: total and the per-arm share the 2x stop rule uses.
DEFAULT_BUDGET_USD: Final = 12.0
COST_STOP_FACTOR: Final = 2.0

#: Cells of one batch in flight at once (§7 step 6: one container per cell).
DEFAULT_CONCURRENCY: Final = 1

#: Batch artifacts.
SUMMARY_NAME: Final = "summary.json"
ANSWERS_NAME: Final = "answers.json"
GRADES_NAME: Final = "grades.json"

_REPO_ROOT: Final = Path(__file__).resolve().parents[2]
#: Bridge batches live under the pilot's git-ignored eval data root.
DEFAULT_ARTIFACTS_DIR: Final = _REPO_ROOT / "eval" / "data" / "bridge"


class BridgeError(RuntimeError):
    """The batch cannot be planned, launched or resumed."""


@dataclass(frozen=True, slots=True)
class CellPlan:
    """One cell of the bridge schedule, before it is launched."""

    question_id: str
    chat: int
    ability: str
    condition: str
    order_index: int
    run_dir: Path


@dataclass(frozen=True, slots=True)
class CellRecord:
    """One finished cell: its metrics, its flags and its arm's parity facts."""

    question_id: str
    chat: int
    ability: str
    condition: str
    valid: bool
    metrics: Mapping[str, Any]
    violations: tuple[str, ...]
    hard: tuple[str, ...]
    soft: tuple[str, ...]
    gold_delivered: bool
    store_audit: Mapping[str, Any]
    arm: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return the cell as a JSON mapping (aggregates, never answer text)."""
        return {
            "question_id": self.question_id,
            "chat": self.chat,
            "ability": self.ability,
            "condition": self.condition,
            "valid": self.valid,
            "metrics": dict(self.metrics),
            "violations": list(self.violations),
            "hard": list(self.hard),
            "soft": list(self.soft),
            "gold_delivered": self.gold_delivered,
            "store_audit": dict(self.store_audit),
            "arm": dict(self.arm),
        }


def seeded_order(
    seed: int, key: str, conditions: Sequence[str] = CONDITIONS
) -> tuple[str, ...]:
    """Return the arm order of one question under ``seed`` (one coin per task)."""
    digest = hashlib.sha256(f"{seed}|{key}".encode()).digest()
    return tuple(conditions) if digest[0] & 1 else tuple(reversed(conditions))


def plan_cells(
    questions: Sequence[bridge_corpus.BridgeQuestion],
    *,
    batch_dir: Path,
    model: str,
    seed: int = DEFAULT_SEED,
) -> tuple[CellPlan, ...]:
    """Return the seeded cell plan of a bridge batch (§7 step 3)."""
    slug = model.replace("/", "__")
    plans: list[CellPlan] = []
    for question in questions:
        for index, condition in enumerate(
            seeded_order(seed, question.question_id, CONDITIONS)
        ):
            plans.append(
                CellPlan(
                    question_id=question.question_id,
                    chat=question.chat,
                    ability=question.ability,
                    condition=condition,
                    order_index=index,
                    run_dir=(
                        batch_dir
                        / "runs"
                        / slug
                        / question.question_id.replace(":", "_")
                        / condition
                        / "1"
                    ),
                )
            )
    return tuple(plans)


def _priced(model: str, metrics: Mapping[str, Any]) -> float | None:
    """Estimate one cell's cost from its billed tokens (never a bill)."""
    row = bridge_judge.price_for(model)
    if row is None:
        return None
    price_in, price_out = row
    billed = metrics.get("in_billed") or 0
    out = metrics.get("out") or 0
    return billed / 1_000_000 * price_in + out / 1_000_000 * price_out


@dataclass(frozen=True, slots=True)
class BatchConfig:
    """Everything one bridge batch needs to launch its cells."""

    batch_dir: Path
    beam_dir: Path
    panel_path: Path
    mine_store: Path
    model: str = DEFAULT_MODEL
    thinking: str = DEFAULT_THINKING
    seed: int = DEFAULT_SEED
    max_completions: int = MAX_COMPLETIONS
    timeout_s: float = TIMEOUT_S
    budget_usd: float = DEFAULT_BUDGET_USD
    isolation: str = "auto"
    limit: int | None = None
    conditions: tuple[str, ...] = CONDITIONS
    concurrency: int = DEFAULT_CONCURRENCY

    @property
    def arm_budget(self) -> float:
        """Return one arm's share of the budget (the 2x stop rule's base).

        The share is ``budget_usd / len(conditions)``.  The pilot pinned it at a
        flat $3 because its own budget was $12, and that ceiling then capped
        every later batch's arm at $6 too: a $40 panel would have stopped OFF
        after 52 of 160 cells and reported a third of the panel.  A cell is
        already capped by §7 (20 completions, 600 s), so the arm share, not a
        constant, is the budget's own shape.
        """
        return self.budget_usd / len(self.conditions)


def _load_json(path: Path) -> dict[str, Any] | None:
    """Read a JSON mapping, ``None`` when the file is absent."""
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else None


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write a JSON mapping atomically enough for a resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _fresh(path: Path) -> None:
    """Remove a directory if it is there, so a cell always starts clean."""
    if path.exists():
        shutil.rmtree(path)


def run_one(
    plan: CellPlan,
    question: bridge_corpus.BridgeQuestion,
    *,
    config: BatchConfig,
    mined_rows: Sequence[mining.MinedRow],
) -> tuple[CellRecord, str | None]:
    """Launch one cell and return its record and its final answer text.

    Args:
        plan: The cell to launch.
        question: Its panel question.
        config: The batch's settings.
        mined_rows: The chat's mined rows (for the gold-delivery tripwire).

    Returns:
        The :class:`CellRecord` and the final answer (``None`` when the cell
        produced none).  The answer is returned, never written into the
        record: the record is report material.
    """
    store: Path | None = None
    files: dict[str, Any] = {}
    arm: dict[str, Any] = {}
    # The launcher stages its own copy at ``<run>-store``; the arm store must
    # live beside that, never on it.
    store_dir = plan.run_dir.with_name(plan.run_dir.name + "-arm-store")
    files_dir = plan.run_dir.with_name(plan.run_dir.name + "-files")
    _fresh(store_dir)
    _fresh(files_dir)
    workspace = "empty"
    history_source: Path | None = None
    try:
        if plan.condition == "on":
            arm = bridge_arms.chat_store(
                config.mine_store, chat=plan.chat, dest_dir=store_dir
            )
            store = Path(str(arm["store"]))
        elif plan.condition == "files":
            staged = bridge_arms.stage_files_arm(
                plan.chat, beam_dir=config.beam_dir, staging_dir=files_dir
            )
            files = staged.to_dict()
            workspace = bridge_arms.FILES_DIRNAME
            history_source = Path(staged.directory)
        spec = RunSpec(
            model=config.model,
            task_id=plan.question_id.replace(":", "-"),
            condition=plan.condition,
            prompt=question.prompt(),
            run_dir=plan.run_dir,
            thinking=config.thinking,
            arm="on-brief",
            workspace=workspace,
            history_source=None if history_source is None else str(history_source),
            max_completions=config.max_completions,
            timeout_s=config.timeout_s,
            isolation=config.isolation,
        )
        result = run_cell(
            spec,
            agent_dir=default_agent_dir(),
            store_source=store,
            loci_command="loci" if plan.condition == "on" else None,
            isolation=config.isolation,
        )
    finally:
        _fresh(files_dir)
        _fresh(store_dir)
    metrics = cell_metrics(result.run_json)
    codes = tuple(str(item.get("code", "")) for item in result.violations)
    hard = tuple(code for code in codes if violation_class(code) == "hard")
    soft = tuple(code for code in codes if violation_class(code) == "soft")
    briefed = _briefed_ids(result.run_json)
    if plan.condition == "on":
        delivered = bridge_arms.on_gold_briefed(
            briefed, rows=mined_rows, gold_ids=question.gold_ids
        )
    elif plan.condition == "files":
        delivered = bridge_arms.files_gold_delivered(
            plan.chat, beam_dir=config.beam_dir, gold_ids=question.gold_ids
        )
    else:
        delivered = False
    record = CellRecord(
        question_id=plan.question_id,
        chat=plan.chat,
        ability=plan.ability,
        condition=plan.condition,
        valid=result.valid and not hard,
        metrics=metrics,
        violations=codes,
        hard=hard,
        soft=soft,
        gold_delivered=delivered,
        store_audit=store_audit(result.run_json),
        arm={"files": files} if files else arm,
    )
    answer = metrics.get("final_text")
    return record, answer if isinstance(answer, str) else None


def _briefed_ids(run_json: Mapping[str, Any]) -> tuple[str, ...]:
    """Return the ids the ON arm's briefing delivered (empty for other arms)."""
    post = run_json.get("post_run")
    record = post.get("record") if isinstance(post, Mapping) else None
    briefed = record.get("briefed_ids") if isinstance(record, Mapping) else None
    if not isinstance(briefed, list):
        return ()
    return tuple(str(value) for value in briefed)


def run_batch(config: BatchConfig) -> dict[str, Any]:
    """Run (or resume) every cell of one bridge batch and write its artifacts.

    The cells run through a bounded pool of ``config.concurrency`` workers
    (one when the plan calls for the serial slice), each cell in its own run
    directory and container.  A result is recorded and the summary rewritten
    as soon as its cell settles, under a lock, so a killed batch resumes from
    the last settled cell at either width.

    Returns:
        The batch summary that is also written to ``summary.json``.

    Raises:
        BridgeError: The pool width is impossible, or the reader model has no
            §9 price row (an unpriced arm could never trip the cost stop).
    """
    if config.concurrency < 1:
        raise BridgeError(f"concurrency must be at least 1, not {config.concurrency}")
    try:
        bridge_judge.require_price(config.model)
    except bridge_judge.JudgeError as error:
        raise BridgeError(str(error)) from error
    panel = bridge_corpus.load_panel(config.panel_path)
    manifest = bridge_arms.load_manifest(config.mine_store.parent / "manifest.json")
    questions = (
        panel.questions if config.limit is None else panel.questions[: config.limit]
    )
    config.batch_dir.mkdir(parents=True, exist_ok=True)
    summary_path = config.batch_dir / SUMMARY_NAME
    existing = _load_json(summary_path) or {}
    cells: dict[str, dict[str, Any]] = {
        str(cell["key"]): dict(cell)
        for cell in existing.get("cells", [])
        if "key" in cell
    }
    answers: dict[str, str] = dict(existing.get("answers", {}))
    spend: dict[str, float] = {
        str(key): float(value)
        for key, value in existing.get("spend_usd_by_arm", {}).items()
        if isinstance(value, (int, float))
    }
    stopped: set[str] = set(existing.get("cost_stopped", []))
    plans = plan_cells(
        questions, batch_dir=config.batch_dir, model=config.model, seed=config.seed
    )
    plans = tuple(plan for plan in plans if plan.condition in config.conditions)
    queue = [
        plan for plan in plans if f"{plan.question_id}|{plan.condition}" not in cells
    ]
    lock = threading.Lock()

    def save(record: CellRecord, answer: str | None) -> None:
        """Record one settled cell and rewrite the summary under the lock."""
        with lock:
            key = f"{record.question_id}|{record.condition}"
            cells[key] = {**record.to_dict(), "key": key}
            if answer is not None:
                answers[key] = answer
            cost = _priced(config.model, record.metrics)
            if cost is not None:
                spend[record.condition] = spend.get(record.condition, 0.0) + cost
            summary = _summary(
                config, panel, list(cells.values()), spend, sorted(stopped)
            )
            summary["answers"] = answers
            _write_json(summary_path, summary)

    def launch(plan: CellPlan) -> tuple[CellRecord, str | None]:
        """Launch one planned cell (each worker calls this once)."""
        return run_one(
            plan,
            panel.by_id(plan.question_id),
            config=config,
            mined_rows=bridge_arms.mined_rows(manifest, plan.chat),
        )

    def admissible(plan: CellPlan) -> bool:
        """Return whether a cell may start: its arm is neither stopped nor over."""
        with lock:
            if plan.condition in stopped:
                return False
            if spend.get(plan.condition, 0.0) <= (config.arm_budget * COST_STOP_FACTOR):
                return True
            stopped.add(plan.condition)
            return False

    workers = min(config.concurrency, len(queue)) or 1
    if workers == 1:
        for plan in queue:
            if admissible(plan):
                save(*launch(plan))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            running: dict[Future[tuple[CellRecord, str | None]], CellPlan] = {}
            while queue or running:
                while queue and len(running) < workers:
                    plan = queue.pop(0)
                    if admissible(plan):
                        running[pool.submit(launch, plan)] = plan
                if not running:
                    break
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in done:
                    running.pop(future)
                    save(*future.result())
    summary = _summary(config, panel, list(cells.values()), spend, sorted(stopped))
    summary["answers"] = answers
    _write_json(summary_path, summary)
    return summary


def _summary(
    config: BatchConfig,
    panel: bridge_corpus.Panel,
    cells: Sequence[Mapping[str, Any]],
    spend: Mapping[str, float],
    stopped: Sequence[str],
) -> dict[str, Any]:
    """Build the batch summary document (no answer text outside ``answers``)."""
    return {
        "schema": SUMMARY_SCHEMA,
        "batch": config.batch_dir.name,
        "batch_dir": str(config.batch_dir),
        "model": config.model,
        "thinking": config.thinking,
        "seed": config.seed,
        "beam_ref": "b2da22eac88bb0874c64665f13457eb99835774a",
        "panel_sha256": panel.sha256,
        "panel_size": len(panel.questions),
        "mining_manifest": str(config.mine_store.parent / "manifest.json"),
        "max_completions": config.max_completions,
        "timeout_s": config.timeout_s,
        "budget_usd": config.budget_usd,
        "arm_budget_usd": config.arm_budget,
        "concurrency": config.concurrency,
        "wall_clock_note": (
            "cells run through a bounded pool of the recorded width; wall-clock"
            " figures are not comparable with a serial batch's"
        ),
        "cost_stopped": list(stopped),
        "spend_usd_by_arm": {key: round(value, 4) for key, value in spend.items()},
        "cells": [dict(cell) for cell in cells],
    }


def grade_batch(
    summary: Mapping[str, Any],
    *,
    panel_path: Path,
    judge: bridge_judge.Judge,
    agreement_model: bridge_judge.Judge | None = None,
    seed: int = bridge_judge.DEFAULT_AGREEMENT_SEED,
    progress_dir: Path | None = None,
    progress_path: Path | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    """Grade a batch's answers blind, then re-grade a seeded sub-sample.

    Args:
        summary: The batch summary (with its ``answers`` mapping).
        panel_path: The panel artifact.
        judge: The primary grader (glm-5.4, temperature 0).
        agreement_model: The second grader (gemma4:31b); ``None`` skips it.
        seed: Agreement sample seed.
        progress_dir: Where the resume files live (default: the summary's own
            directory, so a graded batch keeps its progress beside it).
        progress_path: Explicit resume file; wins over ``progress_dir``.
        workers: Grading calls in flight at once (default 1, the serial pass).

    Returns:
        The grades document: rows, agreement and the graders' own cost.

    Raises:
        BridgeError: ``workers`` is below 1.
    """
    if workers < 1:
        raise BridgeError(f"workers must be at least 1, not {workers}")
    panel = bridge_corpus.load_panel(panel_path)
    by_id = {question.question_id: question for question in panel.questions}
    answers = summary.get("answers", {})
    cells: list[bridge_judge.AnswerCell] = []
    for cell in summary.get("cells", []):
        key = str(cell.get("key", ""))
        question_id, _, condition = key.partition("|")
        cells.append(
            bridge_judge.AnswerCell(
                task_id=question_id,
                condition=condition,
                question_id=question_id,
                candidate=answers.get(key),
            )
        )
    root = progress_dir or Path(str(summary.get("batch_dir", ".")))
    progress = progress_path or root / "grades-progress.jsonl"
    rows = bridge_judge.grade_batch(
        cells, panel=by_id, judge=judge, progress=progress, workers=workers
    )
    agreement: dict[str, Any] = {"answers": 0, "agree": 0, "rate": None}
    if agreement_model is not None:
        # The agreement sample is the grader's reproducibility check, so a cell
        # scored mechanically (no final answer, no model call) cannot be in it:
        # two identical mechanical zeros would count as the graders agreeing.
        judged = [row for row in rows if row.model != bridge_judge.NO_ANSWER]
        keys = bridge_judge.agreement_sample(
            [row.task_id + "|" + row.condition for row in judged], seed=seed
        )
        picked = {
            (row.task_id, row.condition): bridge_judge.AnswerCell(
                task_id=row.task_id,
                condition=row.condition,
                question_id=row.task_id,
                candidate=answers.get(f"{row.task_id}|{row.condition}"),
            )
            for row in judged
            if f"{row.task_id}|{row.condition}" in keys
        }
        second_rows = bridge_judge.grade_batch(
            list(picked.values()),
            panel=by_id,
            judge=agreement_model,
            progress=progress.with_name("grades-agreement-progress.jsonl"),
            workers=workers,
        )
        primary = {
            (row.task_id, row.condition): bridge_judge.Verdict(
                row.score,
                row.abstained,
                row.hallucinated,
                row.rubric_hit,
                row.rubric_total,
            )
            for row in rows
        }
        second = {
            (row.task_id, row.condition): bridge_judge.Verdict(
                row.score,
                row.abstained,
                row.hallucinated,
                row.rubric_hit,
                row.rubric_total,
            )
            for row in second_rows
        }
        agreement = bridge_judge.agreement_rate(primary, second)
        agreement["model"] = agreement_model.model
    primary_usage = getattr(judge, "usage", bridge_judge.Usage())
    return {
        "schema": "eval-bridge/grades/1",
        "panel_sha256": panel.sha256,
        "grader": judge.model,
        "rubric_sha256": bridge_judge.JUDGE_RUBRIC_SHA256,
        "rows": [row.to_dict() for row in rows],
        "agreement": agreement,
        "grader_usage": {
            "primary": primary_usage.to_dict(),
            "cost_usd": bridge_judge.estimate_cost(
                judge.model.rsplit("/", 1)[-1], primary_usage
            ),
        },
        "deviations": [
            "A cell with no final answer is scored 0 with note no_final_answer and"
            " no grader call (§2: a malformed final answer is unsuccessful).",
            "id_hit is BEAM's source_chat_ids tripwire as a string test and is"
            " reported beside the verdict, never inside the score; BEAM mixes"
            " message ids and session indices in that field, so a hit is a lower"
            " bound on gold-evidence mention.",
            "Grader cost is an upper-bound estimate from the §9 price rows with"
            " the cache-read discount reported, never applied.",
        ],
    }


def _config_from_args(args: argparse.Namespace) -> BatchConfig:
    """Build a :class:`BatchConfig` from parsed CLI arguments."""
    batch_dir = (
        Path(args.batch_dir)
        if args.batch_dir
        else default_batch_dir(args.batch_id or "beam-bridge")
    )
    return BatchConfig(
        batch_dir=batch_dir,
        beam_dir=Path(args.beam_dir),
        panel_path=Path(args.panel),
        mine_store=Path(args.mine_store),
        model=args.model,
        thinking=args.thinking,
        seed=args.seed,
        max_completions=args.max_completions,
        timeout_s=args.timeout_s,
        budget_usd=args.budget_usd,
        isolation=args.isolation,
        limit=args.limit,
        concurrency=args.concurrency,
    )


def _build_parser() -> argparse.ArgumentParser:
    """Return the bridge driver's argument parser."""
    parser = argparse.ArgumentParser(description="BEAM bridge driver")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run (or resume) a bridge batch")
    run.add_argument("--model", default=DEFAULT_MODEL)
    run.add_argument("--thinking", default=DEFAULT_THINKING)
    run.add_argument("--seed", type=int, default=DEFAULT_SEED)
    run.add_argument("--limit", type=int, default=None)
    run.add_argument("--batch-id", default=None)
    run.add_argument("--batch-dir", default=None)
    run.add_argument("--beam-dir", default=str(beam.DEFAULT_DATA_DIR))
    run.add_argument("--panel", default=str(bridge_corpus.DEFAULT_PANEL_PATH))
    run.add_argument(
        "--mine-store", default=str(mining.DEFAULT_MINE_DIR / "store" / "mem-core.db")
    )
    run.add_argument("--max-completions", type=int, default=MAX_COMPLETIONS)
    run.add_argument("--timeout-s", type=float, default=TIMEOUT_S)
    run.add_argument("--budget-usd", type=float, default=DEFAULT_BUDGET_USD)
    run.add_argument("--isolation", default="auto")
    run.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help="cells in flight at once (default 1: the serial slice)",
    )
    grade = sub.add_parser("grade", help="grade a finished batch blind")
    grade.add_argument("--summary", required=True)
    grade.add_argument("--panel", default=str(bridge_corpus.DEFAULT_PANEL_PATH))
    grade.add_argument("--out", default=None)
    grade.add_argument("--no-agreement", action="store_true")
    grade.add_argument(
        "--workers",
        type=int,
        default=1,
        help="grading calls in flight at once (default 1: the serial pass)",
    )
    grade.add_argument(
        "--resume",
        default=None,
        help=(
            "JSONL of finished rows to skip and extend (default:"
            " <summary dir>/grades-progress.jsonl)"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: ``run`` a batch or ``grade`` it."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        summary = run_batch(_config_from_args(args))
        print(
            json.dumps({k: v for k, v in summary.items() if k != "answers"}, indent=2)
        )
        return 0
    summary_path = Path(args.summary)
    loaded = _load_json(summary_path)
    if loaded is None:
        raise BridgeError(f"summary not found: {summary_path}")
    judge = bridge_judge.OllamaJudge()
    agreement = (
        None
        if args.no_agreement
        else bridge_judge.OllamaJudge(model=bridge_judge.AGREEMENT_MODEL)
    )
    grades = grade_batch(
        loaded,
        panel_path=Path(args.panel),
        judge=judge,
        agreement_model=agreement,
        progress_dir=summary_path.parent,
        progress_path=None if args.resume is None else Path(args.resume),
        workers=args.workers,
    )
    out = Path(args.out) if args.out else summary_path.parent / GRADES_NAME
    _write_json(out, grades)
    print(json.dumps({k: v for k, v in grades.items() if k != "rows"}, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
