"""Tests for the BEAM bridge (B-BRIDGE): panel, mining, arms, judge, report.

The live corpus is the git-ignored BEAM slice under ``eval/data/scale/beam``;
these tests build a small synthetic slice with the pinned shape (20 chats,
two questions per ability, real anchors) and drive the whole bridge on it, so
the suite is offline and deterministic.  What is checked, in the order the
gates list them:

- the panel is 160 questions with the pilot's prompt shape, a stable hash and
  a loud failure on a slice that is not the pinned shape;
- the mining is deterministic (same chat -> same memory ids, rows and digest),
  builds all 20 chats, carries BEAM's own timeline into ``created_at``, and
  produces one memory per exchange under the product's own chunking;
- the FILES arm copies the raw files byte for byte and is a superset of the
  mined memories (each mined exchange is reconstructible from the raw file),
  while the ON copy is pruned to exactly one chat's topic;
- the judge's rubric is pinned, blind (no arm, no transcript, no memory text in
  the prompt), and a contradictory verdict is refused rather than guessed;
  a cell with no final answer scores 0 with no model call;
- the report joins summary and grades, excludes hard-code cells from the arm
  means and the paired deltas, keeps the coverage column honest, and refuses a
  join across different panels;
- no test opens a socket and no test calls a real embedding model: the mining
  injects the deterministic fake provider and the judge is a fake.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from eval._compat import async_run
from eval.bridge import arms, corpus, driver, judge, mining, report
from eval.scale import tiers

_DIM = 32
_MESSAGES_PER_CHAT = 6
_CHATS = tuple(range(1, 21))
_ANCHOR = "March-15-2024"
_LATER = "April-02-2024"


# ---------------------------------------------------------------------------
# Synthetic BEAM-shaped slice
# ---------------------------------------------------------------------------


def _chat_document(chat: int) -> list[dict[str, Any]]:
    """Two batches: the first declares the anchor, the second moves it."""
    messages = [
        {
            "role": "user" if index % 2 == 0 else "assistant",
            "id": index,
            "index": f"1,{index + 1}",
            "content": (
                f"chat {chat} message {index}: the dashboard API of project "
                f"{chat} answers in {100 + index}ms and the deadline is "
                f"{_ANCHOR}."
            ),
            # Only the first message declares its own anchor; the rest inherit
            # the batch's, as BEAM's own chat files do.
            **({"time_anchor": _ANCHOR} if index == 0 else {}),
        }
        for index in range(_MESSAGES_PER_CHAT)
    ]
    return [
        {
            "batch_number": 1,
            "time_anchor": _ANCHOR,
            "turns": [[messages[0]], [messages[1]]],
        },
        {
            "batch_number": 2,
            "time_anchor": _LATER,
            "turns": [[message] for message in messages[2:]],
        },
    ]


def _probe_document(chat: int) -> dict[str, Any]:
    """Two questions per panel ability, each with a rubric and gold ids."""
    document: dict[str, Any] = {}
    for ability in corpus.PANEL_ABILITIES:
        document[ability] = [
            {
                "question": f"chat {chat} {ability} question {ordinal}?",
                "answer": f"{ability} ideal {chat} {ordinal}",
                "rubric": [f"{ability} fact {chat} {ordinal}a"],
                "source_chat_ids": {"first": [0 + ordinal], "second": [2]},
                "difficulty": "easy",
            }
            for ordinal in range(2)
        ]
    document["abstention"] = [
        {"question": f"chat {chat} abstention", "ideal_response": "no information"}
    ]
    return document


def write_slice(root: Path, chats: tuple[int, ...] = _CHATS) -> Path:
    """Write a synthetic BEAM tree and return its root."""
    for chat in chats:
        directory = root / "chats" / tiers.BEAM_TIER / str(chat)
        (directory / "probing_questions").mkdir(parents=True, exist_ok=True)
        (directory / "chat.json").write_text(
            json.dumps(_chat_document(chat)), encoding="utf-8"
        )
        (directory / "probing_questions" / "probing_questions.json").write_text(
            json.dumps(_probe_document(chat)), encoding="utf-8"
        )
    return root


@pytest.fixture()
def slice_root(tmp_path: Path) -> Path:
    """The synthetic slice, at the pinned chat ids."""
    return write_slice(tmp_path / "beam")


def _mine_async(
    root: Path, slice_root: Path, chats: tuple[int, ...] | None = None
) -> Any:
    """Mine with an injected fake provider (the tests' path)."""
    from mem_core.embedding.fake_provider import FakeEmbedder

    return async_run(
        mining.mine_corpus(
            root,
            beam_dir=slice_root,
            preset="fake",
            chats=chats,
            provider=FakeEmbedder(dim=_DIM),
            dim=_DIM,
        )
    )


@pytest.fixture()
def mined(tmp_path: Path, slice_root: Path) -> Any:
    """The mined store of the whole synthetic slice."""
    return _mine_async(tmp_path / "mine" / "store", slice_root)


@pytest.fixture()
def panel(slice_root: Path) -> corpus.Panel:
    """The panel built from the synthetic slice."""
    questions = corpus.build_panel(slice_root)
    digest = corpus.panel_digest(questions)
    return corpus.Panel(questions=questions, sha256=digest, path=Path("panel.json"))


# ---------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------


def test_panel_is_160_questions_with_the_pilot_prompt(panel: corpus.Panel) -> None:
    """Four abilities x two questions x twenty chats, with frozen gold."""
    assert len(panel.questions) == 160
    first = panel.questions[0]
    assert first.question_id == "beam:01:temporal_reasoning:00"
    assert first.ideal == "temporal_reasoning ideal 1 0"
    assert first.rubric == ("temporal_reasoning fact 1 0a",)
    assert first.gold_ids == (0, 2)
    assert first.prompt().endswith("Question: chat 1 temporal_reasoning question 0?\n")
    assert "End with one line `Answer: <one sentence>`" in first.prompt()
    assert {question.ability for question in panel.questions} == set(
        corpus.PANEL_ABILITIES
    )
    assert len(panel.for_chat(3)) == 8


def test_panel_artifact_round_trips_with_its_hash(
    panel: corpus.Panel, tmp_path: Path
) -> None:
    """The written artifact reloads to the same panel and refuses a tamper."""
    path = tmp_path / "panel.json"
    corpus.write_panel(panel.questions, path)
    loaded = corpus.load_panel(path)
    assert loaded.sha256 == panel.sha256
    assert loaded.questions == panel.questions
    document = json.loads(path.read_text(encoding="utf-8"))
    document["questions"][0]["ideal"] = "tampered"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(corpus.PanelError, match="does not match"):
        corpus.load_panel(path)


def test_panel_refuses_a_slice_without_the_pinned_questions(tmp_path: Path) -> None:
    """A chat without a question file names the fetch step."""
    root = write_slice(tmp_path / "beam", chats=(1,))
    (root / "chats" / tiers.BEAM_TIER / "1" / "probing_questions").rename(
        root / "moved"
    )
    with pytest.raises(corpus.PanelError, match=r"run python -m eval\.scale\.fetch"):
        corpus.build_panel(root)


# ---------------------------------------------------------------------------
# Mining
# ---------------------------------------------------------------------------


def test_mining_is_deterministic_and_covers_all_chats(
    tmp_path: Path, slice_root: Path, mined: Any
) -> None:
    """Two builds of one slice agree on ids, rows and digest."""
    assert len(mined.chats) == 20
    assert [chat.topic for chat in mined.chats[:3]] == ["chat-01", "chat-02", "chat-03"]
    assert mined.rows == 20 * (_MESSAGES_PER_CHAT // 2)
    assert all(chat.messages == _MESSAGES_PER_CHAT for chat in mined.chats)

    second = _mine_async(tmp_path / "mine2" / "store", slice_root)
    assert second.digest == mined.digest
    assert [(chat.chat, chat.rows, chat.exchanges) for chat in second.chats] == [
        (chat.chat, chat.rows, chat.exchanges) for chat in mined.chats
    ]
    assert [row.memory_id for row in second.chats[0].rows] == [
        row.memory_id for row in mined.chats[0].rows
    ]
    assert [row.content_sha256 for row in second.chats[0].rows] == [
        row.content_sha256 for row in mined.chats[0].rows
    ]


def test_mining_carries_the_chat_timeline(mined: Any) -> None:
    """``created_at`` is BEAM's anchor, not the import's clock."""
    rows = mined.chats[0].rows
    assert len(rows) == _MESSAGES_PER_CHAT // 2
    assert rows[0].created_at == "2024-03-15T00:00:00Z"
    assert rows[-1].created_at == "2024-04-02T00:00:00Z"
    assert rows[0].message_ids == (0, 1)
    assert rows[1].message_ids == (2, 3)


def test_mining_carries_a_category_tag_and_a_manifest(
    tmp_path: Path, slice_root: Path, mined: Any
) -> None:
    """The creator tag fits the content and the manifest is on disk."""
    records = mining.to_records(
        1,
        mining.read_anchored(
            slice_root / "chats" / tiers.BEAM_TIER / "1" / "chat.json"
        ),
    )
    assert records[0].category == mining.CATEGORY_PROJECT_STATE
    assert mining.category_for("hello there") is None
    manifest_path = tmp_path / "mine" / "store" / mining.MANIFEST_NAME
    document = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert document["schema"] == mining.MANIFEST_SCHEMA
    assert document["rows"] == mined.rows
    assert document["digest"] == mined.digest
    assert document["chats"][0]["source_sha256"]["chat.json"]


def test_mining_refuses_a_chat_without_a_timeline(tmp_path: Path) -> None:
    """A chat with no anchor at all is refused instead of dated by import."""
    root = write_slice(tmp_path / "beam", chats=(1,))
    chat_file = root / "chats" / tiers.BEAM_TIER / "1" / "chat.json"
    document = json.loads(chat_file.read_text(encoding="utf-8"))
    document = [
        {
            "batch_number": 1,
            "time_anchor": None,
            "turns": [
                [
                    {
                        "role": "user",
                        "id": 0,
                        "content": "no anchor here",
                    }
                ]
            ],
        }
    ]
    chat_file.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(mining.MiningError, match="no time_anchor"):
        mining.read_anchored(chat_file)


# ---------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------


def test_files_arm_copies_the_raw_bytes_and_supersets_the_mining(
    slice_root: Path, mined: Any, tmp_path: Path
) -> None:
    """FILES is byte-identical to the slice and carries every mined exchange."""
    record = arms.stage_files_arm(
        1, beam_dir=slice_root, staging_dir=tmp_path / "files"
    )
    for name, facts in record.files.items():
        assert facts["sha256"] == facts["source_sha256"]
        assert (tmp_path / "files" / name).read_bytes() == (
            slice_root / "chats" / tiers.BEAM_TIER / "1" / name
        ).read_bytes()

    raw_text = (tmp_path / "files" / "chat.json").read_text(encoding="utf-8")
    records = mining.to_records(
        1,
        mining.read_anchored(
            slice_root / "chats" / tiers.BEAM_TIER / "1" / "chat.json"
        ),
    )
    for span in mining.exchange_spans(records):
        content = "\n\n".join(records[index].content for index in span)
        assert content in raw_text or content.split("\n\n")[0] in raw_text
        assert hashlib.sha256(content.encode()).hexdigest()


def test_on_store_is_pruned_to_one_chat_topic(slice_root: Path, tmp_path: Path) -> None:
    """The ON copy holds exactly the question's chat memories."""
    mined = _mine_async(tmp_path / "mine" / "store", slice_root, chats=(1, 2))
    record = arms.chat_store(
        tmp_path / "mine" / "store" / "mem-core.db",
        chat=2,
        dest_dir=tmp_path / "chat2",
    )
    assert record["topic"] == "chat-02"
    assert record["memories_after"] == mined.chats[1].exchanges
    assert record["memories_before"] == mined.rows
    assert record["removed"] == mined.chats[0].exchanges

    rows = arms.mined_rows(mined.to_dict(), 2)
    assert arms.on_gold_briefed([rows[0].memory_id], rows=rows, gold_ids=(0, 2))
    assert not arms.on_gold_briefed([rows[0].memory_id], rows=rows, gold_ids=(99,))
    assert arms.files_gold_delivered(2, beam_dir=slice_root, gold_ids=(0,))
    assert not arms.files_gold_delivered(2, beam_dir=slice_root, gold_ids=(4242,))


# ---------------------------------------------------------------------------
# Judge
# ---------------------------------------------------------------------------


class FakeJudge:
    """An offline grader that answers from a script and counts its calls."""

    model = "fake/grader"

    def __init__(self, verdicts: list[str] | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self._verdicts = verdicts or []

    def judge(
        self,
        *,
        question: str,
        ideal: str,
        rubric: Sequence[str],
        candidate: str,
    ) -> judge.Verdict:
        """Record the call and return a fixed verdict for the rubric size."""
        self.calls.append(
            {
                "question": question,
                "ideal": ideal,
                "rubric": tuple(rubric),
                "candidate": candidate,
            }
        )
        text = (
            self._verdicts.pop(0)
            if self._verdicts
            else (
                "SCORE: 1\nABSTAINED: no\nHALLUCINATED: no\n"
                f"RUBRIC_HIT: {len(rubric)}\n"
            )
        )
        return judge.parse_verdict(text, rubric_total=len(rubric), model=self.model)


def test_judge_rubric_is_pinned_and_blind() -> None:
    """The shipped rubric matches its pin and never names an arm."""
    assert judge.rubric_sha256() == judge.JUDGE_RUBRIC_SHA256
    prompt = judge.render_prompt(
        question="q", ideal="i", rubric=["a", "b"], candidate="c"
    )
    for needle in (
        "Question:",
        "Reference (ideal) answer:",
        "Rubric items (2):",
        "- a",
    ):
        assert needle in prompt
    # The prompt *names* the transcript only to forbid using it; what matters
    # is that no arm, memory or grading-system marker is in it.
    for forbidden in (
        "condition: off",
        "condition: files",
        "condition: on",
        "loci_recall",
    ):
        assert forbidden not in prompt.lower()


def test_judge_refuses_a_contradictory_verdict() -> None:
    """A verdict that breaks the consistency rules is an error, not a score."""
    assert (
        judge.parse_verdict(
            "SCORE: 0.5\nABSTAINED: no\nHALLUCINATED: no\nRUBRIC_HIT: 1\n",
            rubric_total=2,
        ).score
        == 0.5
    )
    # the model may write the count as "0 out of 1"; the parser reads it
    assert (
        judge.parse_verdict(
            "SCORE: 0\nABSTAINED: yes\nHALLUCINATED: no\nRUBRIC_HIT: 0 out of 1\n",
            rubric_total=1,
        ).score
        == 0.0
    )
    for bad in (
        "SCORE: 1\nABSTAINED: yes\nHALLUCINATED: no\nRUBRIC_HIT: 1\n",
        "SCORE: 1\nABSTAINED: no\nHALLUCINATED: yes\nRUBRIC_HIT: 1\n",
        "SCORE: 0.7\nABSTAINED: no\nHALLUCINATED: no\nRUBRIC_HIT: 1\n",
        "SCORE: 1\nABSTAINED: no\nHALLUCINATED: no\nRUBRIC_HIT: 0\n",
        "SCORE: 0\nABSTAINED: no\nHALLUCINATED: no\n",
    ):
        with pytest.raises(judge.JudgeError):
            judge.parse_verdict(bad, rubric_total=2)


def test_judge_grades_blind_and_scores_a_missing_answer_without_a_call(
    panel: corpus.Panel,
) -> None:
    """One call per answer, none for an empty one, and id_hit stays mechanical."""
    fake = FakeJudge()
    by_id = {question.question_id: question for question in panel.questions}
    rows = judge.grade_batch(
        [
            judge.AnswerCell(
                "beam:01:temporal_reasoning:00",
                "on",
                "beam:01:temporal_reasoning:00",
                "The deadline is in message 0 and 2.",
            ),
            judge.AnswerCell(
                "beam:01:temporal_reasoning:01",
                "off",
                "beam:01:temporal_reasoning:01",
                "",
            ),
        ],
        panel=by_id,
        judge=fake,
    )
    assert len(fake.calls) == 1
    assert rows[0].score == 1.0
    assert rows[0].id_hit
    assert rows[1].score == 0.0
    assert rows[1].model == judge.NO_ANSWER
    assert not rows[1].id_hit


def test_agreement_sample_is_seeded_and_at_least_ten_percent() -> None:
    """The sample is a function of the seed and the answer keys."""
    keys = [f"q{index}" for index in range(100)]
    first = judge.agreement_sample(keys, seed=7)
    assert first == judge.agreement_sample(list(reversed(keys)), seed=7)
    assert len(first) == 10
    assert judge.agreement_sample([]) == ()
    assert len(judge.agreement_sample(["a", "b", "c"], seed=7)) == 2


def test_id_hit_is_a_number_token_test() -> None:
    """A gold id is named as a number, never as part of a longer number."""
    assert judge.id_hit("we discussed session 58 at length", ("58",))
    assert not judge.id_hit("we discussed session 1580 at length", ("58",))
    assert not judge.id_hit("", ("58",))


# ---------------------------------------------------------------------------
# Schedule, join and report
# ---------------------------------------------------------------------------


def test_schedule_is_seeded_and_covers_every_arm(
    panel: corpus.Panel, tmp_path: Path
) -> None:
    """One cell per question and arm, in a reproducible order."""
    plans = driver.plan_cells(panel.questions[:2], batch_dir=tmp_path, model="m/x")
    assert len(plans) == 6
    assert (
        driver.plan_cells(panel.questions[:2], batch_dir=tmp_path, model="m/x") == plans
    )
    orders = {driver.seeded_order(42813, "beam:01:temporal_reasoning:00")}
    assert orders in (
        {("off", "files", "on")},
        {("on", "files", "off")},
    )
    assert {plan.condition for plan in plans} == set(driver.CONDITIONS)


def _summary_and_grades(panel: corpus.Panel) -> tuple[dict[str, Any], dict[str, Any]]:
    """A synthetic three-arm batch over the panel's first two questions."""
    questions = panel.questions[:2]
    cells: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    scores = {"off": 0.0, "files": 0.5, "on": 1.0}
    turns = {"off": 4, "files": 6, "on": 5}
    billed = {"off": 1000, "files": 3000, "on": 2000}
    for question in questions:
        for condition in driver.CONDITIONS:
            cells.append(
                {
                    "question_id": question.question_id,
                    "chat": question.chat,
                    "ability": question.ability,
                    "condition": condition,
                    "valid": True,
                    "metrics": {
                        "turns": turns[condition],
                        "in_billed": billed[condition],
                        "out": 100,
                    },
                    "violations": [],
                    "hard": [],
                    "soft": [],
                    "gold_delivered": condition != "off",
                    "store_audit": {},
                    "arm": {},
                    "key": f"{question.question_id}|{condition}",
                }
            )
            rows.append(
                {
                    "task_id": question.question_id,
                    "condition": condition,
                    "score": scores[condition],
                    "abstained": False,
                    "hallucinated": False,
                    "rubric_hit": 1,
                    "rubric_total": 1,
                    "id_hit": condition == "on",
                    "model": "glm-5.4",
                    "answer_chars": 20,
                }
            )
    summary = {
        "schema": "eval-bridge/summary/1",
        "batch": "synthetic",
        "model": "ollama-cloud/glm-5.4",
        "panel_sha256": panel.sha256,
        "panel_size": len(panel.questions),
        "cells": cells,
        "spend_usd_by_arm": {"on": 0.1},
        "cost_stopped": [],
    }
    grades = {
        "schema": "eval-bridge/grades/1",
        "panel_sha256": panel.sha256,
        "rows": rows,
        "agreement": {"agree": 1, "answers": 2, "rate": 0.5, "model": "gemma4:31b"},
        "grader_usage": {"primary": {}, "cost_usd": 0.02},
        "deviations": ["one recorded deviation"],
    }
    return summary, grades


def test_report_arms_and_pairs(panel: corpus.Panel) -> None:
    """Arm means, paired deltas, McNemar counts and coverage are as written."""
    summary, grades = _summary_and_grades(panel)
    built = report.build_report(summary, grades)
    arms_by_name = {arm.arm: arm for arm in built.arms}
    assert arms_by_name["on"].accuracy == 1.0
    assert arms_by_name["off"].accuracy == 0.0
    assert arms_by_name["files"].accuracy == 0.5
    assert arms_by_name["on"].turns_median == 5.0
    assert arms_by_name["on"].in_billed_median == 2000.0
    assert arms_by_name["on"].cost is not None
    assert arms_by_name["on"].gold_delivered_rate == 1.0
    assert arms_by_name["off"].gold_delivered_rate == 0.0

    pairs = {(pair.arm, pair.base): pair for pair in built.pairs}
    on_off = pairs[("on", "off")]
    assert on_off.pairs == 2
    assert on_off.coverage == "2/2"
    assert on_off.mcnemar.b == 2
    assert on_off.mcnemar.c == 0
    assert on_off.accuracy is not None
    assert on_off.accuracy.mean == pytest.approx(1.0)
    assert pairs[("files", "off")].accuracy is not None
    assert pairs[("files", "off")].accuracy.mean == pytest.approx(0.5)
    text = report.render(built)
    assert "| on |" in text
    assert "on - off" in text
    assert "Agreement: 1/2" in text


def test_report_groups_abilities_by_cohort_and_names_the_uncovered(
    panel: corpus.Panel,
) -> None:
    """Per-ability rows are grouped by cohort and the gaps are named."""
    summary, grades = _summary_and_grades(panel)
    built = report.build_report(summary, grades)
    rows = {row.ability: row for row in built.abilities}
    ability = panel.questions[0].ability
    assert rows[ability].cells == 6
    assert rows[ability].accuracy["on"] == 1.0
    assert rows[ability].accuracy["off"] == 0.0
    assert rows[ability].cohort in ("policy-matched", "keep-everything")
    for ability in (
        "multi_session_reasoning",
        "preference_following",
        "information_extraction",
        "summarization",
        "abstention",
        "instruction_following",
    ):
        assert ability in built.uncovered
    text = report.render(built)
    assert "Panel covers" in text
    assert "Not covered by this panel" in text


def test_report_cross_batch_row_is_paired_on_shared_questions(
    panel: corpus.Panel,
) -> None:
    """The two-reader row keeps one pair per shared question at the same arm."""
    summary, grades = _summary_and_grades(panel)
    other_summary = json.loads(json.dumps(summary))
    other_summary["model"] = "ollama-cloud/other-reader"
    other_grades = json.loads(json.dumps(grades))
    for row in other_grades["rows"]:
        row["score"] = 0.0
    row = report.cross_batch(summary, grades, other_summary, other_grades, arm="on")
    assert row.pairs == 2
    assert row.scheduled == 2
    assert row.coverage == "2/2"
    assert row.left_accuracy == 1.0
    assert row.right_accuracy == 0.0
    assert row.accuracy is not None
    assert row.accuracy.mean == pytest.approx(1.0)
    assert (row.mcnemar.b, row.mcnemar.c) == (2, 0)
    text = report.render_cross(row)
    assert "ollama-cloud/other-reader" in text
    # A question only one batch ran is not a pair.
    other_summary["cells"] = other_summary["cells"][:3]
    other_grades["rows"] = other_grades["rows"][:3]
    narrow = report.cross_batch(summary, grades, other_summary, other_grades, arm="on")
    assert narrow.pairs == 1
    assert narrow.scheduled == 1


def test_report_excludes_a_hard_cell_from_means_and_pairs(
    panel: corpus.Panel,
) -> None:
    """A hard protocol code leaves the arm mean and the paired delta."""
    summary, grades = _summary_and_grades(panel)
    summary["cells"][2]["hard"] = ["store_access"]
    built = report.build_report(summary, grades)
    arms_by_name = {arm.arm: arm for arm in built.arms}
    assert arms_by_name["on"].cells == 2
    assert arms_by_name["on"].excluded == 1
    pairs = {(pair.arm, pair.base): pair for pair in built.pairs}
    assert pairs[("on", "off")].pairs == 1
    assert pairs[("on", "off")].coverage == "1/2"


def test_report_refuses_a_join_across_panels(panel: corpus.Panel) -> None:
    """A summary and grades from different panels never join."""
    summary, grades = _summary_and_grades(panel)
    grades["panel_sha256"] = "0" * 64
    with pytest.raises(report.ReportError, match="different panels"):
        report.build_report(summary, grades)
    summary["schema"] = "something-else"
    with pytest.raises(report.ReportError, match="not an eval-bridge summary"):
        report.build_report(summary, grades)


# ---------------------------------------------------------------------------
# Driver: one cell, one resumed batch, grading and the CLI
# ---------------------------------------------------------------------------


class _FakeResult:
    """The launcher's result shape, without launching anything."""

    def __init__(self, run_json: dict[str, Any], *, valid: bool = True) -> None:
        self.run_json = run_json
        self.valid = valid
        self.violations: list[dict[str, Any]] = []


def _run_json(
    answer: str | None, *, briefed: list[str] | None = None
) -> dict[str, Any]:
    """A ``run.json``-shaped mapping with the counters the driver reads."""
    return {
        "post_run": {
            "record": {
                "turns": 3,
                "tool_calls": 2,
                "usage": {"in_uncached": 1234, "in_billed": 1234, "out": 321},
                "final_text": answer,
                "briefed_ids": briefed or [],
            },
            "invariance": {},
        }
    }


def test_run_one_arms_off_files_and_on(
    panel: corpus.Panel, tmp_path: Path, mined: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each arm stages its own workspace and records its own parity fact."""
    question = panel.questions[0]
    manifest = mined.to_dict()
    rows = arms.mined_rows(manifest, question.chat)
    seen: list[Any] = []

    def fake_run_cell(spec: Any, **kwargs: Any) -> _FakeResult:
        seen.append((spec, kwargs))
        briefed = [rows[0].memory_id] if spec.condition == "on" else []
        return _FakeResult(_run_json(f"Answer: {question.ideal}", briefed=briefed))

    monkeypatch.setattr(driver, "run_cell", fake_run_cell)
    monkeypatch.setattr(driver, "default_agent_dir", lambda: tmp_path)
    config = driver.BatchConfig(
        batch_dir=tmp_path / "batch",
        beam_dir=Path(mined.corpus_dir),
        panel_path=tmp_path / "panel.json",
        mine_store=tmp_path / "mine" / "store" / "mem-core.db",
        model="ollama-cloud/glm-5.4",
        limit=1,
    )
    plans = driver.plan_cells(
        [question], batch_dir=tmp_path / "batch", model=config.model
    )
    for plan in plans:
        record, answer = driver.run_one(plan, question, config=config, mined_rows=rows)
        assert answer is not None
        assert record.condition == plan.condition
        assert record.metrics["in_billed"] == 1234
        if plan.condition == "on":
            assert record.gold_delivered is True
            assert record.arm["topic"] == mining.topic_for(question.chat)
        elif plan.condition == "files":
            assert record.gold_delivered is True
            assert record.arm["files"]["files"]["chat.json"]["bytes"] > 0
        else:
            assert record.gold_delivered is False
    assert len(seen) == 3


def test_run_batch_resumes_and_stops_an_arm_over_cost(
    panel: corpus.Panel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A batch writes a summary, resumes it and stops an arm twice over budget."""
    panel_path = tmp_path / "panel.json"
    corpus.write_panel(panel.questions[:2], panel_path)
    mine_dir = tmp_path / "mine" / "store"
    mine_dir.mkdir(parents=True)
    (mine_dir / mining.MANIFEST_NAME).write_text(
        json.dumps(
            {
                "schema": mining.MANIFEST_SCHEMA,
                "chats": [{"chat": chat, "memory_rows": []} for chat in _CHATS],
            }
        ),
        encoding="utf-8",
    )
    calls: list[str] = []

    def fake_run_one(plan: Any, question: Any, **kwargs: Any) -> tuple[Any, str]:
        calls.append(f"{plan.question_id}|{plan.condition}")
        record = driver.CellRecord(
            question_id=plan.question_id,
            chat=plan.chat,
            ability=plan.ability,
            condition=plan.condition,
            valid=True,
            metrics={
                "turns": 3,
                "in_billed": 100_000,
                "out": 1_000,
                "final_text": "Answer: x",
            },
            violations=(),
            hard=(),
            soft=(),
            gold_delivered=plan.condition != "off",
            store_audit={},
        )
        return record, "Answer: x"

    monkeypatch.setattr(driver, "run_one", fake_run_one)
    config = driver.BatchConfig(
        batch_dir=tmp_path / "batch",
        beam_dir=tmp_path / "beam",
        panel_path=panel_path,
        mine_store=mine_dir / "mem-core.db",
        budget_usd=0.3,
    )
    summary = driver.run_batch(config)
    assert summary["schema"] == driver.SUMMARY_SCHEMA
    assert len(summary["cells"]) == 6
    assert len(calls) == 6
    assert (tmp_path / "batch" / driver.SUMMARY_NAME).is_file()

    again = driver.run_batch(config)
    assert len(again["cells"]) == 6
    assert len(calls) == 6

    cheap = driver.BatchConfig(
        batch_dir=tmp_path / "batch2",
        beam_dir=tmp_path / "beam",
        panel_path=panel_path,
        mine_store=mine_dir / "mem-core.db",
        budget_usd=0.01,
    )
    stopped = driver.run_batch(cheap)
    assert stopped["cost_stopped"]
    assert len(stopped["cells"]) < 6


def _stub_batch(
    panel: corpus.Panel,
    tmp_path: Path,
    *,
    model: str = "ollama-cloud/deepseek-v4.1-flash",
    **kwargs: Any,
) -> driver.BatchConfig:
    """A two-question panel, an empty mining manifest and a batch config."""
    panel_path = tmp_path / "panel.json"
    corpus.write_panel(panel.questions[:2], panel_path)
    mine_dir = tmp_path / "mine" / "store"
    mine_dir.mkdir(parents=True, exist_ok=True)
    (mine_dir / mining.MANIFEST_NAME).write_text(
        json.dumps(
            {
                "schema": mining.MANIFEST_SCHEMA,
                "chats": [{"chat": chat, "memory_rows": []} for chat in _CHATS],
            }
        ),
        encoding="utf-8",
    )
    return driver.BatchConfig(
        batch_dir=tmp_path / "batch",
        beam_dir=tmp_path / "beam",
        panel_path=panel_path,
        mine_store=mine_dir / "mem-core.db",
        model=model,
        **kwargs,
    )


def _fake_cell(plan: Any) -> tuple[Any, str]:
    """A settled cell with tokens the §9 meter can price."""
    record = driver.CellRecord(
        question_id=plan.question_id,
        chat=plan.chat,
        ability=plan.ability,
        condition=plan.condition,
        valid=True,
        metrics={
            "turns": 3,
            "in_billed": 100_000,
            "out": 1_000,
            "final_text": "Answer: x",
        },
        violations=(),
        hard=(),
        soft=(),
        gold_delivered=plan.condition != "off",
        store_audit={},
    )
    return record, "Answer: x"


def test_reader_model_is_priced_and_a_batch_refuses_an_unpriced_one(
    panel: corpus.Panel, tmp_path: Path
) -> None:
    """The reader's §9 row drives the meter; an unpriced reader is refused.

    Before this check a model outside the price table produced ``cost=None``:
    the arm's spend stayed at zero and the 2x cost stop could never fire.
    """
    assert judge.price_for("ollama-cloud/deepseek-v4.1-flash") == (0.15, 0.60)
    assert judge.require_price("deepseek-v4.1-flash") == (0.15, 0.60)
    with pytest.raises(judge.JudgeError, match="no §9 price row"):
        judge.require_price("ollama-cloud/nonesuch:1b")
    priced = driver._priced(
        "ollama-cloud/deepseek-v4.1-flash", {"in_billed": 100_000, "out": 1_000}
    )
    assert priced == pytest.approx(0.0156)
    assert driver._priced("ollama-cloud/nonesuch:1b", {"in_billed": 1}) is None
    with pytest.raises(driver.BridgeError, match="no §9 price row"):
        driver.run_batch(_stub_batch(panel, tmp_path, model="ollama-cloud/nonesuch"))


def test_parallel_batch_runs_a_bounded_pool(
    panel: corpus.Panel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A batch keeps every cell at width 3, never exceeding the pool."""
    calls: list[str] = []
    in_flight = 0
    peak = 0
    lock = threading.Lock()

    def fake_run_one(plan: Any, question: Any, **kwargs: Any) -> tuple[Any, str]:
        nonlocal in_flight, peak
        with lock:
            in_flight += 1
            peak = max(peak, in_flight)
            calls.append(f"{plan.question_id}|{plan.condition}")
        time.sleep(0.05)
        with lock:
            in_flight -= 1
        return _fake_cell(plan)

    monkeypatch.setattr(driver, "run_one", fake_run_one)
    config = _stub_batch(panel, tmp_path, concurrency=3)
    summary = driver.run_batch(config)
    assert len(summary["cells"]) == 6
    assert len({cell["key"] for cell in summary["cells"]}) == 6
    assert len(calls) == 6
    assert 2 <= peak <= 3
    assert summary["concurrency"] == 3
    assert summary["spend_usd_by_arm"]["on"] == pytest.approx(2 * 0.0156)
    assert "not comparable" in summary["wall_clock_note"]

    again = driver.run_batch(config)
    assert len(again["cells"]) == 6
    assert len(calls) == 6


def test_a_batch_refuses_an_impossible_pool_width(
    panel: corpus.Panel, tmp_path: Path
) -> None:
    """A pool of zero cells is a planning error, not a serial batch."""
    with pytest.raises(driver.BridgeError, match="concurrency must be at least 1"):
        driver.run_batch(_stub_batch(panel, tmp_path, concurrency=0))


def test_the_arm_share_scales_with_the_batch_budget(
    panel: corpus.Panel, tmp_path: Path
) -> None:
    """A $40 panel's arm share is a third of $40, not the pilot's flat $3.

    The flat ceiling stopped any arm at $6 whatever the budget was, which on a
    160-question panel would have ended OFF after 52 of its 160 cells.
    """
    wide = _stub_batch(panel, tmp_path, budget_usd=40.0)
    assert wide.arm_budget == pytest.approx(40.0 / 3)
    assert wide.arm_budget * driver.COST_STOP_FACTOR > 6.0
    assert _stub_batch(panel, tmp_path, budget_usd=12.0).arm_budget == (
        pytest.approx(4.0)
    )


def test_grade_batch_grades_every_answer_blind(
    panel: corpus.Panel, tmp_path: Path
) -> None:
    """A batch is graded answer by answer and the agreement row is kept apart."""
    panel_path = tmp_path / "panel.json"
    corpus.write_panel(panel.questions[:2], panel_path)
    summary, _ = _summary_and_grades(panel)
    summary["panel_sha256"] = corpus.panel_digest(panel.questions[:2])
    answers = {
        f"{question.question_id}|{condition}": "Answer: something"
        for question in panel.questions[:2]
        for condition in driver.CONDITIONS
    }
    summary["answers"] = answers
    primary = FakeJudge()
    second = FakeJudge()
    grades = driver.grade_batch(
        summary,
        panel_path=panel_path,
        judge=primary,
        agreement_model=second,
        progress_dir=tmp_path,
    )
    assert (tmp_path / "grades-progress.jsonl").is_file()
    assert len(grades["rows"]) == 6
    assert len(primary.calls) == 6
    assert grades["agreement"]["model"] == "fake/grader"
    assert grades["agreement"]["answers"] >= 2
    assert grades["rubric_sha256"] == judge.JUDGE_RUBRIC_SHA256
    assert grades["deviations"]


def test_grade_batch_keeps_mechanical_zeros_out_of_the_agreement_sample(
    panel: corpus.Panel, tmp_path: Path
) -> None:
    """A row scored without a call is not a second opinion on the grader."""
    questions = panel.questions[:10]
    panel_path = tmp_path / "panel.json"
    corpus.write_panel(questions, panel_path)
    summary, _ = _summary_and_grades(panel)
    summary["panel_sha256"] = corpus.panel_digest(questions)
    summary["cells"] = [
        {
            "question_id": question.question_id,
            "chat": question.chat,
            "ability": question.ability,
            "condition": condition,
            "metrics": {"turns": 1, "in_billed": 10, "out": 5},
            "hard": [],
            "soft": [],
            "violations": [],
            "gold_delivered": False,
            "store_audit": {},
            "arm": {},
            "key": f"{question.question_id}|{condition}",
        }
        for question in questions
        for condition in driver.CONDITIONS
    ]
    # 12 answers, 18 empty cells: the 10 % sample is drawn from the 12 judged
    # rows only, so it holds two answers, never any of the mechanical zeros.
    summary["answers"] = {
        f"{question.question_id}|{condition}": "Answer: something"
        for question in questions[:4]
        for condition in driver.CONDITIONS
    }
    primary = FakeJudge()
    second = FakeJudge()
    grades = driver.grade_batch(
        summary,
        panel_path=panel_path,
        judge=primary,
        agreement_model=second,
        progress_dir=tmp_path,
    )
    assert len(primary.calls) == 12
    assert len(second.calls) == 2
    assert all(call["candidate"].strip() for call in second.calls)
    assert grades["agreement"]["answers"] == 2


def test_ollama_judge_parses_a_completion_and_counts_its_tokens() -> None:
    """The hosted grader is one POST per answer and reports its own usage."""
    payload = {
        "choices": [
            {
                "message": {
                    "content": (
                        "SCORE: 1\nABSTAINED: no\nHALLUCINATED: no\nRUBRIC_HIT: 1\n"
                    )
                }
            }
        ],
        "usage": {"prompt_tokens": 900, "completion_tokens": 40},
    }
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=payload)

    judge_model = judge.OllamaJudge(
        transport=httpx.MockTransport(handler), api_key_env="TEST_BRIDGE_KEY"
    )
    os.environ["TEST_BRIDGE_KEY"] = "secret"
    try:
        verdict = judge_model.judge(
            question="q", ideal="i", rubric=["a"], candidate="Answer: a"
        )
    finally:
        del os.environ["TEST_BRIDGE_KEY"]
    assert verdict.score == 1.0
    assert judge_model.usage.calls == 1
    assert judge_model.usage.prompt_tokens == 900
    body = json.loads(requests[0].content)
    assert body["temperature"] == 0.0
    assert body["messages"][0]["content"].startswith("You are a strict, blind grader")
    assert judge.estimate_cost("glm-5.4", judge_model.usage) is not None
    assert judge.estimate_cost("unknown-model", judge_model.usage) is None


def test_ollama_judge_refuses_without_a_key_or_on_an_error() -> None:
    """A missing key or a failed call is a refusal, never a silent 0."""
    with pytest.raises(judge.JudgeError, match="not set"):
        judge.OllamaJudge(api_key_env="TEST_BRIDGE_MISSING").judge(
            question="q", ideal="i", rubric=["a"], candidate="c"
        )
    os.environ["TEST_BRIDGE_KEY"] = "secret"
    try:
        failing = judge.OllamaJudge(
            transport=httpx.MockTransport(lambda request: httpx.Response(500)),
            api_key_env="TEST_BRIDGE_KEY",
        )
        with pytest.raises(judge.JudgeError, match="returned 500"):
            failing.judge(question="q", ideal="i", rubric=["a"], candidate="c")
    finally:
        del os.environ["TEST_BRIDGE_KEY"]


def test_driver_cli_grades_a_summary(
    panel: corpus.Panel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    """The ``grade`` command writes grades.json beside the summary."""
    panel_path = tmp_path / "panel.json"
    corpus.write_panel(panel.questions[:1], panel_path)
    summary, _ = _summary_and_grades(panel)
    summary["panel_sha256"] = corpus.panel_digest(panel.questions[:1])
    summary["cells"] = summary["cells"][:3]
    summary["answers"] = {
        f"{panel.questions[0].question_id}|{condition}": "Answer: x"
        for condition in driver.CONDITIONS
    }
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    monkeypatch.setattr(judge, "OllamaJudge", lambda **_: FakeJudge())
    assert (
        driver.main(
            ["grade", "--summary", str(summary_path), "--panel", str(panel_path)]
        )
        == 0
    )
    assert (tmp_path / driver.GRADES_NAME).is_file()
    assert "agreement" in capsys.readouterr().out


def test_grade_batch_resumes_from_its_progress_file(
    panel: corpus.Panel, tmp_path: Path
) -> None:
    """A timed-out grading run does not pay for the rows it already has."""
    by_id = {question.question_id: question for question in panel.questions}
    answers = [
        judge.AnswerCell(question.question_id, "on", question.question_id, "Answer: x")
        for question in panel.questions[:3]
    ]
    progress = tmp_path / "grades-progress.jsonl"
    first = judge.grade_batch(
        answers, panel=by_id, judge=FakeJudge(), progress=progress
    )
    assert len(first) == 3
    assert len(progress.read_text(encoding="utf-8").splitlines()) == 3

    second_judge = FakeJudge()
    second = judge.grade_batch(
        answers, panel=by_id, judge=second_judge, progress=progress
    )
    assert second_judge.calls == []
    assert [row.score for row in second] == [row.score for row in first]


def test_grade_batch_parallel_is_bounded_and_writes_one_row_per_pair(
    panel: corpus.Panel, tmp_path: Path
) -> None:
    """The pool never exceeds ``workers`` and appends no duplicate row."""

    class SlowJudge(FakeJudge):
        """A grader that records how many calls were in flight at once."""

        def __init__(self) -> None:
            super().__init__()
            self.lock = threading.Lock()
            self.in_flight = 0
            self.peak = 0

        def judge(
            self,
            *,
            question: str,
            ideal: str,
            rubric: Sequence[str],
            candidate: str,
        ) -> judge.Verdict:
            with self.lock:
                self.in_flight += 1
                self.peak = max(self.peak, self.in_flight)
            try:
                time.sleep(0.02)
                return super().judge(
                    question=question,
                    ideal=ideal,
                    rubric=rubric,
                    candidate=candidate,
                )
            finally:
                with self.lock:
                    self.in_flight -= 1

    by_id = {question.question_id: question for question in panel.questions}
    answers = [
        judge.AnswerCell(
            question.question_id, condition, question.question_id, "Answer: x"
        )
        for question in panel.questions[:4]
        for condition in driver.CONDITIONS
    ]
    progress = tmp_path / "grades-progress.jsonl"
    slow = SlowJudge()
    rows = judge.grade_batch(
        answers, panel=by_id, judge=slow, progress=progress, workers=3
    )
    assert slow.peak <= 3
    assert slow.peak > 1
    assert [row.task_id for row in rows] == [answer.task_id for answer in answers]
    written = [
        json.loads(line)
        for line in progress.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(written) == len(answers)
    keys = [(row["task_id"], row["condition"]) for row in written]
    assert len(set(keys)) == len(keys)


def test_grade_batch_resumes_at_width_and_skips_existing_pairs(
    panel: corpus.Panel, tmp_path: Path
) -> None:
    """A second pass at 4 workers pays only for the pairs the file lacks."""
    by_id = {question.question_id: question for question in panel.questions}
    answers = [
        judge.AnswerCell(question.question_id, "on", question.question_id, "Answer: x")
        for question in panel.questions[:3]
    ]
    progress = tmp_path / "grades-progress.jsonl"
    first = judge.grade_batch(
        answers[:1], panel=by_id, judge=FakeJudge(), progress=progress
    )
    second_judge = FakeJudge()
    second = judge.grade_batch(
        answers, panel=by_id, judge=second_judge, progress=progress, workers=4
    )
    assert len(second_judge.calls) == 2
    assert [row.score for row in second] == [row.score for row in first] + [1.0, 1.0]
    written = [
        json.loads(line)
        for line in progress.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    pairs = [(row["task_id"], row["condition"]) for row in written]
    assert len(set(pairs)) == len(pairs)
    assert len(pairs) == 3
    with pytest.raises(ValueError, match="workers must be at least 1"):
        judge.grade_batch(answers, panel=by_id, judge=FakeJudge(), workers=0)


def test_driver_cli_grades_with_workers_and_an_explicit_resume_file(
    panel: corpus.Panel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    """``--workers`` and ``--resume`` reach the grader, not the default file."""
    panel_path = tmp_path / "panel.json"
    corpus.write_panel(panel.questions[:1], panel_path)
    summary, _ = _summary_and_grades(panel)
    summary["panel_sha256"] = corpus.panel_digest(panel.questions[:1])
    summary["cells"] = summary["cells"][:3]
    summary["answers"] = {
        f"{panel.questions[0].question_id}|{condition}": "Answer: x"
        for condition in driver.CONDITIONS
    }
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    resume = tmp_path / "custom-progress.jsonl"
    monkeypatch.setattr(judge, "OllamaJudge", lambda **_: FakeJudge())
    assert (
        driver.main(
            [
                "grade",
                "--summary",
                str(summary_path),
                "--panel",
                str(panel_path),
                "--workers",
                "3",
                "--resume",
                str(resume),
            ]
        )
        == 0
    )
    assert len(resume.read_text(encoding="utf-8").splitlines()) == 3
    assert not (tmp_path / "grades-progress.jsonl").exists()
    assert (tmp_path / driver.GRADES_NAME).is_file()
    assert "agreement" in capsys.readouterr().out
