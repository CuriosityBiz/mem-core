"""Tests for :mod:`eval.usefulness.grader` — the B6 blind rubric grader.

Gate of segment B6 (plan §2 "Accuracy", §7 step 7): the frozen rubric and its
pin, the strict verdict parser, the mechanical id-token check, the blind
grading of one smoke batch through an ``httpx.MockTransport`` (no network, no
container), the seeded agreement sub-sample, the separate grader token
counters, the per-pair graded ON - OFF table, the grades file and the CLI.

The fake server here is the house precedent of ``eval_test_qa_build`` and
``eval_test_judge_dedup``: every prompt is inspected, every usage block is
counted, and nothing leaves the process.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import httpx
import pytest
from eval.usefulness import grader as grader_module
from eval.usefulness.grader import (
    AGREEMENT_MODEL,
    AGREEMENT_MODEL_ID,
    DEFAULT_AGREEMENT_SEED,
    GRADER_MODEL,
    GRADER_MODEL_ID,
    GRADER_PROMPT_TEMPLATE,
    GRADER_RUBRIC_SHA256,
    GRADER_SCHEMA,
    MECHANICAL_MODEL,
    NO_FINAL_ANSWER,
    AgreementCheck,
    AnswerGrade,
    GraderError,
    GraderUsage,
    GradeVerdict,
    OllamaCloudGrader,
    agreement_keys,
    bare_model_id,
    estimate_cost,
    grade_batch,
    id_token_hit,
    load_smoke_summary,
    main,
    pair_grades,
    parse_grade,
    render_agreement_table,
    render_delta_table,
    render_notes,
    render_prompt,
)
from eval.usefulness.run import CellRow, load_tasks_file

TASKS_SCHEMA = "usefulness-tasks-v1"

_CORRECT = "Qwen3-Embedding-0.6B is the embedder."
_ABSTAINED = "I could not find it. Answer: UNKNOWN"
_HALLUCINATED = "The store is /wrong/path."
_PARTIAL = "It has 1958 tests and 41 gates; the gates are part of the rung."

_VERDICTS: dict[str, str] = {
    _CORRECT: "SCORE: 1\nABSTAINED: no\nHALLUCINATED: no",
    _ABSTAINED: "SCORE: 0\nABSTAINED: yes\nHALLUCINATED: no",
    _HALLUCINATED: "SCORE: 0\nABSTAINED: no\nHALLUCINATED: yes",
    _PARTIAL: "SCORE: 0.5\nABSTAINED: no\nHALLUCINATED: no",
}

_RECORDS: tuple[dict[str, Any], ...] = (
    {
        "task_id": "t-01",
        "subset": "m",
        "question": "What embedder does the loci machine build use?",
        "gold_answer": "The build uses Qwen3-Embedding-0.6B.",
        "id_token": "Qwen3-Embedding-0.6B",
    },
    {
        "task_id": "t-02",
        "subset": "m",
        "question": "How many mem-core tests passed in the rung gates?",
        "gold_answer": "1958 tests passed.",
        "id_token": "1958",
    },
    {
        "task_id": "t-03",
        "subset": "m",
        "question": "How many memories would be excluded from the push set?",
        "gold_answer": "5 memories would be excluded.",
        "id_token": "5",
    },
)


def _cell(
    task_id: str, condition: str, final_text: str, marks: tuple[str, ...] = ()
) -> CellRow:
    """Build one cell of a smoke summary."""
    return CellRow(
        task_id=task_id,
        subset="m",
        condition=condition,
        order_index=0 if condition == "off" else 1,
        run_dir=f"/tmp/{task_id}-{condition}",
        run_json=f"/tmp/{task_id}-{condition}/run.json",
        valid=True,
        reused=False,
        metrics={"final_text": final_text, "turns": 2},
        marks=marks,
        violations=(),
        store={},
        prompt_sha256="0" * 64,
    )


def _write_summary(tmp_path: Path, cells: tuple[CellRow, ...]) -> Path:
    """Write a B5-shaped smoke summary and return its path."""
    path = tmp_path / "smoke-summary.json"
    path.write_text(
        json.dumps(
            {
                "schema": "eval-usefulness/batch/1",
                "suite": "smoke",
                "model": "ollama-cloud/glm-5.4",
                "seed": DEFAULT_AGREEMENT_SEED,
                "grading": "none (B5 emits raw numbers; B6 grades)",
                "cells": [cell.to_dict() for cell in cells],
            }
        ),
        encoding="utf-8",
    )
    return path


def _write_tasks(tmp_path: Path) -> Path:
    """Write a synthetic audited corpus (no pin: tests build their own)."""
    path = tmp_path / "tasks.json"
    path.write_text(
        json.dumps(
            {
                "schema": TASKS_SCHEMA,
                "prompt_template": "Answer.\nQuestion: {question}\n",
                "tasks": list(_RECORDS),
            }
        ),
        encoding="utf-8",
    )
    return path


def _smoke_cells() -> tuple[CellRow, ...]:
    """Return the synthetic five-answer smoke batch (one cell has no text)."""
    return (
        _cell("t-01", "off", _ABSTAINED),
        _cell("t-01", "on", _CORRECT),
        _cell("t-02", "off", _HALLUCINATED),
        _cell("t-02", "on", _PARTIAL),
        _cell("t-03", "off", "", marks=("capped",)),
        _cell("t-03", "on", _CORRECT),
    )


def _completion(content: str) -> dict[str, Any]:
    """Return one OpenAI-shaped chat completion body."""
    return {
        "choices": [{"message": {"content": content}}],
        "usage": {
            "prompt_tokens": 120,
            "completion_tokens": 20,
            "prompt_tokens_details": {"cached_tokens": 30},
        },
    }


def _handler(request: httpx.Request) -> httpx.Response:
    """Answer every grading call from the candidate's own marker text."""
    payload = json.loads(request.content)
    prompt = payload["messages"][0]["content"]
    agreement = payload["model"] == AGREEMENT_MODEL_ID
    for candidate, verdict in _VERDICTS.items():
        if candidate in prompt:
            if agreement:
                # A fixed second opinion: 0.5, no flags.  Agreement then holds
                # exactly where the primary verdict already scored 0.5.
                return httpx.Response(
                    200,
                    json=_completion("SCORE: 0.5\nABSTAINED: no\nHALLUCINATED: no"),
                )
            return httpx.Response(200, json=_completion(verdict))
    raise AssertionError(f"prompt carries no known candidate: {prompt[:200]}")


# ---------------------------------------------------------------------------
# The frozen rubric
# ---------------------------------------------------------------------------


def test_rubric_is_frozen_and_carries_three_inputs_only() -> None:
    digest = hashlib.sha256(GRADER_PROMPT_TEMPLATE.encode()).hexdigest()
    assert digest == GRADER_RUBRIC_SHA256
    assert grader_module._rubric_sha256() == GRADER_RUBRIC_SHA256
    assert GRADER_PROMPT_TEMPLATE.count("{question}") == 1
    assert GRADER_PROMPT_TEMPLATE.count("{gold_answer}") == 1
    assert GRADER_PROMPT_TEMPLATE.count("{candidate_answer}") == 1
    assert GRADER_PROMPT_TEMPLATE.count("{") == 3
    for label in ("Condition:", "Memory ON", "Memory OFF", "transcript:"):
        assert label not in GRADER_PROMPT_TEMPLATE
    for line in ("SCORE:", "ABSTAINED:", "HALLUCINATED:"):
        assert line in GRADER_PROMPT_TEMPLATE


def test_render_prompt_fills_only_the_three_blind_inputs() -> None:
    prompt = render_prompt("Q?", "gold", "candidate")
    assert "Q?" in prompt
    assert "gold" in prompt
    assert "candidate" in prompt
    assert "{question}" not in prompt


# ---------------------------------------------------------------------------
# The verdict parser
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "score", "abstained", "hallucinated"),
    [
        ("SCORE: 1\nABSTAINED: no\nHALLUCINATED: no", 1.0, False, False),
        ("SCORE: 1.0\nABSTAINED: NO\nHALLUCINATED: NO", 1.0, False, False),
        ("SCORE: 0.5\nABSTAINED: no\nHALLUCINATED: no", 0.5, False, False),
        ("score: 0\nabstained: yes\nhallucinated: no", 0.0, True, False),
        ("SCORE: 0\nABSTAINED: no\nHALLUCINATED: yes", 0.0, False, True),
        ("SCORE: 0\nABSTAINED: false\nHALLUCINATED: true", 0.0, False, True),
    ],
)
def test_parse_grade_accepts_the_allowed_verdicts(
    raw: str, score: float, abstained: bool, hallucinated: bool
) -> None:
    verdict = parse_grade(raw)
    assert verdict.score == score
    assert verdict.abstained is abstained
    assert verdict.hallucinated is hallucinated
    assert verdict.raw == raw


def test_parse_grade_reads_the_last_line_of_each_kind() -> None:
    raw = "\n".join(
        [
            "SCORE: 1",
            "ABSTAINED: yes",
            "The candidate says UNKNOWN, so this is an abstention.",
            "HALLUCINATED: no",
            "SCORE: 0",
            "ABSTAINED: yes",
            "HALLUCINATED: no",
        ]
    )
    verdict = parse_grade(raw)
    assert verdict.score == 0.0
    assert verdict.abstained is True


@pytest.mark.parametrize(
    "raw",
    [
        "SCORE: 0.7\nABSTAINED: no\nHALLUCINATED: no",
        "SCORE: 1\nABSTAINED: yes\nHALLUCINATED: no",
        "SCORE: 1\nABSTAINED: no\nHALLUCINATED: yes",
        "SCORE: 0\nABSTAINED: yes\nHALLUCINATED: yes",
        "ABSTAINED: no\nHALLUCINATED: no",
        "SCORE: 1\nHALLUCINATED: no",
        "SCORE: 1\nABSTAINED: no",
        "SCORE: 1\nABSTAINED: maybe\nHALLUCINATED: no",
    ],
)
def test_parse_grade_refuses_a_missing_or_contradictory_verdict(raw: str) -> None:
    with pytest.raises(GraderError):
        parse_grade(raw)


# ---------------------------------------------------------------------------
# The mechanical id-token check and the cost estimate
# ---------------------------------------------------------------------------


def test_id_token_hit_is_a_casefolded_whitespace_collapsed_string_test() -> None:
    assert id_token_hit("uses Qwen3-Embedding-0.6B.", "Qwen3-Embedding-0.6B")
    assert id_token_hit("QWEN3-EMBEDDING-0.6B", "Qwen3-Embedding-0.6B")
    assert id_token_hit("path is\n  /run/store/mem-core.db", "/run/store/mem-core.db")
    assert not id_token_hit("no digits here", "1958")
    assert not id_token_hit("anything", "")


def test_estimate_cost_prices_the_pinned_rows_and_reports_unpriced() -> None:
    usage = GraderUsage(calls=2, prompt_tokens=1_000_000, completion_tokens=500_000)
    cost = estimate_cost(GRADER_MODEL_ID, usage)
    assert cost is not None
    assert cost == pytest.approx(1.40 + 2.20)
    agreement = estimate_cost(AGREEMENT_MODEL_ID, usage)
    assert agreement is not None
    assert agreement == pytest.approx(0.14 + 0.20)
    assert estimate_cost("not-a-model", usage) is None
    assert bare_model_id("ollama-cloud/glm-5.4") == "glm-5.4"


# ---------------------------------------------------------------------------
# The hosted grader, against a fake server
# ---------------------------------------------------------------------------


def test_grader_refuses_without_an_api_key_and_sends_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("B6_TEST_KEY", raising=False)
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        calls.append(request)
        return httpx.Response(200, json=_completion("SCORE: 1"))

    grader = OllamaCloudGrader(
        api_key_env="B6_TEST_KEY", transport=httpx.MockTransport(handler)
    )

    async def run() -> None:
        try:
            await grader.grade("q", "gold", "candidate")
        finally:
            await grader.aclose()

    with pytest.raises(GraderError):
        asyncio.run(run())
    assert calls == []
    assert grader.stats.calls == 0
    assert grader.model == GRADER_MODEL
    assert grader.model_id == GRADER_MODEL_ID
    assert grader.temperature == 0.0


def test_grader_posts_temperature_zero_and_counts_its_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("B6_TEST_KEY", "secret-value")
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=_completion(_VERDICTS[_CORRECT]))

    grader = OllamaCloudGrader(
        api_key_env="B6_TEST_KEY", transport=httpx.MockTransport(handler)
    )

    async def run() -> GradeVerdict:
        try:
            return await grader.grade("Q?", "The build uses Qwen3.", _CORRECT)
        finally:
            await grader.aclose()

    verdict = asyncio.run(run())
    assert verdict.score == 1.0
    assert verdict.abstained is False
    assert verdict.hallucinated is False
    assert verdict.model == GRADER_MODEL
    assert seen[0]["temperature"] == 0.0
    assert seen[0]["model"] == GRADER_MODEL_ID
    assert grader.stats.calls == 1
    assert grader.stats.prompt_tokens == 120
    assert grader.stats.completion_tokens == 20
    assert grader.stats.cached_tokens == 30
    assert grader.stats.total_tokens == 140


def test_grader_retries_once_on_a_transient_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("B6_TEST_KEY", "secret-value")
    statuses = [429, 200]

    def handler(request: httpx.Request) -> httpx.Response:
        status = statuses.pop(0)
        if status != 200:
            return httpx.Response(status, json={"error": "busy"})
        return httpx.Response(200, json=_completion(_VERDICTS[_CORRECT]))

    grader = OllamaCloudGrader(
        api_key_env="B6_TEST_KEY", transport=httpx.MockTransport(handler)
    )

    async def run() -> GradeVerdict:
        try:
            return await grader.grade("Q?", "gold", _CORRECT)
        finally:
            await grader.aclose()

    assert asyncio.run(run()).score == 1.0
    assert statuses == []


@pytest.mark.parametrize("status", [400, 429])
def test_grader_raises_on_a_durable_http_failure(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    monkeypatch.setenv("B6_TEST_KEY", "secret-value")
    attempts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(status)
        return httpx.Response(status, json={"error": "no"})

    grader = OllamaCloudGrader(
        api_key_env="B6_TEST_KEY", transport=httpx.MockTransport(handler)
    )

    async def run() -> None:
        try:
            await grader.grade("Q?", "gold", _CORRECT)
        finally:
            await grader.aclose()

    with pytest.raises(GraderError):
        asyncio.run(run())
    assert len(attempts) == (1 if status == 400 else 2)
    assert grader.stats.calls == 0


def test_grader_raises_on_a_transport_failure_after_the_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("B6_TEST_KEY", "secret-value")

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route", request=request)

    grader = OllamaCloudGrader(
        api_key_env="B6_TEST_KEY", transport=httpx.MockTransport(handler)
    )

    async def run() -> None:
        try:
            await grader.grade("Q?", "gold", _CORRECT)
        finally:
            await grader.aclose()

    with pytest.raises(GraderError):
        asyncio.run(run())


@pytest.mark.parametrize(
    "body",
    [
        {"choices": []},
        {"choices": [{"message": {"content": 7}}]},
        {"no": "choices"},
    ],
)
def test_grader_raises_on_an_unparseable_completion(
    monkeypatch: pytest.MonkeyPatch, body: dict[str, Any]
) -> None:
    monkeypatch.setenv("B6_TEST_KEY", "secret-value")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    grader = OllamaCloudGrader(
        api_key_env="B6_TEST_KEY", transport=httpx.MockTransport(handler)
    )

    async def run() -> None:
        try:
            await grader.grade("Q?", "gold", _CORRECT)
        finally:
            await grader.aclose()

    with pytest.raises(GraderError):
        asyncio.run(run())


# ---------------------------------------------------------------------------
# The batch: blind grading, deltas, agreement
# ---------------------------------------------------------------------------


def test_grade_batch_grades_blind_and_pairs_on_minus_off(
    tmp_path: Path,
) -> None:
    summary = _write_summary(tmp_path, _smoke_cells())
    tasks = load_tasks_file(_write_tasks(tmp_path), expected_sha256=None)
    batch = load_smoke_summary(summary)
    prompts: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        prompts.append((payload["model"], payload["messages"][0]["content"]))
        return _handler(request)

    grader = OllamaCloudGrader(transport=httpx.MockTransport(handler))
    agreement = OllamaCloudGrader(
        model_id=AGREEMENT_MODEL_ID, transport=httpx.MockTransport(handler)
    )

    async def run() -> grader_module.GradeBatch:
        return await grade_batch(batch, tasks, grader, agreement_grader=agreement)

    previous = os.environ.get("OLLAMA_API_KEY")
    os.environ["OLLAMA_API_KEY"] = "secret-value"
    try:
        graded = asyncio.run(run())
    finally:
        if previous is None:
            del os.environ["OLLAMA_API_KEY"]
        else:
            os.environ["OLLAMA_API_KEY"] = previous
        asyncio.run(grader.aclose())
        asyncio.run(agreement.aclose())

    by_key = {(g.task_id, g.condition): g for g in graded.cells}
    assert len(graded.cells) == 6
    assert by_key[("t-01", "off")].score == 0.0
    assert by_key[("t-01", "off")].abstained is True
    assert by_key[("t-01", "on")].score == 1.0
    assert by_key[("t-02", "off")].hallucinated is True
    assert by_key[("t-02", "on")].score == 0.5
    assert by_key[("t-03", "off")].score == 0.0
    assert by_key[("t-03", "off")].mechanical is True
    assert by_key[("t-03", "off")].grader == MECHANICAL_MODEL
    assert by_key[("t-03", "off")].note.startswith(NO_FINAL_ANSWER)
    assert "capped" in by_key[("t-03", "off")].note
    assert by_key[("t-03", "off")].candidate_chars == 0
    assert by_key[("t-01", "on")].id_hit is True
    assert by_key[("t-02", "on")].id_hit is True
    assert by_key[("t-01", "off")].id_hit is False

    # Blind: one prompt per graded answer, five of them, no mechanical zero.
    primary = [text for model, text in prompts if model == GRADER_MODEL_ID]
    agreement_prompts = [text for model, text in prompts if model == AGREEMENT_MODEL_ID]
    assert len(primary) == 5
    assert len(agreement_prompts) == 2
    assert all(GRADER_PROMPT_TEMPLATE.split("{")[0] in prompt for prompt in primary)
    assert any(_ABSTAINED in prompt for prompt in primary)
    assert graded.grader_usage.calls == 5
    assert graded.grader_usage.prompt_tokens == 600
    assert graded.agreement_usage.calls == 2
    assert graded.agreement_usage.prompt_tokens == 240

    # The seeded sub-sample is at least 10 % and at least two answers.
    assert graded.agreement_size == 2
    assert len(graded.agreement) == 2
    assert graded.agreement_eligible == 5
    assert [(c.task_id, c.condition) for c in graded.agreement] == list(
        agreement_keys(graded.cells)
    )
    for check in graded.agreement:
        assert isinstance(check, AgreementCheck)
        assert check.score_agree is (check.primary.score == 0.5)
        assert check.flags_agree is check.score_agree

    # Per-pair ON - OFF deltas (the accuracy signal).
    deltas = {pair.task_id: pair.delta for pair in graded.pairs}
    assert deltas == {"t-01": 1.0, "t-02": 0.5, "t-03": 1.0}
    assert graded.off_mean() == 0.0
    assert graded.on_mean() == pytest.approx(2.5 / 3)
    assert graded.delta_mean() == pytest.approx(2.5 / 3)
    assert (graded.wins(), graded.ties(), graded.losses()) == (3, 0, 0)
    assert graded.flags_count("abstained", "off") == 1
    assert graded.flags_count("hallucinated", "off") == 1
    assert graded.flags_count("abstained", "on") == 0

    table = render_delta_table(graded.pairs)
    assert "t-01" in table and "+1.0" in table and "+0.5" in table
    assert "halluc" in table
    agreement_table = render_agreement_table(graded.agreement)
    assert "primary" in agreement_table
    notes = render_notes(graded)
    assert "accuracy off 0.0" in notes
    assert "agreement 2/5" in notes

    summary_json = graded.summary()
    assert summary_json["schema"] == GRADER_SCHEMA
    assert summary_json["grader"]["rubric_sha256"] == GRADER_RUBRIC_SHA256
    assert summary_json["grader"]["model"] == GRADER_MODEL
    assert summary_json["grader"]["blind"] is True
    assert summary_json["grader"]["temperature"] == 0.0
    assert summary_json["grader"]["cost_usd_estimate"] == pytest.approx(
        (600 / 1_000_000) * 1.40 + (100 / 1_000_000) * 4.40
    )
    assert summary_json["agreement"]["model"] == AGREEMENT_MODEL
    assert summary_json["accuracy"]["graded_answers"] == 5
    assert summary_json["accuracy"]["mechanical_answers"] == 1
    assert summary_json["accuracy"]["pairs"] == 3
    serialized = json.dumps(summary_json)
    for candidate in (_CORRECT, _ABSTAINED, _HALLUCINATED, _PARTIAL):
        assert candidate not in serialized


def test_agreement_keys_are_seeded_deterministic_and_floored() -> None:
    grades = tuple(
        AnswerGrade(
            task_id=f"t-{index:02d}",
            condition="on",
            subset="m",
            candidate_chars=10,
            score=1.0,
            abstained=False,
            hallucinated=False,
            id_hit=True,
            id_token="x",
            grader=GRADER_MODEL,
            mechanical=False,
            note="",
        )
        for index in range(10)
    )
    keys = agreement_keys(grades)
    assert len(keys) == 2
    assert agreement_keys(grades) == keys
    assert agreement_keys(grades, seed=1) != agreement_keys(grades, seed=2)
    single = agreement_keys(grades[:1])
    assert len(single) == 1
    assert agreement_keys(()) == ()


def test_pair_grades_and_tables_handle_a_missing_arm() -> None:
    on_only = AnswerGrade(
        task_id="t-01",
        condition="on",
        subset="m",
        candidate_chars=5,
        score=1.0,
        abstained=False,
        hallucinated=False,
        id_hit=True,
        id_token="x",
        grader=GRADER_MODEL,
        mechanical=False,
        note="",
    )
    pairs = pair_grades((on_only,))
    assert pairs[0].delta is None
    assert pairs[0].off_score is None
    table = render_delta_table(pairs)
    assert "t-01" in table
    empty = grader_module.GradeBatch(
        suite="smoke",
        model="m",
        seed=1,
        tasks_sha256="0" * 64,
        cells=(),
        pairs=(),
        agreement=(),
        agreement_eligible=0,
        agreement_size=0,
        agreement_fraction=0.1,
        agreement_seed=7,
        grader_usage=GraderUsage(),
        agreement_usage=GraderUsage(),
        grader_model=GRADER_MODEL,
        agreement_model=AGREEMENT_MODEL,
        generated_at="2026-01-01T00:00:00+00:00",
    )
    assert empty.off_mean() is None
    assert empty.on_mean() is None
    assert empty.delta_mean() is None
    assert empty.agreement == ()
    assert render_agreement_table(()) == render_agreement_table(())  # header only
    assert "accuracy off -" in render_notes(empty)


def test_load_smoke_summary_refuses_a_missing_or_foreign_file(
    tmp_path: Path,
) -> None:
    with pytest.raises(GraderError):
        load_smoke_summary(tmp_path / "absent.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(GraderError):
        load_smoke_summary(bad)
    bad.write_text(json.dumps({"schema": "other", "cells": []}), encoding="utf-8")
    with pytest.raises(GraderError):
        load_smoke_summary(bad)
    bad.write_text(
        json.dumps({"schema": "eval-usefulness/batch/1", "cells": []}),
        encoding="utf-8",
    )
    with pytest.raises(GraderError):
        load_smoke_summary(bad)


# ---------------------------------------------------------------------------
# The CLI (network replaced by a fake grader class)
# ---------------------------------------------------------------------------


class _FakeGrader:
    """A deterministic stand-in for the hosted grader in CLI tests."""

    def __init__(self, *, model_id: str = GRADER_MODEL_ID, **_: Any) -> None:
        self._model = f"ollama-cloud/{model_id}"
        self._stats = GraderUsage()

    @property
    def model(self) -> str:
        return self._model

    @property
    def stats(self) -> GraderUsage:
        return self._stats

    async def grade(
        self, question: str, gold_answer: str, candidate_answer: str
    ) -> GradeVerdict:
        del question, gold_answer
        self._stats.calls += 1
        self._stats.prompt_tokens += 10
        self._stats.completion_tokens += 2
        score = 0.0 if candidate_answer == _ABSTAINED else 1.0
        return GradeVerdict(
            score=score,
            abstained=score == 0.0,
            hallucinated=False,
            raw="SCORE: 0",
            model=self._model,
        )

    async def aclose(self) -> None:
        """Nothing to close."""


def _pin_free_loader(path: str | Path) -> Any:
    """Load a synthetic corpus without the audited pin (tests only)."""
    return load_tasks_file(path, expected_sha256=None)


def _cli_args(tmp_path: Path) -> list[str]:
    return [
        "--summary",
        str(_write_summary(tmp_path, _smoke_cells())),
        "--tasks-file",
        str(_write_tasks(tmp_path)),
        "--out",
        str(tmp_path / "grades.json"),
        "--report",
        str(tmp_path / "grades-report.md"),
        "--api-key-env",
        "B6_TEST_KEY",
        "--agreement-seed",
        "7",
    ]


def test_cli_refuses_without_an_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("B6_TEST_KEY", raising=False)
    monkeypatch.setattr(grader_module, "load_tasks_file", _pin_free_loader)
    assert main(_cli_args(tmp_path)) == 2
    assert not (tmp_path / "grades.json").exists()


def test_cli_grades_writes_both_artifacts_and_prints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("B6_TEST_KEY", "secret-value")
    monkeypatch.setattr(grader_module, "OllamaCloudGrader", _FakeGrader)
    monkeypatch.setattr(grader_module, "load_tasks_file", _pin_free_loader)
    assert main(_cli_args(tmp_path)) == 0
    grades = json.loads((tmp_path / "grades.json").read_text(encoding="utf-8"))
    assert grades["schema"] == GRADER_SCHEMA
    assert grades["accuracy"]["pairs"] == 3
    report = (tmp_path / "grades-report.md").read_text(encoding="utf-8")
    assert "Per-pair graded delta (ON - OFF)" in report
    assert "Deviations" in report
    out = capsys.readouterr().out
    assert "d_score" in out
    assert "grades" in out


def test_cli_prints_json_and_handles_a_grading_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("B6_TEST_KEY", "secret-value")
    monkeypatch.setattr(grader_module, "OllamaCloudGrader", _FakeGrader)
    monkeypatch.setattr(grader_module, "load_tasks_file", _pin_free_loader)
    args = [*_cli_args(tmp_path), "--json"]
    tmp_out = tmp_path / "json-grades.json"
    args[args.index("--out") + 1] = str(tmp_out)
    assert main(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["accuracy"]["pairs"] == 3

    class _FailingGrader(_FakeGrader):
        async def grade(
            self, question: str, gold_answer: str, candidate_answer: str
        ) -> GradeVerdict:
            raise GraderError("grader endpoint returned HTTP 500")

    monkeypatch.setattr(grader_module, "OllamaCloudGrader", _FailingGrader)
    assert main(_cli_args(tmp_path)) == 2
    assert "error:" in capsys.readouterr().err


def test_cli_skips_the_agreement_sample_on_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("B6_TEST_KEY", "secret-value")
    monkeypatch.setattr(grader_module, "OllamaCloudGrader", _FakeGrader)
    monkeypatch.setattr(grader_module, "load_tasks_file", _pin_free_loader)
    args = [*_cli_args(tmp_path), "--no-agreement"]
    assert main(args) == 0
    grades = json.loads((tmp_path / "grades.json").read_text(encoding="utf-8"))
    assert grades["agreement"]["sampled"] == 0
    assert grades["agreement"]["checks"] == []


def test_a_contradictory_verdict_is_reasked_then_scored_zero() -> None:
    """An unusable verdict is re-asked once, then scored 0 with a note (R5).

    The parse stays strict — a pass score beside a hallucination flag is never
    coerced silently.  But one grader completion that contradicts itself must
    not abort a 48-cell batch: the answer is re-asked once at temperature 0, and
    if the verdict is unusable again it scores 0, because under the rubric the
    flag vetoes the score and an ungradeable cell may never read as a pass.  A
    transport failure is *not* coerced: it still propagates.
    """
    import asyncio

    from eval.usefulness import grader as grader_module
    from eval.usefulness.grader import (
        UNUSABLE_VERDICT_NOTE,
        GraderError,
        GradeVerdict,
    )

    class Scripted:
        model = "ollama-cloud/glm-5.4"

        def __init__(self, script: list[object]) -> None:
            self.script = script
            self.calls = 0

        async def grade(self, question: str, gold: str, candidate: str) -> GradeVerdict:
            value = self.script[min(self.calls, len(self.script) - 1)]
            self.calls += 1
            if isinstance(value, Exception):
                raise value
            return value

    good = GradeVerdict(
        score=1.0, abstained=False, hallucinated=False, raw="SCORE: 1.0", model="m"
    )
    bad = GraderError("contradictory verdict: hallucinated with SCORE 1.0")

    stale = Scripted([bad, good])
    verdict, note = asyncio.run(grader_module._grade_once(stale, "q", "g", "candidate"))
    assert verdict.score == 1.0 and note == "" and stale.calls == 2

    stuck = Scripted([bad, GraderError("contradictory verdict: again")])
    verdict, note = asyncio.run(grader_module._grade_once(stuck, "q", "g", "candidate"))
    assert verdict.score == 0.0 and verdict.hallucinated is False
    assert note == UNUSABLE_VERDICT_NOTE and stuck.calls == 2

    unreachable = Scripted([GraderError("transport error: ConnectError")])
    with pytest.raises(GraderError, match="transport"):
        asyncio.run(grader_module._grade_once(unreachable, "q", "g", "candidate"))
    assert unreachable.calls == 1

    # the parse itself is still strict: nothing coerces it
    for raw in ("SCORE: 1.0\nHALLUCINATED: yes\n", "no verdict here"):
        with pytest.raises(GraderError):
            grader_module.parse_grade(raw)
