"""Offline coverage for context arms, judge adapters and the chat transport."""

import json
from pathlib import Path

import httpx
import pytest
from eval.temporal_fixtures import AnswerReference, Evidence, History, Question
from eval.temporal_qa import (
    chat_backend,
    export_official,
    grade_answer,
    locomo_f1,
    run_answers,
)

from eval import temporal_qa


def test_matched_qa_arms_and_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gold stays distinct, the oversized full arm skips, and references stay out."""

    class WordCounter:
        def encode_ordinary(self, text: str) -> list[str]:
            return text.split()

    monkeypatch.setattr(temporal_qa, "get_encoding", lambda _: WordCounter())
    question = Question(
        "q",
        "temporal-reasoning",
        "When?",
        ("g",),
        reference=AnswerReference("reference only", question_date="2025-01-01"),
    )
    history = History(
        (
            Evidence("x", "retrieved"),
            Evidence("g", "gold"),
            Evidence("z", "long " * 100),
        ),
        (question,),
    )
    contexts = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        assert (body["model"], body["temperature"], body["max_tokens"]) == (
            "runner",
            0,
            20,
        )
        prompt = body["messages"][1]["content"]
        assert "reference only" not in prompt
        contexts.append(json.loads(prompt)["context"])
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": contexts[-1][0]["text"]}}]},
        )

    with httpx.Client(
        base_url="http://localhost/v1/", transport=httpx.MockTransport(handler)
    ) as client:
        report = run_answers(
            "longmemeval",
            (history,),
            {
                "questions": [
                    {
                        "question_id": "q",
                        "category": question.category,
                        "gold": ["g"],
                        "context": ["x"],
                    }
                ],
                "token_budget": 10,
            },
            answer=chat_backend(client, "runner", 20),
            judge=lambda _, payload: (
                "yes" if json.loads(payload)["response"] == "gold" else "no"
            ),
            context_window=120,
            max_answer_tokens=20,
        )
    assert [context[0]["text"] for context in contexts] == ["retrieved", "gold"]
    assert report["arms"]["gold"]["paired_delta_vs_retrieved"] == 1
    assert report["arms"]["full"]["status_counts"] == {"over_context_window": 1}
    assert report["arms"]["full"]["paired_questions_vs_retrieved"] == 0


def test_public_answer_graders() -> None:
    """Check local grading only, including an invalid rubric response."""
    assert (
        locomo_f1("The first, second and third.", "First and second.", str.lower) == 0.8
    )
    beam = Question(
        "b",
        "event_ordering",
        "Which order?",
        ("e",),
        reference=AnswerReference("A then B", ["A first", "B second"]),
    )
    assert grade_answer("beam", beam, "A", lambda *_: "[true, false]") == 0.5
    assert grade_answer("beam", beam, "A", lambda *_: "[true]") is None
    assert grade_answer("memops", beam, "A", lambda *_: "YES.") == 1.0
    assert grade_answer("longmemeval", beam, "A", None) is None


def test_official_memops_export_preserves_diagnostics(tmp_path: Path) -> None:
    """Official export carries structured hypotheses and source evidence metadata."""
    clean = tmp_path / "clean"
    clean.mkdir()
    (clean / "source.json").write_text(
        '{"operations": [{"operation_id": "op"}]}', encoding="utf-8"
    )
    reference = AnswerReference("answer", source={"source_file": "source.json"})
    q = Question("q", "operation_trace", "What changed?", ("1:2",), reference=reference)
    history = History((Evidence("1:2", "change"),), (q,))
    result = {
        "question_id": "q",
        "arm": "retrieved",
        "hypothesis": "hyp",
        "context_ids": ["1:2"],
    }
    export_official(
        "memops", [history], [result], tmp_path / "out", clean, answer_model="test"
    )
    payload = json.loads((tmp_path / "out/retrieved.jsonl").read_text())
    assert payload["hypothesis"] == "hyp"
    assert payload["gold_operations"] == [{"operation_id": "op"}]
    assert payload["retrieval_results"]["ranked_items"] == [
        {"corpus_id": "1:2", "text": "change"}
    ]
