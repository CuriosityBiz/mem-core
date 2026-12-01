"""Checks for temporal scores and the local public dataset adapters."""

import asyncio
import json
from pathlib import Path

from eval.temporal_datasets import beam, locomo, longmemeval, memops
from eval.temporal_fixtures import Evidence, History, Question
from eval.temporal_retrieval import evaluate, hybrid, summarize_latency
from eval.temporal_scoring import score, scorecard_at_k

from tantu_core.embedding.fake_provider import FakeEmbedder


def _write(path: Path, data: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_score_uses_budgeted_prefix() -> None:
    """A hit after a budget overflow cannot earn evidence credit."""
    q = Question("q", "event", "Question?", ("a", "c"), excluded=("x",))
    result = score(q, ["x", "a", "b", "c"], {"x": 2, "a": 3, "b": 9, "c": 1}, 8)
    assert result.context == ["x", "a"]
    assert result.missing == ["c"]
    assert result.out_of_window == ["x"]
    assert (result.recall, result.reciprocal_rank, result.tokens) == (0.5, 0.5, 5)


def test_scorecard_cutoffs_share_one_budgeted_ranking() -> None:
    """Hit, fractional recall and all evidence use different denominators."""
    costs = {letter: 1 for letter in "abcde"}
    q1 = Question("q1", "event", "Question?", ("a", "d"))
    q2 = Question("q2", "event", "Question?", ("e",))
    rows = [
        score(q1, list("abcde"), costs, 4, k=10),
        score(q2, list("abcde"), costs, 4, k=10),
    ]
    assert scorecard_at_k(rows, 3) == {
        "questions": 2,
        "hit": 0.5,
        "recall": 0.25,
        "all_evidence": 0,
    }
    assert (
        scorecard_at_k(rows, 5)
        == scorecard_at_k(rows, 10)
        == {
            "questions": 2,
            "hit": 0.5,
            "recall": 0.5,
            "all_evidence": 0.5,
        }
    )


def test_latency_percentiles() -> None:
    """Report the median and nearest-rank p95 in milliseconds."""
    report = summarize_latency([float(n) for n in reversed(range(1, 21))])
    assert report == {"n": 20, "p50_ms": 10.5, "p95_ms": 19}


def test_longmemeval_labels_use_session_and_turn(tmp_path: Path) -> None:
    """Only flagged turns in official evidence sessions are gold."""
    row = {
        "question_type": "knowledge-update",
        "question_id": "sample",
        "question": "What changed?",
        "haystack_session_ids": ["answer", "filler", "filler"],
        "haystack_dates": ["2023/05/20 (Sat) 02:21"] * 3,
        "haystack_sessions": [
            [{"content": "Unmarked"}, {"content": "Gold", "has_answer": True}],
            [{"content": "Out of scope", "has_answer": True}],
            [{"content": "Repeat"}],
        ],
        "answer_session_ids": ["answer"],
    }
    path = _write(tmp_path / "lme.json", [row, {**row, "question_id": "other_abs"}])
    (history,) = longmemeval(path)
    assert history.questions[0].gold == ("1/answer:2",)
    assert history.evidence[0].observed_at == "2023-05-20T02:21:00"
    assert history.evidence[0].event_from is None


def test_locomo_requires_all_dialogue_ids(tmp_path: Path) -> None:
    """A partially resolved evidence list is excluded from the denominator."""
    path = _write(
        tmp_path / "locomo10.json",
        [
            {
                "sample_id": "conv",
                "conversation": {
                    "session_1_date_time": "1:56 pm on 8 May, 2023",
                    "session_1": [{"dia_id": "D1:1", "text": "Gold"}],
                },
                "qa": [
                    {"category": 2, "question": "When?", "evidence": ["D1:1"]},
                    {
                        "category": 2,
                        "question": "When else?",
                        "evidence": ["D1:1", "D1:9"],
                    },
                ],
            }
        ],
    )
    (history,) = locomo(path)
    assert history.questions[0].gold == ("D1:1",)
    assert history.unscored_questions == 1


def test_beam_maps_grouped_source_ids(tmp_path: Path) -> None:
    """Grouped source chat IDs refer to messages, including ID zero."""
    _write(
        tmp_path / "1/chat.json",
        [{"turns": [[{"id": 0, "content": "First"}, {"id": 3, "content": "Second"}]]}],
    )
    _write(
        tmp_path / "1/probing_questions/probing_questions.json",
        {
            "event_ordering": [
                {
                    "question": "In what order?",
                    "source_chat_ids": {"first": [0], "second": [3]},
                }
            ]
        },
    )
    (history,) = beam(tmp_path)
    assert history.questions[0].gold == ("0", "3")


def test_memops_maps_quote_within_injected_segment(tmp_path: Path) -> None:
    """Use the provenance carrier, even when the quote also occurs elsewhere."""
    row = {
        "conversations": [
            {
                "segment_index": 1,
                "evidence_inserted": False,
                "dialogue": [{"content": "Changed the plan."}],
            },
            {
                "segment_index": 4,
                "evidence_inserted": True,
                "evidence_segment_index": 2,
                "dialogue": [{"content": "Filler."}, {"content": "Changed the plan."}],
            },
        ],
        "answer": [
            {
                "evaluation_setting": "longitudinal_operation",
                "question_pair_id": "p1",
                "evaluation_category": "operation_trace",
                "question": "What changed?",
                "gold_provenance": [
                    {"segment_index": 2, "turn_index": 1, "quote": "plan."}
                ],
            }
        ],
    }
    _write(tmp_path / "sample.json", row)
    (history,) = memops(tmp_path)
    assert history.questions[0].gold == ("4:2",)


def test_public_hooks_score_the_same_index() -> None:
    """Reference recall and timed queries still use the scored history's live store."""
    history = History(
        (Evidence("gold", "The station is Elm Hall."),),
        (Question("sample", "event", "Where is the station?", ("gold",)),),
    )
    report = asyncio.run(
        evaluate(
            [history],
            FakeEmbedder(),
            modes={"hybrid": hybrid},
            budget=128,
            reference_cutoff=5,
            latency_repeats=2,
        )
    )
    assert "labeled_window_diagnostic" not in report
    assert report["longmemeval_raw_turn_recall"]["overall"]["recall_all@5"] == 1
    scored = report["runs"]["hybrid"]["questions"][0]["context"]
    assert scored == ["gold"]
    for run in report["latency"]["modes"]["hybrid"]:
        assert run["questions"]["sample"]["ranked"] == scored
