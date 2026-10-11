"""Tests for eval.qa_pairs — schema, validation, loading."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from eval.qa_pairs import ABILITY_TAGS, load_qa_pairs, validate_qa_pair

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_VALID_PAIR: dict[str, Any] = {
    "question": "What is the capital of France?",
    "gold_answer": "Paris",
    "source_chunk_ids": ["chunk-001", "chunk-002"],
    "ability_tag": "information_extraction",
    "answer_model_family": "gpt-4",
}


@pytest.fixture
def tmp_qa_file(tmp_path: Path) -> Path:
    """Write a JSON file with two valid QA pairs."""
    pairs = [
        _VALID_PAIR,
        {
            "question": "When did the event happen?",
            "gold_answer": "2024-01-15",
            "source_chunk_ids": ["chunk-003"],
            "ability_tag": "temporal_reasoning",
            "answer_model_family": "claude-3",
        },
    ]
    p = tmp_path / "qa.json"
    p.write_text(json.dumps(pairs), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# validate_qa_pair — happy path
# ---------------------------------------------------------------------------


def test_validate_qa_pair_accepts_valid() -> None:
    result = validate_qa_pair(_VALID_PAIR)
    assert isinstance(result, dict)
    assert result["question"] == "What is the capital of France?"
    assert result["source_chunk_ids"] == ["chunk-001", "chunk-002"]
    assert result["ability_tag"] == "information_extraction"
    assert result["answer_model_family"] == "gpt-4"


def test_validate_qa_pair_strips_whitespace() -> None:
    pair = {**_VALID_PAIR, "question": "  hello  ", "answer_model_family": "  x  "}
    result = validate_qa_pair(pair)
    assert result["question"] == "hello"
    assert result["answer_model_family"] == "x"


# ---------------------------------------------------------------------------
# validate_qa_pair — rejection cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field",
    [
        "question",
        "gold_answer",
        "source_chunk_ids",
        "ability_tag",
        "answer_model_family",
    ],
)
def test_validate_qa_pair_missing_field(field: str) -> None:
    pair = {k: v for k, v in _VALID_PAIR.items() if k != field}
    with pytest.raises(ValueError, match=rf"missing required field: {field!r}"):
        validate_qa_pair(pair)


def test_validate_qa_pair_empty_source_chunk_ids() -> None:
    pair = {**_VALID_PAIR, "source_chunk_ids": []}
    with pytest.raises(ValueError, match="source_chunk_ids must be a non-empty list"):
        validate_qa_pair(pair)


def test_validate_qa_pair_unknown_ability_tag() -> None:
    pair = {**_VALID_PAIR, "ability_tag": "fake_ability"}
    with pytest.raises(ValueError, match="unknown ability_tag"):
        validate_qa_pair(pair)


def test_validate_qa_pair_all_five_ability_tags_accepted() -> None:
    """All LongMemEval ability tags should pass."""
    for tag in ABILITY_TAGS:
        pair = {**_VALID_PAIR, "ability_tag": tag}
        result = validate_qa_pair(pair)
        assert result["ability_tag"] == tag


def test_validate_qa_pair_empty_question_rejected() -> None:
    pair = {**_VALID_PAIR, "question": ""}
    with pytest.raises(ValueError, match="question must be a non-empty string"):
        validate_qa_pair(pair)


def test_validate_qa_pair_empty_answer_model_family_rejected() -> None:
    pair = {**_VALID_PAIR, "answer_model_family": ""}
    with pytest.raises(
        ValueError, match="answer_model_family must be a non-empty string"
    ):
        validate_qa_pair(pair)


# ---------------------------------------------------------------------------
# load_qa_pairs
# ---------------------------------------------------------------------------


def test_load_qa_pairs_from_file(tmp_qa_file: Path) -> None:
    pairs = load_qa_pairs(tmp_qa_file)
    assert len(pairs) == 2
    assert pairs[0]["ability_tag"] == "information_extraction"
    assert pairs[1]["ability_tag"] == "temporal_reasoning"


def test_load_qa_pairs_invalid_json_raises(tmp_path: Path) -> None:
    p = tmp_path / "bad.json"
    p.write_text("not json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        load_qa_pairs(p)


def test_load_qa_pairs_non_array_raises(tmp_path: Path) -> None:
    p = tmp_path / "obj.json"
    p.write_text(json.dumps({"key": "value"}), encoding="utf-8")
    with pytest.raises(ValueError, match="must contain a JSON array"):
        load_qa_pairs(p)


def test_load_qa_pairs_malformed_pair_raises(tmp_path: Path) -> None:
    p = tmp_path / "qa.json"
    p.write_text(
        json.dumps([_VALID_PAIR, {"question": "only"}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="pair at index 1"):
        load_qa_pairs(p)
