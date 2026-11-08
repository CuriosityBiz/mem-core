"""Tests for eval.qa_heldout — schema, validation, loading, split_report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from eval.qa_heldout import (
    ABILITY_TAGS,
    load_qa_heldout,
    main,
    split_report,
    validate_heldout_pair,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_VALID_PAIR: dict[str, Any] = {
    "question": "What is the capital of France?",
    "gold_answer": "Paris",
    "source_chunk_ids": ["CAPYBARA-c001", "CAPYBARA-c002"],
    "ability_tag": "information_extraction",
    "answer_model_family": "glm-5.2",
}

_VALID_PAIR_WITH_PROVENANCE: dict[str, Any] = {
    "question": "What is the capital of France?",
    "gold_answer": "Paris",
    "source_chunk_ids": ["CAPYBARA-c001", "CAPYBARA-c002"],
    "ability_tag": "information_extraction",
    "answer_model_family": "glm-5.2",
    "drafted_by": "qa-authorer:kimi-k3",
    "candidate_id": "QAC-001",
    "confidence": "high",
    "evidence_quote": "Some quote",
}

_CORPUS_CHUNK_IDS: set[str] = {
    "CAPYBARA-c000",
    "CAPYBARA-c001",
    "CAPYBARA-c002",
    "CAPYBARA-c007",
    "CAPYBARA-c013",
    "PORTFOLIO2-c012",
    "PORTFOLIO2-c014",
    "PORTFOLIO2-c017",
    "PORTFOLIO2-c019",
    "TANTU2-c000",
    "TROVE-c009",
    "UNKNOWN-c000",  # not referenced
}


@pytest.fixture
def tmp_heldout_file(tmp_path: Path) -> Path:
    """Write a JSON file with two valid held-out pairs."""
    pairs = [
        {
            **_VALID_PAIR_WITH_PROVENANCE,
            "question": "What does the capybara repo contain?",
            "gold_answer": "80 files, +13,739 lines",
        },
        {
            **_VALID_PAIR_WITH_PROVENANCE,
            "question": "When did S0.12 merge?",
            "gold_answer": "PR #13 at 10b0503",
            "source_chunk_ids": ["CAPYBARA-c013"],
            "ability_tag": "temporal_reasoning",
        },
    ]
    p = tmp_path / "heldout.json"
    p.write_text(json.dumps(pairs), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# validate_heldout_pair — happy path
# ---------------------------------------------------------------------------


def test_validate_heldout_pair_accepts_valid() -> None:
    result = validate_heldout_pair(_VALID_PAIR)
    assert isinstance(result, dict)
    assert result["question"] == "What is the capital of France?"
    assert result["source_chunk_ids"] == ["CAPYBARA-c001", "CAPYBARA-c002"]
    assert result["ability_tag"] == "information_extraction"
    assert result["answer_model_family"] == "glm-5.2"
    assert isinstance(result["provenance"], dict)
    assert result["provenance"] == {}


def test_validate_heldout_pair_strips_whitespace() -> None:
    pair = {**_VALID_PAIR, "question": "  hello  ", "answer_model_family": "  x  "}
    result = validate_heldout_pair(pair)
    assert result["question"] == "hello"
    assert result["answer_model_family"] == "x"


def test_validate_heldout_pair_provenance_captures_extras() -> None:
    result = validate_heldout_pair(_VALID_PAIR_WITH_PROVENANCE)
    assert result["provenance"]["drafted_by"] == "qa-authorer:kimi-k3"
    assert result["provenance"]["candidate_id"] == "QAC-001"
    assert result["provenance"]["confidence"] == "high"
    assert result["provenance"]["evidence_quote"] == "Some quote"
    # Core fields must NOT appear in provenance
    assert "question" not in result["provenance"]
    assert "ability_tag" not in result["provenance"]


def test_validate_heldout_pair_all_five_ability_tags_accepted() -> None:
    """All LongMemEval ability tags should pass."""
    for tag in ABILITY_TAGS:
        pair = {**_VALID_PAIR, "ability_tag": tag}
        result = validate_heldout_pair(pair)
        assert result["ability_tag"] == tag


# ---------------------------------------------------------------------------
# validate_heldout_pair — rejection cases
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
def test_validate_heldout_pair_missing_field(field: str) -> None:
    pair = {k: v for k, v in _VALID_PAIR.items() if k != field}
    with pytest.raises(ValueError, match=rf"missing required field: {field!r}"):
        validate_heldout_pair(pair)


def test_validate_heldout_pair_empty_source_chunk_ids() -> None:
    pair = {**_VALID_PAIR, "source_chunk_ids": []}
    with pytest.raises(ValueError, match="source_chunk_ids must be a non-empty list"):
        validate_heldout_pair(pair)


def test_validate_heldout_pair_unknown_ability_tag() -> None:
    pair = {**_VALID_PAIR, "ability_tag": "fake_ability"}
    with pytest.raises(ValueError, match="unknown ability_tag"):
        validate_heldout_pair(pair)


def test_validate_heldout_pair_empty_question_rejected() -> None:
    pair = {**_VALID_PAIR, "question": ""}
    with pytest.raises(ValueError, match="question must be a non-empty string"):
        validate_heldout_pair(pair)


def test_validate_heldout_pair_empty_gold_answer_rejected() -> None:
    pair = {**_VALID_PAIR, "gold_answer": ""}
    with pytest.raises(ValueError, match="gold_answer must be a non-empty string"):
        validate_heldout_pair(pair)


def test_validate_heldout_pair_empty_answer_model_family_rejected() -> None:
    pair = {**_VALID_PAIR, "answer_model_family": ""}
    with pytest.raises(
        ValueError, match="answer_model_family must be a non-empty string"
    ):
        validate_heldout_pair(pair)


# ---------------------------------------------------------------------------
# load_qa_heldout
# ---------------------------------------------------------------------------


def test_load_qa_heldout_from_file(tmp_heldout_file: Path) -> None:
    pairs = load_qa_heldout(tmp_heldout_file)
    assert len(pairs) == 2
    assert pairs[0]["ability_tag"] == "information_extraction"
    assert pairs[1]["ability_tag"] == "temporal_reasoning"
    assert isinstance(pairs[0]["provenance"], dict)
    assert "drafted_by" in pairs[0]["provenance"]


def test_load_qa_heldout_invalid_json_raises(tmp_path: Path) -> None:
    p = tmp_path / "bad.json"
    p.write_text("not json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        load_qa_heldout(p)


def test_load_qa_heldout_non_array_raises(tmp_path: Path) -> None:
    p = tmp_path / "obj.json"
    p.write_text(json.dumps({"key": "value"}), encoding="utf-8")
    with pytest.raises(ValueError, match="must contain a JSON array"):
        load_qa_heldout(p)


def test_load_qa_heldout_malformed_pair_raises(tmp_path: Path) -> None:
    p = tmp_path / "heldout.json"
    p.write_text(
        json.dumps(
            [_VALID_PAIR_WITH_PROVENANCE, {"question": "only"}],
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="pair at index 1"):
        load_qa_heldout(p)


# ---------------------------------------------------------------------------
# split_report
# ---------------------------------------------------------------------------

_DEV_PAIRS: list[dict[str, Any]] = [
    {
        "question": "What is the capital of France?",
        "gold_answer": "Paris",
        "source_chunk_ids": ["CAPYBARA-c000", "CAPYBARA-c001"],
        "ability_tag": "information_extraction",
        "answer_model_family": "glm-5.2",
    },
    {
        "question": "What is the capital of Germany?",
        "gold_answer": "Berlin",
        "source_chunk_ids": ["CAPYBARA-c002", "PORTFOLIO2-c017"],
        "ability_tag": "knowledge_updates",
        "answer_model_family": "glm-5.3",
    },
    {
        "question": "What is the meaning of life?",
        "gold_answer": "42",
        "source_chunk_ids": ["TANTU2-c000"],
        "ability_tag": "abstention",
        "answer_model_family": "glm-5.2",
    },
]

_HELDOUT_PAIRS: list[dict[str, Any]] = [
    {
        "question": "Where was capybara first hosted?",
        "gold_answer": "Private GitHub",
        "source_chunk_ids": ["CAPYBARA-c000"],
        "ability_tag": "information_extraction",
        "answer_model_family": "glm-5.2",
    },
    {
        "question": "Why did S0.12 fail?",
        "gold_answer": "Rust compile errors",
        "source_chunk_ids": ["CAPYBARA-c013", "PORTFOLIO2-c017"],
        "ability_tag": "temporal_reasoning",
        "answer_model_family": "glm-5.3",
    },
]


def test_split_report_session_overlap() -> None:
    """Shared sessions between dev and held-out should appear in session_overlap."""
    report = split_report(_DEV_PAIRS, _HELDOUT_PAIRS, _CORPUS_CHUNK_IDS)
    assert "CAPYBARA" in report["session_overlap"]
    assert "PORTFOLIO2" in report["session_overlap"]
    assert "TANTU2" not in report["session_overlap"]  # only in dev


def test_split_report_chunk_overlap() -> None:
    """Chunks appearing in both dev and held-out should be listed."""
    report = split_report(_DEV_PAIRS, _HELDOUT_PAIRS, _CORPUS_CHUNK_IDS)
    assert "CAPYBARA-c000" in report["chunk_overlap_list"]
    assert "PORTFOLIO2-c017" in report["chunk_overlap_list"]


def test_split_report_invalid_chunk_raises_hard_fail() -> None:
    """Chunks not in corpus should trigger hard_fail."""
    pairs_with_bad_chunk = [
        {
            **_HELDOUT_PAIRS[0],
            "source_chunk_ids": ["GHOST-c000"],
        }
    ]
    report = split_report(_DEV_PAIRS, pairs_with_bad_chunk, _CORPUS_CHUNK_IDS)
    assert report["hard_fail"] is True
    assert "GHOST-c000" in report["invalid_chunks"]


def test_split_report_ability_counts() -> None:
    """Per-ability_tag counts should be correct on both sides."""
    report = split_report(_DEV_PAIRS, _HELDOUT_PAIRS, _CORPUS_CHUNK_IDS)
    assert report["dev_ability_counts"] == {
        "information_extraction": 1,
        "knowledge_updates": 1,
        "abstention": 1,
    }
    assert report["heldout_ability_counts"] == {
        "information_extraction": 1,
        "temporal_reasoning": 1,
    }


def test_split_report_family_counts() -> None:
    """Per-family counts should be correct on both sides."""
    report = split_report(_DEV_PAIRS, _HELDOUT_PAIRS, _CORPUS_CHUNK_IDS)
    assert report["dev_family_counts"] == {"glm-5.2": 2, "glm-5.3": 1}
    assert report["heldout_family_counts"] == {"glm-5.2": 1, "glm-5.3": 1}


def test_split_report_question_overlap_hard_fail() -> None:
    """Identical questions across dev and held-out should flag hard_fail."""
    dev_with_dup = [
        {
            **_DEV_PAIRS[0],
            "question": "What is the capital of France?",
        },
    ]
    heldout_with_dup = [
        {
            **_HELDOUT_PAIRS[0],
            "question": "What is the capital of France?",
        }
    ]
    report = split_report(dev_with_dup, heldout_with_dup, _CORPUS_CHUNK_IDS)
    assert report["hard_fail"] is True
    assert report["question_overlap_flag"] is True
    assert len(report["question_overlap"]) == 1
    assert "What is the capital of France?" in report["question_overlap"]


def test_split_report_no_overlap_ok() -> None:
    """No question overlap and no invalid chunks → hard_fail=False."""
    report = split_report(_DEV_PAIRS, _HELDOUT_PAIRS, _CORPUS_CHUNK_IDS)
    assert report["hard_fail"] is False
    assert report["question_overlap_flag"] is False


def test_split_report_session_counts() -> None:
    """Session lists should be correctly extracted and counted."""
    report = split_report(_DEV_PAIRS, _HELDOUT_PAIRS, _CORPUS_CHUNK_IDS)
    assert set(report["dev_sessions"]) == {"CAPYBARA", "PORTFOLIO2", "TANTU2"}
    assert set(report["heldout_sessions"]) == {"CAPYBARA", "PORTFOLIO2"}


def test_split_report_returns_dict() -> None:
    """split_report returns a plain dict with deterministic keys."""
    report = split_report(_DEV_PAIRS, _HELDOUT_PAIRS, _CORPUS_CHUNK_IDS)
    assert isinstance(report, dict)
    expected_keys = {
        "dev_sessions",
        "heldout_sessions",
        "session_overlap",
        "chunk_overlap_list",
        "dev_ability_counts",
        "heldout_ability_counts",
        "dev_family_counts",
        "heldout_family_counts",
        "question_overlap",
        "question_overlap_flag",
        "invalid_chunks",
        "hard_fail",
    }
    assert set(report.keys()) == expected_keys


# ---------------------------------------------------------------------------
# main — CLI
# ---------------------------------------------------------------------------


def test_cli_check_bad_heldout_ability_tag_exits_1(
    tmp_path: Path,
) -> None:
    """CLI check with a held-out file containing a bad ability_tag exits 1."""
    bad_heldout = tmp_path / "bad_heldout.json"
    bad_heldout.write_text(
        json.dumps(
            [
                {
                    **_VALID_PAIR,
                    "ability_tag": "fake_tag",
                }
            ]
        ),
        encoding="utf-8",
    )
    # Write valid dev and corpus so only heldout validation fails
    good_dev = tmp_path / "dev.json"
    good_dev.write_text(
        json.dumps(
            [
                {
                    "question": "hello",
                    "gold_answer": "world",
                    "source_chunk_ids": ["CAPYBARA-c000"],
                    "ability_tag": "information_extraction",
                    "answer_model_family": "glm-5.2",
                }
            ]
        ),
        encoding="utf-8",
    )
    # Minimal synthetic corpus (eval/data/ is git-ignored imported data;
    # tests must not depend on it). All referenced chunk ids included.
    corpus_path = tmp_path / "corpus.json"
    corpus_path.write_text(
        json.dumps([{"id": chunk_id} for chunk_id in sorted(_CORPUS_CHUNK_IDS)]),
        encoding="utf-8",
    )
    exit_code = main(
        [
            "check",
            "--dev",
            str(good_dev),
            "--heldout",
            str(bad_heldout),
            "--corpus",
            str(corpus_path),
        ]
    )
    assert exit_code == 1
