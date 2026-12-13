"""QA-pair schema, loader, and validator for the mem-core eval harness.

Defines the ``QAPair`` TypedDict matching the five-field schema from
``docs/open-questions.md``, with ``ability_tag`` constrained to the
LongMemEval ability set.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypedDict

ABILITY_TAGS: set[str] = {
    "information_extraction",
    "multi_session_reasoning",
    "temporal_reasoning",
    "knowledge_updates",
    "abstention",
}


class QAPair(TypedDict):
    """A single question-answer pair for evaluation.

    Attributes:
        question: The evaluation question.
        gold_answer: The verifiable ground-truth answer.
        source_chunk_ids: Chunk ids from the harness store.
        ability_tag: One of the five LongMemEval abilities.
        answer_model_family: Model family for MemDelta stratification.
    """

    question: str
    gold_answer: str
    source_chunk_ids: list[str]
    ability_tag: str
    answer_model_family: str


def validate_qa_pair(raw: dict[str, Any]) -> QAPair:
    """Validate and return a ``QAPair`` from *raw* dict data.

    Raises:
        ValueError: If any required field is missing, empty, or invalid.
    """
    required_fields: list[str] = [
        "question",
        "gold_answer",
        "source_chunk_ids",
        "ability_tag",
        "answer_model_family",
    ]

    for field in required_fields:
        if field not in raw:
            raise ValueError(f"missing required field: {field!r}")

    if not isinstance(raw["question"], str) or not raw["question"].strip():
        raise ValueError("question must be a non-empty string")

    if not isinstance(raw["gold_answer"], str) or not raw["gold_answer"].strip():
        raise ValueError("gold_answer must be a non-empty string")

    ids = raw["source_chunk_ids"]
    if not isinstance(ids, list) or not ids:
        raise ValueError("source_chunk_ids must be a non-empty list")

    if raw["ability_tag"] not in ABILITY_TAGS:
        raise ValueError(
            f"unknown ability_tag {raw['ability_tag']!r}; "
            f"must be one of {sorted(ABILITY_TAGS)}"
        )

    fam = raw["answer_model_family"]
    if not isinstance(fam, str) or not fam.strip():
        raise ValueError("answer_model_family must be a non-empty string")

    return QAPair(
        question=raw["question"].strip(),
        gold_answer=raw["gold_answer"].strip(),
        source_chunk_ids=list(ids),
        ability_tag=raw["ability_tag"],
        answer_model_family=fam.strip(),
    )


def load_qa_pairs(path: Path) -> list[QAPair]:
    """Load and validate QA pairs from a JSON file (array of objects).

    Raises:
        ValueError: If any pair fails validation.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("qa_pairs file must contain a JSON array")

    pairs: list[QAPair] = []
    for idx, item in enumerate(data):
        try:
            pairs.append(validate_qa_pair(item))
        except ValueError as exc:
            raise ValueError(f"pair at index {idx}: {exc}") from exc

    return pairs
