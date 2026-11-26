"""Adapt official local benchmark downloads without using answer text as evidence."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

from eval.temporal_fixtures import AnswerReference, Evidence, History, Question

LONGMEM_TYPES = {"temporal-reasoning", "knowledge-update"}
BEAM_TYPES = {
    "temporal_reasoning",
    "knowledge_update",
    "event_ordering",
    "contradiction_resolution",
}


def _history(evidence: list[Evidence], questions: list[Question]) -> History:
    """Keep only questions whose complete published gold resolves in the corpus."""
    ids = {item.id for item in evidence}
    if len(ids) != len(evidence):
        raise ValueError("Duplicate evidence IDs in one history")
    labeled = tuple(q for q in questions if q.gold and ids.issuperset(q.gold))
    return History(tuple(evidence), labeled, len(questions) - len(labeled))


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def longmemeval(
    path: Path, *, max_per_category: int | None = None
) -> Iterator[History]:
    """Use official evidence turns in the LongMemEval-S temporal/update slices."""
    counts: Counter[str] = Counter()
    for row in _read(path):
        category = row["question_type"]
        question_id = row["question_id"]
        if category not in LONGMEM_TYPES or question_id.endswith("_abs"):
            continue
        if max_per_category is not None and counts[category] >= max_per_category:
            continue
        counts[category] += 1
        evidence: list[Evidence] = []
        gold = []
        answer_sessions = set(row["answer_session_ids"])
        flagged_sessions = set()
        sessions = zip(
            row["haystack_session_ids"],
            row["haystack_dates"],
            row["haystack_sessions"],
            strict=True,
        )
        for position, (sid, day, turns) in enumerate(sessions, 1):
            observed = datetime.strptime(day, "%Y/%m/%d (%a) %H:%M").isoformat()
            for index, turn in enumerate(turns, 1):
                item_id = f"{position}/{sid}:{index}"
                evidence.append(
                    Evidence(item_id, turn["content"], observed_at=observed)
                )
                if sid in answer_sessions and turn.get("has_answer") is True:
                    gold.append(item_id)
                    flagged_sessions.add(sid)

        question = Question(
            question_id,
            category,
            row["question"],
            tuple(gold) if flagged_sessions == answer_sessions else (),
            reference=AnswerReference(
                row.get("answer"), question_date=row.get("question_date")
            ),
        )
        yield _history(evidence, [question])


def locomo(path: Path) -> Iterator[History]:
    """Use LoCoMo-10's temporal questions and published dialogue IDs."""
    for row in _read(path):
        evidence: list[Evidence] = []
        conversation = row["conversation"]
        for key, turns in conversation.items():
            if re.fullmatch(r"session_\d+", key):
                day = conversation[f"{key}_date_time"]
                observed = datetime.strptime(day, "%I:%M %p on %d %B, %Y").isoformat()
                evidence.extend(
                    Evidence(turn["dia_id"], turn["text"], observed_at=observed)
                    for turn in turns
                )
        questions = [
            Question(
                f"{row['sample_id']}:{i}",
                "temporal",
                probe["question"],
                tuple(
                    item
                    for label in probe.get("evidence", [])
                    for item in re.split(r"[\s;,]+", label.strip())
                    if item
                ),
                reference=AnswerReference(probe.get("answer")),
            )
            for i, probe in enumerate(row["qa"], 1)
            if probe["category"] == 2
        ]
        yield _history(evidence, questions)


def beam(path: Path) -> Iterator[History]:
    """Read the official chats/100K JSON layout and exact source_chat_ids."""
    for folder in sorted(
        (p for p in path.iterdir() if p.name.isdecimal()), key=lambda p: int(p.name)
    ):
        evidence = [
            Evidence(str(message["id"]), message["content"])
            for batch in _read(folder / "chat.json")
            for turn in batch["turns"]
            for message in turn
        ]
        questions = []
        probes = _read(folder / "probing_questions" / "probing_questions.json")
        for category, rows in probes.items():
            if category not in BEAM_TYPES:
                continue
            for i, probe in enumerate(rows, 1):
                labels = probe.get("source_chat_ids")
                if isinstance(labels, dict):
                    labels = [value for group in labels.values() for value in group]
                gold = (
                    tuple(str(item) for item in labels)
                    if isinstance(labels, list)
                    else ()
                )
                questions.append(
                    Question(
                        f"{folder.name}:{category}:{i}",
                        category,
                        probe["question"],
                        gold,
                        reference=AnswerReference(
                            probe.get("answer", probe.get("ideal_answer")),
                            probe.get("rubric"),
                        ),
                    )
                )
        yield _history(evidence, questions)


def memops(path: Path) -> Iterator[History]:
    """Measure longitudinal provenance recovery in injected MemOps histories."""
    for file in sorted(path.glob("*.json")):
        row = _read(file)
        evidence: list[Evidence] = []
        injected: dict[int, list[Evidence]] = {}
        for segment in row["conversations"]:
            segment_id = segment["segment_index"]
            turns = [
                Evidence(f"{segment_id}:{index}", turn["content"])
                for index, turn in enumerate(segment["dialogue"], 1)
            ]
            evidence.extend(turns)
            if segment["evidence_inserted"]:
                injected.setdefault(segment["evidence_segment_index"], []).extend(turns)
        questions = []
        for probe in row["answer"]:
            if probe["evaluation_setting"] != "longitudinal_operation":
                continue
            gold: list[str] = []
            # Provenance positions are in the original evidence conversation, not
            # the injected one. Resolve verbatim quotes only inside the mapped
            # carrier segment, requiring an unambiguous match for every span.
            for span in probe["gold_provenance"]:
                quote = span["quote"].strip()
                matches = [
                    item.id
                    for item in injected.get(span["segment_index"], [])
                    if quote and quote in item.text
                ]
                if len(matches) != 1:
                    gold = []
                    break
                gold.extend(matches)
            questions.append(
                Question(
                    f"{file.stem}:{probe['question_pair_id']}",
                    probe["evaluation_category"],
                    probe["question"],
                    tuple(dict.fromkeys(gold)),
                    reference=AnswerReference(
                        probe.get("expected_answer"),
                        probe.get("judge_rubric"),
                        source={
                            **probe,
                            "source_file": file.name,
                            "operation_type": row.get("operation_type"),
                            "target_fact": row.get("target_fact"),
                        },
                    ),
                )
            )
        yield _history(evidence, questions)


LOADERS = {"longmemeval": longmemeval, "locomo": locomo, "beam": beam, "memops": memops}
