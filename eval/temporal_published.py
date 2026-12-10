"""Regrade published rankings alongside Tantu on the same labeled public questions."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from statistics import mean
from typing import Any, cast

from eval.run_temporal_benchmarks import MODEL_ID, MODEL_REVISION
from eval.temporal_fixtures import Evidence, History, Question
from eval.temporal_retrieval import (
    LATENCY_K,
    PUBLIC_BUDGET,
    evaluate,
    hybrid,
    minilm_provider,
)

# The vendor preregistration uses raw distinct record prefix metrics.
UNITS = {"beam": "chat message", "locomo": "dialogue turn", "longmemeval": "session"}
CATEGORIES = {"temporal-reasoning", "knowledge-update"}


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _beam(path: Path) -> Iterator[History]:
    for folder in sorted(
        (d for d in path.iterdir() if d.name.isdecimal()), key=lambda d: int(d.name)
    ):
        evidence = []
        for batch in _read(folder / "chat.json"):
            for turn in batch["turns"]:
                for msg in turn:
                    content = (msg.get("content") or "").strip()
                    if not content:
                        continue
                    role = msg.get("role") or "user"
                    anchor = msg.get("time_anchor")
                    prefix = f"[{anchor}] " if anchor else ""
                    evidence.append(
                        Evidence(str(msg["id"]), f"{prefix}[{role}] {content}")
                    )
        questions = []
        for category, rows in _read(
            folder / "probing_questions/probing_questions.json"
        ).items():
            if category == "abstention":
                continue
            for index, probe in enumerate(rows):
                ids = probe.get("source_chat_ids") or []
                if isinstance(ids, dict):
                    ids = [value for group in ids.values() for value in group]
                questions.append(
                    Question(
                        f"{folder.name}_{category}_{index}",
                        category,
                        probe["question"],
                        tuple(dict.fromkeys(map(str, ids))),
                    )
                )
        yield History(tuple(evidence), tuple(questions))


def _locomo(path: Path) -> Iterator[History]:
    for index, row in enumerate(_read(path)):
        evidence = []
        conv = row["conversation"]
        names = sorted(
            (key for key in conv if re.fullmatch(r"session_\d+", key)),
            key=lambda key: int(key.removeprefix("session_")),
        )
        for name in names:
            date = conv[f"{name}_date_time"]
            for turn in conv[name]:
                if not turn.get("text") or not turn.get("dia_id"):
                    continue
                text = f"[{date}] {turn['speaker']}: {turn['text']}"
                if caption := turn.get("blip_caption"):
                    text += f"\n(image: {caption})"
                evidence.append(Evidence(turn["dia_id"], text))
        questions = tuple(
            Question(
                f"c{index}q{i}",
                f"category-{probe['category']}",
                probe["question"],
                tuple(probe.get("evidence") or ()),
            )
            for i, probe in enumerate(row["qa"])
            if probe["category"] != 5
        )
        yield History(tuple(evidence), questions)


def _longmemeval(path: Path) -> Iterator[History]:
    for row in _read(path):
        category = row["question_type"]
        qid = row["question_id"]
        if category not in CATEGORIES or qid.endswith("_abs"):
            continue
        evidence = []
        for sid, date, turns in zip(
            row["haystack_session_ids"],
            row["haystack_dates"],
            row["haystack_sessions"],
            strict=True,
        ):
            text = "\n".join(
                f"{turn['role']}: {turn['content']}"
                for turn in turns
                if turn["content"].strip()
            )
            if text:
                evidence.append(Evidence(sid, f"[{date}]\n{text}"))
        question = Question(
            qid, category, row["question"], tuple(row["answer_session_ids"])
        )
        yield History(tuple(evidence), (question,))


def paired_histories(
    histories: Iterator[History], reference: dict[str, list[str]], limit: int | None
) -> tuple[list[History], dict[str, int]]:
    """Select exact reported question IDs with valid gold and returned records."""
    counts: Counter[str] = Counter()
    skips: Counter[str] = Counter()
    matched = []
    for history in histories:
        ids = {item.id for item in history.evidence}
        questions = []
        for question in history.questions:
            if question.id not in reference:
                continue
            if len(ids) != len(history.evidence):
                skips["duplicate_source_ids"] += 1
                continue
            if not question.gold or not ids.issuperset(question.gold):
                skips["incomplete_gold"] += 1
                continue
            if not ids.issuperset(reference[question.id]):
                skips["unknown_reference_record"] += 1
                continue
            if limit is not None and counts[question.category] >= limit:
                skips["category_limit"] += 1
                continue
            counts[question.category] += 1
            questions.append(question)
        if questions:
            matched.append(History(history.evidence, tuple(questions)))
    return matched, dict(skips)


def native_at_five(ranked: list[str], gold: tuple[str, ...]) -> tuple[bool, bool]:
    """Use binary any/all over the first five distinct raw source records."""
    top = set(list(dict.fromkeys(ranked))[:LATENCY_K])
    return bool(top.intersection(gold)), top.issuperset(gold)


def _comparison(
    histories: list[History], reference: dict[str, list[str]], tantu: dict[str, Any]
) -> dict[str, Any]:
    rows = []
    for history in histories:
        for q in history.questions:
            ours = tantu[q.id]["ranked"]
            vendor = reference[q.id]
            a_hit, a_all = native_at_five(ours, q.gold)
            b_hit, b_all = native_at_five(vendor, q.gold)
            rows.append(
                {
                    "question_id": q.id,
                    "category": q.category,
                    "gold": q.gold,
                    "tantu_ranked": ours,
                    "reference_ranked": vendor,
                    "tantu_hit": a_hit,
                    "tantu_all": a_all,
                    "reference_hit": b_hit,
                    "reference_all": b_all,
                }
            )
    return {
        "questions": len(rows),
        "metrics": {
            name: {
                "hit@5": mean(row[f"{name}_hit"] for row in rows),
                "all_evidence@5": mean(row[f"{name}_all"] for row in rows),
            }
            for name in ("tantu", "reference")
        },
        "rows": rows,
    }


def main() -> None:
    """Run MiniLM against a local official dataset and published ranking JSONL."""
    loaders = {"beam": _beam, "locomo": _locomo, "longmemeval": _longmemeval}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=loaders, required=True)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--max-per-category", type=int)
    args = parser.parse_args()
    if args.max_per_category is not None and args.max_per_category < 1:
        parser.error("--max-per-category must be positive")
    data = args.reference.read_bytes()
    source = [json.loads(line) for line in data.splitlines() if line.strip()]
    reference = {row["qid"]: row["ranked"] for row in source}
    if len(reference) != len(source):
        parser.error("Reference file contains repeated question IDs")
    histories, skips = paired_histories(
        loaders[args.dataset](args.input), reference, args.max_per_category
    )
    try:
        provider = minilm_provider()
    except (OSError, ValueError) as error:
        parser.exit(1, f"Pinned MiniLM input unavailable: {error}\n")
    report = asyncio.run(
        evaluate(
            histories,
            provider,
            modes={"hybrid": hybrid},
            budget=PUBLIC_BUDGET,
            progress=True,
            evidence_unit=UNITS[args.dataset],
            latency_repeats=2,
        )
    )
    latency = cast(dict[str, Any], report["latency"])
    pass_rows = latency["modes"]["hybrid"]
    comparison = _comparison(histories, reference, pass_rows[0]["questions"])
    result = {
        "dataset": args.dataset,
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "unit": UNITS[args.dataset],
        "reference_sha256": hashlib.sha256(data).hexdigest(),
        "reference_row_count": len(source),
        "matched_histories": len(histories),
        "excluded_matched_ids": skips,
        "context_policy": "Raw distinct top five, no token cap",
        "rankings_match_between_repeats": all(
            row["ranked"] == pass_rows[1]["questions"][qid]["ranked"]
            for qid, row in pass_rows[0]["questions"].items()
        ),
        "comparison": comparison,
        "latency": latency,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
