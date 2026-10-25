"""QA-pair schema, loader, validator, and split-report for the held-out set.

Mirrors ``eval/qa_pairs.py`` surface with a ``provenance`` field added.

Provenance note:
    Held-out rows are **engine-pinned** like all rows; switching engines
    invalidates rows (1.18 mechanism).  This run is mxbai ST fp32 — no
    GGUF note needed here.

Usage::

    python -m eval.qa_heldout check [--dev PATH] [--heldout PATH] [--corpus PATH]

The held-out leg runs through the same ``run_eval`` runner (``--dataset
eval/data/qa_heldout.json``); nothing is special-cased in the scorer.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, TypedDict

from eval.qa_pairs import ABILITY_TAGS


class HeldOutPair(TypedDict):
    """A single held-out question-answer pair for evaluation.

    Attributes:
        question: The evaluation question.
        gold_answer: The verifiable ground-truth answer.
        source_chunk_ids: Chunk ids from the harness store.
        ability_tag: One of the five LongMemEval abilities.
        answer_model_family: Model family for MemDelta stratification.
        provenance: Extra metadata (drafted_by, candidate_id, confidence,
            evidence_quote, etc.).
    """

    question: str
    gold_answer: str
    source_chunk_ids: list[str]
    ability_tag: str
    answer_model_family: str
    provenance: dict[str, Any]


_REQUIRED_FIELDS: list[str] = [
    "question",
    "gold_answer",
    "source_chunk_ids",
    "ability_tag",
    "answer_model_family",
]


def validate_heldout_pair(raw: dict[str, Any]) -> HeldOutPair:
    """Validate and return a ``HeldOutPair`` from *raw* dict data.

    Validates the five core schema fields with the same rules as
    ``qa_pairs.validate_qa_pair``, collects any remaining keys into a
    ``provenance`` dict.

    Raises:
        ValueError: If any required field is missing, empty, or invalid.
    """
    # --- core field validation (mirror qa_pairs semantics) ------------------
    for field in _REQUIRED_FIELDS:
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

    # --- provenance: collect extras ----------------------------------------
    provenance: dict[str, Any] = {}
    for key, value in raw.items():
        if key not in _REQUIRED_FIELDS:
            provenance[key] = value

    return HeldOutPair(
        question=raw["question"].strip(),
        gold_answer=raw["gold_answer"].strip(),
        source_chunk_ids=list(ids),
        ability_tag=raw["ability_tag"],
        answer_model_family=fam.strip(),
        provenance=provenance,
    )


def load_qa_heldout(path: Path) -> list[HeldOutPair]:
    """Load and validate held-out QA pairs from a JSON file (array of objects).

    Raises:
        ValueError: If any pair fails validation.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("qa_heldout file must contain a JSON array")

    pairs: list[HeldOutPair] = []
    for idx, item in enumerate(data):
        try:
            pairs.append(validate_heldout_pair(item))
        except ValueError as exc:
            raise ValueError(f"pair at index {idx}: {exc}") from exc

    return pairs


def split_report(
    dev_pairs: list[dict[str, Any]],
    heldout_pairs: list[dict[str, Any]],
    corpus_chunk_ids: set[str],
) -> dict[str, Any]:
    """Compute split characteristics between dev and held-out sets.

    Pure function — deterministic key order, no side effects.  Returns
    a dict suitable for CLI table rendering.

    Args:
        dev_pairs: Dev QA pairs (dicts with standard fields).
        heldout_pairs: Held-out QA pairs (dicts with standard fields).
        corpus_chunk_ids: All valid chunk ids in the corpus.

    Returns:
        Dict with keys: dev_sessions, heldout_sessions, session_overlap,
        chunk_overlap_list, dev_ability_counts, heldout_ability_counts,
        dev_family_counts, heldout_family_counts, question_overlap,
        question_overlap_flag, hard_fail.
    """

    # --- session extraction from chunk ids ---------------------------------
    def _sessions(pairs: list[dict[str, Any]]) -> list[str]:
        sessions: set[str] = set()
        for p in pairs:
            for cid in p.get("source_chunk_ids", []):
                # Session is the prefix before the first dash followed by digits
                parts = cid.rsplit("-", 1)
                if parts:
                    sessions.add(parts[0])
        return sorted(sessions)

    dev_sessions = _sessions(dev_pairs)
    heldout_sessions = _sessions(heldout_pairs)

    # --- session overlap ---------------------------------------------------
    session_overlap = sorted(set(dev_sessions) & set(heldout_sessions))

    # --- chunk overlap (chunks in both sets) --------------------------------
    dev_chunks: set[str] = set()
    for p in dev_pairs:
        dev_chunks.update(p.get("source_chunk_ids", []))

    heldout_chunks: set[str] = set()
    for p in heldout_pairs:
        heldout_chunks.update(p.get("source_chunk_ids", []))

    chunk_overlap = sorted(dev_chunks & heldout_chunks)

    # --- validate chunk ids against corpus ---------------------------------
    invalid_chunks: set[str] = set()
    for p in heldout_pairs:
        for cid in p.get("source_chunk_ids", []):
            if cid not in corpus_chunk_ids:
                invalid_chunks.add(cid)

    # --- per-ability_tag counts --------------------------------------------
    dev_ability_counts: dict[str, int] = {}
    for p in dev_pairs:
        tag = p.get("ability_tag", "")
        dev_ability_counts[tag] = dev_ability_counts.get(tag, 0) + 1

    heldout_ability_counts: dict[str, int] = {}
    for p in heldout_pairs:
        tag = p.get("ability_tag", "")
        heldout_ability_counts[tag] = heldout_ability_counts.get(tag, 0) + 1

    # --- per-family counts -------------------------------------------------
    dev_family_counts: dict[str, int] = {}
    for p in dev_pairs:
        fam = p.get("answer_model_family", "")
        dev_family_counts[fam] = dev_family_counts.get(fam, 0) + 1

    heldout_family_counts: dict[str, int] = {}
    for p in heldout_pairs:
        fam = p.get("answer_model_family", "")
        heldout_family_counts[fam] = heldout_family_counts.get(fam, 0) + 1

    # --- question overlap (hard failure) -----------------------------------
    dev_questions: set[str] = set()
    for p in dev_pairs:
        q = p.get("question", "").strip()
        if q:
            dev_questions.add(q)

    heldout_questions: set[str] = set()
    for p in heldout_pairs:
        q = p.get("question", "").strip()
        if q:
            heldout_questions.add(q)

    question_overlap = sorted(dev_questions & heldout_questions)
    question_overlap_flag = len(question_overlap) > 0

    # --- hard fail ---------------------------------------------------------
    hard_fail = question_overlap_flag or bool(invalid_chunks)

    return {
        "dev_sessions": dev_sessions,
        "heldout_sessions": heldout_sessions,
        "session_overlap": session_overlap,
        "chunk_overlap_list": chunk_overlap,
        "dev_ability_counts": dict(sorted(dev_ability_counts.items())),
        "heldout_ability_counts": dict(sorted(heldout_ability_counts.items())),
        "dev_family_counts": dict(sorted(dev_family_counts.items())),
        "heldout_family_counts": dict(sorted(heldout_family_counts.items())),
        "question_overlap": question_overlap,
        "question_overlap_flag": question_overlap_flag,
        "invalid_chunks": sorted(invalid_chunks),
        "hard_fail": hard_fail,
    }


def _print_table(report: dict[str, Any]) -> None:
    """Pretty-print split_report as a compact table."""
    print("=" * 72)
    print("SPLIT REPORT: dev vs held-out")
    print("=" * 72)

    def _section(title: str) -> None:
        print(f"\n{'─' * 40}")
        print(f"  {title}")
        print(f"{'─' * 40}")

    _section("Sessions")
    print(f"  dev sessions ({len(report['dev_sessions'])}): {report['dev_sessions']}")
    print(
        f"  held-out sessions ({len(report['heldout_sessions'])}): "
        f"{report['heldout_sessions']}"
    )
    print(
        f"  session overlap ({len(report['session_overlap'])}): "
        f"{report['session_overlap']}"
    )

    _section("Chunk overlap")
    print(
        f"  overlapping chunks ({len(report['chunk_overlap_list'])}): "
        f"{report['chunk_overlap_list']}"
    )
    if report["invalid_chunks"]:
        print(f"  invalid chunks (not in corpus): {report['invalid_chunks']}")

    _section("Ability distribution")
    dev_ab = report["dev_ability_counts"]
    ho_ab = report["heldout_ability_counts"]
    all_tags = sorted(set(dev_ab) | set(ho_ab))
    for tag in all_tags:
        dc = dev_ab.get(tag, 0)
        hc = ho_ab.get(tag, 0)
        print(f"  {tag:30s}  dev: {dc:3d}  held-out: {hc:3d}")

    _section("Family distribution")
    dev_fc = report["dev_family_counts"]
    ho_fc = report["heldout_family_counts"]
    all_fams = sorted(set(dev_fc) | set(ho_fc))
    for fam in all_fams:
        dc = dev_fc.get(fam, 0)
        hc = ho_fc.get(fam, 0)
        print(f"  {fam:20s}  dev: {dc:3d}  held-out: {hc:3d}")

    _section("Question overlap")
    if report["question_overlap"]:
        print(f"  OVERLAPPING QUESTIONS ({len(report['question_overlap'])}):")
        for q in report["question_overlap"]:
            print(f"    - {q[:100]}{'...' if len(q) > 100 else ''}")
    else:
        print("  No overlapping questions — OK")

    print(f"\n{'=' * 72}")
    if report["hard_fail"]:
        print("RESULT: HARD FAIL")
    else:
        print("RESULT: OK (no hard violations)")
    print("=" * 72)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for split verification.

    Usage::

        python -m eval.qa_heldout check [--dev PATH] [--heldout PATH] [--corpus PATH]

    Default paths:
        dev:         eval/data/qa_pairs.json
        heldout:     eval/data/qa_heldout.json
        corpus:      eval/data/corpus.json

    Exit codes:
        0 — split verification passed (no hard violations).
        1 — hard violation detected (question overlap or invalid chunks).
    """
    parser = argparse.ArgumentParser(
        description="QA held-out set verification",
    )
    parser.add_argument(
        "command",
        choices=["check"],
        help="Command to run",
    )
    parser.add_argument(
        "--dev",
        type=Path,
        default=Path("eval/data/qa_pairs.json"),
        help="Path to dev QA pairs JSON",
    )
    parser.add_argument(
        "--heldout",
        type=Path,
        default=Path("eval/data/qa_heldout.json"),
        help="Path to held-out QA pairs JSON",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("eval/data/corpus.json"),
        help="Path to corpus JSON",
    )

    args = parser.parse_args(argv)

    # Load corpus chunk ids
    with open(args.corpus, encoding="utf-8") as f:
        corpus_data = json.load(f)
    if not isinstance(corpus_data, list):
        print("ERROR: corpus must contain a JSON array", file=sys.stderr)
        return 1
    corpus_chunk_ids = {r["id"] for r in corpus_data}

    # --- load dev and held-out pairs via validators (fail-fast on bad schema) --
    from eval.qa_pairs import load_qa_pairs

    try:
        dev_pairs = load_qa_pairs(args.dev)
    except ValueError as exc:
        print(f"ERROR: dev QA pairs invalid: {exc}", file=sys.stderr)
        return 1

    try:
        heldout_pairs = load_qa_heldout(args.heldout)
    except ValueError as exc:
        print(f"ERROR: held-out QA pairs invalid: {exc}", file=sys.stderr)
        return 1

    report = split_report(list(dev_pairs), list(heldout_pairs), corpus_chunk_ids)
    _print_table(report)

    if report["hard_fail"]:
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
