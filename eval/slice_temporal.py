"""LongMemEval temporal slice — filter, validate, and export helpers.

Loads the full LMES dataset via ``adapter_longmemeval``, parses every
instance, filters to the temporal-reasoning + knowledge-update families
(including their abstention variants), validates uniqueness of question
texts (required by ``run_eval._load_as_of_sidecar``), and exports
three files:

- **QA pairs** (``eval/data/lmes_temporal_pairs.json``) — filtered
  :class:`QAPair` objects, index-aligned with the sidecar.
- **as_of sidecar** (``eval/data/lmes_temporal_as_of.json``) — ISO
  strings aligned by index with the QA pairs.
- **Corpus** (``eval/data/lmes_temporal_corpus.json``) — deduplicated
  haystack sessions referenced by the filtered pairs' full haystacks
  (not gold-only — retrieval difficulty must be preserved; hybrid and
  +as-of run on identical corpus).

Scoring decision (recorded in ``eval/RESULTS.md``, segment 2.5.1):
all 211 questions are included (205 non-abstention + 6 temporal
abstention + 6 knowledge-update abstention). Global recall/MRR exclude
abstention entirely; per-ability breakdown still tracks abstention as
inverted accuracy (correct). This gives full visibility without
affecting the global metric that drives the gate.

Corpus scope: only sessions referenced by filtered-pair haystacks
(keeps the temp store small while preserving retrieval difficulty).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval.adapter_longmemeval import (
    ParsedInstance,
    chunk_id,
    parse_instance,
    write_pair_files,
)

SLICE_QUESTION_TYPES: tuple[str, ...] = ("temporal-reasoning", "knowledge-update")
"""Original dataset ``question_type`` values that map to the slice families.

Abstention variants (``_abs`` suffix) from these question_types are kept;
abstention from other families (multi-session, single-session-user, etc.)
is excluded to keep the slice at ~211 questions (127 + 72 + 12 abs).
"""

SLICE_OUTPUT_DIR: Path = Path(__file__).parent / "data"
"""Git-ignored output directory for slice files."""

PAIRS_FILE: Path = SLICE_OUTPUT_DIR / "lmes_temporal_pairs.json"
AS_OF_FILE: Path = SLICE_OUTPUT_DIR / "lmes_temporal_as_of.json"
CORPUS_FILE: Path = SLICE_OUTPUT_DIR / "lmes_temporal_corpus.json"


@dataclass(frozen=True)
class SliceSpec:
    """Immutable description of a temporal slice run.

    Attributes:
        total_instances: Total questions in the full dataset.
        slice_size: Questions kept after filtering.
        ability_counts: Count per ability_tag in the slice.
        abstention_count: Abstention questions in the slice.
        non_abstention_count: Non-abstention questions in the slice.
        corpus_session_count: Deduplicated sessions in the corpus export.
    """

    total_instances: int
    slice_size: int
    ability_counts: dict[str, int]
    abstention_count: int
    non_abstention_count: int
    corpus_session_count: int


def filter_temporal_slice(
    instances: list[dict[str, Any]],
) -> tuple[list[ParsedInstance], dict[str, int]]:
    """Parse and filter instances to the temporal slice.

    Parses every instance (for valid ``as_of`` values and chunks used
    by the corpus export) and keeps only those whose original
    ``question_type`` is in :data:`SLICE_QUESTION_TYPES`.  This
    automatically includes the ``_abs`` abstention variants of these
    families (since their question_type is still temporal-reasoning or
    knowledge-update) while excluding abstention from other families.

    Returns:
        ``(parsed, ability_counts)`` — filtered parsed instances and a
        count per ability_tag.
    """
    parsed = [parse_instance(inst) for inst in instances]

    # Track original question_type by index for abstention filtering.
    qt_by_idx: dict[int, str] = {
        idx: inst["question_type"] for idx, inst in enumerate(instances)
    }

    filtered = []
    for idx, inst in enumerate(parsed):
        qt = qt_by_idx[idx]
        if qt in SLICE_QUESTION_TYPES:
            filtered.append(inst)

    ability_counts: dict[str, int] = {}
    for inst in filtered:
        tag = inst.qa_pair["ability_tag"]
        ability_counts[tag] = ability_counts.get(tag, 0) + 1

    return filtered, ability_counts


def validate_unique_questions(
    parsed: list[ParsedInstance],
) -> None:
    """Assert that all question texts are unique.

    ``run_eval._load_as_of_sidecar`` joins the sidecar by question text;
    duplicate question texts cause a ValueError.

    Raises:
        ValueError: If any duplicate question text is found.
    """
    seen: dict[str, int] = {}
    for idx, inst in enumerate(parsed):
        question = inst.qa_pair["question"]
        if question in seen:
            raise ValueError(
                f"duplicate question text (first at index {seen[question]}, "
                f"second at index {idx}): {question[:120]!r}"
            )
        seen[question] = idx


def export_slice(
    parsed: list[ParsedInstance],
    corpus_path: Path,
    pairs_path: Path = PAIRS_FILE,
    sidecar_path: Path = AS_OF_FILE,
) -> dict[str, dict[str, Any]]:
    """Export QA pairs + sidecar + corpus for the temporal slice.

    The corpus includes every session referenced by the filtered
    pairs' **full** haystacks (not just gold sessions), preserving
    retrieval difficulty for both hybrid and +as-of variants.

    Args:
        parsed: Filtered parsed instances.
        corpus_path: Where to write the corpus JSON.
        pairs_path: Where to write the QA pairs JSON (default:
            ``lmes_temporal_pairs.json``).
        sidecar_path: Where to write the as_of sidecar JSON
            (default: ``lmes_temporal_as_of.json``).

    Returns:
        ``{"pairs": n, "corpus_sessions": n}`` — counts for the caller.
    """
    write_pair_files(parsed, pairs_path, sidecar_path)

    # Build the corpus from FULL haystacks of filtered pairs,
    # not just gold sessions — retrieval difficulty must be preserved.
    unique: dict[str, dict[str, Any]] = {}
    for inst in parsed:
        for chunk in inst.chunks:
            unique.setdefault(
                chunk.session_id,
                {
                    "id": chunk_id(chunk.session_id),
                    "content": chunk.content,
                    "event_from": chunk.event_from,
                },
            )

    corpus_path.write_text(json.dumps(list(unique.values())), encoding="utf-8")
    return {"pairs": len(parsed), "corpus_sessions": len(unique)}
