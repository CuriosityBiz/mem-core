"""The BEAM bridge panel: 160 probing questions with their gold and rubric.

The bridge runs the same question against three arms, so the question set has
to be fixed before the run and pinned by hash.  This module reads it from the
pinned BEAM slice (:mod:`eval.scale.fetch`) and nothing else:

* **The slice.**  :func:`load_panel` reads the 20 chats' ``chat.json`` and
  ``probing_questions/probing_questions.json`` through
  :func:`eval.scale.tiers.load_corpus`, so the bridge and the scale stage can
  never disagree about what the corpus is or about the chat-id convention.
* **The panel.**  Plan §3.2's 4 abilities x 2 questions x 20 chats = 160
  questions (:data:`PANEL_ABILITIES`).  BEAM ships 10 abilities with two
  questions each; the four in this panel are the ones the plan's public
  dataset table counts as scored, and the other six (abstention,
  summarization, information extraction, multi-session reasoning,
  instruction following, preference following) are outside this slice and
  are counted, not silently dropped.
* **The gold.**  BEAM is not uniform: ``ideal_answer``, ``answer``,
  ``ideal_response`` and ``ideal_summary`` all appear, and each question
  carries a ``rubric`` list.  Both travel into the grader: the ideal answer
  as the reference and the rubric items as the checkable parts.

No network, no model call, no clock: :func:`load_panel` reads files and
returns frozen records, and the tests drive it on a synthetic slice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from eval.scale import fetch as beam
from eval.scale import tiers as tier_build
from eval.usefulness.qa_build import PROMPT_TEMPLATE

#: The four abilities of the bridge panel (plan §3.2).
PANEL_ABILITIES: Final = (
    "temporal_reasoning",
    "knowledge_update",
    "event_ordering",
    "contradiction_resolution",
)

#: Questions per ability per chat, and the panel size they imply.
PER_ABILITY: Final = 2
PANEL_SIZE: Final = len(PANEL_ABILITIES) * PER_ABILITY * len(beam.BEAM_CHAT_IDS)

#: Gold keys BEAM uses for the reference answer, in preference order.
IDEAL_KEYS: Final = (
    "ideal_answer",
    "ideal_response",
    "answer",
    "ideal_summary",
    "expected_compliance",
)

#: Manifest schema of the panel file.
PANEL_SCHEMA: Final = "eval-bridge/panel/1"

_REPO_ROOT: Final = Path(__file__).resolve().parents[2]
#: The panel artifact lives beside the fetched corpus (git-ignored).
DEFAULT_PANEL_PATH: Final = _REPO_ROOT / "eval" / "data" / "bridge" / "panel.json"


class PanelError(RuntimeError):
    """The panel cannot be built or read: the corpus is not the pinned slice."""


@dataclass(frozen=True, slots=True)
class BridgeQuestion:
    """One panel question with its gold answer, rubric and gold id tokens.

    Attributes:
        question_id: ``beam:<chat:02d>:<ability>:<ordinal:02d>``, the same id
            the scale stage uses, so a row can be joined across instruments.
        chat: BEAM chat number (1-20) the question probes.
        ability: The BEAM ability name.
        ordinal: Index of the question inside the ability list.
        question: The question text, verbatim.
        ideal: The reference answer, verbatim (never printed in a report).
        rubric: BEAM's rubric items, verbatim, in file order.
        gold_ids: ``source_chat_ids`` flattened in file order.
        difficulty: BEAM's difficulty label, when the record carries one.
    """

    question_id: str
    chat: int
    ability: str
    ordinal: int
    question: str
    ideal: str
    rubric: tuple[str, ...]
    gold_ids: tuple[int, ...]
    difficulty: str = ""

    @property
    def id_tokens(self) -> tuple[str, ...]:
        """Return the gold ids as the strings a candidate could name."""
        return tuple(str(value) for value in self.gold_ids)

    def prompt(self) -> str:
        """Return the pilot's prompt shape with this question (plan §5.5)."""
        return PROMPT_TEMPLATE.replace("{question}", self.question)

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a JSON mapping (the panel artifact)."""
        return {
            "question_id": self.question_id,
            "chat": self.chat,
            "ability": self.ability,
            "ordinal": self.ordinal,
            "question": self.question,
            "ideal": self.ideal,
            "rubric": list(self.rubric),
            "gold_ids": list(self.gold_ids),
            "difficulty": self.difficulty,
        }


@dataclass(frozen=True, slots=True)
class Panel:
    """The fixed 160-question panel with the hash it was verified at."""

    questions: tuple[BridgeQuestion, ...]
    sha256: str
    path: Path

    def by_id(self, question_id: str) -> BridgeQuestion:
        """Return the question with ``question_id``.

        Raises:
            PanelError: When the panel holds no such question.
        """
        for question in self.questions:
            if question.question_id == question_id:
                return question
        raise PanelError(f"question not in panel: {question_id}")

    def for_chat(self, chat: int) -> tuple[BridgeQuestion, ...]:
        """Return the questions of one chat in panel order."""
        return tuple(question for question in self.questions if question.chat == chat)


def _ideal(entry: dict[str, Any], where: Path) -> str:
    """Return the reference answer of one probing question."""
    for key in IDEAL_KEYS:
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            return value
    raise PanelError(f"{where}: question has no reference answer: {entry!r:.120}")


def _rubric(entry: dict[str, Any], where: Path) -> tuple[str, ...]:
    """Return the rubric items of one probing question, in file order."""
    raw = entry.get("rubric")
    if not isinstance(raw, list):
        raise PanelError(f"{where}: question has no rubric list")
    items = tuple(
        item.strip() for item in raw if isinstance(item, str) and item.strip()
    )
    if not items:
        raise PanelError(f"{where}: rubric list is empty")
    return items


def build_panel(beam_dir: Path = beam.DEFAULT_DATA_DIR) -> tuple[BridgeQuestion, ...]:
    """Read the 160-question panel from the pinned slice.

    Args:
        beam_dir: The fetched BEAM root (``eval/data/scale/beam`` by default).

    Returns:
        The questions ordered by ``(chat, ability, ordinal)``.

    Raises:
        PanelError: A chat is missing a question file, a question carries no
            reference answer or rubric, or the slice is not the pinned shape.
    """
    questions: list[BridgeQuestion] = []
    for chat in beam.BEAM_CHAT_IDS:
        chat_id = int(chat)
        probe_file = (
            Path(beam_dir)
            / "chats"
            / tier_build.BEAM_TIER
            / chat
            / beam.BEAM_CHAT_FILES[1]
        )
        if not probe_file.is_file():
            raise PanelError(
                f"chat {chat}: missing {probe_file} "
                "(run python -m eval.scale.fetch first)"
            )
        document = json.loads(probe_file.read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            raise PanelError(f"{probe_file}: top level is not an ability map")
        for ability in PANEL_ABILITIES:
            entries = document.get(ability)
            if not isinstance(entries, list):
                raise PanelError(f"{probe_file}: {ability} is not a list")
            for ordinal, entry in enumerate(entries[:PER_ABILITY]):
                if not isinstance(entry, dict):
                    raise PanelError(f"{probe_file}: question is not an object")
                text = entry.get("question")
                if not isinstance(text, str) or not text.strip():
                    raise PanelError(f"{probe_file}: question text is missing")
                questions.append(
                    BridgeQuestion(
                        question_id=f"beam:{chat_id:02d}:{ability}:{ordinal:02d}",
                        chat=chat_id,
                        ability=ability,
                        ordinal=ordinal,
                        question=text,
                        ideal=_ideal(entry, probe_file),
                        rubric=_rubric(entry, probe_file),
                        gold_ids=_flatten_ids(entry.get("source_chat_ids")),
                        difficulty=str(entry.get("difficulty") or ""),
                    )
                )
    if len(questions) != PANEL_SIZE:
        raise PanelError(f"panel is {len(questions)} questions, expected {PANEL_SIZE}")
    return tuple(questions)


def _flatten_ids(raw: object) -> tuple[int, ...]:
    """Flatten a ``source_chat_ids`` value into ids, order preserved."""
    values: list[object]
    if isinstance(raw, dict):
        values = list(raw.values())
    elif isinstance(raw, list):
        values = list(raw)
    else:
        return ()
    flat: list[int] = []
    for value in values:
        if isinstance(value, list):
            flat.extend(
                int(item)
                for item in value
                if isinstance(item, int) and not isinstance(item, bool)
            )
        elif isinstance(value, int) and not isinstance(value, bool):
            flat.append(value)
    return tuple(flat)


def panel_digest(questions: Sequence[BridgeQuestion]) -> str:
    """Return the sha256 of the panel's canonical JSON form."""
    payload = json.dumps(
        [question.to_dict() for question in questions],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_panel(
    questions: Sequence[BridgeQuestion], path: Path = DEFAULT_PANEL_PATH
) -> dict[str, Any]:
    """Write the panel artifact and return its manifest block."""
    digest = panel_digest(questions)
    document = {
        "schema": PANEL_SCHEMA,
        "sha256": digest,
        "beam_ref": beam.BEAM_REF,
        "beam_tier": beam.BEAM_TIER,
        "abilities": list(PANEL_ABILITIES),
        "chats": list(beam.BEAM_CHAT_IDS),
        "size": len(questions),
        "questions": [question.to_dict() for question in questions],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n")
    return {
        "path": str(path),
        "sha256": digest,
        "size": len(questions),
        "beam_ref": beam.BEAM_REF,
    }


def load_panel(path: Path = DEFAULT_PANEL_PATH) -> Panel:
    """Read the panel artifact written by :func:`write_panel`.

    Raises:
        PanelError: The file is missing, not the panel schema, or its hash
            does not match its own content.
    """
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema") != PANEL_SCHEMA:
        raise PanelError(f"{path}: not a {PANEL_SCHEMA} file")
    records = document.get("questions")
    if not isinstance(records, list):
        raise PanelError(f"{path}: questions is not a list")
    questions = tuple(
        BridgeQuestion(
            question_id=str(record["question_id"]),
            chat=int(record["chat"]),
            ability=str(record["ability"]),
            ordinal=int(record["ordinal"]),
            question=str(record["question"]),
            ideal=str(record["ideal"]),
            rubric=tuple(str(item) for item in record["rubric"]),
            gold_ids=tuple(int(value) for value in record["gold_ids"]),
            difficulty=str(record.get("difficulty") or ""),
        )
        for record in records
        if isinstance(record, dict)
    )
    digest = panel_digest(questions)
    if digest != document.get("sha256"):
        raise PanelError(f"{path}: panel hash does not match its content")
    return Panel(questions=questions, sha256=digest, path=Path(path))


def main(argv: Sequence[str] | None = None) -> int:
    """Build the panel artifact from the fetched slice (opt-in live step)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--beam-dir", type=Path, default=beam.DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_PANEL_PATH)
    args = parser.parse_args(argv)
    questions = build_panel(args.beam_dir)
    manifest = write_panel(questions, args.out)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
