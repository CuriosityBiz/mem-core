"""Write phase (W1) — the extractor and ``loci_save`` actually write a store.

Segment W1 of the usefulness evaluation.  The pilot's memory arms read a store
the *evaluator* mined; this module runs the product's own write path and then
asks the readers to answer from what the product wrote.

Plan references.  Design ``docs/plan/2026-12-30-loci-usefulness-eval.md`` §5.8
(handoff row procedure) runs the earlier task of a case in a separate write
phase: an ON cell whose ``mcp.json`` declares ``loci_save`` — the only phase
with a writable store — the driver verifies which authorized facts the source
session saved (the *capture*), counts a capture failure when a required fact is
missing, freezes the written store with its fingerprint and branches it
read-only to the readers.  §6 seam S5 is the extension's knobs:
``LOCI_MEMORY_HOOKS=extract|all``, ``LOCI_MEMORY_EXTRACTOR`` (the model-backed
extractor), ``LOCI_MEMORY_CLOUD_BRIEF``.  Loop memo
``docs/plan/2026-12-31-loci-loop-eval-research.md`` D1 is extraction quality on
the write side and D2 is compounding — the second source session on top of the
first store.

The three phases, one module:

1. **Source** — :func:`source_spec` builds the write cell: condition ``on``,
   arm ``on-write`` (launcher seam, W1), ``LOCI_MEMORY_HOOKS=all``, a
   model-backed ``LOCI_MEMORY_EXTRACTOR``, ``loci_save`` in the tool
   allowlist, and a store copy that is *not* frozen at ``0444``.  The store it
   copies is empty on purpose (:func:`empty_seed_store`): a capture rate only
   means something when nothing was in the store beforehand, so every reader
   answer traces back to what this session wrote.
2. **Capture** — :func:`diff_store` reads the rows the session added (ids,
   created_at, topic) and :func:`score_capture` matches each case's gold facts
   against them; a fact with no matching row is a capture failure, and the
   case's capture rate is reported whether or not it fails (§5.8).
3. **Freeze and read** — :func:`freeze_store` checkpoints the WAL (seam S11:
   an extraction writes into the sidecar, not the file), fingerprints, and
   drops the file to ``0444``; :func:`reader_specs` then builds OFF, FILES and
   ON cells over that frozen store, FILES through the same
   :mod:`eval.usefulness.files_arm` parity path as R5.

The extraction gate is the extension's, and it is real: ``agent_settled``
extracts only when the branch holds at least ``LOCI_MEMORY_EXTRACT_MIN_MSGS``
user+assistant messages carrying text (``extensions/orca-loci-memory/index.ts``
line 741, default 12).  A one-prompt run holds two such messages, so a source
prompt that is a single question would never extract.  :func:`source_prompt`
therefore scripts a work session of :data:`SOURCE_STEPS` steps — one tool call
and one sentence each — so the session holds :data:`SOURCE_MESSAGE_TARGET`
text messages, one more than the gate.  ``LOCI_MEMORY_EXTRACT_INTERVAL_S`` is
pinned to ``0`` so the throttle cannot swallow the window, and
``LOCI_MEMORY_EXTRACT_INPUT_CHARS`` to the product default the extractor
actually reads, which bounds the material the prompt may carry.

The module is import-safe and needs no network; its CLI is the seam a batch
driver shells out to::

    python -m eval.usefulness.write_phase plan --beam-dir <beam> \\
        --tasks-file <tasks.json>
    python -m eval.usefulness.write_phase run --batch-dir <batch> \\
        --model ollama-cloud/glm-5.4
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from eval.usefulness import files_arm, report, store_sandbox
from eval.usefulness.launchers import pi as launcher
from eval.usefulness.run import (
    BatchLayout,
    CellOutcome,
    Task,
    TasksFile,
    default_agent_dir,
    default_source_store,
    launch_cell,
)

# ---------------------------------------------------------------------------
# Schema, pins and the gate
# ---------------------------------------------------------------------------

#: Schema of the write-phase manifest.
SCHEMA: Final = "eval-usefulness/write-phase/1"

#: The condition of a source (write) cell: an ON cell, always.
SOURCE_CONDITION: Final = "on"

#: The launcher arm of a source cell (the only writable arm).
SOURCE_ARM: Final = "on-write"

#: Reader arms, in report order (§5.8 step 4).
READER_CONDITIONS: Final = ("off", "files", "on")

#: The extension's extraction gate: ``LOCI_MEMORY_EXTRACT_MIN_MSGS`` default,
#: the count of user+assistant messages carrying text that a window must reach
#: before ``agent_settled`` extracts (``index.ts`` line 741).
EXTRACT_MIN_MSGS: Final = 12

#: How many invocations the source session is driven in.  A one-prompt run
#: holds two text messages and the gate is 12, so the write phase sends one
#: prompt per step, each continuing the same session: every prompt adds a user
#: message and an assistant message, and :data:`SOURCE_MESSAGE_TARGET` is the
#: session's text-message count once the last one lands (strictly more than the
#: gate).  :data:`SOURCE_STEPS` is the note per prompt, one block of material.
SOURCE_PROMPTS: Final = 7
SOURCE_STEPS: Final = SOURCE_PROMPTS
SOURCE_MESSAGE_TARGET: Final = 2 * SOURCE_PROMPTS

#: Extra prompts a source session may add when its replies carried too little
#: text to cross the gate: a model that answers a step with a bare tool call
#: contributes no text message, so the script tops up until the gate is beaten
#: (the first live source session reached 9 and 10 messages this way).
SOURCE_TOPUP_MAX: Final = 5

#: ``LOCI_MEMORY_*`` values a source cell pins on top of the launcher's own.
#: ``INTERVAL_S=0`` removes the throttle that would swallow the second window;
#: ``INPUT_CHARS`` is the product default, so the material the prompt carries is
#: exactly what the extractor reads.
SOURCE_GATE_ENV: Final = (
    ("LOCI_MEMORY_EXTRACT_MIN_MSGS", str(EXTRACT_MIN_MSGS)),
    ("LOCI_MEMORY_EXTRACT_INTERVAL_S", "0"),
    ("LOCI_MEMORY_EXTRACT_INPUT_CHARS", "24000"),
    ("LOCI_MEMORY_EXTRACT_TOOLS", "off"),
    ("LOCI_MEMORY_EXTRACT_MAX_CANDS", "4"),
)

#: Characters of case material a source prompt carries (below the extractor's
#: input bound, leaving room for the session's own turns).
MATERIAL_CHARS: Final = 12_000

#: Default model-backed extractor when the caller names none: the agent's own
#: model, so the extractor shares the cell's provider, credential and price row
#: (the product default is the local ``Lemonade/Qwen4-35B-A3B-UD-Q6_K_XL-Loom``,
#: which the eval image cannot reach — see the W1 report's deviations).
EXTRACTOR_SAME_AS_AGENT: Final = ""

#: Bounded parallelism (owner directive 2027-01-01): sources, reader cells and
#: grading each run four at a time.  Wall clock is not a compared metric here.
DEFAULT_WORKERS: Final = 4

#: Completion cap of a source cell: one completion per scripted step plus slack,
#: never enough to loop.
SOURCE_MAX_COMPLETIONS: Final = 18

#: Completion cap of a reader cell (§7 step 6 default).
READER_MAX_COMPLETIONS: Final = 20

#: Attempts a reader cell gets when it ends invalid: a credential the agent
#: pasted into its transcript says something about that run, not about the arm.
READER_ATTEMPTS: Final = 2

#: Wall-clock caps: a source session replays material and writes notes, a
#: reader answers one question.
SOURCE_TIMEOUT_S: Final = 1_200.0
READER_TIMEOUT_S: Final = 600.0

#: Directory names inside the batch root.
SOURCES_NAME: Final = "sources"
WRITTEN_NAME: Final = "written"
READERS_NAME: Final = "readers"
SEED_NAME: Final = "seed"

#: Store file name every phase uses (the launcher copies ``mem-core.db``).
STORE_DB_NAME: Final = launcher.STORE_DB_NAME

#: A token starts and ends alphanumeric: trailing punctuation is never part
#: of a fact token, so "embedder." and "embedder" are the same token.
_TOKEN_RE: Final = re.compile(r"[a-z0-9](?:[a-z0-9._/:+-]*[a-z0-9])?")

#: Words that carry no fact: filtered before a token can become a fact token.
STOPWORDS: Final = frozenset(
    """
    about above after again against all also and any are because been before
    being below between both but can could did does doing down during each
    few for from further had has have having here how into its itself just
    more most not now off once only other our out over own same should since
    some such than that the their them then there these they this those
    through under until very was were what when where which while who whom
    why will with would you your yours user users said says say tell asked
    answer based provided chat information related mention mentioned project
    """.split()
)


class WritePhaseError(RuntimeError):
    """The write phase cannot run: a case, a store or a seam is unusable."""


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------


def tokens_of(text: str) -> tuple[str, ...]:
    """Return the lowercase word tokens of ``text``, stopwords removed."""
    return tuple(
        match.group(0)
        for match in _TOKEN_RE.finditer(text.lower())
        if match.group(0) not in STOPWORDS
    )


def distinctive_tokens(text: str, *, minimum: int = 4) -> tuple[str, ...]:
    """Return the fact-bearing tokens of ``text``: words ≥ ``minimum`` or numbers.

    A date, a count and a name are the things a memory has to keep; a short
    function word is not.  Digits are always kept, whatever their length.
    """
    seen: dict[str, None] = {}
    for token in tokens_of(text):
        if len(token) >= minimum or any(char.isdigit() for char in token):
            seen.setdefault(token, None)
    return tuple(seen)


def _sha256_text(text: str) -> str:
    """Return the lowercase hex sha256 of ``text``."""
    return hashlib.sha256(text.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GoldFact:
    """One fact the source session has to save, and the tokens that prove it.

    Attributes:
        fact_id: Stable id of the fact inside its case.
        statement: The fact as the case states it (never printed in a report).
        tokens: Lower-case tokens that must all appear in one written memory.
        question_id: The reader question this fact answers, when it has one.
    """

    fact_id: str
    statement: str
    tokens: tuple[str, ...]
    question_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a JSON mapping."""
        return {
            "fact_id": self.fact_id,
            "statement": self.statement,
            "tokens": list(self.tokens),
            "question_id": self.question_id,
        }


@dataclass(frozen=True, slots=True)
class ReaderQuestion:
    """One question a reader cell answers from the written store.

    Attributes:
        question_id: Stable id (BEAM's ``beam:<chat>:<ability>:<ordinal>``).
        text: The bare question, which is what a grader sees.
        prompt: The task prompt the reader receives (§5.5 shape).
        gold: The reference answer (kept out of every report).
        rubric: Checkable parts of the answer, verbatim from the dataset.
        gold_ids: Source ids the dataset expects the answer to name.
    """

    question_id: str
    text: str
    prompt: str
    gold: str
    rubric: tuple[str, ...] = ()
    gold_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a JSON mapping (gold included: batch-internal)."""
        return {
            "question_id": self.question_id,
            "text": self.text,
            "prompt": self.prompt,
            "gold": self.gold,
            "rubric": list(self.rubric),
            "gold_ids": list(self.gold_ids),
        }


@dataclass(frozen=True, slots=True)
class WriteCase:
    """One case: a source session, the facts it must capture, its questions.

    Attributes:
        case_id: ``beam:<chat>`` or the pilot task id.
        kind: ``beam`` (public dataset) or ``pilot`` (store-derived M task).
        task_id: Launcher task id; ``slug_for(task_id)`` names the workspace and
            therefore the project the written memories get.
        material: What the source session works on — the chat transcript slice
            for BEAM, the scripted fact statement for the pilot.
        source_prompts: The user messages of the source session, in order; the
            first carries the material and each later one its next block (the
            session continues across prompts, which is what crosses the gate).
        gold_facts: The facts the capture check looks for.
        questions: The reader questions answered from the written store.
    """

    case_id: str
    kind: str
    task_id: str
    material: str
    source_prompts: tuple[str, ...]
    gold_facts: tuple[GoldFact, ...]
    questions: tuple[ReaderQuestion, ...]

    @property
    def source_prompt(self) -> str:
        """Return the session's first user message."""
        return self.source_prompts[0]

    @property
    def slug(self) -> str:
        """Return the eval project slug the case's cells run under."""
        return launcher.slug_for(self.task_id)

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a JSON mapping (the material is kept)."""
        return {
            "case_id": self.case_id,
            "kind": self.kind,
            "task_id": self.task_id,
            "slug": self.slug,
            "material_sha256": _sha256_text(self.material),
            "material_chars": len(self.material),
            "source_prompt_sha256": [
                _sha256_text(prompt) for prompt in self.source_prompts
            ],
            "gold_facts": [fact.to_dict() for fact in self.gold_facts],
            "questions": [question.to_dict() for question in self.questions],
        }


def source_prompts(
    project: str, material: str, *, prompts: int = SOURCE_PROMPTS
) -> tuple[str, ...]:
    """Return the prompts of one source session, in order.

    Each prompt is one user message in the same session and asks for one note
    file, so the session holds two text messages per prompt: with
    :data:`SOURCE_PROMPTS` prompts that is :data:`SOURCE_MESSAGE_TARGET`
    messages, more than the extension's gate of :data:`EXTRACT_MIN_MSGS`.  The
    first prompt carries the material; every later one carries the next block,
    so the session reads the way a user working through a project log does and
    the extractor sees the material in the session's own words.

    Args:
        project: The eval slug the session runs under (the workspace name).
        material: The case's material, copied into the notes verbatim.
        prompts: Prompts to script; two text messages each must beat the gate.

    Returns:
        One prompt per step, in order.
    """
    if prompts * 2 <= EXTRACT_MIN_MSGS:
        raise WritePhaseError(
            f"{prompts} prompts leave {prompts * 2} text messages, which cannot "
            f"exceed the {EXTRACT_MIN_MSGS}-message extraction gate"
        )
    blocks = _split_material(material, prompts)
    if blocks:
        # A short material yields fewer blocks than prompts; the remaining steps
        # re-read an earlier block into a fresh note file, so the session still
        # holds one exchange per step.
        blocks = tuple(blocks[index % len(blocks)] for index in range(prompts))
    else:
        blocks = tuple("(empty)" for _ in range(prompts))
    first = [
        f"You are in a working session on the project {project}.",
        "",
        "Material to work through (it is the record of this project; do not",
        "invent anything that is not in it):",
        "",
        "------",
        blocks[0],
        "------",
        "",
        f"This session has {prompts} steps and you are on step 1. The rest of",
        "the material follows step by step: work each block into its own note",
        "file, even where a block repeats.",
        "Never restate a number, a date or a name loosely: copy it exactly.",
        "",
        _step_instruction(1, prompts, blocks[0]),
    ]
    script = ["\n".join(first)]
    for index in range(2, prompts + 1):
        script.append(
            "\n".join(
                [
                    f"Step {index} of {prompts} of the same working session.",
                    "",
                    _step_instruction(index, prompts, blocks[index - 1]),
                ]
            )
        )
    return tuple(script)


def topup_prompt(index: int, block: str) -> str:
    """Return an extra prompt that keeps a session working past its script.

    Used when the session has not yet crossed the extraction gate: one more
    note file, one more exchange, the same material.
    """
    return "\n".join(
        [
            f"Continue the same working session: step {index}.",
            "",
            _step_instruction(index, index, block),
        ]
    )


def _step_instruction(index: int, prompts: int, block: str) -> str:
    """Return the instruction of one step: one bash call, one note, one sentence."""
    tail = (
        f"Step {index} of {prompts}: write the block below, verbatim, into "
        f"notes/{index:02d}.md with a single bash here-document, then reply with "
        "one short sentence that says what it records. Do not ask questions and "
        "do not skip the file."
    )
    if index < prompts:
        tail += " The next step follows in the next message."
    return f"{tail}\n\n```text\n{block}\n```"


def _split_material(material: str, steps: int) -> tuple[str, ...]:
    """Split ``material`` into ``steps`` blocks on line boundaries."""
    text = material.strip()
    if not text:
        return ()
    lines = text.splitlines() or [text]
    per_block = max(1, -(-len(lines) // steps))
    blocks: list[str] = []
    for start in range(0, len(lines), per_block):
        blocks.append("\n".join(lines[start : start + per_block]))
    while len(blocks) > steps:
        tail = blocks.pop()
        blocks[-1] = f"{blocks[-1]}\n{tail}"
    return tuple(blocks)


# ---------------------------------------------------------------------------
# Pilot M cases
# ---------------------------------------------------------------------------


def pilot_material(task: Task) -> str:
    """Return the scripted work material of one pilot M task.

    The task's gold answer *is* the fact the session states: the write phase
    has to show that the extractor keeps a stated fact, and the reader then has
    to answer the task's question from the written row (§5.8 step 1).
    """
    return "\n".join(
        [
            f"Project {task.provenance.get('project', 'loci')} — working notes.",
            f"Decision recorded for the team: {task.gold_answer}",
            f"Reference token: {task.id_token}",
        ]
    )


def pilot_case(task: Task, prompt_template: str) -> WriteCase:
    """Return the write-phase case of one pilot M task."""
    material = pilot_material(task)
    fact = GoldFact(
        fact_id=task.task_id,
        statement=task.gold_answer,
        tokens=distinctive_tokens(f"{task.gold_answer} {task.id_token}"),
        question_id=task.task_id,
    )
    question = ReaderQuestion(
        question_id=task.task_id,
        text=task.question,
        prompt=prompt_template.replace("{question}", task.question),
        gold=task.gold_answer,
        rubric=(task.gold_answer,),
        gold_ids=(task.id_token,),
    )
    return WriteCase(
        case_id=task.task_id,
        kind="pilot",
        task_id=task.task_id,
        material=material,
        source_prompts=source_prompts(f"eval-{task.task_id}", material),
        gold_facts=(fact,),
        questions=(question,),
    )


def pilot_cases(
    tasks_file: TasksFile, *, limit: int | None = None
) -> tuple[WriteCase, ...]:
    """Return the write-phase cases of the pilot's M subset, in file order."""
    tasks = tasks_file.subset("m", limit=limit)
    if not tasks:
        raise WritePhaseError(f"no m tasks in {tasks_file.path}")
    return tuple(pilot_case(task, tasks_file.prompt_template) for task in tasks)


# ---------------------------------------------------------------------------
# BEAM cases
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BeamTurn:
    """One message of a BEAM chat, as the source session's material."""

    role: str
    text: str
    anchor: str

    def line(self) -> str:
        """Return the message as one material line."""
        where = f" ({self.anchor})" if self.anchor else ""
        return f"{self.role}{where}: {self.text.strip()}"


def beam_turns(chat_payload: Mapping[str, Any] | Sequence[Any]) -> tuple[BeamTurn, ...]:
    """Return the chat's messages in file order.

    BEAM's ``chat.json`` is a list of batch objects, each holding its messages
    (``[{"batch_number": 1, "turns": [[{role, content, ...}]]}, ...]``); a bare
    list of message batches and a mapping carrying ``turns`` are accepted too.
    The flattening keeps the file's order and each message's ``time_anchor``.
    """
    if isinstance(chat_payload, Mapping):
        raw: Any = chat_payload.get("turns") or []
    else:
        raw = chat_payload
    turns: list[BeamTurn] = []
    if not isinstance(raw, Sequence):
        return ()
    batches: list[Any] = []
    for item in raw:
        if isinstance(item, Mapping):
            inner = item.get("turns")
            if isinstance(inner, Sequence):
                batches.extend(inner)
            else:
                batches.append(item)
        else:
            batches.append(item)
    for batch in batches:
        if not isinstance(batch, Sequence):
            continue
        for message in batch:
            if not isinstance(message, Mapping):
                continue
            content = message.get("content")
            if not isinstance(content, str) or not content.strip():
                continue
            turns.append(
                BeamTurn(
                    role=str(message.get("role") or "unknown"),
                    text=content,
                    anchor=str(message.get("time_anchor") or ""),
                )
            )
    return tuple(turns)


def select_material(
    turns: Sequence[BeamTurn], wanted: Iterable[str], *, limit: int = MATERIAL_CHARS
) -> tuple[str, tuple[int, ...]]:
    """Return the material slice that carries ``wanted`` tokens, and its indices.

    Deterministic and dependency-free: every message is scored by how many
    wanted tokens it holds, the highest-scoring messages are taken until the
    text budget is full, and the chosen messages are emitted in file order —
    the transcript reads the way it was written, cut to what the case needs.
    """
    goal = {token.lower() for token in wanted}
    scored: list[tuple[int, int]] = []
    for index, turn in enumerate(turns):
        overlap = len(set(tokens_of(turn.text)) & goal)
        if overlap:
            scored.append((overlap, index))
    if not scored:
        scored = [(1, index) for index in range(len(turns))]
    scored.sort(key=lambda item: (-item[0], item[1]))
    chosen: list[int] = []
    used = 0
    for _, index in scored:
        size = len(turns[index].line()) + 1
        if used + size > limit and chosen:
            continue
        chosen.append(index)
        used += size
        if used >= limit:
            break
    chosen.sort()
    return "\n".join(turns[index].line() for index in chosen), tuple(chosen)


def beam_case(
    chat: int,
    chat_payload: Mapping[str, Any] | Sequence[Any],
    questions: Sequence[Any],
    prompt_question: Callable[[str], str],
) -> WriteCase:
    """Return the write-phase case of one BEAM chat.

    Args:
        chat: BEAM chat number (1-20).
        chat_payload: The chat's ``chat.json`` mapping.
        questions: The chat's panel questions (:mod:`eval.bridge.corpus`).
        prompt_question: Wraps a question in the §5.5 prompt shape.
    """
    task_id = f"beam-{chat:02d}"
    wanted: list[str] = []
    reader_questions: list[ReaderQuestion] = []
    for question in questions:
        wanted.extend(tokens_of(f"{question.question} {question.ideal}"))
        wanted.extend(token for item in question.rubric for token in tokens_of(item))
        reader_questions.append(
            ReaderQuestion(
                question_id=str(question.question_id),
                text=str(question.question),
                prompt=prompt_question(str(question.question)),
                gold=str(question.ideal),
                rubric=tuple(str(item) for item in question.rubric),
                gold_ids=tuple(str(value) for value in question.gold_ids),
            )
        )
    material, _ = select_material(beam_turns(chat_payload), wanted)
    facts: list[GoldFact] = []
    material_tokens = set(tokens_of(material))
    for question in questions:
        parts = [str(question.ideal), *(str(item) for item in question.rubric)]
        for ordinal, part in enumerate(parts):
            tokens = tuple(
                token for token in distinctive_tokens(part) if token in material_tokens
            )
            if not tokens:
                continue
            facts.append(
                GoldFact(
                    fact_id=f"{question.question_id}:{ordinal:02d}",
                    statement=part,
                    tokens=tokens[:8],
                    question_id=str(question.question_id),
                )
            )
    if not facts:
        raise WritePhaseError(f"beam chat {chat}: no gold fact survives the material")
    return WriteCase(
        case_id=task_id,
        kind="beam",
        task_id=task_id,
        material=material,
        source_prompts=source_prompts(f"eval-{task_id}", material),
        gold_facts=tuple(facts),
        questions=tuple(reader_questions),
    )


def beam_cases(
    beam_dir: str | Path,
    *,
    chats: Sequence[int],
    panel_path: str | Path | None = None,
    reader_chats: Sequence[int] | None = None,
) -> tuple[WriteCase, ...]:
    """Return the write-phase cases of the named BEAM chats.

    Reads the pinned slice through :mod:`eval.bridge.corpus` (or the panel
    artifact it wrote) so the questions, golds and rubrics are the bridge's own
    — the written-store answers are comparable with the mined-store ones only
    if the question set is the same one.

    ``reader_chats`` narrows which chats get reader cells: a source session can
    run for a chat whose questions are never read (its capture rate is still
    measured from the same panel facts).
    """
    reading = set(chats) if reader_chats is None else set(reader_chats)
    from eval.bridge import corpus as bridge_corpus
    from eval.usefulness.qa_build import PROMPT_TEMPLATE

    root = Path(beam_dir)
    panel = bridge_corpus.load_panel(
        Path(panel_path) if panel_path is not None else bridge_corpus.DEFAULT_PANEL_PATH
    )
    by_chat: dict[int, list[Any]] = {}
    for question in panel.questions:
        by_chat.setdefault(question.chat, []).append(question)
    cases: list[WriteCase] = []
    for chat in chats:
        path = root / "chats" / "100K" / str(chat) / "chat.json"
        if not path.is_file():
            raise WritePhaseError(f"missing BEAM chat file: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        questions = by_chat.get(chat)
        if not questions:
            raise WritePhaseError(f"no panel questions for BEAM chat {chat}")
        case = beam_case(
            chat,
            payload,
            questions,
            lambda question: PROMPT_TEMPLATE.replace("{question}", question),
        )
        if chat not in reading:
            case = replace(case, questions=())
        cases.append(case)
    return tuple(cases)


# ---------------------------------------------------------------------------
# Store reads, diff, capture and freeze
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StoreRow:
    """One written memory as the capture check sees it."""

    memory_id: str
    project: str
    topic: str
    content: str
    created_at: str
    category: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a JSON mapping."""
        return {
            "memory_id": self.memory_id,
            "project": self.project,
            "topic": self.topic,
            "created_at": self.created_at,
            "category": self.category,
        }


def read_store(db_path: str | Path) -> dict[str, StoreRow]:
    """Return every memory of ``db_path`` keyed by id, topic name resolved."""
    path = Path(db_path)
    if not path.is_file():
        raise WritePhaseError(f"no store at {path}")
    query = (
        "SELECT m.memory_id, m.project, COALESCE(t.name, m.topic_id), m.content,"
        " m.created_at, m.category FROM memories AS m"
        " LEFT JOIN topics AS t ON t.topic_id = m.topic_id"
    )
    uri = f"{path.resolve().as_uri()}?mode=ro"
    try:
        with sqlite3.connect(uri, uri=True) as conn:
            rows = conn.execute(query).fetchall()
    except sqlite3.OperationalError:
        # a 0444 store with no readable sidecars: read it through the pager
        with sqlite3.connect(str(path)) as conn:
            rows = conn.execute(query).fetchall()
    return {
        str(row[0]): StoreRow(
            memory_id=str(row[0]),
            project=str(row[1]),
            topic=str(row[2]),
            content=str(row[3]),
            created_at=str(row[4]),
            category=str(row[5]) if row[5] is not None else None,
        )
        for row in rows
    }


@dataclass(frozen=True, slots=True)
class StoreDiff:
    """What a source session changed in its store."""

    started_rows: int
    added: tuple[StoreRow, ...]
    changed: tuple[str, ...]
    removed: tuple[str, ...]

    @property
    def added_ids(self) -> tuple[str, ...]:
        """Return the ids of the rows the session wrote, in id order."""
        return tuple(row.memory_id for row in self.added)

    @property
    def topics(self) -> tuple[str, ...]:
        """Return the distinct topics of the new rows, sorted."""
        return tuple(sorted({row.topic for row in self.added}))

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a JSON mapping (row bodies stay in the store)."""
        return {
            "started_rows": self.started_rows,
            "added": [row.to_dict() for row in self.added],
            "added_count": len(self.added),
            "changed": list(self.changed),
            "removed": list(self.removed),
            "topics": list(self.topics),
        }


def diff_store(
    before: Mapping[str, StoreRow], after: Mapping[str, StoreRow]
) -> StoreDiff:
    """Return the rows a session added, changed or removed."""
    added = tuple(after[key] for key in sorted(after) if key not in before)
    changed = tuple(
        key
        for key in sorted(before)
        if key in after and after[key].content != before[key].content
    )
    removed = tuple(key for key in sorted(before) if key not in after)
    return StoreDiff(
        started_rows=len(before), added=added, changed=changed, removed=removed
    )


@dataclass(frozen=True, slots=True)
class CaptureReport:
    """The capture check of one case (§5.8: missing fact = capture failure)."""

    case_id: str
    facts_total: int
    present: tuple[tuple[str, str], ...]
    missing: tuple[str, ...]

    @property
    def capture_rate(self) -> float:
        """Return the share of gold facts present in the written memories."""
        return len(self.present) / self.facts_total if self.facts_total else 0.0

    @property
    def passed(self) -> bool:
        """Return whether every gold fact was captured."""
        return not self.missing

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a JSON mapping."""
        return {
            "case_id": self.case_id,
            "facts_total": self.facts_total,
            "present": [
                {"fact_id": fact, "memory_id": row} for fact, row in self.present
            ],
            "missing": list(self.missing),
            "capture_rate": round(self.capture_rate, 4),
            "passed": self.passed,
        }


def fact_row(fact: GoldFact, rows: Sequence[StoreRow]) -> str | None:
    """Return the id of the first row that holds every token of ``fact``.

    One row has to hold the whole fact: two memories that each carry half a
    fact are not the fact, and the reader would have to join them to answer.
    Matching is on whole tokens, never on substrings, so a memory that only
    names something similar does not count as the fact.
    """
    wanted = fact.tokens
    if not wanted:
        return None
    for row in rows:
        written = set(tokens_of(row.content))
        if all(token in written for token in wanted):
            return row.memory_id
    return None


def score_capture(case: WriteCase, written: Sequence[StoreRow]) -> CaptureReport:
    """Score one case's capture against the rows its source session wrote."""
    present: list[tuple[str, str]] = []
    missing: list[str] = []
    for fact in case.gold_facts:
        row = fact_row(fact, written)
        if row is None:
            missing.append(fact.fact_id)
        else:
            present.append((fact.fact_id, row))
    return CaptureReport(
        case_id=case.case_id,
        facts_total=len(case.gold_facts),
        present=tuple(present),
        missing=tuple(missing),
    )


def empty_seed_store(seed_db: str | Path, dest_dir: str | Path) -> Path:
    """Copy ``seed_db``'s schema into ``dest_dir`` and empty every row.

    The source store of a write phase must start empty: a capture rate measured
    on top of a seeded store would credit the extractor with rows it never
    wrote, and the reader would answer from the seed (§5.8 step 1).  The schema
    is copied rather than created so migrations stay the product's.
    """
    dest = store_sandbox.copy_live(seed_db, dest_dir)
    with sqlite3.connect(str(dest)) as conn:
        conn.execute("PRAGMA foreign_keys = OFF")
        for table in ("occurrences", "strands", "memories", "topics"):
            try:
                conn.execute(f"DELETE FROM {table}")
            except sqlite3.OperationalError:
                continue
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    dest.chmod(0o644)
    return dest


@dataclass(frozen=True, slots=True)
class FrozenStore:
    """A written store, checkpointed, fingerprinted and read-only."""

    path: Path
    fingerprint: store_sandbox.Fingerprint
    mode: int

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a JSON mapping."""
        return {
            "path": str(self.path),
            "fingerprint": self.fingerprint.to_dict(),
            "mode": oct(self.mode),
            "read_only": self.mode == store_sandbox.READ_ONLY_MODE,
        }


def freeze_store(db_path: str | Path, dest: str | Path | None = None) -> FrozenStore:
    """Checkpoint, fingerprint and freeze a written store for the readers.

    The WAL checkpoint is not optional (seam S11): an extraction writes through
    the loci server into ``-wal``, so a fingerprint taken without it would
    describe a store that does not yet hold the extraction.
    """
    source = Path(db_path)
    target = Path(dest) if dest is not None else source
    if target != source:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    with sqlite3.connect(str(target)) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    fingerprint = store_sandbox.fingerprint(target)
    frozen = store_sandbox.make_read_only(target)
    return FrozenStore(
        path=frozen, fingerprint=fingerprint, mode=store_sandbox.READ_ONLY_MODE
    )


def store_mode(db_path: str | Path) -> int:
    """Return the permission bits of a store file."""
    return Path(db_path).stat().st_mode & 0o777


# ---------------------------------------------------------------------------
# Cell specs
# ---------------------------------------------------------------------------


def extractor_for(model: str, extractor: str = EXTRACTOR_SAME_AS_AGENT) -> str:
    """Return the ``LOCI_MEMORY_EXTRACTOR`` of a source cell.

    Empty means "the agent's own model": one provider, one credential and one
    price row for the cell.  A caller may pin ``provider/model`` instead, and
    ``none`` disables extraction (which the write phase treats as a capture
    failure by construction, never as a comparison row).
    """
    pinned = extractor.strip()
    if pinned:
        return pinned
    return model if "/" in model else f"ollama-cloud/{model}"


def source_spec(
    case: WriteCase,
    *,
    model: str,
    run_dir: str | Path,
    extractor: str = EXTRACTOR_SAME_AS_AGENT,
    thinking: str = launcher.DEFAULT_THINKING,
    max_completions: int = SOURCE_MAX_COMPLETIONS,
    timeout_s: float = SOURCE_TIMEOUT_S,
    isolation: str = "auto",
    prompt: str | None = None,
    resume_session: str | None = None,
) -> launcher.RunSpec:
    """Return one write invocation of a case (§5.8 step 1, seam S5).

    A source session is driven in :data:`SOURCE_PROMPTS` invocations that all
    continue one session file; ``prompt`` and ``resume_session`` select which
    one this is, and the default is the first.
    """
    return launcher.RunSpec(
        model=model,
        task_id=case.task_id,
        condition=SOURCE_CONDITION,
        prompt=prompt if prompt is not None else case.source_prompt,
        resume_session=resume_session,
        run_dir=Path(run_dir),
        thinking=thinking,
        arm=SOURCE_ARM,
        extractor=extractor_for(model, extractor),
        write_store=True,
        write_env=SOURCE_GATE_ENV,
        max_completions=max_completions,
        timeout_s=timeout_s,
        isolation=isolation,
    )


def reader_spec(
    *,
    model: str,
    condition: str,
    question: ReaderQuestion,
    case: WriteCase,
    run_dir: str | Path,
    history_source: str | Path | None = None,
    thinking: str = launcher.DEFAULT_THINKING,
    max_completions: int = READER_MAX_COMPLETIONS,
    timeout_s: float = READER_TIMEOUT_S,
    isolation: str = "auto",
) -> launcher.RunSpec:
    """Return one reader cell over the case's written store (§5.8 step 4).

    OFF has no store and no memory; FILES stages the written memories as
    dated history files (the R5 parity path); ON briefs from the frozen store.
    """
    if condition not in READER_CONDITIONS:
        raise WritePhaseError(f"unknown reader condition {condition!r}")
    workspace = "empty"
    source: str | None = None
    if condition == "files":
        if history_source is None:
            raise WritePhaseError("the files arm needs its staged history")
        workspace = launcher.HISTORY_NAME
        source = str(history_source)
    return launcher.RunSpec(
        model=model,
        task_id=case.task_id,
        condition=condition,
        prompt=question.prompt,
        run_dir=Path(run_dir),
        thinking=thinking,
        workspace=workspace,
        history_source=source,
        max_completions=max_completions,
        timeout_s=timeout_s,
        isolation=isolation,
    )


# ---------------------------------------------------------------------------
# Session probes: the gate count and the extraction entries
# ---------------------------------------------------------------------------


def session_text_messages(path: str | Path) -> int:
    """Count user+assistant messages carrying text, as the gate does.

    The extension's ``countTextMessages`` counts ``message`` entries whose role
    is user or assistant and whose text is non-empty; this is the same count,
    read from the session file so a report can show the gate was passed rather
    than assume it.
    """
    count = 0
    for entry in _jsonl(path):
        if entry.get("type") != "message":
            continue
        message = entry.get("message")
        if not isinstance(message, Mapping):
            continue
        if message.get("role") not in ("user", "assistant"):
            continue
        if _message_text(message).strip():
            count += 1
    return count


def extraction_entries(path: str | Path) -> tuple[dict[str, Any], ...]:
    """Return the ``loci-memory-extract`` entries the session recorded."""
    found: list[dict[str, Any]] = []
    for entry in _jsonl(path):
        if entry.get("customType") == "loci-memory-extract":
            # pi persists a custom entry's payload under ``data``
            details = entry.get("data") or entry.get("details")
            found.append(dict(details) if isinstance(details, Mapping) else {})
    return tuple(found)


#: Characters-per-token estimate for the extractor's window: pi persists no
#: usage block for an extension's nested model call (seam S1 gap, W1 finding),
#: so the extractor's spend is reconstructed from the window it read.
CHARS_PER_TOKEN: Final = 4

#: The extractor's output bound (``LOCI_MEMORY_EXTRACT_MAX_TOKENS`` default).
EXTRACT_MAX_OUTPUT_TOKENS: Final = 1_500


def extraction_windows(path: str | Path) -> tuple[int, ...]:
    """Return the character count of every extraction window a session ran.

    One entry per ``loci-memory-extract`` the extension appended, measured as
    the text of the messages the window covered (capped at the extractor's
    input bound, which is what the extension actually sends).
    """
    seen = 0
    windows: list[int] = []
    for entry in _jsonl(path):
        if entry.get("type") == "message":
            message = entry.get("message")
            if isinstance(message, Mapping) and message.get("role") in (
                "user",
                "assistant",
            ):
                seen += len(_message_text(message))
            continue
        if entry.get("customType") == "loci-memory-extract":
            windows.append(seen)
    return tuple(windows)


def extractor_usage(path: str | Path) -> dict[str, int]:
    """Return the extractor's spend as measured and bounded, never guessed down.

    ``calls`` and ``window_chars`` are measured; the tokens are an estimate
    (chars / :data:`CHARS_PER_TOKEN`) and the output is the extension's own
    bound, both labelled as such in the report.
    """
    windows = extraction_windows(path)
    budget = int(dict(SOURCE_GATE_ENV)["LOCI_MEMORY_EXTRACT_INPUT_CHARS"])
    chars = sum(min(budget, window) for window in windows)
    return {
        "calls": len(windows),
        "window_chars": chars,
        "in_tokens_est": chars // CHARS_PER_TOKEN,
        "out_tokens_bound": len(windows) * EXTRACT_MAX_OUTPUT_TOKENS,
    }


def usage_entries(path: str | Path) -> dict[str, int]:
    """Return the summed usage of non-message model calls (extractor calls).

    pi persists a ``usage`` entry for model work that produced no assistant
    message; the extension's nested extraction call is exactly that, so these
    counters are the extractor's own spend and are reported beside the agent's,
    never inside it.
    """
    totals = {"calls": 0, "input": 0, "cache_read": 0, "cache_write": 0, "output": 0}
    for entry in _jsonl(path):
        if entry.get("type") != "usage":
            continue
        usage = entry.get("usage")
        if not isinstance(usage, Mapping):
            continue
        totals["calls"] += 1
        totals["input"] += int(usage.get("input") or 0)
        totals["cache_read"] += int(usage.get("cacheRead") or 0)
        totals["cache_write"] += int(usage.get("cacheWrite") or 0)
        totals["output"] += int(usage.get("output") or 0)
    return totals


def usage_usd(model: str, usage: Mapping[str, int]) -> float | None:
    """Return the estimated USD cost of one usage block, ``None`` if unpriced."""
    return report.estimate_cost(
        model,
        in_uncached=int(usage.get("input") or 0),
        cached_in=int(usage.get("cache_read") or 0)
        + int(usage.get("cache_write") or 0),
        out=int(usage.get("output") or 0),
    )


def _jsonl(path: str | Path) -> Iterable[dict[str, Any]]:
    """Yield the JSON objects of a JSONL file, skipping malformed lines."""
    source = Path(path)
    if not source.is_file():
        return
    with source.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except ValueError:
                continue
            if isinstance(payload, dict):
                yield payload


def _message_text(message: Mapping[str, Any]) -> str:
    """Return the text content of one session message."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence):
        parts = [
            str(block.get("text") or "")
            for block in content
            if isinstance(block, Mapping) and block.get("text")
        ]
        return "\n".join(parts)
    return ""


def session_messages(path: str | Path) -> tuple[str, ...]:
    """Return every session message as a ``role: text`` line, in order."""
    lines: list[str] = []
    for entry in _jsonl(path):
        if entry.get("type") != "message":
            continue
        message = entry.get("message")
        if not isinstance(message, Mapping):
            continue
        text = _message_text(message)
        if text.strip():
            lines.append(f"{message.get('role')}: {text}")
    return tuple(lines)


def session_file(run_dir: str | Path) -> Path | None:
    """Return the single session transcript of a run, when it has one."""
    sessions = Path(run_dir) / launcher.SESSIONS_NAME
    files = sorted(sessions.rglob("*.jsonl")) if sessions.is_dir() else []
    return files[0] if files else None


# ---------------------------------------------------------------------------
# Running: bounded pool, sources, readers
# ---------------------------------------------------------------------------


CellRunner = Callable[[launcher.RunSpec, "Path | None"], CellOutcome]
"""How one cell is launched: ``(spec, store) -> CellOutcome``."""


def default_runner(
    *, agent_dir: str | Path | None = None, extension_dir: str | None = None
) -> CellRunner:
    """Return the real launcher adapter (container isolation resolves itself)."""
    loci = shutil.which("loci")
    agent = Path(agent_dir) if agent_dir is not None else default_agent_dir()

    def runner(spec: launcher.RunSpec, store: Path | None) -> CellOutcome:
        return launch_cell(
            spec,
            store,
            agent_dir=agent,
            loci_command=loci,
            extension_dir=extension_dir or os.environ.get("LOCI_EXTENSION_DIR"),
        )

    return runner


def parallel_map[T, R](
    workers: int, items: Sequence[T], work: Callable[[T], R]
) -> list[R]:
    """Apply ``work`` to every item with at most ``workers`` in flight.

    Bounded by a semaphore over a thread pool: a cell is a subprocess launch,
    so threads are enough and a failure of one cell never cancels the batch —
    every result is returned in the input's order.
    """
    if workers < 1:
        raise WritePhaseError("workers must be at least 1")
    if not items:
        return []
    results: list[R | None] = [None] * len(items)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(work, item): index for index, item in enumerate(items)}
        for future in concurrent.futures.as_completed(futures):
            results[futures[future]] = future.result()
    return [result for result in results if result is not None]


@dataclass(slots=True)
class Batch:
    """Directories of one write-phase batch."""

    root: Path
    model: str
    workers: int = DEFAULT_WORKERS

    @property
    def layout(self) -> BatchLayout:
        """Return the batch layout the launcher's store copies live under."""
        return BatchLayout.at(self.root)

    @property
    def sources(self) -> Path:
        """Return the directory of the source cells."""
        return self.root / SOURCES_NAME

    @property
    def written(self) -> Path:
        """Return the directory of the frozen written stores."""
        return self.root / WRITTEN_NAME

    @property
    def readers(self) -> Path:
        """Return the directory of the reader cells."""
        return self.root / READERS_NAME

    @property
    def manifest_path(self) -> Path:
        """Return the manifest path."""
        return self.root / "write-phase.json"

    def source_run_dir(self, case: WriteCase, index: int = 1) -> Path:
        """Return ``sources/<model>/<case>/<index>``."""
        return self.sources / self.model.replace("/", "_") / case.case_id / str(index)

    def written_dir(self, case: WriteCase) -> Path:
        """Return ``written/<case>/``."""
        return self.written / case.case_id

    def reader_dir(
        self,
        case: WriteCase,
        question: ReaderQuestion,
        condition: str,
        attempt: int = 1,
    ) -> Path:
        """Return ``readers/<model>/<case>/<question>/<condition>/<attempt>``."""
        return (
            self.readers
            / self.model.replace("/", "_")
            / case.case_id
            / question.question_id.replace(":", "-")
            / condition
            / str(attempt)
        )

    def files_dir(self, case: WriteCase, question: ReaderQuestion) -> Path:
        """Return the FILES arm's staging directory (outside the run dir)."""
        return (
            self.readers
            / "_files"
            / self.model.replace("/", "_")
            / case.case_id
            / question.question_id.replace(":", "-")
        )


def store_path_for_run(run_dir: str | Path) -> Path:
    """Return the store copy a run's launcher staged beside its run directory."""
    directory = Path(run_dir)
    return (
        directory.with_name(f"{directory.name}-{launcher.STORE_NAME}") / STORE_DB_NAME
    )


@dataclass(slots=True)
class SourceResult:
    """One source session: the cell, its gate evidence and its capture."""

    case: WriteCase
    model: str
    run_dir: Path
    valid: bool
    violations: tuple[Mapping[str, Any], ...]
    text_messages: int
    gate_passed: bool
    extractions: tuple[Mapping[str, Any], ...]
    extractor_usage: Mapping[str, int]
    diff: StoreDiff
    capture: CaptureReport
    frozen: FrozenStore
    metrics: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a JSON mapping."""
        return {
            "case": self.case.case_id,
            "model": self.model,
            "run_dir": str(self.run_dir),
            "valid": self.valid,
            "violations": [dict(item) for item in self.violations],
            "text_messages": self.text_messages,
            "gate_passed": self.gate_passed,
            "extractions": [dict(item) for item in self.extractions],
            "extractor_usage": dict(self.extractor_usage),
            "diff": self.diff.to_dict(),
            "capture": self.capture.to_dict(),
            "frozen": self.frozen.to_dict(),
            "metrics": dict(self.metrics),
        }


def run_source(
    case: WriteCase,
    *,
    batch: Batch,
    seed_store: Path,
    runner: CellRunner,
    extractor: str = EXTRACTOR_SAME_AS_AGENT,
    thinking: str = launcher.DEFAULT_THINKING,
    max_completions: int = SOURCE_MAX_COMPLETIONS,
    timeout_s: float = SOURCE_TIMEOUT_S,
    isolation: str = "auto",
) -> SourceResult:
    """Run one source session, then diff, score and freeze its store.

    The session is driven in ``len(case.source_prompts)`` invocations that all
    continue the same session file, each one staged by the launcher with the
    store the previous invocation left behind: that is what makes the session
    long enough for the extraction gate without ever handing the same store to
    two cells at once.
    """
    seed_rows = read_store(seed_store)
    store = seed_store
    session: Path | None = None
    outcome: CellOutcome | None = None
    valid = True
    violations: list[Mapping[str, Any]] = []
    blocks = _split_material(case.material, SOURCE_PROMPTS) or ("(empty)",)
    script = list(case.source_prompts)
    index = 0
    while index < len(script):
        index += 1
        prompt = script[index - 1]
        run_dir = batch.source_run_dir(case, index)
        if run_dir.exists():
            raise WritePhaseError(f"run directory already exists: {run_dir}")
        spec = source_spec(
            case,
            model=batch.model,
            run_dir=run_dir,
            extractor=extractor,
            thinking=thinking,
            max_completions=max_completions,
            timeout_s=timeout_s,
            isolation=isolation,
            prompt=prompt,
            resume_session=str(session) if session is not None else None,
        )
        outcome = runner(spec, store)
        valid = valid and outcome.valid
        violations.extend(outcome.violations)
        written_db = store_path_for_run(outcome.run_dir)
        if written_db.is_file():
            store = written_db
        if session is None:
            session = session_file(outcome.run_dir)
        else:
            # the run appended to the copy staged inside its own directory
            staged = outcome.run_dir / launcher.SESSIONS_NAME / session.name
            if staged.is_file():
                session = staged
        seen = session_text_messages(session) if session is not None else 0
        topups = len(script) - len(case.source_prompts)
        if seen <= EXTRACT_MIN_MSGS and topups < SOURCE_TOPUP_MAX:
            script.append(
                topup_prompt(len(script) + 1, blocks[len(script) % len(blocks)])
            )
    if outcome is None:
        raise WritePhaseError(f"{case.case_id}: a source session needs prompts")
    written_db = store_path_for_run(outcome.run_dir)
    after = read_store(written_db) if written_db.is_file() else {}
    diff = diff_store(seed_rows, after)
    text_messages = session_text_messages(session) if session is not None else 0
    extractions = extraction_entries(session) if session is not None else ()
    # the session file accumulates across the invocations, so its usage entries
    # and extraction entries are the whole session's, read once
    usage = (
        extractor_usage(session)
        if session is not None
        else {"calls": 0, "window_chars": 0, "in_tokens_est": 0, "out_tokens_bound": 0}
    )
    frozen = freeze_store(written_db, batch.written_dir(case) / STORE_DB_NAME)
    return SourceResult(
        case=case,
        model=batch.model,
        run_dir=outcome.run_dir,
        valid=valid,
        violations=tuple(violations),
        text_messages=text_messages,
        gate_passed=text_messages >= EXTRACT_MIN_MSGS,
        extractions=extractions,
        extractor_usage=usage,
        diff=diff,
        capture=score_capture(case, diff.added),
        frozen=frozen,
        metrics=cell_metrics(outcome.run_json),
    )


def read_source(batch: Batch, case: WriteCase) -> SourceResult | None:
    """Rebuild one source session's record from what the batch left on disk.

    Resume reads the frozen written store (its rows are exactly what the
    session wrote, because the seed store was empty), the last invocation's
    session file and its ``run.json``; it launches nothing, so a batch that
    died in a later phase can still be reported.
    """
    frozen_db = batch.written_dir(case) / STORE_DB_NAME
    if not frozen_db.is_file():
        return None
    run_dirs = [
        batch.source_run_dir(case, index)
        for index in range(1, 64)
        if batch.source_run_dir(case, index).is_dir()
    ]
    if not run_dirs:
        return None
    last = run_dirs[-1]
    run_json_path = last / "out" / "run.json"
    run_json: Mapping[str, Any] = {}
    if run_json_path.is_file():
        payload = json.loads(run_json_path.read_text(encoding="utf-8"))
        run_json = payload if isinstance(payload, Mapping) else {}
    session: Path | None = None
    for run_dir in (*reversed(run_dirs),):
        candidate = session_file(run_dir)
        if candidate is not None:
            session = candidate
            break
    rows = tuple(read_store(frozen_db).values())
    text_messages = session_text_messages(session) if session is not None else 0
    fingerprint = store_sandbox.fingerprint(frozen_db)
    frozen = FrozenStore(
        path=frozen_db, fingerprint=fingerprint, mode=store_mode(frozen_db)
    )
    violations = run_json.get("violations")
    return SourceResult(
        case=case,
        model=batch.model,
        run_dir=last,
        valid=bool(run_json.get("valid", True)),
        violations=tuple(
            item for item in violations or () if isinstance(item, Mapping)
        ),
        text_messages=text_messages,
        gate_passed=text_messages >= EXTRACT_MIN_MSGS,
        extractions=extraction_entries(session) if session is not None else (),
        extractor_usage=(
            extractor_usage(session)
            if session is not None
            else {
                "calls": 0,
                "window_chars": 0,
                "in_tokens_est": 0,
                "out_tokens_bound": 0,
            }
        ),
        diff=StoreDiff(started_rows=0, added=rows, changed=(), removed=()),
        capture=score_capture(case, rows),
        frozen=frozen,
        metrics=cell_metrics(run_json),
    )


def read_reader_cell(
    batch: Batch,
    case: WriteCase,
    question: ReaderQuestion,
    condition: str,
    attempt: int = 1,
) -> ReaderCell | None:
    """Rebuild one reader cell from ``attempt``'s ``run.json``, when it has one."""
    run_dir = batch.reader_dir(case, question, condition, attempt)
    path = run_dir / "out" / "run.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    run_json: Mapping[str, Any] = payload if isinstance(payload, Mapping) else {}
    metrics = cell_metrics(run_json)
    run_store = store_path_for_run(run_dir)
    violations = run_json.get("violations")
    return ReaderCell(
        case_id=case.case_id,
        question_id=question.question_id,
        condition=condition,
        run_dir=run_dir,
        valid=bool(run_json.get("valid")),
        violations=tuple(
            item for item in violations or () if isinstance(item, Mapping)
        ),
        metrics=metrics,
        answer=str(metrics.get("final_text") or ""),
        store_mode=(
            store_mode(run_store) if condition == "on" and run_store.is_file() else None
        ),
        attempts=attempt,
    )


def cell_metrics(run_json: Mapping[str, Any]) -> dict[str, Any]:
    """Return the raw numbers of one cell from its ``run.json`` (§2)."""
    post = run_json.get("post_run")
    record = post.get("record") if isinstance(post, Mapping) else None
    usage = record.get("usage") if isinstance(record, Mapping) else None
    launch = run_json.get("launch")
    isolation = run_json.get("isolation")
    return {
        "turns": record.get("turns") if isinstance(record, Mapping) else None,
        "tool_calls": record.get("tool_calls") if isinstance(record, Mapping) else None,
        "in_billed": usage.get("in_billed") if isinstance(usage, Mapping) else None,
        "in_uncached": usage.get("in_uncached") if isinstance(usage, Mapping) else None,
        "cached_in": usage.get("cached_in") if isinstance(usage, Mapping) else None,
        "cache_write": (
            usage.get("cache_write") if isinstance(usage, Mapping) else None
        ),
        "out": usage.get("out") if isinstance(usage, Mapping) else None,
        "wall_clock_s": (
            record.get("wall_clock_s") if isinstance(record, Mapping) else None
        ),
        "final_text": (
            record.get("final_text") if isinstance(record, Mapping) else None
        ),
        "isolation": isolation.get("label") if isinstance(isolation, Mapping) else None,
        "launch_wall_clock_s": (
            launch.get("launch_wall_clock_s") if isinstance(launch, Mapping) else None
        ),
    }


def cell_cost(model: str, metrics: Mapping[str, Any]) -> float | None:
    """Return the estimated USD cost of one cell's agent usage (§2)."""
    return report.estimate_cost(
        model,
        in_uncached=int(metrics.get("in_uncached") or 0),
        cached_in=int(metrics.get("cached_in") or 0)
        + int(metrics.get("cache_write") or 0),
        out=int(metrics.get("out") or 0),
    )


def stage_files_arm(
    case: WriteCase,
    question: ReaderQuestion,
    *,
    batch: Batch,
    preset: str = files_arm.BRIEF_EMBED_PRESET,
) -> tuple[Path, Mapping[str, Any]]:
    """Render the written store as dated history files (the R5 FILES path).

    The frozen store is copied to a writable work copy first: the arm opens the
    store and the briefing recall embeds through the pinned preset, and the
    frozen file stays the fingerprint the readers were branched from.
    """
    staging = batch.files_dir(case, question)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    cwd = staging / "cwd" / case.slug
    cwd.mkdir(parents=True, exist_ok=True)
    work_store = store_sandbox.copy_live(
        batch.written_dir(case) / STORE_DB_NAME, staging / "arm-store"
    )
    record = asyncio.run(
        files_arm.generate(
            store_db=work_store,
            prompt=question.prompt,
            project=case.slug,
            cwd=cwd,
            preset=preset,
        )
    )
    return cwd / launcher.HISTORY_NAME, record


@dataclass(slots=True)
class ReaderCell:
    """One reader cell over the written store."""

    case_id: str
    question_id: str
    condition: str
    run_dir: Path
    valid: bool
    violations: tuple[Mapping[str, Any], ...]
    metrics: Mapping[str, Any]
    answer: str
    store_mode: int | None
    files_parity: Mapping[str, Any] | None = None
    attempts: int = 1
    score: float | None = None
    abstained: bool | None = None
    hallucinated: bool | None = None
    rubric_hit: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a JSON mapping."""
        return {
            "case": self.case_id,
            "question": self.question_id,
            "condition": self.condition,
            "run_dir": str(self.run_dir),
            "valid": self.valid,
            "violations": [dict(item) for item in self.violations],
            "metrics": dict(self.metrics),
            "answer": self.answer,
            "store_mode": oct(self.store_mode) if self.store_mode is not None else None,
            "attempts": self.attempts,
            "files_parity": dict(self.files_parity) if self.files_parity else None,
            "score": self.score,
            "abstained": self.abstained,
            "hallucinated": self.hallucinated,
            "rubric_hit": self.rubric_hit,
        }


def run_reader(
    case: WriteCase,
    question: ReaderQuestion,
    condition: str,
    *,
    batch: Batch,
    runner: CellRunner,
    thinking: str = launcher.DEFAULT_THINKING,
    max_completions: int = READER_MAX_COMPLETIONS,
    timeout_s: float = READER_TIMEOUT_S,
    isolation: str = "auto",
    preset: str = files_arm.BRIEF_EMBED_PRESET,
    attempts: int = READER_ATTEMPTS,
) -> ReaderCell:
    """Run one reader cell against the case's frozen written store.

    The cell is looked up before it is launched: an attempt directory that
    already holds a ``run.json`` is read back, and one that exists without a
    finished run (a launch that died mid-flight leaves its staging) is skipped,
    so the phase is resumable and a retry never reuses a non-fresh directory.
    A cell that ends invalid — a credential pasted into its transcript, a
    sandbox scan hit — is run again in a fresh directory, at most ``attempts``
    times, and the first valid attempt is the one recorded: a protocol
    violation is evidence about that run, never about the arm.
    """
    history: Path | None = None
    parity: Mapping[str, Any] | None = None
    if condition == "files":
        history, parity = stage_files_arm(case, question, batch=batch, preset=preset)
    frozen = batch.written_dir(case) / STORE_DB_NAME
    store = frozen if condition == "on" else None
    cell: ReaderCell | None = None
    for attempt in range(1, max(1, attempts) + attempts):
        run_dir = batch.reader_dir(case, question, condition, attempt)
        restored = read_reader_cell(batch, case, question, condition, attempt)
        if restored is not None:
            cell = restored
            if restored.valid:
                break
            continue
        if run_dir.exists():
            # staged by an attempt that never wrote its run.json: skip it
            continue
        spec = reader_spec(
            model=batch.model,
            condition=condition,
            question=question,
            case=case,
            run_dir=run_dir,
            history_source=history,
            thinking=thinking,
            max_completions=max_completions,
            timeout_s=timeout_s,
            isolation=isolation,
        )
        outcome = runner(spec, store)
        metrics = cell_metrics(outcome.run_json)
        run_store = store_path_for_run(outcome.run_dir)
        cell = ReaderCell(
            case_id=case.case_id,
            question_id=question.question_id,
            condition=condition,
            run_dir=outcome.run_dir,
            valid=outcome.valid,
            violations=tuple(outcome.violations),
            metrics=metrics,
            answer=str(metrics.get("final_text") or ""),
            store_mode=(
                store_mode(run_store)
                if condition == "on" and run_store.is_file()
                else None
            ),
            files_parity=parity,
            attempts=attempt,
        )
        if outcome.valid:
            break
    if cell is None:
        raise WritePhaseError(
            f"{case.case_id}/{question.question_id}/{condition}: no attempt ran"
        )
    return cell


def scorable(cell: ReaderCell) -> bool:
    """Return whether a cell can be scored at all (§2, §4.4).

    The launcher marks every cell with any violation as ``valid=False``,
    ``soft`` codes included, and a soft code (the agent listing ``/`` or its own
    home) says nothing about the arm's answer.  The repo's own reporting rule is
    the one this follows: a cell is excluded only by a *hard* violation
    (store access or write, workspace change, a credential in the output).
    """
    codes = {str(violation.get("code")) for violation in cell.violations}
    return not (codes & set(launcher.HARD_VIOLATION_CODES))


def readers_read_only(cell: ReaderCell) -> bool:
    """Return whether an ON reader cell's store was frozen when it ran."""
    return cell.condition != "on" or cell.store_mode == store_sandbox.READ_ONLY_MODE


# ---------------------------------------------------------------------------
# Grading
# ---------------------------------------------------------------------------


def grade_beam(
    cells: Sequence[ReaderCell], *, judge: Any, workers: int = DEFAULT_WORKERS
) -> list[ReaderCell]:
    """Grade BEAM answers with the bridge's blind rubric judge."""
    scored: list[ReaderCell | None] = [None] * len(cells)

    def work(index: int) -> None:
        """Grade one cell."""
        cell = cells[index]
        if not scorable(cell):
            scored[index] = cell
            return
        if not cell.answer.strip():
            cell.score = 0.0
            cell.abstained = False
            cell.hallucinated = False
            scored[index] = cell
            return
        case = _case_of(cell)
        question = next(
            item for item in case.questions if item.question_id == cell.question_id
        )
        verdict = judge.judge(
            question=question.text,
            ideal=question.gold,
            rubric=question.rubric,
            candidate=cell.answer,
        )
        cell.score = float(verdict.score)
        cell.abstained = bool(verdict.abstained)
        cell.hallucinated = bool(verdict.hallucinated)
        cell.rubric_hit = int(verdict.rubric_hit)
        scored[index] = cell

    parallel_map(workers, list(range(len(cells))), work)
    return [cell for cell in scored if cell is not None]


_CASES: dict[str, WriteCase] = {}


def register_cases(cases: Sequence[WriteCase]) -> None:
    """Register the batch's cases so grading can reach their questions."""
    _CASES.clear()
    for case in cases:
        _CASES[case.case_id] = case


def _case_of(cell: ReaderCell) -> WriteCase:
    """Return the registered case of one reader cell."""
    case = _CASES.get(cell.case_id)
    if case is None:
        raise WritePhaseError(f"case {cell.case_id!r} was never registered")
    return case


# ---------------------------------------------------------------------------
# Manifest and report
# ---------------------------------------------------------------------------


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write ``payload`` as sorted, indented JSON, creating parents."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _now() -> str:
    """Return the current UTC time as an ISO string."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def read_readers(rows: Sequence[ReaderCell]) -> dict[str, dict[str, float | None]]:
    """Return the per-case mean accuracy of each reader arm (§2)."""
    table: dict[str, dict[str, float | None]] = {}
    for case_id in sorted({row.case_id for row in rows}):
        arm_scores: dict[str, float | None] = {}
        for condition in READER_CONDITIONS:
            scores = [
                row.score
                for row in rows
                if row.case_id == case_id
                and row.condition == condition
                and row.score is not None
            ]
            arm_scores[condition] = sum(scores) / len(scores) if scores else None
        table[case_id] = arm_scores
    return table


def _total(values: Iterable[float | None]) -> float | None:
    """Return the sum of the priced values, ``None`` when none was priced."""
    priced = [value for value in values if value is not None]
    return round(sum(priced), 4) if priced else None


def summarize_sources(sources: Sequence[SourceResult]) -> dict[str, Any]:
    """Return the capture summary of the batch (§5.8 step 2)."""
    total_facts = sum(source.capture.facts_total for source in sources)
    present = sum(len(source.capture.present) for source in sources)
    failures = [source.case.case_id for source in sources if not source.capture.passed]
    return {
        "cases": len(sources),
        "facts_total": total_facts,
        "facts_present": present,
        "capture_rate": round(present / total_facts, 4) if total_facts else 0.0,
        "capture_failures": failures,
        "gate_passed": [
            source.case.case_id for source in sources if source.gate_passed
        ],
        "gate_failed": [
            source.case.case_id for source in sources if not source.gate_passed
        ],
        "rows_written": sum(len(source.diff.added) for source in sources),
        "extractor_calls": sum(
            int(source.extractor_usage.get("calls") or 0) for source in sources
        ),
        "extractor_window_chars": sum(
            int(source.extractor_usage.get("window_chars") or 0) for source in sources
        ),
        "extractor_in": sum(
            int(source.extractor_usage.get("in_tokens_est") or 0) for source in sources
        ),
        "extractor_out": sum(
            int(source.extractor_usage.get("out_tokens_bound") or 0)
            for source in sources
        ),
        "extractor_usd": _total(
            usage_usd(
                source.model,
                {
                    "input": int(source.extractor_usage.get("in_tokens_est") or 0),
                    "output": int(source.extractor_usage.get("out_tokens_bound") or 0),
                },
            )
            for source in sources
        ),
        "source_usd": _total(
            cell_cost(source.model, source.metrics) for source in sources
        ),
    }


def _format(value: Any, digits: int = 2) -> str:
    """Return one cell of a report table."""
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_capture_table(sources: Sequence[SourceResult]) -> str:
    """Return the per-case capture table."""
    lines = [
        "| case | rows | facts | capture | gate msgs | extractor calls |",
        "|---|---|---|---|---|---|",
    ]
    for source in sources:
        lines.append(
            f"| {source.case.case_id} | {len(source.diff.added)} | "
            f"{len(source.capture.present)}/{source.capture.facts_total} | "
            f"{source.capture.capture_rate:.2f} | {source.text_messages} | "
            f"{int(source.extractor_usage.get('calls') or 0)} |"
        )
    return "\n".join(lines)


def render_reader_table(rows: Sequence[ReaderCell], cases: Sequence[WriteCase]) -> str:
    """Return the three-arm reader table over the written store."""
    table = read_readers(rows)
    lines = [
        "| case | OFF acc | FILES acc | ON acc | ON-OFF |",
        "|---|---|---|---|---|",
    ]
    for case in cases:
        arms = table.get(case.case_id, {})
        off = arms.get("off")
        files = arms.get("files")
        on = arms.get("on")
        delta = (on - off) if on is not None and off is not None else None
        lines.append(
            f"| {case.case_id} | {_format(off)} | {_format(files)} | "
            f"{_format(on)} | {_format(delta)} |"
        )
    return "\n".join(lines)


def arm_totals(
    rows: Sequence[ReaderCell], model: str = "ollama-cloud/glm-5.4"
) -> dict[str, dict[str, float | None]]:
    """Return each arm's mean score, turns, billed input and priced cost."""
    totals: dict[str, dict[str, float | None]] = {}
    for condition in READER_CONDITIONS:
        arm = [row for row in rows if row.condition == condition]
        scores = [row.score for row in arm if row.score is not None]
        turns = [
            float(row.metrics["turns"])
            for row in arm
            if row.metrics.get("turns") is not None
        ]
        billed = [
            float(row.metrics["in_billed"])
            for row in arm
            if row.metrics.get("in_billed") is not None
        ]
        scored = [row for row in arm if row.score is not None]
        costs = [cell_cost(model, row.metrics) for row in scored]
        totals[condition] = {
            "cells": float(len(arm)),
            "scored": float(len(scored)),
            "cost_usd": _total(cost for cost in costs),
            "accuracy": (sum(scores) / len(scores)) if scores else None,
            "turns": (sum(turns) / len(turns)) if turns else None,
            "in_billed": (sum(billed) / len(billed)) if billed else None,
        }
    return totals


def render_arm_table(
    rows: Sequence[ReaderCell], model: str = "ollama-cloud/glm-5.4"
) -> str:
    """Return the arm totals table (accuracy / turns / billed input / cost)."""
    totals = arm_totals(rows, model)
    lines = [
        "| arm | cells | scored | accuracy | mean turns | mean in_billed | cost |",
        "|---|---|---|---|---|---|---|",
    ]
    for condition in READER_CONDITIONS:
        arm = totals[condition]
        lines.append(
            f"| {condition} | {int(arm['cells'] or 0)} | {int(arm['scored'] or 0)} | "
            f"{_format(arm['accuracy'])} | {_format(arm['turns'])} | "
            f"{_format(arm['in_billed'], 0)} | {_format(arm['cost_usd'])} |"
        )
    return "\n".join(lines)


def mined_comparison(
    rows: Sequence[ReaderCell], mined_path: str | Path
) -> dict[str, Any]:
    """Join the written-store answers with the mined-store bridge answers.

    The bridge's summary holds the mined arms' graded verdicts keyed
    ``<question>|<arm>``; this joins them per question with the written-store
    cells so the report can state the written-vs-mined delta on the same
    questions (§5.8: the write phase's own comparison).
    """
    path = Path(mined_path)
    if not path.is_file():
        return {"available": False, "reason": f"no bridge summary at {path}"}
    payload = json.loads(path.read_text(encoding="utf-8"))
    mined_scores: dict[tuple[str, str], float] = {}
    graded = payload.get("rows")
    if isinstance(graded, list):
        for row in graded:
            if not isinstance(row, Mapping):
                continue
            try:
                mined_scores[(str(row["task_id"]), str(row["condition"]))] = float(
                    row["score"]
                )
            except KeyError, TypeError, ValueError:
                continue
    else:
        verdicts = payload.get("verdicts") or payload.get("grades") or {}
        if isinstance(verdicts, Mapping):
            for key, value in verdicts.items():
                if isinstance(value, Mapping) and "|" in str(key):
                    question, arm = str(key).split("|", 1)
                    score = value.get("score")
                    if score is not None:
                        mined_scores[(question, arm)] = float(score)
    joined: list[dict[str, Any]] = []
    for cell in rows:
        if cell.score is None:
            continue
        mined_score = mined_scores.get((cell.question_id, cell.condition))
        joined.append(
            {
                "question": cell.question_id,
                "arm": cell.condition,
                "written_score": cell.score,
                "mined_score": mined_score,
            }
        )
    pairs = [
        row
        for row in joined
        if row["mined_score"] is not None and row["written_score"] is not None
    ]

    def mean(values: Sequence[float]) -> float | None:
        """Return the mean of ``values``."""
        return sum(values) / len(values) if values else None

    return {
        "available": True,
        "path": str(path),
        "questions": len({row["question"] for row in pairs}),
        "pairs": pairs,
        "written_mean": mean([float(row["written_score"]) for row in pairs]),
        "mined_mean": mean([float(row["mined_score"]) for row in pairs]),
    }


def render_report(payload: Mapping[str, Any]) -> str:
    """Return the W1 report body (≤40 lines, plan §10)."""
    summary = payload.get("capture_summary")
    capture = summary if isinstance(summary, Mapping) else {}
    lines = [
        "# W1 — write phase (extractor + loci_save source sessions)",
        "",
        f"- model: {payload.get('model')}  extractor: {payload.get('extractor')}",
        f"- workers: {payload.get('workers')}  (wall-clock rows are not "
        "comparable with the serial batches)",
        f"- capture: {capture.get('facts_present')}/{capture.get('facts_total')} "
        f"facts = {capture.get('capture_rate')}; failures: "
        f"{capture.get('capture_failures')}",
        f"- rows written: {capture.get('rows_written')}; extractor calls: "
        f"{capture.get('extractor_calls')} "
        f"({capture.get('extractor_in')} in / {capture.get('extractor_out')} out)",
        f"- gate: {payload.get('gate')} (source sessions pass it: "
        f"{len(capture.get('gate_passed') or [])} of {capture.get('cases')})",
        "",
        str(payload.get("capture_table") or ""),
        "",
        str(payload.get("arm_table") or ""),
        "",
        str(payload.get("reader_table") or ""),
        "",
        f"written vs mined: {json.dumps(payload.get('mined'), sort_keys=True)[:800]}",
        "",
        f"deviations: {json.dumps(payload.get('deviations') or [], sort_keys=True)}",
    ]
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    """Return the module's argument parser."""
    parser = argparse.ArgumentParser(description="loci usefulness write phase (W1)")
    sub = parser.add_subparsers(dest="command", required=True)

    plan = sub.add_parser("plan", help="list the cases and their gold facts")
    plan.add_argument("--beam-dir", type=Path)
    plan.add_argument("--beam-chats", default="1,2")
    plan.add_argument("--beam-reader-chats", default="")
    plan.add_argument("--panel", type=Path)
    plan.add_argument("--tasks-file", type=Path)
    plan.add_argument("--tasks-sha256", default="pinned")
    plan.add_argument("--pilot-limit", type=int, default=8)

    run = sub.add_parser("run", help="run sources, readers and grading")
    run.add_argument("--batch-dir", type=Path, required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--thinking", default=launcher.DEFAULT_THINKING)
    run.add_argument("--extractor", default=EXTRACTOR_SAME_AS_AGENT)
    run.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    run.add_argument("--beam-dir", type=Path)
    run.add_argument("--beam-chats", default="1,2")
    run.add_argument("--beam-reader-chats", default="")
    run.add_argument("--panel", type=Path)
    run.add_argument("--tasks-file", type=Path)
    run.add_argument("--tasks-sha256", default="pinned")
    run.add_argument("--pilot-limit", type=int, default=8)
    run.add_argument("--source-store", type=Path)
    run.add_argument("--agent-dir", type=Path)
    run.add_argument("--extension-dir")
    run.add_argument("--isolation", default="auto")
    run.add_argument("--conditions", default="off,files,on")
    run.add_argument("--mined-summary", type=Path)
    run.add_argument("--budget-usd", type=float, default=25.0)
    run.add_argument(
        "--resume",
        action="store_true",
        help="read finished cells back from the batch instead of running them",
    )
    run.add_argument("--no-grade", action="store_true")

    compound = sub.add_parser(
        "compound", help="run the second generation of one compounding pair"
    )
    compound.add_argument("--batch-dir", type=Path, required=True)
    compound.add_argument("--model", required=True)
    compound.add_argument("--case", required=True)
    compound.add_argument("--extra-fact", required=True)
    compound.add_argument("--tasks-file", type=Path, required=True)
    compound.add_argument("--tasks-sha256", default="pinned")
    compound.add_argument("--thinking", default=launcher.DEFAULT_THINKING)
    compound.add_argument("--agent-dir", type=Path)
    compound.add_argument("--extension-dir")
    compound.add_argument("--isolation", default="auto")
    return parser


def _chats(text: str) -> tuple[int, ...]:
    """Parse a comma-separated chat list."""
    try:
        return tuple(int(part) for part in text.split(",") if part.strip())
    except ValueError as error:
        raise WritePhaseError(f"bad chat list {text!r}") from error


def build_cases(args: argparse.Namespace) -> tuple[WriteCase, ...]:
    """Return the batch's cases from the parsed options."""
    cases: list[WriteCase] = []
    if args.beam_dir is not None:
        reader_chats = (
            _chats(args.beam_reader_chats) if args.beam_reader_chats else None
        )
        cases.extend(
            beam_cases(
                args.beam_dir,
                chats=_chats(args.beam_chats),
                panel_path=args.panel,
                reader_chats=reader_chats,
            )
        )
    if args.tasks_file is not None:
        from eval.usefulness.run import TASKS_SHA256, load_tasks_file

        pin = getattr(args, "tasks_sha256", "pinned")
        expected = None if pin == "none" else (None if pin == "pinned" else pin)
        if pin == "pinned":
            expected = TASKS_SHA256
        tasks_file = load_tasks_file(args.tasks_file, expected_sha256=expected)
        cases.extend(pilot_cases(tasks_file, limit=args.pilot_limit))
    if not cases:
        raise WritePhaseError("no cases: pass --beam-dir and/or --tasks-file")
    return tuple(cases)


def _plan(args: argparse.Namespace) -> int:
    """Print the case plan."""
    payload = [case.to_dict() for case in build_cases(args)]
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def run_batch(args: argparse.Namespace) -> dict[str, Any]:
    """Run the whole write phase and return its payload."""
    cases = build_cases(args)
    register_cases(cases)
    batch = Batch(root=args.batch_dir, model=args.model, workers=args.workers)
    batch.root.mkdir(parents=True, exist_ok=True)
    seed_db = args.source_store or default_source_store()
    seed_dir = batch.root / SEED_NAME
    seed_store = empty_seed_store(seed_db, seed_dir)
    runner = default_runner(agent_dir=args.agent_dir, extension_dir=args.extension_dir)
    conditions = tuple(part for part in args.conditions.split(",") if part.strip())

    failures: list[dict[str, str]] = []

    def one_source(case: WriteCase) -> SourceResult | None:
        """Run one source session and report it as it lands.

        A cell that raises a harness error is recorded as a failure and never
        takes the rest of the batch with it: a twenty-minute run whose last
        cell hits a transient must still report the cells that finished.
        """
        restored = read_source(batch, case)
        if restored is not None:
            print(
                f"source {case.case_id}: resumed rows "
                f"{len(restored.diff.added)} capture "
                f"{len(restored.capture.present)}/{restored.capture.facts_total}",
                flush=True,
            )
            return restored
        try:
            result = run_source(
                case,
                batch=batch,
                seed_store=seed_store,
                runner=runner,
                extractor=args.extractor,
                thinking=args.thinking,
                isolation=args.isolation,
            )
        except Exception as error:
            failures.append(
                {"case": case.case_id, "phase": "source", "error": str(error)}
            )
            print(f"source {case.case_id}: FAILED {error}", flush=True)
            return None
        cost = cell_cost(result.model, result.metrics) or 0.0
        print(
            f"source {case.case_id}: rows {len(result.diff.added)} "
            f"capture {len(result.capture.present)}/{result.capture.facts_total} "
            f"gate {result.text_messages} msg ${cost:.4f}",
            flush=True,
        )
        return result

    sources = [
        source
        for source in parallel_map(batch.workers, cases, one_source)
        if source is not None
    ]
    written_cases = {source.case.case_id for source in sources}
    reader_jobs = [
        (case, question, condition)
        for case in cases
        if case.case_id in written_cases
        for question in case.questions
        for condition in conditions
    ]
    spent_sources = _total(
        cell_cost(source.model, source.metrics) for source in sources
    )
    guard = _budget_guard(spent_sources, args.budget_usd)

    def one_reader(
        job: tuple[WriteCase, ReaderQuestion, str],
    ) -> ReaderCell | None:
        """Run one reader cell and report it as it lands."""
        try:
            cell = run_reader(
                job[0],
                job[1],
                job[2],
                batch=batch,
                runner=runner,
                thinking=args.thinking,
                isolation=args.isolation,
            )
        except Exception as error:
            failures.append(
                {
                    "case": job[0].case_id,
                    "question": job[1].question_id,
                    "condition": job[2],
                    "phase": "reader",
                    "error": str(error),
                }
            )
            print(
                f"reader {job[0].case_id}/{job[1].question_id}/{job[2]}: "
                f"FAILED {error}",
                flush=True,
            )
            return None
        cost = cell_cost(batch.model, cell.metrics) or 0.0
        print(
            f"reader {cell.case_id}/{cell.question_id}/{cell.condition}: "
            f"valid {cell.valid} turns {cell.metrics.get('turns')} ${cost:.4f}",
            flush=True,
        )
        return cell

    readers: list[ReaderCell] = (
        [
            cell
            for cell in parallel_map(batch.workers, reader_jobs, one_reader)
            if cell is not None
        ]
        if guard
        else []
    )
    graded: list[ReaderCell] = readers
    if not args.no_grade:
        from eval.bridge.judge import OllamaJudge
        from eval.usefulness.grader import OllamaCloudGrader

        beam_cells = [cell for cell in readers if _CASES[cell.case_id].kind == "beam"]
        pilot_cells = [cell for cell in readers if _CASES[cell.case_id].kind == "pilot"]
        if beam_cells:
            grade_beam(beam_cells, judge=OllamaJudge(), workers=batch.workers)
        if pilot_cells:
            grade_pilot(pilot_cells, grader=OllamaCloudGrader(), workers=batch.workers)
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "batch": batch.root.name,
        "model": args.model,
        "extractor": extractor_for(args.model, args.extractor),
        "thinking": args.thinking,
        "workers": batch.workers,
        "wall_clock_comparable": False,
        "created_at": _now(),
        "gate": (
            f"LOCI_MEMORY_EXTRACT_MIN_MSGS={EXTRACT_MIN_MSGS} text messages "
            f"(index.ts line 741); source sessions script {SOURCE_MESSAGE_TARGET}"
        ),
        "seed_store": str(seed_store),
        "sources": [source.to_dict() for source in sources],
        "capture_summary": summarize_sources(sources),
        "readers": [cell.to_dict() for cell in graded],
        "capture_table": render_capture_table(sources),
        "arm_table": render_arm_table(graded, args.model),
        "reader_table": render_reader_table(graded, cases),
        "deviations": deviations_payload(),
        "failures": failures,
        "spend_guard_usd": args.budget_usd,
        "spend_sources_usd": spent_sources,
        "spend_readers_usd": _total(
            cell_cost(batch.model, cell.metrics) for cell in readers
        ),
    }
    if args.mined_summary is not None:
        payload["mined"] = mined_comparison(graded, args.mined_summary)
    _write_json(batch.manifest_path, payload)
    return payload


def _budget_guard(spent: float | None, cap: float) -> bool:
    """Return whether the batch may continue to its next phase.

    The cap is the owner's, so it is checked before a phase rather than inside
    one: a phase already in flight is allowed to finish (a killed container
    would leave an unusable store) and the phase that would cross the cap is
    skipped, with the numbers recorded in the manifest.
    """
    return (spent or 0.0) < cap


# ---------------------------------------------------------------------------
# D2 seed: one compounding pair
# ---------------------------------------------------------------------------


def second_generation(case: WriteCase, *, extra_fact: str) -> WriteCase:
    """Return the second source session of a compounding pair (memo D2).

    Same project slug — the product's notion of accumulation is one project's
    store growing — a distinct case id so its cells never share a directory,
    and one new fact on top of the first session's material.  The seed store is
    the first generation's written store, so the second session extracts into a
    store that already holds what the first one saved.
    """
    material = "\n".join([case.material, f"New decision for the team: {extra_fact}"])
    return replace(
        case,
        case_id=f"{case.case_id}-g2",
        material=material,
        source_prompts=source_prompts(f"eval-{case.task_id}", material),
        gold_facts=(
            *case.gold_facts,
            GoldFact(
                fact_id=f"{case.case_id}:new",
                statement=extra_fact,
                tokens=distinctive_tokens(extra_fact),
                question_id=case.questions[0].question_id if case.questions else None,
            ),
        ),
        questions=case.questions,
    )


def run_compound(
    case: WriteCase,
    *,
    batch: Batch,
    runner: CellRunner,
    extra_fact: str,
    thinking: str = launcher.DEFAULT_THINKING,
    isolation: str = "auto",
) -> dict[str, Any]:
    """Run the second generation and its reader cells, and return the pair.

    Generation 1's store is the seed; nothing else about the cell changes, so
    the difference between the two generations is what accumulated.
    """
    first_store = batch.written_dir(case) / STORE_DB_NAME
    if not first_store.is_file():
        raise WritePhaseError(f"{case.case_id}: no first-generation store to grow")
    second = second_generation(case, extra_fact=extra_fact)
    source = run_source(
        second,
        batch=batch,
        seed_store=first_store,
        runner=runner,
        thinking=thinking,
        isolation=isolation,
    )
    cells = (
        [
            run_reader(
                second,
                second.questions[0],
                condition,
                batch=batch,
                runner=runner,
                thinking=thinking,
                isolation=isolation,
            )
            for condition in READER_CONDITIONS
        ]
        if second.questions
        else []
    )
    return {
        "case": case.case_id,
        "generation": 2,
        "extra_fact": extra_fact,
        "source": source.to_dict(),
        "readers": [cell.to_dict() for cell in cells],
    }


def deviations_payload() -> list[str]:
    """Return the write phase's stated deviations from the design."""
    return [
        "extractor pinned to the agent's own model (ollama-cloud/<model>) instead "
        "of the product default Lemonade/Qwen4-35B-A3B-UD-Q6_K_XL-Loom, which "
        "the eval image cannot reach; one provider, one credential, one price row",
        "LOCI_MEMORY_EXTRACT_INTERVAL_S=0 so the 600s throttle cannot swallow "
        "the single window a one-prompt session has",
        "the write store starts empty (schema copied, rows deleted) so a capture "
        "rate cannot credit the extractor with rows it never wrote",
        "cells run 4-way; wall-clock is recorded but not compared with the "
        "serial batches",
    ]


def grade_pilot(
    cells: Sequence[ReaderCell], *, grader: Any, workers: int = DEFAULT_WORKERS
) -> list[ReaderCell]:
    """Grade pilot M answers with the blind rubric grader (§2)."""

    async def grade_all() -> None:
        """Grade every valid cell under a bounded semaphore."""
        gate = asyncio.Semaphore(workers)

        async def one(cell: ReaderCell) -> None:
            """Grade one cell."""
            if not scorable(cell):
                return
            if not cell.answer.strip():
                cell.score = 0.0
                cell.abstained = False
                cell.hallucinated = False
                return
            case = _case_of(cell)
            question = next(
                item for item in case.questions if item.question_id == cell.question_id
            )
            async with gate:
                verdict = await grader.grade(question.text, question.gold, cell.answer)
            cell.score = float(verdict.score)
            cell.abstained = bool(verdict.abstained)
            cell.hallucinated = bool(verdict.hallucinated)

        await asyncio.gather(*(one(cell) for cell in cells))

    asyncio.run(grade_all())
    return list(cells)


def _compound(args: argparse.Namespace) -> int:
    """Run the compound command: one second generation plus its readers."""
    from eval.usefulness.run import TASKS_SHA256, load_tasks_file

    pin = args.tasks_sha256
    expected = TASKS_SHA256 if pin == "pinned" else (None if pin == "none" else pin)
    tasks_file = load_tasks_file(args.tasks_file, expected_sha256=expected)
    case = next(
        (item for item in pilot_cases(tasks_file) if item.case_id == args.case), None
    )
    if case is None:
        raise WritePhaseError(f"no pilot case {args.case!r} in {args.tasks_file}")
    register_cases([case])
    batch = Batch(root=args.batch_dir, model=args.model, workers=1)
    second = second_generation(case, extra_fact=args.extra_fact)
    register_cases([case, second])
    runner = default_runner(agent_dir=args.agent_dir, extension_dir=args.extension_dir)
    payload = run_compound(
        case,
        batch=batch,
        runner=runner,
        extra_fact=args.extra_fact,
        thinking=args.thinking,
        isolation=args.isolation,
    )
    graded = [
        cell
        for cell in (
            read_reader_cell(batch, second, case.questions[0], condition)
            for condition in READER_CONDITIONS
        )
        if cell is not None
    ]
    if graded and case.questions:
        from eval.usefulness.grader import OllamaCloudGrader

        grade_pilot(graded, grader=OllamaCloudGrader(), workers=batch.workers)
        payload["readers"] = [cell.to_dict() for cell in graded]
    _write_json(batch.root / "compound.json", payload)
    print(json.dumps(payload["source"]["capture"], indent=2, sort_keys=True))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the module's CLI."""
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "plan":
            return _plan(args)
        if args.command == "compound":
            return _compound(args)
        payload = run_batch(args)
    except WritePhaseError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(payload.get("capture_summary"), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover - module entry point
    raise SystemExit(main())
