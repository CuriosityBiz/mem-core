"""Turn a pi session JSONL into the run's :class:`RunRecord`.

Segment B3 of the usefulness evaluation (plan
``docs/plan/2026-12-30-loci-usefulness-eval.md`` §2 "Metrics — concrete
instruments", §6 seam S1, §9 table row B3).  Every agentic number of the
experiment — turns, tool calls, wall-clock, tokens, the final answer and the
briefed memory ids — is read from one transcript file, and every read is
deterministic Python: no model calls, no network, no clock.

What the record holds (§2), all counted between the task's user message and
``agent_settled`` and only on the session's active branch:

* ``turns`` — assistant messages with a terminal ``stopReason``; one
  persisted assistant message is one completion, which is pi's own
  definition of a turn.
* ``tool_calls`` — ``toolCall`` content blocks in those assistant messages;
  ``tool_results`` — ``toolResult`` entries, kept beside it so a trace where
  the two disagree says so in ``notes`` instead of hiding it.
* ``wall_clock_s`` — the settled timestamp minus the task message's
  timestamp, and ``tool_time_s`` — the time spent inside tools.
* ``usage`` — per-completion usage blocks summed with the ``usage`` entries
  (cache warming and other non-message model calls) and compaction usage:
  ``in_uncached`` (``usage.input``), ``cached_in`` (``cacheRead``),
  ``cache_write``, ``in_billed`` (all three, the provider-billed prompt) and
  ``out`` (``usage.output``).  ``reasoning`` is reported beside ``out`` and
  never added to it, because providers already include reasoning tokens in
  ``output``.  Tool-result usage is nested model work and is reported as
  ``nested_out``, outside the agent's own usage.
* ``final_text`` — the text of the last assistant message with
  ``stopReason == "stop"``.
* ``briefed_ids`` — ``details.ids`` of the ``loci-memory-brief``
  ``custom_message`` entries, which is what the report calls "memory
  reached" when a gold id appears there.
* ``tool_counts`` — tool results by ``toolName``.
* ``cache_reported`` — false when every completion reported
  ``cacheRead: 0``; such a run is recorded as "cache not reported", never as
  "no cache" (§2).

Two entries the design names are JSON-stream events rather than session
entries in pi 1.6.0: ``agent_settled`` and ``tool_execution_end``.  The
parser accepts both when a transcript carries them (a fixture or a captured
``--mode json`` stream) and falls back on what the session file does persist
— the last in-scope assistant message for the end of the run, the
``durationMs`` field of each tool-result message for tool time — recording
which source it used in ``wall_clock_source`` and ``tool_time_source`` so a
reader can never mistake the fallback for the event.

The module is import-safe and its CLI is the seam a later ``eval run``
driver shells out to::

    python -m eval.usefulness.transcript <session.jsonl>
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

#: Stop reasons pi persists for a finished completion.  ``pending`` is a
#: streaming placeholder and is never persisted (message-types.md), so a
#: ``pending`` or missing stop reason is not a turn and is reported in
#: ``notes`` instead of being counted.
TERMINAL_STOP_REASONS = frozenset(
    {"stop", "length", "toolUse", "error", "aborted", "deferred"}
)

#: ``customType`` of the loci session briefing injected by the
#: ``orca-loci-memory`` extension (§2 "Recall usage").
BRIEF_CUSTOM_TYPE = "loci-memory-brief"

#: Note recorded when no completion reported a cache read (§2).
CACHE_NOT_REPORTED = "cache not reported"

#: The ``read``+``bash`` protocol's search baseline (§2 "Tools"): one bash
#: command counts as a search when it runs one of these binaries.  ``rg`` is
#: absent from the eval image (``python:3.14-slim``), so the binary that ran is
#: recorded beside the count rather than assumed.
GREP_PATTERN = re.compile(r"\b(grep|rg|find)\b")

#: Wall-clock source labels, so a fallback is visible in the record.
WALL_CLOCK_SETTLED = "agent_settled"
WALL_CLOCK_LAST_ASSISTANT = "last_assistant"
WALL_CLOCK_LAST_ENTRY = "last_entry"
WALL_CLOCK_UNAVAILABLE = "unavailable"

#: Tool-time source labels, same reason.
TOOL_TIME_EVENTS = "tool_execution_end"
TOOL_TIME_RESULT_DURATION = "tool_result_durationMs"
TOOL_TIME_UNAVAILABLE = "unavailable"


class TranscriptError(ValueError):
    """Raised when a transcript cannot yield a run record.

    A malformed JSONL line or a transcript without a task user message means
    the run cannot be scored; failing loudly beats scoring a partial file.
    """


def _as_int(value: Any) -> int:
    """Return ``value`` as an int, 0 for a missing or non-numeric field."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(float(value))
        except ValueError:
            return 0
    return 0


def _as_float(value: Any) -> float:
    """Return ``value`` as a float, 0.0 for a missing or non-numeric field."""
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return 0.0
    return 0.0


def _message(entry: dict[str, Any]) -> dict[str, Any] | None:
    """Return the ``message`` mapping of a message entry, else ``None``."""
    if entry.get("type") != "message":
        return None
    message = entry.get("message")
    return message if isinstance(message, dict) else None


def _role(entry: dict[str, Any]) -> str | None:
    """Return the role of a message entry, else ``None``."""
    message = _message(entry)
    if message is None:
        return None
    role = message.get("role")
    return role if isinstance(role, str) else None


def _usage_block(entry: dict[str, Any]) -> dict[str, Any] | None:
    """Return a usage block carried directly by an entry, else ``None``.

    Compaction and branch entries keep the summary's usage under the same
    ``usage`` key as an assistant message.
    """
    block = entry.get("usage")
    return block if isinstance(block, dict) else None


def _message_usage(entry: dict[str, Any]) -> dict[str, Any] | None:
    """Return the usage block of a message entry, else ``None``."""
    message = _message(entry)
    if message is None:
        return None
    block = message.get("usage")
    return block if isinstance(block, dict) else None


def _parse_timestamp(value: Any) -> datetime | None:
    """Parse an ISO-8601 entry timestamp, ``None`` when absent or invalid."""
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


@dataclass(frozen=True, slots=True)
class UsageTotals:
    """Token usage of one run, summed over every usage block (§2).

    Attributes:
        in_uncached: ``usage.input`` — the uncached prompt tokens.
        cached_in: ``usage.cacheRead`` — prompt tokens served from cache.
        cache_write: ``usage.cacheWrite`` — prompt tokens written to cache.
        out: ``usage.output`` — generated tokens, reasoning included.
        reasoning: ``usage.reasoning`` — a subset of ``out``, reported only.
        total_tokens: ``usage.totalTokens`` — the provider's own total.
        nested_out: ``usage.output`` of tool results that did nested model
            work; outside the agent's own usage.
    """

    in_uncached: int = 0
    cached_in: int = 0
    cache_write: int = 0
    out: int = 0
    reasoning: int = 0
    total_tokens: int = 0
    nested_out: int = 0

    @property
    def in_billed(self) -> int:
        """Return the provider-billed prompt tokens: uncached plus cache."""
        return self.in_uncached + self.cached_in + self.cache_write

    @property
    def cached_in_fraction(self) -> float:
        """Return cache reads as a fraction of billed input, 0.0 when empty."""
        billed = self.in_billed
        return self.cached_in / billed if billed else 0.0

    def to_dict(self) -> dict[str, int | float]:
        """Return the totals as a JSON-serialisable mapping, derived fields included."""
        return {
            "in_uncached": self.in_uncached,
            "cached_in": self.cached_in,
            "cache_write": self.cache_write,
            "in_billed": self.in_billed,
            "cached_in_fraction": self.cached_in_fraction,
            "out": self.out,
            "reasoning": self.reasoning,
            "total_tokens": self.total_tokens,
            "nested_out": self.nested_out,
        }


@dataclass(frozen=True, slots=True)
class RunRecord:
    """One run's measured record, built from its pi session JSONL.

    Attributes:
        source: The transcript path (or label) the record was read from.
        model: ``provider/model`` of the last completion, ``None`` when the
            window holds no assistant message.
        turns: Terminal assistant messages — the completions of the run.
        tool_calls: ``toolCall`` blocks in those assistant messages.
        tool_results: ``toolResult`` entries in the window.
        tool_counts: Tool results by ``toolName``.
        grep_calls: ``bash`` tool calls whose command runs ``grep``, ``rg`` or
            ``find`` — the search baseline of both arms (§2 "Tools").
        grep_binaries: Which of those binaries the calls named, by count.
        stop_reasons: Terminal assistant messages by ``stopReason``.
        wall_clock_s: Task message to end-of-run, in seconds.
        wall_clock_source: Where the end of the run came from.
        tool_time_s: Time spent inside tools, in seconds.
        tool_time_source: Where the tool timings came from.
        usage: The summed token usage.
        final_text: Text of the last ``stopReason == "stop"`` message.
        briefed_ids: Memory ids the session briefing carried, in order.
        cache_reported: False when every completion reported
            ``cacheRead: 0``.
        notes: Everything the record could not measure, in plain words.
    """

    source: str
    model: str | None
    turns: int
    tool_calls: int
    tool_results: int
    tool_counts: dict[str, int] = field(default_factory=dict)
    grep_calls: int = 0
    grep_binaries: dict[str, int] = field(default_factory=dict)
    stop_reasons: dict[str, int] = field(default_factory=dict)
    wall_clock_s: float | None = None
    wall_clock_source: str = WALL_CLOCK_UNAVAILABLE
    tool_time_s: float | None = None
    tool_time_source: str = TOOL_TIME_UNAVAILABLE
    usage: UsageTotals = field(default_factory=UsageTotals)
    final_text: str | None = None
    briefed_ids: tuple[str, ...] = ()
    cache_reported: bool = False
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a JSON-serialisable mapping."""
        return {
            "source": self.source,
            "model": self.model,
            "turns": self.turns,
            "tool_calls": self.tool_calls,
            "tool_results": self.tool_results,
            "tool_counts": dict(sorted(self.tool_counts.items())),
            "grep_calls": self.grep_calls,
            "grep_binaries": dict(sorted(self.grep_binaries.items())),
            "stop_reasons": dict(sorted(self.stop_reasons.items())),
            "wall_clock_s": self.wall_clock_s,
            "wall_clock_source": self.wall_clock_source,
            "tool_time_s": self.tool_time_s,
            "tool_time_source": self.tool_time_source,
            "usage": self.usage.to_dict(),
            "final_text": self.final_text,
            "briefed_ids": list(self.briefed_ids),
            "cache_reported": self.cache_reported,
            "notes": list(self.notes),
        }


def load_entries(path: str | Path) -> list[dict[str, Any]]:
    """Read a session JSONL file into its entries, in file order.

    Blank lines are skipped; a line that is not a JSON object is a
    :class:`TranscriptError`, because a truncated transcript cannot be
    scored.

    Args:
        path: Session file to read.

    Returns:
        The parsed entries.

    Raises:
        TranscriptError: When a line is not a JSON object.
        OSError: When the file cannot be read.
    """
    entries: list[dict[str, Any]] = []
    with Path(path).expanduser().open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                entry = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise TranscriptError(f"{path}:{number}: not JSON: {exc.msg}") from exc
            if not isinstance(entry, dict):
                raise TranscriptError(f"{path}:{number}: entry is not an object")
            entries.append(entry)
    return entries


def active_branch_ids(entries: Sequence[dict[str, Any]]) -> set[str]:
    """Return the ids of the entries on the session's active branch.

    Session files are a tree linked by ``id``/``parentId``; the active branch
    is the path from the last entry back to the root.  Entries outside it are
    abandoned branches and never counted, because pi keeps them in the same
    file without deleting them (session-format.md).

    Args:
        entries: Parsed session entries in file order.

    Returns:
        The set of entry ids on the active branch.
    """
    parents: dict[str, str | None] = {}
    for entry in entries:
        entry_id = entry.get("id")
        if isinstance(entry_id, str):
            parent = entry.get("parentId")
            parents[entry_id] = parent if isinstance(parent, str) else None
    active: set[str] = set()
    current: str | None = None
    for entry in reversed(entries):
        entry_id = entry.get("id")
        if isinstance(entry_id, str):
            current = entry_id
            break
    while current is not None and current not in active:
        active.add(current)
        current = parents.get(current)
    return active


def _on_active_branch(entry: dict[str, Any], active: set[str]) -> bool:
    """Report whether ``entry`` belongs to the active branch.

    Entries without an id (the session header, or a captured stream event
    such as ``agent_settled``) are kept: they carry no branch identity.
    """
    entry_id = entry.get("id")
    if not isinstance(entry_id, str) or not active:
        return True
    return entry_id in active


def _task_index(entries: Sequence[dict[str, Any]], active: set[str]) -> int:
    """Return the index of the task's user message.

    The task prompt is the first user message of the run; later user messages
    are steering or queued follow-ups and stay inside the counted window.

    Raises:
        TranscriptError: When the transcript holds no user message.
    """
    for index, entry in enumerate(entries):
        if _role(entry) == "user" and _on_active_branch(entry, active):
            return index
    raise TranscriptError("transcript holds no task user message")


def _settled_index(entries: Sequence[dict[str, Any]], task_index: int) -> int:
    """Return the index of the last in-window ``agent_settled`` entry.

    ``agent_settled`` is a JSON-stream event; a session file normally has
    none, in which case the window runs to the end of the file.
    """
    for index in range(len(entries) - 1, task_index, -1):
        if entries[index].get("type") == "agent_settled":
            return index
    return len(entries)


@dataclass(frozen=True, slots=True)
class _UsageAccumulator:
    """Mutable-looking accumulator kept immutable for a typed helper API."""

    in_uncached: int = 0
    cached_in: int = 0
    cache_write: int = 0
    out: int = 0
    reasoning: int = 0
    total_tokens: int = 0
    nested_out: int = 0

    def add(self, block: dict[str, Any]) -> _UsageAccumulator:
        """Return this accumulator plus one usage block."""
        return _UsageAccumulator(
            in_uncached=self.in_uncached + _as_int(block.get("input")),
            cached_in=self.cached_in + _as_int(block.get("cacheRead")),
            cache_write=self.cache_write + _as_int(block.get("cacheWrite")),
            out=self.out + _as_int(block.get("output")),
            reasoning=self.reasoning + _as_int(block.get("reasoning")),
            total_tokens=self.total_tokens + _as_int(block.get("totalTokens")),
            nested_out=self.nested_out,
        )

    def add_nested(self, block: dict[str, Any]) -> _UsageAccumulator:
        """Return this accumulator plus one tool-result (nested) usage block."""
        return _UsageAccumulator(
            in_uncached=self.in_uncached,
            cached_in=self.cached_in,
            cache_write=self.cache_write,
            out=self.out,
            reasoning=self.reasoning,
            total_tokens=self.total_tokens,
            nested_out=self.nested_out + _as_int(block.get("output")),
        )

    def totals(self) -> UsageTotals:
        """Return the accumulator as :class:`UsageTotals`."""
        return UsageTotals(
            in_uncached=self.in_uncached,
            cached_in=self.cached_in,
            cache_write=self.cache_write,
            out=self.out,
            reasoning=self.reasoning,
            total_tokens=self.total_tokens,
            nested_out=self.nested_out,
        )


def _text_of(message: dict[str, Any]) -> str:
    """Return the text blocks of an assistant message joined by newlines."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    texts: list[str] = []
    for block in content:
        if not isinstance(block, dict) or block.get("type") != "text":
            continue
        text = block.get("text")
        if isinstance(text, str):
            texts.append(text)
    return "\n".join(texts)


def _tool_calls_of(message: dict[str, Any]) -> int:
    """Return how many ``toolCall`` blocks an assistant message holds."""
    content = message.get("content")
    if not isinstance(content, list):
        return 0
    return sum(
        1
        for block in content
        if isinstance(block, dict) and block.get("type") == "toolCall"
    )


def _bash_search_of(message: dict[str, Any]) -> tuple[int, Counter[str]]:
    """Return how many search commands an assistant message issued, and which.

    A ``toolCall`` counts once when it is a ``bash`` call whose ``command``
    names ``grep``, ``rg`` or ``find`` (§2 "Tools": the search baseline of
    both arms).  The binaries are counted from the same text, so a run that
    tried ``rg`` in an image that ships only ``grep`` shows up as such instead
    of as an unmeasured tool.
    """
    content = message.get("content")
    if not isinstance(content, list):
        return 0, Counter()
    calls = 0
    binaries: Counter[str] = Counter()
    for block in content:
        if not isinstance(block, dict) or block.get("type") != "toolCall":
            continue
        if block.get("name") != "bash":
            continue
        arguments = block.get("arguments")
        if not isinstance(arguments, dict):
            continue
        command = arguments.get("command")
        if not isinstance(command, str):
            continue
        found = GREP_PATTERN.findall(command)
        if found:
            calls += 1
            binaries.update(found)
    return calls, binaries


def _brief_ids(entries: Iterable[dict[str, Any]]) -> tuple[str, ...]:
    """Return the memory ids of the ``loci-memory-brief`` entries, in order."""
    ids: list[str] = []
    seen: set[str] = set()
    for entry in entries:
        if entry.get("type") != "custom_message":
            continue
        if entry.get("customType") != BRIEF_CUSTOM_TYPE:
            continue
        details = entry.get("details")
        if not isinstance(details, dict):
            continue
        raw = details.get("ids")
        if not isinstance(raw, list):
            continue
        for value in raw:
            if not isinstance(value, str) or value in seen:
                continue
            seen.add(value)
            ids.append(value)
    return tuple(ids)


def _model_of(message: dict[str, Any]) -> str | None:
    """Return ``provider/model`` of an assistant message, ``None`` when unnamed."""
    model = message.get("model")
    provider = message.get("provider")
    if not isinstance(model, str) or not model:
        return None
    if isinstance(provider, str) and provider:
        return f"{provider}/{model}"
    return model


def parse_entries(
    entries: Sequence[dict[str, Any]], *, source: str = "<memory>"
) -> RunRecord:
    """Build the :class:`RunRecord` of one run from parsed session entries.

    Args:
        entries: Parsed session entries in file order.
        source: Label for the transcript, carried into the record.

    Returns:
        The run's record.

    Raises:
        TranscriptError: When the transcript holds no task user message.
    """
    active = active_branch_ids(entries)
    task_index = _task_index(entries, active)
    end_index = _settled_index(entries, task_index)
    window = [
        entry
        for index, entry in enumerate(entries)
        if task_index < index < end_index and _on_active_branch(entry, active)
    ]

    notes: list[str] = []
    usage = _UsageAccumulator()
    completions = 0
    tool_calls = 0
    tool_results = 0
    tool_counts: Counter[str] = Counter()
    grep_calls = 0
    grep_binaries: Counter[str] = Counter()
    stop_reasons: Counter[str] = Counter()
    models: list[str] = []
    final_text: str | None = None
    result_duration_ms = 0.0
    event_duration_ms = 0.0
    event_count = 0
    last_assistant_at: datetime | None = None
    last_entry_at: datetime | None = None

    for entry in window:
        timestamp = _parse_timestamp(entry.get("timestamp"))
        if timestamp is not None:
            last_entry_at = timestamp
        kind = entry.get("type")

        if kind == "tool_execution_end":
            duration = entry.get("durationMs")
            if duration is not None:
                event_count += 1
                event_duration_ms += _as_float(duration)

        role = _role(entry)
        if role == "assistant":
            message = _message(entry)
            if message is None:
                continue
            stop_reason = message.get("stopReason")
            usage_block = _message_usage(entry)
            if usage_block is not None:
                usage = usage.add(usage_block)
            if not isinstance(stop_reason, str) or stop_reason not in (
                TERMINAL_STOP_REASONS
            ):
                notes.append(
                    "assistant message without a terminal stop reason "
                    f"({stop_reason!r}) was not counted as a turn"
                )
                continue
            completions += 1
            stop_reasons[stop_reason] += 1
            tool_calls += _tool_calls_of(message)
            calls, binaries = _bash_search_of(message)
            grep_calls += calls
            grep_binaries.update(binaries)
            model = _model_of(message)
            if model is not None:
                models.append(model)
            if timestamp is not None:
                last_assistant_at = timestamp
            if stop_reason == "stop":
                final_text = _text_of(message)
        elif role == "toolResult":
            message = _message(entry)
            if message is None:
                continue
            tool_results += 1
            tool_name = message.get("toolName")
            tool_counts[
                tool_name if isinstance(tool_name, str) and tool_name else "unknown"
            ] += 1
            duration = message.get("durationMs")
            if duration is not None:
                result_duration_ms += _as_float(duration)
            nested = _message_usage(entry)
            if nested is not None:
                usage = usage.add_nested(nested)
        elif kind in {"usage", "compaction"}:
            block = _usage_block(entry)
            if block is not None:
                usage = usage.add(block)

    if any(
        entry.get("type") == "branch_summary"
        and _usage_block(entry) is not None
        and _on_active_branch(entry, active)
        for entry in entries
    ):
        notes.append("branch summary usage is not counted in the run totals")

    if completions == 0:
        notes.append("no terminal assistant message in the run window")

    model = models[-1] if models else None
    if models and len(set(models)) > 1:
        distinct = ", ".join(dict.fromkeys(models))
        notes.append(f"run used more than one model: {distinct}")

    task_entry = entries[task_index]
    task_at = _parse_timestamp(task_entry.get("timestamp"))
    settled_at: Any = (
        entries[end_index].get("timestamp") if end_index < len(entries) else None
    )
    wall_clock_s, wall_clock_source = _wall_clock(
        task_at,
        settled_at,
        last_assistant_at,
        last_entry_at,
        notes,
    )

    if event_count:
        tool_time_s: float | None = event_duration_ms / 1000.0
        tool_time_source = TOOL_TIME_EVENTS
    elif tool_results:
        tool_time_s = result_duration_ms / 1000.0
        tool_time_source = TOOL_TIME_RESULT_DURATION
    else:
        tool_time_s = None
        tool_time_source = TOOL_TIME_UNAVAILABLE

    totals = usage.totals()
    cache_reported = totals.cached_in > 0
    if completions and not cache_reported:
        notes.append(CACHE_NOT_REPORTED)

    if tool_calls != tool_results:
        notes.append(
            f"tool calls ({tool_calls}) and tool results ({tool_results}) differ"
        )

    if final_text is None and completions:
        notes.append("no assistant message with stopReason 'stop'")

    return RunRecord(
        source=source,
        model=model,
        turns=completions,
        tool_calls=tool_calls,
        tool_results=tool_results,
        tool_counts=dict(tool_counts),
        grep_calls=grep_calls,
        grep_binaries=dict(grep_binaries),
        stop_reasons=dict(stop_reasons),
        wall_clock_s=wall_clock_s,
        wall_clock_source=wall_clock_source,
        tool_time_s=tool_time_s,
        tool_time_source=tool_time_source,
        usage=totals,
        final_text=final_text,
        briefed_ids=_brief_ids(
            entry for entry in entries if _on_active_branch(entry, active)
        ),
        cache_reported=cache_reported,
        notes=tuple(notes),
    )


def _wall_clock(
    task_at: datetime | None,
    settled_at: Any,
    last_assistant_at: datetime | None,
    last_entry_at: datetime | None,
    notes: list[str],
) -> tuple[float | None, str]:
    """Return the run's wall-clock seconds and the source they came from.

    The timestamp is the settled entry's when the transcript carries one,
    otherwise the last assistant message's (pi's session file does not
    persist ``agent_settled``), otherwise the last entry's.
    """
    if task_at is None:
        notes.append("task message has no parseable timestamp")
        return (None, WALL_CLOCK_UNAVAILABLE)
    settled = _parse_timestamp(settled_at)
    if settled is not None:
        return ((settled - task_at).total_seconds(), WALL_CLOCK_SETTLED)
    if last_assistant_at is not None:
        notes.append(
            "wall clock taken from the last assistant message; "
            "the transcript carries no agent_settled entry"
        )
        return (
            (last_assistant_at - task_at).total_seconds(),
            WALL_CLOCK_LAST_ASSISTANT,
        )
    if last_entry_at is not None:
        notes.append(
            "wall clock taken from the last entry; the transcript carries "
            "no agent_settled entry and no assistant message"
        )
        return ((last_entry_at - task_at).total_seconds(), WALL_CLOCK_LAST_ENTRY)
    notes.append("no timestamp ends the run window")
    return (None, WALL_CLOCK_UNAVAILABLE)


def parse_transcript(path: str | Path) -> RunRecord:
    """Build the :class:`RunRecord` of the run in one session JSONL file.

    Args:
        path: Session file to read.

    Returns:
        The run's record.

    Raises:
        TranscriptError: When the file is malformed or holds no task prompt.
        OSError: When the file cannot be read.
    """
    source = str(path)
    return parse_entries(load_entries(path), source=source)


def _build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser of the transcript reader."""
    parser = argparse.ArgumentParser(
        prog="python -m eval.usefulness.transcript",
        description="Read a pi session JSONL into a run record.",
    )
    parser.add_argument("transcript", type=Path, help="session JSONL file to read")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Print one run's record as JSON.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit status: 0 on success, 2 when the transcript cannot be
        read or parsed.
    """
    args = _build_parser().parse_args(argv)
    try:
        record = parse_transcript(args.transcript)
    except (OSError, TranscriptError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(record.to_dict(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
