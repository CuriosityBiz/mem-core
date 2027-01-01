"""Tests for :mod:`eval.usefulness.transcript` — the B3 run-record parser.

Gate of segment B3 (plan §10, table row B3): one ``RunRecord`` per run, read
from the run's pi session JSONL — turns, tool calls, wall-clock, tokens, the
final answer and the briefed memory ids (§2).  Every fixture here is a small
synthetic JSONL built to the entry shapes of ``docs/session-format.md`` and
``docs/message-types.md``; no real session is read and nothing leaves the
process.

Covered:

* the task window — the task user message to ``agent_settled``, active
  branch only, so entries before the prompt, after settlement and on an
  abandoned branch never count.
* turns (terminal assistant messages), tool calls, tool results by
  ``toolName`` and the mismatch note between calls and results.
* wall-clock from ``agent_settled`` and its two documented fallbacks.
* usage summed over assistant messages, ``usage`` entries and compaction
  usage, with ``in_billed`` and ``reasoning`` kept apart, nested tool-result
  usage reported separately, and the "cache not reported" path.
* the final ``stopReason == "stop"`` text and the briefing's ``details.ids``.
* the JSONL reader, the record's JSON form and the CLI's exit codes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from eval.usefulness.transcript import (
    BRIEF_CUSTOM_TYPE,
    CACHE_NOT_REPORTED,
    TOOL_TIME_EVENTS,
    TOOL_TIME_RESULT_DURATION,
    TOOL_TIME_UNAVAILABLE,
    WALL_CLOCK_LAST_ASSISTANT,
    WALL_CLOCK_LAST_ENTRY,
    WALL_CLOCK_SETTLED,
    WALL_CLOCK_UNAVAILABLE,
    RunRecord,
    TranscriptError,
    UsageTotals,
    active_branch_ids,
    load_entries,
    main,
    parse_entries,
    parse_transcript,
)

# ---------------------------------------------------------------------------
# Synthetic transcript fixtures
# ---------------------------------------------------------------------------

#: Entry timestamps of the base fixture, one per entry, in file order.
_BASE_TIMES = (
    "2026-12-30T10:00:00.000Z",  # 0 session header
    "2026-12-30T10:00:00.050Z",  # 1 model change
    "2026-12-30T10:00:00.100Z",  # 2 system message
    "2026-12-30T10:00:00.200Z",  # 3 task user message
    "2026-12-30T10:00:00.300Z",  # 4 loci briefing
    "2026-12-30T10:00:01.000Z",  # 5 assistant, toolUse
    "2026-12-30T10:00:01.200Z",  # 6 tool result, read
    "2026-12-30T10:00:02.000Z",  # 7 assistant, toolUse
    "2026-12-30T10:00:02.500Z",  # 8 tool result, bash, nested usage
    "2026-12-30T10:00:02.600Z",  # 9 usage entry
    "2026-12-30T10:00:03.000Z",  # 10 compaction
    "2026-12-30T10:00:05.000Z",  # 11 assistant, stop
    "2026-12-30T10:00:10.000Z",  # 12 agent_settled
)


def _entry(
    entry_id: str | None,
    parent: str | None,
    timestamp: str,
    **fields: Any,
) -> dict[str, Any]:
    """Build one session entry with the tree fields in front."""
    entry: dict[str, Any] = {
        "type": "message",
        "id": entry_id,
        "parentId": parent,
        "timestamp": timestamp,
    }
    entry.update(fields)
    return entry


def _usage(
    input_tokens: int,
    output_tokens: int,
    cache_read: int = 0,
    cache_write: int = 0,
    reasoning: int = 0,
) -> dict[str, Any]:
    """Build a usage block of the shape pi persists (§2)."""
    return {
        "input": input_tokens,
        "output": output_tokens,
        "cacheRead": cache_read,
        "cacheWrite": cache_write,
        "reasoning": reasoning,
        "totalTokens": input_tokens + output_tokens + cache_read + cache_write,
        "cost": {"total": 0},
    }


def _assistant(
    entry_id: str,
    parent: str | None,
    timestamp: str,
    stop_reason: str,
    content: list[dict[str, Any]],
    usage: dict[str, Any] | None = None,
    model: str = "deepseek-v4.1-flash",
) -> dict[str, Any]:
    """Build an assistant message entry."""
    message: dict[str, Any] = {
        "role": "assistant",
        "content": content,
        "api": "openai-completions",
        "provider": "ollama-cloud",
        "model": model,
        "stopReason": stop_reason,
        "timestamp": 0,
    }
    if usage is not None:
        message["usage"] = usage
    return _entry(entry_id, parent, timestamp, message=message)


def _tool_result(
    entry_id: str,
    parent: str | None,
    timestamp: str,
    tool_name: str,
    duration_ms: int,
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a tool-result message entry."""
    message: dict[str, Any] = {
        "role": "toolResult",
        "toolCallId": f"call-{entry_id}",
        "toolName": tool_name,
        "content": [{"type": "text", "text": "ok"}],
        "durationMs": duration_ms,
        "isError": False,
        "timestamp": 0,
    }
    if usage is not None:
        message["usage"] = usage
    return _entry(entry_id, parent, timestamp, message=message)


def _base_entries() -> list[dict[str, Any]]:
    """Return the fixture run: two tool turns, a compaction, a final answer.

    Measured values, by hand: 3 turns, 2 tool calls, 2 tool results
    (read 1, bash 1), 9.8 s wall-clock, 0.42 s in tools, and usage of
    2,400 uncached in, 19,000 cached in, 100 cache write (21,500 billed),
    430 out with 50 reasoning inside it, 20 nested out.
    """
    return [
        {
            "type": "session",
            "version": 3,
            "id": "sess-1",
            "timestamp": _BASE_TIMES[0],
            "cwd": "/tmp/run",
        },
        {
            "type": "model_change",
            "id": "mc",
            "parentId": None,
            "timestamp": _BASE_TIMES[1],
            "provider": "ollama-cloud",
            "modelId": "deepseek-v4.1-flash",
        },
        _entry(
            "sys",
            "mc",
            _BASE_TIMES[2],
            message={"role": "system", "content": "", "timestamp": 0},
        ),
        _entry(
            "u1",
            "sys",
            _BASE_TIMES[3],
            message={
                "role": "user",
                "content": "Task: report the answer.",
                "timestamp": 0,
            },
        ),
        _entry(
            "cb",
            "u1",
            _BASE_TIMES[4],
            type="custom_message",
            customType=BRIEF_CUSTOM_TYPE,
            content="Notes from earlier sessions",
            display=False,
            details={"ids": ["id-1", "id-2"]},
        ),
        _assistant(
            "a1",
            "cb",
            _BASE_TIMES[5],
            "toolUse",
            [
                {"type": "text", "text": "Looking at the store."},
                {"type": "toolCall", "id": "c1", "name": "read", "arguments": {}},
            ],
            _usage(1000, 50, cache_read=4000),
        ),
        _tool_result("t1", "a1", _BASE_TIMES[6], "read", 120),
        _assistant(
            "a2",
            "t1",
            _BASE_TIMES[7],
            "toolUse",
            [
                {"type": "thinking", "thinking": "next step"},
                {"type": "toolCall", "id": "c2", "name": "bash", "arguments": {}},
            ],
            _usage(200, 60, cache_read=5000, cache_write=100, reasoning=10),
        ),
        _tool_result(
            "t2",
            "a2",
            _BASE_TIMES[8],
            "bash",
            300,
            _usage(5, 20),
        ),
        {
            "type": "usage",
            "id": "cache-warm",
            "parentId": "t2",
            "timestamp": _BASE_TIMES[9],
            "kind": "cache_warm",
            "provider": "ollama-cloud",
            "model": "deepseek-v4.1-flash",
            "usage": _usage(0, 0, cache_read=3000),
        },
        {
            "type": "compaction",
            "id": "cmp",
            "parentId": "cache-warm",
            "timestamp": _BASE_TIMES[10],
            "summary": "earlier work",
            "firstKeptEntryId": "u1",
            "usage": _usage(900, 120),
        },
        _assistant(
            "a3",
            "cmp",
            _BASE_TIMES[11],
            "stop",
            [
                {"type": "thinking", "thinking": "done"},
                {"type": "text", "text": "Final answer: 42"},
            ],
            _usage(300, 200, cache_read=7000, reasoning=40),
        ),
        {"type": "agent_settled", "aborted": False, "timestamp": _BASE_TIMES[12]},
    ]


def _write(tmp_path: Path, entries: list[dict[str, Any]]) -> Path:
    """Write ``entries`` as a JSONL session file and return its path."""
    path = tmp_path / "session.jsonl"
    path.write_text(
        "".join(json.dumps(entry) + "\n" for entry in entries),
        encoding="utf-8",
    )
    return path


def _record(tmp_path: Path, entries: list[dict[str, Any]]) -> RunRecord:
    """Parse ``entries`` as a JSONL transcript and return the record."""
    return parse_transcript(_write(tmp_path, entries))


def _by_id(entries: list[dict[str, Any]], entry_id: str) -> int:
    """Return the index of the entry with ``entry_id``."""
    for index, entry in enumerate(entries):
        if entry.get("id") == entry_id:
            return index
    raise AssertionError(f"no entry {entry_id}")


# ---------------------------------------------------------------------------
# Window and counts
# ---------------------------------------------------------------------------


class TestRunWindow:
    """The record counts only the task window on the active branch."""

    def test_turns_tool_calls_and_results(self, tmp_path: Path) -> None:
        """Three completions, two tool calls and two tool results."""
        record = _record(tmp_path, _base_entries())

        assert record.turns == 3
        assert record.tool_calls == 2
        assert record.tool_results == 2
        assert record.stop_reasons == {"stop": 1, "toolUse": 2}

    def test_tool_counts_by_tool_name(self, tmp_path: Path) -> None:
        """Tool results are counted by ``toolName``."""
        record = _record(tmp_path, _base_entries())

        assert record.tool_counts == {"bash": 1, "read": 1}

    def test_tool_counts_name_grep_calls(self, tmp_path: Path) -> None:
        """``grep_calls`` counts the search baseline and names the binaries (§2).

        The FILES arm at 10k and 100k is measured by how much searching the
        agent does, so a ``bash`` command that runs ``grep``, ``rg`` or
        ``find`` is counted once — and the binary is recorded, because ``rg``
        is absent from the eval image and a run that tried it must show as
        such instead of as an unmeasured tool.  The match is the word, as the
        review specifies, so the fixture's ``echo 'grep is the baseline'``
        counts too — a deliberate conservative bias; a ``cat`` and a ``read``
        call do not.
        """
        entries: list[dict[str, Any]] = [
            {
                "type": "session",
                "version": 3,
                "id": "sess-grep",
                "timestamp": _BASE_TIMES[0],
                "cwd": "/tmp/run",
            },
            _entry(
                "u1",
                None,
                _BASE_TIMES[1],
                message={
                    "role": "user",
                    "content": "Task: find the fact.",
                    "timestamp": 0,
                },
            ),
            _assistant(
                "a1",
                "u1",
                _BASE_TIMES[2],
                "toolUse",
                [
                    {
                        "type": "toolCall",
                        "id": "c1",
                        "name": "bash",
                        "arguments": {"command": "grep -rl 'port 13305' history/"},
                    },
                    {
                        "type": "toolCall",
                        "id": "c2",
                        "name": "bash",
                        "arguments": {"command": "rg -n 'gate' history/ | head"},
                    },
                    {
                        "type": "toolCall",
                        "id": "c3",
                        "name": "bash",
                        "arguments": {"command": "find history -name '*.txt' | wc -l"},
                    },
                    {
                        "type": "toolCall",
                        "id": "c4",
                        "name": "bash",
                        "arguments": {"command": "cat history/ab/cd.txt"},
                    },
                    {
                        "type": "toolCall",
                        "id": "c5",
                        "name": "read",
                        "arguments": {"path": "history/ab/cd.txt"},
                    },
                    {
                        "type": "toolCall",
                        "id": "c6",
                        "name": "bash",
                        "arguments": {
                            "command": "echo 'grep is the baseline' > note.md"
                        },
                    },
                ],
            ),
            _assistant(
                "a2",
                "a1",
                _BASE_TIMES[3],
                "stop",
                [{"type": "text", "text": "The port is 13305."}],
            ),
        ]

        record = _record(tmp_path, entries)

        assert record.grep_calls == 4
        assert record.grep_binaries == {"find": 1, "grep": 2, "rg": 1}
        assert record.tool_calls == 6
        assert record.to_dict()["grep_calls"] == 4
        assert record.to_dict()["grep_binaries"] == {"find": 1, "grep": 2, "rg": 1}

    def test_entries_before_the_task_message_are_ignored(self, tmp_path: Path) -> None:
        """A pre-prompt completion is not part of the run."""
        entries = _base_entries()
        warmup = _assistant(
            "warm",
            None,
            "2026-12-30T09:59:00.000Z",
            "stop",
            [{"type": "text", "text": "warmup"}],
            _usage(9000, 900),
        )
        entries.insert(0, warmup)

        record = _record(tmp_path, entries)

        assert record.turns == 3
        assert record.usage.in_uncached == 2400
        assert record.final_text == "Final answer: 42"

    def test_entries_after_agent_settled_are_ignored(self, tmp_path: Path) -> None:
        """Work after settlement is not part of the scored run."""
        entries = _base_entries()
        entries.append(
            _assistant(
                "a4",
                "a3",
                "2026-12-30T10:00:20.000Z",
                "stop",
                [{"type": "text", "text": "late answer"}],
                _usage(7000, 700),
            )
        )

        record = _record(tmp_path, entries)

        assert record.turns == 3
        assert record.final_text == "Final answer: 42"
        assert record.usage.out == 430
        assert record.wall_clock_s == pytest.approx(9.8)

    def test_abandoned_branch_entries_are_ignored(self, tmp_path: Path) -> None:
        """A branch the run left never contributes a turn or a token."""
        entries = _base_entries()
        abandoned = _assistant(
            "ab1",
            "a1",
            "2026-12-30T10:00:01.500Z",
            "stop",
            [{"type": "text", "text": "abandoned"}],
            _usage(4000, 400),
        )
        entries.insert(_by_id(entries, "t1") + 1, abandoned)

        assert "ab1" not in active_branch_ids(entries)
        record = _record(tmp_path, entries)

        assert record.turns == 3
        assert record.usage.in_uncached == 2400
        assert record.final_text == "Final answer: 42"

    def test_non_terminal_stop_reason_is_not_a_turn(self, tmp_path: Path) -> None:
        """A missing stop reason is skipped and said out loud."""
        entries = _base_entries()
        partial = _assistant(
            "p1",
            "a1",
            "2026-12-30T10:00:01.100Z",
            "pending",
            [{"type": "toolCall", "id": "c9", "name": "read", "arguments": {}}],
        )
        entries.insert(_by_id(entries, "t1"), partial)
        entries[_by_id(entries, "t1")]["parentId"] = "p1"

        record = _record(tmp_path, entries)

        assert record.turns == 3
        assert record.tool_calls == 2
        assert any("not counted as a turn" in note for note in record.notes)

    def test_length_stop_reason_is_terminal(self, tmp_path: Path) -> None:
        """A truncated response is still one completion."""
        entries = _base_entries()
        entries.insert(
            _by_id(entries, "a3"),
            _assistant(
                "len",
                "cmp",
                "2026-12-30T10:00:04.000Z",
                "length",
                [{"type": "text", "text": "cut off"}],
                _usage(10, 5),
            ),
        )
        entries[_by_id(entries, "a3")]["parentId"] = "len"

        record = _record(tmp_path, entries)

        assert record.turns == 4
        assert record.stop_reasons["length"] == 1
        assert record.final_text == "Final answer: 42"

    def test_tool_call_and_result_mismatch_is_noted(self, tmp_path: Path) -> None:
        """Two calls with one result is a trace defect, not a silent count."""
        entries = _base_entries()
        entries[_by_id(entries, "a1")]["message"]["content"].append(
            {"type": "toolCall", "id": "c3", "name": "bash", "arguments": {}}
        )

        record = _record(tmp_path, entries)

        assert (record.tool_calls, record.tool_results) == (3, 2)
        assert any("differ" in note for note in record.notes)

    def test_source_label_round_trips(self, tmp_path: Path) -> None:
        """The record names the transcript it came from."""
        path = _write(tmp_path, _base_entries())

        record = parse_transcript(path)

        assert record.source == str(path)

    def test_tool_result_without_a_name_counts_as_unknown(self, tmp_path: Path) -> None:
        """An unnamed tool result is counted, under ``unknown``."""
        entries = _base_entries()
        del entries[_by_id(entries, "t1")]["message"]["toolName"]

        record = _record(tmp_path, entries)

        assert record.tool_counts == {"bash": 1, "unknown": 1}


# ---------------------------------------------------------------------------
# Wall-clock and tool time
# ---------------------------------------------------------------------------


class TestTiming:
    """Wall-clock and tool time, with their fallbacks named."""

    def test_wall_clock_from_agent_settled(self, tmp_path: Path) -> None:
        """Settlement minus the task message is the run's wall-clock."""
        record = _record(tmp_path, _base_entries())

        assert record.wall_clock_s == pytest.approx(9.8)
        assert record.wall_clock_source == WALL_CLOCK_SETTLED

    def test_wall_clock_falls_back_to_last_assistant_message(
        self, tmp_path: Path
    ) -> None:
        """Without an ``agent_settled`` entry the last completion ends the run."""
        entries = [
            entry for entry in _base_entries() if entry["type"] != "agent_settled"
        ]

        record = _record(tmp_path, entries)

        assert record.wall_clock_s == pytest.approx(4.8)
        assert record.wall_clock_source == WALL_CLOCK_LAST_ASSISTANT
        assert any("no agent_settled" in note for note in record.notes)

    def test_wall_clock_falls_back_to_last_entry(self, tmp_path: Path) -> None:
        """With no completion either, the last entry ends the run."""
        entries = [
            _base_entries()[0],
            _base_entries()[3],
            _entry(
                "tail",
                "u1",
                "2026-12-30T10:00:02.000Z",
                type="custom",
                customType="note",
                content="no completion here",
            ),
        ]

        record = _record(tmp_path, entries)

        assert record.wall_clock_s == pytest.approx(1.8)
        assert record.wall_clock_source == WALL_CLOCK_LAST_ENTRY
        assert record.turns == 0

    def test_wall_clock_unavailable_without_task_timestamp(
        self, tmp_path: Path
    ) -> None:
        """A task message without a timestamp cannot time the run."""
        entries = _base_entries()
        del entries[_by_id(entries, "u1")]["timestamp"]

        record = _record(tmp_path, entries)

        assert record.wall_clock_s is None
        assert record.wall_clock_source == WALL_CLOCK_UNAVAILABLE
        assert any("no parseable timestamp" in note for note in record.notes)

    def test_tool_time_from_result_durations(self, tmp_path: Path) -> None:
        """A session file times tools through each result's ``durationMs``."""
        record = _record(tmp_path, _base_entries())

        assert record.tool_time_s == pytest.approx(0.42)
        assert record.tool_time_source == TOOL_TIME_RESULT_DURATION

    def test_tool_time_prefers_execution_events(self, tmp_path: Path) -> None:
        """Captured ``tool_execution_end`` events win over message durations."""
        entries = _base_entries()
        entries.insert(
            _by_id(entries, "a3") - 1,
            {
                "type": "tool_execution_end",
                "timestamp": "2026-12-30T10:00:02.900Z",
                "toolName": "bash",
                "durationMs": 700,
            },
        )

        record = _record(tmp_path, entries)

        assert record.tool_time_s == pytest.approx(0.7)
        assert record.tool_time_source == TOOL_TIME_EVENTS

    def test_tool_time_absent_without_tools(self, tmp_path: Path) -> None:
        """A run with no tool results reports no tool time."""
        entries = [
            _base_entries()[0],
            _base_entries()[3],
            _assistant(
                "only",
                "u1",
                "2026-12-30T10:00:01.000Z",
                "stop",
                [{"type": "text", "text": "Answer: 42"}],
                _usage(10, 5),
            ),
        ]

        record = _record(tmp_path, entries)

        assert record.tool_time_s is None
        assert record.tool_time_source == TOOL_TIME_UNAVAILABLE

    def test_wall_clock_unavailable_when_nothing_ends_the_run(
        self, tmp_path: Path
    ) -> None:
        """A task message alone leaves the end of the run unmeasured."""
        entries = [_base_entries()[3]]

        record = _record(tmp_path, entries)

        assert record.wall_clock_s is None
        assert record.wall_clock_source == WALL_CLOCK_UNAVAILABLE
        assert any("no timestamp ends" in note for note in record.notes)


# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------


class TestUsage:
    """Usage is summed per completion, cache kept apart and reasoning never doubled."""

    def test_totals_cover_messages_usage_entries_and_compaction(
        self, tmp_path: Path
    ) -> None:
        """Assistant, ``usage`` entry and compaction blocks all count."""
        usage = _record(tmp_path, _base_entries()).usage

        assert usage.in_uncached == 2400
        assert usage.cached_in == 19000
        assert usage.cache_write == 100
        assert usage.in_billed == 21500
        assert usage.out == 430

    def test_reasoning_is_reported_not_added_to_output(self, tmp_path: Path) -> None:
        """Reasoning tokens are inside ``output`` on providers that report both."""
        usage = _record(tmp_path, _base_entries()).usage

        assert usage.reasoning == 50
        assert usage.out == 430

    def test_nested_tool_usage_stays_out_of_the_agent_totals(
        self, tmp_path: Path
    ) -> None:
        """A tool's nested model work is reported beside the run, not inside it."""
        usage = _record(tmp_path, _base_entries()).usage

        assert usage.nested_out == 20
        assert usage.in_billed == 21500
        assert usage.out == 430

    def test_total_tokens_follow_every_counted_block(self, tmp_path: Path) -> None:
        """Provider totals are summed beside the components."""
        usage = _record(tmp_path, _base_entries()).usage

        assert usage.total_tokens == 21930

    def test_usage_values_are_coerced_to_numbers(self, tmp_path: Path) -> None:
        """A provider that sends strings still yields integer tokens."""
        entries = [
            _base_entries()[0],
            _base_entries()[3],
            _assistant(
                "a1",
                "u1",
                "2026-12-30T10:00:01.000Z",
                "stop",
                [{"type": "text", "text": "Answer: 42"}],
                {
                    "input": "1000",
                    "output": 50,
                    "cacheRead": 4000.5,
                    "cacheWrite": True,
                    "reasoning": 0,
                },
            ),
        ]

        record = _record(tmp_path, entries)

        assert record.usage.in_uncached == 1000
        assert record.usage.cached_in == 4000
        assert record.usage.cache_write == 1
        assert record.usage.out == 50

    def test_tool_duration_as_a_string_is_coerced(self, tmp_path: Path) -> None:
        """A string ``durationMs`` still times the tool."""
        entries = _base_entries()
        entries[_by_id(entries, "t1")]["message"]["durationMs"] = "120"

        record = _record(tmp_path, entries)

        assert record.tool_time_s == pytest.approx(0.42)

    def test_branch_summary_usage_is_noted(self, tmp_path: Path) -> None:
        """A branch summary's summary tokens are outside the run's usage."""
        entries = _base_entries()
        entries.insert(
            _by_id(entries, "a3"),
            {
                "type": "branch_summary",
                "id": "bs",
                "parentId": "cmp",
                "timestamp": "2026-12-30T10:00:04.000Z",
                "fromId": "a2",
                "summary": "abandoned path",
                "usage": _usage(70, 30),
            },
        )
        entries[_by_id(entries, "a3")]["parentId"] = "bs"

        record = _record(tmp_path, entries)

        assert any("branch summary" in note for note in record.notes)
        assert record.usage.in_uncached == 2400

    def test_cache_not_reported_when_every_completion_reads_zero(
        self, tmp_path: Path
    ) -> None:
        """A zero cache read is recorded as unreported, never as no cache."""
        entries = _base_entries()
        for entry in entries:
            message = entry.get("message")
            if isinstance(message, dict) and message.get("role") == "assistant":
                message["usage"]["cacheRead"] = 0
            if entry["type"] == "usage":
                entry["usage"]["cacheRead"] = 0

        record = _record(tmp_path, entries)

        assert record.cache_reported is False
        assert CACHE_NOT_REPORTED in record.notes
        assert record.usage.cached_in == 0

    def test_cache_reported_when_any_completion_reads_the_cache(
        self, tmp_path: Path
    ) -> None:
        """One cache read is enough to call the cache reported."""
        record = _record(tmp_path, _base_entries())

        assert record.cache_reported is True
        assert CACHE_NOT_REPORTED not in record.notes

    def test_cached_fraction_and_empty_denominator(self) -> None:
        """The cached share is a fraction of billed input, 0.0 when empty."""
        usage = UsageTotals(in_uncached=1000, cached_in=3000)

        assert usage.in_billed == 4000
        assert usage.cached_in_fraction == pytest.approx(0.75)
        assert UsageTotals().cached_in_fraction == 0.0
        assert UsageTotals().in_billed == 0

    def test_usage_totals_default_to_zero(self) -> None:
        """A default usage block is all zeros, derived fields included."""
        assert UsageTotals().to_dict() == {
            "in_uncached": 0,
            "cached_in": 0,
            "cache_write": 0,
            "in_billed": 0,
            "cached_in_fraction": 0.0,
            "out": 0,
            "reasoning": 0,
            "total_tokens": 0,
            "nested_out": 0,
        }


# ---------------------------------------------------------------------------
# Final answer, model and briefing
# ---------------------------------------------------------------------------


class TestFinalText:
    """The final answer is the last terminal stop message's text."""

    def test_final_text_skips_thinking_blocks(self, tmp_path: Path) -> None:
        """Only text blocks form the answer."""
        record = _record(tmp_path, _base_entries())

        assert record.final_text == "Final answer: 42"

    def test_last_stop_message_wins(self, tmp_path: Path) -> None:
        """Two stop messages: the later one is the answer."""
        entries = _base_entries()
        entries.insert(
            _by_id(entries, "a3"),
            _assistant(
                "early",
                "cmp",
                "2026-12-30T10:00:04.000Z",
                "stop",
                [{"type": "text", "text": "rough draft"}],
                _usage(10, 5),
            ),
        )
        entries[_by_id(entries, "a3")]["parentId"] = "early"

        record = _record(tmp_path, entries)

        assert record.final_text == "Final answer: 42"

    def test_string_content_is_accepted(self, tmp_path: Path) -> None:
        """Older messages persisted content as a plain string."""
        entries = [
            _base_entries()[0],
            _base_entries()[3],
            _entry(
                "s1",
                "u1",
                "2026-12-30T10:00:01.000Z",
                message={
                    "role": "assistant",
                    "content": "Answer: 42",
                    "provider": "ollama-cloud",
                    "model": "deepseek-v4.1-flash",
                    "stopReason": "stop",
                    "usage": _usage(10, 5),
                },
            ),
        ]

        record = _record(tmp_path, entries)

        assert record.final_text == "Answer: 42"

    def test_missing_stop_message_is_noted(self, tmp_path: Path) -> None:
        """A run that never stopped cleanly says so."""
        entries = [
            _base_entries()[0],
            _base_entries()[3],
            _assistant(
                "aborted",
                "u1",
                "2026-12-30T10:00:01.000Z",
                "aborted",
                [{"type": "text", "text": "half an answer"}],
                _usage(10, 5),
            ),
        ]

        record = _record(tmp_path, entries)

        assert record.final_text is None
        assert any("stopReason 'stop'" in note for note in record.notes)

    def test_model_is_provider_slash_model(self, tmp_path: Path) -> None:
        """The record names the model of the last completion."""
        record = _record(tmp_path, _base_entries())

        assert record.model == "ollama-cloud/deepseek-v4.1-flash"

    def test_unusual_content_yields_empty_text(self, tmp_path: Path) -> None:
        """Missing content and non-text blocks leave an empty final answer."""
        entries = [
            _base_entries()[0],
            _base_entries()[3],
            _assistant(
                "a1",
                "u1",
                "2026-12-30T10:00:01.000Z",
                "stop",
                [],
                _usage(10, 5),
            ),
        ]
        entries[-1]["message"]["content"] = None

        no_content = _record(tmp_path, entries)

        assert no_content.final_text == ""

        entries[-1]["message"]["content"] = [
            "bare string block",
            {"type": "text", "text": 7},
            {"type": "image", "data": "", "mimeType": "image/png"},
        ]

        odd_blocks = _record(tmp_path, entries)

        assert odd_blocks.final_text == ""

    def test_multiple_models_are_noted(self, tmp_path: Path) -> None:
        """A run that switched models is reported, not silently averaged."""
        entries = _base_entries()
        entries[_by_id(entries, "a3")]["message"]["model"] = "glm-5.4"

        record = _record(tmp_path, entries)

        assert record.model == "ollama-cloud/glm-5.4"
        assert any("more than one model" in note for note in record.notes)


class TestBriefedIds:
    """Briefed memory ids come from the briefing's ``details.ids``."""

    def test_briefed_ids_in_order(self, tmp_path: Path) -> None:
        """The briefing's ids are carried into the record."""
        record = _record(tmp_path, _base_entries())

        assert record.briefed_ids == ("id-1", "id-2")

    def test_malformed_details_are_skipped(self, tmp_path: Path) -> None:
        """A briefing without usable ``details.ids`` adds no ids."""
        entries = _base_entries()
        entries.insert(
            _by_id(entries, "a1"),
            _entry(
                "cb2",
                "cb",
                "2026-12-30T10:00:00.350Z",
                type="custom_message",
                customType=BRIEF_CUSTOM_TYPE,
                content="briefing with list details",
                details=["id-9"],
            ),
        )
        entries.insert(
            _by_id(entries, "a1"),
            _entry(
                "cb3",
                "cb2",
                "2026-12-30T10:00:00.400Z",
                type="custom_message",
                customType=BRIEF_CUSTOM_TYPE,
                content="briefing with string ids",
                details={"ids": "id-9"},
            ),
        )
        entries[_by_id(entries, "a1")]["parentId"] = "cb3"

        record = _record(tmp_path, entries)

        assert record.briefed_ids == ("id-1", "id-2")

    def test_other_custom_types_are_not_briefs(self, tmp_path: Path) -> None:
        """A custom message of another type contributes no ids."""
        entries = _base_entries()
        entries.insert(
            _by_id(entries, "a3"),
            _entry(
                "other",
                "cmp",
                "2026-12-30T10:00:04.000Z",
                type="custom_message",
                customType="something-else",
                content="not a briefing",
                details={"ids": ["id-9"]},
            ),
        )
        entries[_by_id(entries, "a3")]["parentId"] = "other"

        record = _record(tmp_path, entries)

        assert record.briefed_ids == ("id-1", "id-2")

    def test_duplicate_and_malformed_ids_are_dropped(self, tmp_path: Path) -> None:
        """Ids are unique, in order, and only strings survive."""
        entries = _base_entries()
        second = _entry(
            "cb2",
            "cb3",
            "2026-12-30T10:00:00.400Z",
            type="custom_message",
            customType=BRIEF_CUSTOM_TYPE,
            content="second briefing",
            details={"ids": ["id-2", 7, "id-3", None]},
        )
        entries.insert(_by_id(entries, "a1"), second)
        entries.insert(
            _by_id(entries, "a1"),
            _entry(
                "cb3",
                "cb",
                "2026-12-30T10:00:00.350Z",
                type="custom_message",
                customType=BRIEF_CUSTOM_TYPE,
                content="briefing without details",
            ),
        )
        entries[_by_id(entries, "a1")]["parentId"] = "cb2"

        record = _record(tmp_path, entries)

        assert record.briefed_ids == ("id-1", "id-2", "id-3")


# ---------------------------------------------------------------------------
# Reading and serialising
# ---------------------------------------------------------------------------


class TestLoadEntries:
    """The JSONL reader is strict about lines and lenient about blanks."""

    def test_blank_lines_are_skipped(self, tmp_path: Path) -> None:
        """Blank lines are not entries."""
        path = tmp_path / "session.jsonl"
        path.write_text(
            '{"type":"session"}\n\n\n{"type":"message"}\n\n', encoding="utf-8"
        )

        entries = load_entries(path)

        assert [entry["type"] for entry in entries] == ["session", "message"]

    def test_bad_json_raises(self, tmp_path: Path) -> None:
        """A truncated line fails loudly with its line number."""
        path = tmp_path / "session.jsonl"
        path.write_text('{"type":"session"}\n{"type":\n', encoding="utf-8")

        with pytest.raises(TranscriptError, match=r":2: not JSON"):
            load_entries(path)

    def test_non_object_entry_raises(self, tmp_path: Path) -> None:
        """An entry that is not a JSON object is a malformed transcript."""
        path = tmp_path / "session.jsonl"
        path.write_text("[1, 2, 3]\n", encoding="utf-8")

        with pytest.raises(TranscriptError, match="not an object"):
            load_entries(path)

    def test_missing_task_message_raises(self, tmp_path: Path) -> None:
        """A transcript with no user message cannot yield a run record."""
        path = _write(tmp_path, [_base_entries()[0]])

        with pytest.raises(TranscriptError, match="no task user message"):
            parse_transcript(path)


class TestSerialisation:
    """The record's JSON form is complete and stable."""

    def test_to_dict_is_json_serialisable(self, tmp_path: Path) -> None:
        """Every field survives a JSON round trip."""
        record = _record(tmp_path, _base_entries())

        payload = json.loads(json.dumps(record.to_dict()))

        assert payload["turns"] == 3
        assert payload["tool_counts"] == {"bash": 1, "read": 1}
        assert payload["usage"]["in_billed"] == 21500
        assert payload["usage"]["out"] == 430
        assert payload["final_text"] == "Final answer: 42"
        assert payload["briefed_ids"] == ["id-1", "id-2"]
        assert payload["wall_clock_s"] == pytest.approx(9.8)
        assert payload["wall_clock_source"] == WALL_CLOCK_SETTLED
        assert payload["tool_time_source"] == TOOL_TIME_RESULT_DURATION
        assert payload["cache_reported"] is True
        assert payload["notes"] == []

    def test_parse_entries_carries_the_source_label(self) -> None:
        """Parsing in memory names the source it was given."""
        record = parse_entries(_base_entries(), source="fixture://run-1")

        assert record.source == "fixture://run-1"
        assert record.turns == 3


class TestCli:
    """The CLI prints one record and fails with exit 2."""

    def test_prints_the_record_as_json(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A good transcript prints its record and exits 0."""
        path = _write(tmp_path, _base_entries())

        code = main([str(path)])

        assert code == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["turns"] == 3
        assert payload["final_text"] == "Final answer: 42"

    def test_missing_file_exits_2(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """An unreadable transcript is an error, not an empty record."""
        code = main([str(tmp_path / "absent.jsonl")])

        assert code == 2
        assert "error:" in capsys.readouterr().err

    def test_malformed_transcript_exits_2(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A malformed transcript is reported on stderr."""
        path = tmp_path / "session.jsonl"
        path.write_text("not json\n", encoding="utf-8")

        code = main([str(path)])

        assert code == 2
        assert "not JSON" in capsys.readouterr().err
