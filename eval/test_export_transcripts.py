"""Tests for eval.export_transcripts — JSONL normalization."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.export_transcripts import _output_name, export_transcripts

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_MSG_USER = {
    "message": {
        "id": "msg-1",
        "role": "user",
        "content": "Hello",
    },
    "session": {"id": "sess-aaaa1111"},
    "timestamp": "2024-01-01T00:00:00Z",
}

_MSG_ASSISTANT = {
    "message": {
        "id": "msg-2",
        "role": "assistant",
        "content": "Hi there",
    },
    "session": {"id": "sess-aaaa1111"},
    "timestamp": "2024-01-01T00:00:01Z",
}

_MSG_OTHER_SESSION = {
    "message": {
        "id": "msg-3",
        "role": "user",
        "content": "Second session",
    },
    "session": {"id": "sess-bbbb2222"},
    "timestamp": "2024-01-02T00:00:00Z",
}

_VALID_JSONL = json.dumps(_MSG_USER) + "\n" + json.dumps(_MSG_ASSISTANT) + "\n"


@pytest.fixture
def tmp_jsonl(tmp_path: Path) -> Path:
    """Write a JSONL file with one session's messages."""
    p = tmp_path / "session.jsonl"
    p.write_text(_VALID_JSONL, encoding="utf-8")
    return p


@pytest.fixture
def output_dir(tmp_path: Path) -> Path:
    return tmp_path / "data"


# ---------------------------------------------------------------------------
# _output_name
# ---------------------------------------------------------------------------


def test_output_name_deterministic() -> None:
    """Full session id is used — no truncation — so distinct ids never collide."""
    assert _output_name("sess-aaaa1111") == "session_sess-aaaa1111.json"


def test_output_name_distinct_prefixes() -> None:
    """Two session ids sharing an 8-char prefix produce different filenames."""
    id_a = "sess-aaaa1111"
    id_b = "sess-aaaa2222"
    name_a = _output_name(id_a)
    name_b = _output_name(id_b)
    assert name_a != name_b
    assert id_a in name_a
    assert id_b in name_b


# ---------------------------------------------------------------------------
# export_transcripts — happy path
# ---------------------------------------------------------------------------


def test_export_single_session(tmp_jsonl: Path, output_dir: Path) -> None:
    written = export_transcripts(tmp_jsonl, output_dir)
    assert len(written) == 1

    transcript = json.loads(written[0].read_text(encoding="utf-8"))
    assert transcript["session_id"] == "sess-aaaa1111"
    assert len(transcript["messages"]) == 2
    assert transcript["messages"][0]["message"]["role"] == "user"


def test_export_multiple_sessions(tmp_path: Path, output_dir: Path) -> None:
    jsonl = tmp_path / "multi.jsonl"
    jsonl.write_text(
        json.dumps(_MSG_USER) + "\n" + json.dumps(_MSG_OTHER_SESSION) + "\n",
        encoding="utf-8",
    )

    written = export_transcripts(jsonl, output_dir)
    assert len(written) == 2

    ids = {json.loads(p.read_text(encoding="utf-8"))["session_id"] for p in written}
    assert ids == {"sess-aaaa1111", "sess-bbbb2222"}


def test_export_creates_output_dir(tmp_jsonl: Path, tmp_path: Path) -> None:
    nested = tmp_path / "a" / "b" / "data"
    written = export_transcripts(tmp_jsonl, nested)
    assert nested.exists()
    assert len(written) == 1


def test_export_output_is_sorted(tmp_path: Path, output_dir: Path) -> None:
    """Written paths should be sorted for deterministic ordering."""
    jsonl = tmp_path / "order.jsonl"
    # Write in reverse session-id order
    jsonl.write_text(
        json.dumps(_MSG_OTHER_SESSION) + "\n" + json.dumps(_MSG_USER) + "\n",
        encoding="utf-8",
    )
    written = export_transcripts(jsonl, output_dir)
    assert written == sorted(written)


# ---------------------------------------------------------------------------
# export_transcripts — edge cases
# ---------------------------------------------------------------------------


def test_export_empty_file(tmp_path: Path, output_dir: Path) -> None:
    jsonl = tmp_path / "empty.jsonl"
    jsonl.write_text("", encoding="utf-8")
    written = export_transcripts(jsonl, output_dir)
    assert written == []


def test_export_skips_malformed_lines(tmp_path: Path, output_dir: Path) -> None:
    jsonl = tmp_path / "mixed.jsonl"
    jsonl.write_text(
        _VALID_JSONL + "this is not json\n" + "\n",
        encoding="utf-8",
    )
    written = export_transcripts(jsonl, output_dir)
    assert len(written) == 1


def test_export_skips_lines_without_session_id(
    tmp_path: Path, output_dir: Path
) -> None:
    jsonl = tmp_path / "no_session.jsonl"
    jsonl.write_text(
        json.dumps({"message": {"role": "user", "content": "no session"}}) + "\n",
        encoding="utf-8",
    )
    written = export_transcripts(jsonl, output_dir)
    assert written == []


def test_export_missing_file_raises(tmp_path: Path, output_dir: Path) -> None:
    with pytest.raises(FileNotFoundError):
        export_transcripts(tmp_path / "nope.jsonl", output_dir)
