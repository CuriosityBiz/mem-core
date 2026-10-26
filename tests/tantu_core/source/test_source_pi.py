"""Tests for :mod:`tantu_core.source_pi`.

Verifies:

1. **Port conformance** — ``isinstance(source, SessionSource)``.
2. **Verbatim fidelity** — content is byte-identical to source turns.
3. **Provenance** — ``source_uri``, ``span``, ``observed_at`` populated.
4. **Trivial-turn filter** — empty content, whitespace-only content,
   non-user/assistant roles are dropped.
5. **No source mutation** — file bytes unchanged after ``records()``.
6. **Determinism** — two adapter instances produce identical records.
7. **Malformed JSONL** — raises ``ValueError`` with path and line number.
8. **Both formats** — JSONL (flat and nested) and exporter JSON.
9. **ID determinism** — ``f"{session_id}:{turn_ordinal}"`` with ordinal
   scoped to session and counting only kept turns.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from tantu_core.ports import SessionSource
from tantu_core.source.source_pi import PiSessionSource
from tantu_core.types import Provenance, VerbatimRecord

# ---------------------------------------------------------------------------
# Fixtures — inline dicts, never read eval/data
# ---------------------------------------------------------------------------

# Base message shapes (eval's nested format).
_MSG_USER = {
    "message": {"role": "user", "content": "Hello world"},
    "session": {"id": "sess-001"},
    "timestamp": "2026-01-01T00:00:00Z",
}

_MSG_ASSISTANT = {
    "message": {"role": "assistant", "content": "Hi back!"},
    "session": {"id": "sess-001"},
    "timestamp": "2026-01-01T00:00:01Z",
}

_MSG_SYS = {
    "message": {"role": "system", "content": "Ignore me"},
    "session": {"id": "sess-001"},
    "timestamp": "2026-01-01T00:00:02Z",
}

_MSG_EMPTY = {
    "message": {"role": "user", "content": ""},
    "session": {"id": "sess-001"},
    "timestamp": "2026-01-01T00:00:03Z",
}

_MSG_WHITESPACE = {
    "message": {"role": "user", "content": "   \n  "},
    "session": {"id": "sess-001"},
    "timestamp": "2026-01-01T00:00:04Z",
}

# Flat JSONL shapes (role/content at top level, epoch-ms timestamp).
_FLAT_USER = {
    "session": {"id": "sess-002"},
    "role": "user",
    "content": "Flat JSONL content",
    "timestamp": 1735689601000,  # 2025-01-01T00:00:01Z
}

_FLAT_ASSISTANT = {
    "session": {"id": "sess-002"},
    "role": "assistant",
    "content": "Flat response",
    "timestamp": 1735689602000,
}

# Unicode content — verbatim fidelity test.
_UNICODE_CONTENT = "Café résumé naïve 日本語 🎉"


@pytest.fixture
def tmp_jsonl(tmp_path: Path) -> Path:
    """JSONL file with two nested-format turns."""
    p = tmp_path / "nested.jsonl"
    p.write_text(
        json.dumps(_MSG_USER) + "\n" + json.dumps(_MSG_ASSISTANT) + "\n",
        encoding="utf-8",
    )
    return p


@pytest.fixture
def tmp_jsonl_flat(tmp_path: Path) -> Path:
    """JSONL file with two flat-format turns."""
    p = tmp_path / "flat.jsonl"
    p.write_text(
        json.dumps(_FLAT_USER) + "\n" + json.dumps(_FLAT_ASSISTANT) + "\n",
        encoding="utf-8",
    )
    return p


@pytest.fixture
def tmp_exporter_json(tmp_path: Path) -> Path:
    """Exporter JSON file (single session with multiple messages)."""
    data = {
        "session_id": "sess-001",
        "messages": [
            _MSG_USER,
            _MSG_ASSISTANT,
            _MSG_SYS,  # should be filtered (system role)
            _MSG_EMPTY,  # should be filtered (empty content)
            _MSG_WHITESPACE,  # should be filtered (whitespace content)
        ],
    }
    p = tmp_path / "exporter.json"
    p.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return p


@pytest.fixture
def tmp_unicode_jsonl(tmp_path: Path) -> Path:
    """JSONL file with unicode content for verbatim fidelity test."""
    p = tmp_path / "unicode.jsonl"
    entry = {
        "message": {"role": "user", "content": _UNICODE_CONTENT},
        "session": {"id": "sess-unicode"},
        "timestamp": 1735689601000,
    }
    p.write_text(json.dumps(entry, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


@pytest.fixture
def tmp_malformed_jsonl(tmp_path: Path) -> Path:
    """JSONL file with a malformed line."""
    p = tmp_path / "bad.jsonl"
    p.write_text(
        json.dumps(_MSG_USER) + "\n" + "this is not json\n" + "\n",
        encoding="utf-8",
    )
    return p


@pytest.fixture
def tmp_malformed_json(tmp_path: Path) -> Path:
    """Exporter JSON file with malformed JSON."""
    p = tmp_path / "bad.json"
    p.write_text("not valid json at all", encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# Port conformance
# ---------------------------------------------------------------------------


def test_port_conformance() -> None:
    """PiSessionSource must conform to the SessionSource protocol."""
    source = PiSessionSource(Path("/dev/null"))
    assert isinstance(source, SessionSource)


# ---------------------------------------------------------------------------
# Verbatim fidelity
# ---------------------------------------------------------------------------


def test_verbatim_fidelity_nested(tmp_jsonl: Path) -> None:
    """Content must be byte-identical to source turns."""
    source = PiSessionSource(tmp_jsonl)
    records = asyncio.run(source.records())
    assert len(records) == 2
    assert records[0].content == "Hello world"
    assert records[1].content == "Hi back!"


def test_verbatim_fidelity_flat(tmp_jsonl_flat: Path) -> None:
    """Flat JSONL content must be byte-identical to source."""
    source = PiSessionSource(tmp_jsonl_flat)
    records = asyncio.run(source.records())
    assert len(records) == 2
    assert records[0].content == "Flat JSONL content"
    assert records[1].content == "Flat response"


def test_verbatim_fidelity_unicode(tmp_unicode_jsonl: Path) -> None:
    """Unicode and emoji content must survive byte-identical."""
    source = PiSessionSource(tmp_unicode_jsonl)
    records = asyncio.run(source.records())
    assert len(records) == 1
    assert records[0].content == _UNICODE_CONTENT
    # Ensure no encoding artefacts
    assert records[0].content.encode("utf-8") == _UNICODE_CONTENT.encode("utf-8")


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


def test_provenance_fields(tmp_jsonl: Path) -> None:
    """All provenance fields must be populated."""
    source = PiSessionSource(tmp_jsonl)
    records = asyncio.run(source.records())
    for rec in records:
        assert rec.provenance.source_uri is not None
        assert rec.provenance.source_uri.startswith("file://")
        assert rec.provenance.span is not None
        assert rec.provenance.observed_at is not None


def test_provenance_span_values(tmp_jsonl: Path) -> None:
    """Span should reflect the session-scoped turn ordinal."""
    source = PiSessionSource(tmp_jsonl)
    records = asyncio.run(source.records())
    assert records[0].provenance.span == "1"
    assert records[1].provenance.span == "2"


def test_provenance_source_uri(tmp_jsonl: Path) -> None:
    """source_uri must be file:// + absolute path (Path.as_uri())."""
    path = tmp_jsonl.resolve()
    source = PiSessionSource(path)
    records = asyncio.run(source.records())
    expected_uri = path.as_uri()
    for rec in records:
        assert rec.provenance.source_uri == expected_uri


# ---------------------------------------------------------------------------
# Trivial-turn filter
# ---------------------------------------------------------------------------


def test_filter_empty_content(tmp_jsonl: Path, tmp_path: Path) -> None:
    """Empty content turns must be dropped."""
    p = tmp_path / "empty_content.jsonl"
    p.write_text(
        json.dumps(_MSG_USER) + "\n" + json.dumps(_MSG_EMPTY) + "\n",
        encoding="utf-8",
    )
    source = PiSessionSource(p)
    records = asyncio.run(source.records())
    assert len(records) == 1
    assert records[0].content == "Hello world"


def test_filter_whitespace_content(tmp_jsonl: Path, tmp_path: Path) -> None:
    """Whitespace-only content turns must be dropped."""
    p = tmp_path / "ws_content.jsonl"
    p.write_text(
        json.dumps(_MSG_USER) + "\n" + json.dumps(_MSG_WHITESPACE) + "\n",
        encoding="utf-8",
    )
    source = PiSessionSource(p)
    records = asyncio.run(source.records())
    assert len(records) == 1
    assert records[0].content == "Hello world"


def test_filter_system_role(tmp_exporter_json: Path) -> None:
    """Non-user/assistant roles must be dropped."""
    source = PiSessionSource(tmp_exporter_json)
    records = asyncio.run(source.records())
    assert len(records) == 2  # user + assistant; sys/empty/ws dropped
    roles = {rec.content for rec in records}
    assert "Hello world" in roles
    assert "Hi back!" in roles


def test_filter_combined(tmp_exporter_json: Path) -> None:
    """Empty, whitespace, and system turns all dropped together."""
    source = PiSessionSource(tmp_exporter_json)
    records = asyncio.run(source.records())
    # Original: 5 messages → filtered to 2
    assert len(records) == 2


# ---------------------------------------------------------------------------
# No source mutation
# ---------------------------------------------------------------------------


def test_no_source_mutation_jsonl(tmp_jsonl: Path) -> None:
    """Reading records must not modify the source file."""
    original_bytes = tmp_jsonl.read_bytes()
    source = PiSessionSource(tmp_jsonl)
    asyncio.run(source.records())
    assert tmp_jsonl.read_bytes() == original_bytes


def test_no_source_mutation_json(tmp_exporter_json: Path) -> None:
    """Reading exporter JSON must not modify the source file."""
    original_bytes = tmp_exporter_json.read_bytes()
    source = PiSessionSource(tmp_exporter_json)
    asyncio.run(source.records())
    assert tmp_exporter_json.read_bytes() == original_bytes


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_determinism_across_instances(tmp_jsonl: Path) -> None:
    """Two independent instances on the same file must produce identical records."""
    source_a = PiSessionSource(tmp_jsonl)
    source_b = PiSessionSource(tmp_jsonl)
    recs_a = asyncio.run(source_a.records())
    recs_b = asyncio.run(source_b.records())
    assert recs_a == recs_b


def test_id_determinism(tmp_jsonl: Path) -> None:
    """Record IDs must be deterministic: session_id:turn_ordinal."""
    source = PiSessionSource(tmp_jsonl)
    records = asyncio.run(source.records())
    assert records[0].id == "sess-001:1"
    assert records[1].id == "sess-001:2"


# ---------------------------------------------------------------------------
# Malformed input → ValueError
# ---------------------------------------------------------------------------


def test_malformed_jsonl_raises_value_error(tmp_malformed_jsonl: Path) -> None:
    """Malformed JSONL lines must raise ValueError with path + line number."""
    source = PiSessionSource(tmp_malformed_jsonl)
    with pytest.raises(ValueError) as exc_info:
        asyncio.run(source.records())
    err_msg = str(exc_info.value)
    assert "malformed" in err_msg.lower() or "json" in err_msg.lower()
    assert str(tmp_malformed_jsonl) in err_msg
    assert "line 2" in err_msg


def test_malformed_json_raises_value_error(
    tmp_malformed_json: Path,
) -> None:
    """Malformed exporter JSON must raise ValueError."""
    source = PiSessionSource(tmp_malformed_json)
    with pytest.raises(ValueError) as exc_info:
        asyncio.run(source.records())
    err_msg = str(exc_info.value)
    assert "malformed" in err_msg.lower() or "json" in err_msg.lower()


# ---------------------------------------------------------------------------
# Exporter JSON format
# ---------------------------------------------------------------------------


def test_exporter_json_round_trip(tmp_exporter_json: Path) -> None:
    """Exporter JSON: sessions parse correctly through the same iterator."""
    source = PiSessionSource(tmp_exporter_json)
    records = asyncio.run(source.records())
    assert len(records) == 2
    assert records[0].content == "Hello world"
    assert records[1].content == "Hi back!"
    # Provenance is correct.
    for rec in records:
        assert rec.provenance.source_uri is not None
        assert rec.provenance.span is not None


def test_exporter_json_session_id_override(
    tmp_path: Path,
) -> None:
    """Messages with differing session id inherit the file-level session_id."""
    data = {
        "session_id": "file-sess",
        "messages": [
            {
                "message": {"role": "user", "content": "test"},
                "session": {"id": "other-sess"},
                "timestamp": 1735689601000,
            },
        ],
    }
    p = tmp_path / "override.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    source = PiSessionSource(p)
    records = asyncio.run(source.records())
    assert len(records) == 1
    assert records[0].id == "file-sess:1"


# ---------------------------------------------------------------------------
# Multiple sessions in JSONL (file order, session-scoped ordinals)
# ---------------------------------------------------------------------------


def test_multiple_sessions_jsonl(tmp_path: Path) -> None:
    """Interleaved sessions: records in file order, ordinals session-scoped."""
    user_a = {
        "message": {"role": "user", "content": "A1"},
        "session": {"id": "sess-a"},
        "timestamp": "2026-01-01T00:00:00Z",
    }
    user_b = {
        "message": {"role": "user", "content": "B1"},
        "session": {"id": "sess-b"},
        "timestamp": "2026-01-01T00:00:00Z",
    }
    assistant_a = {
        "message": {"role": "assistant", "content": "A2"},
        "session": {"id": "sess-a"},
        "timestamp": "2026-01-01T00:00:01Z",
    }
    p = tmp_path / "multi.jsonl"
    # File order: sess-a → sess-b → sess-a
    p.write_text(
        json.dumps(user_a)
        + "\n"
        + json.dumps(user_b)
        + "\n"
        + json.dumps(assistant_a)
        + "\n",
        encoding="utf-8",
    )
    source = PiSessionSource(p)
    records = asyncio.run(source.records())
    assert len(records) == 3
    # File order preserved, session-scoped ordinals.
    assert records[0].id == "sess-a:1"
    assert records[0].content == "A1"
    assert records[1].id == "sess-b:1"
    assert records[1].content == "B1"
    assert records[2].id == "sess-a:2"
    assert records[2].content == "A2"


# ---------------------------------------------------------------------------
# Empty / edge cases
# ---------------------------------------------------------------------------


def test_empty_jsonl(tmp_path: Path) -> None:
    """An empty JSONL file yields no records."""
    p = tmp_path / "empty.jsonl"
    p.write_text("", encoding="utf-8")
    source = PiSessionSource(p)
    records = asyncio.run(source.records())
    assert records == []


def test_jsonl_only_blanks(tmp_path: Path) -> None:
    """A JSONL file with only blank lines yields no records."""
    p = tmp_path / "blanks.jsonl"
    p.write_text("\n\n\n", encoding="utf-8")
    source = PiSessionSource(p)
    records = asyncio.run(source.records())
    assert records == []


# ---------------------------------------------------------------------------
# Type checks
# ---------------------------------------------------------------------------


def test_returns_verbatim_records(tmp_jsonl: Path) -> None:
    """records() must return list[VerbatimRecord]."""
    source = PiSessionSource(tmp_jsonl)
    records = asyncio.run(source.records())
    assert isinstance(records, list)
    assert all(isinstance(r, VerbatimRecord) for r in records)


def test_provenance_is_provenance_instance(tmp_jsonl: Path) -> None:
    """Each record's provenance must be a Provenance instance."""
    source = PiSessionSource(tmp_jsonl)
    records = asyncio.run(source.records())
    assert all(isinstance(r.provenance, Provenance) for r in records)
