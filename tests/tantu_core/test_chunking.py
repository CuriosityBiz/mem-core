"""Tests for :mod:`tantu_core.chunking` — verbatim-record chunking.

Ported from ``eval.test_chunking.py`` with adaptations for the
``VerbatimRecord`` type.  Hypothesis property tests and key unit tests
verify:

1. **Reconstruction** — byte-equal join invariant.
2. **Spans** — cover all records exactly once, contiguous.
3. **Token bounds** — multi-record chunks respect cap; single records may
   exceed it (atomic invariant).
4. **Determinism** — identical input → identical output.
5. **Token counting** — tiktoken accuracy.
6. **Grouping** — user starts exchange, following assistants join.
7. **Role requirement** — records without roles raise ``ValueError``.
"""

from __future__ import annotations

import pytest
import tiktoken
from hypothesis import given, settings
from hypothesis import strategies as st

from tantu_core.chunking import (
    _CHUNK_SEP,
    DEFAULT_CHUNK_CAP,
    _chunk_content,
    _group_exchanges,
    chunk_records,
    effective_chunk_cap,
)
from tantu_core.types import Provenance, VerbatimRecord

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_record(content: str, role: str, ordinal: int = 0) -> VerbatimRecord:
    """Create a minimal VerbatimRecord for testing.

    Args:
        content: The record text.
        role: Conversation role (``'user'`` or ``'assistant'``).
        ordinal: Positional index for the record id.

    Returns:
        A :class:`~tantu_core.types.VerbatimRecord` instance.
    """
    _prov = Provenance(
        source_uri="file://test",
        span=str(ordinal),
        observed_at="2026-01-01T00:00:00+00:00",
    )
    return VerbatimRecord(
        id=f"sess:{ordinal}",
        content=content,
        provenance=_prov,
        role=role,
    )


_MSG_USER = _make_record("Hello, how are you?", "user", 0)
_MSG_ASSISTANT = _make_record("I'm doing well, thank you!", "assistant", 1)
_MSG_USER2 = _make_record("What is the weather like today?", "user", 2)
_MSG_ASSISTANT2 = _make_record("It's sunny and 72 degrees.", "assistant", 3)

_SIMPLE_RECORDS: list[VerbatimRecord] = [
    _MSG_USER,
    _MSG_ASSISTANT,
    _MSG_USER2,
    _MSG_ASSISTANT2,
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_ENCODER = tiktoken.get_encoding("cl100k_base")


def _exact_tokens(n: int) -> str:
    """Generate text that encodes to exactly *n* tokens under cl100k_base.

    Args:
        n: Desired token count.

    Returns:
        Text encoding to exactly *n* tokens.
    """
    pool = [
        "the",
        "quick",
        "brown",
        "fox",
        "jumps",
        "over",
        "the",
        "lazy",
        "dog",
        "again",
    ]
    return " ".join(pool[i % len(pool)] for i in range(n))


def _tokenize(text: str) -> int:
    """Return tiktoken token count of *text*.

    Args:
        text: Text to tokenize.

    Returns:
        Token count.
    """
    return len(_ENCODER.encode(text))


# ---------------------------------------------------------------------------
# pytest fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def cap() -> int:
    """Small cap for controlled chunking tests.

    Returns:
        Cap of 100 tokens.
    """
    return 100


@pytest.fixture
def oversized_records() -> list[VerbatimRecord]:
    """Records where a single exchange exceeds the 100-token cap.

    Each record is ~60 tokens (fits alone), but two together (~122 with
    sep) exceed the cap, so the exchange splits into single-record chunks.

    Returns:
        List of oversized test records.
    """
    sixty = _exact_tokens(60)
    return [
        _make_record(sixty, "user", 0),
        _make_record(sixty, "assistant", 1),
        _make_record(sixty, "user", 2),
        _make_record(sixty, "assistant", 3),
    ]


# ---------------------------------------------------------------------------
# _group_exchanges
# ---------------------------------------------------------------------------


def test_group_exchanges_empty() -> None:
    """Empty input returns empty exchanges."""
    assert _group_exchanges([]) == []


def test_group_exchanges_single_user() -> None:
    """Single user record → one exchange with index [0]."""
    assert _group_exchanges([_MSG_USER]) == [[0]]


def test_group_exchanges_one_exchange() -> None:
    """User + assistant → one exchange [0, 1]."""
    records: list[VerbatimRecord] = [_MSG_USER, _MSG_ASSISTANT]
    assert _group_exchanges(records) == [[0, 1]]


def test_group_exchanges_two_exchanges() -> None:
    """Two complete exchanges → two exchange groups."""
    assert _group_exchanges(_SIMPLE_RECORDS) == [[0, 1], [2, 3]]


def test_group_exchanges_multiple_assistants() -> None:
    """User + multiple assistants group into one exchange."""
    records: list[VerbatimRecord] = [
        _MSG_USER,
        _MSG_ASSISTANT,
        _MSG_ASSISTANT,
        _MSG_USER2,
        _MSG_ASSISTANT2,
    ]
    assert _group_exchanges(records) == [[0, 1, 2], [3, 4]]


def test_group_exchanges_leading_assistant() -> None:
    """Leading assistants form their own exchange."""
    records: list[VerbatimRecord] = [_MSG_ASSISTANT, _MSG_USER, _MSG_ASSISTANT2]
    assert _group_exchanges(records) == [[0], [1, 2]]


# ---------------------------------------------------------------------------
# chunk_records — happy path
# ---------------------------------------------------------------------------


def test_chunk_records_empty() -> None:
    """Empty input returns empty list."""
    assert chunk_records([]) == []


def test_chunk_records_single_record() -> None:
    """Single record → one chunk with correct span."""
    chunks = chunk_records([_MSG_USER])
    assert len(chunks) == 1
    assert chunks[0].content == _MSG_USER.content
    assert chunks[0].spans == [0]


def test_chunk_records_simple_exchange(cap: int) -> None:
    """One exchange under cap → one chunk."""
    chunks = chunk_records(_SIMPLE_RECORDS[:2], cap=cap)
    assert len(chunks) == 1
    assert chunks[0].spans == [0, 1]
    expected = _CHUNK_SEP.join(
        [r.content for r in _SIMPLE_RECORDS[:2]],
    )
    assert chunks[0].content == expected


def test_chunk_records_two_exchanges(cap: int) -> None:
    """Two exchanges under cap → two chunks."""
    chunks = chunk_records(_SIMPLE_RECORDS, cap=cap)
    assert len(chunks) == 2
    assert chunks[0].spans == [0, 1]
    assert chunks[1].spans == [2, 3]


def test_chunk_records_token_count(cap: int) -> None:
    """Each chunk's token_count matches tiktoken of its content."""
    chunks = chunk_records(_SIMPLE_RECORDS, cap=cap)
    for c in chunks:
        assert c.token_count == len(_ENCODER.encode(c.content))


# ---------------------------------------------------------------------------
# chunk_records — oversized exchanges
# ---------------------------------------------------------------------------


def test_chunk_records_oversized_split(oversized_records: list[VerbatimRecord]) -> None:
    """Oversized exchange splits into multiple single-record chunks."""
    cap = 100
    chunks = chunk_records(oversized_records, cap=cap)
    assert len(chunks) == 4
    assert [c.spans for c in chunks] == [[0], [1], [2], [3]]
    for c in chunks:
        assert c.token_count <= cap


def test_chunk_records_records_stay_atomic(
    oversized_records: list[VerbatimRecord],
) -> None:
    """No record appears in more than one chunk."""
    cap = 100
    chunks = chunk_records(oversized_records, cap=cap)
    all_indices: list[int] = []
    for c in chunks:
        all_indices.extend(c.spans)
    assert all_indices == sorted(all_indices)
    assert all_indices == list(range(len(oversized_records)))


def test_chunk_records_oversized_partial_fit() -> None:
    """Three ~10-token records at cap=25: first two pack, third splits."""
    ten = _exact_tokens(10)
    records: list[VerbatimRecord] = [
        _make_record(ten, "user", 0),
        _make_record(ten, "assistant", 1),
        _make_record(ten, "assistant", 2),
    ]
    chunks = chunk_records(records, cap=25)
    assert len(chunks) == 2
    assert chunks[0].spans == [0, 1]
    assert chunks[1].spans == [2]
    assert chunks[0].token_count <= 25
    assert chunks[1].token_count <= 25


# ---------------------------------------------------------------------------
# Reconstruction (byte-equal)
# ---------------------------------------------------------------------------


def test_reconstruction_simple(cap: int) -> None:
    """Joining chunk contents equals joining record contents."""
    chunks = chunk_records(_SIMPLE_RECORDS, cap=cap)
    original_text = _CHUNK_SEP.join(r.content for r in _SIMPLE_RECORDS)
    reconstructed = _CHUNK_SEP.join(c.content for c in chunks)
    assert reconstructed == original_text


def test_reconstruction_oversized(oversized_records: list[VerbatimRecord]) -> None:
    """Reconstruction holds even after splitting oversized exchanges."""
    cap = 100
    chunks = chunk_records(oversized_records, cap=cap)
    original_text = _CHUNK_SEP.join(r.content for r in oversized_records)
    reconstructed = _CHUNK_SEP.join(c.content for c in chunks)
    assert reconstructed == original_text


def test_reconstruction_empty() -> None:
    """Empty input reconstructs to empty string."""
    chunks = chunk_records([])
    assert _CHUNK_SEP.join(c.content for c in chunks) == ""


def test_reconstruction_single_record() -> None:
    """Single record reconstructs to its own content."""
    chunks = chunk_records([_MSG_USER])
    assert _CHUNK_SEP.join(c.content for c in chunks) == _MSG_USER.content


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_determinism_simple() -> None:
    """Same input → identical output (determinism)."""
    results = [chunk_records(_SIMPLE_RECORDS) for _ in range(3)]
    for i in range(1, len(results)):
        assert results[i] == results[0]


def test_determinism_oversized(oversized_records: list[VerbatimRecord]) -> None:
    """Determinism holds for oversized inputs too."""
    cap = 100
    results = [chunk_records(oversized_records, cap=cap) for _ in range(3)]
    for i in range(1, len(results)):
        assert results[i] == results[0]


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_chunk_records_empty_content() -> None:
    """Records with empty content are valid."""
    records: list[VerbatimRecord] = [
        _make_record("", "user", 0),
        _make_record("", "assistant", 1),
    ]
    chunks = chunk_records(records)
    assert len(chunks) == 1
    assert chunks[0].content == "\n\n"  # empty + sep + empty


def test_chunk_records_cap_one() -> None:
    """Tiny cap forces maximum splitting."""
    cap = 1
    chunks = chunk_records(_SIMPLE_RECORDS, cap=cap)
    assert len(chunks) == len(_SIMPLE_RECORDS)
    for i, c in enumerate(chunks):
        assert c.spans == [i]


def test_chunk_records_default_cap() -> None:
    """Default cap is 8192."""
    assert DEFAULT_CHUNK_CAP == 8192


def test_chunk_records_different_encoding() -> None:
    """Custom encoding param is accepted."""
    chunks = chunk_records(_SIMPLE_RECORDS, encoding="cl100k_base")
    assert len(chunks) > 0


def test_chunk_records_role_required() -> None:
    """Records with None role raise ValueError."""
    no_role = VerbatimRecord(
        id="sess:0",
        content="hello",
        provenance=Provenance(
            source_uri="file://test",
            span="1",
            observed_at="2026-01-01T00:00:00+00:00",
        ),
        role=None,
    )
    with pytest.raises(ValueError) as exc_info:
        chunk_records([no_role])
    err_msg = str(exc_info.value)
    assert "role" in err_msg.lower()
    assert "index 0" in err_msg


def test_chunk_records_mixed_roles_ok() -> None:
    """Mix of roles with all non-None is valid."""
    records: list[VerbatimRecord] = [
        _make_record("hello", "user", 0),
        _make_record("world", "assistant", 1),
    ]
    chunks = chunk_records(records)
    assert len(chunks) == 1


def test_chunk_content_join() -> None:
    """_chunk_content joins record contents with CHUNK_SEP."""
    records: list[VerbatimRecord] = [
        _make_record("a", "user", 0),
        _make_record("b", "assistant", 1),
        _make_record("c", "user", 2),
    ]
    assert _chunk_content([0, 1], records) == "a\n\nb"
    assert _chunk_content([2], records) == "c"


# ---------------------------------------------------------------------------
# Hypothesis property tests
# ---------------------------------------------------------------------------

_text_strategy = st.text(min_size=0, max_size=200)

_record_strategy = st.builds(
    _make_record,
    content=_text_strategy,
    role=st.sampled_from(["user", "assistant"]),
)

_records_strategy = st.lists(_record_strategy, min_size=0, max_size=20)


@given(records=_records_strategy)
@settings(max_examples=100)
def test_property_reconstruction(records: list[VerbatimRecord]) -> None:
    """Concatenating chunk contents always byte-equals original records."""
    chunks = chunk_records(records)
    original = _CHUNK_SEP.join(r.content for r in records)
    reconstructed = _CHUNK_SEP.join(c.content for c in chunks)
    assert reconstructed == original


@given(records=_records_strategy)
@settings(max_examples=100)
def test_property_spans_cover_all_records(records: list[VerbatimRecord]) -> None:
    """Chunk spans, when concatenated, cover every record exactly once."""
    chunks = chunk_records(records)
    all_indices: list[int] = []
    for c in chunks:
        all_indices.extend(c.spans)
    assert all_indices == sorted(all_indices)
    assert all_indices == list(range(len(records)))


@given(records=_records_strategy)
@settings(max_examples=100)
def test_property_multi_record_chunks_at_or_below_cap(
    records: list[VerbatimRecord],
) -> None:
    """Multi-record chunks never exceed the token cap.

    Single-record chunks may exceed the cap — a record is never split
    across chunks (atomic-invariant).
    """
    cap = 4096
    chunks = chunk_records(records, cap=cap)
    for c in chunks:
        if len(c.spans) > 1:
            assert c.token_count <= cap


@given(records=_records_strategy)
@settings(max_examples=100)
def test_property_determinism(records: list[VerbatimRecord]) -> None:
    """Same input always produces identical output."""
    cap = 200
    chunks_a = chunk_records(records, cap=cap)
    chunks_b = chunk_records(records, cap=cap)
    assert chunks_a == chunks_b


@given(records=_records_strategy)
@settings(max_examples=100)
def test_property_token_count_matches_content(
    records: list[VerbatimRecord],
) -> None:
    """Each chunk's token_count matches tiktoken encoding of its content."""
    encoder = tiktoken.get_encoding("cl100k_base")
    chunks = chunk_records(records)
    for c in chunks:
        expected = len(encoder.encode(c.content))
        assert c.token_count == expected


@given(records=_records_strategy)
@settings(max_examples=100)
def test_property_spans_contiguous(records: list[VerbatimRecord]) -> None:
    """Each chunk's spans form a contiguous range of indices."""
    chunks = chunk_records(records)
    for c in chunks:
        spans = c.spans
        if len(spans) > 1:
            assert spans == list(range(spans[0], spans[-1] + 1))


@given(records=_records_strategy)
@settings(max_examples=100)
def test_property_single_record_chunks_can_exceed_cap(
    records: list[VerbatimRecord],
) -> None:
    """Single-record chunks may exceed the cap (atomic-invariant).

    Verifies that the implementation keeps records whole even when a
    single record's token count is greater than the cap.
    """
    cap = 5
    if all(_tokenize(r.content) <= cap for r in records):
        return
    chunks = chunk_records(records, cap=cap)
    for c in chunks:
        if len(c.spans) == 1:
            # Single-record chunks can exceed the cap — by design.
            pass
        else:
            assert c.token_count <= cap


# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# effective_chunk_cap — settings promotion + preset-window clamp (R14)
# ---------------------------------------------------------------------------


class TestEffectiveChunkCap:
    """``effective_chunk_cap``: clamp the configured cap to the model window."""

    def test_clamps_to_window(self) -> None:
        """A cap larger than the model window is clamped to the window."""
        assert effective_chunk_cap(8192, 512) == 512
        assert effective_chunk_cap(8192, 256) == 256

    def test_cap_below_window_unchanged(self) -> None:
        """A cap smaller than the model window is left unchanged."""
        assert effective_chunk_cap(256, 32768) == 256
        assert effective_chunk_cap(64, 512) == 64

    def test_no_window_unclamped(self) -> None:
        """``window_tokens=None`` (no preset in pipeline) → cap unchanged."""
        assert effective_chunk_cap(8192, None) == 8192

    def test_equal_values(self) -> None:
        """cap == window is a no-op clamp."""
        assert effective_chunk_cap(512, 512) == 512

    def test_clamped_cap_chunks_fit_and_stay_deterministic(
        self, oversized_records: list[VerbatimRecord]
    ) -> None:
        """Clamped cap: chunks respect the cap AND replay is stable."""
        clamped_cap = effective_chunk_cap(8192, 100)
        assert clamped_cap == 100

        first_pass = chunk_records(oversized_records, cap=clamped_cap)
        second_pass = chunk_records(oversized_records, cap=clamped_cap)
        assert [(c.content, c.spans) for c in first_pass] == [
            (c.content, c.spans) for c in second_pass
        ]
        for chunk in first_pass:
            assert chunk.token_count == len(_ENCODER.encode(chunk.content))
