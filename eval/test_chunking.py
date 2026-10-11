"""Tests for eval.chunking — transcript chunking into token-bounded units."""

from __future__ import annotations

import pytest
import tiktoken
from hypothesis import given, settings
from hypothesis import strategies as st

from eval.chunking import (
    _CHUNK_SEP,
    DEFAULT_CHUNK_CAP,
    Message,
    _group_exchanges,
    chunk_transcript,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_MSG_USER = Message(role="user", content="Hello, how are you?")
_MSG_ASSISTANT = Message(role="assistant", content="I'm doing well, thank you!")
_MSG_USER2 = Message(role="user", content="What is the weather like today?")
_MSG_ASSISTANT2 = Message(role="assistant", content="It's sunny and 72 degrees.")

_SIMPLE_MESSAGES: list[Message] = [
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
    """Generate text that encodes to exactly *n* tokens under cl100k_base."""
    # Single-word tokens: "one", "two", "three", ... each encode to exactly 1
    # token in cl100k_base.  We cycle through a pool to keep text readable.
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
    """Return tiktoken token count of *text*."""
    return len(_ENCODER.encode(text))


# ---------------------------------------------------------------------------
# pytest fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def cap() -> int:
    return 100  # tokens


@pytest.fixture
def oversized_messages() -> list[Message]:
    """Messages where a single exchange exceeds the 100-token cap.

    Each message is ~60 tokens (fits alone), but two together (~122 with sep)
    exceed the cap, so the exchange splits into single-message chunks.
    """
    sixty = _exact_tokens(60)
    return [
        Message(role="user", content=sixty),
        Message(role="assistant", content=sixty),
        Message(role="user", content=sixty),
        Message(role="assistant", content=sixty),
    ]


# ---------------------------------------------------------------------------
# _group_exchanges
# ---------------------------------------------------------------------------


def test_group_exchanges_empty() -> None:
    assert _group_exchanges([]) == []


def test_group_exchanges_single_user() -> None:
    assert _group_exchanges([_MSG_USER]) == [[0]]


def test_group_exchanges_one_exchange() -> None:
    messages: list[Message] = [_MSG_USER, _MSG_ASSISTANT]
    assert _group_exchanges(messages) == [[0, 1]]


def test_group_exchanges_two_exchanges() -> None:
    assert _group_exchanges(_SIMPLE_MESSAGES) == [[0, 1], [2, 3]]


def test_group_exchanges_multiple_assistants() -> None:
    messages: list[Message] = [
        _MSG_USER,
        _MSG_ASSISTANT,
        _MSG_ASSISTANT,
        _MSG_USER2,
        _MSG_ASSISTANT2,
    ]
    assert _group_exchanges(messages) == [[0, 1, 2], [3, 4]]


def test_group_exchanges_leading_assistant() -> None:
    messages: list[Message] = [_MSG_ASSISTANT, _MSG_USER, _MSG_ASSISTANT2]
    assert _group_exchanges(messages) == [[0], [1, 2]]


# ---------------------------------------------------------------------------
# chunk_transcript — happy path
# ---------------------------------------------------------------------------


def test_chunk_transcript_empty() -> None:
    assert chunk_transcript([]) == []


def test_chunk_transcript_single_message() -> None:
    chunks = chunk_transcript([_MSG_USER])
    assert len(chunks) == 1
    assert chunks[0]["content"] == _MSG_USER["content"]
    assert chunks[0]["spans"] == [0]


def test_chunk_transcript_simple_exchange(cap: int) -> None:
    """One exchange under cap → one chunk."""
    chunks = chunk_transcript(_SIMPLE_MESSAGES[:2], cap=cap)
    assert len(chunks) == 1
    assert chunks[0]["spans"] == [0, 1]
    assert chunks[0]["content"] == _CHUNK_SEP.join(
        [m["content"] for m in _SIMPLE_MESSAGES[:2]]
    )


def test_chunk_transcript_two_exchanges(cap: int) -> None:
    """Two exchanges under cap → two chunks."""
    chunks = chunk_transcript(_SIMPLE_MESSAGES, cap=cap)
    assert len(chunks) == 2
    assert chunks[0]["spans"] == [0, 1]
    assert chunks[1]["spans"] == [2, 3]


def test_chunk_transcript_token_count(cap: int) -> None:
    """Each chunk's token_count matches tiktoken of its content."""
    chunks = chunk_transcript(_SIMPLE_MESSAGES, cap=cap)
    for c in chunks:
        assert c["token_count"] == len(_ENCODER.encode(c["content"]))


# ---------------------------------------------------------------------------
# chunk_transcript — oversized exchanges
# ---------------------------------------------------------------------------


def test_chunk_transcript_oversized_split(oversized_messages: list[Message]) -> None:
    """Oversized exchange splits into multiple single-message chunks.

    Each message is ~60 tokens; cap=100.  Two messages (~122 with separator)
    exceed the cap, so the exchange splits at message boundaries.
    """
    cap = 100
    chunks = chunk_transcript(oversized_messages, cap=cap)
    # Exchange 1 (msgs 0,1) → two single-message chunks [0], [1]
    # Exchange 2 (msgs 2,3) → two single-message chunks [2], [3]
    assert len(chunks) == 4
    assert [c["spans"] for c in chunks] == [[0], [1], [2], [3]]
    # Each chunk fits within the cap
    for c in chunks:
        assert c["token_count"] <= cap


def test_chunk_transcript_messages_stay_atomic(
    oversized_messages: list[Message],
) -> None:
    """No message appears in more than one chunk."""
    cap = 100
    chunks = chunk_transcript(oversized_messages, cap=cap)
    all_indices: list[int] = []
    for c in chunks:
        all_indices.extend(c["spans"])
    assert all_indices == sorted(all_indices)  # no duplicates, in order
    assert all_indices == list(range(len(oversized_messages)))


def test_chunk_transcript_oversized_partial_fit() -> None:
    """Three ~10-token messages at cap=25: first two pack, third splits."""
    ten = _exact_tokens(10)
    messages: list[Message] = [
        Message(role="user", content=ten),
        Message(role="assistant", content=ten),
        Message(role="assistant", content=ten),
    ]
    chunks = chunk_transcript(messages, cap=25)
    # [0,1] fits (~22 tokens with sep), [2] alone (~10 tokens)
    assert len(chunks) == 2
    assert chunks[0]["spans"] == [0, 1]
    assert chunks[1]["spans"] == [2]
    assert chunks[0]["token_count"] <= 25
    assert chunks[1]["token_count"] <= 25


# ---------------------------------------------------------------------------
# Reconstruction (byte-equal)
# ---------------------------------------------------------------------------


def test_reconstruction_simple(cap: int) -> None:
    """Joining chunk contents equals joining message contents."""
    chunks = chunk_transcript(_SIMPLE_MESSAGES, cap=cap)
    original_text = _CHUNK_SEP.join(m["content"] for m in _SIMPLE_MESSAGES)
    reconstructed = _CHUNK_SEP.join(c["content"] for c in chunks)
    assert reconstructed == original_text


def test_reconstruction_oversized(oversized_messages: list[Message]) -> None:
    """Reconstruction holds even after splitting oversized exchanges."""
    cap = 100
    chunks = chunk_transcript(oversized_messages, cap=cap)
    original_text = _CHUNK_SEP.join(m["content"] for m in oversized_messages)
    reconstructed = _CHUNK_SEP.join(c["content"] for c in chunks)
    assert reconstructed == original_text


def test_reconstruction_empty() -> None:
    """Empty input reconstructs to empty string."""
    chunks = chunk_transcript([])
    assert _CHUNK_SEP.join(c["content"] for c in chunks) == ""


def test_reconstruction_single_message() -> None:
    """Single message reconstructs to its own content."""
    chunks = chunk_transcript([_MSG_USER])
    assert _CHUNK_SEP.join(c["content"] for c in chunks) == _MSG_USER["content"]


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_determinism_simple() -> None:
    """Same input → identical output (determinism)."""
    results = [chunk_transcript(_SIMPLE_MESSAGES) for _ in range(3)]
    for i in range(1, len(results)):
        assert results[i] == results[0]


def test_determinism_oversized(oversized_messages: list[Message]) -> None:
    """Determinism holds for oversized inputs too."""
    cap = 100
    results = [chunk_transcript(oversized_messages, cap=cap) for _ in range(3)]
    for i in range(1, len(results)):
        assert results[i] == results[0]


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_chunk_transcript_empty_content() -> None:
    """Messages with empty content are valid."""
    messages: list[Message] = [
        Message(role="user", content=""),
        Message(role="assistant", content=""),
    ]
    chunks = chunk_transcript(messages)
    assert len(chunks) == 1
    assert chunks[0]["content"] == "\n\n"  # empty + sep + empty


def test_chunk_transcript_cap_one() -> None:
    """Tiny cap forces maximum splitting."""
    cap = 1
    chunks = chunk_transcript(_SIMPLE_MESSAGES, cap=cap)
    # Every message should be its own chunk (they can't share)
    assert len(chunks) == len(_SIMPLE_MESSAGES)
    for i, c in enumerate(chunks):
        assert c["spans"] == [i]


def test_chunk_transcript_default_cap() -> None:
    """Default cap is 8192."""
    assert DEFAULT_CHUNK_CAP == 8192


def test_chunk_transcript_different_encoding() -> None:
    """Custom encoding param is accepted."""
    chunks = chunk_transcript(_SIMPLE_MESSAGES, encoding="cl100k_base")
    assert len(chunks) > 0


# ---------------------------------------------------------------------------
# Hypothesis property tests
# ---------------------------------------------------------------------------


def _random_text(max_tokens: int) -> str:
    """Generate random text with roughly *max_tokens* tokens."""
    if max_tokens <= 0:
        return ""
    chars = "abcdefghij "
    return "".join(chars[i % len(chars)] for i in range(max_tokens * 4))


_message_strategy = st.builds(
    Message,
    role=st.sampled_from(["user", "assistant"]),
    content=st.text(min_size=0, max_size=200),
)

_messages_strategy = st.lists(_message_strategy, min_size=0, max_size=20)


@given(msgs=_messages_strategy)
@settings(max_examples=100)
def test_property_reconstruction(msgs: list[Message]) -> None:
    """Concatenating chunk contents always byte-equals original messages."""
    chunks = chunk_transcript(msgs)
    original = _CHUNK_SEP.join(m["content"] for m in msgs)
    reconstructed = _CHUNK_SEP.join(c["content"] for c in chunks)
    assert reconstructed == original


@given(msgs=_messages_strategy)
@settings(max_examples=100)
def test_property_spans_cover_all_messages(msgs: list[Message]) -> None:
    """Chunk spans, when concatenated, cover every message exactly once."""
    chunks = chunk_transcript(msgs)
    all_indices: list[int] = []
    for c in chunks:
        all_indices.extend(c["spans"])
    assert all_indices == sorted(all_indices)  # no duplicates, in order
    assert all_indices == list(range(len(msgs)))


@given(msgs=_messages_strategy)
@settings(max_examples=100)
def test_property_multi_message_chunks_at_or_below_cap(
    msgs: list[Message],
) -> None:
    """Multi-message chunks never exceed the token cap.

    Single-message chunks may exceed the cap — a message is never split
    across chunks (atomic-message invariant, open-questions.md §1).
    """
    cap = 4096
    chunks = chunk_transcript(msgs, cap=cap)
    for c in chunks:
        if len(c["spans"]) > 1:
            assert c["token_count"] <= cap


@given(msgs=_messages_strategy)
@settings(max_examples=100)
def test_property_determinism(msgs: list[Message]) -> None:
    """Same input always produces identical output."""
    cap = 200
    chunks_a = chunk_transcript(msgs, cap=cap)
    chunks_b = chunk_transcript(msgs, cap=cap)
    assert chunks_a == chunks_b


@given(msgs=_messages_strategy)
@settings(max_examples=100)
def test_property_token_count_matches_content(
    msgs: list[Message],
) -> None:
    """Each chunk's token_count matches tiktoken encoding of its content."""
    encoder = tiktoken.get_encoding("cl100k_base")
    chunks = chunk_transcript(msgs)
    for c in chunks:
        expected = len(encoder.encode(c["content"]))
        assert c["token_count"] == expected


@given(msgs=_messages_strategy)
@settings(max_examples=100)
def test_property_spans_contiguous(msgs: list[Message]) -> None:
    """Each chunk's spans form a contiguous range of indices."""
    chunks = chunk_transcript(msgs)
    for c in chunks:
        spans = c["spans"]
        if len(spans) > 1:
            assert spans == list(range(spans[0], spans[-1] + 1))


@given(msgs=_messages_strategy)
@settings(max_examples=100)
def test_property_single_message_chunks_can_exceed_cap(
    msgs: list[Message],
) -> None:
    """Single-message chunks may exceed the cap (atomic-message invariant).

    Verifies that the implementation keeps messages whole even when a single
    message's token count is greater than the cap.
    """
    cap = 5
    # Filter to cases where at least one message exceeds the cap.
    if all(_tokenize(m["content"]) <= cap for m in msgs):
        return
    chunks = chunk_transcript(msgs, cap=cap)
    for c in chunks:
        if len(c["spans"]) == 1:
            # Single-message chunks can exceed the cap — that's by design.
            pass  # no assertion; we're checking no exception is raised
        else:
            # Multi-message chunks must still respect the cap.
            assert c["token_count"] <= cap
