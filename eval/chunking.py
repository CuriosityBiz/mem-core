"""Chunk transcripts into token-bounded units for eval analysis.

One chunk equals one exchange (user message + its assistant reply/replies).
Oversized exchanges split at the token cap while keeping messages atomic.
Reconstruction is byte-equal: ``"\\n\\n".join(c["content"] for c in chunks)``
equals ``"\\n\\n".join(m["content"] for m in messages)`` exactly.

Uses tiktoken for all token counting (``cl100k_base`` default).
"""

from __future__ import annotations

from typing import TypedDict

import tiktoken

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_CHUNK_CAP: int = 8192
"""Default token cap per chunk.  Matches common model context sizes."""

# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------


class Message(TypedDict):
    """A single transcript message.

    Attributes:
        role: ``"user"`` or ``"assistant"``.
        content: Raw message text.
    """

    role: str
    content: str


class Chunk(TypedDict):
    """A token-bounded chunk of transcript text.

    Attributes:
        content: Verbatim concatenated message text (``\\n\\n``-joined).
        spans: Message indices included in this chunk (ordered, contiguous).
        token_count: Tiktoken token count of *content*.
    """

    content: str
    spans: list[int]
    token_count: int


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_CHUNK_SEP = "\n\n"


def _group_exchanges(messages: list[Message]) -> list[list[int]]:
    """Split *messages* into exchanges (user + following assistant replies).

    An exchange starts at a user message and includes all subsequent
    assistant messages until the next user message (or end of input).
    Leading assistant messages (before any user) are grouped into their
    own exchange.

    Args:
        messages: Transcript messages in chronological order.

    Returns:
        List of message-index lists, one per exchange.
    """
    if not messages:
        return []

    exchanges: list[list[int]] = []
    current: list[int] = []

    for i, msg in enumerate(messages):
        if msg["role"] == "user" and current:
            exchanges.append(current)
            current = []
        current.append(i)

    if current:
        exchanges.append(current)

    return exchanges


def _chunk_content(span: list[int], messages: list[Message]) -> str:
    """Join message contents for a message span into chunk text."""
    return _CHUNK_SEP.join(messages[i]["content"] for i in span)


def _token_count(text: str, encoder: tiktoken.Encoding) -> int:
    """Return the tiktoken token count of *text*."""
    return len(encoder.encode(text))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def chunk_transcript(
    messages: list[Message],
    *,
    cap: int = DEFAULT_CHUNK_CAP,
    encoding: str = "cl100k_base",
) -> list[Chunk]:
    """Group *messages* into token-bounded chunks.

    Messages are first grouped into exchanges (a user message followed by
    its assistant replies).  Each exchange becomes a single chunk unless
    its token count exceeds *cap*, in which case the exchange is split at
    message boundaries so each sub-chunk fits within the limit.  A single
    message is never split across two chunks, even if it alone exceeds
    the cap (atomic-message invariant — the cap applies to multi-message
    packing only).

    Reconstruction invariant::

        messages_text = _CHUNK_SEP.join(m["content"] for m in messages)
        chunks_text   = _CHUNK_SEP.join(c["content"] for c in chunks)
        assert chunks_text == messages_text  # byte-equal

    Args:
        messages: Transcript messages in chronological order.
        cap: Maximum token count per chunk (via tiktoken).
        encoding: Tiktoken encoding name (default ``cl100k_base``).

    Returns:
        List of ``Chunk`` objects, in order.  Empty list for empty input.
    """
    if not messages:
        return []

    encoder = tiktoken.get_encoding(encoding)
    exchanges = _group_exchanges(messages)
    chunks: list[Chunk] = []

    for exchange in exchanges:
        chunks.extend(_chunk_exchange(exchange, messages, cap, encoder))

    return chunks


def _chunk_exchange(
    exchange: list[int],
    messages: list[Message],
    cap: int,
    encoder: tiktoken.Encoding,
) -> list[Chunk]:
    """Split a single *exchange* into token-bounded sub-chunks.

    Messages are kept atomic — a single message is never split across
    two chunks, even if it alone exceeds the cap.

    When adding a message would exceed *cap*, the current sub-chunk is
    finalized and a new one starts with that message.  Actual token
    counting uses the joined chunk text (including separators) to ensure
    accuracy.
    """
    chunks: list[Chunk] = []
    current_span: list[int] = []

    for idx in exchange:
        candidate_span = [*current_span, idx]
        candidate_content = _chunk_content(candidate_span, messages)
        candidate_tokens = _token_count(candidate_content, encoder)

        if not current_span or candidate_tokens <= cap:
            current_span = candidate_span
        else:
            # Finalize current sub-chunk.
            content = _chunk_content(current_span, messages)
            chunks.append(
                Chunk(
                    content=content,
                    spans=list(current_span),
                    token_count=_token_count(content, encoder),
                )
            )
            current_span = [idx]

    if current_span:
        content = _chunk_content(current_span, messages)
        chunks.append(
            Chunk(
                content=content,
                spans=list(current_span),
                token_count=_token_count(content, encoder),
            )
        )

    return chunks
