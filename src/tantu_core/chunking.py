"""Chunk verbatim records into token-bounded units for downstream processing.

One chunk equals one exchange (user message + its assistant reply/replies).
Oversized exchanges split at the token cap while keeping messages atomic.
Reconstruction is byte-equal: ``"\\n\\n".join(c.content for c in chunks)``
equals ``"\\n\\n".join(r.content for r in records)`` exactly.

Uses tiktoken for all token counting (``cl100k_base`` default).

Spans & provenance
------------------
Each ``Chunk`` carries a ``spans`` field: a list of 0-based indices into
the *input* records list.  This bridges to the Storer (1.13) which
translates these indices back to record identifiers for provenance
tracing.
"""

from __future__ import annotations

from dataclasses import dataclass

import tiktoken

from tantu_core.types import VerbatimRecord

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_CHUNK_CAP: int = 8192
"""Default token cap per chunk.  Matches common model context sizes.

This value is the settings.yaml ``chunk_cap`` default — the Storer reads
the settings key and clamps it to the active preset's ``window_tokens``
(see :func:`effective_chunk_cap`), so chunks are never embedded with
silent model-side truncation.
"""

# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Chunk:
    """A token-bounded chunk of verbatim record text.

    Attributes:
        content: Verbatim concatenated record text (``\\n\\n``-joined).
            Byte-identical to the source records' content joined with the
            chunk separator.
        spans: 0-based record indices from the input list that form this
            chunk. Ordered, contiguous — bridges to Storer provenance.
        token_count: Tiktoken token count of *content*.
    """

    content: str
    spans: list[int]
    token_count: int


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_CHUNK_SEP = "\n\n"


def _group_exchanges(records: list[VerbatimRecord]) -> list[list[int]]:
    """Split *records* into exchanges (user + following assistant replies).

    An exchange starts at a user record and includes all subsequent
    assistant records until the next user record (or end of input).
    Leading assistant records (before any user) are grouped into their
    own exchange.

    Args:
        records: Verbatim records in chronological order (all must have
            non-None roles).

    Returns:
        List of record-index lists, one per exchange.

    Raises:
        ValueError: If any record has a None role.
    """
    # Validate roles upfront.
    for i, rec in enumerate(records):
        if rec.role is None:
            raise ValueError(
                f"Record at index {i} has no role; "
                "chunking requires records with populated roles"
            )

    if not records:
        return []

    exchanges: list[list[int]] = []
    current: list[int] = []

    for i, rec in enumerate(records):
        if rec.role == "user" and current:
            exchanges.append(current)
            current = []
        current.append(i)

    if current:
        exchanges.append(current)

    return exchanges


def _chunk_content(span: list[int], records: list[VerbatimRecord]) -> str:
    """Join record contents for a record span into chunk text."""
    return _CHUNK_SEP.join(records[i].content for i in span)


def _token_count(text: str, encoder: tiktoken.Encoding) -> int:
    """Return the tiktoken token count of *text*."""
    return len(encoder.encode(text))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def effective_chunk_cap(
    chunk_cap: int,
    window_tokens: int | None = None,
) -> int:
    """Clamp *chunk_cap* to the model's *window_tokens*.

    The chunker works on tiktoken counts while the embedding model has
    its own token window (:attr:`~tantu_core.config.EmbeddingPreset.
    window_tokens`).  A chunk larger than the model window would be
    truncated model-side — silently changing what gets embedded.  This
    clamp prevents that: the effective cap is the smaller of the
    configured ``chunk_cap`` (settings.yaml) and the window.

    Args:
        chunk_cap: Configured per-chunk token cap (settings key
            ``chunk_cap``; default :data:`DEFAULT_CHUNK_CAP`).
        window_tokens: Token window of the active embedding preset
            (``Settings.active.window_tokens``).  ``None`` (no preset in
            the pipeline) leaves the cap unclamped.

    Returns:
        The effective chunk cap: ``min(chunk_cap, window_tokens)`` when a
        window is provided, otherwise *chunk_cap* unchanged.
    """
    if window_tokens is not None and window_tokens < chunk_cap:
        return window_tokens
    return chunk_cap


def chunk_records(
    records: list[VerbatimRecord],
    *,
    cap: int = DEFAULT_CHUNK_CAP,
    encoding: str = "cl100k_base",
) -> list[Chunk]:
    """Group *records* into token-bounded chunks.

    Records are first grouped into exchanges (a user record followed by
    its assistant replies).  Each exchange becomes a single chunk unless
    its token count exceeds *cap*, in which case the exchange is split at
    record boundaries so each sub-chunk fits within the limit.  A single
    record is never split across two chunks, even if it alone exceeds
    the cap (atomic-record invariant — the cap applies to multi-record
    packing only).

    All records must have a non-None role.

    Reconstruction invariant::

        records_text = _CHUNK_SEP.join(r.content for r in records)
        chunks_text  = _CHUNK_SEP.join(c.content for c in chunks)
        assert chunks_text == records_text  # byte-equal

    Args:
        records: Verbatim records in chronological order (all must have
            non-None roles).
        cap: Maximum token count per chunk (via tiktoken).  Callers that
            want the preset-window clamp should pass the value returned
            by :func:`effective_chunk_cap`.
        encoding: Tiktoken encoding name (default ``cl100k_base``).

    Returns:
        List of :class:`Chunk` objects, in order.  Empty list for empty
        input.

    Raises:
        ValueError: If any record has a None role.
    """
    if not records:
        return []

    encoder = tiktoken.get_encoding(encoding)
    exchanges = _group_exchanges(records)
    chunks: list[Chunk] = []

    for exchange in exchanges:
        chunks.extend(_chunk_exchange(exchange, records, cap, encoder))

    return chunks


def _chunk_exchange(
    exchange: list[int],
    records: list[VerbatimRecord],
    cap: int,
    encoder: tiktoken.Encoding,
) -> list[Chunk]:
    """Split a single *exchange* into token-bounded sub-chunks.

    Records are kept atomic — a single record is never split across
    two chunks, even if it alone exceeds the cap.

    When adding a record would exceed *cap*, the current sub-chunk is
    finalized and a new one starts with that record.  Actual token
    counting uses the joined chunk text (including separators) to ensure
    accuracy.

    Args:
        exchange: Record indices belonging to one exchange.
        records: All records (indexed by *exchange*).
        cap: Maximum token count per sub-chunk.
        encoder: Tiktoken encoding for token counting.

    Returns:
        List of :class:`Chunk` objects for this exchange.
    """
    chunks: list[Chunk] = []
    current_span: list[int] = []

    for idx in exchange:
        candidate_span = [*current_span, idx]
        candidate_content = _chunk_content(candidate_span, records)
        candidate_tokens = _token_count(candidate_content, encoder)

        if not current_span or candidate_tokens <= cap:
            current_span = candidate_span
        else:
            # Finalize current sub-chunk.
            content = _chunk_content(current_span, records)
            chunks.append(
                Chunk(
                    content=content,
                    spans=list(current_span),
                    token_count=_token_count(content, encoder),
                )
            )
            current_span = [idx]

    if current_span:
        content = _chunk_content(current_span, records)
        chunks.append(
            Chunk(
                content=content,
                spans=list(current_span),
                token_count=_token_count(content, encoder),
            )
        )

    return chunks
