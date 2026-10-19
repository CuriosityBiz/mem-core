"""Semantic chunking variant for the segment-0.17 chunking A/B.

Alternates with :mod:`eval.chunking` (turn-based: one chunk = one
exchange) on the same QA set with the same embedding model to confirm or
overturn the transcript-default decision in ``docs/open-questions.md``
§1.  Only boundaries change: the ``Chunk`` shape, tiktoken sizing, the
8192 default cap, the ``"\\n\\n"``-join byte-equal reconstruction, the
message-index spans, and the atomic-message invariant are all inherited
from the turn-based contract verbatim.

Boundary heuristic (deterministic, structural, no LLM and no embedding
in the split path — invariant 1):

1. A single message is never split across two chunks, even if it alone
   exceeds the cap (atomic-message invariant).
2. Hard break: adding a message would push the joined chunk text over
   the cap → the current chunk is closed first.
3. Preferred semantic break: once a chunk has reached the soft target
   (``cap // 2`` tokens, :data:`SOFT_TARGET_FRACTION`), it is closed
   before the next *user* message — an exchange start is the transcript
   analog of a new topic/heading, so chunks preferentially end at topic
   restarts instead of mid-conversation.

The module also ships the A/B dataset builder (:func:`main`,
:data:`build_semantic_dataset`): it re-derives the turn-based chunking
of the four QA sessions, emits a semantic corpus
(``eval/data/corpus_semantic.json``, records ``{id, content, spans}``)
plus a remapped QA file (``eval/data/qa_pairs_semantic.json``) whose
``source_chunk_ids`` map each turn-chunk id to the semantic chunks that
overlap its message spans.  The existing ``eval/run_eval.py`` ingests
both corpora unchanged (extra ``spans`` keys are ignored there).

Embedding-model note: the splitter itself never calls a model.  The
A/B run embeds all variants with ``DEFAULT_MODEL``
(``mxbai-embed-large-v1``, pinned in segment 0.16) inside the harness,
exactly as recorded in ``eval/RESULTS.md``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import TypedDict

import tiktoken

from eval.chunking import (
    DEFAULT_CHUNK_CAP,
    Chunk,
    Message,
    _chunk_content,
    _token_count,
    chunk_transcript,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SOFT_TARGET_FRACTION: float = 0.5
"""Soft target as a fraction of the cap.

A chunk closes early (at the next user message) once it reaches
``cap * SOFT_TARGET_FRACTION`` tokens; the hard cap still bounds every
multi-message chunk.  Starting guess — calibrated against the 0.16
turn-based chunk sizes, revisit when the A/B results land.
"""

_SEMANTIC_ID_SUFFIX = "s"
_TURN_ID_PATTERN = re.compile(r"^(.+)-c(\d+)$")
_TURN_ID_PAD = 3
_TURN_CORPUS = "corpus.json"
_TURN_QA = "qa_pairs.json"
_SEMANTIC_CORPUS = "corpus_semantic.json"
_SEMANTIC_QA = "qa_pairs_semantic.json"
_TRANSCRIPTS_DIR = "transcripts"

DEFAULT_SESSION_IDS: dict[str, str] = {
    # Session ↔ label map from eval/data/BUILD_REPORT.md (A/B scope, §Corpus).
    # The turn-corpus ids use readable prefixes; transcript files use the
    # session ids, so the builder needs this bridge to re-derive chunks.
    # Extended 2026-10-18 when the corpus grew from 4 to 14 sessions
    # (the 68-pair expansion; see RESULTS.md keep/cut chain section).
    "TROVE": "01a09a9e",
    "PORTFOLIO1": "019f7b25",
    "CAPYBARA": "01a014a0",
    "PORTFOLIO2": "019fb315",
    "PF3": "019f9eb0",
    "PF4": "019f84b6",
    "PF5": "019f85cc",
    "PF6": "019f8a0b",
    "PF7": "019f81d6",
    "TANTU1": "01a12661",
    "TANTU2": "01a128c6",
    "TROVE2": "01a0bfe7",
    "TROVE3": "01a0deb6",
    "HOME1": "01a13cba",
}


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------


class SessionReport(TypedDict):
    """Per-session chunk counts for the A/B dataset build."""

    prefix: str
    n_turn_chunks: int
    n_semantic_chunks: int


class SemanticDatasetReport(TypedDict):
    """Summary of the A/B dataset builder run."""

    sessions: list[SessionReport]
    n_semantic_chunks: int
    corpus_path: str
    qa_path: str
    n_remapped_pairs: int


# ---------------------------------------------------------------------------
# Public API — semantic splitter
# ---------------------------------------------------------------------------


def chunk_transcript_semantic(
    messages: list[Message],
    *,
    cap: int = DEFAULT_CHUNK_CAP,
    encoding: str = "cl100k_base",
) -> list[Chunk]:
    """Chunk *messages* with semantic (topic-boundary-preerring) splits.

    Greedy token-bounded packing across exchanges, with a preferred
    break before each user message (exchange start = topical turn
    boundary) once the running chunk reaches the soft target
    (``cap * SOFT_TARGET_FRACTION``).  Messages are atomic; any single
    oversized message stays whole in a chunk of its own.  Messages are
    never split mid-content.

    Reconstruction invariant (identical to the turn-based splitter)::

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
    soft_target = int(cap * SOFT_TARGET_FRACTION)
    chunks: list[Chunk] = []
    current_span: list[int] = []

    for idx, message in enumerate(messages):
        current_tokens = (
            _token_count(_chunk_content(current_span, messages), encoder)
            if current_span
            else 0
        )

        # Preferred semantic break: chunk is at the soft target and the
        # next message starts a new exchange (user = topic restart).
        if current_span and current_tokens >= soft_target and message["role"] == "user":
            content = _chunk_content(current_span, messages)
            chunks.append(
                Chunk(
                    content=content,
                    spans=list(current_span),
                    token_count=_token_count(content, encoder),
                )
            )
            current_span = []

        # Hard cap check: adding this message would overflow the chunk.
        candidate_span = [*current_span, idx]
        candidate_tokens = _token_count(
            _chunk_content(candidate_span, messages), encoder
        )
        if current_span and candidate_tokens > cap:
            content = _chunk_content(current_span, messages)
            chunks.append(
                Chunk(
                    content=content,
                    spans=list(current_span),
                    token_count=_token_count(content, encoder),
                )
            )
            current_span = [idx]
        else:
            current_span.append(idx)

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


# ---------------------------------------------------------------------------
# A/B dataset builder
# ---------------------------------------------------------------------------


def _load_transcript_messages(path: Path) -> list[Message]:
    """Load *path* (normalized transcript JSON) as a message list."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return [Message(role=m["role"], content=m["content"]) for m in data["messages"]]


def _turn_ids_by_prefix(records: list[dict[str, str]]) -> dict[str, list[str]]:
    """Group turn-corpus ids by session prefix (``<prefix>-c<NNN>``)."""
    grouped: dict[str, list[str]] = {}
    for record in records:
        match = _TURN_ID_PATTERN.match(record["id"])
        if match is None:
            raise ValueError(
                f"turn corpus id {record['id']!r} is not `<prefix>-c<NNN>`"
            )
        grouped.setdefault(match.group(1), []).append(record["id"])
    return grouped


def _semantic_id(prefix: str, index: int) -> str:
    """Build a semantic corpus id for *prefix* at chunk *index*."""
    return f"{prefix}-{_SEMANTIC_ID_SUFFIX}{index:0{_TURN_ID_PAD}d}"


def _overlapping_semantic_index(
    turn_spans: list[int],
    semantic_chunks: list[Chunk],
) -> list[int]:
    """Return indices of semantic chunks overlapping *turn_spans*.

    Overlap = the semantic chunk's span set intersects the turn chunk's
    message indices.  The remap never re-decides anchors from question
    text — it is purely span containment.
    """
    turn_set = set(turn_spans)
    return [
        i for i, chunk in enumerate(semantic_chunks) if turn_set & set(chunk["spans"])
    ]


def build_semantic_dataset(
    data_dir: Path = Path("eval") / "data",
    *,
    cap: int = DEFAULT_CHUNK_CAP,
    encoding: str = "cl100k_base",
    session_ids: dict[str, str] | None = None,
) -> SemanticDatasetReport:
    """Build the semantic corpus and remapped QA dataset for the A/B.

    For each session listed in the turn-based ``corpus.json``:

    1. Loads its normalized transcript (``transcripts/session_<prefix>…``).
    2. Re-derives the turn-based chunking with ``chunk_transcript`` and
       asserts it matches the recorded turn corpus (same session, same
       chunk sequence).
    3. Runs the semantic splitter over the same messages and emits
       records ``{id: "<prefix>-s<NNN>", content, spans}``.
    4. Remaps every QA ``source_chunk_ids`` entry mechanically:
       turn id → its message spans → semantic chunks overlapping those
       spans (see :func:`_overlapping_semantic_index`).  Anchor
       decisions are NOT re-derived from question text.

    Writes ``corpus_semantic.json`` and ``qa_pairs_semantic.json`` into
    *data_dir* and returns a build summary.

    Args:
        data_dir: Dataset directory (corpus.json, qa_pairs.json, transcripts/).
        cap: Token cap per chunk, shared by both splitters.
        encoding: Tiktoken encoding name, shared by both splitters.
        session_ids: Corpus prefix → transcript session-id bridge; defaults
            to :data:`DEFAULT_SESSION_IDS` (the real A/B scope).
    """
    if session_ids is None:
        session_ids = DEFAULT_SESSION_IDS

    turn_records: list[dict[str, str]] = json.loads(
        (data_dir / _TURN_CORPUS).read_text(encoding="utf-8")
    )
    qa_raw: list[dict[str, object]] = json.loads(
        (data_dir / _TURN_QA).read_text(encoding="utf-8")
    )

    turn_ids = _turn_ids_by_prefix(turn_records)
    semantic_records: list[dict[str, object]] = []
    sessions: list[SessionReport] = []
    # prefix → (turn_chunks, remap: turn chunk index → semantic ids)
    remap_tables: dict[str, tuple[list[Chunk], dict[str, list[str]]]] = {}

    for prefix, ids in sorted(turn_ids.items()):
        session_file_id = session_ids.get(prefix)
        if session_file_id is None:
            raise ValueError(
                f"session prefix {prefix!r} has no entry in the session-id map; "
                "extend DEFAULT_SESSION_IDS or pass session_ids"
            )
        matches = sorted(
            (data_dir / _TRANSCRIPTS_DIR).glob(f"session_{session_file_id}-*.json")
        )
        if len(matches) != 1:
            raise ValueError(
                f"expected exactly one transcript for session {prefix!r}, "
                f"found {len(matches)}"
            )
        messages = _load_transcript_messages(matches[0])

        # Re-derive the turn-based chunking (segment 0.3 contract).
        turn_chunks = chunk_transcript(messages, cap=cap, encoding=encoding)
        semantic_chunks = chunk_transcript_semantic(
            messages, cap=cap, encoding=encoding
        )

        if len(turn_chunks) != len(ids):
            raise ValueError(
                f"session {prefix}: transcript re-derivation produced "
                f"{len(turn_chunks)} turn chunks but corpus.json lists "
                f"{len(ids)}"
            )

        for expected_id, index in zip(ids, range(len(turn_chunks))):
            if expected_id != f"{prefix}-c{index:0{_TURN_ID_PAD}d}":
                raise ValueError(
                    f"turn id {expected_id!r} out of order for session {prefix!r}"
                )

        for i, chunk in enumerate(semantic_chunks):
            semantic_records.append(
                {
                    "id": _semantic_id(prefix, i),
                    "content": chunk["content"],
                    "spans": chunk["spans"],
                }
            )

        remap: dict[str, list[str]] = {}
        for j, turn_chunk in enumerate(turn_chunks):
            overlap = _overlapping_semantic_index(turn_chunk["spans"], semantic_chunks)
            if not overlap:  # pragma: no cover — spans always partition
                raise ValueError(
                    f"session {prefix} turn chunk {j} maps to no semantic chunk"
                )
            remap[f"{prefix}-c{j:0{_TURN_ID_PAD}d}"] = [
                _semantic_id(prefix, k) for k in overlap
            ]

        remap_tables[prefix] = (turn_chunks, remap)
        sessions.append(
            SessionReport(
                prefix=prefix,
                n_turn_chunks=len(turn_chunks),
                n_semantic_chunks=len(semantic_chunks),
            )
        )

    remapped_qa: list[dict[str, object]] = []
    for pair in qa_raw:
        source_ids = pair["source_chunk_ids"]
        if not isinstance(source_ids, list):  # pragma: no cover — validator guards
            raise ValueError("QA source_chunk_ids must be a list")
        new_ids: list[str] = []
        for old_id in source_ids:
            match = _TURN_ID_PATTERN.match(str(old_id))
            table = remap_tables.get(str(match.group(1))) if match else None
            if table is None or str(old_id) not in table[1]:
                raise ValueError(f"QA source id {old_id!r} not in turn remap table")
            for semantic_id in table[1][str(old_id)]:
                if semantic_id not in new_ids:
                    new_ids.append(semantic_id)
        remapped = dict(pair)
        remapped["source_chunk_ids"] = new_ids
        remapped_qa.append(remapped)

    corpus_path = data_dir / _SEMANTIC_CORPUS
    qa_path = data_dir / _SEMANTIC_QA
    corpus_path.write_text(
        json.dumps(semantic_records, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    qa_path.write_text(
        json.dumps(remapped_qa, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    return SemanticDatasetReport(
        sessions=sessions,
        n_semantic_chunks=len(semantic_records),
        corpus_path=str(corpus_path),
        qa_path=str(qa_path),
        n_remapped_pairs=len(remapped_qa),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the A/B dataset builder."""
    parser = argparse.ArgumentParser(
        description=(
            "Build the semantic corpus and remapped QA dataset for the "
            "segment-0.17 chunking A/B (git-ignored eval/data/)."
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("eval") / "data",
        help="Directory containing corpus.json, qa_pairs.json, transcripts/.",
    )
    parser.add_argument(
        "--cap",
        type=int,
        default=DEFAULT_CHUNK_CAP,
        help=f"Token cap per chunk (default: {DEFAULT_CHUNK_CAP}).",
    )
    args = parser.parse_args(argv)

    report = build_semantic_dataset(args.data_dir, cap=args.cap)
    for session in report["sessions"]:
        print(
            f"session={session['prefix']} turn_chunks={session['n_turn_chunks']} "
            f"semantic_chunks={session['n_semantic_chunks']}"
        )
    print(
        f"semantic_chunks_total={report['n_semantic_chunks']} "
        f"qa_pairs_remapped={report['n_remapped_pairs']}"
    )
    print(f"corpus={report['corpus_path']} qa={report['qa_path']}")
    return 0


if __name__ == "__main__":  # pragma: no cover — subprocess entry point
    sys.exit(main())
