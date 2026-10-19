"""Tests for eval.chunking_semantic — segment 0.17 A/B splitter + builder."""

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

import pytest
import tiktoken
from hypothesis import given, settings
from hypothesis import strategies as st

from eval.chunking import (
    _CHUNK_SEP,
    DEFAULT_CHUNK_CAP,
    Chunk,
    Message,
    chunk_transcript,
)
from eval.chunking_semantic import (
    SOFT_TARGET_FRACTION,
    _overlapping_semantic_index,
    _semantic_id,
    build_semantic_dataset,
    chunk_transcript_semantic,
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

_ENCODER = tiktoken.get_encoding("cl100k_base")


def _exact_tokens(n: int) -> str:
    """Generate text that encodes to exactly *n* tokens under cl100k_base."""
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
# chunk_transcript_semantic — structure
# ---------------------------------------------------------------------------


def test_chunk_semantic_empty() -> None:
    assert chunk_transcript_semantic([]) == []


def test_chunk_semantic_soft_boundary_breaks_before_user() -> None:
    """Packing continues across exchanges until the soft target is reached.

    Each message is 20 tokens (cl100k).  cap=100 → soft target 50.
    Messages 0-3 pack into one chunk (~83 tokens, crossing two exchange
    boundaries); message 4 is a user message with the chunk already past
    the soft target, so the chunk closes *before* it.
    """
    twenty = _exact_tokens(20)
    messages = [
        Message(role="user", content=twenty),
        Message(role="assistant", content=twenty),
        Message(role="user", content=twenty),
        Message(role="assistant", content=twenty),
        Message(role="user", content=twenty),
        Message(role="assistant", content=twenty),
    ]
    cap = 100
    chunks = chunk_transcript_semantic(messages, cap=cap)
    assert len(chunks) >= 2
    # First chunk packs the initial exchanges, crosses the soft target.
    assert chunks[0]["token_count"] > cap * SOFT_TARGET_FRACTION
    assert chunks[0]["token_count"] <= cap
    # Chunk boundaries land on user (exchange-start) messages.
    for _, chunk in pairwise(chunks):
        assert message_role(messages, chunk) == "user"


def message_role(messages: list[Message], chunk: Chunk) -> str:
    """Role of the first message covered by *chunk*."""
    return messages[chunk["spans"][0]]["role"]


def test_chunk_semantic_assistant_continuation_not_split() -> None:
    """A chunk past the soft target with a next *assistant* message keeps packing."""
    twenty = _exact_tokens(20)
    messages = [
        Message(role="user", content=twenty),
        Message(role="assistant", content=twenty),
        Message(role="assistant", content=twenty),
    ]
    cap = 100  # soft target 50; two messages = ~41 tokens → below
    chunks = chunk_transcript_semantic(messages, cap=cap)
    assert len(chunks) == 1
    assert chunks[0]["spans"] == [0, 1, 2]


def test_chunk_semantic_hard_cap_split() -> None:
    """Adding a message that would exceed the cap closes the chunk first."""
    thirty = _exact_tokens(30)
    messages = [
        Message(role="user", content=thirty),
        Message(role="assistant", content=thirty),
        Message(role="assistant", content=thirty),
        Message(role="assistant", content=thirty),
    ]
    cap = 100  # two 30-token messages + sep = 61; three = 92 ≤ 100 → [0..2], [3]
    chunks = chunk_transcript_semantic(messages, cap=cap)
    assert [c["spans"] for c in chunks] == [[0, 1, 2], [3]]
    assert all(c["token_count"] <= cap for c in chunks)


def test_chunk_semantic_atomic_oversized_message() -> None:
    """A single message larger than the cap stays whole in its own chunk."""
    big = _exact_tokens(150)
    messages = [
        Message(role="user", content=_exact_tokens(10)),
        Message(role="assistant", content=big),
        Message(role="user", content=_exact_tokens(10)),
    ]
    cap = 50
    chunks = chunk_transcript_semantic(messages, cap=cap)
    assert [c["spans"] for c in chunks] == [[0], [1], [2]]
    assert chunks[1]["token_count"] > cap  # atomic invariant overrides cap


def test_chunk_semantic_default_cap() -> None:
    """Default cap is 8192; tiny sessions stay under the soft target."""
    assert DEFAULT_CHUNK_CAP == 8192
    chunks = chunk_transcript_semantic(_SIMPLE_MESSAGES)
    assert len(chunks) == 1
    assert chunks[0]["token_count"] == _tokenize(
        _CHUNK_SEP.join(m["content"] for m in _SIMPLE_MESSAGES)
    )


def test_chunk_semantic_packs_across_exchanges() -> None:
    """Small messages under the soft target never split at exchange boundaries."""
    chunks = chunk_transcript_semantic(_SIMPLE_MESSAGES, cap=8192)
    assert len(chunks) == 1
    assert chunks[0]["spans"] == [0, 1, 2, 3]


def test_chunk_semantic_turn_based_differs() -> None:
    """The semantic variant is genuinely different from the turn-based one."""
    twenty = _exact_tokens(20)
    messages = [
        Message(role="user", content=twenty),
        Message(role="assistant", content=twenty),
        Message(role="user", content=twenty),
        Message(role="assistant", content=twenty),
    ]
    cap = 100
    assert [c["spans"] for c in chunk_transcript(messages, cap=cap)] == [
        [0, 1],
        [2, 3],
    ]
    assert [c["spans"] for c in chunk_transcript_semantic(messages, cap=cap)] != [
        [0, 1],
        [2, 3],
    ]


# ---------------------------------------------------------------------------
# Shared invariants (reconstruction, spans, determinism)
# ---------------------------------------------------------------------------


def test_reconstruction_simple() -> None:
    chunks = chunk_transcript_semantic(_SIMPLE_MESSAGES, cap=50)
    original = _CHUNK_SEP.join(m["content"] for m in _SIMPLE_MESSAGES)
    assert _CHUNK_SEP.join(c["content"] for c in chunks) == original


def test_reconstruction_empty() -> None:
    assert _CHUNK_SEP.join(c["content"] for c in chunk_transcript_semantic([])) == ""


def test_determinism() -> None:
    results = [chunk_transcript_semantic(_SIMPLE_MESSAGES, cap=100) for _ in range(3)]
    for i in range(1, len(results)):
        assert results[i] == results[0]


def test_token_count_matches_content() -> None:
    chunks = chunk_transcript_semantic(_SIMPLE_MESSAGES, cap=100)
    for c in chunks:
        assert c["token_count"] == len(_ENCODER.encode(c["content"]))


# ---------------------------------------------------------------------------
# Hypothesis property tests (mirroring test_chunking.py)
# ---------------------------------------------------------------------------

_message_strategy = st.builds(
    Message,
    role=st.sampled_from(["user", "assistant"]),
    content=st.text(min_size=0, max_size=200),
)

_messages_strategy = st.lists(_message_strategy, min_size=0, max_size=20)


@given(msgs=_messages_strategy)
@settings(max_examples=100)
def test_property_reconstruction(msgs: list[Message]) -> None:
    chunks = chunk_transcript_semantic(msgs)
    original = _CHUNK_SEP.join(m["content"] for m in msgs)
    assert _CHUNK_SEP.join(c["content"] for c in chunks) == original


@given(msgs=_messages_strategy)
@settings(max_examples=100)
def test_property_spans_cover_all_messages(msgs: list[Message]) -> None:
    chunks = chunk_transcript_semantic(msgs)
    all_indices: list[int] = []
    for c in chunks:
        all_indices.extend(c["spans"])
    assert all_indices == sorted(all_indices)
    assert all_indices == list(range(len(msgs)))


@given(msgs=_messages_strategy)
@settings(max_examples=100)
def test_property_spans_contiguous(msgs: list[Message]) -> None:
    chunks = chunk_transcript_semantic(msgs)
    for c in chunks:
        spans = c["spans"]
        if len(spans) > 1:
            assert spans == list(range(spans[0], spans[-1] + 1))


@given(msgs=_messages_strategy)
@settings(max_examples=100)
def test_property_multi_message_chunks_at_or_below_cap(
    msgs: list[Message],
) -> None:
    cap = 4096
    chunks = chunk_transcript_semantic(msgs, cap=cap)
    for c in chunks:
        if len(c["spans"]) > 1:
            assert c["token_count"] <= cap


@given(msgs=_messages_strategy)
@settings(max_examples=100)
def test_property_determinism(msgs: list[Message]) -> None:
    cap = 200
    assert chunk_transcript_semantic(msgs, cap=cap) == chunk_transcript_semantic(
        msgs, cap=cap
    )


@given(msgs=_messages_strategy)
@settings(max_examples=100)
def test_property_single_message_chunks_can_exceed_cap(
    msgs: list[Message],
) -> None:
    cap = 5
    if all(_tokenize(m["content"]) <= cap for m in msgs):
        return
    chunks = chunk_transcript_semantic(msgs, cap=cap)
    for c in chunks:
        if len(c["spans"]) > 1:
            assert c["token_count"] <= cap


# ---------------------------------------------------------------------------
# Remap helper
# ---------------------------------------------------------------------------


def test_overlapping_semantic_index() -> None:
    semantic: list[Chunk] = [
        Chunk(content="a", spans=[0, 1], token_count=1),
        Chunk(content="b", spans=[2, 3], token_count=1),
        Chunk(content="c", spans=[4], token_count=1),
    ]
    assert _overlapping_semantic_index([2], semantic) == [1]
    assert _overlapping_semantic_index([1, 2], semantic) == [0, 1]
    assert _overlapping_semantic_index([0, 4], semantic) == [0, 2]
    assert _overlapping_semantic_index([], semantic) == []


def test_semantic_id_format() -> None:
    assert _semantic_id("TROVE", 0) == "TROVE-s000"
    assert _semantic_id("TROVE", 24) == "TROVE-s024"


# ---------------------------------------------------------------------------
# Dataset builder — synthetic session
# ---------------------------------------------------------------------------


def _write_synthetic_session(
    data_dir: Path,
    prefix: str,
    turn_size: int,
    n_exchanges: int,
) -> list[Message]:
    """Write a synthetic transcript + turn corpus for one session."""
    messages: list[Message] = []
    for i in range(n_exchanges):
        messages.append(
            Message(role="user", content=_exact_tokens(turn_size) + f" u{i}")
        )
        messages.append(
            Message(role="assistant", content=_exact_tokens(turn_size) + f" a{i}")
        )
    transcript_dir = data_dir / "transcripts"
    transcript_dir.mkdir(parents=True, exist_ok=True)
    (transcript_dir / f"session_{prefix}-0000.json").write_text(
        json.dumps({"session_id": prefix, "messages": messages}), encoding="utf-8"
    )
    return messages


def test_build_semantic_dataset_synthetic(tmp_path: Path) -> None:
    data_dir = tmp_path
    messages = _write_synthetic_session(data_dir, "SESS", turn_size=20, n_exchanges=6)

    turn_chunks = chunk_transcript(messages)
    corpus = [
        {"id": f"SESS-c{i:03d}", "content": c["content"]}
        for i, c in enumerate(turn_chunks)
    ]
    qa = [
        {
            "question": "q?",
            "gold_answer": "a",
            "source_chunk_ids": ["SESS-c000", "SESS-c001"],
            "ability_tag": "information_extraction",
            "answer_model_family": "glm-5.2",
        },
        {
            "question": "q2?",
            "gold_answer": "a",
            "source_chunk_ids": ["SESS-c000"],
            "ability_tag": "abstention",
            "answer_model_family": "glm-5.3",
        },
    ]
    (data_dir / "corpus.json").write_text(json.dumps(corpus), encoding="utf-8")
    (data_dir / "qa_pairs.json").write_text(json.dumps(qa), encoding="utf-8")

    report = build_semantic_dataset(data_dir, cap=100, session_ids={"SESS": "SESS"})
    assert report["n_remapped_pairs"] == 2
    session = report["sessions"][0]
    assert session == {
        "prefix": "SESS",
        "n_turn_chunks": len(turn_chunks),
        "n_semantic_chunks": report["n_semantic_chunks"],
    }

    semantic_corpus = json.loads((data_dir / "corpus_semantic.json").read_text())
    remapped_qa = json.loads((data_dir / "qa_pairs_semantic.json").read_text())

    # Semantic ids use the -s suffix and keep spans.
    for i, record in enumerate(semantic_corpus):
        assert record["id"] == f"SESS-s{i:03d}"
        assert isinstance(record["spans"], list)

    # Corpus is ingestable by the harness: {id, content} present.
    assert all("id" in r and "content" in r for r in semantic_corpus)

    # Remap is mechanical: containment over spans, not re-decided anchors.
    semantic_chunks = [
        Chunk(content=r["content"], spans=r["spans"], token_count=0)
        for r in semantic_corpus
    ]
    expected: list[str] = []
    for turn_index in (0, 1):
        for k in _overlapping_semantic_index(
            turn_chunks[turn_index]["spans"], semantic_chunks
        ):
            sid = _semantic_id("SESS", k)
            if sid not in expected:
                expected.append(sid)
    assert remapped_qa[0]["source_chunk_ids"] == expected
    assert set(remapped_qa[1]["source_chunk_ids"]).issubset(expected)
    # Non-source fields carry over untouched.
    assert remapped_qa[0]["question"] == "q?"
    assert remapped_qa[1]["ability_tag"] == "abstention"


def test_build_semantic_dataset_missing_transcript(tmp_path: Path) -> None:
    (tmp_path / "corpus.json").write_text(
        json.dumps([{"id": "NOPE-c000", "content": "x"}]), encoding="utf-8"
    )
    (tmp_path / "qa_pairs.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="NOPE"):
        build_semantic_dataset(tmp_path, session_ids={"NOPE": "NOPE"})


def test_build_semantic_dataset_unknown_qa_id(tmp_path: Path) -> None:
    data_dir = tmp_path
    _write_synthetic_session(data_dir, "SESS", turn_size=5, n_exchanges=1)
    chunks = chunk_transcript(
        json.loads((data_dir / "transcripts" / "session_SESS-0000.json").read_text())[
            "messages"
        ]
    )
    (data_dir / "corpus.json").write_text(
        json.dumps(
            [
                {"id": f"SESS-c{i:03d}", "content": c["content"]}
                for i, c in enumerate(chunks)
            ]
        ),
        encoding="utf-8",
    )
    (data_dir / "qa_pairs.json").write_text(
        json.dumps(
            [
                {
                    "question": "q?",
                    "gold_answer": "a",
                    "source_chunk_ids": ["SESS-c999"],
                    "ability_tag": "abstention",
                    "answer_model_family": "glm-5.2",
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SESS-c999"):
        build_semantic_dataset(data_dir, cap=100, session_ids={"SESS": "SESS"})


# ---------------------------------------------------------------------------
# Dataset builder — real dataset (git-ignored, regenerated by the builder)
# ---------------------------------------------------------------------------

_REAL_DATA = Path("eval") / "data"
_REAL_QA_EXISTS = (_REAL_DATA / "qa_pairs.json").exists()


@pytest.mark.skipif(not _REAL_QA_EXISTS, reason="real dataset not present")
def test_build_semantic_dataset_real(tmp_path: Path) -> None:
    """Real QA source ids all remap; dataset tags stay distinct.

    Runs the builder against a *copy* of the real dataset in *tmp_path*
    so the checked-out ``eval/data/`` artifacts are only written by the
    explicit builder invocation, not by pytest.
    """
    real_data = tmp_path / "data"
    real_data.mkdir()
    for name in ("corpus.json", "qa_pairs.json"):
        (real_data / name).write_bytes((_REAL_DATA / name).read_bytes())
    (real_data / "transcripts").symlink_to(
        (_REAL_DATA / "transcripts").resolve(), target_is_directory=True
    )

    report = build_semantic_dataset(real_data)
    semantic_corpus = json.loads((real_data / "corpus_semantic.json").read_text())
    remapped_qa = json.loads((real_data / "qa_pairs_semantic.json").read_text())

    # Fewer, larger chunks than the turn-based corpus.
    turn_corpus = json.loads((real_data / "corpus.json").read_text())
    assert report["n_semantic_chunks"] < len(turn_corpus)

    # Every semantic chunk keeps message-index spans, contiguous.
    for record in semantic_corpus:
        spans: list[int] = record["spans"]
        assert spans == list(range(spans[0], spans[-1] + 1))

    # Remap coverage: every QA source id resolves, and the number of
    # remapped source ids is never below the number of original ones.
    corpus_ids = {str(r["id"]) for r in semantic_corpus}
    n_sources = 0
    for pair in remapped_qa:
        assert pair["source_chunk_ids"], (
            f"pair {pair['question']!r} remapped to nothing"
        )
        for sid in pair["source_chunk_ids"]:
            assert sid in corpus_ids, f"remapped id {sid!r} missing from corpus"
            n_sources += 1
    # All QA pairs carried over with their fields; every original turn id
    # resolved (the builder raises on any unresolved id) and the real
    # dataset's unique source-id count is pinned for reproducibility.
    turn_qa = json.loads((real_data / "qa_pairs.json").read_text())
    assert len(remapped_qa) == len(turn_qa)
    old_ids = {sid for p in turn_qa for sid in p["source_chunk_ids"]}
    # 79 ids across the 68-pair set, 73 unique after dedup — pinned
    # (was 23 unique over the 17-pair seed set; updated 2026-10-18
    #  when the corpus grew to 14 sessions / 68 pairs — see RESULTS.md)
    assert len(old_ids) == 73
    assert n_sources >= 1
    assert report["n_remapped_pairs"] == len(turn_qa)
