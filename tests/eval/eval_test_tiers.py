"""Tests for the deterministic tier corpora and dual-engine stores (S2).

The real corpus is the git-ignored BEAM slice under ``eval/data/scale/beam``;
these tests build a small stand-in on disk instead, so the suite is offline
and deterministic.  What is checked:

- the corpus loader reads the pinned shape: messages in chat order, the four
  scored abilities, ``source_chat_ids`` flattened in first/second order, the
  abstention probes excluded, and a loud failure on a missing or malformed file
- chunking follows the exchange rule and the message-to-record bridge covers
  every message, so a gold id can only resolve to a real record
- a distractor is a pure function of ``(seed, index)``: two builds of one seed
  agree byte for byte, and the smaller tier's distractor list is a strict
  prefix of the larger tier's (the plan's nested property)
- the panel is fixed by seed and tier-size-independent, and a gold message
  missing from the corpus fails loudly instead of silently scoring
- the manifest's deterministic block is byte-identical between two builds of
  one seed, while store bytes and row counts are reported as measured
- both engine stores come out of one embedding pass with the same vector ids
  and the tier's row count (skipped without the lancedb extra)
- ``python -m eval.scale.tiers --verify-only`` re-derives the corpus digest
  from the fetched slice and refuses a manifest that disagrees

No test opens a socket and no test calls a real embedding model: the store
tests use the deterministic fake provider.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from eval.scale import fetch as beam
from eval.scale import tiers

_DIM = 32
_MESSAGES_PER_CHAT = 6
_CHATS = tuple(range(1, 21))
_MESSAGES = len(_CHATS) * _MESSAGES_PER_CHAT
#: One chunk per exchange: a user message plus its assistant reply.
_REAL_CHUNKS = len(_CHATS) * (_MESSAGES_PER_CHAT // 2)
_QUESTIONS = len(_CHATS) * 4


# ---------------------------------------------------------------------------
# Synthetic BEAM-shaped fixtures
# ---------------------------------------------------------------------------


def _chat_document(chat: int) -> list[dict[str, Any]]:
    """A two-batch chat document with the pinned message shape."""
    messages = [
        {
            "role": "user" if index % 2 == 0 else "assistant",
            "id": index,
            "index": f"1,{index + 1}",
            "content": (
                f"chat {chat} message {index}: we discussed topic {chat}{index}."
            ),
            "time_anchor": "March-15-2024",
        }
        for index in range(_MESSAGES_PER_CHAT)
    ]
    return [
        {
            "batch_number": 1,
            "time_anchor": "March-15-2024",
            "turns": [[messages[0]], [messages[1]]],
        },
        {"batch_number": 2, "turns": [[message] for message in messages[2:]]},
    ]


def _probe_document(chat: int) -> dict[str, Any]:
    """One scoring question per ability, plus an abstention probe to ignore."""
    return {
        "abstention": [
            {
                "question": f"chat {chat} abstention probe",
                "ideal_response": "no information",
            }
        ],
        "temporal_reasoning": [
            {
                "question": f"chat {chat} temporal question",
                "answer": f"temporal ideal {chat}",
                "source_chat_ids": {"first_event": [0], "second_event": [2]},
            }
        ],
        "knowledge_update": [
            {
                "question": f"chat {chat} update question",
                "answer": f"update ideal {chat}",
                "source_chat_ids": {"original_info": [1], "updated_info": [3]},
            }
        ],
        "event_ordering": [
            {
                "question": f"chat {chat} ordering question",
                "answer": f"ordering ideal {chat}",
                "source_chat_ids": [4, 5],
            }
        ],
        "contradiction_resolution": [
            {
                "question": f"chat {chat} contradiction question",
                "ideal_answer": f"contradiction ideal {chat}",
                "source_chat_ids": {"first_statement": [2], "second_statement": [4]},
            }
        ],
    }


def write_corpus(root: Path, chats: tuple[int, ...] = _CHATS) -> Path:
    """Write a synthetic BEAM tree (all 20 pinned chats) and return its root."""
    for chat in chats:
        directory = root / "chats" / tiers.BEAM_TIER / str(chat)
        (directory / "probing_questions").mkdir(parents=True, exist_ok=True)
        (directory / "chat.json").write_text(
            json.dumps(_chat_document(chat)), encoding="utf-8"
        )
        (directory / "probing_questions" / "probing_questions.json").write_text(
            json.dumps(_probe_document(chat)), encoding="utf-8"
        )
    return root


@pytest.fixture()
def corpus_root(tmp_path: Path) -> Path:
    """A synthetic corpus with chats 1 and 2."""
    return write_corpus(tmp_path / "beam")


@pytest.fixture()
def corpus(corpus_root: Path) -> tiers.Corpus:
    """The loaded synthetic corpus."""
    return tiers.load_corpus(corpus_root)


@pytest.fixture()
def lance_installed() -> None:
    """Skip without the lancedb extra; hard-fail in the required-extra job."""
    import importlib.util
    import os

    if importlib.util.find_spec("lancedb") is None:
        if os.environ.get("MEM_CORE_REQUIRE_LANCEDB") == "1":
            pytest.fail("LanceDB is required by this test job")
        pytest.skip("Install the lancedb extra to exercise the Lance engine row")


# ---------------------------------------------------------------------------
# Corpus loading
# ---------------------------------------------------------------------------


def test_load_corpus_reads_the_pinned_shape(corpus: tiers.Corpus) -> None:
    """Messages in chat order, four abilities per chat, abstention excluded."""
    assert len(corpus.messages) == _MESSAGES
    assert [message.chat for message in corpus.messages[:3]] == [1, 1, 1]
    assert [message.message_id for message in corpus.messages[:3]] == [0, 1, 2]
    assert corpus.messages[1].role == "assistant"

    assert len(corpus.questions) == _QUESTIONS
    assert [question.question_id for question in corpus.questions[:4]] == [
        "beam:01:temporal_reasoning:00",
        "beam:01:knowledge_update:00",
        "beam:01:event_ordering:00",
        "beam:01:contradiction_resolution:00",
    ]
    by_ability = {question.ability: question for question in corpus.questions[:4]}
    assert by_ability["temporal_reasoning"].message_ids == (0, 2)
    assert by_ability["knowledge_update"].message_ids == (1, 3)
    assert by_ability["event_ordering"].message_ids == (4, 5)
    assert by_ability["contradiction_resolution"].message_ids == (2, 4)
    assert by_ability["contradiction_resolution"].ideal == "contradiction ideal 1"
    assert by_ability["temporal_reasoning"].ideal == "temporal ideal 1"


def test_load_corpus_fails_loudly_on_a_missing_or_malformed_file(
    tmp_path: Path,
) -> None:
    """A missing chat file or a foreign shape is a CorpusFormatError."""
    root = write_corpus(tmp_path / "beam", chats=(1,))
    (root / "chats" / tiers.BEAM_TIER / "1" / "chat.json").unlink()
    with pytest.raises(
        tiers.CorpusFormatError, match=r"run python -m eval\.scale\.fetch"
    ):
        tiers.load_corpus(root)

    root = write_corpus(tmp_path / "other", chats=(1,))
    probe = root / "chats" / tiers.BEAM_TIER / "1" / "probing_questions"
    (probe / "probing_questions.json").write_text("[]", encoding="utf-8")
    with pytest.raises(tiers.CorpusFormatError, match="not an ability map"):
        tiers.load_corpus(root)

    root = write_corpus(tmp_path / "third", chats=(1,))
    chat_file = root / "chats" / tiers.BEAM_TIER / "1" / "chat.json"
    document = json.loads(chat_file.read_text(encoding="utf-8"))
    del document[0]["turns"][0][0]["id"]
    chat_file.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(tiers.CorpusFormatError, match="id is not an integer"):
        tiers.load_corpus(root)


def test_load_corpus_refuses_a_slice_without_scored_questions(tmp_path: Path) -> None:
    """A corpus whose probes are all abstention carries no tier."""
    root = write_corpus(tmp_path / "beam")
    for chat in _CHATS:
        probe = root / "chats" / tiers.BEAM_TIER / str(chat) / "probing_questions"
        (probe / "probing_questions.json").write_text(
            json.dumps({"abstention": [{"question": "q", "ideal_response": "r"}]}),
            encoding="utf-8",
        )
    with pytest.raises(tiers.TierBuildError, match="no scored question"):
        tiers.load_corpus(root)


# ---------------------------------------------------------------------------
# Records: chunking, the gold bridge, the nested distractor stream
# ---------------------------------------------------------------------------


def test_chunk_corpus_follows_the_exchange_rule_and_bridges_every_message(
    corpus: tiers.Corpus,
) -> None:
    """One chunk per exchange, ids unique, and every message has a record."""
    real = tiers.chunk_corpus(corpus)
    assert len(real.records) == _REAL_CHUNKS
    assert [record.record_id for record in real.records[:2]] == [
        "beam:01:0000",
        "beam:01:0002",
    ]
    assert len({record.record_id for record in real.records}) == len(real.records)
    assert all(record.origin == "beam" for record in real.records)
    assert len(real.message_index) == len(corpus.messages)
    assert real.message_index["1:0"] == "beam:01:0000"
    assert real.message_index["2:5"] == "beam:02:0004"


def test_distractor_record_is_a_pure_function_of_seed_and_index() -> None:
    """Same seed and index give the same bytes; ids stay in their own space."""
    first = tiers.distractor_record(7, seed=99)
    assert first == tiers.distractor_record(7, seed=99)
    assert first.record_id == "distractor:0000007"
    assert first.origin == "distractor"
    assert tiers.distractor_record(8, seed=99).content != first.content
    assert tiers.distractor_record(7, seed=100).content != first.content
    assert "User: note 7" in first.content
    with pytest.raises(tiers.TierBuildError, match="negative"):
        tiers.distractor_record(-1)


def test_build_tier_is_deterministic_and_leaves_gold_untouched(
    corpus: tiers.Corpus,
) -> None:
    """Two builds of one seed agree, and every gold id is a real record."""
    first = tiers.build_tier(corpus, size=140, seed=4242, panel_size=4)
    second = tiers.build_tier(corpus, size=140, seed=4242, panel_size=4)
    assert first.records_sha256 == second.records_sha256
    assert first.records == second.records
    assert first.size == 140
    assert first.real_count == _REAL_CHUNKS
    assert first.distractor_count == 80
    assert len(first.panel) == 4

    real_ids = {record.record_id for record in first.records if record.origin == "beam"}
    distractor_ids = {
        record.record_id for record in first.records if record.origin == "distractor"
    }
    assert not real_ids & distractor_ids
    for entry in first.panel:
        assert entry.gold_record_ids
        assert set(entry.gold_record_ids) <= real_ids

    assert (
        tiers.build_tier(corpus, size=140, seed=4243, panel_size=4).records_sha256
        != first.records_sha256
    )


def test_tier_distractors_are_nested_prefixes(corpus: tiers.Corpus) -> None:
    """The smaller tier's distractor set is a strict prefix of the larger one."""
    small = tiers.build_tier(corpus, size=130, seed=7, panel_size=4)
    large = tiers.build_tier(corpus, size=180, seed=7, panel_size=4)
    small_distractors = [
        record for record in small.records if record.origin == "distractor"
    ]
    large_distractors = [
        record for record in large.records if record.origin == "distractor"
    ]
    assert len(small_distractors) == 70
    assert len(large_distractors) == 120
    assert large_distractors[: len(small_distractors)] == small_distractors
    # The plan's ladder is the same relation at 10k/100k.
    assert tiers.TIER_SIZES == (10_000, 100_000)


def test_build_tier_refuses_a_size_below_the_real_records(
    corpus: tiers.Corpus,
) -> None:
    """A tier smaller than the corpus would have to drop gold; refuse."""
    with pytest.raises(tiers.TierBuildError, match="below the 60 real records"):
        tiers.build_tier(corpus, size=50, panel_size=2)


def test_select_panel_is_fixed_by_seed_and_independent_of_tier_size(
    corpus: tiers.Corpus,
) -> None:
    """The panel is the plan's fixed panel: same seed, same questions."""
    panel = tiers.select_panel(corpus, size=3, seed=11)
    assert panel == tiers.select_panel(corpus, size=3, seed=11)
    assert len(panel) == 3
    assert len({entry.question_id for entry in panel}) == 3
    # Returned in corpus order regardless of the draw.
    order = [question.question_id for question in corpus.questions]
    indices = [order.index(entry.question_id) for entry in panel]
    assert indices == sorted(indices)
    assert tiers.select_panel(corpus, size=3, seed=12) != panel
    small = tiers.build_tier(corpus, size=130, seed=11, panel_size=3)
    large = tiers.build_tier(corpus, size=160, seed=11, panel_size=3)
    assert small.panel == large.panel
    with pytest.raises(tiers.TierBuildError, match="does not fit 80"):
        tiers.select_panel(corpus, size=_QUESTIONS + 1, seed=11)


def test_resolve_panel_fails_loudly_on_a_missing_gold_message(
    corpus: tiers.Corpus,
) -> None:
    """Gold that is not in the chunked corpus never scores silently."""
    real = tiers.chunk_corpus(corpus)
    broken = tiers.BeamQuestion(
        question_id="beam:01:temporal_reasoning:00",
        chat=1,
        ability="temporal_reasoning",
        ordinal=0,
        question="q",
        ideal="i",
        message_ids=(0, 99),
    )
    with pytest.raises(tiers.TierBuildError, match="gold message 99"):
        tiers.resolve_panel([broken], real.message_index)

    entries = tiers.resolve_panel(corpus.questions[:1], real.message_index)
    assert entries[0].gold_record_ids == ("beam:01:0000", "beam:01:0002")


def test_records_digest_is_order_sensitive() -> None:
    """The digest pins order and content, not only the record set."""
    first = tiers.distractor_record(0, seed=5)
    second = tiers.distractor_record(1, seed=5)
    assert tiers.records_digest([first, second]) != tiers.records_digest(
        [second, first]
    )
    assert tiers.records_digest([first]) != tiers.records_digest(
        [tiers.TierRecord(first.record_id, first.content + " ", "distractor", "x")]
    )


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


def _corpus_manifest(tier: tiers.TierCorpus, beam_dir: Path) -> tiers.TierManifest:
    """A manifest with no measurements, for the deterministic block."""
    return tiers.TierManifest(
        tier=tier,
        embedding=tiers.EmbeddingReport("", "", 0, 0, 0, tier.size, 0.0),
        stores=(),
        vector_ids_match=True,
        beam_dir=tiers._relative(beam_dir),
        beam_manifest_sha256=tiers._beam_manifest_digest(beam_dir),
    )


def test_manifest_deterministic_block_is_byte_identical_between_builds(
    corpus: tiers.Corpus, corpus_root: Path
) -> None:
    """Two builds of one seed produce the same manifest hash and panel."""
    tier = tiers.build_tier(corpus, size=140, seed=99, panel_size=4)
    first = _corpus_manifest(tier, corpus_root)
    second = _corpus_manifest(
        tiers.build_tier(corpus, size=140, seed=99, panel_size=4), corpus_root
    )
    assert first.deterministic_sha256() == second.deterministic_sha256()
    assert first.to_json() == second.to_json()

    payload = first.deterministic_payload()
    assert payload["tier"]["size"] == 140
    assert payload["tier"]["distractor_records"] == 80
    assert payload["tier"]["seed"] == 99
    assert payload["tier"]["records_sha256"] == tier.records_sha256
    assert payload["panel"]["size"] == 4
    assert payload["panel"]["entries"][0]["gold_record_ids"]
    assert payload["dataset"]["ref"] == beam.BEAM_REF
    assert "measured" not in payload

    other = _corpus_manifest(
        tiers.build_tier(corpus, size=140, seed=98, panel_size=4), corpus_root
    )
    assert other.deterministic_sha256() != first.deterministic_sha256()


def test_write_manifest_and_verify_corpus(
    corpus: tiers.Corpus, corpus_root: Path, tmp_path: Path
) -> None:
    """The verify path re-derives the digest and refuses a drifted manifest."""
    tier = tiers.build_tier(corpus, size=140, seed=3, panel_size=2)
    root = tmp_path / "tier"
    path = tiers.write_manifest(root, _corpus_manifest(tier, corpus_root))
    assert path == tiers.manifest_path(root)
    assert json.loads(path.read_text(encoding="utf-8"))["tier"]["size"] == 140

    assert tiers.verify_corpus(root, tier)

    drifted = json.loads(path.read_text(encoding="utf-8"))
    drifted["deterministic_sha256"] = "0" * 64
    path.write_text(json.dumps(drifted), encoding="utf-8")
    with pytest.raises(tiers.TierBuildError, match="deterministic digest is"):
        tiers.verify_corpus(root, tier)

    path.unlink()
    with pytest.raises(tiers.TierBuildError, match="no manifest at"):
        tiers.verify_corpus(root, tier)


def test_cli_verify_only_rebuilds_the_corpus_digest(
    corpus_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--verify-only`` re-derives the digest without embedding."""
    corpus = tiers.load_corpus(corpus_root)
    tier = tiers.build_tier(corpus, size=140, panel_size=2)
    root = tmp_path / "tier"
    tiers.write_manifest(root, _corpus_manifest(tier, corpus_root))

    code = tiers.main(
        [
            "--size",
            "140",
            "--panel-size",
            "2",
            "--beam-dir",
            str(corpus_root),
            "--out-dir",
            str(root),
            "--verify-only",
        ]
    )
    assert code == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["records"] == 140
    assert printed["deterministic_sha256"] == tiers.verify_corpus(root, tier)

    assert (
        tiers.main(
            [
                "--size",
                "150",
                "--panel-size",
                "2",
                "--beam-dir",
                str(corpus_root),
                "--out-dir",
                str(root),
                "--verify-only",
            ]
        )
        == 1
    )


# ---------------------------------------------------------------------------
# Stores: one embedding pass, both engines
# ---------------------------------------------------------------------------


def test_build_tier_stores_fills_both_engines_from_one_embedding_pass(
    corpus: tiers.Corpus,
    corpus_root: Path,
    tmp_path: Path,
    lance_installed: None,
) -> None:
    """Both engine rows hold every record and the same vector ids."""
    from mem_core.embedding.fake_provider import FakeEmbedder

    tier = tiers.build_tier(corpus, size=140, seed=5, panel_size=2)
    provider = FakeEmbedder(dim=_DIM)
    build = tiers.build_tier_stores(
        tier,
        tmp_path / "tier",
        provider=provider,
        dim=_DIM,
        preset="fake",
        batch_size=10,
        beam_dir=corpus_root,
    )

    assert [report.name for report in build.stores] == ["sqlite", "lance"]
    for report in build.stores:
        assert report.memories == tier.size
        assert report.vector_rows == tier.size
        assert report.bytes > 0
        assert len(report.sha256) == 64
    assert build.stores[0].db_path == build.stores[1].db_path
    assert build.stores[0].index_path != build.stores[1].index_path
    assert build.vector_ids_match is True

    # One embedding pass: ceil(18 / 8) provider calls, not twice that.
    assert build.embedding.batches == 14
    assert provider._embed_calls == 14
    assert build.embedding.records == tier.size
    assert build.embedding.dim == _DIM
    assert build.embedding.wall_clock_s >= 0.0
    assert build.embedding.records_per_second >= 0.0
    assert build.beam_manifest_sha256 == ""

    manifest = tiers.build_manifest(build)
    measured = manifest.payload()["measured"]
    assert measured["vector_ids_match"] is True
    assert measured["embedding"]["batches"] == 14
    assert [store["vector_rows"] for store in measured["stores"]] == [
        tier.size,
        tier.size,
    ]
    # The deterministic block still matches a corpus-only manifest.
    corpus_only = _corpus_manifest(tier, corpus_root).deterministic_sha256()
    assert manifest.deterministic_sha256() == corpus_only


def test_build_tier_stores_refuses_an_empty_batch(
    corpus: tiers.Corpus, tmp_path: Path, lance_installed: None
) -> None:
    """A non-positive batch size is a build error, not a silent single call."""
    from mem_core.embedding.fake_provider import FakeEmbedder

    tier = tiers.build_tier(corpus, size=122, seed=5, panel_size=2)
    with pytest.raises(tiers.TierBuildError, match="batch size must be positive"):
        tiers.build_tier_stores(
            tier,
            tmp_path / "tier",
            provider=FakeEmbedder(dim=_DIM),
            dim=_DIM,
            batch_size=0,
        )


def test_verify_corpus_refuses_a_foreign_or_incomplete_manifest(
    corpus: tiers.Corpus, tmp_path: Path
) -> None:
    """A manifest without a dataset block names no corpus, so nothing verifies."""
    tier = tiers.build_tier(corpus, size=140, panel_size=2)
    root = tmp_path / "tier"
    root.mkdir(parents=True)
    path = tiers.manifest_path(root)

    path.write_text("[]", encoding="utf-8")
    with pytest.raises(tiers.TierBuildError, match="root is not an object"):
        tiers.verify_corpus(root, tier)

    path.write_text(json.dumps({"deterministic_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(tiers.TierBuildError, match="no dataset data_dir"):
        tiers.verify_corpus(root, tier)


def test_gold_ids_must_be_a_list_or_object() -> None:
    """A foreign ``source_chat_ids`` shape is a corpus format error."""
    with pytest.raises(tiers.CorpusFormatError, match="not a list or object"):
        tiers._flatten_gold("chat_id: 58")


def test_build_provider_refuses_an_unknown_preset() -> None:
    """A preset the settings do not carry is a build error, not a fallback."""
    with pytest.raises(tiers.TierBuildError, match="unknown embedding preset"):
        tiers.build_provider("no-such-preset")
