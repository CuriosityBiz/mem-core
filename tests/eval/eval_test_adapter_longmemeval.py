"""Tests for eval.adapter_longmemeval — LongMemEval-S adapter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from eval._compat import _sync_call
from eval.adapter_longmemeval import (
    ABILITY_MAP,
    LongMemEvalAdapter,
    chunk_id,
    load_instances,
    open_lmes_store,
    parse_instance,
    parse_lmes_date,
    write_corpus_file,
    write_pair_files,
)
from eval.qa_pairs import load_qa_pairs

from mem_core.embedding.fake_provider import FakeEmbedder as CoreFakeEmbedder
from mem_core.fusion.rrf_fusion import RRFFusionPolicy
from mem_core.search import LocalSearch

_DIM = 384


@pytest.fixture()
def lance_installed() -> None:
    """Skip without the lancedb extra; hard-fail in the required-extra job.

    The default engines are sqlite_vec + fts5 (plan §11, 2026-12-20), but
    single-copy embeddings (plan §10) make the shared Lance table the
    vector store of record under BOTH engine choices — the default store
    build derives its vectors from Lance — so tests that build a store
    through the shipped default need the real engine (house pattern:
    tests/mem_core/vector, test_wiring.py).
    """
    import importlib.util
    import os

    if importlib.util.find_spec("lancedb") is None:
        if os.environ.get("MEM_CORE_REQUIRE_LANCEDB") == "1":
            pytest.fail("LanceDB is required by this test job")
        pytest.skip("Install the lancedb extra to exercise the default build path")


# ---------------------------------------------------------------------------
# Synthetic LongMemEval-shaped fixtures (the real 277 MB file is git-ignored)
# ---------------------------------------------------------------------------


def _session(sid: str, user: str, assistant: str) -> list[dict[str, str]]:
    return [
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]


def _instance(
    question_id: str = "q_001",
    question_type: str = "multi-session",
    question: str = "What is Alice's favorite color?",
    question_date: str = "2024/06/02 (Sun) 10:00",
    answer: str = "Blue",
    answer_sids: list[str] | None = None,
    sids: list[str] | None = None,
    dates: list[str] | None = None,
    sessions: list[list[dict[str, str]]] | None = None,
) -> dict[str, Any]:
    """Build one dataset-shaped question dict."""
    if sids is None:
        sids = ["s1", "s2", "s3"]
        dates = [
            "2024/05/01 (Wed) 09:00",
            "2024/05/20 (Mon) 14:30",
            "2024/07/01 (Mon) 08:00",
        ]
        sessions = [
            _session("s1", "Hello", "Hi, how can I help?"),
            _session("s2", "My favorite color is blue", "Noted!"),
            _session("s3", "Goodbye", "See you later!"),
        ]
    if answer_sids is None:
        answer_sids = ["s2"]
    return {
        "question_id": question_id,
        "question_type": question_type,
        "question": question,
        "question_date": question_date,
        "answer": answer,
        "answer_session_ids": answer_sids,
        "haystack_dates": dates,
        "haystack_session_ids": sids,
        "haystack_sessions": sessions,
    }


class TestParseLmesDate:
    """Date normalization: dataset format → naive ISO."""

    def test_parses_full_format(self) -> None:
        assert parse_lmes_date("2024/05/06 (Mon) 14:30") == "2024-05-06T14:30"

    def test_strips_whitespace(self) -> None:
        assert parse_lmes_date("  2024/01/02 (Tue) 00:00  ") == "2024-01-02T00:00"

    @pytest.mark.parametrize(
        "bad",
        [
            "2024-05-06T14:30",  # already ISO — not the dataset format
            "2024/05/06 14:30",  # missing weekday
            "05/06/2024 (Mon) 14:30",  # wrong field order
            "2024/05/06 (Monday) 14:30",  # long weekday
            "not a date",
            "",
        ],
    )
    def test_rejects_malformed(self, bad: str) -> None:
        with pytest.raises(ValueError, match="unparseable"):
            parse_lmes_date(bad)


class TestAbilityMapping:
    """question_type → ability_tag, `_abs` suffix → abstention."""

    @pytest.mark.parametrize(
        ("qtype", "expected"),
        [
            ("multi-session", "multi_session_reasoning"),
            ("temporal-reasoning", "temporal_reasoning"),
            ("knowledge-update", "knowledge_updates"),
            ("single-session-user", "information_extraction"),
            ("single-session-assistant", "information_extraction"),
            ("single-session-preference", "information_extraction"),
        ],
    )
    def test_six_known_types(self, qtype: str, expected: str) -> None:
        inst = parse_instance(_instance(question_type=qtype))
        assert inst.qa_pair["ability_tag"] == expected
        assert set(ABILITY_MAP) == {
            "multi-session",
            "temporal-reasoning",
            "knowledge-update",
            "single-session-user",
            "single-session-assistant",
            "single-session-preference",
        }

    @pytest.mark.parametrize("qtype", ["multi-session", "temporal-reasoning"])
    def test_abs_suffix_overrides_type(self, qtype: str) -> None:
        inst = parse_instance(
            _instance(question_id="q_abs_000_abs", question_type=qtype)
        )
        assert inst.qa_pair["ability_tag"] == "abstention"

    def test_unknown_type_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown question_type"):
            parse_instance(_instance(question_type="mystery-type"))


class TestParseInstance:
    """Question → ParsedInstance mapping."""

    def test_gold_chunk_ids_are_answer_sessions(self) -> None:
        inst = parse_instance(_instance(answer_sids=["s1", "s3"]))
        assert inst.qa_pair["source_chunk_ids"] == [
            chunk_id("s1"),
            chunk_id("s3"),
        ]

    def test_as_of_is_normalized_question_date(self) -> None:
        inst = parse_instance(_instance())
        assert inst.as_of == "2024-06-02T10:00"

    def test_model_family_is_lmes(self) -> None:
        inst = parse_instance(_instance())
        assert inst.qa_pair["answer_model_family"] == "lmes"

    def test_session_content_concatenates_turns(self) -> None:
        inst = parse_instance(_instance())
        s2 = next(c for c in inst.chunks if c.session_id == "s2")
        assert s2.content == ("user: My favorite color is blue\nassistant: Noted!")

    def test_chunk_event_from_uses_same_normalizer(self) -> None:
        inst = parse_instance(_instance())
        s2 = next(c for c in inst.chunks if c.session_id == "s2")
        assert s2.event_from == parse_lmes_date("2024/05/20 (Mon) 14:30")

    def test_missing_field_raises(self) -> None:
        raw = _instance()
        del raw["answer"]
        with pytest.raises(ValueError, match="missing field 'answer'"):
            parse_instance(raw)

    def test_misaligned_haystack_raises(self) -> None:
        raw = _instance()
        raw["haystack_dates"] = raw["haystack_dates"][:1]
        with pytest.raises(ValueError, match="misaligned"):
            parse_instance(raw)

    def test_answer_outside_haystack_raises(self) -> None:
        with pytest.raises(ValueError, match="not in haystack"):
            parse_instance(_instance(answer_sids=["sX"]))

    def test_empty_answer_sessions_raises(self) -> None:
        with pytest.raises(ValueError, match="empty answer_session_ids"):
            parse_instance(_instance(answer_sids=[]))

    def test_empty_session_raises(self) -> None:
        raw = _instance()
        raw["haystack_sessions"][0] = []
        with pytest.raises(ValueError, match="no turns"):
            parse_instance(raw)


class TestLoadInstances:
    """JSON loading + shape validation."""

    def test_loads_array(self, tmp_path: Path) -> None:
        path = tmp_path / "lmes.json"
        path.write_text(json.dumps([_instance(), _instance()]), encoding="utf-8")
        assert len(load_instances(path)) == 2

    def test_rejects_non_array(self, tmp_path: Path) -> None:
        path = tmp_path / "lmes.json"
        path.write_text(json.dumps({"question_id": "q"}), encoding="utf-8")
        with pytest.raises(ValueError, match="JSON array of objects"):
            load_instances(path)

    def test_rejects_non_object_entries(self, tmp_path: Path) -> None:
        path = tmp_path / "lmes.json"
        path.write_text(json.dumps(["oops"]), encoding="utf-8")
        with pytest.raises(ValueError, match="JSON array of objects"):
            load_instances(path)


class TestIngest:
    """Ingestion onto a wired mem_core RelationalStore."""

    def _open_store(self, tmp_path: Path) -> tuple[object, object, object]:
        return open_lmes_store(tmp_path / "lmes.db", dim=_DIM)

    def test_ingest_appends_with_event_from(
        self, lance_installed: None, tmp_path: Path
    ) -> None:
        store, vec, lex = self._open_store(tmp_path)
        try:
            adapter = LongMemEvalAdapter(store, vec, lex, CoreFakeEmbedder(dim=_DIM))
            parsed = adapter.ingest([_instance()])

            mem = _sync_call(store.find_memory, chunk_id("s2"))
            assert mem is not None
            assert mem.event_from == "2024-05-20T14:30"
            assert mem.content == ("user: My favorite color is blue\nassistant: Noted!")
            assert len(parsed) == 1
            assert parsed[0].qa_pair["source_chunk_ids"] == [chunk_id("s2")]
        finally:
            store.close()
            vec.close()
            lex.close()

    def test_ingest_dedupes_shared_sessions(
        self, lance_installed: None, tmp_path: Path
    ) -> None:
        # Two questions sharing s1/s2/s3 — each unique session stored once.
        shared = {
            "sids": ["s1", "s2", "s3"],
            "dates": [
                "2024/05/01 (Wed) 09:00",
                "2024/05/20 (Mon) 14:30",
                "2024/07/01 (Mon) 08:00",
            ],
            "sessions": [
                _session("s1", "Hello", "Hi"),
                _session("s2", "color is blue", "Noted"),
                _session("s3", "Bye", "Later"),
            ],
        }
        q1 = _instance(question_id="q_001", answer_sids=["s2"], **shared)
        q2 = _instance(
            question_id="q_002",
            question="What did the user say?",
            answer="Hello",
            answer_sids=["s1"],
            **shared,
        )
        store, vec, lex = self._open_store(tmp_path)
        try:
            adapter = LongMemEvalAdapter(store, vec, lex, CoreFakeEmbedder(dim=_DIM))
            parsed = adapter.ingest([q1, q2])
            assert len(parsed) == 2
            for sid in ("s1", "s2", "s3"):
                assert _sync_call(store.find_memory, chunk_id(sid)) is not None
            # Re-ingest is idempotent (idempotency_key collision → no-op).
            adapter.ingest([q1])
            assert _sync_call(store.find_memory, chunk_id("s2")) is not None
        finally:
            store.close()
            vec.close()
            lex.close()


class TestHybridVsAsOfSmoke:
    """Fake-embedder smoke: +as_of filters post-question gold sessions."""

    def test_as_of_drops_post_question_gold(
        self, lance_installed: None, tmp_path: Path
    ) -> None:
        # Gold session s3 is dated AFTER question_date — hybrid finds it,
        # +as_of (question time) must not.
        store, vec, lex = open_lmes_store(tmp_path / "lmes.db", dim=_DIM)
        try:
            adapter = LongMemEvalAdapter(store, vec, lex, CoreFakeEmbedder(dim=_DIM))
            parsed = adapter.ingest([_instance(answer_sids=["s3"])])

            search = LocalSearch(
                CoreFakeEmbedder(dim=_DIM),
                store,
                RRFFusionPolicy(),
                embedder_id="fake",
                top_k=10,
            )
            gold = set(parsed[0].qa_pair["source_chunk_ids"])

            import asyncio

            hybrid_hits, _ = asyncio.run(
                search.search(parsed[0].qa_pair["question"], k=10)
            )
            asof_hits, _ = asyncio.run(
                search.search(
                    parsed[0].qa_pair["question"], k=10, as_of=parsed[0].as_of
                )
            )

            assert gold <= {h.memory_id for h in hybrid_hits}
            assert not (gold & {h.memory_id for h in asof_hits})
            # Pre-question sessions survive the temporal filter.
            assert chunk_id("s1") in {h.memory_id for h in asof_hits}
        finally:
            store.close()
            vec.close()
            lex.close()


class TestWriteFiles:
    """Pair/sidecar/corpus exports for run_eval."""

    def test_write_pair_files_roundtrip(self, tmp_path: Path) -> None:
        parsed = [parse_instance(_instance()), parse_instance(_instance())]
        qa_path = tmp_path / "qa.json"
        sidecar_path = tmp_path / "as_of.json"

        write_pair_files(parsed, qa_path, sidecar_path)

        pairs = load_qa_pairs(qa_path)
        assert len(pairs) == 2
        assert pairs[0]["source_chunk_ids"] == [chunk_id("s2")]
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        assert sidecar == [p.as_of for p in parsed]
        assert len(sidecar) == len(pairs)

    def test_write_corpus_file_dedupes_and_carries_event_from(
        self, tmp_path: Path
    ) -> None:
        q1 = _instance(question_id="q_001")
        q2 = _instance(question_id="q_002", answer_sids=["s1"])
        corpus_path = tmp_path / "corpus.json"

        write_corpus_file([parse_instance(q1), parse_instance(q2)], corpus_path)

        records = json.loads(corpus_path.read_text(encoding="utf-8"))
        assert len(records) == 3  # s1, s2, s3 once each
        by_id = {r["id"]: r for r in records}
        assert by_id[chunk_id("s2")]["event_from"] == "2024-05-20T14:30"
        assert by_id[chunk_id("s2")]["id"] in [chunk_id("s2")]


# ---------------------------------------------------------------------------
# Backend switch through the production build_store (plan 2026-12-19 L4)
# ---------------------------------------------------------------------------


class TestOpenLmesStoreBackend:
    """open_lmes_store routes through build_store — backend from config/env."""

    def test_default_backends_are_sqlite(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Shipped defaults construct the sqlite-vec + FTS5 legs (plan §11).

        Single-copy embeddings (plan §10) are untouched by the flip: the
        vec0 mirror derives from the shared Lance table, so the default
        build still needs the extra (skip contract above).
        """
        import importlib.util
        import os

        if importlib.util.find_spec("lancedb") is None:
            if os.environ.get("MEM_CORE_REQUIRE_LANCEDB") == "1":
                pytest.fail("LanceDB is required by this test job")
            pytest.skip("Install the lancedb extra to exercise the default build path")

        from mem_core import config
        from mem_core.lexical.fts5_index import FTS5Index
        from mem_core.vector.sqlite_vec_index import SqliteVecIndex

        for name in list(os.environ):
            if name.startswith(("DYNACONF_VECTOR_INDEX", "DYNACONF_LEXICAL_INDEX")):
                monkeypatch.delenv(name)
        monkeypatch.setattr(config, "_settings", None)  # read bundled default

        store, vec, lex = open_lmes_store(tmp_path / "lmes.db", dim=_DIM)
        try:
            assert isinstance(vec, SqliteVecIndex)
            assert isinstance(lex, FTS5Index)
            mem = _sync_call(store.find_memory, chunk_id("s1"))
            assert mem is None  # wired, empty, searchable
        finally:
            store.close()
            vec.close()
            lex.close()

    def test_lancedb_backend_via_env(self, tmp_path: Path) -> None:
        """DYNACONF_ overrides build both legs over the one Lance table."""
        import importlib.util
        import os

        if importlib.util.find_spec("lancedb") is None:
            if os.environ.get("MEM_CORE_REQUIRE_LANCEDB") == "1":
                pytest.fail("LanceDB is required by this test job")
            pytest.skip("Install the lancedb extra to exercise the real engine")

        from mem_core.config import reload_settings
        from mem_core.lexical.lancedb_lexical import LanceLexicalIndex
        from mem_core.vector.lancedb_index import LanceDBIndex

        os.environ["DYNACONF_VECTOR_INDEX__BACKEND"] = "lancedb"
        os.environ["DYNACONF_LEXICAL_INDEX__BACKEND"] = "lancedb"
        reload_settings()
        store = vec = lex = None
        try:
            store, vec, lex = open_lmes_store(tmp_path / "lmes.db", dim=_DIM)
            assert isinstance(vec, LanceDBIndex)
            assert isinstance(lex, LanceLexicalIndex)
            # The shared table carries both legs: ingest, then search text.
            adapter = LongMemEvalAdapter(store, vec, lex, CoreFakeEmbedder(dim=_DIM))
            adapter.ingest([_instance(answer_sids=["s2"])])
            hits = _sync_call(store.search_lexical, "color is blue", k=3)
            assert [h.memory_id for h in hits][:1] == [chunk_id("s2")]
            vec_hits = _sync_call(
                store.search_vectors,
                _sync_call(CoreFakeEmbedder(dim=_DIM).embed, [chunk_id("s2")])[0],
                k=3,
            )
            assert vec_hits
        finally:
            if store is not None:
                store.close()
            if vec is not None:
                vec.close()
            if lex is not None:
                lex.close()
            os.environ.pop("DYNACONF_VECTOR_INDEX__BACKEND", None)
            os.environ.pop("DYNACONF_LEXICAL_INDEX__BACKEND", None)
            reload_settings()
