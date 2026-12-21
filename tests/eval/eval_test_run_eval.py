"""Tests for eval.run_eval — harness runner + RESULTS.md output."""

from __future__ import annotations

import json
from collections.abc import Generator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from eval.fake_embedder import FakeEmbedder
from eval.qa_pairs import QAPair
from eval.room import Room
from eval.run_eval import (
    _MODEL_REGISTRY,
    _VARIANT_REGISTRY,
    _append_results,
    _format_per_ability,
    _ingest_corpus,
    _run_variant,
    main,
)
from eval.spatial_store import MemoryStore

from mem_core.types import Memory


def _count_data_rows(content: str) -> int:
    """Count data rows in RESULTS.md content (excluding header/separator)."""
    lines = content.strip().splitlines()
    return sum(
        1
        for line in lines
        if line.startswith("|") and "recall" not in line and "----" not in line
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _make_memory(
    room_id: str,
    content: str,
    idempotency_key: str,
    *,
    embedding: list[float] | None = None,
    counter: int = 0,
) -> Memory:
    """Build a Memory record for test insertion."""
    return Memory(
        memory_id=f"mem-{idempotency_key}-{counter}",
        project="test",
        topic_id=room_id,
        content=content,
        embedding=embedding or [],
        idempotency_key=idempotency_key,
        importance=1.0,
        event_from=_now(),
        event_to=None,
        created_at=_now(),
        source_uri="test://fixture",
        span="0-0",
        observed_at=_now(),
        embedding_model_id="test-model",
        category=None,
        subcategory=None,
        room_id=room_id,
    )


def _write_qa_fixture(path: Path, pairs: list[dict[str, Any]]) -> None:
    """Write QA pairs to a JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(pairs), encoding="utf-8")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def store() -> Generator[MemoryStore]:
    """In-memory store with default dim."""
    s = MemoryStore()
    yield s
    s.close()


@pytest.fixture
def provider() -> FakeEmbedder:
    """Fake embedding provider."""
    return FakeEmbedder()


@pytest.fixture
def qa_file(tmp_path: Path) -> Path:
    """Synthetic QA pairs file with 3 questions matching 3 corpus docs.

    Uses non-numeric corpus ids (conv-alpha, conv-beta, conv-gamma)
    so that recall > 0 proves honest id mapping, not rowid coincidence.
    """
    pairs = [
        {
            "question": "alpha content",
            "gold_answer": "alpha",
            "source_chunk_ids": ["conv-alpha"],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        },
        {
            "question": "beta content",
            "gold_answer": "beta",
            "source_chunk_ids": ["conv-beta"],
            "ability_tag": "temporal_reasoning",
            "answer_model_family": "any",
        },
        {
            "question": "gamma content",
            "gold_answer": "gamma",
            "source_chunk_ids": ["conv-gamma"],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        },
    ]
    p = tmp_path / "test_qa.json"
    _write_qa_fixture(p, pairs)
    return p


@pytest.fixture
def corpus_file(tmp_path: Path) -> Path:
    """Synthetic corpus file with 3 documents using non-numeric ids."""
    corpus = [
        {"id": "conv-alpha", "content": "alpha content"},
        {"id": "conv-beta", "content": "beta content"},
        {"id": "conv-gamma", "content": "gamma content"},
    ]
    p = tmp_path / "test_corpus.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(corpus), encoding="utf-8")
    return p


@pytest.fixture
def populated_store(provider: FakeEmbedder) -> Generator[MemoryStore]:
    """Store with 3 memories, each embedded from its content."""
    s = MemoryStore()
    s.upsert_room(
        Room(
            room_id="r1",
            name="TestRoom",
            centroid=None,
            entry_memory_id=None,
            visit_count=0,
            last_visited=None,
        )
    )
    contents = ["alpha content", "beta content", "gamma content"]
    embeddings = provider.embed(contents)
    for idx, (content, emb) in enumerate(zip(contents, embeddings)):
        mem = _make_memory(
            "r1", content, f"key-{content.split()[0]}", embedding=emb, counter=idx
        )
        s.append_memory(mem)
    yield s
    s.close()


@pytest.fixture
def results_file(tmp_path: Path) -> Path:
    """Fresh results file path for tests."""
    return tmp_path / "RESULTS.md"


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------


class TestModelRegistry:
    def test_fake_in_registry(self) -> None:
        assert "fake" in _MODEL_REGISTRY

    def test_real_models_in_registry(self) -> None:
        assert "all-MiniLM-L6-v2" in _MODEL_REGISTRY
        assert "snowflake-arctic-embed-m" in _MODEL_REGISTRY
        assert "mxbai-embed-large-v1" in _MODEL_REGISTRY

    def test_tuple_shape(self) -> None:
        """Registry values are (full_id, dim) tuples."""
        for key, val in _MODEL_REGISTRY.items():
            assert isinstance(val, tuple)
            assert len(val) == 2
            assert isinstance(val[0], str)
            assert isinstance(val[1], int)

    def test_full_ids(self) -> None:
        """Short names map to correct full sentence-transformers model ids."""
        assert _MODEL_REGISTRY["all-MiniLM-L6-v2"][0] == (
            "sentence-transformers/all-MiniLM-L6-v2"
        )
        assert _MODEL_REGISTRY["snowflake-arctic-embed-m"][0] == (
            "snowflake/snowflake-arctic-embed-m"
        )
        assert _MODEL_REGISTRY["mxbai-embed-large-v1"][0] == (
            "mixedbread-ai/mxbai-embed-large-v1"
        )

    def test_dims_correct(self) -> None:
        assert _MODEL_REGISTRY["all-MiniLM-L6-v2"][1] == 384
        assert _MODEL_REGISTRY["snowflake-arctic-embed-m"][1] == 768
        assert _MODEL_REGISTRY["mxbai-embed-large-v1"][1] == 1024

    def test_full_ids_resolve_in_sentence_transformers(self) -> None:
        """Each non-fake model id is a valid HF repo name format.

        sentence-transformers doesn't expose a list_supported_models()
        API; we validate repo-name format as the offline proxy.
        """
        for short_name, (full_id, _dim) in _MODEL_REGISTRY.items():
            if short_name == "fake":
                continue
            assert "/" in full_id, (
                f"{short_name} → {full_id!r} should be a HF repo name"
            )
            assert full_id.count("/") == 1, (
                f"{short_name} → {full_id!r} should be org/model format"
            )


# ---------------------------------------------------------------------------
# Variant registry
# ---------------------------------------------------------------------------


class TestVariantRegistry:
    def test_layer1_registered(self) -> None:
        assert "layer1" in _VARIANT_REGISTRY

    def test_layer1_is_class(self) -> None:
        assert isinstance(_VARIANT_REGISTRY["layer1"], type)


# ---------------------------------------------------------------------------
# _format_per_ability
# ---------------------------------------------------------------------------


class TestFormatPerAbility:
    def test_empty(self) -> None:
        assert _format_per_ability({}) == ""

    def test_single_ability(self) -> None:
        from eval.metrics import MetricReport

        report = MetricReport(
            recall=0.75,
            mrr=0.5,
            tokens_loaded=100,
            timings=[],
            write_costs={},
            per_ability={},
        )
        result = _format_per_ability({"information_extraction": report})
        assert "information_extraction: 0.7500" in result

    def test_multi_ability_no_pipes(self) -> None:
        """Multi-ability rows use ';' separator, not '|' (avoids table break)."""
        from eval.metrics import MetricReport

        r1 = MetricReport(
            recall=0.8,
            mrr=0.6,
            tokens_loaded=10,
            timings=[],
            write_costs={},
            per_ability={},
        )
        r2 = MetricReport(
            recall=0.9,
            mrr=0.7,
            tokens_loaded=10,
            timings=[],
            write_costs={},
            per_ability={},
        )
        result = _format_per_ability(
            {
                "information_extraction": r1,
                "temporal_reasoning": r2,
            }
        )
        assert ";" in result
        assert " | " not in result


# ---------------------------------------------------------------------------
# _append_results
# ---------------------------------------------------------------------------


class TestAppendResults:
    def test_creates_file_with_header(self, results_file: Path) -> None:
        """First append creates file with header + data row."""
        from eval.metrics import MetricReport

        report = MetricReport(
            recall=1.0,
            mrr=1.0,
            tokens_loaded=50,
            timings=[],
            write_costs={},
            per_ability={},
        )
        _append_results(
            results_file,
            model_id="fake",
            variant="layer1",
            dataset_tag="test",
            report=report,
            mean_latency=0.001,
        )

        content = results_file.read_text(encoding="utf-8")
        # Has header
        assert "recall@k" in content
        # Has separator
        assert "|------|" in content
        # Has data row with our values
        assert "| fake " in content
        assert "| layer1 " in content
        assert "| test " in content
        assert "| 1.0000 " in content

    def test_appends_second_row(self, results_file: Path) -> None:
        """Second append adds a row without duplicating header."""
        from eval.metrics import MetricReport

        report = MetricReport(
            recall=1.0,
            mrr=1.0,
            tokens_loaded=50,
            timings=[],
            write_costs={},
            per_ability={},
        )
        _append_results(
            results_file,
            model_id="fake",
            variant="layer1",
            dataset_tag="test",
            report=report,
            mean_latency=0.001,
        )
        report2 = MetricReport(
            recall=0.5,
            mrr=0.5,
            tokens_loaded=25,
            timings=[],
            write_costs={},
            per_ability={},
        )
        _append_results(
            results_file,
            model_id="fake",
            variant="layer1",
            dataset_tag="test2",
            report=report2,
            mean_latency=0.002,
        )

        lines = results_file.read_text(encoding="utf-8").strip().splitlines()
        # Count data rows (lines starting with |, excluding header/separator)
        data_rows = [
            line
            for line in lines
            if line.startswith("|") and "recall" not in line and "----" not in line
        ]
        assert len(data_rows) == 2

    def test_includes_per_ability(self, results_file: Path) -> None:
        """Per-ability breakdown appears in the row."""
        from eval.metrics import MetricReport

        inner = MetricReport(
            recall=0.8,
            mrr=0.6,
            tokens_loaded=10,
            timings=[],
            write_costs={},
            per_ability={},
        )
        report = MetricReport(
            recall=0.8,
            mrr=0.6,
            tokens_loaded=10,
            timings=[],
            write_costs={},
            per_ability={"information_extraction": inner},
        )
        _append_results(
            results_file,
            model_id="fake",
            variant="layer1",
            dataset_tag="test",
            report=report,
            mean_latency=0.001,
        )
        content = results_file.read_text(encoding="utf-8")
        assert "information_extraction: 0.8000" in content


# ---------------------------------------------------------------------------
# _ingest_corpus
# ---------------------------------------------------------------------------


class TestIngestCorpus:
    def test_loads_and_stores(self, provider: FakeEmbedder, tmp_path: Path) -> None:
        """Corpus records are embedded and stored in the eval room."""
        corpus = [
            {"id": "c1", "content": "hello world"},
            {"id": "c2", "content": "goodbye world"},
        ]
        corpus_path = tmp_path / "corpus.json"
        corpus_path.write_text(json.dumps(corpus), encoding="utf-8")

        store = MemoryStore()
        try:
            id_map = _ingest_corpus(corpus_path, provider, store, model_id="fake")
            assert store.memory_count() == 2
            assert store.memory_count(room_id="eval") == 2
            # id_map maps corpus ids → store-assigned memory ids
            assert len(id_map) == 2
            assert "c1" in id_map
            assert "c2" in id_map
            # Store ids are numeric rowids, distinct from corpus ids
        finally:
            store.close()

    def test_idempotent_reingest(self, provider: FakeEmbedder, tmp_path: Path) -> None:
        """Re-ingesting the same corpus does not duplicate memories."""
        corpus = [{"id": "c1", "content": "hello world"}]
        corpus_path = tmp_path / "corpus.json"
        corpus_path.write_text(json.dumps(corpus), encoding="utf-8")

        store = MemoryStore()
        try:
            id_map1 = _ingest_corpus(corpus_path, provider, store, model_id="fake")
            id_map2 = _ingest_corpus(corpus_path, provider, store, model_id="fake")
            assert store.memory_count() == 1
            # Both calls return the same store id (idempotent)
            assert id_map1["c1"] == id_map2["c1"]
        finally:
            store.close()


# ---------------------------------------------------------------------------
# _run_variant
# ---------------------------------------------------------------------------


class TestRunVariant:
    def test_returns_report(
        self,
        populated_store: MemoryStore,
        provider: FakeEmbedder,
        results_file: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """_run_variant returns a MetricReport with expected metrics."""
        import eval.run_eval as runner_mod

        monkeypatch.setattr(runner_mod, "RESULTS_PATH", results_file)

        qa: list[QAPair] = [
            {
                "question": "alpha content",
                "gold_answer": "alpha",
                "source_chunk_ids": ["chunk-alpha"],
                "ability_tag": "information_extraction",
                "answer_model_family": "any",
            },
        ]

        report = _run_variant(
            provider,
            populated_store,
            "layer1",
            "test",
            qa,
            k=3,
        )

        assert report.recall >= 0.0  # always valid
        assert isinstance(report.timings, list)
        assert len(report.timings) == 1

    def test_unknown_variant_raises(
        self,
        populated_store: MemoryStore,
        provider: FakeEmbedder,
    ) -> None:
        with pytest.raises(ValueError, match="unknown variant"):
            _run_variant(
                provider,
                populated_store,
                "nonexistent",
                "test",
                [],
                k=3,
            )

    def test_writes_results_file(
        self,
        populated_store: MemoryStore,
        provider: FakeEmbedder,
        results_file: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import eval.run_eval as runner_mod

        monkeypatch.setattr(runner_mod, "RESULTS_PATH", results_file)

        qa: list[QAPair] = [
            {
                "question": "alpha content",
                "gold_answer": "alpha",
                "source_chunk_ids": ["chunk-alpha"],
                "ability_tag": "information_extraction",
                "answer_model_family": "any",
            },
        ]
        _run_variant(provider, populated_store, "layer1", "test", qa, k=3)
        assert results_file.exists()
        assert "layer1" in results_file.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# main — CLI
# ---------------------------------------------------------------------------


class TestMainCLI:
    def test_single_variant_with_corpus(
        self,
        qa_file: Path,
        corpus_file: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Single variant run with corpus returns 0 and writes RESULTS.md."""
        import eval.run_eval as runner_mod

        results_path = tmp_path / "RESULTS.md"
        monkeypatch.setattr(runner_mod, "RESULTS_PATH", results_path)

        exit_code = main(
            [
                "--model",
                "fake",
                "--variant",
                "layer1",
                "--dataset",
                str(qa_file),
                "--corpus",
                str(corpus_file),
            ]
        )
        assert exit_code == 0
        assert results_path.exists()

    def test_e2e_recall_nonzero(
        self,
        qa_file: Path,
        corpus_file: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Full CLI with corpus produces recall > 0."""
        import eval.run_eval as runner_mod

        results_path = tmp_path / "RESULTS.md"
        monkeypatch.setattr(runner_mod, "RESULTS_PATH", results_path)

        exit_code = main(
            [
                "--model",
                "fake",
                "--variant",
                "layer1",
                "--dataset",
                str(qa_file),
                "--corpus",
                str(corpus_file),
            ]
        )
        assert exit_code == 0

        content = results_path.read_text(encoding="utf-8")
        # Parse recall from the data row
        data_rows = [
            line
            for line in content.strip().splitlines()
            if line.startswith("|") and "recall" not in line and "----" not in line
        ]
        assert len(data_rows) == 1
        # Recall column is the 5th cell (after date, model_id, variant, dataset_tag)
        cells = [c.strip() for c in data_rows[0].split("|") if c.strip()]
        recall_val = float(cells[4])  # recall@k column
        assert recall_val > 0.0, f"recall should be > 0, got {recall_val}"

    def test_e2e_tokens_loaded_nonzero(
        self,
        qa_file: Path,
        corpus_file: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Regression: tokens_loaded > 0 through main() with conv-* ids.

        content_lookup receives post-translation corpus ids; it must
        forward-map them back to store ids (sqlite rowids) before calling
        find_memory, otherwise tokens_loaded silently reads 0.
        """
        import eval.run_eval as runner_mod

        results_path = tmp_path / "RESULTS.md"
        monkeypatch.setattr(runner_mod, "RESULTS_PATH", results_path)

        exit_code = main(
            [
                "--model",
                "fake",
                "--variant",
                "layer1",
                "--dataset",
                str(qa_file),
                "--corpus",
                str(corpus_file),
            ]
        )
        assert exit_code == 0

        content = results_path.read_text(encoding="utf-8")
        data_rows = [
            line
            for line in content.strip().splitlines()
            if line.startswith("|") and "recall" not in line and "----" not in line
        ]
        assert len(data_rows) == 1
        cells = [c.strip() for c in data_rows[0].split("|") if c.strip()]
        tokens_val = int(cells[6])  # tokens_loaded column
        assert tokens_val > 0, f"tokens_loaded should be > 0, got {tokens_val}"

    def test_two_variants_gate_pass(
        self,
        qa_file: Path,
        corpus_file: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Two identical variants → gate passes (equal recall)."""
        import eval.run_eval as runner_mod

        results_path = tmp_path / "RESULTS.md"
        monkeypatch.setattr(runner_mod, "RESULTS_PATH", results_path)

        exit_code = main(
            [
                "--model",
                "fake",
                "--variant",
                "layer1",
                "--variant",
                "layer1",
                "--dataset",
                str(qa_file),
                "--corpus",
                str(corpus_file),
            ]
        )
        assert exit_code == 0

    def test_two_variants_gate_fail_e2e(
        self,
        qa_file: Path,
        corpus_file: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Second variant with lower recall → gate fails, exit code 1.

        Uses mock _run_variant to control recall values, verifying
        the real CLI gate comparison logic.
        """
        import eval.run_eval as runner_mod
        from eval.metrics import MetricReport

        results_path = tmp_path / "RESULTS.md"
        monkeypatch.setattr(runner_mod, "RESULTS_PATH", results_path)

        call_count = 0
        original_run = runner_mod._run_variant

        def mock_run(*args: object, **kwargs: object) -> MetricReport:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return MetricReport(
                    recall=1.0,
                    mrr=1.0,
                    tokens_loaded=0,
                    timings=[],
                    write_costs={},
                    per_ability={},
                )
            else:
                return MetricReport(
                    recall=0.3,
                    mrr=0.2,
                    tokens_loaded=0,
                    timings=[],
                    write_costs={},
                    per_ability={},
                )

        runner_mod._run_variant = mock_run  # type: ignore[assignment]
        try:
            exit_code = main(
                [
                    "--model",
                    "fake",
                    "--variant",
                    "layer1",
                    "--variant",
                    "layer1",
                    "--dataset",
                    str(qa_file),
                    "--corpus",
                    str(corpus_file),
                ]
            )
            assert exit_code == 1  # gate: FAIL (new < baseline)
        finally:
            runner_mod._run_variant = original_run

    def test_unknown_model(self, tmp_path: Path) -> None:
        """Unknown model name returns exit code 2."""
        qa = tmp_path / "qa.json"
        qa.write_text("[]", encoding="utf-8")
        corpus = tmp_path / "corpus.json"
        corpus.write_text("[]", encoding="utf-8")

        exit_code = main(
            [
                "--model",
                "nonexistent-model",
                "--variant",
                "layer1",
                "--dataset",
                str(qa),
                "--corpus",
                str(corpus),
            ]
        )
        assert exit_code == 2

    def test_unknown_variant(self, tmp_path: Path) -> None:
        """Unknown variant returns exit code 2."""
        qa = tmp_path / "qa.json"
        qa.write_text("[]", encoding="utf-8")
        corpus = tmp_path / "corpus.json"
        corpus.write_text("[]", encoding="utf-8")

        exit_code = main(
            [
                "--model",
                "fake",
                "--variant",
                "nonexistent-variant",
                "--dataset",
                str(qa),
                "--corpus",
                str(corpus),
            ]
        )
        assert exit_code == 2

    def test_too_many_variants(self, tmp_path: Path) -> None:
        """More than 2 variants triggers parser error (SystemExit)."""
        qa = tmp_path / "qa.json"
        qa.write_text("[]", encoding="utf-8")
        corpus = tmp_path / "corpus.json"
        corpus.write_text("[]", encoding="utf-8")

        with pytest.raises(SystemExit):
            main(
                [
                    "--model",
                    "fake",
                    "--variant",
                    "layer1",
                    "--variant",
                    "layer1",
                    "--variant",
                    "layer1",
                    "--dataset",
                    str(qa),
                    "--corpus",
                    str(corpus),
                ]
            )

    def test_results_append_on_two_variants(
        self,
        qa_file: Path,
        corpus_file: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Two variants produce exactly 2 data rows in RESULTS.md."""
        import eval.run_eval as runner_mod

        results_path = tmp_path / "RESULTS.md"
        monkeypatch.setattr(runner_mod, "RESULTS_PATH", results_path)

        main(
            [
                "--model",
                "fake",
                "--variant",
                "layer1",
                "--variant",
                "layer1",
                "--dataset",
                str(qa_file),
                "--corpus",
                str(corpus_file),
            ]
        )

        content = results_path.read_text(encoding="utf-8")
        data_rows = [
            line
            for line in content.strip().splitlines()
            if line.startswith("|") and "recall" not in line and "----" not in line
        ]
        assert len(data_rows) == 2

    def test_comparison_variant_error(
        self,
        qa_file: Path,
        corpus_file: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Second variant raises ValueError → exit code 2."""
        import eval.run_eval as runner_mod
        from eval.metrics import MetricReport

        results_path = tmp_path / "RESULTS.md"
        monkeypatch.setattr(runner_mod, "RESULTS_PATH", results_path)

        call_count = 0
        original_run = runner_mod._run_variant

        def mock_run2(*args: object, **kwargs: object) -> MetricReport:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return MetricReport(
                    recall=1.0,
                    mrr=1.0,
                    tokens_loaded=0,
                    timings=[],
                    write_costs={},
                    per_ability={},
                )
            raise ValueError("unknown variant 'broken'")

        runner_mod._run_variant = mock_run2  # type: ignore[assignment]
        try:
            exit_code = main(
                [
                    "--model",
                    "fake",
                    "--variant",
                    "layer1",
                    "--variant",
                    "layer1",
                    "--dataset",
                    str(qa_file),
                    "--corpus",
                    str(corpus_file),
                ]
            )
            assert exit_code == 2
        finally:
            runner_mod._run_variant = original_run

    def test_default_k(
        self,
        qa_file: Path,
        corpus_file: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Default k from metrics.DEFAULT_K is used when --k is not specified."""
        import eval.run_eval as runner_mod
        from eval.metrics import DEFAULT_K

        results_path = tmp_path / "RESULTS.md"
        monkeypatch.setattr(runner_mod, "RESULTS_PATH", results_path)

        exit_code = main(
            [
                "--model",
                "fake",
                "--variant",
                "layer1",
                "--dataset",
                str(qa_file),
                "--corpus",
                str(corpus_file),
            ]
        )
        assert exit_code == 0
        assert DEFAULT_K == 3  # sanity: DEFAULT_K is still 3


# ---------------------------------------------------------------------------
# Stratification + comparison section (segment 0.16)
# ---------------------------------------------------------------------------


class TestStratifyByFamily:
    def test_groups_by_family_sorted(self) -> None:
        """Pairs group by answer_model_family; keys sorted."""
        from eval.run_eval import _stratify_by_family

        pairs: list[QAPair] = [
            {
                "question": "q1",
                "gold_answer": "a",
                "source_chunk_ids": ["c1"],
                "ability_tag": "information_extraction",
                "answer_model_family": "glm-5.3",
            },
            {
                "question": "q2",
                "gold_answer": "a",
                "source_chunk_ids": ["c2"],
                "ability_tag": "information_extraction",
                "answer_model_family": "glm-5.2",
            },
            {
                "question": "q3",
                "gold_answer": "a",
                "source_chunk_ids": ["c3"],
                "ability_tag": "temporal_reasoning",
                "answer_model_family": "glm-5.2",
            },
        ]
        groups = _stratify_by_family(pairs)
        assert list(groups.keys()) == ["glm-5.2", "glm-5.3"]
        assert [p["question"] for p in groups["glm-5.2"]] == ["q2", "q3"]
        assert [p["question"] for p in groups["glm-5.3"]] == ["q1"]

    def test_empty(self) -> None:
        from eval.run_eval import _stratify_by_family

        assert _stratify_by_family([]) == {}


class TestComparisonSection:
    def test_section_then_family_rows(
        self, results_file: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Heading + placement line + table header, then per-family rows."""
        import eval.run_eval as runner_mod
        from eval.metrics import MetricReport
        from eval.run_eval import FamilyReport, PlacementCost

        monkeypatch.setattr(runner_mod, "RESULTS_PATH", results_file)

        runner_mod._append_comparison_section(
            results_file,
            model_id="fake",
            dataset_tag="test",
            k=3,
            placement=PlacementCost(time_s=0.5, memories_placed=105, rooms_assigned=7),
        )
        inner = MetricReport(
            recall=0.9,
            mrr=0.8,
            tokens_loaded=40,
            timings=[],
            write_costs={},
            per_ability={},
        )
        runner_mod._append_comparison_row(
            results_file,
            model_id="fake",
            variant="layer1",
            family_report=FamilyReport(
                family="glm-5.2", report=inner, n_pairs=13, mean_latency=0.01
            ),
        )

        content = results_file.read_text(encoding="utf-8")
        assert content.startswith("\n## Embedding model comparison")
        assert "PARKED 0.10" in content
        assert "memories_placed: 105" in content
        assert "rooms_assigned: 7" in content
        assert "| model_id | variant | answer_model_family |" in content
        assert "| fake | layer1 | glm-5.2 | 13 | 0.9000 | 0.8000 | 40 |" in content


class TestMeasurePlacement:
    def test_measures_place_all(
        self,
        provider: FakeEmbedder,
        corpus_file: Path,
    ) -> None:
        """Placement measurement counts memories and rooms, times place_all."""
        from eval.run_eval import _measure_placement

        cost = _measure_placement(corpus_file, provider, dim=384)
        assert cost.memories_placed == 3
        assert cost.rooms_assigned >= 1
        assert cost.time_s >= 0.0


class TestStratifyCLI:
    def test_stratify_writes_section_and_rows(
        self,
        qa_file: Path,
        corpus_file: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """--stratify writes the comparison section + per-family rows."""
        import eval.run_eval as runner_mod

        results_path = tmp_path / "RESULTS.md"
        monkeypatch.setattr(runner_mod, "RESULTS_PATH", results_path)

        exit_code = main(
            [
                "--model",
                "fake",
                "--variant",
                "layer1",
                "--stratify",
                "--dataset",
                str(qa_file),
                "--corpus",
                str(corpus_file),
            ]
        )
        assert exit_code == 0
        content = results_path.read_text(encoding="utf-8")
        assert "## Embedding model comparison" in content
        # 3 QA pairs all in family "any" → one family row + one overall row
        data_rows = [
            line
            for line in content.strip().splitlines()
            if line.startswith("|")
            and "recall@k|" not in line.replace(" ", "")
            and "----" not in line
        ]
        assert len(data_rows) == 2
        family_rows = [r for r in data_rows if "| any |" in r]
        assert len(family_rows) == 1
        assert "| fake | layer1 | any | 3 |" in family_rows[0]

    def test_stratify_allows_many_variants(
        self,
        qa_file: Path,
        corpus_file: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """--stratify lifts the 2-variant cap (comparison mode)."""
        import eval.run_eval as runner_mod

        results_path = tmp_path / "RESULTS.md"
        monkeypatch.setattr(runner_mod, "RESULTS_PATH", results_path)

        exit_code = main(
            [
                "--model",
                "fake",
                "--variant",
                "layer1",
                "--variant",
                "layer2",
                "--variant",
                "layer3",
                "--stratify",
                "--dataset",
                str(qa_file),
                "--corpus",
                str(corpus_file),
            ]
        )
        assert exit_code == 0
        content = results_path.read_text(encoding="utf-8")
        for variant in ("layer1", "layer2", "layer3"):
            assert f"| fake | {variant} |" in content

    def test_stratify_multi_family_rows(
        self,
        corpus_file: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Two families produce two family rows for one variant."""
        import eval.run_eval as runner_mod

        results_path = tmp_path / "RESULTS.md"
        monkeypatch.setattr(runner_mod, "RESULTS_PATH", results_path)

        qa_path = tmp_path / "test_qa_multi.json"
        _write_qa_fixture(
            qa_path,
            [
                {
                    "question": "alpha content",
                    "gold_answer": "alpha",
                    "source_chunk_ids": ["conv-alpha"],
                    "ability_tag": "information_extraction",
                    "answer_model_family": "glm-5.2",
                },
                {
                    "question": "beta content",
                    "gold_answer": "beta",
                    "source_chunk_ids": ["conv-beta"],
                    "ability_tag": "temporal_reasoning",
                    "answer_model_family": "glm-5.3",
                },
            ],
        )
        exit_code = main(
            [
                "--model",
                "fake",
                "--variant",
                "layer1",
                "--stratify",
                "--dataset",
                str(qa_path),
                "--corpus",
                str(corpus_file),
            ]
        )
        assert exit_code == 0
        content = results_path.read_text(encoding="utf-8")
        assert "| fake | layer1 | glm-5.2 | 1 |" in content
        assert "| fake | layer1 | glm-5.3 | 1 |" in content


class TestDefaultModelPin:
    def test_default_model_value(self) -> None:
        """The pinned default is the evidence-backed mxbai 1024d model."""
        from eval.run_eval import DEFAULT_MODEL

        assert DEFAULT_MODEL == "mxbai-embed-large-v1"

    def test_default_model_in_registry(self) -> None:
        """DEFAULT_MODEL resolves in _MODEL_REGISTRY at 1024d."""
        from eval.run_eval import DEFAULT_MODEL

        assert _MODEL_REGISTRY[DEFAULT_MODEL] == (
            "mixedbread-ai/mxbai-embed-large-v1",
            1024,
        )

    def test_main_uses_default_model(
        self,
        qa_file: Path,
        corpus_file: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Omitting --model uses DEFAULT_MODEL (monkeypatched to fake)."""
        import eval.run_eval as runner_mod

        results_path = tmp_path / "RESULTS.md"
        monkeypatch.setattr(runner_mod, "RESULTS_PATH", results_path)
        monkeypatch.setattr(runner_mod, "DEFAULT_MODEL", "fake")

        exit_code = main(
            [
                "--variant",
                "layer1",
                "--dataset",
                str(qa_file),
                "--corpus",
                str(corpus_file),
            ]
        )
        assert exit_code == 0
        content = results_path.read_text(encoding="utf-8")
        assert "| fake " in content


class TestLayer3RerankerWiring:
    def test_real_provider_gets_st_reranker(
        self,
        store: MemoryStore,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """layer3 + ST provider wires the real reranker automatically."""
        pytest.importorskip("sentence_transformers")
        import eval.run_eval as runner_mod
        from eval.layer3 import SentenceTransformersReranker

        from mem_core.embedding.sentence_transformers_provider import (
            SentenceTransformersProvider,
        )

        monkeypatch.setattr(runner_mod, "RESULTS_PATH", tmp_path / "RESULTS.md")

        captured: dict[str, object] = {}

        class Capture:
            def __init__(
                self, provider: object, st: object, reranker: object = None, *, k: int
            ) -> None:
                captured["reranker"] = reranker
                captured["k"] = k

        monkeypatch.setitem(runner_mod._VARIANT_REGISTRY, "layer3", Capture)

        real_provider = SentenceTransformersProvider(
            cache_dir=str(
                Path.home() / ".cache" / "mem-core" / "sentence-transformers"
            ),
        )
        from eval.metrics import MetricReport

        baseline = MetricReport(
            recall=0.0,
            mrr=0.0,
            tokens_loaded=0,
            timings=[],
            write_costs={},
            per_ability={},
        )
        monkeypatch.setattr(
            runner_mod,
            "batch_eval",
            lambda *args, **kwargs: baseline,
        )

        _run_variant(real_provider, store, "layer3", "test", [], k=3)
        assert captured["reranker"] is not None
        assert isinstance(captured["reranker"], SentenceTransformersReranker)

    def test_fake_provider_keeps_fake_reranker(
        self,
        store: MemoryStore,
        provider: FakeEmbedder,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """layer3 + FakeEmbedder keeps the FakeReranker default (no reranker arg)."""
        import eval.run_eval as runner_mod

        captured: dict[str, object] = {}
        monkeypatch.setattr(runner_mod, "RESULTS_PATH", tmp_path / "RESULTS.md")

        class Capture:
            def __init__(
                self, provider: object, st: object, reranker: object = None, *, k: int
            ) -> None:
                captured["reranker"] = reranker

        monkeypatch.setitem(runner_mod._VARIANT_REGISTRY, "layer3", Capture)
        from eval.metrics import MetricReport

        monkeypatch.setattr(
            runner_mod,
            "batch_eval",
            lambda *args, **kwargs: MetricReport(
                recall=0.0,
                mrr=0.0,
                tokens_loaded=0,
                timings=[],
                write_costs={},
                per_ability={},
            ),
        )

        _run_variant(provider, store, "layer3", "test", [], k=3)
        assert captured["reranker"] is None  # ctor default → FakeReranker


# ---------------------------------------------------------------------------
# Core variants — mem_core LocalSearch (hybrid / +as-of), segment 2.5.1
# ---------------------------------------------------------------------------


def _temporal_corpus_file(tmp_path: Path) -> Path:
    """Corpus with event_from fields: one pre-question, one post-question doc."""
    corpus = [
        {
            "id": "conv-alpha",
            "content": "alpha content",
            "event_from": "2024-01-01T00:00",
        },
        {
            "id": "conv-future",
            "content": "future content",
            "event_from": "2024-12-01T00:00",
        },
    ]
    path = tmp_path / "temporal_corpus.json"
    path.write_text(json.dumps(corpus), encoding="utf-8")
    return path


def _gold_after_question_qa_file(tmp_path: Path) -> Path:
    """QA pair whose gold doc is dated AFTER the question's as_of."""
    pairs = [
        {
            "question": "future content",
            "gold_answer": "future",
            "source_chunk_ids": ["conv-future"],
            "ability_tag": "temporal_reasoning",
            "answer_model_family": "lmes",
        },
    ]
    path = tmp_path / "qa.json"
    path.write_text(json.dumps(pairs), encoding="utf-8")
    return path


def _as_of_sidecar_file(tmp_path: Path, entries: list[str]) -> Path:
    path = tmp_path / "as_of.json"
    path.write_text(json.dumps(entries), encoding="utf-8")
    return path


class TestCoreVariantsCLI:
    """hybrid / +as-of flow through main() — fake-embedder smoke only."""

    def test_gate_hybrid_vs_as_of_gold_after_question(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """+as_of drops the post-question gold → gate FAIL (exit 1).

        The gold doc (conv-future, event_from 2024-12) is retrievable
        by hybrid (k=3, two docs) but filtered by as_of=2024-06.
        """
        import eval.run_eval as runner_mod

        results_path = tmp_path / "RESULTS.md"
        monkeypatch.setattr(runner_mod, "RESULTS_PATH", results_path)

        exit_code = main(
            [
                "--model",
                "fake",
                "--variant",
                "hybrid",
                "--variant",
                "+as-of",
                "--as-of",
                str(_as_of_sidecar_file(tmp_path, ["2024-06-01T00:00"])),
                "--dataset",
                str(_gold_after_question_qa_file(tmp_path)),
                "--corpus",
                str(_temporal_corpus_file(tmp_path)),
            ]
        )
        assert exit_code == 1  # gate FAIL: +as-of recall < hybrid recall

        content = results_path.read_text(encoding="utf-8")
        data_rows = [
            line
            for line in content.strip().splitlines()
            if line.startswith("|") and "recall" not in line and "----" not in line
        ]
        assert len(data_rows) == 2
        recalls = [float(line.split("|")[5].strip()) for line in data_rows]
        assert recalls[0] == 1.0  # hybrid: gold found
        assert recalls[1] == 0.0  # +as-of: post-question gold filtered

    def test_single_plus_as_of_exit_zero(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import eval.run_eval as runner_mod

        results_path = tmp_path / "RESULTS.md"
        monkeypatch.setattr(runner_mod, "RESULTS_PATH", results_path)

        exit_code = main(
            [
                "--model",
                "fake",
                "--variant",
                "+as-of",
                "--as-of",
                str(_as_of_sidecar_file(tmp_path, ["2024-06-01T00:00"])),
                "--dataset",
                str(_gold_after_question_qa_file(tmp_path)),
                "--corpus",
                str(_temporal_corpus_file(tmp_path)),
            ]
        )
        assert exit_code == 0
        assert "+as-of" in results_path.read_text(encoding="utf-8")

    def test_null_event_from_never_filtered(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Corpus without event_from: NULL event_from is never filtered →
        hybrid == +as-of on recall → gate PASS (new >= baseline)."""
        import eval.run_eval as runner_mod

        results_path = tmp_path / "RESULTS.md"
        monkeypatch.setattr(runner_mod, "RESULTS_PATH", results_path)

        # Corpus WITHOUT event_from fields (plain layer-style corpus).
        plain_corpus = tmp_path / "plain_corpus.json"
        plain_corpus.write_text(
            json.dumps(
                [
                    {"id": "conv-future", "content": "future content"},
                    {"id": "conv-alpha", "content": "alpha content"},
                ]
            ),
            encoding="utf-8",
        )

        exit_code = main(
            [
                "--model",
                "fake",
                "--variant",
                "hybrid",
                "--variant",
                "+as-of",
                "--as-of",
                str(_as_of_sidecar_file(tmp_path, ["2024-06-01T00:00"])),
                "--dataset",
                str(_gold_after_question_qa_file(tmp_path)),
                "--corpus",
                str(plain_corpus),
            ]
        )
        assert exit_code == 0

    def test_as_of_variant_requires_sidecar(self, tmp_path: Path) -> None:
        exit_code = main(
            [
                "--model",
                "fake",
                "--variant",
                "+as-of",
                "--dataset",
                str(_gold_after_question_qa_file(tmp_path)),
                "--corpus",
                str(_temporal_corpus_file(tmp_path)),
            ]
        )
        assert exit_code == 2

    def test_as_of_flag_without_core_variant_rejected(self, tmp_path: Path) -> None:
        exit_code = main(
            [
                "--model",
                "fake",
                "--variant",
                "layer1",
                "--as-of",
                str(_as_of_sidecar_file(tmp_path, ["2024-06-01T00:00"])),
                "--dataset",
                str(_gold_after_question_qa_file(tmp_path)),
                "--corpus",
                str(_temporal_corpus_file(tmp_path)),
            ]
        )
        assert exit_code == 2

    def test_mixing_core_and_layer_variants_rejected(self, tmp_path: Path) -> None:
        exit_code = main(
            [
                "--model",
                "fake",
                "--variant",
                "hybrid",
                "--variant",
                "layer1",
                "--as-of",
                str(_as_of_sidecar_file(tmp_path, ["2024-06-01T00:00"])),
                "--dataset",
                str(_gold_after_question_qa_file(tmp_path)),
                "--corpus",
                str(_temporal_corpus_file(tmp_path)),
            ]
        )
        assert exit_code == 2

    def test_stratify_with_core_variants_rejected(self, tmp_path: Path) -> None:
        exit_code = main(
            [
                "--model",
                "fake",
                "--variant",
                "hybrid",
                "--stratify",
                "--as-of",
                str(_as_of_sidecar_file(tmp_path, ["2024-06-01T00:00"])),
                "--dataset",
                str(_gold_after_question_qa_file(tmp_path)),
                "--corpus",
                str(_temporal_corpus_file(tmp_path)),
            ]
        )
        assert exit_code == 2

    def test_misaligned_sidecar_rejected(self, tmp_path: Path) -> None:
        # Sidecar has 2 entries for 1 QA pair.
        exit_code = main(
            [
                "--model",
                "fake",
                "--variant",
                "+as-of",
                "--as-of",
                str(
                    _as_of_sidecar_file(
                        tmp_path, ["2024-06-01T00:00", "2024-07-01T00:00"]
                    )
                ),
                "--dataset",
                str(_gold_after_question_qa_file(tmp_path)),
                "--corpus",
                str(_temporal_corpus_file(tmp_path)),
            ]
        )
        assert exit_code == 2


class TestAsOfSidecarLoader:
    """_load_as_of_sidecar — index-aligned join."""

    def test_aligned_sidecar_maps_questions(self, tmp_path: Path) -> None:
        from eval.run_eval import _load_as_of_sidecar

        pairs: list[QAPair] = [
            {
                "question": "q one",
                "gold_answer": "a",
                "source_chunk_ids": ["c1"],
                "ability_tag": "information_extraction",
                "answer_model_family": "lmes",
            },
            {
                "question": "q two",
                "gold_answer": "b",
                "source_chunk_ids": ["c2"],
                "ability_tag": "information_extraction",
                "answer_model_family": "lmes",
            },
        ]
        sidecar = _as_of_sidecar_file(
            tmp_path, ["2024-01-01T00:00", "2024-02-01T00:00"]
        )
        as_of_map = _load_as_of_sidecar(sidecar, pairs)
        assert as_of_map == {
            "q one": "2024-01-01T00:00",
            "q two": "2024-02-01T00:00",
        }

    def test_length_mismatch_raises(self, tmp_path: Path) -> None:
        from eval.run_eval import _load_as_of_sidecar

        pairs: list[QAPair] = [
            {
                "question": "q one",
                "gold_answer": "a",
                "source_chunk_ids": ["c1"],
                "ability_tag": "information_extraction",
                "answer_model_family": "lmes",
            },
        ]
        sidecar = _as_of_sidecar_file(tmp_path, ["2024-01-01T00:00", "extra"])
        with pytest.raises(ValueError, match="index-aligned"):
            _load_as_of_sidecar(sidecar, pairs)

    def test_empty_entry_raises(self, tmp_path: Path) -> None:
        from eval.run_eval import _load_as_of_sidecar

        pairs: list[QAPair] = [
            {
                "question": "q one",
                "gold_answer": "a",
                "source_chunk_ids": ["c1"],
                "ability_tag": "information_extraction",
                "answer_model_family": "lmes",
            },
        ]
        sidecar = _as_of_sidecar_file(tmp_path, [""])
        with pytest.raises(ValueError, match="non-empty ISO"):
            _load_as_of_sidecar(sidecar, pairs)


# ---------------------------------------------------------------------------
# Retrieval backend switch (plan 2026-12-19 L4)
# ---------------------------------------------------------------------------


class TestBackendSwitch:
    """``--backend`` drives the production build_store legs via DYNACONF_."""

    def test_lancedb_backend_rejected_for_layer_variants(
        self, qa_file: Path, corpus_file: Path
    ) -> None:
        """Layer variants run on the spatial harness — other backends error."""
        exit_code = main(
            [
                "--model",
                "fake",
                "--variant",
                "layer1",
                "--backend",
                "lancedb",
                "--dataset",
                str(qa_file),
                "--corpus",
                str(corpus_file),
            ]
        )
        assert exit_code == 2

    def test_backend_override_sets_and_restores_env(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The override sets both legs, reloads settings, and restores the env."""
        import os

        import eval.run_eval as runner_mod

        from mem_core.config import get_settings, reload_settings

        monkeypatch.delenv("DYNACONF_VECTOR_INDEX__BACKEND", raising=False)
        monkeypatch.delenv("DYNACONF_LEXICAL_INDEX__BACKEND", raising=False)
        reload_settings()
        # The shipped default is sqlite_vec + fts5 for both legs (plan §11).
        assert get_settings().vector_index.backend == "sqlite_vec"
        assert get_settings().lexical_index.backend == "fts5"

        # Override to the Lance opt-in; the STORE and both legs move
        # together (plan 2026-12-21 §2.2: the Lance engine requires
        # store='lance') and the env is restored on exit.
        with runner_mod._backend_override("lancedb"):
            assert os.environ["DYNACONF_VECTOR_INDEX__STORE"] == "lance"
            assert os.environ["DYNACONF_VECTOR_INDEX__BACKEND"] == "lancedb"
            assert os.environ["DYNACONF_LEXICAL_INDEX__BACKEND"] == "lancedb"
            assert get_settings().vector_index.store == "lance"
            assert get_settings().vector_index.backend == "lancedb"
            assert get_settings().lexical_index.backend == "lancedb"

        assert "DYNACONF_VECTOR_INDEX__STORE" not in os.environ
        assert "DYNACONF_VECTOR_INDEX__BACKEND" not in os.environ
        assert get_settings().vector_index.store == "sqlite"
        assert get_settings().vector_index.backend == "sqlite_vec"
        assert get_settings().lexical_index.backend == "fts5"

    def test_core_variant_runs_under_sqlite_backend(
        self,
        qa_file: Path,
        corpus_file: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Default backend: the core-variant flow runs the shipped default (exit 0)."""
        import eval.run_eval as runner_mod

        monkeypatch.setattr(runner_mod, "RESULTS_PATH", tmp_path / "RESULTS.md")
        exit_code = main(
            [
                "--model",
                "fake",
                "--variant",
                "hybrid",
                "--dataset",
                str(qa_file),
                "--corpus",
                str(corpus_file),
            ]
        )
        assert exit_code == 0

    def test_core_variant_runs_under_lancedb_backend(
        self,
        qa_file: Path,
        corpus_file: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``--backend lancedb`` builds both legs through build_store (exit 0)."""
        import importlib.util
        import os

        if importlib.util.find_spec("lancedb") is None:
            if os.environ.get("MEM_CORE_REQUIRE_LANCEDB") == "1":
                pytest.fail("LanceDB is required by this test job")
            pytest.skip("Install the lancedb extra to exercise the real engine")

        import eval.run_eval as runner_mod

        monkeypatch.setattr(runner_mod, "RESULTS_PATH", tmp_path / "RESULTS.md")
        exit_code = main(
            [
                "--model",
                "fake",
                "--variant",
                "hybrid",
                "--backend",
                "lancedb",
                "--dataset",
                str(qa_file),
                "--corpus",
                str(corpus_file),
            ]
        )
        assert exit_code == 0
        # The override restored the environment — no leak into other tests.
        assert "DYNACONF_VECTOR_INDEX__BACKEND" not in os.environ
