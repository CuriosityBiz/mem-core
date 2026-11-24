"""Tests for eval.layer3 — cross-encoder rerank (baseline C).

Verifies:
- Rerank reorders only within the candidate set (never injects unseen ids)
- Deterministic given the same model and inputs
- FakeReranker correctness
- RetrievalCallable protocol conformance
- batch_eval integration
- Runner integration (layer3 variant in registry)
- Runner row written to RESULTS.md
"""

from __future__ import annotations

import json
from collections.abc import Generator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from eval._compat import async_run
from eval.fake_embedder import FakeEmbedder
from eval.layer3 import (
    CANDIDATE_EXPAND_FACTOR,
    FakeReranker,
    Layer3Retriever,
    SentenceTransformersReranker,
)
from eval.metrics import MetricReport, batch_eval
from eval.qa_pairs import QAPair
from eval.room import Room
from eval.spatial_store import MemoryStore

from tantu_core.ports import Reranker
from tantu_core.types import Memory

# ---------------------------------------------------------------------------
# Runner integration — registry presence
# ---------------------------------------------------------------------------


def test_layer3_in_runner_registry() -> None:
    """Layer3Retriever is registered under 'layer3' in the runner."""
    from eval.run_eval import _VARIANT_REGISTRY

    assert "layer3" in _VARIANT_REGISTRY
    assert _VARIANT_REGISTRY["layer3"] is Layer3Retriever


# ---------------------------------------------------------------------------
# SentenceTransformersReranker: import and construction (no model download)
# ---------------------------------------------------------------------------


class TestSentenceTransformersRerankerConstruction:
    """SentenceTransformersReranker can be constructed without downloading models.

    The PyTorch cross-encoder model is loaded lazily — constructor only
    stores parameters.
    """

    def test_is_reranker(self) -> None:
        """SentenceTransformersReranker satisfies the Reranker protocol."""
        r = SentenceTransformersReranker()
        assert hasattr(r, "rerank") and callable(r.rerank)
        assert hasattr(r, "model_id") and callable(r.model_id)

    def test_model_id_default(self) -> None:
        """Default model id is BAAI bge-reranker-base."""
        r = SentenceTransformersReranker()
        assert "bge-reranker" in async_run(r.model_id())

    def test_custom_model_name(self) -> None:
        """Custom model name is stored."""
        r = SentenceTransformersReranker(model_name="custom/reranker")
        assert async_run(r.model_id()) == "custom/reranker"

    def test_no_engine_after_construct(self) -> None:
        """No sentence-transformers engine is created at construction time."""
        r = SentenceTransformersReranker()
        assert r._engine is None

    def test_import_available(self) -> None:
        """sentence_transformers module is importable (PyTorch backend present)."""
        import sentence_transformers  # noqa: F401 — just verify import works
        from sentence_transformers import (
            CrossEncoder,  # noqa: F401
        )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _make_memory(
    room_id: str,
    content: str,
    idempotency_key: str,
    *,
    embedding: list[float] | None = None,
) -> Memory:
    """Build a Memory record for test insertion."""
    return Memory(
        memory_id=idempotency_key,
        project="",
        topic_id="",
        content=content,
        embedding=embedding or [],
        idempotency_key=idempotency_key,
        embedding_model_id="",
        importance=1.0,
        valid_from=_now(),
        valid_to=None,
        created_at=_now(),
        source_uri="test://fixture",
        span="0-0",
        observed_at=_now(),
        category=None,
        subcategory=None,
        room_id=room_id,
    )


@pytest.fixture
def store() -> Generator[MemoryStore]:  # type: ignore[misc]
    """In-memory store."""
    s = MemoryStore()
    yield s
    s.close()


@pytest.fixture
def provider() -> FakeEmbedder:
    """Fake embedding provider."""
    return FakeEmbedder()


@pytest.fixture
def populated_store(provider: FakeEmbedder) -> Generator[MemoryStore]:
    """Store with 10 diverse memories for rerank testing.

    Contents avoid ``?`` and hyphens (FTS5 parked bug).
    """
    s = MemoryStore()
    s.upsert_room(
        Room(
            room_id="eval",
            name="EvalCorpus",
            centroid=None,
            entry_memory_id=None,
            visit_count=0,
            last_visited=None,
        )
    )

    contents = [
        "The mitochondria is the powerhouse of the cell",
        "Photosynthesis converts light energy to chemical energy",
        "The Krebs cycle produces ATP through oxidative phosphorylation",
        "Mitochondrial DNA is inherited maternally",
        "Cell membranes are composed of phospholipid bilayers",
        "Ribosomes synthesize proteins from mRNA templates",
        "Chloroplasts contain thylakoid membranes for photosynthesis",
        "Mitochondria have their own ribosomes and replicate independently",
        "The endoplasmic reticulum processes and packages proteins",
        "Golgi apparatus modifies proteins for secretion",
    ]

    embeddings = provider.embed(contents)
    for content, emb in zip(contents, embeddings):
        mem = _make_memory(
            "eval", content, f"layer3-{content[:10].replace(' ', '')}", embedding=emb
        )
        s.append_memory(mem)
    yield s
    s.close()


# ---------------------------------------------------------------------------
# FakeReranker
# ---------------------------------------------------------------------------


class TestFakeReranker:
    """FakeReranker: deterministic, no model."""

    def test_determinism(self) -> None:
        """Same inputs produce identical scores."""
        reranker = FakeReranker()
        query = "mitochondria"
        docs = [
            "The mitochondria is the powerhouse of the cell",
            "Photosynthesis converts light energy",
        ]

        scores1 = async_run(reranker.rerank(query, docs))
        scores2 = async_run(reranker.rerank(query, docs))

        assert scores1 == scores2

    def test_score_range(self) -> None:
        """Scores are in [0, 1)."""
        reranker = FakeReranker()
        scores = async_run(
            reranker.rerank("test query", ["doc one", "doc two", "doc three"])
        )

        assert len(scores) == 3
        for s in scores:
            assert 0.0 <= s < 1.0

    def test_different_docs_different_scores(self) -> None:
        """Different documents receive different scores (with high probability).

        MD5-based hashing produces unique scores for different (query, doc)
        pairs with overwhelming probability.
        """
        reranker = FakeReranker()
        scores = async_run(
            reranker.rerank(
                "unique query",
                [
                    "first document content",
                    "second document content",
                    "third document content",
                ],
            )
        )

        assert len(set(scores)) == 3, (
            f"expected 3 unique scores, got {len(set(scores))}"
        )

    def test_model_id(self) -> None:
        """model_id returns the fake identifier."""
        assert async_run(FakeReranker().model_id()) == "fake-reranker"

    def test_conforms_to_protocol(self) -> None:
        """FakeReranker satisfies the Reranker protocol."""
        assert isinstance(FakeReranker(), Reranker)

    def test_output_length_matches_input(self) -> None:
        """Output list length matches input doc list length."""
        reranker = FakeReranker()
        docs = ["a", "b", "c", "d", "e"]
        scores = async_run(reranker.rerank("query", docs))
        assert len(scores) == 5


# ---------------------------------------------------------------------------
# Rerank never injects unseen ids
# ---------------------------------------------------------------------------


class TestRerankNoInjection:
    """Rerank reorders only within the candidate set."""

    def test_rerank_never_injects_unseen_ids(
        self, populated_store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """All returned memory_ids come from the base candidate set."""
        from eval.layer2 import Layer2Retriever

        retriever = Layer3Retriever(provider, populated_store, k=5)

        query = "mitochondria"
        pair: QAPair = {
            "question": query,
            "gold_answer": "mitochondria facts",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }

        # Get base candidates
        base = Layer2Retriever(provider, populated_store, k=10)
        base_hits = base(pair, k=10)
        base_ids = {h.memory_id for h in base_hits}

        # Get layer3 results
        layer3_hits = retriever(pair)
        layer3_ids = {h.memory_id for h in layer3_hits}

        # All layer3 ids must be in base candidate set
        assert layer3_ids.issubset(base_ids), (
            f"layer3 injected unseen ids: {layer3_ids - base_ids}"
        )

    def test_rerank_subset_of_base_candidates(
        self, populated_store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Layer3 returns at most k hits, all from the expanded candidate set."""
        retriever = Layer3Retriever(provider, populated_store, k=3)

        pair: QAPair = {
            "question": "photosynthesis",
            "gold_answer": "light energy",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }

        hits = retriever(pair)

        # At most k results
        assert len(hits) <= 3

        # From the expanded candidate set (k * CANDIDATE_EXPAND_FACTOR = 6)
        from eval.layer2 import Layer2Retriever

        base = Layer2Retriever(provider, populated_store, k=3 * CANDIDATE_EXPAND_FACTOR)
        expanded_ids = {h.memory_id for h in base(pair, k=3 * CANDIDATE_EXPAND_FACTOR)}
        hit_ids = {h.memory_id for h in hits}
        assert hit_ids.issubset(expanded_ids)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


class TestDeterministicRetrieval:
    """Layer3Retriever is deterministic given the same model."""

    def test_deterministic_retrieval(
        self, populated_store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Two calls with same inputs produce identical results."""
        reranker = FakeReranker()
        retriever = Layer3Retriever(provider, populated_store, reranker, k=5)

        pair: QAPair = {
            "question": "cell membrane",
            "gold_answer": "phospholipid bilayer",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }

        hits1 = retriever(pair)
        hits2 = retriever(pair)

        assert len(hits1) == len(hits2)
        for h1, h2 in zip(hits1, hits2):
            assert h1.memory_id == h2.memory_id
            assert h1.score == h2.score
            assert h1.rank == h2.rank

    def test_reranker_score_determinism(
        self, populated_store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Reranker scores are identical across calls."""
        reranker = FakeReranker()
        query = "protein synthesis"
        docs = [
            "Ribosomes synthesize proteins from mRNA templates",
            "The endoplasmic reticulum processes and packages proteins",
        ]

        scores1 = async_run(reranker.rerank(query, docs))
        scores2 = async_run(reranker.rerank(query, docs))

        assert scores1 == scores2


# ---------------------------------------------------------------------------
# RetrievalCallable protocol
# ---------------------------------------------------------------------------


class TestRetrievalCallableProtocol:
    """Layer3Retriever conforms to RetrievalCallable."""

    def test_is_retrieval_callable(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Layer3Retriever can be used as RetrievalCallable."""
        store.upsert_room(
            Room(
                room_id="r1",
                name="Rc",
                centroid=None,
                entry_memory_id=None,
                visit_count=0,
                last_visited=None,
            )
        )
        emb = provider.embed(["test content"])[0]
        mem = _make_memory("r1", "test content", "rc-0", embedding=emb)
        store.append_memory(mem)

        retriever = Layer3Retriever(provider, store, k=5)
        assert callable(retriever)

        pair: QAPair = {
            "question": "test content",
            "gold_answer": "answer",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair)
        assert isinstance(hits, list)

    def test_returns_list_of_hits(
        self, populated_store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Return value is a list of Hit dicts."""
        retriever = Layer3Retriever(provider, populated_store, k=3)

        pair: QAPair = {
            "question": "mitochondria",
            "gold_answer": "powerhouse",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }

        hits = retriever(pair)
        assert isinstance(hits, list)
        for hit in hits:
            assert isinstance(hit.memory_id, str)
            assert isinstance(hit.score, float)
            assert isinstance(hit.rank, int)

    def test_ranks_are_sequential(
        self, populated_store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Returned ranks are 1-based sequential."""
        retriever = Layer3Retriever(provider, populated_store, k=5)

        pair: QAPair = {
            "question": "mitochondria",
            "gold_answer": "powerhouse",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }

        hits = retriever(pair)
        expected_ranks = list(range(1, len(hits) + 1))
        assert [h.rank for h in hits] == expected_ranks


# ---------------------------------------------------------------------------
# batch_eval integration
# ---------------------------------------------------------------------------


class TestBatchEvalIntegration:
    """Layer3Retriever works with batch_eval."""

    def test_batch_eval_runs(
        self, populated_store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """batch_eval completes without error and returns valid report."""
        retriever = Layer3Retriever(provider, populated_store, k=5)

        pairs: list[QAPair] = [
            {
                "question": "mitochondria",
                "gold_answer": "powerhouse of the cell",
                "source_chunk_ids": [],
                "ability_tag": "information_extraction",
                "answer_model_family": "any",
            },
            {
                "question": "photosynthesis",
                "gold_answer": "light energy conversion",
                "source_chunk_ids": [],
                "ability_tag": "information_extraction",
                "answer_model_family": "any",
            },
        ]

        report = batch_eval(pairs, retriever, k=5)

        assert isinstance(report, MetricReport)
        assert isinstance(report.recall, float)
        assert isinstance(report.mrr, float)
        assert isinstance(report.tokens_loaded, int)
        assert len(report.timings) == 2

    def test_batch_eval_with_content_lookup(
        self, populated_store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """batch_eval content_lookup works with layer3 hit ids."""
        retriever = Layer3Retriever(provider, populated_store, k=3)

        pair: QAPair = {
            "question": "cell membrane",
            "gold_answer": "bilayer",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }

        def lookup(mid: str) -> str | None:
            mem = populated_store.find_memory(mid)
            return mem.content if mem else None

        report = batch_eval([pair], retriever, content_lookup=lookup, k=3)
        assert isinstance(report, MetricReport)
        assert report.tokens_loaded >= 0


# ---------------------------------------------------------------------------
# Room-scoped search
# ---------------------------------------------------------------------------


class TestRoomScopedSearch:
    """Layer 3 respects room-level scoping."""

    def test_scope_limits_results(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Scoped search only returns memories from the specified room."""
        for rid in ("roomalpha", "roombeta"):
            store.upsert_room(
                Room(
                    room_id=rid,
                    name=rid,
                    centroid=None,
                    entry_memory_id=None,
                    visit_count=0,
                    last_visited=None,
                )
            )

        for rid in ("roomalpha", "roombeta"):
            for i in range(3):
                content = f"the {rid} document number {i}"
                emb = provider.embed([content])[0]
                mem = _make_memory(rid, content, f"{rid}key{i}", embedding=emb)
                store.append_memory(mem)

        retriever = Layer3Retriever(
            provider, store, k=10, scope={"room_id": "roomalpha"}
        )
        pair: QAPair = {
            "question": "the roomalpha document number zero",
            "gold_answer": "a0",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }

        hits = retriever(pair)
        for hit in hits:
            found = store.find_memory(hit.memory_id)
            assert found is not None
            assert found.room_id == "roomalpha", f"scope leak: got {found.room_id}"

    def test_per_call_scope_override(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Per-call scope overrides constructor scope."""
        for rid in ("roomxray", "roomyzzy"):
            store.upsert_room(
                Room(
                    room_id=rid,
                    name=rid,
                    centroid=None,
                    entry_memory_id=None,
                    visit_count=0,
                    last_visited=None,
                )
            )

        for rid in ("roomxray", "roomyzzy"):
            content = f"the {rid} data entry"
            emb = provider.embed([content])[0]
            mem = _make_memory(rid, content, f"pc{rid}", embedding=emb)
            store.append_memory(mem)

        retriever = Layer3Retriever(
            provider, store, k=10, scope={"room_id": "roomxray"}
        )
        pair: QAPair = {
            "question": "the roomyzzy data entry",
            "gold_answer": "y",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }

        hits = retriever(pair, scope={"room_id": "roomyzzy"})
        for hit in hits:
            found = store.find_memory(hit.memory_id)
            assert found is not None
            assert found.room_id == "roomyzzy"


# ---------------------------------------------------------------------------
# K override and empty results
# ---------------------------------------------------------------------------


class TestKOverride:
    """Default k and per-call k override."""

    def test_default_k(
        self, populated_store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Constructor k is used when not overridden."""
        retriever = Layer3Retriever(provider, populated_store, k=3)
        pair: QAPair = {
            "question": "mitochondria",
            "gold_answer": "powerhouse",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair)
        assert len(hits) <= 3

    def test_per_call_k(
        self, populated_store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Per-call k overrides constructor k."""
        retriever = Layer3Retriever(provider, populated_store, k=2)
        pair: QAPair = {
            "question": "mitochondria",
            "gold_answer": "powerhouse",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair, k=5)
        assert len(hits) == 5


class TestEmptyResults:
    """Empty candidate set returns empty list."""

    def test_empty_store_returns_empty(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """No memories in store returns empty hit list."""
        retriever = Layer3Retriever(provider, store, k=5)
        pair: QAPair = {
            "question": "anything",
            "gold_answer": "nothing",
            "source_chunk_ids": [],
            "ability_tag": "information_extraction",
            "answer_model_family": "any",
        }
        hits = retriever(pair)
        assert hits == []


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------


class TestProperties:
    """Layer3Retriever exposes provider, store, and model_id."""

    def test_model_id(self, store: MemoryStore) -> None:
        """model_id returns the reranker model_id."""
        retriever = Layer3Retriever(FakeEmbedder(), store)
        assert retriever.model_id == "fake-reranker"

    def test_provider_property(self, store: MemoryStore) -> None:
        """provider property returns the same instance."""
        provider = FakeEmbedder()
        retriever = Layer3Retriever(provider, store)
        assert retriever.provider is provider

    def test_store_property(self, store: MemoryStore) -> None:
        """store property returns the same instance."""
        retriever = Layer3Retriever(FakeEmbedder(), store)
        assert retriever.store is store


# ---------------------------------------------------------------------------
# Runner: row written
# ---------------------------------------------------------------------------


class TestRunnerRowWritten:
    """Runner writes a RESULTS.md row for --variant layer3."""

    def test_runner_writes_layer3_row(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Full CLI run with --variant layer3 writes a results row."""
        import eval.run_eval as runner_mod
        from eval.run_eval import main

        results_path = tmp_path / "RESULTS.md"
        monkeypatch.setattr(runner_mod, "RESULTS_PATH", results_path)

        # Corpus (no ? or hyphens in content or ids)
        corpus = [
            {
                "id": "docalpha",
                "content": "The mitochondria is the powerhouse of the cell",
            },
            {
                "id": "docbeta",
                "content": "Photosynthesis converts light energy to chemical energy",
            },
            {
                "id": "docgamma",
                "content": "The Krebs cycle produces ATP through phosphorylation",
            },
        ]
        corpus_path = tmp_path / "corpus.json"
        corpus_path.write_text(json.dumps(corpus), encoding="utf-8")

        # QA pairs (queries without ? or hyphens)
        qa = [
            {
                "question": "The mitochondria is the powerhouse of the cell",
                "gold_answer": "mitochondria",
                "source_chunk_ids": ["docalpha"],
                "ability_tag": "information_extraction",
                "answer_model_family": "any",
            },
        ]
        qa_path = tmp_path / "qa.json"
        qa_path.write_text(json.dumps(qa), encoding="utf-8")

        exit_code = main(
            [
                "--model",
                "fake",
                "--variant",
                "layer3",
                "--dataset",
                str(qa_path),
                "--corpus",
                str(corpus_path),
            ]
        )

        assert exit_code == 0
        assert results_path.exists()

        content = results_path.read_text(encoding="utf-8")
        # Header present
        assert "recall@k" in content
        # Data row with layer3 variant
        data_rows = [
            line
            for line in content.strip().splitlines()
            if line.startswith("|") and "recall" not in line and "----" not in line
        ]
        assert len(data_rows) == 1
        assert "| layer3 " in data_rows[0]
        # Recall cell must be > 0 (perfect recall on single doc corpus)
        assert float(data_rows[0].split("|")[5].strip()) > 0
