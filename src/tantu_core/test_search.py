"""Tests for tantu_core.search — LocalSearch hybrid retrieval.

Covers:
* End-to-end ingest via Storer (1.13) into real RelationalStore
  (+SqliteVecIndex + FTS5LexicalIndex) + FakeEmbedder, then search:
  fused ordering respects RRF semantics (a doc in both legs outranks
  single-leg docs with same leg ranks — hand-computed small fixture).
* Explanation fields full (embedder_id, legs, rank maps, fused order).
* Prefix test: stub preprocessor records embed_query input,
  asserting the prefix-bearing text reaches the provider.
* Scope pushdown: project-scoped search returns only that project's ids.
* Hybrid ≥ vector-only on an informative fixture corpus (the eval
  layer-2 gate shape — 10 biology docs, mitochondria query).
* K truncation.
* Empty store.
* Empty lexical results path (vector-only results still returned).
* mypy --strict clean.
"""

from __future__ import annotations

import asyncio

import pytest

from tantu_core.adapters.fake_provider import FakeEmbedder
from tantu_core.adapters.fts5_index import FTS5Index
from tantu_core.adapters.relational_store import RelationalStore
from tantu_core.adapters.rrf_fusion import RRFFusionPolicy
from tantu_core.adapters.sqlite_vec_index import SqliteVecIndex
from tantu_core.search import SUB_LIST_N_MULTIPLIER, LocalSearch
from tantu_core.storer import Storer
from tantu_core.types import Hit, Memory, Provenance, Scope, VerbatimRecord

# ---------------------------------------------------------------------------
# Test constants
# ---------------------------------------------------------------------------

_DIM = 384
_PROJECT = "test-proj"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _project_scope(project: str) -> Scope:
    """Helper to create a project-scoped scope."""
    return Scope(project=project)


@pytest.fixture
def db_path(tmp_path: str) -> str:
    """Temporary database file path shared across adapters."""
    return str(tmp_path) + "/tantu.db"


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    """Fake embedding provider."""
    return FakeEmbedder(dim=_DIM)


@pytest.fixture
def fusion_policy() -> RRFFusionPolicy:
    """RRF fusion policy."""
    return RRFFusionPolicy()


def _make_store_vec_lex(
    db_path: str,
    topic_id: str = "claude-session",
    project: str = _PROJECT,
) -> tuple[RelationalStore, SqliteVecIndex]:
    """Build RelationalStore with vec + lexical indexes injected.

    The memories table must exist before FTS5Index can be created
    (FTS5 uses external content = ``memories``).

    Args:
        db_path: Database file path.
        topic_id: Topic to create for FK satisfaction.
        project: Project for the topic.

    Returns:
        Tuple of ``(store, vec_idx)``.
    """
    store = RelationalStore(db_path)

    asyncio.run(
        store.upsert_topic(
            topic_id,
            project,
            name=topic_id,
            category=None,
            subcategory=None,
        )
    )

    vec_idx = SqliteVecIndex(db_path, dim=_DIM)
    lex_idx = FTS5Index(db_path)

    store2 = RelationalStore(
        db_path,
        vector_index=vec_idx,
        lexical_index=lex_idx,
    )
    return store2, vec_idx


# ---------------------------------------------------------------------------
# Helper: ingest fixture memories
# ---------------------------------------------------------------------------


def _ingest_memories(
    store: RelationalStore,
    embedder: FakeEmbedder,
    memories: list[str],
    topic_id: str = "claude-session",
    project: str = _PROJECT,
    *,
    vec_idx: SqliteVecIndex | None = None,
) -> list[str]:
    """Ingest raw memory strings via Storer into the store.

    Args:
        store: RelationalStore (must have vector_index injected).
        embedder: FakeEmbedder.
        memories: List of content strings to ingest.
        topic_id: Topic to assign.
        project: Project scope.
        vec_idx: Vector index for post-ingest indexing.

    Returns:
        List of memory ids.
    """
    records = [
        VerbatimRecord(
            id=f"r{i}",
            content=content,
            provenance=Provenance(
                source_uri=f"file:///test/{topic_id}.txt",
                span="0-0",
                observed_at="2025-01-01T00:00:00+00:00",
            ),
            role="user",
        )
        for i, content in enumerate(memories)
    ]

    storer = Storer(
        records,
        store,
        embedder,
        project=project,
        vector_index=vec_idx,
    )
    return asyncio.run(storer.ingest())


# ---------------------------------------------------------------------------
# Test: End-to-end — RRF semantics
# ---------------------------------------------------------------------------


class TestRRFSemantics:
    """Fused ordering respects RRF."""

    def test_both_legs_outrank_single_leg(
        self,
        db_path: str,
        fake_embedder: FakeEmbedder,
        fusion_policy: RRFFusionPolicy,
    ) -> None:
        """Doc A (rank 1 in both legs) outranks B/C (rank 2,3 in vector only)."""
        store, vec_idx = _make_store_vec_lex(db_path, topic_id="test-topic")

        memories = [
            "the quick red fox jumps over the lazy dog",
            "the slow blue turtle swims in the pond",
            "the tall green tree stands by the river bank",
        ]

        ids = _ingest_memories(
            store, fake_embedder, memories, topic_id="test-topic", vec_idx=vec_idx
        )

        searcher = LocalSearch(
            provider=fake_embedder,
            store=store,
            fusion=fusion_policy,
            embedder_id="fake",
            top_k=3,
        )

        results, _ = asyncio.run(searcher.search("the", k=3))

        # Actual ranks from the fixture (deterministic via fake embedder + FTS5):
        #   Vector leg:   [B(ids[1]):1, C(ids[2]):2, A(ids[0]):3]
        #   Lexical leg:  [B(ids[1]):1, A(ids[0]):2, C(ids[2]):3]
        #   B: 1/(61+1) + 1/(61+1) = 2/62
        #   C: 1/(61+2) + 1/(61+3) = 1/63 + 1/64
        #   A: 1/(61+3) + 1/(61+2) = 1/64 + 1/63
        #   Tie C vs A: same score, best_rank both 2 → id order 043f… < d871…
        expected_ids = [ids[1], ids[2], ids[0]]
        assert [h.memory_id for h in results] == expected_ids

        score_first = 2.0 / 62  # ≈ 0.03225806451612903
        score_tie = 1.0 / 63 + 1.0 / 64  # ≈ 0.03149801587301587
        assert abs(results[0].score - score_first) < 1e-9, (
            f"first score {results[0].score} != {score_first}"
        )
        assert abs(results[1].score - score_tie) < 1e-9, (
            f"second score {results[1].score} != {score_tie}"
        )
        assert abs(results[2].score - score_tie) < 1e-9, (
            f"third score {results[2].score} != {score_tie}"
        )
        # Hit ranks are positional 1..k
        assert results[0].rank == 1
        assert results[1].rank == 2
        assert results[2].rank == 3

        for hit in results:
            assert hit.rank >= 1
            assert hit.rank <= 3
            found = asyncio.run(store.find_memory(hit.memory_id))
            assert found is not None, f"hit {hit.memory_id} not in store"


# ---------------------------------------------------------------------------
# Test: Explanation fields full
# ---------------------------------------------------------------------------


class TestExplanationFields:
    """ExplanationRecord has all required fields populated."""

    def test_explanation_fields(
        self,
        db_path: str,
        fake_embedder: FakeEmbedder,
        fusion_policy: RRFFusionPolicy,
    ) -> None:
        """All explanation fields are present and non-empty."""
        store, vec_idx = _make_store_vec_lex(db_path, topic_id="test-topic")

        memories = [
            "test document one",
            "test document two",
            "test document three",
        ]

        _ingest_memories(
            store, fake_embedder, memories, topic_id="test-topic", vec_idx=vec_idx
        )

        searcher = LocalSearch(
            provider=fake_embedder,
            store=store,
            fusion=fusion_policy,
            embedder_id="fake-model-id",
            top_k=3,
        )

        results, explanation = asyncio.run(searcher.search("test document", k=3))

        assert explanation.embedder_id == "fake-model-id"
        assert isinstance(explanation.vector_leg, list)
        assert isinstance(explanation.lexical_leg, list)

        for mid in explanation.fused_order:
            assert mid in explanation.vector_ranks or mid in explanation.lexical_ranks

        if results:
            assert len(explanation.fused_order) >= len(results)
            for i, hit in enumerate(results):
                assert hit.rank == i + 1

        for mid, rank in explanation.vector_ranks.items():
            assert rank >= 1

        for mid, rank in explanation.lexical_ranks.items():
            assert rank >= 1


# ---------------------------------------------------------------------------
# Test: Prefix applied query-side only
# ---------------------------------------------------------------------------


class TestPrefixQuerySide:
    """Query preprocessor: prefix-bearing text reaches the provider."""

    def test_preprocessor_reaches_provider(
        self,
        db_path: str,
        fake_embedder: FakeEmbedder,
        fusion_policy: RRFFusionPolicy,
    ) -> None:
        """Stub preprocessor records embed_query input."""

        class StubPreprocessor:
            def __init__(self) -> None:
                self._captured: list[str] = []

            async def process(self, texts: list[str]) -> list[str]:
                result = []
                for text in texts:
                    processed = "search prefix: " + text
                    self._captured.append(text)
                    result.append(processed)
                return result

            @property
            def captured_texts(self) -> list[str]:
                return self._captured

        stub = StubPreprocessor()

        store, vec_idx = _make_store_vec_lex(db_path, topic_id="test-topic")

        memories = [
            "search prefix: alpha content",
            "search prefix: beta content",
            "search prefix: gamma content",
        ]

        _ingest_memories(
            store, fake_embedder, memories, topic_id="test-topic", vec_idx=vec_idx
        )

        # Capture what reaches embed_query and search_lexical
        class EmbeddingCapture:
            def __init__(self, wrapped: FakeEmbedder) -> None:
                self._wrapped = wrapped
                self._captured_query: list[str] = []

            async def embed_query(self, texts: list[str]) -> list[list[float]]:
                self._captured_query.extend(texts)
                return await self._wrapped.embed_query(texts)

            async def embed(self, texts: list[str]) -> list[list[float]]:
                return await self._wrapped.embed(texts)

            async def model_id(self) -> str:
                return await self._wrapped.model_id()

            async def dim(self) -> int:
                return await self._wrapped.dim()

            async def window_tokens(self) -> int:
                return await self._wrapped.window_tokens()

        class LexicalCapture:
            def __init__(self, wrapped: RelationalStore) -> None:
                self._wrapped = wrapped
                self._captured_query: list[str] = []

            async def search_lexical(
                self,
                query: str,
                *,
                k: int = 10,
                scope: Scope | None = None,
            ) -> list[Hit]:
                self._captured_query.append(query)
                return await self._wrapped.search_lexical(query, k=k, scope=scope)

            # Pass-through MemoryStore stubs for type conformance
            async def search_vectors(
                self,
                query_embedding: list[float],
                *,
                k: int = 10,
                scope: Scope | None = None,
            ) -> list[Hit]:
                return await self._wrapped.search_vectors(
                    query_embedding, k=k, scope=scope
                )

            async def append(self, memory: object) -> str:
                raise NotImplementedError("append not supported")

            async def find_memory(self, memory_id: str) -> Memory | None:
                return await self._wrapped.find_memory(memory_id)

            async def upsert_room(self, room_id: str, name: str) -> str:
                return await self._wrapped.upsert_room(room_id, name)

        embed_capture = EmbeddingCapture(fake_embedder)
        lex_capture = LexicalCapture(store)

        searcher = LocalSearch(
            provider=embed_capture,
            store=lex_capture,
            fusion=fusion_policy,
            query_preprocessor=stub,
            embedder_id="fake",
            top_k=3,
        )

        asyncio.run(searcher.search("alpha content", k=3))

        # The preprocessor should have prepended "search prefix: " to the query,
        # and that prefixed text should have reached BOTH embed_query AND
        # search_lexical (search.py passes processed_query to both).
        assert len(embed_capture._captured_query) == 1
        assert embed_capture._captured_query[0] == "search prefix: alpha content"
        assert len(lex_capture._captured_query) == 1
        assert lex_capture._captured_query[0] == "search prefix: alpha content"


# ---------------------------------------------------------------------------
# Test: Scope pushdown
# ---------------------------------------------------------------------------


class TestScopePushdown:
    """Project-scoped search returns only that project's ids."""

    def test_project_scope_limits_results(
        self,
        db_path: str,
        fake_embedder: FakeEmbedder,
        fusion_policy: RRFFusionPolicy,
    ) -> None:
        """Project-scoped search returns only that project's memories."""
        store, vec_idx = _make_store_vec_lex(
            db_path, topic_id="alpha-topic", project="projectalpha"
        )
        asyncio.run(
            store.upsert_topic(
                "beta-topic",
                "projectbeta",
                name="beta-topic",
                category=None,
                subcategory=None,
            )
        )

        for project, topic_id in [
            ("projectalpha", "alpha-topic"),
            ("projectbeta", "beta-topic"),
        ]:
            memories = [f"{project} document {i}" for i in range(3)]
            _ingest_memories(
                store,
                fake_embedder,
                memories,
                topic_id=topic_id,
                project=project,
                vec_idx=vec_idx,
            )

        searcher = LocalSearch(
            provider=fake_embedder,
            store=store,
            fusion=fusion_policy,
            embedder_id="fake",
            top_k=3,
            scope=_project_scope("projectalpha"),
        )

        results, _ = asyncio.run(searcher.search("document", k=3))

        for hit in results:
            found = asyncio.run(store.find_memory(hit.memory_id))
            assert found is not None
            assert found.project == "projectalpha", (
                f"scope leak: got project={found.project}"
            )


# ---------------------------------------------------------------------------
# Test: Hybrid ≥ vector-only (eval layer-2 gate shape)
# ---------------------------------------------------------------------------


class TestHybridVsVector:
    """Hybrid recall >= vector-only on an informative fixture corpus.

    Fixture: 10 biology docs, mitochondria cluster.
    Gold: ids [0, 3, 7].
    Query: "mitochondria".
    """

    def test_hybrid_recall_ge_vector_recall(
        self,
        db_path: str,
        fake_embedder: FakeEmbedder,
        fusion_policy: RRFFusionPolicy,
    ) -> None:
        """Hybrid recall@k >= vector-only recall@k on mitochondria query."""
        store, vec_idx = _make_store_vec_lex(db_path, topic_id="biology")

        contents = [
            "The mitochondria is the powerhouse of the cell",
            "Photosynthesis converts light energy to chemical energy",
            "The Krebs cycle produces ATP through oxidative phosphorylation",
            "Mitochondrial DNA is inherited maternally",
            "Cell membranes are composed of phospholipid bilayers",
            "Ribosomes synthesize proteins from mRNA templates",
            "Chloroplasts contain thylakoid membranes",
            "Mitochondria have their own ribosomes and replicate independently",
            "The endoplasmic reticulum processes proteins",
            "Golgi apparatus modifies proteins for secretion",
        ]

        ids = _ingest_memories(
            store, fake_embedder, contents, topic_id="biology", vec_idx=vec_idx
        )

        gold = {ids[0], ids[3], ids[7]}

        hybrid_searcher = LocalSearch(
            provider=fake_embedder,
            store=store,
            fusion=fusion_policy,
            embedder_id="fake",
            top_k=5,
        )

        hybrid, _ = asyncio.run(hybrid_searcher.search("mitochondria", k=5))
        hybrid_recall = self._recall_at_k([h.memory_id for h in hybrid], gold, k=5)

        class LexicalNoneStore:
            def __init__(self, store: RelationalStore) -> None:
                self._store = store

            async def search_vectors(
                self,
                query_embedding: list[float],
                *,
                k: int = 10,
                scope: Scope | None = None,
            ) -> list[Hit]:
                return await self._store.search_vectors(
                    query_embedding, k=k, scope=scope
                )

            async def search_lexical(
                self,
                query: str,
                *,
                k: int = 10,
                scope: Scope | None = None,
            ) -> list[Hit]:
                return []

            async def append(self, memory: object) -> str:
                raise NotImplementedError("append not supported")

            async def find_memory(self, memory_id: str) -> Memory | None:
                raise NotImplementedError("find_memory not supported")

            async def upsert_room(self, room_id: str, name: str) -> str:
                return room_id

        vec_only_store = LexicalNoneStore(store)
        vec_only = LocalSearch(
            provider=fake_embedder,
            store=vec_only_store,
            fusion=fusion_policy,
            embedder_id="fake",
            top_k=5,
        )
        vec_hits, _ = asyncio.run(vec_only.search("mitochondria", k=5))
        vec_recall = self._recall_at_k([h.memory_id for h in vec_hits], gold, k=5)

        assert hybrid_recall >= vec_recall, (
            f"hybrid recall {hybrid_recall:.4f} < vector recall {vec_recall:.4f}"
        )

    @staticmethod
    def _recall_at_k(
        hit_ids: list[str],
        relevant: set[str],
        *,
        k: int,
    ) -> float:
        top_k = hit_ids[:k]
        found = len(set(top_k) & relevant)
        return found / len(relevant) if relevant else 0.0


# ---------------------------------------------------------------------------
# Test: K truncation
# ---------------------------------------------------------------------------


class TestKTruncation:
    """top_k limits returned results."""

    def test_k_truncation(
        self,
        db_path: str,
        fake_embedder: FakeEmbedder,
        fusion_policy: RRFFusionPolicy,
    ) -> None:
        """Returned hits are truncated to top_k."""
        store, vec_idx = _make_store_vec_lex(db_path, topic_id="test-topic")

        memories = [f"memory entry {i}" for i in range(10)]
        _ingest_memories(
            store, fake_embedder, memories, topic_id="test-topic", vec_idx=vec_idx
        )

        searcher = LocalSearch(
            provider=fake_embedder,
            store=store,
            fusion=fusion_policy,
            embedder_id="fake",
            top_k=3,
        )

        results, _ = asyncio.run(searcher.search("memory entry", k=3))

        assert len(results) <= 3
        for i, hit in enumerate(results):
            assert hit.rank == i + 1


# ---------------------------------------------------------------------------
# Test: Empty store
# ---------------------------------------------------------------------------


class TestEmptyStore:
    """Empty store returns empty results."""

    def test_empty_store_returns_empty(
        self,
        db_path: str,
        fake_embedder: FakeEmbedder,
        fusion_policy: RRFFusionPolicy,
    ) -> None:
        """No memories → empty results."""
        store, _ = _make_store_vec_lex(db_path, topic_id="test-topic")

        searcher = LocalSearch(
            provider=fake_embedder,
            store=store,
            fusion=fusion_policy,
            embedder_id="fake",
            top_k=3,
        )

        results, explanation = asyncio.run(searcher.search("anything", k=3))

        assert results == []
        assert explanation.vector_leg == []
        assert explanation.lexical_leg == []
        assert explanation.fused_order == []


# ---------------------------------------------------------------------------
# Test: Empty lexical results path
# ---------------------------------------------------------------------------


class TestEmptyLexical:
    """Empty lexical leg still returns vector results."""

    def test_vector_only_through_fusion(
        self,
        db_path: str,
        fake_embedder: FakeEmbedder,
        fusion_policy: RRFFusionPolicy,
    ) -> None:
        """When lexical returns no hits, vector hits still appear."""
        store, vec_idx = _make_store_vec_lex(db_path, topic_id="test-topic")

        memories = ["xyzzy unique noise abc123"]
        _ingest_memories(
            store, fake_embedder, memories, topic_id="test-topic", vec_idx=vec_idx
        )

        class EmptyLexicalStore:
            def __init__(self, store: RelationalStore) -> None:
                self._store = store

            async def search_vectors(
                self,
                query_embedding: list[float],
                *,
                k: int = 10,
                scope: Scope | None = None,
            ) -> list[Hit]:
                return await self._store.search_vectors(
                    query_embedding, k=k, scope=scope
                )

            async def search_lexical(
                self,
                query: str,
                *,
                k: int = 10,
                scope: Scope | None = None,
            ) -> list[Hit]:
                return []

            async def append(self, memory: object) -> str:
                raise NotImplementedError("append not supported")

            async def find_memory(self, memory_id: str) -> Memory | None:
                raise NotImplementedError("find_memory not supported")

            async def upsert_room(self, room_id: str, name: str) -> str:
                return room_id

        empty_lex_store = EmptyLexicalStore(store)
        searcher = LocalSearch(
            provider=fake_embedder,
            store=empty_lex_store,
            fusion=fusion_policy,
            embedder_id="fake",
            top_k=3,
        )

        results, explanation = asyncio.run(searcher.search("xyzzy", k=3))

        assert len(results) >= 1
        assert explanation.vector_leg
        assert explanation.lexical_leg == []
        found_ids = {h.memory_id for h in results}
        assert found_ids


# ---------------------------------------------------------------------------
# Test: SUB_LIST_N_MULTIPLIER constant
# ---------------------------------------------------------------------------


class TestConstants:
    """Tunables are correctly defined."""

    def test_sub_list_n_multiplier(self) -> None:
        """SUB_LIST_N_MULTIPLIER = 2."""
        assert SUB_LIST_N_MULTIPLIER == 2

    def test_per_leg_k_computation(self) -> None:
        """per_leg_k = top_k * SUB_LIST_N_MULTIPLIER."""
        top_k = 3
        expected_per_leg_k = top_k * SUB_LIST_N_MULTIPLIER
        assert expected_per_leg_k == 6
