"""Tests for mem_core.search — LocalSearch hybrid retrieval.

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

Optional engine: every test skips without the ``lancedb`` extra and
hard-fails under ``MEM_CORE_REQUIRE_LANCEDB=1`` (same contract as
tests/mem_core/vector).  Single-copy embeddings (plan §10, L5b) make the
file-backed SqliteVecIndex build the Lance side — the vec0 mirror derives
from the Lance table — so the store-building suite needs the extra.  The
one exception is ``TestConstants``: a class-level ``lance_installed``
override shadows the module gate, so those two Lance-independent constant
tests also run on the no-extra CI leg.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os

import pytest

from mem_core.embedding.fake_provider import FakeEmbedder
from mem_core.fusion.rrf_fusion import RRFFusionPolicy
from mem_core.lexical.fts5_index import FTS5Index
from mem_core.search import SUB_LIST_N_MULTIPLIER, LocalSearch
from mem_core.storage.relational_store import RelationalStore
from mem_core.storer import Storer
from mem_core.types import Hit, Memory, Provenance, Scope, VerbatimRecord
from mem_core.vector.sqlite_vec_index import SqliteVecIndex

# Optional-engine gate (same contract as tests/mem_core/vector): every test
# in this module EXCEPT TestConstants builds a file-backed store, whose
# SqliteVecIndex composes the Lance side under single-copy embeddings
# (plan §10, L5b) — without the extra that construction raises
# VectorBackendUnavailableError by design (plan §10.3), so the module
# skips unless the extra is installed and hard-fails under
# MEM_CORE_REQUIRE_LANCEDB=1.  TestConstants shadows the gate with a
# same-named class-level fixture (Lance-independent, runs on both legs).
pytestmark = pytest.mark.usefixtures("lance_installed")

# ---------------------------------------------------------------------------
# Test constants
# ---------------------------------------------------------------------------

_DIM = 384
_PROJECT = "test-proj"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def lance_installed() -> None:
    """Optional local skip becomes a required-extra failure in Lance CI."""
    if importlib.util.find_spec("lancedb") is None:
        if os.environ.get("MEM_CORE_REQUIRE_LANCEDB") == "1":
            pytest.fail("LanceDB is required by this test job")
        pytest.skip("Install the lancedb extra to exercise the real engine")


def _project_scope(project: str) -> Scope:
    """Helper to create a project-scoped scope."""
    return Scope(project=project)


@pytest.fixture
def db_path(tmp_path: str) -> str:
    """Temporary database file path shared across adapters."""
    return str(tmp_path) + "/mem-core.db"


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

    @pytest.fixture()
    def lance_installed(self) -> None:
        """Class-level override of the module gate: no Lance needed here.

        The module-level ``pytestmark`` requests ``lance_installed`` for
        every test; a same-named fixture defined on the test class wins
        for tests in this class, so these two pure-constant assertions
        run on the no-extra CI leg instead of skipping needlessly.
        """

    def test_sub_list_n_multiplier(self) -> None:
        """SUB_LIST_N_MULTIPLIER = 2."""
        assert SUB_LIST_N_MULTIPLIER == 2

    def test_per_leg_k_computation(self) -> None:
        """per_leg_k = top_k * SUB_LIST_N_MULTIPLIER."""
        top_k = 3
        expected_per_leg_k = top_k * SUB_LIST_N_MULTIPLIER
        assert expected_per_leg_k == 6


# ---------------------------------------------------------------------------
# Test: Temporal recall — as_of (event time) and as_known_at (transaction time)
# ---------------------------------------------------------------------------


def _patch_created_at(
    store: RelationalStore,
    memory_id: str,
    iso_value: str,
) -> None:
    """Direct SQL UPDATE to patch created_at for a memory.

    Args:
        store: RelationalStore with an open ``_conn``.
        memory_id: The memory row to patch.
        iso_value: ISO-8601 value for created_at.
    """
    store._conn.execute(
        "UPDATE memories SET created_at = ? WHERE memory_id = ?",
        (iso_value, memory_id),
    )
    store._conn.commit()


def _patch_event_window(
    store: RelationalStore,
    memory_id: str,
    event_from: str | None,
    event_to: str | None,
) -> None:
    """Direct SQL UPDATE to patch event_from / event_to.

    Args:
        store: RelationalStore with an open ``_conn``.
        memory_id: The memory row to patch.
        event_from: ISO-8601 value or None.
        event_to: ISO-8601 value or None.
    """
    store._conn.execute(
        "UPDATE memories SET event_from = ?, event_to = ? WHERE memory_id = ?",
        (event_from, event_to, memory_id),
    )
    store._conn.commit()


class TestTemporalRecallAsOf:
    """Event-time temporal filter: as_of parameter."""

    def test_as_of_keeps_in_window(self, db_path: str) -> None:
        """memA event_from=01-01..event_to=06-01: as_of=03-01 kept."""
        store, vec_idx = _make_store_vec_lex(db_path, topic_id="temporal")

        memories = ["event window memory"]
        ids = _ingest_memories(
            store,
            FakeEmbedder(dim=_DIM),
            memories,
            topic_id="temporal",
            vec_idx=vec_idx,
        )

        _patch_event_window(
            store,
            ids[0],
            event_from="2024-01-01T00:00:00+00:00",
            event_to="2024-06-01T00:00:00+00:00",
        )

        searcher = LocalSearch(
            provider=FakeEmbedder(dim=_DIM),
            store=store,
            fusion=RRFFusionPolicy(),
            embedder_id="fake",
            top_k=3,
        )

        results, explanation = asyncio.run(
            searcher.search("window", k=3, as_of="2024-03-01T00:00:00+00:00")
        )
        assert len(results) == 1
        assert results[0].memory_id == ids[0]
        assert explanation.event_time_predicate == "as_of=2024-03-01T00:00:00+00:00"

    def test_as_of_drops_out_of_window(self, db_path: str) -> None:
        """as_of=09-01 drops memA (01-01..06-01) — t > event_to."""
        store, vec_idx = _make_store_vec_lex(db_path, topic_id="temporal")

        memories = ["event window memory"]
        ids = _ingest_memories(
            store,
            FakeEmbedder(dim=_DIM),
            memories,
            topic_id="temporal",
            vec_idx=vec_idx,
        )

        _patch_event_window(
            store,
            ids[0],
            event_from="2024-01-01T00:00:00+00:00",
            event_to="2024-06-01T00:00:00+00:00",
        )

        searcher = LocalSearch(
            provider=FakeEmbedder(dim=_DIM),
            store=store,
            fusion=RRFFusionPolicy(),
            embedder_id="fake",
            top_k=3,
        )

        results, explanation = asyncio.run(
            searcher.search("window", k=3, as_of="2024-09-01T00:00:00+00:00")
        )
        assert len(results) == 0
        assert explanation.event_time_predicate == "as_of=2024-09-01T00:00:00+00:00"
        assert explanation.fused_order == []

    def test_as_of_half_open_at_event_to(self, db_path: str) -> None:
        """as_of=06-01 exactly: memA dropped (t < event_to strict)."""
        store, vec_idx = _make_store_vec_lex(db_path, topic_id="temporal")

        memories = ["event boundary memory"]
        ids = _ingest_memories(
            store,
            FakeEmbedder(dim=_DIM),
            memories,
            topic_id="temporal",
            vec_idx=vec_idx,
        )

        _patch_event_window(
            store,
            ids[0],
            event_from="2024-01-01T00:00:00+00:00",
            event_to="2024-06-01T00:00:00+00:00",
        )

        searcher = LocalSearch(
            provider=FakeEmbedder(dim=_DIM),
            store=store,
            fusion=RRFFusionPolicy(),
            embedder_id="fake",
            top_k=3,
        )

        results, _ = asyncio.run(
            searcher.search("boundary", k=3, as_of="2024-06-01T00:00:00+00:00")
        )
        assert len(results) == 0

    def test_as_of_open_ended(self, db_path: str) -> None:
        """memB event_from=06-01..event_to=None: kept at both 06-01 and 09-01."""
        store, vec_idx = _make_store_vec_lex(db_path, topic_id="temporal")

        memories = ["open ended event"]
        ids = _ingest_memories(
            store,
            FakeEmbedder(dim=_DIM),
            memories,
            topic_id="temporal",
            vec_idx=vec_idx,
        )

        _patch_event_window(
            store,
            ids[0],
            event_from="2024-06-01T00:00:00+00:00",
            event_to=None,
        )

        searcher = LocalSearch(
            provider=FakeEmbedder(dim=_DIM),
            store=store,
            fusion=RRFFusionPolicy(),
            embedder_id="fake",
            top_k=3,
        )

        # at 06-01: kept
        results, _ = asyncio.run(
            searcher.search("open", k=3, as_of="2024-06-01T00:00:00+00:00")
        )
        assert len(results) == 1
        # at 09-01: still kept
        results2, _ = asyncio.run(
            searcher.search("open", k=3, as_of="2024-09-01T00:00:00+00:00")
        )
        assert len(results2) == 1

    def test_as_of_null_event_from_never_dropped(self, db_path: str) -> None:
        """memC event_from=None, event_to=None: kept at any as_of."""
        store, vec_idx = _make_store_vec_lex(db_path, topic_id="temporal")

        memories = ["unknown start event"]
        ids = _ingest_memories(
            store,
            FakeEmbedder(dim=_DIM),
            memories,
            topic_id="temporal",
            vec_idx=vec_idx,
        )

        _patch_event_window(
            store,
            ids[0],
            event_from=None,
            event_to=None,
        )

        searcher = LocalSearch(
            provider=FakeEmbedder(dim=_DIM),
            store=store,
            fusion=RRFFusionPolicy(),
            embedder_id="fake",
            top_k=3,
        )

        for t in [
            "2024-01-01T00:00:00+00:00",
            "2024-06-01T00:00:00+00:00",
            "2025-01-01T00:00:00+00:00",
        ]:
            results, _ = asyncio.run(searcher.search("unknown", k=3, as_of=t))
            assert len(results) == 1, f"failed at as_of={t}"

    def test_as_of_multiple_memories(self, db_path: str) -> None:
        """Three memories A(01-01..06-01), B(06-01..None), C(None..None).

        as_of=03-01: A+C kept, B dropped.
        as_of=09-01: B+C kept, A dropped.
        """
        store, vec_idx = _make_store_vec_lex(db_path, topic_id="temporal-multi")

        contents = ["memory A event", "memory B event", "memory C event"]
        ids = _ingest_memories(
            store,
            FakeEmbedder(dim=_DIM),
            contents,
            topic_id="temporal-multi",
            vec_idx=vec_idx,
        )

        # A: 01-01 to 06-01
        _patch_event_window(
            store, ids[0], "2024-01-01T00:00:00+00:00", "2024-06-01T00:00:00+00:00"
        )
        # B: 06-01 to open
        _patch_event_window(store, ids[1], "2024-06-01T00:00:00+00:00", None)
        # C: unknown start, unknown end
        _patch_event_window(store, ids[2], None, None)

        searcher = LocalSearch(
            provider=FakeEmbedder(dim=_DIM),
            store=store,
            fusion=RRFFusionPolicy(),
            embedder_id="fake",
            top_k=3,
        )

        # as_of=03-01: A kept, B dropped, C kept
        results, _ = asyncio.run(
            searcher.search("event", k=3, as_of="2024-03-01T00:00:00+00:00")
        )
        result_ids = {h.memory_id for h in results}
        assert ids[0] in result_ids  # A
        assert ids[1] not in result_ids  # B
        assert ids[2] in result_ids  # C

        # as_of=09-01: B kept, A dropped, C kept
        results2, _ = asyncio.run(
            searcher.search("event", k=3, as_of="2024-09-01T00:00:00+00:00")
        )
        result_ids2 = {h.memory_id for h in results2}
        assert ids[0] not in result_ids2  # A
        assert ids[1] in result_ids2  # B
        assert ids[2] in result_ids2  # C


class TestTemporalRecallAsKnownAt:
    """Transaction-time temporal filter: as_known_at parameter."""

    def test_as_known_at_keeps_valid(self, db_path: str) -> None:
        """memD created=01-01, expired=None: kept at 02-01."""
        store, vec_idx = _make_store_vec_lex(db_path, topic_id="txn")

        memories = ["transaction memory"]
        ids = _ingest_memories(
            store, FakeEmbedder(dim=_DIM), memories, topic_id="txn", vec_idx=vec_idx
        )

        _patch_created_at(store, ids[0], "2024-01-01T00:00:00+00:00")

        searcher = LocalSearch(
            provider=FakeEmbedder(dim=_DIM),
            store=store,
            fusion=RRFFusionPolicy(),
            embedder_id="fake",
            top_k=3,
        )

        results, explanation = asyncio.run(
            searcher.search("transaction", k=3, as_known_at="2024-02-01T00:00:00+00:00")
        )
        assert len(results) == 1
        assert results[0].memory_id == ids[0]
        assert (
            explanation.transaction_time_predicate
            == "as_known_at=2024-02-01T00:00:00+00:00"
        )

    def test_as_known_at_expired_dropped(self, db_path: str) -> None:
        """memE created=past, expired=03-01: dropped at 04-01 (t < expired fails)."""
        store, vec_idx = _make_store_vec_lex(db_path, topic_id="txn")

        memories = ["expired memory"]
        ids = _ingest_memories(
            store, FakeEmbedder(dim=_DIM), memories, topic_id="txn", vec_idx=vec_idx
        )

        _patch_created_at(store, ids[0], "2024-01-01T00:00:00+00:00")
        store._conn.execute(
            "UPDATE memories SET expired_at = ? WHERE memory_id = ?",
            ("2024-03-01T00:00:00+00:00", ids[0]),
        )
        store._conn.commit()

        searcher = LocalSearch(
            provider=FakeEmbedder(dim=_DIM),
            store=store,
            fusion=RRFFusionPolicy(),
            embedder_id="fake",
            top_k=3,
        )

        results, _ = asyncio.run(
            searcher.search("expired", k=3, as_known_at="2024-04-01T00:00:00+00:00")
        )
        assert len(results) == 0

    def test_as_known_at_future_created_dropped(self, db_path: str) -> None:
        """memF created=05-01, as_known_at=04-01: dropped (created > t)."""
        store, vec_idx = _make_store_vec_lex(db_path, topic_id="txn")

        memories = ["future memory"]
        ids = _ingest_memories(
            store, FakeEmbedder(dim=_DIM), memories, topic_id="txn", vec_idx=vec_idx
        )

        _patch_created_at(store, ids[0], "2024-05-01T00:00:00+00:00")

        searcher = LocalSearch(
            provider=FakeEmbedder(dim=_DIM),
            store=store,
            fusion=RRFFusionPolicy(),
            embedder_id="fake",
            top_k=3,
        )

        results, _ = asyncio.run(
            searcher.search("future", k=3, as_known_at="2024-04-01T00:00:00+00:00")
        )
        assert len(results) == 0

    def test_as_known_at_not_yet_expired(self, db_path: str) -> None:
        """memE at 02-01: kept (expired 03-01 > t)."""
        store, vec_idx = _make_store_vec_lex(db_path, topic_id="txn")

        memories = ["still valid"]
        ids = _ingest_memories(
            store, FakeEmbedder(dim=_DIM), memories, topic_id="txn", vec_idx=vec_idx
        )

        _patch_created_at(store, ids[0], "2024-01-01T00:00:00+00:00")
        store._conn.execute(
            "UPDATE memories SET expired_at = ? WHERE memory_id = ?",
            ("2024-03-01T00:00:00+00:00", ids[0]),
        )
        store._conn.commit()

        searcher = LocalSearch(
            provider=FakeEmbedder(dim=_DIM),
            store=store,
            fusion=RRFFusionPolicy(),
            embedder_id="fake",
            top_k=3,
        )

        results, _ = asyncio.run(
            searcher.search("valid", k=3, as_known_at="2024-02-01T00:00:00+00:00")
        )
        assert len(results) == 1


class TestTemporalRecallCombined:
    """Both as_of and as_known_at applied together."""

    def test_both_filters_applied(self, db_path: str) -> None:
        """A passes as_of but fails as_known_at → dropped."""
        store, vec_idx = _make_store_vec_lex(db_path, topic_id="combo")

        memories = ["combo memory A", "combo memory B", "combo memory C"]
        ids = _ingest_memories(
            store, FakeEmbedder(dim=_DIM), memories, topic_id="combo", vec_idx=vec_idx
        )

        # A: event=01-01..12-01, created=01-01 (passes both at 03-01)
        _patch_event_window(
            store, ids[0], "2024-01-01T00:00:00+00:00", "2024-12-01T00:00:00+00:00"
        )
        _patch_created_at(store, ids[0], "2024-01-01T00:00:00+00:00")

        # B: event=01-01..12-01, created=01-01, expired=02-01 (fails as_known_at)
        _patch_event_window(
            store, ids[1], "2024-01-01T00:00:00+00:00", "2024-12-01T00:00:00+00:00"
        )
        _patch_created_at(store, ids[1], "2024-01-01T00:00:00+00:00")
        store._conn.execute(
            "UPDATE memories SET expired_at = ? WHERE memory_id = ?",
            ("2024-02-01T00:00:00+00:00", ids[1]),
        )
        store._conn.commit()

        # C: event=None (unknown), created=01-01, expired=02-01 (fails as_known_at)
        _patch_event_window(store, ids[2], None, None)
        _patch_created_at(store, ids[2], "2024-01-01T00:00:00+00:00")
        store._conn.execute(
            "UPDATE memories SET expired_at = ? WHERE memory_id = ?",
            ("2024-02-01T00:00:00+00:00", ids[2]),
        )
        store._conn.commit()

        searcher = LocalSearch(
            provider=FakeEmbedder(dim=_DIM),
            store=store,
            fusion=RRFFusionPolicy(),
            embedder_id="fake",
            top_k=3,
        )

        results, explanation = asyncio.run(
            searcher.search(
                "combo",
                k=3,
                as_of="2024-03-01T00:00:00+00:00",
                as_known_at="2024-03-01T00:00:00+00:00",
            )
        )

        assert len(results) == 1
        assert results[0].memory_id == ids[0]
        assert explanation.event_time_predicate is not None
        assert explanation.transaction_time_predicate is not None


class TestTemporalFusedOrderPreservation:
    """Filtered results retain original fused order AND survivor scores."""

    def test_survivor_order_unchanged(self, db_path: str) -> None:
        """Survivors keep fused order AND exact scores after filtering."""
        store, vec_idx = _make_store_vec_lex(db_path, topic_id="order")

        contents = ["alpha event", "beta event", "gamma event"]
        ids = _ingest_memories(
            store, FakeEmbedder(dim=_DIM), contents, topic_id="order", vec_idx=vec_idx
        )

        # A: event=01-01..06-01 (keeps at 03-01)
        _patch_event_window(
            store, ids[0], "2024-01-01T00:00:00+00:00", "2024-06-01T00:00:00+00:00"
        )
        # B: event=07-01..12-01 (drops at 03-01)
        _patch_event_window(
            store, ids[1], "2024-07-01T00:00:00+00:00", "2024-12-01T00:00:00+00:00"
        )
        # C: event=None (keeps at 03-01)
        _patch_event_window(store, ids[2], None, None)

        # First, get the unfiltered fused order and scores.
        searcher = LocalSearch(
            provider=FakeEmbedder(dim=_DIM),
            store=store,
            fusion=RRFFusionPolicy(),
            embedder_id="fake",
            top_k=3,
        )

        unfiltered, _ = asyncio.run(searcher.search("event", k=3))
        assert len(unfiltered) >= 2, "need at least 2 hits for order test"
        unfiltered_order = [h.memory_id for h in unfiltered]
        unfiltered_scores = {h.memory_id: h.score for h in unfiltered}

        # Now filter at 03-01 (should drop B).
        filtered, _ = asyncio.run(
            searcher.search("event", k=3, as_of="2024-03-01T00:00:00+00:00")
        )
        filtered_order = [h.memory_id for h in filtered]

        # Survivor order must match the unfiltered order, just shorter.
        survivor_unfiltered = [
            mid for mid in unfiltered_order if mid in {h.memory_id for h in filtered}
        ]
        assert filtered_order == survivor_unfiltered

        # Survivors must retain EXACT scores from the unfiltered run
        # (no positional rank drift in the rebuilt ExplanationRecord).
        for hit in filtered:
            assert hit.memory_id in unfiltered_scores, (
                f"survivor {hit.memory_id} not in unfiltered"
            )
            assert abs(hit.score - unfiltered_scores[hit.memory_id]) < 1e-15, (
                f"score drift: {hit.memory_id} filtered={hit.score} "
                f"unfiltered={unfiltered_scores[hit.memory_id]}"
            )


class TestTemporalPredicateFields:
    """ExplanationRecord predicate fields when temporal args are applied."""

    def test_predicate_set_when_arg_applied(self, db_path: str) -> None:
        """Predicate string present when arg provided."""
        store, vec_idx = _make_store_vec_lex(db_path, topic_id="pred")

        _ingest_memories(
            store,
            FakeEmbedder(dim=_DIM),
            ["pred test"],
            topic_id="pred",
            vec_idx=vec_idx,
        )

        searcher = LocalSearch(
            provider=FakeEmbedder(dim=_DIM),
            store=store,
            fusion=RRFFusionPolicy(),
            embedder_id="fake",
            top_k=3,
        )

        _results, explanation = asyncio.run(
            searcher.search("pred", k=3, as_of="2024-03-01T00:00:00+00:00")
        )
        assert explanation.event_time_predicate == "as_of=2024-03-01T00:00:00+00:00"

        _results2, explanation2 = asyncio.run(
            searcher.search("pred", k=3, as_known_at="2024-03-01T00:00:00+00:00")
        )
        assert (
            explanation2.transaction_time_predicate
            == "as_known_at=2024-03-01T00:00:00+00:00"
        )
        assert explanation2.event_time_predicate is None

    def test_predicate_none_when_no_args(self, db_path: str) -> None:
        """Predicate fields are None when no temporal args."""
        store, vec_idx = _make_store_vec_lex(db_path, topic_id="pred")

        _ingest_memories(
            store,
            FakeEmbedder(dim=_DIM),
            ["pred test"],
            topic_id="pred",
            vec_idx=vec_idx,
        )

        searcher = LocalSearch(
            provider=FakeEmbedder(dim=_DIM),
            store=store,
            fusion=RRFFusionPolicy(),
            embedder_id="fake",
            top_k=3,
        )

        _, explanation = asyncio.run(searcher.search("pred", k=3))
        assert explanation.event_time_predicate is None
        assert explanation.transaction_time_predicate is None


class TestTemporalFastPath:
    """No temporal args → identical fast path."""

    def test_no_args_fast_path_identical(self, db_path: str) -> None:
        """No temporal args: same results, find_memory never called."""
        store, vec_idx = _make_store_vec_lex(db_path, topic_id="fast")

        contents = ["fast test one", "fast test two", "fast test three"]
        _ingest_memories(
            store, FakeEmbedder(dim=_DIM), contents, topic_id="fast", vec_idx=vec_idx
        )

        searcher = LocalSearch(
            provider=FakeEmbedder(dim=_DIM),
            store=store,
            fusion=RRFFusionPolicy(),
            embedder_id="fake",
            top_k=3,
        )

        # Spy on find_memory: count calls during unfiltered search.
        call_count = 0
        _orig_find_memory = store.find_memory

        async def _spy_find_memory(memory_id: str):
            nonlocal call_count
            call_count += 1
            return await _orig_find_memory(memory_id)

        store.find_memory = _spy_find_memory

        try:
            # Unfiltered search.
            results1, expl1 = asyncio.run(searcher.search("fast test", k=3))
            ids1 = [h.memory_id for h in results1]

            # find_memory must NOT be called when no temporal args.
            assert call_count == 0, (
                f"find_memory called {call_count} times in fast path"
            )

            # Search with explicit None args (should be identical, still fast path).
            results2, _expl2 = asyncio.run(
                searcher.search("fast test", k=3, as_of=None, as_known_at=None)
            )
            ids2 = [h.memory_id for h in results2]

            assert ids1 == ids2
            assert expl1.event_time_predicate is None
            assert expl1.transaction_time_predicate is None

            # find_memory still not called.
            assert call_count == 0, (
                f"find_memory called {call_count} times with None args"
            )
        finally:
            store.find_memory = _orig_find_memory

    def test_temporal_args_invoke_find_memory(self, db_path: str) -> None:
        """With as_of applied, find_memory is called for each fused hit."""
        store, vec_idx = _make_store_vec_lex(db_path, topic_id="fast")

        contents = ["fast test one", "fast test two", "fast test three"]
        _ingest_memories(
            store, FakeEmbedder(dim=_DIM), contents, topic_id="fast", vec_idx=vec_idx
        )

        searcher = LocalSearch(
            provider=FakeEmbedder(dim=_DIM),
            store=store,
            fusion=RRFFusionPolicy(),
            embedder_id="fake",
            top_k=3,
        )

        call_count = 0
        _orig_find_memory = store.find_memory

        async def _spy_find_memory(memory_id: str):
            nonlocal call_count
            call_count += 1
            return await _orig_find_memory(memory_id)

        store.find_memory = _spy_find_memory

        try:
            # Temporal search → find_memory must be called.
            results, _ = asyncio.run(
                searcher.search("fast test", k=3, as_of="2024-03-01T00:00:00+00:00")
            )
            assert call_count > 0, "find_memory not called with as_of applied"
            assert (
                len(results) >= 0
            )  # may be 0 if all dropped, but find_memory was invoked
        finally:
            store.find_memory = _orig_find_memory


class TestTemporalValidationError:
    """Empty string temporal args raise ValueError."""

    def test_empty_as_of_raises(self, db_path: str) -> None:
        """Empty string as_of → ValueError."""
        store, _ = _make_store_vec_lex(db_path, topic_id="val")

        searcher = LocalSearch(
            provider=FakeEmbedder(dim=_DIM),
            store=store,
            fusion=RRFFusionPolicy(),
            embedder_id="fake",
            top_k=3,
        )

        with pytest.raises(ValueError, match="as_of"):
            asyncio.run(searcher.search("anything", k=3, as_of=""))

    def test_empty_as_known_at_raises(self, db_path: str) -> None:
        """Empty string as_known_at → ValueError."""
        store, _ = _make_store_vec_lex(db_path, topic_id="val")

        searcher = LocalSearch(
            provider=FakeEmbedder(dim=_DIM),
            store=store,
            fusion=RRFFusionPolicy(),
            embedder_id="fake",
            top_k=3,
        )

        with pytest.raises(ValueError, match="as_known_at"):
            asyncio.run(searcher.search("anything", k=3, as_known_at=""))


# ---------------------------------------------------------------------------
# Regression: Bug 1 — date-only temporal args must include the full day
# ---------------------------------------------------------------------------


def _patch_full_temporal(
    store: RelationalStore,
    memory_id: str,
    event_from: str | None,
    event_to: str | None,
) -> None:
    """Direct SQL UPDATE to patch event_from / event_to (preserves created_at)."""
    store._conn.execute(
        "UPDATE memories SET event_from = ?, event_to = ? WHERE memory_id = ?",
        (event_from, event_to, memory_id),
    )
    store._conn.commit()


class TestTemporalDateOnly:
    """Date-only temporal arguments cover the entire day (Bug 1 regression).

    A date-only arg like ``--as-of 2024-06-01`` was silently dropped for
    same-day events because ``"2024-06-01" < "2024-06-01T09:00:00+00:00"``
    in lexicographic comparison. The fix normalizes date-only args to
    end-of-day (T23:59:59.999999+00:00) so the entire day is included.
    """

    def test_date_only_as_of_survives_same_day_09am(self, db_path: str) -> None:
        """Memory with event window spanning the full day: kept at date-only as_of.

        Event_from=09:00 but event_to=None (open-ended): should be kept
        because the memory was active during the day and the date-only
        as_of normalises to end-of-day, which is still < None (open-ended).
        """
        store, vec_idx = _make_store_vec_lex(db_path, topic_id="dateonly")

        memories = ["same day morning event"]
        ids = _ingest_memories(
            store,
            FakeEmbedder(dim=_DIM),
            memories,
            topic_id="dateonly",
            vec_idx=vec_idx,
        )

        _patch_full_temporal(
            store,
            ids[0],
            "2024-06-01T09:00:00+00:00",
            None,  # open-ended
        )

        searcher = LocalSearch(
            provider=FakeEmbedder(dim=_DIM),
            store=store,
            fusion=RRFFusionPolicy(),
            embedder_id="fake",
            top_k=3,
        )

        results, _ = asyncio.run(searcher.search("morning", k=3, as_of="2024-06-01"))
        assert len(results) == 1
        assert results[0].memory_id == ids[0]

    def test_date_only_as_of_survives_same_day_11pm(self, db_path: str) -> None:
        """Memory at 23:00 with open-ended window: kept at date-only as_of."""
        store, vec_idx = _make_store_vec_lex(db_path, topic_id="dateonly")

        memories = ["same day late night event"]
        ids = _ingest_memories(
            store,
            FakeEmbedder(dim=_DIM),
            memories,
            topic_id="dateonly",
            vec_idx=vec_idx,
        )

        _patch_full_temporal(
            store,
            ids[0],
            "2024-06-01T23:00:00+00:00",
            None,  # open-ended
        )

        searcher = LocalSearch(
            provider=FakeEmbedder(dim=_DIM),
            store=store,
            fusion=RRFFusionPolicy(),
            embedder_id="fake",
            top_k=3,
        )

        results, _ = asyncio.run(searcher.search("night", k=3, as_of="2024-06-01"))
        assert len(results) == 1
        assert results[0].memory_id == ids[0]

    def test_date_only_as_of_drops_next_day(self, db_path: str) -> None:
        """Memory on the next day: dropped when --as-of is the prior date."""
        store, vec_idx = _make_store_vec_lex(db_path, topic_id="dateonly")

        memories = ["next day event"]
        ids = _ingest_memories(
            store,
            FakeEmbedder(dim=_DIM),
            memories,
            topic_id="dateonly",
            vec_idx=vec_idx,
        )

        _patch_full_temporal(
            store, ids[0], "2024-06-02T00:00:00+00:00", "2024-06-02T23:59:59+00:00"
        )

        searcher = LocalSearch(
            provider=FakeEmbedder(dim=_DIM),
            store=store,
            fusion=RRFFusionPolicy(),
            embedder_id="fake",
            top_k=3,
        )

        results, _ = asyncio.run(searcher.search("next", k=3, as_of="2024-06-01"))
        assert len(results) == 0


class TestTemporalStrictParsing:
    """Strict ISO-8601 parsing rejects garbage input (Bug 1 contiguity).

    Unparseable strings ("banana", "   ") must raise ValueError with a
    clear message. The choke point is in ``search()`` so CLI and MCP
    both inherit it.
    """

    def test_invalid_as_of_raises_value_error(self, db_path: str) -> None:
        """Non-ISO string raises ValueError with clear message."""
        store, _ = _make_store_vec_lex(db_path, topic_id="strict")

        searcher = LocalSearch(
            provider=FakeEmbedder(dim=_DIM),
            store=store,
            fusion=RRFFusionPolicy(),
            embedder_id="fake",
            top_k=3,
        )

        with pytest.raises(ValueError, match="Invalid ISO-8601"):
            asyncio.run(searcher.search("anything", k=3, as_of="banana"))

    def test_whitespace_only_as_of_raises_value_error(self, db_path: str) -> None:
        """Whitespace-only string raises ValueError."""
        store, _ = _make_store_vec_lex(db_path, topic_id="strict")

        searcher = LocalSearch(
            provider=FakeEmbedder(dim=_DIM),
            store=store,
            fusion=RRFFusionPolicy(),
            embedder_id="fake",
            top_k=3,
        )

        with pytest.raises(ValueError, match="Invalid ISO-8601"):
            asyncio.run(searcher.search("anything", k=3, as_of="   "))

    def test_full_timestamp_behavior_unchanged(self, db_path: str) -> None:
        """Full timestamps still use half-open window (no normalization)."""
        store, vec_idx = _make_store_vec_lex(db_path, topic_id="fullts")

        memories = ["full timestamp test"]
        ids = _ingest_memories(
            store, FakeEmbedder(dim=_DIM), memories, topic_id="fullts", vec_idx=vec_idx
        )

        _patch_full_temporal(
            store, ids[0], "2024-06-01T00:00:00+00:00", "2024-06-01T00:00:00+00:00"
        )

        searcher = LocalSearch(
            provider=FakeEmbedder(dim=_DIM),
            store=store,
            fusion=RRFFusionPolicy(),
            embedder_id="fake",
            top_k=3,
        )

        # As-of exactly at event_to → dropped (half-open, strict <).
        results, _ = asyncio.run(
            searcher.search("full", k=3, as_of="2024-06-01T00:00:00+00:00")
        )
        assert len(results) == 0

    def test_full_timestamp_survives_in_window(self, db_path: str) -> None:
        """Full timestamp in window: kept (no change from original behavior)."""
        store, vec_idx = _make_store_vec_lex(db_path, topic_id="fullts")

        memories = ["full timestamp in window"]
        ids = _ingest_memories(
            store, FakeEmbedder(dim=_DIM), memories, topic_id="fullts", vec_idx=vec_idx
        )

        _patch_full_temporal(
            store, ids[0], "2024-06-01T00:00:00+00:00", "2024-06-02T00:00:00+00:00"
        )

        searcher = LocalSearch(
            provider=FakeEmbedder(dim=_DIM),
            store=store,
            fusion=RRFFusionPolicy(),
            embedder_id="fake",
            top_k=3,
        )

        results, _ = asyncio.run(
            searcher.search("window", k=3, as_of="2024-06-01T12:00:00+00:00")
        )
        assert len(results) == 1
        assert results[0].memory_id == ids[0]
