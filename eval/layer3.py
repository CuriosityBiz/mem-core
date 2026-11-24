"""Layer 3 retrieval — cross-encoder rerank (baseline C).

Sits after a base retriever (Layer 2) and reorders the candidate set
using a cross-encoder reranker.  The reranker is the distinguishing
model of this layer; the embedding provider from the base layer is
unchanged.

Reranking is read-path only (no LLM in write path) and operates on a
fixed candidate set — it never injects unseen document ids.

Consumes tantu_core ports: ``EmbeddingProvider`` +
:class:`tantu_core.storage.RelationalStore` + :class:`tantu_core.ports.Reranker`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable

from eval._compat import async_run
from eval.layer2 import Layer2Retriever
from eval.qa_pairs import QAPair
from tantu_core.ports import EmbeddingProvider
from tantu_core.ports import Reranker as RerankerPort
from tantu_core.storage.relational_store import RelationalStore
from tantu_core.types import Hit, Scope

__all__ = [
    "CANDIDATE_EXPAND_FACTOR",
    "AsyncReranker",
    "FakeReranker",
    "Layer3Retriever",
    "Reranker",
    "SentenceTransformersReranker",
]

# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------

CANDIDATE_EXPAND_FACTOR: int = 2
"""Candidate expansion factor for the base retriever.

The base retriever fetches ``CANDIDATE_EXPAND_FACTOR * k`` documents
before reranking.  This gives the cross-encoder a wider shortlist to
reorder, analogous to the ``SUB_LIST_N_MULTIPLIER`` in Layer 2 RRF.
"""


# ---------------------------------------------------------------------------
# AsyncReranker — sync-to-async bridge for rerankers
# ---------------------------------------------------------------------------


class AsyncReranker:
    """Async wrapper around a sync reranker callable.

    Allows sync scoring functions to conform to the async
    :class:`~tantu_core.ports.Reranker` protocol.

    Args:
        scorer: Callable ``(query, docs) -> scores`` returning a list
            of float scores.
        model_id_fn: Optional callable ``() -> model_id_str``.

    Usage:
        >>> sync_reranker = AsyncReranker(
        ...     scorer=lambda q, d: [_fake_rerank_score(q, x) for x in d],
        ...     model_id_fn=lambda: "fake-reranker",
        ... )
        >>> scores = await sync_reranker.rerank("q", ["d1", "d2"])
    """

    _scorer: Callable[[str, list[str]], list[float]]
    _model_id_fn: Callable[[], str]

    def __init__(
        self,
        scorer: Callable[[str, list[str]], list[float]],
        model_id_fn: Callable[[], str] | None = None,
    ) -> None:
        self._scorer = scorer
        self._model_id_fn = model_id_fn or (lambda: "async-reranker")

    async def rerank(self, query: str, docs: list[str]) -> list[float]:
        """Score *docs* against *query* (sync scorer)."""
        return self._scorer(query, docs)

    async def model_id(self) -> str:
        """Return model id from sync function."""
        return self._model_id_fn()


# Alias — AsyncReranker is the concrete implementation of the Reranker port.
Reranker = AsyncReranker


# ---------------------------------------------------------------------------
# FakeReranker (deterministic, no real model)
# ---------------------------------------------------------------------------


def _fake_rerank_score(query: str, doc: str) -> float:
    """Generate a deterministic score for a (query, doc) pair.

    Hashes the concatenated query and doc via MD5, maps to [0, 1).
    Different pairs produce different scores (with overwhelming
    probability), so the reranker genuinely reorders documents.

    Args:
        query: Query text.
        doc: Document text.

    Returns:
        Float score in [0, 1).
    """
    seed = int(hashlib.md5(f"{query}|||{doc}".encode()).hexdigest(), 16)
    return (seed % 10000) / 10000.0


class FakeReranker:
    """Deterministic reranker for tests (async-compatible).

    Maps each (query, doc) pair to a score in [0, 1) via MD5 hash.
    Identical inputs always produce identical scores, across runs and
    processes.

    Implements :class:`~tantu_core.ports.Reranker` directly — no
    wrapper needed.

    Does **not** load or call any real model.
    """

    async def rerank(self, query: str, docs: list[str]) -> list[float]:
        """Score *docs* against *query* using hash-based scoring.

        Args:
            query: Query text.
            docs: Documents to score.

        Returns:
            List of float scores in [0, 1), one per document.
        """
        return [_fake_rerank_score(query, doc) for doc in docs]

    async def model_id(self) -> str:
        """Return the fake model identifier."""
        return "fake-reranker"


# ---------------------------------------------------------------------------
# SentenceTransformersReranker (real PyTorch model, lazy import)
# ---------------------------------------------------------------------------


class SentenceTransformersReranker:
    """Async cross-encoder reranker backed by sentence-transformers.

    The underlying PyTorch cross-encoder model is imported and loaded
    lazily on the first call to :meth:`rerank`.  Constructor only
    validates parameters.

    Args:
        model_name: HuggingFace model id.  Defaults to
            ``BAAI/bge-reranker-base``.
        cache_folder: Optional directory for cached model files.

    Raises:
        RuntimeError: If sentence-transformers is not installed.
    """

    _model_name: str
    _cache_folder: str | None
    _engine: object | None

    def __init__(
        self,
        *,
        model_name: str = "BAAI/bge-reranker-base",
        cache_folder: str | None = None,
    ) -> None:
        self._model_name = model_name
        self._cache_folder = cache_folder
        self._engine = None

    # -- Reranker ----------------------------------------------------------

    async def rerank(self, query: str, docs: list[str]) -> list[float]:
        """Score *docs* against *query* via sentence-transformers cross-encoder.

        Lazily imports ``sentence_transformers.CrossEncoder`` and
        downloads/loads the model on first call.  Subsequent calls
        reuse the cached engine instance.

        The cross-encoder expects pairs ``[[q, d1], [q, d2], ...]``;
        this method builds that pair list internally before calling
        ``predict()``.

        Args:
            query: Query text.
            docs: Documents to score.

        Returns:
            List of float scores, one per document.

        Raises:
            RuntimeError: If sentence-transformers is not installed.
        """
        engine = self._ensure_engine()
        pairs = [[query, doc] for doc in docs]
        scores = engine.predict(pairs, convert_to_numpy=True).tolist()
        if len(scores) != len(docs):
            raise ValueError(
                f"reranker returned {len(scores)} scores for {len(docs)} docs"
            )
        return scores

    async def model_id(self) -> str:
        """Return the pinned model identifier."""
        return self._model_name

    # -- Internal ----------------------------------------------------------

    def _ensure_engine(self) -> object:
        """Return the sentence-transformers cross-encoder engine, loading lazily."""
        if self._engine is None:
            from sentence_transformers import CrossEncoder  # lazy heavy import

            self._engine = CrossEncoder(
                self._model_name,
                cache_folder=self._cache_folder,
            )
        return self._engine


# ---------------------------------------------------------------------------
# Layer 3 retriever
# ---------------------------------------------------------------------------


class Layer3Retriever:
    """Cross-encoder rerank retrieval (Layer 3 baseline).

    Fetches candidate hits from a Layer 2 base retriever, then
    reorders them using a cross-encoder reranker.  The candidate set
    is expanded by :data:`CANDIDATE_EXPAND_FACTOR` before reranking
    so that the reranker can promote documents ranked lower by the
    base retriever.

    Conforms to :class:`~eval.metrics.RetrievalCallable`.

    Args:
        provider: Embedding model for the base retriever.
        store: Open memory store.
        reranker: Cross-encoder reranker.  Defaults to
            :class:`FakeReranker` when ``None``.
        k: Default number of results (final reranked top-k).
        scope: Optional project/topic scoping.
    """

    _provider: EmbeddingProvider
    _store: RelationalStore
    _reranker: RerankerPort
    _k: int
    _scope: Scope | None

    def __init__(
        self,
        provider: EmbeddingProvider,
        store: RelationalStore,
        reranker: RerankerPort | None = None,
        *,
        k: int = 10,
        scope: Scope | None = None,
    ) -> None:
        self._provider = provider
        self._store = store
        self._reranker = reranker if reranker is not None else FakeReranker()
        self._k = k
        self._scope = scope

    # -- RetrievalCallable -------------------------------------------------

    def __call__(
        self,
        pair: QAPair,
        *,
        k: int | None = None,
        scope: Scope | None = None,
    ) -> list[Hit]:
        """Retrieve and rerank memories for a QA pair.

        Fetches candidates from a Layer 2 base retriever, retrieves
        document content, reranks with the cross-encoder, and returns
        the top-k results.

        Args:
            pair: QA pair (``question`` field is used as the query).
            k: Override default top-k (uses constructor *k* if
                ``None``).
            scope: Override default scoping.

        Returns:
            Ranked list of hits reordered by reranker scores.
        """
        top_k = k if k is not None else self._k
        effective_scope = scope if scope is not None else self._scope

        # Expanded candidate count for reranking
        n_candidates = top_k * CANDIDATE_EXPAND_FACTOR

        # --- base retrieval (Layer 2: hybrid + RRF) ------------------------
        base = Layer2Retriever(
            self._provider, self._store, k=n_candidates, scope=effective_scope
        )
        candidates = base(pair, k=n_candidates, scope=effective_scope)

        if not candidates:
            return []

        # --- fetch content for reranking -----------------------------------
        contents: list[str] = []
        for hit in candidates:
            mem = self._store.find_memory(hit.memory_id)
            contents.append(mem.content if mem is not None else "")

        # --- rerank (async → sync) -----------------------------------------
        scores = async_run(self._reranker.rerank(pair["question"], contents))
        if len(scores) != len(candidates):
            raise ValueError(
                f"reranker returned {len(scores)} scores for "
                f"{len(candidates)} candidates"
            )

        # --- build scored list and sort descending -------------------------
        scored = sorted(
            zip(candidates, scores),
            key=lambda pair_item: pair_item[1],
            reverse=True,
        )

        # --- return top-k with reranker scores and reassigned ranks --------
        return [
            Hit(
                memory_id=hit.memory_id,
                score=score,
                rank=i + 1,
            )
            for i, (hit, score) in enumerate(scored[:top_k])
        ]

    @property
    def provider(self) -> EmbeddingProvider:
        """The embedding provider in use (for the base retriever)."""
        return self._provider

    @property
    def store(self) -> RelationalStore:
        """The memory store in use."""
        return self._store

    @property
    def model_id(self) -> str:
        """The reranker model id (distinguishing model of this layer)."""
        return async_run(self._reranker.model_id())
