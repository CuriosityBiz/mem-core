"""Layer 3 retrieval — cross-encoder rerank (baseline C).

Sits after a base retriever (Layer 2) and reorders the candidate set
using a cross-encoder reranker.  The reranker is the distinguishing
model of this layer; the embedding provider from the base layer is
unchanged.

Reranking is read-path only (no LLM in write path) and operates on a
fixed candidate set — it never injects unseen document ids.

No tantu_core imports — standalone eval module.
"""

from __future__ import annotations

import hashlib
from typing import Any, Protocol, runtime_checkable

from eval._store.types import Hit, Scope
from eval.embeddings import EmbeddingProvider
from eval.layer2 import Layer2Retriever
from eval.qa_pairs import QAPair
from eval.store import MemoryStore

__all__ = [
    "CANDIDATE_EXPAND_FACTOR",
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
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class Reranker(Protocol):
    """Cross-encoder reranker interface for the eval harness.

    One model pinned per layer run (MemDelta protocol constraint).

    Methods:
        rerank: Score a set of documents against a query.
        model_id: Canonical identifier of the underlying model.
    """

    def rerank(self, query: str, docs: list[str]) -> list[float]:
        """Score *docs* against *query*.

        Args:
            query: The query text.
            docs: Documents to score (order is significant).

        Returns:
            List of float scores, one per document, in the same order
            as *docs*.  Higher scores indicate better relevance.
        """
        ...

    def model_id(self) -> str:
        """Return the canonical model identifier."""
        ...


# ---------------------------------------------------------------------------
# FakeReranker (deterministic, no real model)
# ---------------------------------------------------------------------------


class FakeReranker:
    """Deterministic reranker for tests.

    Maps each (query, doc) pair to a score in [0, 1) via MD5 hash.
    Identical inputs always produce identical scores, across runs and
    processes.

    Does **not** load or call any real model.
    """

    # -- Reranker ----------------------------------------------------------

    def rerank(self, query: str, docs: list[str]) -> list[float]:
        """Score *docs* against *query* using hash-based scoring.

        Args:
            query: Query text.
            docs: Documents to score.

        Returns:
            List of float scores in [0, 1), one per document.
        """
        return [_fake_rerank_score(query, doc) for doc in docs]

    def model_id(self) -> str:
        """Return the fake model identifier."""
        return "fake-reranker"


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


# ---------------------------------------------------------------------------
# SentenceTransformersReranker (real PyTorch model, lazy import)
# ---------------------------------------------------------------------------


class SentenceTransformersReranker:
    """Wraps ``sentence_transformers.CrossEncoder`` behind
    :class:`Reranker`.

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
    _engine: Any | None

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

    def rerank(self, query: str, docs: list[str]) -> list[float]:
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

    def model_id(self) -> str:
        """Return the pinned model identifier."""
        return self._model_name

    # -- Internal ----------------------------------------------------------

    def _ensure_engine(self) -> Any:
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
        scope: Optional room-level scoping.
    """

    _provider: EmbeddingProvider
    _store: MemoryStore
    _reranker: Reranker
    _k: int
    _scope: Scope | None

    def __init__(
        self,
        provider: EmbeddingProvider,
        store: MemoryStore,
        reranker: Reranker | None = None,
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
            mem = self._store.find_memory(hit["memory_id"])
            contents.append(mem["content"] if mem is not None else "")

        # --- rerank --------------------------------------------------------
        scores = self._reranker.rerank(pair["question"], contents)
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
                memory_id=hit["memory_id"],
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
    def store(self) -> MemoryStore:
        """The memory store in use."""
        return self._store

    @property
    def model_id(self) -> str:
        """The reranker model id (distinguishing model of this layer)."""
        return self._reranker.model_id()
