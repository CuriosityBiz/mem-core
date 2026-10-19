"""Layer 1 retrieval — vector-only baseline.

Wires an :class:`EmbeddingProvider` and a :class:`MemoryStore` into a
single :class:`RetrievalCallable`-compatible callable.  No hybrid search,
no rerank, no bias — just embed query → KNN search.

This is the baseline A against which all other layers are compared
(PLAN.md Phase 0).

No tantu_core imports — standalone eval module.
"""

from __future__ import annotations

from eval._store.types import Hit, Scope, normalize_embedding
from eval.embeddings import EmbeddingProvider
from eval.qa_pairs import QAPair
from eval.store import MemoryStore

__all__ = ["Layer1Retriever"]


class Layer1Retriever:
    """Vector-only retrieval (Layer 1 baseline).

    Takes a query, embeds it via the configured provider, and runs
    sqlite-vec KNN against the store.  Conforms to
    :class:`~eval.metrics.RetrievalCallable` so it plugs directly into
    :func:`~eval.metrics.batch_eval`.

    Args:
        provider: Embedding model (``FastEmbedProvider`` or
            ``FakeEmbedder``).
        store: Open memory store.
        k: Default number of results (passed to :meth:`MemoryStore.search_vectors`).
        scope: Optional room-level scoping.  Applied to every query
            unless overridden per-call.
    """

    _provider: EmbeddingProvider
    _store: MemoryStore
    _k: int
    _scope: Scope | None

    def __init__(
        self,
        provider: EmbeddingProvider,
        store: MemoryStore,
        *,
        k: int = 10,
        scope: Scope | None = None,
    ) -> None:
        self._provider = provider
        self._store = store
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
        """Retrieve memories for a QA pair using vector-only search.

        Embeds ``pair["question"]`` and runs KNN against the store.

        Args:
            pair: QA pair (``question`` field is used as the query text).
            k: Override default top-k (uses constructor *k* if ``None``).
            scope: Override default scoping.

        Returns:
            Ranked list of hits (highest score first).
        """
        top_k = k if k is not None else self._k
        effective_scope = scope if scope is not None else self._scope

        query_emb = self._provider.embed_query([pair["question"]])[0]
        normalized = normalize_embedding(query_emb)

        return self._store.search_vectors(
            normalized,
            k=top_k,
            scope=effective_scope,
        )

    @property
    def provider(self) -> EmbeddingProvider:
        """The embedding provider in use."""
        return self._provider

    @property
    def store(self) -> MemoryStore:
        """The memory store in use."""
        return self._store

    @property
    def model_id(self) -> str:
        """The model id of the current provider (MemDelta: one model pinned)."""
        return self._provider.model_id()
