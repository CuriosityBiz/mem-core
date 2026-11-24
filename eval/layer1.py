"""Layer 1 retrieval — vector-only baseline.

Wires an :class:`EmbeddingProvider` and a :class:`RelationalStore` into a
single :class:`RetrievalCallable`-compatible callable.  No hybrid search,
no rerank, no bias — just embed query → KNN search.

This is the baseline A against which all other layers are compared
(PLAN.md Phase 0).

Consumes tantu_core ports: ``EmbeddingProvider`` +
:class:`tantu_core.storage.RelationalStore`.
"""

from __future__ import annotations

from eval._compat import _sync_call
from eval.qa_pairs import QAPair
from tantu_core.ports import EmbeddingProvider
from tantu_core.storage.relational_store import RelationalStore
from tantu_core.types import Hit, Scope

__all__ = ["Layer1Retriever"]


class Layer1Retriever:
    """Vector-only retrieval (Layer 1 baseline).

    Takes a query, embeds it via the configured provider, and runs
    sqlite-vec KNN against the store.  Conforms to
    :class:`~eval.metrics.RetrievalCallable` so it plugs directly into
    :func:`~eval.metrics.batch_eval`.

    Args:
        provider: Embedding model.
        store: Open memory store.
        k: Default number of results (passed to :meth:`RelationalStore.search_vectors`).
        scope: Optional project/topic scoping.  Applied to every query
            unless overridden per-call.
    """

    _provider: EmbeddingProvider
    _store: RelationalStore
    _k: int
    _scope: Scope | None

    def __init__(
        self,
        provider: EmbeddingProvider,
        store: RelationalStore,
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

        query_emb = _sync_call(self._provider.embed_query, [pair["question"]])[0]

        return _sync_call(
            self._store.search_vectors, query_emb, k=top_k, scope=effective_scope
        )

    @property
    def provider(self) -> EmbeddingProvider:
        """The embedding provider in use."""
        return self._provider

    @property
    def store(self) -> RelationalStore:
        """The memory store in use."""
        return self._store

    @property
    def model_id(self) -> str:
        """The model id of the current provider (MemDelta: one model pinned)."""
        import asyncio

        from eval._compat import async_run

        mid = self._provider.model_id
        if asyncio.iscoroutine(mid):
            return async_run(mid)
        if callable(mid):
            mid = mid()
            if asyncio.iscoroutine(mid):
                return async_run(mid)
        return str(mid)
