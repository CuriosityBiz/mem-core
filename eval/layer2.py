"""Layer 2 retrieval — hybrid vector + lexical with rank fusion.

Combines vector search (sqlite-vec KNN) and lexical search (FTS5 BM25)
using Reciprocal Rank Fusion (RRF).  This is baseline B (PLAN.md Phase 0)
against the vector-only baseline A (Layer 1).

Design rationale:
- RRF operates on ranks, not raw scores — so the two modality score
  spaces do not need normalization.
- RRF k constant (denominator offset) is 61, the empirically-recommended
  default from the RRF paper (Cohen & Lotem, SIGIR 2021).
- Each sub-list is fetched at ``2 * top_k`` to ensure a meaningful union;
  a document appearing in only one modality still receives RRF credit.
- The fused result returns ``top_k`` documents by descending RRF score.

RRF formula:

    score(d) = Σ  1 / (rrf_k + rank_in_list)     for each list containing d

Consumes tantu_core ports: ``EmbeddingProvider`` +
:class:`tantu_core.storage.RelationalStore` + ``RRFFusionPolicy``.
"""

from __future__ import annotations

from eval._compat import _sync_call
from eval.qa_pairs import QAPair
from tantu_core.ports import EmbeddingProvider
from tantu_core.storage.relational_store import RelationalStore
from tantu_core.types import Hit, Scope

__all__ = ["Layer2Retriever", "rrf_fuse"]

# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------

RRF_K: int = 61
"""RRF constant (denominator offset).

Standard default from Cohen & Lotem (SIGIR 2021).  Values in the 60-100
range produce near-identical rankings; 61 is the canonical starting point.

This is *not* the same as top-k (number of results to return).  Top-k is
controlled by the ``k`` parameter on :class:`Layer2Retriever`.
"""

SUB_LIST_N_MULTIPLIER: int = 2
"""Number of sub-list results to fetch relative to final top-k.

Fetching ``SUB_LIST_N_MULTIPLIER * top_k`` from each modality ensures
the union is large enough that a document present in only one list still
has a realistic chance of appearing in the fused top-k.  With multiplier
2 and top-k=10 we fetch 20 from each list.
"""


# ---------------------------------------------------------------------------
# Pure RRF fusion (sync — no tantu_core dependency)
# ---------------------------------------------------------------------------


def rrf_fuse(
    *lists: list[Hit],
    k: int = RRF_K,
) -> list[Hit]:
    """Fuse ranked lists using Reciprocal Rank Fusion.

    Combines multiple ranked result lists into a single ranking.  A
    document appearing in multiple lists receives cumulative credit.

    Uses the standard RRF formula:

        score(d) = Σ  1 / (k + rank_in_list)

    where *k* is the RRF constant (default :data:`RRF_K`, 61), *not*
    the top-k result count.

    Args:
        *lists: Ranked result lists.  Each list must be ordered
            best-first (rank 1 is the top hit).  Hits are identified
            by their ``memory_id`` field.
        k: RRF constant (denominator offset).

    Returns:
        Fused list of hits sorted by descending RRF score.  Ties are
        broken by the best (lowest) rank seen across any list, then by
        memory_id for deterministic output.  The ``score`` field is set
        to the fused RRF score; ``rank`` is assigned by position in the
        output list (1-based).

    """
    if not lists:
        return []

    scores: dict[str, float] = {}
    best_ranks: dict[str, int] = {}

    for lst in lists:
        for rank_idx, hit in enumerate(lst):
            rid = hit.memory_id
            rank = rank_idx + 1  # 1-based
            contribution = 1.0 / (k + rank)

            scores[rid] = scores.get(rid, 0.0) + contribution
            if rid not in best_ranks or rank < best_ranks[rid]:
                best_ranks[rid] = rank

    # Sort: descending RRF score, then ascending best rank, then memory_id
    fused = sorted(
        scores.keys(),
        key=lambda rid: (-scores[rid], best_ranks[rid], rid),
    )

    return [
        Hit(memory_id=rid, score=scores[rid], rank=i + 1) for i, rid in enumerate(fused)
    ]


# ---------------------------------------------------------------------------
# Layer 2 retriever
# ---------------------------------------------------------------------------


class Layer2Retriever:
    """Hybrid vector + lexical retrieval with RRF rank fusion.

    Embeds the query for vector search and uses the raw question text
    for lexical (FTS5 BM25) search.  Both sub-results are fused with
    :func:`rrf_fuse` and the top-k results returned.

    Conforms to :class:`~eval.metrics.RetrievalCallable` so it plugs
    directly into :func:`~eval.metrics.batch_eval`.

    Args:
        provider: Embedding model.
        store: Open memory store.
        k: Default number of results (final fused top-k).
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
        """Retrieve memories for a QA pair using hybrid search + RRF.

        Embeds ``pair["question"]`` for vector KNN and uses the raw
        question text for FTS5 lexical search.  Both lists are fused
        with Reciprocal Rank Fusion and the top-k results returned.

        Args:
            pair: QA pair (``question`` field is used as the query text).
            k: Override default top-k (uses constructor *k* if ``None``).
            scope: Override default scoping.

        Returns:
            Ranked list of hits (highest RRF score first).
        """
        top_k = k if k is not None else self._k
        effective_scope = scope if scope is not None else self._scope

        query_text = pair["question"]

        # Number of results to fetch from each sub-list.
        n = top_k * SUB_LIST_N_MULTIPLIER

        # --- vector search -------------------------------------------------
        query_emb = _sync_call(self._provider.embed_query, [query_text])[0]

        vec_hits = _sync_call(
            self._store.search_vectors,
            query_emb,
            k=n,
            scope=effective_scope,
        )

        # --- lexical search ------------------------------------------------
        lex_hits = _sync_call(
            self._store.search_lexical,
            query_text,
            k=n,
            scope=effective_scope,
        )

        # --- RRF fusion ----------------------------------------------------
        fused = rrf_fuse(vec_hits, lex_hits)
        return fused[:top_k]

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
