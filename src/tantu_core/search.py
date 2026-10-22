"""LocalSearch — the read path (hybrid retrieval + RRF fusion).

Orchestrates the full retrieval pipeline:

    query → optional prefix → embed → vector leg
                │
                └→ lex leg (same query or prefix)
                    │
                    └→ RRF fuse (ExplanationRecord) → top-k Hits

RRF score reconstruction
------------------------
The fused Hit list is reconstructable WITHOUT duplicating tie-break logic.
The ``ExplanationRecord.fused_order`` is the authoritative ordering;
per-id RRF score = ``Σ 1/(rrf_k + leg_rank[id])`` summed over legs
present, using ``explanation.vector_ranks`` / ``lexical_ranks`` directly.

The reconstruction here is the closed-form of the same math performed
by ``RRFFusionPolicy.rrf_fuse`` (no adapter edit, no
core→adapter import).

Prefix composition
------------------
*Default path:* ``provider.embed_query([query])`` — prefix comes from
the config preset, applied query-side by the embedding provider.
*Optional:* a ``QueryPreProcessor`` injected at construction; its
``process([query])`` output is what is embedded AND what the lexical
leg searches (pre-processing applies to both query legs; documents
never touched).  ``None`` → raw query.

Per-leg fetch
-------------
``per_leg_k = top_k * 2`` (eval ``SUB_LIST_N_MULTIPLIER=2`` — kept
as the same constant name and docstring).

Return
------
``async def search(self, query: str, *, k: int | None = None,
scope: Scope | None = None) -> tuple[list[Hit], ExplanationRecord]`` —
top-k fused hits (``Hit.score`` = reconstructed RRF score,
``Hit.rank`` = positional 1..k) + the full ``ExplanationRecord``.

Scope
-----
Passed through to both legs unchanged (adapters push down); no scope
filtering in this module.

Design source: design.md §3 (hybrid baseline), §5 (config object).
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from tantu_core.config import get_settings
from tantu_core.ports import FusionPolicy, MemoryStore, QueryPreProcessor
from tantu_core.types import ExplanationRecord, Hit, Scope

if TYPE_CHECKING:
    from tantu_core.ports import EmbeddingProvider


# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------

SUB_LIST_N_MULTIPLIER: int = 2
"""Number of sub-list results to fetch relative to final top-k.

Fetching ``SUB_LIST_N_MULTIPLIER * top_k`` from each modality ensures
the union is large enough that a document present in only one list
still has a realistic chance of appearing in the fused top-k.  With
multiplier 2 and top-k=3 we fetch 6 from each list.

Identical to ``eval.layer2.SUB_LIST_N_MULTIPLIER``.
"""


class LocalSearch:
    """Hybrid vector + lexical retrieval with RRF rank fusion.

    Orchestrates the full read path: optional prefix → embedding →
    vector leg + lexical leg → RRF fusion → top-k.

    The embedder id is forwarded to the fusion policy for the
    ``ExplanationRecord``.  The ``rrf_k`` parameter defaults to
    ``get_settings().fusion.k`` (61) — this MUST equal the fusion
    policy's RRF constant (they share the same config source).

    Args:
        provider: Embedding provider for query-side embedding.
        store: Memory store (provides ``search_vectors`` and
            ``search_lexical``).
        fusion: Fusion policy (RRF adapter).
        embedder_id: Embedding model identifier forwarded to the
            fusion policy for the ``ExplanationRecord``.  Defaults
            to ``""``.
        query_preprocessor: Optional query pre-processor. When
            provided, its ``process([query])`` output is what is
            embedded AND what the lexical leg searches (both
            query-side; documents never touched).  ``None`` → raw
            query.
        rrf_k: RRF constant (denominator offset).  Defaults to
            ``get_settings().fusion.k`` (61).  Must equal the
            fusion policy's own ``rrf_k`` — both read from the
            same config source.
        top_k: Default number of results to return.  Defaults to
            ``get_settings().retrieval.k`` (3).
        scope: Optional default project/topic scoping.  Can be
            overridden per-call.

    Usage:
        >>> import asyncio
        >>> from tantu_core.adapters.relational_store import RelationalStore
        >>> from tantu_core.adapters.sqlite_vec_index import SqliteVecIndex
        >>> from tantu_core.adapters.fts5_index import FTS5Index
        >>> from tantu_core.adapters.fake_provider import FakeEmbedder
        >>> from tantu_core.adapters.rrf_fusion import RRFFusionPolicy
        >>> from tantu_core.search import LocalSearch
        >>> # (setup omitted — see tests for full pattern)
        >>> # results, explanation = await searcher.search("mitochondria", k=5)
    """

    _provider: EmbeddingProvider
    _store: MemoryStore
    _fusion: FusionPolicy
    _preprocessor: QueryPreProcessor | None
    _rrf_k: int
    _top_k: int
    _scope: Scope | None

    def __init__(
        self,
        provider: EmbeddingProvider,
        store: MemoryStore,
        fusion: FusionPolicy,
        *,
        embedder_id: str = "",
        query_preprocessor: QueryPreProcessor | None = None,
        rrf_k: int | None = None,
        top_k: int | None = None,
        scope: Scope | None = None,
    ) -> None:
        """Create a LocalSearch instance.

        Args:
            provider: Embedding provider for query-side embedding.
            store: Memory store for ``search_vectors`` and
                ``search_lexical``.
            fusion: Fusion policy (RRF adapter).
            embedder_id: Embedding model id forwarded to fusion
                policy for the ``ExplanationRecord``.
            query_preprocessor: Optional pre-processor.  Its
                ``process([query])`` output is what is embedded AND
                what the lexical leg searches.  ``None`` → raw
                query.
            rrf_k: RRF constant.  Defaults to
                ``get_settings().fusion.k`` (61).
            top_k: Default result count.  Defaults to
                ``get_settings().retrieval.k`` (3).
            scope: Optional default scope.
        """
        self._provider = provider
        self._store = store
        self._fusion = fusion
        self._preprocessor = query_preprocessor

        if rrf_k is not None:
            self._rrf_k = rrf_k
        else:
            self._rrf_k = get_settings().fusion.k

        if top_k is not None:
            self._top_k = top_k
        else:
            self._top_k = get_settings().retrieval.k

        # Forward embedder_id to the fusion policy.
        # RRFFusionPolicy exposes _embedder_id for this purpose.
        if embedder_id and hasattr(self._fusion, "_embedder_id"):
            self._fusion._embedder_id = embedder_id

        self._scope = scope

    # -- Public API -------------------------------------------------------

    async def search(
        self,
        query: str,
        *,
        k: int | None = None,
        scope: Scope | None = None,
    ) -> tuple[list[Hit], ExplanationRecord]:
        """Execute hybrid retrieval and return top-k hits with explanation.

        Full pipeline:

        1. Apply optional ``query_preprocessor.process([query])``.
           When ``None``, use the raw query.
        2. Embed the (possibly prefixed) query via
           ``provider.embed_query([query])``.
        3. Run both retrieval legs with ``per_leg_k = top_k * 2``:
           ``search_vectors(query_embedding, k=per_leg_k, scope)``
           + ``search_lexical(query, k=per_leg_k, scope)``.
        4. Fuse with the injected ``FusionPolicy`` (RRF).
        5. Reconstruct ``Hit`` objects from the ``ExplanationRecord``:
           per-id RRF score = ``Σ 1/(rrf_k + rank)`` summed over
           legs where the id appears in the rank map; rank = fused
           position + 1.  Truncate to top-k.

        Args:
            query: Free-text search query.
            k: Override default top-k (uses constructor *top_k* if
                ``None``).
            scope: Override default scope (uses constructor
                *_scope* if ``None``).

        Returns:
            A tuple of ``(hits, explanation)`` where *hits* is the
            top-k fused result list (``Hit.score`` = reconstructed
            RRF score, ``Hit.rank`` = positional 1..k) and
            *explanation* is the full ``ExplanationRecord``.
        """
        top_k = k if k is not None else self._top_k
        effective_scope = scope if scope is not None else self._scope

        # --- Preprocess query (optional prefix) -------------------------
        processed_query = query
        if self._preprocessor is not None:
            processed_texts = await self._preprocessor.process([query])
            processed_query = processed_texts[0]

        # --- Embed query ------------------------------------------------
        query_embedding = await self._provider.embed_query([processed_query])
        query_vector = query_embedding[0]

        # --- Per-leg fetch: top_k * 2 from each leg ---------------------
        per_leg_k = top_k * SUB_LIST_N_MULTIPLIER

        # --- Execute both legs concurrently -----------------------------
        vec_hits, lex_hits = await asyncio.gather(
            self._store.search_vectors(
                query_vector, k=per_leg_k, scope=effective_scope
            ),
            self._store.search_lexical(
                processed_query, k=per_leg_k, scope=effective_scope
            ),
        )

        # --- Fuse with RRF policy ---------------------------------------
        explanation = await self._fusion.fuse(vec_hits, lex_hits, k=top_k)

        # --- Reconstruct Hits from ExplanationRecord --------------------
        # The fused_order is the authoritative ranking (no tie-break
        # duplication).  Per-id RRF score = Σ 1/(rrf_k + rank) over
        # legs present, reconstructed from the rank maps.
        hits = self._reconstruct_hits(explanation, rrf_k=self._rrf_k, top_k=top_k)

        return hits, explanation

    # -- Private helpers --------------------------------------------------

    @staticmethod
    def _reconstruct_hits(
        explanation: ExplanationRecord,
        *,
        rrf_k: int,
        top_k: int,
    ) -> list[Hit]:
        """Reconstruct Hit objects from an ExplanationRecord.

        Computes per-id RRF score as the closed-form sum:
        ``Σ 1/(rrf_k + leg_rank[id])`` over legs where *id* appears
        in the rank map.  Rank is the positional index (+1) in
        ``fused_order``.

        This is equivalent to the scoring math in
        :class:`~tantu_core.adapters.rrf_fusion.RRFFusionPolicy`
        but reads directly from the explanation record — no tie-break
        logic duplication.

        Args:
            explanation: The fused ``ExplanationRecord``.
            rrf_k: RRF constant (must match the fusion policy's
                constant).
            top_k: Number of hits to return.

        Returns:
            List of ``Hit`` objects with reconstructed scores and
            positional ranks.
        """
        # Compute per-id RRF score from rank maps.
        id_scores: dict[str, float] = {}

        for memory_id, rank in explanation.vector_ranks.items():
            id_scores[memory_id] = id_scores.get(memory_id, 0.0) + (
                1.0 / (rrf_k + rank)
            )

        for memory_id, rank in explanation.lexical_ranks.items():
            id_scores[memory_id] = id_scores.get(memory_id, 0.0) + (
                1.0 / (rrf_k + rank)
            )

        # Build hits in fused_order, truncated to top_k.
        return [
            Hit(memory_id=mid, score=id_scores[mid], rank=i + 1)
            for i, mid in enumerate(explanation.fused_order[:top_k])
        ]
