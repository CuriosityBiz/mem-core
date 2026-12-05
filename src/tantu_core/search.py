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
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING

from tantu_core.config import get_settings
from tantu_core.ports import FusionPolicy, MemoryStore, QueryPreProcessor
from tantu_core.types import ExplanationRecord, Hit, Scope

if TYPE_CHECKING:
    from tantu_core.ports import EmbeddingProvider


# ---------------------------------------------------------------------------
# Temporal argument helpers (Bug 1 fix: normalize + validate date-only args)
# ---------------------------------------------------------------------------


def _parse_iso_datetime(value: str) -> datetime:
    """Parse an ISO-8601 string to a timezone-aware datetime.

    Raises ValueError with a clear message on any unparseable input.
    This is the single choke point for temporal-arg validation.
    """
    try:
        dt = datetime.fromisoformat(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid ISO-8601 temporal argument: {value!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt


def _normalize_temporal_arg(value: str) -> str:
    """Normalize a temporal argument for correct comparison semantics.

    Date-only args are treated as a snapshot at 23:59:59.999999+00:00;
    event windows that expired earlier in the day are excluded
    (half-open ``t < event_to`` holds).

    Full timestamps are normalized to UTC and rendered with ``+00:00``:
    ``Z`` → ``+00:00``, lowercase ``t`` → ``T``, fractional seconds
    normalized, and all offsets converted to UTC for consistent
    lexicographic ordering.
    """
    dt = _parse_iso_datetime(value)
    # Detect date-only via date.fromisoformat: succeeds for bare dates
    # (e.g. "2024-06-01"), raises ValueError for anything with a time
    # component.  This is correct even when the time uses a space or
    # any other single-char separator (fromisoformat is permissive on
    # the top-level parse, but date.fromisoformat is strict about the
    # absence of a time portion).
    try:
        date.fromisoformat(value)
    except ValueError:
        pass  # not a bare date
    else:
        # Extend to end-of-day so same-day events survive.
        dt = dt.replace(hour=23, minute=59, second=59, microsecond=999999)

    # Convert all inputs to UTC for consistent lexicographic comparison.
    dt = dt.astimezone(UTC)
    return dt.isoformat()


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
        >>> from tantu_core.storage.relational_store import RelationalStore
        >>> from tantu_core.vector.sqlite_vec_index import SqliteVecIndex
        >>> from tantu_core.lexical.fts5_index import FTS5Index
        >>> from tantu_core.embedding.fake_provider import FakeEmbedder
        >>> from tantu_core.fusion.rrf_fusion import RRFFusionPolicy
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
        as_of: str | None = None,
        as_known_at: str | None = None,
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
        5. **Temporal filter** (``as_of`` / ``as_known_at``): when either
           argument is provided, query each hit's memory via
           ``store.find_memory()`` and drop non-matching records.
           Survivors retain fused order; *k* may shrink.
        6. Reconstruct ``Hit`` objects from the (possibly filtered)
           ``ExplanationRecord``.

        Temporal arguments
        ------------------
        Both arguments are first normalized through the single choke
        point ``_normalize_temporal_arg``, which converts everything
        to UTC with a ``+00:00`` suffix (``Z`` → ``+00:00``,
        lowercase ``t`` → ``T``, fractions normalized, offsets
        converted to UTC).  Date-only values become
        ``T23:59:59.999999+00:00``.

        The resulting normalized strings are then compared
        lexicographically against the stored ``event_from`` /
        ``event_to`` / ``created_at`` / ``expired_at`` fields.

        *``as_of``* (event time): keep a memory iff
        ``(event_from is None or event_from <= t)`` AND
        ``(event_to is None or t < event_to)``.  NULL ``event_from``
        is never filtered out (explicit gate).  Half-open interval at
        ``event_to`` (strictly less than).

        *``as_known_at``* (transaction time): keep a memory iff
        ``created_at <= t`` AND ``(expired_at is None or t < expired_at)``.

        Args:
            query: Free-text search query.
            k: Override default top-k (uses constructor *top_k* if
                ``None``).
            scope: Override default scope (uses constructor
                *_scope* if ``None``).
            as_of: Event-time filter — keep memories whose event
                window contains *t* (ISO-8601 string, ``None`` =
                no filter).
            as_known_at: Transaction-time filter — keep memories
                that were known at time *t* (ISO-8601 string,
                ``None`` = no filter).

        Returns:
            A tuple of ``(hits, explanation)`` where *hits* is the
            top-k fused result list (``Hit.score`` = reconstructed
            RRF score, ``Hit.rank`` = positional 1..k) and
            *explanation* is the full ``ExplanationRecord``.  When
            temporal args are applied, *hits* may contain fewer than
            *k* items because temporal filtering drops non-matching
            memories post-fusion.

        Raises:
            ValueError: If *as_of* or *as_known_at* is provided as
                an empty string.
        """
        top_k = k if k is not None else self._top_k
        effective_scope = scope if scope is not None else self._scope

        # --- Validate temporal arguments (cheap guard) ----------------
        if as_of is not None and as_of == "":
            raise ValueError("as_of must be a non-empty ISO-8601 string or None")
        if as_known_at is not None and as_known_at == "":
            raise ValueError("as_known_at must be a non-empty ISO-8601 string or None")

        # --- Normalize temporal arguments (single choke point) --------
        # Date-only args must cover the entire day so same-day memories
        # are included; strict parsing catches garbage input.
        if as_of is not None:
            as_of = _normalize_temporal_arg(as_of)
        if as_known_at is not None:
            as_known_at = _normalize_temporal_arg(as_known_at)

        has_temporal = as_of is not None or as_known_at is not None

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

        # --- Temporal post-filter ---------------------------------------
        if has_temporal:
            hits, explanation = await self._temporal_filter(
                explanation, top_k, as_of, as_known_at
            )
        else:
            # Fast path: no temporal args — skip find_memory entirely.
            hits = self._reconstruct_hits(explanation, rrf_k=self._rrf_k, top_k=top_k)

        return hits, explanation

    # -- Private helpers --------------------------------------------------

    async def _temporal_filter(
        self,
        explanation: ExplanationRecord,
        top_k: int,
        as_of: str | None,
        as_known_at: str | None,
    ) -> tuple[list[Hit], ExplanationRecord]:
        """Post-fusion temporal scope filter on fused hits.

        For each memory in ``explanation.fused_order``:
        1. Look it up via ``store.find_memory()``.
        2. Apply ``as_of`` (event-time) and ``as_known_at``
           (transaction-time) predicates.
        3. Drop non-matching memories; keep original fused order.

        Rebuilds ``ExplanationRecord`` with filtered fused_order,
        legs, and rank maps, and attaches predicate strings.

        Args:
            explanation: The pre-filter ``ExplanationRecord``.
            as_of: Event-time timestamp or ``None``.
            as_known_at: Transaction-time timestamp or ``None``.

        Returns:
            ``(filtered_hits, rebuilt_explanation)``.
        """
        # --- Build predicate strings ------------------------------------
        event_pred: str | None = None
        txn_pred: str | None = None

        if as_of is not None:
            event_pred = f"as_of={as_of}"
            # event window: (event_from is None OR event_from <= t)
            #               AND (event_to is None OR t < event_to)
        if as_known_at is not None:
            txn_pred = f"as_known_at={as_known_at}"
            # created_at <= t AND (expired_at is None OR t < expired_at)

        # --- Collect surviving memory_ids in fused order ----------------
        surviving_ids: list[str] = []

        for memory_id in explanation.fused_order:
            mem = await self._store.find_memory(memory_id)

            # Defensive: if find_memory returns None, drop the hit.
            if mem is None:
                continue

            # Apply as_of (event-time) gate.
            if as_of is not None:
                t = as_of
                ef = mem.event_from
                et = mem.event_to
                # NULL event_from: never filter out (explicit gate)
                # t < event_to strictly (half-open at event_to)
                if (ef is not None and ef > t) or (et is not None and not (t < et)):
                    continue

            # Apply as_known_at (transaction-time) gate.
            if as_known_at is not None:
                t = as_known_at
                ca = mem.created_at
                ea = mem.expired_at
                if ca > t or (ea is not None and not (t < ea)):
                    continue

            surviving_ids.append(memory_id)

        # --- Rebuild ExplanationRecord with filtered data ----------------
        surviving_set = set(surviving_ids)
        filtered_vector_leg = [
            h for h in explanation.vector_leg if h.memory_id in surviving_set
        ]
        filtered_lexical_leg = [
            h for h in explanation.lexical_leg if h.memory_id in surviving_set
        ]

        # Copy original per-id ranks from the pre-filter explanation,
        # restricted to survivors (NOT positionally recomputed). This
        # ensures survivors retain exact scores from the unfiltered run.
        filtered_vector_ranks: dict[str, int] = {
            mid: explanation.vector_ranks[mid]
            for mid in surviving_ids
            if mid in explanation.vector_ranks
        }
        filtered_lexical_ranks: dict[str, int] = {
            mid: explanation.lexical_ranks[mid]
            for mid in surviving_ids
            if mid in explanation.lexical_ranks
        }

        rebuilt = ExplanationRecord(
            embedder_id=explanation.embedder_id,
            vector_leg=filtered_vector_leg,
            lexical_leg=filtered_lexical_leg,
            vector_ranks=filtered_vector_ranks,
            lexical_ranks=filtered_lexical_ranks,
            fused_order=surviving_ids,
            event_time_predicate=event_pred,
            transaction_time_predicate=txn_pred,
        )

        # Reconstruct hits from rebuilt record.
        hits = self._reconstruct_hits(rebuilt, rrf_k=self._rrf_k, top_k=top_k)

        return hits, rebuilt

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
        :class:`~tantu_core.fusion.rrf_fusion.RRFFusionPolicy`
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
