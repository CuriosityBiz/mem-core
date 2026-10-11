"""Layer 5 retrieval — positional bias on top of room routing.

Sits after Layer 4 (room routing with centroid-based placement) and
adds additive per-hit bias from memory metadata: recency, proximity
to room centroid, and age-based decay.  All tunable weights live in
:class:`BiasConfig` — no numeric literals in decision logic.

Bias is **read-path only**: it uses ``created_at`` and ``centroid_distance``
from the :class:`~eval._store.types.Memory` metadata.  Memory text is
**never** parsed or executed (untrusted-content invariant).

Dynaconf wiring for production tuning is planned at segment 1.3 —
this module does **not** import dynaconf.

No tantu_core imports — standalone eval module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TypedDict

from eval._store.types import Hit, Memory, Scope
from eval.embeddings import EmbeddingProvider
from eval.layer4 import Layer4Retriever, PlacementConfig
from eval.qa_pairs import QAPair
from eval.store import MemoryStore

__all__ = [
    "BiasConfig",
    "BoostBreakdown",
    "Layer5Retriever",
]


# ---------------------------------------------------------------------------
# Boost breakdown — per-hit component record
# ---------------------------------------------------------------------------


class BoostBreakdown(TypedDict):
    """Additive bias components for a single hit.

    Attributes:
        recency: Boost from how recently the memory was created.
        proximity: Boost from closeness to room centroid.
        decay: Inverse age-based penalty (younger memories favoured).
        total: Sum of components (must equal sum within float tolerance).
    """

    recency: float
    proximity: float
    decay: float
    total: float


# ---------------------------------------------------------------------------
# Bias config — all knobs, no literals in the logic
# ---------------------------------------------------------------------------


@dataclass
class BiasConfig:
    """Configuration for positional bias (Layer 5).

    All tunable weights live here.  Starting guesses are documented
    as **calibrate-me** placeholders — tune against real datasets.
    Dynaconf wiring for production use is planned at segment 1.3;
    this dataclass is eval-scoped and does **not** import dynaconf.

    Bias is **additive**: the final boost per hit is the sum of
    recency, proximity, and decay components.

    Attributes:
        recency_weight: Maximum recency boost (applied to a brand-new
            memory and decaying exponentially).  Starting guess: 0.20.
        recency_half_life_hours: Half-life for recency decay in hours.
            After this many hours, recency boost is halved.
            Starting guess: 24.
        proximity_weight: Maximum proximity boost (applied to a memory
            at centroid distance 0).  Scales linearly with closeness.
            Starting guess: 0.15.
        proximity_normalization: Divisor that maps raw centroid_distance
            to a [0, 1] range.  Values >= this threshold get zero
            proximity boost.  Starting guess: 1.0.
        decay_rate: Exponential decay rate per hour of memory age.
            Higher values penalise old memories more aggressively.
            Starting guess: 0.005.
    """

    recency_weight: float = 0.20
    recency_half_life_hours: float = 24.0
    proximity_weight: float = 0.15
    proximity_normalization: float = 1.0
    decay_rate: float = 0.005


# ---------------------------------------------------------------------------
# Layer 5 retriever
# ---------------------------------------------------------------------------


class Layer5Retriever:
    """Positional bias retrieval (Layer 5).

    Wraps :class:`~eval.layer4.Layer4Retriever` and applies additive
    per-hit bias from memory metadata after base retrieval:

    1. **Recency**:
       ``recency_weight * exp(-ln(2) * age_hours / recency_half_life_hours)``
       — newer memories get higher boost, decaying to 0.

    2. **Proximity**:
       ``proximity_weight * max(0, 1 - centroid_distance / proximity_normalization)``
       — memories closer to room centroid get higher boost.

    3. **Decay**: ``exp(-decay_rate * age_hours)``
       — gentle inverse-age penalty, always positive.

    Total boost per hit = sum of the three components (float tolerance).
    Final hit score = base score + total boost.
    Ranks are recomputed after boosting (descending by boosted score).

    Per-hit component breakdown is recorded in :attr:`last_boosts`
    after each :meth:`__call__`.

    Conforms to :class:`~eval.metrics.RetrievalCallable`.

    Args:
        provider: Embedding model for encoding queries.
        store: Open memory store.
        config: Bias configuration.  Defaults to :class:`BiasConfig`
            with documented starting guesses.
        k: Default number of results per query.
        scope: Optional room-level scoping override.
        placement_config: Optional Layer 4 placement configuration.
    """

    _base: Layer4Retriever
    _config: BiasConfig
    _memories: dict[str, Memory] | None

    last_boosts: dict[str, BoostBreakdown]
    """Per-hit boost breakdown from the last :meth:`__call__`.

    Keys are memory ids (store ids, i.e. sqlite rowids).
    The ``total`` field equals the sum of components within float
    tolerance (tested).
    """

    def __init__(
        self,
        provider: EmbeddingProvider,
        store: MemoryStore,
        config: BiasConfig | None = None,
        *,
        k: int = 10,
        scope: Scope | None = None,
        placement_config: PlacementConfig | None = None,
    ) -> None:
        self._base = Layer4Retriever(
            provider,
            store,
            placement_config if placement_config is not None else PlacementConfig(),
            k=k,
            scope=scope,
        )
        self._config = config if config is not None else BiasConfig()
        self._memories = None
        self.last_boosts = {}

    # -- RetrievalCallable -------------------------------------------------

    def __call__(
        self,
        pair: QAPair,
        *,
        k: int | None = None,
        scope: Scope | None = None,
    ) -> list[Hit]:
        """Retrieve with room routing + positional bias.

        Calls the wrapped Layer 4 retriever, then applies additive
        per-hit bias from memory metadata.  Records boost breakdown
        in :attr:`last_boosts`.

        Args:
            pair: QA pair (``question`` field is used as the query).
            k: Override default top-k.
            scope: Override default scoping.

        Returns:
            Ranked hits with boosted scores.
        """
        base_hits = self._base(pair, k=k, scope=scope)

        if not base_hits:
            self.last_boosts = {}
            return []

        # Ensure memories cache is populated.
        if self._memories is None:
            self._memories = self._load_all_memories()

        boosted: list[tuple[Hit, BoostBreakdown]] = []

        for hit in base_hits:
            mem = self._memories.get(hit["memory_id"])
            breakdown = self._compute_boost(hit, mem)
            boosted.append((hit, breakdown))

        # Sort by boosted score descending.
        boosted.sort(
            key=lambda item: item[0]["score"] + item[1]["total"],
            reverse=True,
        )

        # Build final hits with updated scores and ranks.
        result: list[Hit] = []
        self.last_boosts: dict[str, BoostBreakdown] = {}

        for rank, (hit, breakdown) in enumerate(boosted, start=1):
            result.append(
                Hit(
                    memory_id=hit["memory_id"],
                    score=hit["score"] + breakdown["total"],
                    rank=rank,
                )
            )
            self.last_boosts[hit["memory_id"]] = breakdown

        return result

    # -- Memory loading ----------------------------------------------------

    def _load_all_memories(self) -> dict[str, Memory]:
        """Load all memories from the store into a dict keyed by rowid.

        Cached for the lifetime of the retriever.

        Returns:
            Mapping from memory store id (rowid string) to Memory.
        """
        result: dict[str, Memory] = {}
        for mem in self._base.store.conn.execute(
            "SELECT rowid FROM memories ORDER BY rowid"
        ).fetchall():
            rowid = str(mem[0])
            found = self._base.store.find_memory(rowid)
            if found is not None:
                result[rowid] = found
        return result

    # -- Bias computation --------------------------------------------------

    def _compute_boost(self, hit: Hit, mem: Memory | None) -> BoostBreakdown:
        """Compute additive bias components for a single hit.

        Uses only metadata fields (created_at, centroid_distance).
        Memory text is **never** parsed or executed.

        Args:
            hit: Base hit from Layer 4.
            mem: Memory metadata (None if not found — yields zero bias).

        Returns:
            Breakdown with recency, proximity, decay, and total fields.
        """
        if mem is None:
            return {
                "recency": 0.0,
                "proximity": 0.0,
                "decay": 0.0,
                "total": 0.0,
            }

        now = datetime.now(UTC)

        # --- recency ---
        recency = self._recency_boost(mem["created_at"], now)

        # --- proximity ---
        proximity = self._proximity_boost(mem["centroid_distance"])

        # --- decay ---
        decay = self._decay_boost(mem["created_at"], now)

        total = recency + proximity + decay

        return {
            "recency": recency,
            "proximity": proximity,
            "decay": decay,
            "total": total,
        }

    def _recency_boost(self, created_at: str, now: datetime) -> float:
        """Exponential recency boost based on memory age.

        ``weight * exp(-ln(2) * age_hours / half_life_hours)``

        Monotonic: newer memory always yields boost >= older memory
        (same query/room, all else equal).

        Args:
            created_at: ISO timestamp string of memory creation.
            now: Current UTC time.

        Returns:
            Recency boost in ``[0, recency_weight]``.
        """
        try:
            created = datetime.fromisoformat(created_at)
        except ValueError, TypeError:
            return 0.0

        if created.tzinfo is None:
            created = created.replace(tzinfo=UTC)

        age_seconds = max(0.0, (now - created).total_seconds())
        age_hours = age_seconds / 3600.0

        half_life = self._config.recency_half_life_hours
        if half_life <= 0:
            return 0.0

        decay_factor = math.exp(-math.log(2) * age_hours / half_life)
        boost = self._config.recency_weight * decay_factor

        return max(0.0, boost)

    def _proximity_boost(self, centroid_distance: float) -> float:
        """Linear proximity boost based on closeness to room centroid.

        ``weight * max(0, 1 - distance / normalization)``

        Lower centroid_distance (closer to centroid) yields higher boost.

        Args:
            centroid_distance: Raw distance from room centroid
                (from Memory metadata).

        Returns:
            Proximity boost in ``[0, proximity_weight]``.
        """
        normalization = self._config.proximity_normalization
        if normalization <= 0:
            return 0.0

        factor = max(0.0, 1.0 - centroid_distance / normalization)
        boost = self._config.proximity_weight * factor

        return max(0.0, boost)

    def _decay_boost(self, created_at: str, now: datetime) -> float:
        """Inverse age decay boost.

        ``exp(-decay_rate * age_hours)``

        Younger memories get boost closer to 1.0, older memories
        decay toward 0.  Always positive and monotonically decreasing
        with age.

        Args:
            created_at: ISO timestamp string of memory creation.
            now: Current UTC time.

        Returns:
            Decay boost in ``(0, 1]``.
        """
        try:
            created = datetime.fromisoformat(created_at)
        except ValueError, TypeError:
            return 0.0

        if created.tzinfo is None:
            created = created.replace(tzinfo=UTC)

        age_seconds = max(0.0, (now - created).total_seconds())
        age_hours = age_seconds / 3600.0

        boost = math.exp(-self._config.decay_rate * age_hours)

        return max(0.0, boost)

    # -- Routing latency forwarding ----------------------------------------

    @property
    def routing_seconds(self) -> float:
        """Accumulated routing-stage latency from the wrapped Layer 4.

        Layer 5 itself adds minimal latency (per-hit boost computation);
        the dominant routing cost comes from Layer 4 centroid routing.
        This property forwards Layer 4's counter for honest reporting.
        """
        return self._base.routing_seconds

    def reset_routing_seconds(self) -> None:
        """Reset the wrapped Layer 4's routing latency accumulator."""
        self._base.reset_routing_seconds()

    # -- Properties --------------------------------------------------------

    @property
    def provider(self) -> EmbeddingProvider:
        """The embedding provider (from wrapped Layer 4)."""
        return self._base.provider

    @property
    def store(self) -> MemoryStore:
        """The memory store (from wrapped Layer 4)."""
        return self._base.store

    @property
    def model_id(self) -> str:
        """The model id of the current provider."""
        return self._base.model_id

    @property
    def config(self) -> BiasConfig:
        """The bias configuration in use."""
        return self._config

    @property
    def base(self) -> Layer4Retriever:
        """The wrapped Layer 4 retriever."""
        return self._base
