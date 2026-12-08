"""Layer 5 retrieval — positional bias on top of room routing.

Sits after Layer 4 and adds additive per-hit bias from memory metadata:
recency, proximity to room centroid, and age-based decay.

**Eval-only spatial feature.**  Not part of tantu_core.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime

from eval.layer4 import Layer4Retriever, PlacementConfig
from eval.qa_pairs import QAPair
from eval.spatial_store import MemoryStore as SpatialMemoryStore
from tantu_core.types import Hit, Memory

__all__ = [
    "BiasConfig",
    "BoostBreakdown",
    "Layer5Retriever",
]


# ---------------------------------------------------------------------------
# Boost breakdown
# ---------------------------------------------------------------------------


@dataclass
class BoostBreakdown:
    """Additive bias components for a single hit."""

    recency: float
    proximity: float
    decay: float
    total: float


# ---------------------------------------------------------------------------
# Bias config
# ---------------------------------------------------------------------------


@dataclass
class BiasConfig:
    """Configuration for positional bias (Layer 5).

    Attributes:
        recency_weight: Maximum recency boost.
        recency_half_life_hours: Half-life for recency decay.
        proximity_weight: Maximum proximity boost.
        proximity_normalization: Divisor for centroid_distance normalization.
        decay_rate: Exponential decay rate per hour.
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

    Wraps Layer 4 and applies additive per-hit bias from memory metadata.
    Conforms to :class:`~eval.metrics.RetrievalCallable`.

    Args:
        provider: Embedding model.
        store: Open memory store (spatial).
        config: Bias configuration.
        k: Default number of results.
        scope: Optional room-level scoping.
        placement_config: Optional Layer 4 placement configuration.
    """

    _base: Layer4Retriever
    _config: BiasConfig
    _memories: dict[str, Memory] | None

    last_boosts: dict[str, BoostBreakdown]

    def __init__(
        self,
        provider,  # EmbeddingProvider
        store: SpatialMemoryStore,
        config: BiasConfig | None = None,
        *,
        k: int = 10,
        scope: dict | None = None,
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

    def __call__(
        self,
        pair: QAPair,
        *,
        k: int | None = None,
        scope: dict | None = None,
    ) -> list[Hit]:
        """Retrieve with room routing + positional bias."""
        base_hits = self._base(pair, k=k, scope=scope)

        if not base_hits:
            self.last_boosts = {}
            return []

        if self._memories is None:
            self._memories = self._load_all_memories()

        boosted: list[tuple[Hit, BoostBreakdown]] = []

        for hit in base_hits:
            mem = self._memories.get(hit.memory_id)
            breakdown = self._compute_boost(hit, mem)
            boosted.append((hit, breakdown))

        boosted.sort(
            key=lambda item: item[0].score + item[1].total,
            reverse=True,
        )

        result: list[Hit] = []
        self.last_boosts = {}

        for rank, (hit, breakdown) in enumerate(boosted, start=1):
            result.append(
                Hit(
                    memory_id=hit.memory_id,
                    score=hit.score + breakdown.total,
                    rank=rank,
                )
            )
            self.last_boosts[hit.memory_id] = breakdown

        return result

    def _load_all_memories(self) -> dict[str, Memory]:
        """Load all memories from the store into a dict keyed by memory_id."""
        result: dict[str, Memory] = {}
        for row in self._base.store.conn.execute(
            "SELECT memory_id FROM memories ORDER BY rowid"
        ).fetchall():
            mid = row[0]
            found = self._base.store.find_memory(str(mid))
            if found is not None:
                result[str(mid)] = found
        return result

    def _compute_boost(self, hit: Hit, mem: Memory | None) -> BoostBreakdown:
        """Compute additive bias components for a single hit."""
        if mem is None:
            return BoostBreakdown(recency=0.0, proximity=0.0, decay=0.0, total=0.0)

        now = datetime.now(UTC)
        recency = self._recency_boost(mem.created_at, now)
        # Note: Memory dataclass doesn't have centroid_distance
        # This is an eval-only field; use 0.0 as fallback
        proximity = self._proximity_boost(0.0)
        decay = self._decay_boost(mem.created_at, now)
        total = recency + proximity + decay

        return BoostBreakdown(
            recency=recency,
            proximity=proximity,
            decay=decay,
            total=total,
        )

    def _recency_boost(self, created_at: str, now: datetime) -> float:
        """Exponential recency boost."""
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
        return max(0.0, self._config.recency_weight * decay_factor)

    def _proximity_boost(self, centroid_distance: float) -> float:
        """Linear proximity boost."""
        norm = self._config.proximity_normalization
        if norm <= 0:
            return 0.0
        factor = max(0.0, 1.0 - centroid_distance / norm)
        return max(0.0, self._config.proximity_weight * factor)

    def _decay_boost(self, created_at: str, now: datetime) -> float:
        """Inverse age decay boost."""
        try:
            created = datetime.fromisoformat(created_at)
        except ValueError, TypeError:
            return 0.0
        if created.tzinfo is None:
            created = created.replace(tzinfo=UTC)
        age_seconds = max(0.0, (now - created).total_seconds())
        age_hours = age_seconds / 3600.0
        return max(0.0, math.exp(-self._config.decay_rate * age_hours))

    @property
    def routing_seconds(self) -> float:
        """Routing latency from wrapped Layer 4."""
        return self._base.routing_seconds

    def reset_routing_seconds(self) -> None:
        """Reset wrapped Layer 4's routing latency."""
        self._base.reset_routing_seconds()

    @property
    def provider(self):
        """The embedding provider."""
        return self._base.provider

    @property
    def store(self) -> SpatialMemoryStore:
        """The memory store."""
        return self._base.store

    @property
    def model_id(self) -> str:
        """The model id."""
        import asyncio

        from eval._compat import async_run

        mid = self._base.model_id
        if asyncio.iscoroutine(mid):
            return async_run(mid)
        if callable(mid):
            mid = mid()
            if asyncio.iscoroutine(mid):
                return async_run(mid)
        return str(mid)

    @property
    def config(self) -> BiasConfig:
        """The bias configuration."""
        return self._config

    @property
    def base(self) -> Layer4Retriever:
        """The wrapped Layer 4 retriever."""
        return self._base
