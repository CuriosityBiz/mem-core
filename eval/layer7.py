"""Layer 7 retrieval — trajectory prior (room transition model).

Sits after Layer 6 and adds a per-hit bias from the user's
trajectory (room walk history).  Trajectory prior scores hits based on
their room's transition probability from the current room in the walk.

**Eval-only spatial feature.**  Not part of tantu_core.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

from eval.layer6 import Layer6Retriever
from eval.qa_pairs import QAPair
from tantu_core.types import Hit

if TYPE_CHECKING:
    from eval.fake_embedder import FakeEmbedder
    from eval.spatial_store import MemoryStore

__all__ = [
    "Layer7Retriever",
    "TrajectoryBreakdown",
    "TrajectoryConfig",
]


# ---------------------------------------------------------------------------
# Trajectory breakdown
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrajectoryBreakdown:
    """Trajectory bias record for a single hit."""

    base_score: float
    prior_probability: float
    boost: float
    total: float


# ---------------------------------------------------------------------------
# Trajectory config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrajectoryConfig:
    """Configuration for trajectory prior (Layer 7).

    Attributes:
        prior_weight: Weight λ for trajectory prior boost.
    """

    prior_weight: float = 0.3


# ---------------------------------------------------------------------------
# Layer 7 retriever
# ---------------------------------------------------------------------------


class Layer7Retriever:
    """Trajectory-prior retrieval (Layer 7).

    Wraps Layer 6: base hits are scored against the user's trajectory
    (room walk history) and boosted by
    ``λ * P(next_room | current_room)`` for each hit's room.

    Conforms to :class:`~eval.metrics.RetrievalCallable`.

    Args:
        provider: Embedding model.
        store: Open memory store (spatial).
        config: Trajectory configuration.
        k: Default results for base call.
        scope: Optional room-level scoping.
        placement_config: Optional Layer 4 placement config.
        trajectory: Optional list of room names (walk history).
    """

    _base: Layer6Retriever
    _config: TrajectoryConfig
    _trajectory: list[str]

    last_trajectory: dict[str, TrajectoryBreakdown]

    def __init__(
        self,
        provider: FakeEmbedder,
        store: MemoryStore,
        config: TrajectoryConfig | None = None,
        *,
        k: int = 10,
        scope: dict | None = None,
        placement_config=None,
        trajectory: list[str] | None = None,
    ) -> None:
        self._base = Layer6Retriever(
            provider,
            store,
            k=k,
            scope=scope,
            placement_config=placement_config,
        )
        self._config = config if config is not None else TrajectoryConfig()
        self._trajectory = trajectory or []
        self.last_trajectory = {}

    # -- Room transition model --------------------------------------------

    @property
    def current_room(self) -> str | None:
        """Last room in the walk, or None if no walk state."""
        if not self._trajectory:
            return None
        return self._trajectory[-1]

    @property
    def transition_probabilities(self) -> dict[str, dict[str, float]]:
        """Edge-count normalized transition distributions for warm rooms."""
        edges: Counter = Counter()
        for i in range(len(self._trajectory) - 1):
            edges[(self._trajectory[i], self._trajectory[i + 1])] += 1

        result: dict[str, dict[str, float]] = {}
        src_counts: dict[str, int] = defaultdict(int)
        for (src, dst), count in edges.items():
            src_counts[src] += count

        for (src, dst), count in edges.items():
            if src not in result:
                result[src] = {}
            result[src][dst] = count / src_counts[src]

        return result

    def transition_distribution(self, room: str) -> dict[str, float] | None:
        """Transition distribution for *room*, or None if cold."""
        if room not in self.transition_probabilities:
            return None
        # Return a copy so mutation cannot corrupt the model
        return dict(self.transition_probabilities[room])

    @property
    def last_current_room(self) -> str | None:
        """Last seen current room (after a call)."""
        return self.current_room

    # -- RetrievalCallable ------------------------------------------------

    def __call__(
        self,
        pair: QAPair,
        *,
        k: int | None = None,
        scope: dict | None = None,
    ) -> list[Hit]:
        """Retrieve with trajectory prior scoring."""
        base_hits = self._base(pair, k=k, scope=scope)
        self.last_trajectory = {}

        if not base_hits or not self._trajectory:
            return base_hits

        current = self.current_room
        if current is None:
            return base_hits

        dist = self.transition_distribution(current)
        if dist is None:
            # Cold current room — identity with base
            return base_hits

        # Apply λ * P(next | current) boost per hit room
        boosted = []
        λ = self._config.prior_weight
        for hit in base_hits:
            mem = self._base.store.find_memory(hit.memory_id)
            hit_room = mem.room_id if mem else ""
            prior_prob = dist.get(hit_room, 0.0)
            boost = λ * prior_prob
            base_score = hit.score
            total = base_score + boost
            self.last_trajectory[hit.memory_id] = TrajectoryBreakdown(
                base_score=base_score,
                prior_probability=prior_prob,
                boost=boost,
                total=total,
            )
            boosted.append(
                Hit(
                    memory_id=hit.memory_id,
                    score=total,
                    rank=0,
                )
            )

        boosted.sort(key=lambda h: -h.score)
        return [
            Hit(memory_id=h.memory_id, score=h.score, rank=rank)
            for rank, h in enumerate(boosted, start=1)
        ]

    # -- Base accessor ----------------------------------------------------

    @property
    def base(self) -> Layer6Retriever:
        """The wrapped Layer 6 retriever."""
        return self._base

    # -- Routing latency --------------------------------------------------

    @property
    def routing_seconds(self) -> float:
        """Routing latency from wrapped chain."""
        return self._base.routing_seconds

    def reset_routing_seconds(self) -> None:
        """Reset wrapped chain's routing latency."""
        self._base.reset_routing_seconds()

    # -- Properties -------------------------------------------------------

    @property
    def provider(self) -> FakeEmbedder:
        """The embedding provider."""
        return self._base.provider

    @property
    def store(self) -> MemoryStore:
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
    def config(self) -> TrajectoryConfig:
        """The trajectory configuration."""
        return self._config
