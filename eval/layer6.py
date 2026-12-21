"""Layer 6 retrieval — strand spreading (spreading activation).

Walker cascade: BASE → SPREAD → RERANK → TIERS.  Layer 6 sits after
Layer 5: base hits act as seed memories, and spreading activation walks
intra-room strand edges to pull in adjacent memories.

**Phase 0 stand-in for the strand graph.**  Adjacency is derived
in-memory from cosine similarity of stored embeddings (edge_threshold).
This is an eval-only spatial feature, not part of mem_core.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

from eval.layer5 import Layer5Retriever
from eval.qa_pairs import QAPair
from mem_core.types import Hit, Scope

__all__ = [
    "Layer6Retriever",
    "SpreadBreakdown",
    "SpreadingConfig",
]


# ---------------------------------------------------------------------------
# Spread breakdown
# ---------------------------------------------------------------------------


@dataclass
class SpreadBreakdown:
    """Spread contribution record for a single hit."""

    spread: float
    seeds: dict[str, float]
    hops: int
    total: float


# ---------------------------------------------------------------------------
# Spreading config
# ---------------------------------------------------------------------------


@dataclass
class SpreadingConfig:
    """Configuration for strand spreading.

    Attributes:
        edge_threshold: Min cosine similarity for a strand edge.
        decay_factor: Per-hop decay multiplier.
        max_hops: Hard cap on propagation depth.
        spread_weight: Max additive spread boost.
        energy_floor: Contributions below this are pruned.
    """

    edge_threshold: float = 0.70
    decay_factor: float = 0.70
    max_hops: int = 2
    spread_weight: float = 0.15
    energy_floor: float = 0.01


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(ax * bx for ax, bx in zip(a, b))
    norm_a = math.sqrt(sum(ax * ax for ax in a))
    norm_b = math.sqrt(sum(bx * bx for bx in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(dot / (norm_a * norm_b))


# ---------------------------------------------------------------------------
# Layer 6 retriever
# ---------------------------------------------------------------------------


class Layer6Retriever:
    """Strand-spreading retrieval (Layer 6).

    Wraps Layer 5: seeds from base hits, spreads via in-room adjacency,
    merges spread hits, re-ranks.  Conforms to :class:`~eval.metrics.RetrievalCallable`.

    Args:
        provider: Embedding model.
        store: Open memory store (spatial).
        config: Spreading configuration.
        k: Default results for base call.
        scope: Optional room-level scoping.
        placement_config: Optional Layer 4 placement config.
    """

    _base: Layer5Retriever
    _config: SpreadingConfig
    _adjacency_cache: dict[str, dict[str, dict[str, float]]]

    last_spreads: dict[str, SpreadBreakdown]

    def __init__(
        self,
        provider,  # EmbeddingProvider
        store,  # SpatialMemoryStore
        config: SpreadingConfig | None = None,
        *,
        k: int = 10,
        scope: dict | None = None,
        placement_config=None,
    ) -> None:
        self._base = Layer5Retriever(
            provider,
            store,
            k=k,
            scope=scope,
            placement_config=placement_config,
        )
        self._config = config if config is not None else SpreadingConfig()
        self._adjacency_cache = {}
        self.last_spreads = {}

    def __call__(
        self,
        pair: QAPair,
        *,
        k: int | None = None,
        scope: dict | None = None,
    ) -> list[Hit]:
        """Retrieve with spreading activation over in-room adjacency."""
        base_hits = self._base(pair, k=k, scope=scope)
        self.last_spreads = {}

        if not base_hits:
            return base_hits

        # Resolve seeds + rooms from base hits
        hit_rooms: dict[str, str] = {}
        for hit in base_hits:
            mem = self._base.store.find_memory(hit.memory_id)
            if mem is not None and mem.room_id:
                hit_rooms[hit.memory_id] = mem.room_id
        seed_ids = [sid for sid in hit_rooms if hit_rooms[sid]]
        if not seed_ids:
            return base_hits

        rooms = self._resolve_rooms(set(hit_rooms.values()), scope)
        seed_ids = [sid for sid in seed_ids if hit_rooms[sid] in rooms]
        if not rooms or not seed_ids:
            return base_hits

        # Spreading activation
        contributions: dict[str, dict[str, float]] = {}
        spread_hops: dict[str, int] = {}
        seed_set = set(seed_ids)

        for room_id in sorted(rooms):
            adjacency = self._adjacency_for(room_id)
            if not adjacency:
                continue
            for seed_id in seed_ids:
                if seed_id not in adjacency:
                    continue
                for node, (energy, first_hop) in self._propagate_from_seed(
                    seed_id, adjacency
                ).items():
                    if node in seed_set:
                        continue
                    per_seed = contributions.setdefault(node, {})
                    per_seed[seed_id] = per_seed.get(seed_id, 0.0) + energy
                    previous = spread_hops.get(node)
                    if previous is None or first_hop < previous:
                        spread_hops[node] = first_hop

        breakdowns: dict[str, SpreadBreakdown] = {}
        final = list(base_hits)
        for node, per_seed in contributions.items():
            total = sum(per_seed.values())
            breakdowns[node] = SpreadBreakdown(
                spread=total, seeds=per_seed, hops=spread_hops[node], total=total
            )
            final.append(Hit(memory_id=node, score=total, rank=0))

        final.sort(key=lambda hit: (-hit.score, hit.memory_id))
        result = [
            Hit(memory_id=hit.memory_id, score=hit.score, rank=rank)
            for rank, hit in enumerate(final, start=1)
        ]
        self.last_spreads = breakdowns
        return result

    def _resolve_rooms(
        self,
        hit_rooms: set[str],
        scope: Scope | None = None,
    ) -> set[str]:
        """Clamp spread room set to valid rooms in the store.

        Optionally filters by scope (project/topic/room_id).
        """
        if scope is not None:
            room_id = (
                scope.get("room_id")
                if isinstance(scope, dict)
                else getattr(scope, "room_id", None)
            )
            if room_id:
                return {r for r in hit_rooms if r == room_id}
        return hit_rooms

    def _adjacency_for(self, room_id: str) -> dict[str, dict[str, float]]:
        """Derive (or return cached) in-room adjacency for a room."""
        cached = self._adjacency_cache.get(room_id)
        if cached is not None:
            return cached

        # NOTE (single-copy audit): ``self._base.store`` is the eval
        # fixture (eval.spatial_store.MemoryStore) whose self-contained
        # schema keeps its own ``embedding BLOB`` column by design — NOT
        # the production schema (migration 005 dropped it; vectors live
        # only in the Lance table).  Production read paths never SELECT
        # the blob.
        rows = self._base.store.conn.execute(
            "SELECT memory_id, embedding FROM memories WHERE room_id = ? ORDER BY rowid",  # noqa: E501,
            (room_id,),
        ).fetchall()

        adjacency: dict[str, dict[str, float]] = {}
        if rows:
            ids: list[str] = []
            vecs: list[list[float]] = []
            for row in rows:
                ids.append(row[0])
                blob = row[1]
                dim = len(blob) // 4 if blob else 0
                if dim > 0:
                    vecs.append(list(struct.unpack(f"<{dim}f", blob)))

            threshold = self._config.edge_threshold
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    sim = _cosine_similarity(vecs[i], vecs[j])
                    if sim >= threshold:
                        adjacency.setdefault(ids[i], {})[ids[j]] = sim
                        adjacency.setdefault(ids[j], {})[ids[i]] = sim

        self._adjacency_cache[room_id] = adjacency
        return adjacency

    def _propagate_from_seed(
        self,
        seed_id: str,
        adjacency: dict[str, dict[str, float]],
    ) -> dict[str, tuple[float, int]]:
        """Spread activation from one seed over the adjacency graph."""
        config = self._config
        energies: dict[str, tuple[float, int]] = {}
        frontier: dict[str, float] = {seed_id: 1.0}

        for hop in range(1, config.max_hops + 1):
            hop_scale = config.spread_weight * config.decay_factor**hop
            next_frontier: dict[str, float] = {}

            for node, path_weight in frontier.items():
                node_edges = adjacency.get(node)
                if not node_edges:
                    continue
                for neighbor, edge_weight in node_edges.items():
                    if neighbor == seed_id:
                        continue
                    path = path_weight * edge_weight
                    contribution = path * hop_scale
                    if contribution < config.energy_floor:
                        continue
                    energy, first_hop = energies.get(neighbor, (0.0, 0))
                    energies[neighbor] = (
                        energy + contribution,
                        first_hop if first_hop else hop,
                    )
                    next_frontier[neighbor] = next_frontier.get(neighbor, 0.0) + path

            frontier = next_frontier
            if not frontier:
                break

        return energies

    @property
    def routing_seconds(self) -> float:
        """Routing latency from wrapped chain."""
        return self._base.routing_seconds

    def reset_routing_seconds(self) -> None:
        """Reset wrapped chain's routing latency."""
        self._base.reset_routing_seconds()

    @property
    def provider(self):
        """The embedding provider."""
        return self._base.provider

    @property
    def store(self):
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
    def config(self) -> SpreadingConfig:
        """The spreading configuration."""
        return self._config

    @property
    def base(self) -> Layer5Retriever:
        """The wrapped Layer 5 retriever."""
        return self._base
