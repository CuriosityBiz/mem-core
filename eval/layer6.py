"""Layer 6 retrieval — strand spreading (spreading activation).

Walker cascade: BIAS → SPREAD → RERANK → TIERS.  Layer 6 sits after
Layer 5 (positional bias): base hits from the wrapped Layer 5 act as
seed memories, and spreading activation walks intra-room strand edges
to pull in adjacent memories the direct vector search missed.

**Phase 0 stand-in for the strand graph.**  The real strand graph
(``strands`` table, ``link_type ∈ {near, caused, supersedes}``, weight
f32 — design.md §2) is introduced by migration-1 in Phase 1.  Because
the Phase 0 store schema has no strand table, adjacency is **derived
in-memory at retrieval time**: for the memories of the requested room,
an edge exists between two memories when the cosine similarity of
their stored embeddings is >= ``edge_threshold``, same-room only.
This is an honest fixture-level stand-in for the Scribe Linker's
output, not a replacement for it; Phase 1 swaps derivation for the
``GraphStore`` port (``paged_walk`` / ``spread_weights``, design.md
§4.4/§4.7) behind the same retriever interface.

**Determinism.**  No randomness anywhere in this module: adjacency
derivation, edge weights, propagation, ranking, and tie-breaks are all
deterministic functions of (store contents, config, seeds).

**Scope safety (hard gate).**  Spreading never introduces a memory
outside the requested scope: the spread room set is derived from the
base hits' rooms and defensively clamped to the effective scope, and
adjacency is same-room only, so every spread-introduced hit is both
in-scope and adjacency-reachable from a seed within ``max_hops``
(property-tested).

**Untrusted-content invariant.**  Only memory ids and stored
embeddings are read.  Memory text is **never** parsed or executed.

Dynaconf wiring for production tuning is planned at segment 1.3 —
this module does **not** import dynaconf.

No tantu_core imports — standalone eval module.

Note on the adjacency cache: it is cached per room on the instance for
retrieval speed.  Eval fixtures ingest before retrieval and never
mutate a room's memories afterwards, so cache invalidation is not
needed for the harness (documented limitation; Phase 1's GraphStore
behind the port owns invalidation properly).
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import TypedDict

from eval._store.types import Hit, Scope
from eval.embeddings import EmbeddingProvider
from eval.layer4 import PlacementConfig
from eval.layer5 import Layer5Retriever
from eval.qa_pairs import QAPair
from eval.store import MemoryStore

__all__ = [
    "Layer6Retriever",
    "SpreadBreakdown",
    "SpreadingConfig",
]


# ---------------------------------------------------------------------------
# Spread breakdown — per-hit contribution record
# ---------------------------------------------------------------------------


class SpreadBreakdown(TypedDict):
    """Spread contribution record for a single (spread-introduced) hit.

    Mirrors :class:`~eval.layer5.BoostBreakdown`.  Keys are memory ids
    in :attr:`Layer6Retriever.last_spreads`.

    Attributes:
        spread: Total spread weight accumulated by this memory.
        seeds: Mapping from contributing seed memory id to the energy
            that seed delivered (sum equals ``spread``/``total`` within
            float tolerance — sum-checkable).
        hops: Minimum hop distance from any contributing seed
            (1 = direct neighbor of a seed).
        total: Alias of ``spread`` (equals the sum of ``seeds`` values),
            kept for structural parity with
            :class:`~eval.layer5.BoostBreakdown`.
    """

    spread: float
    seeds: dict[str, float]
    hops: int
    total: float


# ---------------------------------------------------------------------------
# Spreading config — all knobs, no literals in the logic
# ---------------------------------------------------------------------------


@dataclass
class SpreadingConfig:
    """Configuration for strand spreading (Layer 6).

    All tunables live here.  Starting guesses are documented as
    **calibrate-me** placeholders — tune against real datasets.
    Dynaconf wiring for production use is planned at segment 1.3;
    this dataclass is eval-scoped and does **not** import dynaconf.

    Attributes:
        edge_threshold: Minimum cosine similarity between two
            same-room stored embeddings for a strand edge to exist
            (Phase 0 in-memory stand-in for the strands table).
            Starting guess: 0.70 (real semantically adjacent documents
            on the pinned MiniLM embedding sit around 0.5-0.8).
        decay_factor: Per-hop decay multiplier in ``(0, 1]`` for
            spreading activation.  A contribution two hops away is
            scaled by ``decay_factor ** 2``.  Starting guess: 0.70
            (second-hop evidence carries ~half the weight of
            first-hop evidence).
        max_hops: Hard cap on propagation depth from a seed.
            Starting guess: 2 (neighbors of neighbors; deeper strands
            stop contributing until the Scribe Linker's tunnel graph
            lands in Phase 1).
        spread_weight: Maximum additive spread boost a directly
            adjacent memory receives (before edge weight, decay, and
            path product).  Starting guess: 0.15 — comparable to but
            below direct-evidence Layer 5 boosts, since spread
            evidence is indirect.
        energy_floor: Contributions below this absolute value are
            pruned (both as score contributions and as frontier
            continuation).  Keeps floating-point dust out of results
            and bounds propagation on dense graphs.  Starting
            guess: 0.01.
    """

    edge_threshold: float = 0.70
    decay_factor: float = 0.70
    max_hops: int = 2
    spread_weight: float = 0.15
    energy_floor: float = 0.01


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two vectors.

    Local copy of the Layer 4 helper (kept private per module, no
    cross-module private imports).  Vectors need not be normalized
    (handles zero vectors safely).

    Args:
        a: First vector.
        b: Second vector.

    Returns:
        Cosine similarity in ``[-1, 1]``; 0.0 on empty/mismatched
        vectors.
    """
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

    Wraps :class:`~eval.layer5.Layer5Retriever`:

    1. Base hits come from Layer 5 (routed + biased) and act as
       **seed memories**.
    2. Room set is resolved from the base hits' rooms (defensively
       clamped to the effective scope — see :meth:`_resolve_rooms`).
    3. Per-room adjacency is derived in memory (Phase 0 stand-in for
       the strands table): edge = cosine similarity between stored
       embeddings >= ``edge_threshold``, same-room only.  Cached per
       room for the retriever's lifetime.
    4. Spreading activation runs per seed, independently: each seed
       delivers energy ``spread_weight * decay_factor ** hop *
       product(edge weights along the path)`` to every same-room
       memory reachable within ``max_hops`` (energy contributions
       summed over paths; seeds themselves are never spread targets,
       only relays).  Contributions below ``energy_floor`` are pruned.
    5. Spread-reached memories become **new hits** whose score is
       their total spread energy; base hits keep their scores (seed
       retrieval evidence already counted there).
    6. Everything is re-ranked descending by final score
       (ties broken by memory id for determinism); ranks are
       recomputed 1-based sequential.

    Per-hit spread contributions are recorded in :attr:`last_spreads`
    after each :meth:`__call__` (spread-introduced hits only).

    Conforms to :class:`~eval.metrics.RetrievalCallable`.

    Args:
        provider: Embedding model for encoding queries.
        store: Open memory store.
        config: Spreading configuration.  Defaults to
            :class:`SpreadingConfig` with documented starting guesses.
        k: Default number of results for the base (Layer 5) call.
        scope: Optional room-level scoping override.
        placement_config: Optional Layer 4 placement configuration
            forwarded to the wrapped Layer 5's Layer 4.
    """

    _base: Layer5Retriever
    _config: SpreadingConfig
    _scope: Scope | None
    _adjacency_cache: dict[str, dict[str, dict[str, float]]]

    last_spreads: dict[str, SpreadBreakdown]
    """Per-hit spread breakdown from the last :meth:`__call__`.

    Keys are memory ids (store ids, i.e. sqlite rowids) of
    **spread-introduced** hits only — seeds carry their retrieval
    evidence in the base scores and receive no spread contribution.
    Empty when no spread occurred.  The ``total`` field equals the sum
    of ``seeds`` values within float tolerance (tested).
    """

    def __init__(
        self,
        provider: EmbeddingProvider,
        store: MemoryStore,
        config: SpreadingConfig | None = None,
        *,
        k: int = 10,
        scope: Scope | None = None,
        placement_config: PlacementConfig | None = None,
    ) -> None:
        self._base = Layer5Retriever(
            provider,
            store,
            k=k,
            scope=scope,
            placement_config=placement_config,
        )
        self._config = config if config is not None else SpreadingConfig()
        self._scope = scope
        self._adjacency_cache = {}
        self.last_spreads = {}

    # -- RetrievalCallable -------------------------------------------------

    def __call__(
        self,
        pair: QAPair,
        *,
        k: int | None = None,
        scope: Scope | None = None,
    ) -> list[Hit]:
        """Retrieve with spreading activation over in-room adjacency.

        Calls the wrapped Layer 5 retriever for base hits (seeds),
        derives per-room adjacency, spreads from the seeds, merges
        spread-reached memories as new hits, and re-ranks.  Records
        spread breakdowns in :attr:`last_spreads`.

        Args:
            pair: QA pair (``question`` field is used as the query).
            k: Override default top-k for the base call.
            scope: Override default scoping.

        Returns:
            Ranked hits.  Spread-introduced hits are same-room,
            adjacency-reachable from a seed within ``max_hops``.
        """
        base_hits = self._base(pair, k=k, scope=scope)
        effective_scope = scope if scope is not None else self._scope
        self.last_spreads = {}

        if not base_hits:
            return base_hits

        # Resolve seeds + rooms from base hits (store ids, metadata only).
        hit_rooms: dict[str, str] = {}
        for hit in base_hits:
            mem = self._base.store.find_memory(hit["memory_id"])
            if mem is not None:
                hit_rooms[hit["memory_id"]] = mem["room_id"]
        seed_ids = list(hit_rooms)
        if not seed_ids:
            return base_hits

        rooms = self._resolve_rooms(set(hit_rooms.values()), effective_scope)
        seed_ids = [sid for sid in seed_ids if hit_rooms[sid] in rooms]
        if not rooms or not seed_ids:
            return base_hits

        # Spreading activation, per seed, per room (rooms never share
        # nodes or edges — adjacency is same-room only — so a seed
        # propagates exactly within its own room's graph).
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
                        continue  # seeds already carry base evidence
                    per_seed = contributions.setdefault(node, {})
                    per_seed[seed_id] = per_seed.get(seed_id, 0.0) + energy
                    previous = spread_hops.get(node)
                    if previous is None or first_hop < previous:
                        spread_hops[node] = first_hop

        breakdowns: dict[str, SpreadBreakdown] = {}
        final = list(base_hits)
        for node, per_seed in contributions.items():
            total = sum(per_seed.values())
            breakdown: SpreadBreakdown = {
                "spread": total,
                "seeds": per_seed,
                "hops": spread_hops[node],
                "total": total,
            }
            breakdowns[node] = breakdown
            final.append(Hit(memory_id=node, score=total, rank=0))

        # Re-rank descending; memory-id tie-break for determinism.
        final.sort(key=lambda hit: (-hit["score"], hit["memory_id"]))
        result = [
            Hit(memory_id=hit["memory_id"], score=hit["score"], rank=rank)
            for rank, hit in enumerate(final, start=1)
        ]
        self.last_spreads = breakdowns
        return result

    # -- Room resolution ---------------------------------------------------

    def _resolve_rooms(
        self,
        hit_rooms: set[str],
        effective_scope: Scope | None,
    ) -> set[str]:
        """Clamp the spread room set to the effective scope.

        The base retriever already scopes search, so in practice every
        hit shares one room equal to the scoped/routed room.  The clamp
        is **defensive**: if a future base ever returned out-of-scope
        rooms, spreading still cannot introduce a memory outside the
        requested scope.  Returns the empty set (spread disabled) if
        the clamp would exclude every hit room.

        Args:
            hit_rooms: Room ids of the base hits.
            effective_scope: The effective scope for this call.

        Returns:
            Spread room set (subset of hit rooms).
        """
        scope_room = (
            effective_scope.get("room_id") if effective_scope is not None else None
        )
        if scope_room is None:
            return hit_rooms
        clamped = {room for room in hit_rooms if room == scope_room}
        return clamped

    # -- Adjacency derivation (Phase 0 strands stand-in) -------------------

    def _adjacency_for(self, room_id: str) -> dict[str, dict[str, float]]:
        """Derive (or return cached) in-room adjacency for a room.

        Edges: cosine similarity between stored embeddings >=
        ``edge_threshold``, same-room pairs only.  Cached per room for
        the retriever's lifetime (fixtures never mutate rooms after
        ingest — see module docstring).

        Args:
            room_id: Room whose member memories form the graph.

        Returns:
            Adjacency map: memory id -> neighbor id -> edge weight
            (cosine similarity in ``[edge_threshold, 1]``).
        """
        cached = self._adjacency_cache.get(room_id)
        if cached is not None:
            return cached

        rows = self._base.store.conn.execute(
            "SELECT rowid, embedding FROM memories WHERE room_id = ? ORDER BY rowid",
            (room_id,),
        ).fetchall()

        adjacency: dict[str, dict[str, float]] = {}
        if rows:
            dim = len(rows[0][1]) // 4
            ids: list[str] = []
            vecs: list[list[float]] = []
            for row in rows:
                ids.append(str(row[0]))
                vecs.append(list(struct.unpack(f"<{dim}f", row[1])))

            threshold = self._config.edge_threshold
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    sim = _cosine_similarity(vecs[i], vecs[j])
                    if sim >= threshold:
                        adjacency.setdefault(ids[i], {})[ids[j]] = sim
                        adjacency.setdefault(ids[j], {})[ids[i]] = sim

        self._adjacency_cache[room_id] = adjacency
        return adjacency

    # -- Spreading activation ----------------------------------------------

    def _propagate_from_seed(
        self,
        seed_id: str,
        adjacency: dict[str, dict[str, float]],
    ) -> dict[str, tuple[float, int]]:
        """Spread activation from one seed over the adjacency graph.

        Determines the per-seed energy delivered to every reachable
        node: the sum, over all paths of length <= ``max_hops`` from
        the seed, of ``spread_weight * decay_factor ** hop * product
        of edge weights along the path``.  Contributions below
        ``energy_floor`` are pruned (not accumulated, not extended
        through).  The seed itself is never a target (cycle cut;
        returning through other nodes is allowed, bounded by
        ``max_hops``).  Fully deterministic.

        Args:
            seed_id: Memory id to spread from.
            adjacency: Room adjacency map from :meth:`_adjacency_for`.

        Returns:
            Mapping node id -> ``(energy_from_this_seed, first_hop)``
            where ``first_hop`` is the shortest hop at which the node
            first received a non-pruned contribution.
        """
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

    # -- Routing latency forwarding ----------------------------------------

    @property
    def routing_seconds(self) -> float:
        """Accumulated routing-stage latency from the wrapped Layer 5.

        Layer 6 itself adds minimal latency (adjacency derivation is
        in-memory and cached); the dominant routing cost comes from
        Layer 4 centroid routing below the chain.  Forwarded for
        honest reporting.
        """
        return self._base.routing_seconds

    def reset_routing_seconds(self) -> None:
        """Reset the wrapped Layer 5's routing latency accumulator."""
        self._base.reset_routing_seconds()

    # -- Properties --------------------------------------------------------

    @property
    def provider(self) -> EmbeddingProvider:
        """The embedding provider (from the wrapped Layer 5)."""
        return self._base.provider

    @property
    def store(self) -> MemoryStore:
        """The memory store (from the wrapped Layer 5)."""
        return self._base.store

    @property
    def model_id(self) -> str:
        """The model id of the current provider."""
        return self._base.model_id

    @property
    def config(self) -> SpreadingConfig:
        """The spreading configuration in use."""
        return self._config

    @property
    def base(self) -> Layer5Retriever:
        """The wrapped Layer 5 retriever."""
        return self._base
