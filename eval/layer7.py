"""Layer 7 retrieval — trajectory prior (room transition model).

Layer 7 sits after Layer 6 (strand spreading): base hits from the
wrapped Layer 6 are re-scored with an additive prior boost derived
from a learned room transition model, ``P(next_room | current_room)``
— the Phase 0 stand-in for the ``room_transitions`` route prior
(design.md §2, PLAN.md Phase-1 schema: ``room_transitions(from_room,
to_room, count, probability)``).  This is the ``loci`` strategy's
prior term: centroid retrieval blended with the transition prior via
a config weight λ (routing.md §5, ``routing.loci.prior_weight``).

**Phase 0 stand-in for the transition store.**  The Phase 0 store
schema has no trajectory or transitions table, so the transition
model is **derived in-memory from a constructor-fed room-id walk**
(``trajectory``: the sequence of rooms visited in a session, e.g. the
last N room visits).  Consecutive pairs of the walk are transition
edges; counts per source room are normalized to a probability
distribution that sums to 1 (within float tolerance, property-tested).
A **cold room** — a source room with zero outgoing transitions in the
walk — has an explicitly *undefined* prior: the retriever exposes the
transition distribution as ``None`` for such rooms (never a silent
zero) and falls through to pure Layer 6 behaviour.  The walk itself is
a stand-in for the ``Walk`` record / ``trajectory_log`` (design.md
§2); Phase 1 swaps derivation for the ``room_transitions`` table and
the ``record_walk_step`` / ``bump_transition`` ports (design.md §4.3)
behind the same retriever interface.

**Determinism.**  No randomness anywhere in this module: transition
counts, normalization, boosts, ranking, and tie-breaks are all
deterministic functions of (store contents, trajectory, config).

**No new hits.**  The prior is additive re-weighting of existing base
hits only — Layer 7 never introduces a memory the wrapped chain did
not return, so scope isolation is inherited from Layer 6 (and the
layers below it).  Hit rooms are resolved from the store's metadata
(room id only).

**Untrusted-content invariant.**  Only memory ids and room ids are
read.  Memory text is **never** parsed or executed.

Dynaconf wiring for production tuning is planned at segment 1.3 —
this module does **not** import dynaconf.

No tantu_core imports — standalone eval module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict

from eval._store.types import Hit, Scope
from eval.embeddings import EmbeddingProvider
from eval.layer4 import PlacementConfig
from eval.layer6 import Layer6Retriever
from eval.qa_pairs import QAPair
from eval.store import MemoryStore

__all__ = [
    "Layer7Retriever",
    "PriorBreakdown",
    "TrajectoryConfig",
]


# ---------------------------------------------------------------------------
# Prior breakdown — per-hit contribution record
# ---------------------------------------------------------------------------


class PriorBreakdown(TypedDict):
    """Prior contribution record for a single hit.

    Mirrors :class:`~eval.layer6.SpreadBreakdown` and
    :class:`~eval.layer5.BoostBreakdown`.  Keys are memory ids in
    :attr:`Layer7Retriever.last_priors`.

    Attributes:
        base_score: The hit's score as returned by the wrapped
            Layer 6 (before the prior boost).
        prior_probability: ``P(next_room = hit_room | current_room)``
            from the derived transition model; 0.0 when the hit's
            room is outside the current room's distribution (its
            prior contribution vanishes).
        boost: The additive prior boost, ``prior_weight *
            prior_probability``.
        total: The adjusted score, ``base_score + boost`` (sum-checkable
            within float tolerance).
    """

    base_score: float
    prior_probability: float
    boost: float
    total: float


# ---------------------------------------------------------------------------
# Trajectory config — all knobs, no literals in the logic
# ---------------------------------------------------------------------------


@dataclass
class TrajectoryConfig:
    """Configuration for the trajectory prior (Layer 7).

    All tunables live here.  Starting guesses are documented as
    **calibrate-me** placeholders — tune against real datasets.
    Dynaconf wiring for production use is planned at segment 1.3;
    this dataclass is eval-scoped and does **not** import dynaconf.

    Attributes:
        prior_weight: Blending weight λ for the transition prior
            (additive boost is ``λ * P(next | current)``).  Starting
            guess: 0.3 (routing.md §5 sketch
            ``routing.loci.prior_weight: 0.3``) — the prior is
            softer than all direct-evidence Layer 5 boosts, since a
            room-transition prior is coarse guidance, not evidence
            about this particular memory.
    """

    prior_weight: float = 0.3


# ---------------------------------------------------------------------------
# Layer 7 retriever
# ---------------------------------------------------------------------------


class Layer7Retriever:
    """Trajectory-prior retrieval (Layer 7).

    Wraps :class:`~eval.layer6.Layer6Retriever`:

    1. Base hits come from Layer 6 (spread + biased + routed).
    2. The transition model is derived once at construction from the
       fed walk: consecutive room pairs are edges, counts are
       normalized per source room to ``P(next | from)``
       (:attr:`transition_probabilities`).
    3. The current room is the last visited room in the walk
       (:attr:`current_room`).  If the walk is empty/absent, or the
       current room is **cold** (no outgoing transitions — prior
       explicitly undefined), the base Layer 6 result is returned
       unchanged: with no walk state, Layer 7 must behave exactly
       like Layer 6 (tested for identity).
    4. Otherwise every hit receives an additive boost ``λ *
       P(next_room = hit_room | current_room)``, where the hit's room
       is resolved from store metadata.  Hits in rooms absent from
       the current room's distribution receive a 0.0 boost (recorded
       for explanation, score unchanged).
    5. Everything is re-ranked descending by adjusted score (ties
       broken by memory id for determinism); ranks are recomputed
       1-based sequential.

    Per-hit prior contributions are recorded in :attr:`last_priors`
    after each :meth:`__call__`; the record is cleared at the start
    of every call.

    Conforms to :class:`~eval.metrics.RetrievalCallable`.  The
    trajectory is constructor state (not a per-call argument) so the
    retriever stays pluggable into the harness, which calls
    ``retrieve_fn(pair)`` with no keyword arguments.

    Args:
        provider: Embedding model for encoding queries.
        store: Open memory store.
        config: Trajectory configuration.  Defaults to
            :class:`TrajectoryConfig` with documented starting guesses.
        k: Default number of results for the base (Layer 6) call.
        scope: Optional room-level scoping override.
        placement_config: Optional Layer 4 placement configuration
            forwarded to the wrapped chain's Layer 4.
        trajectory: Room-id visit sequence (the session walk) from
            which the transition prior is derived.  Consecutive pairs
            are transition edges; repeated consecutive visits count
            as self-transitions.  ``None`` or an empty list means "no
            walk state" (pure Layer 6 behaviour).
    """

    _base: Layer6Retriever
    _config: TrajectoryConfig
    _scope: Scope | None
    _trajectory: tuple[str, ...]
    _counts: dict[str, dict[str, int]]
    _probabilities: dict[str, dict[str, float]]

    last_priors: dict[str, PriorBreakdown]
    """Per-hit prior breakdown from the last :meth:`__call__`.

    Keys are memory ids (store ids, i.e. sqlite rowids) of the base
    hits.  Empty whenever the walk state was absent or the current
    room was cold (no boost applied).  The ``total`` field equals
    ``base_score + boost`` within float tolerance (tested).
    """

    last_current_room: str | None
    """The effective current room of the last :meth:`__call__`.

    The last visited room of the walk, or ``None`` when no walk
    state was available.  Recorded for explicit cold-room
    observability (never silently zeroed).
    """

    def __init__(
        self,
        provider: EmbeddingProvider,
        store: MemoryStore,
        config: TrajectoryConfig | None = None,
        *,
        k: int = 10,
        scope: Scope | None = None,
        placement_config: PlacementConfig | None = None,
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
        self._scope = scope
        self._trajectory = tuple(trajectory) if trajectory is not None else ()
        self._counts = self._derive_counts(self._trajectory)
        self._probabilities = self._normalize(self._counts)
        self.last_priors = {}
        self.last_current_room = None

    # -- Transition model derivation (Phase 0 transitions stand-in) --------

    @staticmethod
    def _derive_counts(trajectory: tuple[str, ...]) -> dict[str, dict[str, int]]:
        """Count transition edges over the walk.

        Every consecutive pair ``(trajectory[i], trajectory[i + 1])``
        is one transition edge, including self-transitions (staying
        in a room).  Deterministic.

        Args:
            trajectory: Room-id visit sequence.

        Returns:
            Counts map: from-room -> to-room -> edge count.
        """
        counts: dict[str, dict[str, int]] = {}
        for i in range(len(trajectory) - 1):
            from_room = trajectory[i]
            to_room = trajectory[i + 1]
            row = counts.setdefault(from_room, {})
            row[to_room] = row.get(to_room, 0) + 1
        return counts

    @staticmethod
    def _normalize(counts: dict[str, dict[str, int]]) -> dict[str, dict[str, float]]:
        """Normalize per-source counts to probability distributions.

        Each source room's outgoing edge counts are divided by their
        total, so each per-source distribution sums to 1 within float
        tolerance (property-tested).  Source rooms with zero outgoing
        edges are **absent** from the result — their prior is
        undefined (cold room), exposed as ``None`` by
        :meth:`transition_distribution`, never as a silent zero.

        Args:
            counts: Counts map from :meth:`_derive_counts`.

        Returns:
            Probability map: from-room -> to-room -> probability.
        """
        probabilities: dict[str, dict[str, float]] = {}
        for from_room, row in counts.items():
            total = sum(row.values())
            if total <= 0:
                continue  # cold source room: prior undefined
            probabilities[from_room] = {
                to_room: count / total for to_room, count in row.items()
            }
        return probabilities

    # -- Transition model accessors -----------------------------------------

    @property
    def current_room(self) -> str | None:
        """The last visited room of the walk (``None`` with no walk state)."""
        return self._trajectory[-1] if self._trajectory else None

    def transition_distribution(self, from_room: str) -> dict[str, float] | None:
        """``P(next | from_room)`` or ``None`` when the prior is undefined.

        A ``None`` return is the **explicit cold-room signal**: the
        source room has zero outgoing transitions in the walk, so no
        probability distribution is defined for it (no silent zero
        distribution).

        Args:
            from_room: Source room id.

        Returns:
            Mapping to-room -> probability summing to 1 within float
            tolerance, or ``None`` for a cold/unknown source room.
        """
        row = self._probabilities.get(from_room)
        return dict(row) if row is not None else None

    @property
    def transition_probabilities(self) -> dict[str, dict[str, float]]:
        """Full derived transition model (from-room -> to-room -> P)."""
        return {from_room: dict(row) for from_room, row in self._probabilities.items()}

    # -- RetrievalCallable ---------------------------------------------------

    def __call__(
        self,
        pair: QAPair,
        *,
        k: int | None = None,
        scope: Scope | None = None,
    ) -> list[Hit]:
        """Retrieve with the trajectory prior blended over Layer 6.

        Calls the wrapped Layer 6 retriever for base hits, applies
        ``λ * P(next_room | current_room)`` additively, and re-ranks.
        With no walk state or a cold current room the base result is
        returned unchanged (Layer 6 behaviour).  Records prior
        breakdowns in :attr:`last_priors`.

        Args:
            pair: QA pair (``question`` field is used as the query).
            k: Override default top-k for the base call.
            scope: Override default scoping.

        Returns:
            Ranked hits (never a superset of the wrapped Layer 6's
            hits — the prior only re-weights existing hits).
        """
        base_hits = self._base(pair, k=k, scope=scope)
        self.last_priors = {}
        current_room = self.current_room
        self.last_current_room = current_room

        distribution = (
            self._probabilities.get(current_room) if current_room is not None else None
        )
        if distribution is None:
            # No walk state, or the current room is cold: the prior is
            # undefined — explicit fall-through to pure Layer 6
            # behaviour (identity tested).
            return base_hits

        weight = self._config.prior_weight
        breakdowns: dict[str, PriorBreakdown] = {}
        final: list[Hit] = []

        for hit in base_hits:
            base_score = hit["score"]
            mem = self._base.store.find_memory(hit["memory_id"])
            room = mem["room_id"] if mem is not None else None
            probability = distribution.get(room, 0.0) if room is not None else 0.0
            boost = weight * probability
            total = base_score + boost
            breakdowns[hit["memory_id"]] = PriorBreakdown(
                base_score=base_score,
                prior_probability=probability,
                boost=boost,
                total=total,
            )
            final.append(Hit(memory_id=hit["memory_id"], score=total, rank=0))

        # Re-rank descending; memory-id tie-break for determinism.
        final.sort(key=lambda hit: (-hit["score"], hit["memory_id"]))
        result = [
            Hit(memory_id=hit["memory_id"], score=hit["score"], rank=rank)
            for rank, hit in enumerate(final, start=1)
        ]
        self.last_priors = breakdowns
        return result

    # -- Routing latency forwarding ------------------------------------------

    @property
    def routing_seconds(self) -> float:
        """Accumulated routing-stage latency from the wrapped Layer 6.

        Layer 7 itself adds no routing latency (the transition model
        is derived once at construction); the dominant routing cost
        comes from Layer 4 centroid routing below the chain.
        Forwarded for honest reporting.
        """
        return self._base.routing_seconds

    def reset_routing_seconds(self) -> None:
        """Reset the wrapped chain's routing latency accumulator."""
        self._base.reset_routing_seconds()

    # -- Properties -----------------------------------------------------------

    @property
    def provider(self) -> EmbeddingProvider:
        """The embedding provider (from the wrapped Layer 6)."""
        return self._base.provider

    @property
    def store(self) -> MemoryStore:
        """The memory store (from the wrapped Layer 6)."""
        return self._base.store

    @property
    def model_id(self) -> str:
        """The model id of the current provider."""
        return self._base.model_id

    @property
    def config(self) -> TrajectoryConfig:
        """The trajectory configuration in use."""
        return self._config

    @property
    def base(self) -> Layer6Retriever:
        """The wrapped Layer 6 retriever."""
        return self._base
