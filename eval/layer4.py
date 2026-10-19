"""Layer 4 retrieval — room routing with centroid-based placement.

Sits after vector search (Layer 1) and adds a routing layer: query
embeddings are scored against room centroids to select the best room
before scoped vector search.  Placement (write-time) uses the same
centroid mechanism to assign memories to rooms via FIT/NEW logic.

Placement config is carried in :class:`PlacementConfig`, not as
literals in the logic.  Dynaconf wiring for production tuning lands
at segment 1.3 — this module never imports dynaconf.

No tantu_core imports — standalone eval module.
"""

from __future__ import annotations

import math
import struct
import time
from dataclasses import dataclass

from eval._store.types import Hit, Room, Scope, normalize_embedding
from eval.embeddings import EmbeddingProvider
from eval.qa_pairs import QAPair
from eval.store import MemoryStore

__all__ = [
    "DEFAULT_ROOM_MAX_SIZE",
    "Layer4Retriever",
    "PlacementConfig",
]

# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------

DEFAULT_ROOM_MAX_SIZE: int = 0
"""No hard cap on room size by default.  0 means unlimited.

Calibrate against real datasets; set in ``PlacementConfig`` when needed.
"""


# ---------------------------------------------------------------------------
# Placement config — all knobs, no literals in the logic
# ---------------------------------------------------------------------------


@dataclass
class PlacementConfig:
    """Configuration for room placement (write path).

    All tunables live here.  Starting guesses are documented;
    calibrate against real datasets.  Dynaconf wiring for production
    use is planned at segment 1.3 — this dataclass is eval-scoped and
    does **not** import dynaconf.

    Attributes:
        room_fit_threshold: Cosine similarity threshold for FIT gate.
            If a memory's embedding has cosine similarity >= this value
            against a room centroid, it is placed in that room.
            Starting guess: 0.75.
        new_room_min_distance: Minimum cosine distance from all existing
            room centroids to justify creating a new room.  Cosine
            distance is ``1 - cosine_similarity``.  If the memory is
            closer than this to any room, it is FIT to the closest room
            even if below :attr:`room_fit_threshold`.  Starting guess:
            0.5.
        room_max_size: Maximum memories per room.  0 means unlimited.
            When a room reaches this size, new memories go to a new room.
            Default: :data:`DEFAULT_ROOM_MAX_SIZE`.
    """

    room_fit_threshold: float = 0.75
    new_room_min_distance: float = 0.5
    room_max_size: int = DEFAULT_ROOM_MAX_SIZE


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two vectors.

    Vectors need not be normalized (handles zero vectors safely).

    Args:
        a: First vector.
        b: Second vector.

    Returns:
        Cosine similarity in ``[-1, 1]``.
    """
    if not a or not b or len(a) != len(b):
        return 0.0
    dot: float = sum(ax * bx for ax, bx in zip(a, b))
    norm_a: float = math.sqrt(sum(ax * ax for ax in a))
    norm_b: float = math.sqrt(sum(bx * bx for bx in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(dot / (norm_a * norm_b))


def _mean_embedding(vectors: list[list[float]]) -> list[float]:
    """Normalized mean of a list of vectors.

    Computes element-wise mean, then L2-normalizes the result.
    Returns the zero vector if *vectors* is empty.

    Args:
        vectors: Non-empty list of same-length vectors.

    Returns:
        Unit-length mean vector.
    """
    if not vectors:
        return []
    dim = len(vectors[0])
    mean = [sum(v[i] for v in vectors) / len(vectors) for i in range(dim)]
    return normalize_embedding(mean)


# ---------------------------------------------------------------------------
# Layer 4 retriever
# ---------------------------------------------------------------------------


class Layer4Retriever:
    """Room-routing retrieval (Layer 4).

    Two-phase operation:

    1. **Placement** (write path): memories are embedded and scored
       against room centroids.  The FIT/NEW decision uses
       :class:`PlacementConfig` knobs — no numeric literals.  Room
       centroids are updated as normalized means of member embeddings.

    2. **Routing** (read path): query embedding is scored against room
       centroids; the best-scoring room is selected and vector search
       is scoped to that room only.

    Placement is triggered lazily on the first :meth:`__call__` if
    :meth:`place_all` has not already been called.  Subsequent calls
    are idempotent.

    Routing-stage latency is accumulated in :attr:`routing_seconds`
    and reset by :meth:`reset_routing_seconds`.

    Conforms to :class:`~eval.metrics.RetrievalCallable`.

    Args:
        provider: Embedding model for encoding queries and document
            content.
        store: Open memory store.
        config: Placement configuration.  Defaults to a
            :class:`PlacementConfig` with documented starting guesses.
        k: Default number of results per query.
        scope: Optional room-level scoping override.
    """

    _provider: EmbeddingProvider
    _store: MemoryStore
    _config: PlacementConfig
    _k: int
    _scope: Scope | None
    _placed: bool

    routing_seconds: float
    """Accumulated routing-stage latency in seconds.

    Reset at the start of each eval batch via
    :meth:`reset_routing_seconds`.  Mean routing latency for a run is
    ``routing_seconds / num_queries``.
    """

    def __init__(
        self,
        provider: EmbeddingProvider,
        store: MemoryStore,
        config: PlacementConfig | None = None,
        *,
        k: int = 10,
        scope: Scope | None = None,
    ) -> None:
        self._provider = provider
        self._store = store
        self._config = config if config is not None else PlacementConfig()
        self._k = k
        self._scope = scope
        self._placed = False
        self.routing_seconds = 0.0

    # -- RetrievalCallable -------------------------------------------------

    def __call__(
        self,
        pair: QAPair,
        *,
        k: int | None = None,
        scope: Scope | None = None,
    ) -> list[Hit]:
        """Route query to the best room, then search within that room.

        If placement has not yet been performed, :meth:`place_all` is
        called first (placement runs once per instance, guarded by
        :attr:`._placed`).  Query embedding is scored against
        room centroids; the best-scoring room is selected and a
        room-scoped vector search is executed.

        Args:
            pair: QA pair (``question`` field is used as the query).
            k: Override default top-k.
            scope: Override default scoping.

        Returns:
            Ranked hits scoped to the selected room.
        """
        top_k = k if k is not None else self._k
        effective_scope = scope if scope is not None else self._scope

        # Lazy placement on first call
        if not self._placed:
            self.place_all()

        query_emb = self._provider.embed_query([pair["question"]])[0]
        normalized = normalize_embedding(query_emb)

        # --- routing: score against room centroids -------------------------
        t0 = time.monotonic()

        if effective_scope and effective_scope.get("room_id"):
            # Explicit scope override — use it directly
            selected_room_id = effective_scope["room_id"]
        else:
            selected_room_id = self._route(normalized)

        self.routing_seconds += time.monotonic() - t0

        if selected_room_id is None:
            return []

        # --- scoped vector search ------------------------------------------
        return self._store.search_vectors(
            normalized,
            k=top_k,
            scope={"room_id": selected_room_id},
        )

    # -- Placement ---------------------------------------------------------

    def place_all(self) -> dict[str, str]:
        """Place all store memories into rooms using centroid FIT/NEW logic.

        Iterates memories in insertion order (by rowid).  For each
        memory:

        1. Compute cosine similarity against all existing room centroids.
        2. If max similarity >= :attr:`PlacementConfig.room_fit_threshold`,
           assign the memory to that room (FIT) and update the centroid.
        3. If the memory is far enough from all rooms
           (distance >= :attr:`PlacementConfig.new_room_min_distance`),
           create a new room (NEW) with the memory's embedding as the
           initial centroid.
        4. If between thresholds (too close for a new room but below
           the FIT threshold), assign to the closest room anyway.

        The method re-decides every memory against the CURRENT stored
        centroids and MAY REASSIGN rooms when centroids have drifted
        (e.g. after a prior call shifted members).  Placement is
        deterministic only for the same write order on a FRESH store
        (no pre-existing rooms) — that invariant is tested and holds.

        Returns:
            Mapping from memory store ids to assigned room ids.
        """
        # Collect all memories in insertion order.
        rows = self._store.conn.execute(
            "SELECT rowid, room_id, content, embedding FROM memories ORDER BY rowid"
        ).fetchall()

        if not rows:
            self._placed = True
            return {}

        dim = self._store.conn.execute(
            "SELECT length(embedding) / 4 FROM memories LIMIT 1"
        ).fetchone()[0]

        def _parse_emb(blob: bytes) -> list[float]:
            return list(struct.unpack(f"<{dim}f", blob))

        # Existing room embeddings cache (room_id -> list of embeddings).
        # We track embeddings per room for centroid updates.
        room_embeddings: dict[str, list[list[float]]] = {}
        room_centroids: dict[str, list[float]] = {}
        assignment: dict[str, str] = {}

        # Pre-load existing rooms' embeddings and centroids.
        existing_rooms = self._store.rooms_of()

        # Seed room_counter past existing room ids so re-placement
        # never reuses an id and clobbers an existing room via upsert.
        room_counter: int = max(
            (
                int(room["room_id"].split("_")[-1])
                for room in existing_rooms
                if room["room_id"].startswith("room_")
                and room["room_id"].split("_")[-1].isdigit()
            ),
            default=0,
        )

        for room in existing_rooms:
            rid = room["room_id"]
            if room["centroid"] is not None:
                room_centroids[rid] = room["centroid"]
                # Load member embeddings for centroid updates.
                member_rows = self._store.conn.execute(
                    "SELECT embedding FROM memories WHERE room_id = ?",
                    (rid,),
                ).fetchall()
                room_embeddings[rid] = [_parse_emb(r[0]) for r in member_rows if r[0]]
            else:
                room_centroids[rid] = []
                room_embeddings[rid] = []

        # Track which rooms we created (so we can delete empty ones).
        created_rooms: set[str] = set()

        for row in rows:
            memory_id: str = str(row[0])
            content: str = row[2]
            embedding = _parse_emb(row[3])

            # Determine placement: FIT or NEW.
            decision, target_room = self._decide_placement(
                embedding, room_centroids, room_embeddings
            )

            if decision == "new":
                room_counter += 1
                room_id = f"room_{room_counter:04d}"
                # Generate room name from content prefix.
                name_words = content.split()[:4]
                room_name = (
                    " ".join(name_words) if name_words else f"Room {room_counter}"
                )

                self._store.upsert_room(
                    Room(
                        room_id=room_id,
                        name=room_name,
                        centroid=embedding[:],
                        entry_memory_id=memory_id,
                        visit_count=0,
                        last_visited=None,
                    )
                )
                room_centroids[room_id] = embedding[:]
                room_embeddings[room_id] = [embedding]
                created_rooms.add(room_id)
                target_room = room_id
            else:
                # FIT — update room centroid.
                assert target_room is not None
                room_embeddings[target_room].append(embedding)
                new_centroid = _mean_embedding(room_embeddings[target_room])
                room_centroids[target_room] = new_centroid

                # Update room centroid in store.
                existing = next(
                    (r for r in existing_rooms if r["room_id"] == target_room),
                    None,
                )
                room_record = (
                    existing
                    if existing is not None
                    else Room(
                        room_id=target_room,
                        name=target_room,
                        centroid=new_centroid,
                        entry_memory_id=None,
                        visit_count=0,
                        last_visited=None,
                    )
                )
                room_record["centroid"] = new_centroid
                self._store.upsert_room(room_record)

            # Update memory room_id in store.
            self._store.conn.execute(
                "UPDATE memories SET room_id = ? WHERE rowid = ?",
                (target_room, int(memory_id)),
            )
            # Update vec0 index room_id.
            self._store.conn.execute(
                "UPDATE memories_vec SET room_id = ? WHERE memory_id = ?",
                (target_room, int(memory_id)),
            )

            assignment[memory_id] = target_room

        self._store.conn.commit()

        # Remove any existing rooms that are now empty.
        for room in existing_rooms:
            rid = room["room_id"]
            count = self._store.memory_count(room_id=rid)
            if count == 0:
                self._store.conn.execute("DELETE FROM rooms WHERE room_id = ?", (rid,))
        self._store.conn.commit()

        self._placed = True
        return assignment

    def _decide_placement(
        self,
        embedding: list[float],
        room_centroids: dict[str, list[float]],
        room_embeddings: dict[str, list[list[float]]],
    ) -> tuple[str, str | None]:
        """Decide FIT or NEW for a memory embedding.

        Uses :attr:`PlacementConfig` knobs — no numeric literals.

        Args:
            embedding: The memory's embedding vector.
            room_centroids: Current room centroids.
            room_embeddings: Current room member embeddings.

        Returns:
            Tuple of decision (``"fit"`` / ``"new"``) and target room id
            (for ``"fit"``) or ``None`` (for ``"new"``).
        """
        active_rooms = {
            rid: centroid
            for rid, centroid in room_centroids.items()
            if centroid  # skip rooms with no centroid
        }

        if not active_rooms:
            return ("new", None)

        # Check room size limit.
        if self._config.room_max_size > 0:
            # Filter to rooms that haven't reached max size.
            eligible = {
                rid: centroid
                for rid, centroid in active_rooms.items()
                if len(room_embeddings.get(rid, [])) < self._config.room_max_size
            }
            if not eligible:
                return ("new", None)
            active_rooms = eligible

        # Find closest room by cosine similarity.
        best_sim: float = -1.0
        best_room: str | None = None

        for rid, centroid in active_rooms.items():
            sim = _cosine_similarity(embedding, centroid)
            if sim > best_sim:
                best_sim = sim
                best_room = rid

        if best_room is None:
            return ("new", None)

        # --- FIT gate (from config) ---------------------------------------
        if best_sim >= self._config.room_fit_threshold:
            return ("fit", best_room)

        # --- Distance check: far enough for a new room? --------------------
        cosine_distance = 1.0 - best_sim
        if cosine_distance >= self._config.new_room_min_distance:
            return ("new", None)

        # Between thresholds — too close for a new room, FIT to closest.
        return ("fit", best_room)

    # -- Routing -----------------------------------------------------------

    def _route(self, query_embedding: list[float]) -> str | None:
        """Score query against room centroids and select the best room.

        Args:
            query_embedding: Normalized query vector.

        Returns:
            Room id with the highest cosine similarity to the query,
            or ``None`` if no rooms have centroids.
        """
        rooms = self._store.rooms_of()
        best_sim: float = -1.0
        best_room_id: str | None = None

        for room in rooms:
            if room["centroid"] is None:
                continue
            sim = _cosine_similarity(query_embedding, room["centroid"])
            if sim > best_sim:
                best_sim = sim
                best_room_id = room["room_id"]

        return best_room_id

    def reset_routing_seconds(self) -> None:
        """Reset accumulated routing latency to zero.

        Call before a batch of queries to measure routing latency
        for that batch.
        """
        self.routing_seconds = 0.0

    # -- Properties --------------------------------------------------------

    @property
    def provider(self) -> EmbeddingProvider:
        """The embedding provider in use."""
        return self._provider

    @property
    def store(self) -> MemoryStore:
        """The memory store in use."""
        return self._store

    @property
    def model_id(self) -> str:
        """The model id of the current provider."""
        return self._provider.model_id()

    @property
    def config(self) -> PlacementConfig:
        """The placement configuration in use."""
        return self._config

    @property
    def placed(self) -> bool:
        """Whether placement has been performed."""
        return self._placed
