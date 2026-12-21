"""Layer 4 retrieval — room routing with centroid-based placement.

Sits after vector search (Layer 1) and adds a routing layer: query
embeddings are scored against room centroids to select the best room
before scoped vector search.  Placement (write-time) uses the same
centroid mechanism to assign memories to rooms via FIT/NEW logic.

**Eval-only spatial feature.**  Not part of mem_core.

Uses mem_core for embedding (via provider) and direct SQL for
room-scoped vector search.
"""

from __future__ import annotations

import asyncio
import inspect
import math
import sqlite3
import struct
import time
from dataclasses import dataclass

from eval.qa_pairs import QAPair
from eval.room import Room
from eval.spatial_store import MemoryStore
from mem_core.ports import EmbeddingProvider
from mem_core.types import Hit

# ---------------------------------------------------------------------------
# Async compat
# ---------------------------------------------------------------------------


def _async_run(coro):
    """Run an async coroutine synchronously."""
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    if loop.is_running():
        return asyncio.run(coro)
    return loop.run_until_complete(coro)


def _sync_call(fn, *args, **kwargs):
    """Call a function, handling both sync and async."""
    result = fn(*args, **kwargs)
    if inspect.isawaitable(result) or asyncio.isfuture(result):
        return _async_run(result)
    return result


__all__ = [
    "DEFAULT_ROOM_MAX_SIZE",
    "Layer4Retriever",
    "PlacementConfig",
]

# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------

DEFAULT_ROOM_MAX_SIZE: int = 0
"""No hard cap on room size by default.  0 means unlimited."""


# ---------------------------------------------------------------------------
# Placement config
# ---------------------------------------------------------------------------


@dataclass
class PlacementConfig:
    """Configuration for room placement (write path).

    Attributes:
        room_fit_threshold: Cosine similarity threshold for FIT gate.
        new_room_min_distance: Minimum cosine distance to create new room.
        room_max_size: Maximum memories per room (0 = unlimited).
    """

    room_fit_threshold: float = 0.75
    new_room_min_distance: float = 0.5
    room_max_size: int = DEFAULT_ROOM_MAX_SIZE


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def normalize_embedding(embedding: list[float]) -> list[float]:
    """L2-normalize an embedding."""
    norm = math.sqrt(sum(v * v for v in embedding))
    if norm == 0.0:
        return embedding
    return [v / norm for v in embedding]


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


def _mean_embedding(vectors: list[list[float]]) -> list[float]:
    """Normalized mean of a list of vectors."""
    if not vectors:
        return []
    dim = len(vectors[0])
    mean = [sum(v[i] for v in vectors) / len(vectors) for i in range(dim)]
    norm = math.sqrt(sum(v * v for v in mean))
    return [v / norm for v in mean] if norm > 0 else mean


def _run_vec_search(
    conn: sqlite3.Connection, query_vec: list[float], k: int, room_id: str
) -> list[Hit]:
    """Run vector search via sqlite-vec on the connection, scoped to room."""
    import sqlite_vec

    query_blob = sqlite_vec.serialize_float32(normalize_embedding(query_vec))
    rows = conn.execute(
        """\
        SELECT mv.memory_id, 1.0 - mv.distance AS score
        FROM memories_vec mv
        WHERE mv.embedding MATCH ?
          AND mv.k = ?
          AND mv.room_id = ?
        ORDER BY mv.distance ASC
        """,
        (query_blob, k, room_id),
    ).fetchall()
    return [
        Hit(memory_id=str(row[0]), score=row[1], rank=i + 1)
        for i, row in enumerate(rows)
    ]


# ---------------------------------------------------------------------------
# Layer 4 retriever
# ---------------------------------------------------------------------------


class Layer4Retriever:
    """Room-routing retrieval (Layer 4).

    Two-phase operation:

    1. **Placement** (write path): memories are embedded and scored
       against room centroids.
    2. **Routing** (read path): query embedding is scored against room
       centroids; the best-scoring room is selected and vector search
       is scoped to that room only.

    Conforms to :class:`~eval.metrics.RetrievalCallable`.

    Args:
        provider: Embedding model for encoding queries and document
            content.
        store: Open memory store (spatial, with direct connection access).
        config: Placement configuration.
        k: Default number of results per query.
        scope: Optional room-level scoping override.
    """

    _provider: EmbeddingProvider
    _store: MemoryStore
    _config: PlacementConfig
    _k: int
    _scope: dict | None
    _placed: bool

    routing_seconds: float
    """Accumulated routing-stage latency."""

    def __init__(
        self,
        provider: EmbeddingProvider,
        store: MemoryStore,
        config: PlacementConfig | None = None,
        *,
        k: int = 10,
        scope: dict | None = None,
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
        scope: dict | None = None,
    ) -> list[Hit]:
        """Route query to the best room, then search within that room."""
        top_k = k if k is not None else self._k
        effective_scope = scope if scope is not None else self._scope

        if not self._placed:
            self.place_all()

        # --- embed query ---
        query_emb = _sync_call(self._provider.embed_query, [pair["question"]])[0]
        normalized = normalize_embedding(query_emb)

        # --- routing -------------------------------------------------------
        t0 = time.monotonic()

        if effective_scope and effective_scope.get("room_id"):
            selected_room_id = effective_scope["room_id"]
        else:
            selected_room_id = self._route(normalized)

        self.routing_seconds += time.monotonic() - t0

        if selected_room_id is None:
            return []

        # --- room-scoped vector search ---
        return _run_vec_search(self._store.conn, normalized, top_k, selected_room_id)

    # -- Routing -----------------------------------------------------------

    def _route(self, query_embedding: list[float]) -> str | None:
        """Score query against room centroids and select the best room."""
        rooms = self._store.rooms_of()
        best_sim = -1.0
        best_room_id = None

        for room in rooms:
            if room.centroid is None:
                continue
            sim = _cosine_similarity(query_embedding, room.centroid)
            if sim > best_sim:
                best_sim = sim
                best_room_id = room.room_id

        return best_room_id

    # -- Placement ---------------------------------------------------------

    def place_all(self) -> dict[str, str]:
        """Place all store memories into rooms using centroid FIT/NEW logic.

        Returns:
            Mapping from memory ids to assigned room ids.
        """
        # NOTE (single-copy audit): ``self._store`` is the eval fixture
        # (eval.spatial_store.MemoryStore), whose SELF-CONTAINED schema
        # keeps its own ``embedding BLOB`` column by design — this is NOT
        # the production schema, where migration 005 dropped the column
        # and vectors live only in the Lance table.  Production read
        # paths (LocalSearch / the vec0 mirror) never SELECT the blob.
        rows = self._store.conn.execute(
            "SELECT memory_id, room_id, content, embedding FROM memories ORDER BY rowid"
        ).fetchall()

        if not rows:
            self._placed = True
            return {}

        dim = self._store.conn.execute(
            "SELECT length(embedding) / 4 FROM memories LIMIT 1"
        ).fetchone()[0]

        def _parse_emb(blob: bytes) -> list[float]:
            return list(struct.unpack(f"<{dim}f", blob))

        room_embeddings: dict[str, list[list[float]]] = {}
        room_centroids: dict[str, list[float]] = {}
        assignment: dict[str, str] = {}

        existing_rooms = self._store.rooms_of()

        room_counter = max(
            (
                int(room.room_id.split("_")[-1])
                for room in existing_rooms
                if room.room_id.startswith("room_")
                and room.room_id.split("_")[-1].isdigit()
            ),
            default=0,
        )

        for room in existing_rooms:
            rid = room.room_id
            if room.centroid is not None:
                room_centroids[rid] = list(room.centroid)
                # Fixture-schema read (see the NOTE in place_all above):
                # the eval store keeps its own embedding blobs.
                member_rows = self._store.conn.execute(
                    "SELECT embedding FROM memories WHERE room_id = ?",
                    (rid,),
                ).fetchall()
                room_embeddings[rid] = [_parse_emb(r[0]) for r in member_rows if r[0]]
            else:
                # Room exists but has no centroid yet — compute from
                # existing memories so that pre-seeded rooms are respected.
                # Fixture-schema read (see the NOTE in place_all above).
                member_rows = self._store.conn.execute(
                    "SELECT embedding FROM memories WHERE room_id = ?",
                    (rid,),
                ).fetchall()
                room_embeddings[rid] = [_parse_emb(r[0]) for r in member_rows if r[0]]
                if room_embeddings[rid]:
                    room_centroids[rid] = _mean_embedding(room_embeddings[rid])
                else:
                    room_centroids[rid] = []

        for row in rows:
            memory_id = str(row[0])
            content = row[2]
            embedding = _parse_emb(row[3])

            decision, target_room = self._decide_placement(
                embedding, room_centroids, room_embeddings
            )

            if decision == "new":
                room_counter += 1
                room_id = f"room_{room_counter:04d}"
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
                target_room = room_id
            else:
                assert target_room is not None
                room_embeddings[target_room].append(embedding)
                new_centroid = _mean_embedding(room_embeddings[target_room])
                room_centroids[target_room] = new_centroid

                self._store.upsert_room(
                    Room(
                        room_id=target_room,
                        name=target_room,
                        centroid=list(new_centroid),
                        entry_memory_id=None,
                        visit_count=0,
                        last_visited=None,
                    )
                )

            self._store.conn.execute(
                "UPDATE memories SET room_id = ? WHERE memory_id = ?",
                (target_room, memory_id),
            )
            self._store.conn.execute(
                "UPDATE memories_vec SET room_id = ? WHERE memory_id = ?",
                (target_room, memory_id),
            )

            assignment[memory_id] = target_room

        self._store.conn.commit()

        for room in existing_rooms:
            count = self._store.memory_count(room_id=room.room_id)
            if count == 0:
                self._store.conn.execute(
                    "DELETE FROM rooms WHERE room_id = ?", (room.room_id,)
                )
        self._store.conn.commit()

        self._placed = True
        return assignment

    def _decide_placement(
        self,
        embedding: list[float],
        room_centroids: dict[str, list[float]],
        room_embeddings: dict[str, list[list[float]]],
    ) -> tuple[str, str | None]:
        """Decide FIT or NEW for a memory embedding."""
        active_rooms = {
            rid: centroid for rid, centroid in room_centroids.items() if centroid
        }

        if not active_rooms:
            return ("new", None)

        if self._config.room_max_size > 0:
            eligible = {
                rid: centroid
                for rid, centroid in active_rooms.items()
                if len(room_embeddings.get(rid, [])) < self._config.room_max_size
            }
            if not eligible:
                return ("new", None)
            active_rooms = eligible

        best_sim = -1.0
        best_room = None

        for rid, centroid in active_rooms.items():
            sim = _cosine_similarity(embedding, centroid)
            if sim > best_sim:
                best_sim = sim
                best_room = rid

        if best_room is None:
            return ("new", None)

        if best_sim >= self._config.room_fit_threshold:
            return ("fit", best_room)

        cosine_distance = 1.0 - best_sim
        if cosine_distance >= self._config.new_room_min_distance:
            return ("new", None)

        return ("fit", best_room)

    # -- Properties --------------------------------------------------------

    def reset_routing_seconds(self) -> None:
        """Reset accumulated routing latency to zero."""
        self.routing_seconds = 0.0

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
        return self._provider.model_id

    @property
    def config(self) -> PlacementConfig:
        """The placement configuration in use."""
        return self._config

    @property
    def placed(self) -> bool:
        """Whether placement has been performed."""
        return self._placed
