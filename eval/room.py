"""Eval-scoped Room type for spatial layers 4-7.

These layers are Phase-0 spatial features that don't exist in tantu_core.
This module provides the Room dataclass they depend on, plus
normalize_embedding (mirrored from tantu_core for eval-only use).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Room:
    """Compatibility room type for spatial layers (eval-only).

    This type is not part of tantu_core — it belongs to the eval-only
    spatial feature set (layers 4-7) that was cut from tantu_core at
    the Phase 0 decision gate.

    Attributes:
        room_id: Room identifier.
        name: Room display name.
        centroid: Room centroid vector (or None).
        entry_memory_id: First memory in this room.
        visit_count: Number of queries routed to this room.
        last_visited: ISO timestamp of last visit.
    """

    room_id: str
    name: str
    centroid: list[float] | None
    entry_memory_id: str | None
    visit_count: int
    last_visited: str | None = None


def normalize_embedding(embedding: list[float]) -> list[float]:
    """Normalize an embedding to unit length (L2 normalization).

    Args:
        embedding: Dense vector.

    Returns:
        Unit-length vector.
    """
    norm = math.sqrt(sum(v * v for v in embedding))
    if norm == 0.0:
        return embedding
    return [v / norm for v in embedding]
