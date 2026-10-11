"""Shared types and constants for eval store."""

from __future__ import annotations

import math
import struct
from typing import TypedDict

import sqlite_vec  # type: ignore[import-untyped]

EMBEDDING_DIM: int = 384
"""Default embedding dimension.  Updated when Phase 0 pins the model."""


class Room(TypedDict):
    """A conceptual room (cluster of related memories)."""

    room_id: str
    name: str
    centroid: list[float] | None
    entry_memory_id: str | None
    visit_count: int
    last_visited: str | None


class Memory(TypedDict):
    """A single stored memory unit."""

    memory_id: str
    room_id: str
    content: str
    embedding: list[float]
    idempotency_key: str
    temporal_rank: float
    centroid_distance: float
    importance: float
    valid_from: str
    valid_to: str | None
    created_at: str
    source_uri: str | None
    span: str | None
    observed_at: str | None


class Scope(TypedDict):
    """Search scoping constraints."""

    room_id: str | None


class Hit(TypedDict):
    """A search result hit.

    Attributes:
        memory_id: Matching memory identifier.
        score: Similarity score (higher = better).  For vec0 this is
               ``1 - L2_distance`` on unit-normalized vectors (monotonically
               related to cosine similarity).  For exact-scan this is
               cosine similarity directly.  Rankings are identical; raw
               score values differ but order is preserved.  For FTS5 this
               is negated BM25 rank (lower BM25 = better, negated so
               "higher is better").
        rank: Position within the result set (1-based).
    """

    memory_id: str
    score: float
    rank: int


def serialize_embedding(embedding: list[float]) -> bytes:
    """Serialize a float32 embedding list to a BLOB.

    Uses the same format as sqlite-vec (float32 packed big-endian)
    so that the exact-scan fallback can read the stored values.

    Args:
        embedding: Dense vector of length ``EMBEDDING_DIM``.

    Returns:
        ``EMBEDDING_DIM * 4`` bytes of packed ``f`` values.
    """
    return sqlite_vec.serialize_float32(embedding)  # type: ignore[no-any-return]


def normalize_embedding(embedding: list[float]) -> list[float]:
    """Normalize an embedding to unit length (L2 normalization).

    Stored embeddings are normalized so that vec0 L2 distance on unit
    vectors is equivalent to cosine similarity:
    ``‖a - b‖² = 2 - 2·cos(θ)``.
    This keeps vec0 and exact-scan (cosine) rankings identical.

    Zero vectors are returned as-is (division by zero guard).

    Args:
        embedding: Dense vector (any magnitude).

    Returns:
        Unit-length vector with the same direction.
    """
    norm = math.sqrt(sum(v * v for v in embedding))
    if norm == 0.0:
        return embedding
    return [v / norm for v in embedding]


def _cosine_similarity(a_blob: bytes, b_blob: bytes) -> float | None:
    """Compute cosine similarity between two packed float32 blobs.

    Registered as a 2-argument SQL function (``cosine_similarity``).
    Used by the exact-scan fallback to rank memories without vec0.

    Args:
        a_blob: Packed float32 bytes (first vector), little-endian.
        b_blob: Packed float32 bytes (query vector), little-endian.

    Returns:
        Cosine similarity in ``[-1, 1]``, or ``None`` if lengths differ
        or either blob is empty.
    """
    if not a_blob or not b_blob or len(a_blob) != len(b_blob):
        return None

    dim = len(a_blob) // 4
    a = struct.unpack(f"<{dim}f", a_blob)
    b = struct.unpack(f"<{dim}f", b_blob)

    dot: float = sum(ax * bx for ax, bx in zip(a, b))
    norm_a: float = math.sqrt(sum(ax * ax for ax in a))
    norm_b: float = math.sqrt(sum(bx * bx for bx in b))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return float(dot / (norm_a * norm_b))
