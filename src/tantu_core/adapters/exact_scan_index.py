"""Exact-scan VectorIndex adapter for tantu_core.

Implements the :class:`~tantu_core.ports.VectorIndex` port using a
pure-SQL exact scan: computes cosine similarity between the query
and every stored embedding, then ranks and limits.

This is the O(N) fallback, permanently tested per stack.md §1.
Rankings are **bit-identical** to the vec0 adapter because both
operate on the same normalized embeddings with the same score
ordering (cosine similarity).

**Read-only:** this adapter queries the ``memories`` table directly
(owned by :class:`~tantu_core.adapters.relational_store.RelationalStore`
via migration-1).  It never writes to that table.

Score convention: raw cosine similarity in ``[-1, 1]``, higher is
better. Zero-norm vectors produce ``0.0`` score. NULL (length
mismatch) rows are excluded.

Scope pushdown: ``WHERE project = ?`` and optionally
``AND topic_id = ?`` filter the scan before the ORDER BY.

Usage
-----
>>> import asyncio
>>> from tantu_core.adapters.exact_scan_index import ExactScanIndex
>>> index = ExactScanIndex(":memory:", dim=384)
>>> try:
...     hits = await index.search([0.1] * 384, k=10)
... finally:
...     index.close()
"""

from __future__ import annotations

import math
import sqlite3
import struct
import typing

from tantu_core.ports import VectorIndex
from tantu_core.types import Hit, Scope

if typing.TYPE_CHECKING:
    pass


# ---------------------------------------------------------------------------
# Helpers (ported verbatim from eval._store.types)
# ---------------------------------------------------------------------------


def _normalize_embedding(embedding: list[float]) -> list[float]:
    """Normalize an embedding to unit length (L2 normalization).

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

    Uses the same logic as the eval store's registered SQL function.

    Args:
        a_blob: Packed float32 bytes (first vector), little-endian.
        b_blob: Packed float32 bytes (second vector), little-endian.

    Returns:
        Cosine similarity in ``[-1, 1]``, or ``None`` if lengths
        differ or either blob is empty or zero-norm.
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


# ---------------------------------------------------------------------------
# Concrete adapter
# ---------------------------------------------------------------------------


class ExactScanIndex(VectorIndex):
    """Exact-scan cosine similarity index (read-only).

    Queries the ``memories`` table directly (owned by
    :class:`~tantu_core.adapters.relational_store.RelationalStore`
    via migration-1).  Computes cosine similarity against every
    stored embedding, then ranks and limits.

    **Read-only:** this adapter never writes to the ``memories``
    table.  The ``index_memory()`` method is a documented no-op
    (there is nothing to precompute — similarity is computed on-the-fly).

    The constructor opens its own connection (not shared with
    :class:`~tantu_core.adapters.relational_store.RelationalStore`);
    it queries the ``memories`` table directly.

    Args:
        db_path: Database file path. ``None`` or ``":memory:"`` for
            ephemeral in-memory databases.
        dim: Embedding dimension (used for query blob creation).

    Usage:
        >>> idx = ExactScanIndex("tantu.db", dim=384)
        >>> # Populate memories via RelationalStore first
        >>> await idx.search(query, k=10)
        >>> idx.close()
    """

    _conn: sqlite3.Connection
    _dim: int

    def __init__(self, db_path: str | None = None, *, dim: int = 384) -> None:
        """Create an exact-scan index backed by *db_path*.

        Opens a fresh SQLite connection with WAL mode, busy timeout,
        FK enforcement, and the cosine-similarity function registered.

        Args:
            db_path: Database file path, or ``None`` for in-memory.
            dim: Embedding dimension for query blob creation.
        """
        path_str: str | None = str(db_path) if db_path is not None else None
        self._conn = sqlite3.connect(path_str or ":memory:", check_same_thread=False)
        self._conn.execute("PRAGMA busy_timeout = 5000")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.create_function(
            "tantu_cosine_similarity",
            2,
            _cosine_similarity,
        )
        self._dim = dim

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    # -- Port: search -----------------------------------------------------

    async def search(
        self,
        query_embedding: list[float],
        *,
        k: int = 10,
        scope: Scope | None = None,
    ) -> list[Hit]:
        """Exact-scan cosine similarity search.

        Queries the ``memories`` table (owned by
        :class:`~tantu_core.adapters.relational_store.RelationalStore`)
        and computes cosine similarity against every stored embedding,
        then ranks and limits to *k* results. Pushes scope filters
        (project/topic) into the WHERE clause.

        Args:
            query_embedding: Dense query vector (normalized).
            k: Maximum number of results.
            scope: Optional project/topic scoping.

        Returns:
            Ranked hits (highest cosine similarity first, 1-indexed).
        """
        query_blob = _serialize_float32(_normalize_embedding(query_embedding))

        scope_project = scope.project if scope else None
        scope_topic = scope.topic if scope else None

        if scope_project is not None and scope_topic is not None:
            rows = self._conn.execute(
                """\
                SELECT memory_id,
                       tantu_cosine_similarity(embedding, ?) AS score
                FROM memories
                WHERE project = ?
                  AND topic_id = ?
                  AND tantu_cosine_similarity(embedding, ?) IS NOT NULL
                ORDER BY score DESC
                LIMIT ?
                """,
                (query_blob, scope_project, scope_topic, query_blob, k),
            ).fetchall()
        elif scope_project is not None:
            rows = self._conn.execute(
                """\
                SELECT memory_id,
                       tantu_cosine_similarity(embedding, ?) AS score
                FROM memories
                WHERE project = ?
                  AND tantu_cosine_similarity(embedding, ?) IS NOT NULL
                ORDER BY score DESC
                LIMIT ?
                """,
                (query_blob, scope_project, query_blob, k),
            ).fetchall()
        elif scope_topic is not None:
            rows = self._conn.execute(
                """\
                SELECT memory_id,
                       tantu_cosine_similarity(embedding, ?) AS score
                FROM memories
                WHERE topic_id = ?
                  AND tantu_cosine_similarity(embedding, ?) IS NOT NULL
                ORDER BY score DESC
                LIMIT ?
                """,
                (query_blob, scope_topic, query_blob, k),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """\
                SELECT memory_id,
                       tantu_cosine_similarity(embedding, ?) AS score
                FROM memories
                WHERE tantu_cosine_similarity(embedding, ?) IS NOT NULL
                ORDER BY score DESC
                LIMIT ?
                """,
                (query_blob, query_blob, k),
            ).fetchall()

        return [
            Hit(memory_id=str(row[0]), score=float(row[1]), rank=i + 1)
            for i, row in enumerate(rows)
        ]

    # -- Concrete: index_memory ------------------------------------------

    async def index_memory(
        self,
        memory_id: str,
        embedding: list[float],
    ) -> None:
        """No-op: ExactScanIndex does not write the memories table.

        The ``memories`` table is owned by
        :class:`~tantu_core.adapters.relational_store.RelationalStore`
        via migration-1.  This adapter only reads it.

        Args:
            memory_id: Ignored.
            embedding: Ignored.

        Returns:
            ``None``.
        """
        return None

    async def indexed(self) -> int:
        """Return the number of memories in the underlying table.

        Since this adapter reads the ``memories`` table directly,
        the count is the total rows in that table.

        Returns:
            Number of rows in the ``memories`` table.
        """
        count = self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()
        return int(count[0]) if count else 0

    # -- Concrete: recreate_for_dim (no-op) ------------------------------

    async def recreate_for_dim(self, dim: int) -> None:
        """No-op: ExactScanIndex reads from the ``memories`` table.

        No separate vec0 table exists for exact-scan — cosine
        similarity is computed on-the-fly from stored embeddings.
        The dimension parameter is accepted for protocol conformance
        but has no effect.

        Args:
            dim: Ignored.
        """
        return None


# ---------------------------------------------------------------------------
# Helper: float32 serialization (no sqlite_vec dependency)
# ---------------------------------------------------------------------------


def _serialize_float32(vector: list[float]) -> bytes:
    """Serialize a list of floats to packed float32 little-endian bytes.

    Matches :func:`sqlite_vec.serialize_float32` output so that the
    exact-scan adapter can read the same BLOBs stored by
    :class:`~tantu_core.adapters.relational_store.RelationalStore`.

    Args:
        vector: List of floats.

    Returns:
        Packed bytes (``len(vector) * 4`` bytes, little-endian float32).
    """
    return struct.pack(f"<{len(vector)}f", *vector)
