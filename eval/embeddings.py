"""Embedding provider interface and adapters for the eval harness.

Defines ``EmbeddingProvider`` protocol (``embed``, ``model_id``, ``dim``)
with two adapters:

* ``FastEmbedProvider`` — wraps ``fastembed.TextEmbedding`` (ONNX, lazy
  import).  Real model loaded only when ``embed()`` is first called.
* ``FakeEmbedder`` — deterministic text → vector mapping for tests.
  Hashes each text to a seed, generates gauss(0,1) vector, L2-normalizes.
  Same text always produces the same vector, across runs and processes.

No tantu_core imports — standalone eval module.
"""

from __future__ import annotations

import hashlib
import math
import random
from typing import Any, Protocol, runtime_checkable

from eval._store.types import EMBEDDING_DIM

# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Embedding model interface for the eval harness.

    One model pinned per layer run (MemDelta protocol constraint).

    Methods:
        embed: Produce dense vectors for a batch of text inputs.
        model_id: Canonical identifier of the underlying model.
        dim: Dimensionality of produced vectors.
    """

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Produce dense vectors for *texts*.

        Args:
            texts: Input texts to embed.

        Returns:
            List of vectors, same length as *texts*, each of length
            ``dim()``.  Vectors are **not** guaranteed to be normalized —
            callers that need unit vectors should call
            :func:`eval._store.types.normalize_embedding`.
        """
        ...

    def model_id(self) -> str:
        """Return the canonical model identifier."""
        ...

    def dim(self) -> int:
        """Return the output dimension of the model."""
        ...


# ---------------------------------------------------------------------------
# FakeEmbedder (deterministic, no real model)
# ---------------------------------------------------------------------------


class FakeEmbedder:
    """Deterministic embedding provider for tests.

    Maps each input text to a seed via MD5 hash, generates a gauss(0,1)
    vector with that seed, and L2-normalizes the result.  Identical texts
    always produce identical vectors, across runs and processes.

    Does **not** load or call any real model.

    Args:
        dim: Output dimension.  Defaults to :data:`EMBEDDING_DIM` (384).
    """

    _dim: int

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self._dim = dim

    # -- EmbeddingProvider -------------------------------------------------

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Produce deterministic vectors for *texts*.

        Args:
            texts: Input texts.

        Returns:
            List of L2-normalized vectors of length ``dim()``.
        """
        return [_fake_vec(text, self._dim) for text in texts]

    def model_id(self) -> str:
        """Return the fake model identifier."""
        return "fake"

    def dim(self) -> int:
        """Return the configured dimension."""
        return self._dim


def _fake_vec(text: str, dim: int) -> list[float]:
    """Generate a deterministic unit vector from *text*.

    Hashes *text* to an integer seed via MD5, feeds that seed to
    ``random.Random``, draws *dim* gauss(0,1) values, and L2-normalizes.

    Args:
        text: Input text to hash.
        dim: Desired vector length.

    Returns:
        Unit-length vector (L2 norm ≈ 1.0).
    """
    seed = int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16)
    rng = random.Random(seed)
    vec = [rng.gauss(0, 1) for _ in range(dim)]
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec]


# ---------------------------------------------------------------------------
# FastEmbedProvider (real ONNX model, lazy import)
# ---------------------------------------------------------------------------


class FastEmbedProvider:
    """Wraps ``fastembed.TextEmbedding`` behind :class:`EmbeddingProvider`.

    The underlying ONNX model is imported and loaded lazily on the first
    call to :meth:`embed`.  Constructor only validates parameters.

    Args:
        model_name: HuggingFace model id.  Defaults to
            ``sentence-transformers/all-MiniLM-L6-v2`` (384d).
        cache_dir: Optional directory for cached model files.
        dim: Expected embedding dimension.  Defaults to
            :data:`EMBEDDING_DIM` (384).

    Raises:
        ValueError: If *dim* does not match the model's output size
            (checked lazily on first ``embed()`` call).
    """

    _model_name: str
    _cache_dir: str | None
    _dim: int
    _engine: Any | None

    def __init__(
        self,
        *,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        cache_dir: str | None = None,
        dim: int = EMBEDDING_DIM,
    ) -> None:
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._dim = dim
        self._engine = None

    # -- EmbeddingProvider -------------------------------------------------

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Produce vectors via fastembed.

        Lazily imports ``fastembed.TextEmbedding`` and downloads/loads
        the model on first call.  Subsequent calls reuse the cached
        engine instance.

        Args:
            texts: Input texts to embed.

        Returns:
            List of vectors, one per input text.

        Raises:
            RuntimeError: If fastembed is not installed.
        """
        engine = self._ensure_engine()
        raw = list(engine.embed(texts))
        # fastembed returns numpy arrays; convert to plain Python lists.
        vectors: list[list[float]] = [list(v) for v in raw]
        if vectors and len(vectors[0]) != self._dim:
            raise ValueError(
                f"model output dim {len(vectors[0])} != expected {self._dim}"
            )
        return vectors

    def model_id(self) -> str:
        """Return the pinned model identifier."""
        return self._model_name

    def dim(self) -> int:
        """Return the configured dimension."""
        return self._dim

    # -- Internal ----------------------------------------------------------

    def _ensure_engine(self) -> Any:
        """Return the fastembed engine, loading it on first call."""
        if self._engine is None:
            from fastembed import TextEmbedding  # lazy heavy import

            self._engine = TextEmbedding(
                model_name=self._model_name,
                cache_dir=self._cache_dir,
            )
        return self._engine
