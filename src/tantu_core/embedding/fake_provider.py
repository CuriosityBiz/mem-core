"""Deterministic fake embedding provider for tests.

Maps each input text to a seed via MD5 hash, generates a
``gauss(0,1)`` vector with that seed, and L2-normalizes.
Identical texts always produce identical vectors, across runs,
processes, and independent instances.

**Model id:** ``"fake"``.

**Parameters:**
- ``dim``: Output dimension (default 384, same as ``all-MiniLM-L6-v2``).
- ``window_tokens``: Token window size (default 512).  This parameter
  is ignored by the fake provider — it exists only for protocol
  conformance and mirrors the ``window_tokens`` port required by all
  embedding providers.

Design source: eval/embeddings.py (FakeEmbedder ported with async).
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import random


class FakeEmbedder:
    """Deterministic embedding provider for tests.

    Maps each input text to a seed via MD5 hash, generates a
    ``gauss(0,1)`` vector with that seed, and L2-normalizes the result.
    Identical texts always produce identical vectors, across runs
    and processes.

    Does **not** load or call any real model.

    Args:
        dim: Output dimension.  Defaults to 384 (all-MiniLM-L6-v2).
        window_tokens: Token window size for protocol conformance.
            Default 512.  This parameter is **ignored** by the fake —
            it exists solely because the
            :class:`~tantu_core.ports.EmbeddingProvider` protocol
            requires a ``window_tokens()`` method.
    """

    _dim: int
    _window_tokens: int

    def __init__(self, dim: int = 384, window_tokens: int = 512) -> None:
        self._dim = dim
        self._window_tokens = window_tokens
        self._embed_calls: int = 0  # number of embed() calls (for tests)
        self._embed_texts: list[list[str]] = []  # texts passed to embed() (for tests)

    # -- EmbeddingProvider -------------------------------------------------

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Produce deterministic vectors for *texts*.

        Args:
            texts: Input texts.

        Returns:
            List of L2-normalized vectors of length ``dim()``.
        """
        self._embed_calls += 1
        self._embed_texts.append(list(texts))
        return await asyncio.to_thread(self._embed_texts_fn, texts)

    def _embed_texts_fn(self, texts: list[str]) -> list[list[float]]:
        """Synchronous core — maps each text to a deterministic unit vector."""
        return [_fake_vec(text, self._dim) for text in texts]

    async def embed_query(self, texts: list[str]) -> list[list[float]]:
        """Queries embed identically to passages for the fake provider.

        No prompt is required by the fake model, so queries pass
        straight through to :meth:`embed`.

        Args:
            texts: Query texts.

        Returns:
            List of vectors, same conventions as :meth:`embed`.
        """
        return await self.embed(texts)

    async def model_id(self) -> str:
        """Return the fake model identifier."""
        return "fake"

    async def dim(self) -> int:
        """Return the configured dimension."""
        return self._dim

    async def window_tokens(self) -> int:
        """Return the configured window token size.

        This parameter is ignored by the fake provider — it exists
        only for protocol conformance.

        Returns:
            The ``window_tokens`` value passed to the constructor.
        """
        return self._window_tokens


def _fake_vec(text: str, dim: int) -> list[float]:
    """Generate a deterministic unit vector from *text*.

    Hashes *text* to an integer seed via MD5, feeds that seed to
    ``random.Random``, draws *dim* ``gauss(0,1)`` values, and
    L2-normalizes.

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
