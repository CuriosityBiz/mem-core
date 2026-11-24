"""Sync compat wrapper for the async FakeEmbedder port.

The tantu_core FakeEmbedder uses async methods (``embed``, ``dim``,
``model_id``).  This module provides a synchronous FakeEmbedder that
matches the old eval interface so existing test fixtures work without
changes.

This wrapper runs the async methods synchronously via the _compat
module.
"""

from __future__ import annotations

from eval._compat import async_run


class FakeEmbedder:
    """Sync wrapper around the async tantu_core FakeEmbedder.

    Matches the old eval FakeEmbedder interface so existing fixtures
    work without async changes.

    Args:
        dim: Output dimension.  Defaults to 384.
    """

    _inner: FakeEmbedder

    def __init__(self, dim: int = 384) -> None:
        from tantu_core.embedding.fake_provider import (
            FakeEmbedder as _AsyncFakeEmbedder,
        )

        self._inner = _AsyncFakeEmbedder(dim=dim)
        self._dim = dim  # public dim for eval-side access

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Produce deterministic vectors for *texts* (sync)."""
        return async_run(self._inner.embed(texts))

    def embed_query(self, texts: list[str]) -> list[list[float]]:
        """Produce query vectors (sync — identical to embed for fake)."""
        return async_run(self._inner.embed_query(texts))

    @property
    def model_id(self) -> str:
        """The model identifier (sync property)."""
        return "fake"

    @property
    def dim(self) -> int:
        """The configured dimension (sync property)."""
        return self._dim
