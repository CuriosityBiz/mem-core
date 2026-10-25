"""Sentence Transformers embedding provider for tantu_core.

Wraps ``sentence_transformers.SentenceTransformer`` behind the
:class:`tantu_core.ports.EmbeddingProvider` protocol.

**Lazy engine** — the sentence-transformers / PyTorch stack is imported
*only* inside :meth:`_ensure_engine`, which runs on the first call to
:meth:`embed`.  This module is importable without torch installed.

**Batching** — all texts are embedded in fixed-size batches of 32
(default, configurable via ``batch_size`` in settings) to prevent
OOM on long-window models with large input sets.

**Query prefixes** — come exclusively from the ``query_prefix`` field
of the active :class:`~tantu_core.config.EmbeddingPreset`.  Document
embeddings are never prefixed; :meth:`embed_query` prepends the prefix
to query texts before calling :meth:`embed`.

Design source: eval/embeddings.py (port shape).
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Protocol, cast

from numpy.typing import NDArray

from tantu_core.config import EmbeddingPreset, get_settings

if TYPE_CHECKING:
    from collections.abc import Sequence
else:
    Protocol = object  # runtime shim — type annotations use string eval


class STEngine(Protocol):
    """Structural stub for ``sentence_transformers.SentenceTransformer``.

    Only the ``encode`` method is part of the port contract.

    Defined at module level so that tests can reference it for type
    annotations without importing torch or sentence_transformers.
    """

    def encode(
        self,
        sentences: Sequence[str],
        *,
        convert_to_numpy: bool = True,
    ) -> NDArray[Any]: ...


class SentenceTransformersProvider:
    """Wraps ``sentence_transformers.SentenceTransformer`` behind
    :class:`tantu_core.ports.EmbeddingProvider`.

    The underlying model is imported and loaded lazily on the first
    call to :meth:`embed`.  Constructor only validates parameters
    and caches settings.

    The query prefix is taken from the
    :class:`~tantu_core.config.EmbeddingPreset.query_prefix` when
    *preset* is provided; if *preset* is ``None``, the active preset
    from :func:`~tantu_core.config.get_settings` is used.

    Args:
        preset: Embedding preset containing model_id, dim,
            window_tokens, and query_prefix.  If ``None``, the active
            preset from :func:`~tantu_core.config.get_settings` is
            resolved.
        cache_dir: Optional override for the model cache directory.
            Falls back to ``settings.cache_dir`` when ``None``.
        batch_size: Fixed batch size for embedding calls.
            Defaults to ``settings.batch_size`` (32).

    Example:
        >>> from tantu_core.embedding.sentence_transformers_provider import (
        ...     SentenceTransformersProvider,
        ... )
        >>> provider = SentenceTransformersProvider()  # active preset
        >>> vectors = await provider.embed(["hello world"])
    """

    _model_name: str
    _dim: int
    _window_tokens: int
    _query_prefix: str
    _cache_folder: str | None
    _batch_size: int
    _engine: STEngine | None

    def __init__(
        self,
        preset: EmbeddingPreset | None = None,
        *,
        cache_dir: str | None = None,
        batch_size: int | None = None,
    ) -> None:
        settings = get_settings()
        self._preset: EmbeddingPreset = (
            preset if preset is not None else settings.active
        )
        self._model_name = self._preset.model_id
        self._dim = self._preset.dim
        self._window_tokens = self._preset.window_tokens
        self._query_prefix = self._preset.query_prefix
        self._cache_folder = cache_dir or str(settings.cache_dir_path)
        self._batch_size = batch_size or settings.batch_size
        self._engine: STEngine | None = None

    # -- EmbeddingProvider -------------------------------------------------

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Produce vectors via sentence-transformers.

        Lazily loads the model on first call.  Texts are embedded in
        batches of :attr:`_batch_size` — a full-corpus single call
        with a long-window model can produce very large padded tensors
        and was OOM-killed in prior runs; batching keeps the padded
        tensor small for every model.

        The batching loop runs in a sync helper via
        :func:`asyncio.to_thread` so the heavy engine call never
        blocks the event loop.

        Args:
            texts: Input texts to embed.

        Returns:
            List of vectors, one per input text.

        Raises:
            ValueError: If model output dimension does not match
                :attr:`_dim` (checked after the first non-empty batch).
        """
        return await asyncio.to_thread(self._embed_sync, texts)

    def _embed_sync(self, texts: list[str]) -> list[list[float]]:
        """Synchronous batching loop — runs off the event-loop thread.

        Args:
            texts: Input texts to embed.

        Returns:
            List of vectors, one per input text.
        """
        engine = self._ensure_engine()
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            ndarr = engine.encode(batch, convert_to_numpy=True)
            vectors.extend(ndarr.tolist())

        if vectors and len(vectors[0]) != self._dim:
            raise ValueError(
                f"model output dim {len(vectors[0])} != expected {self._dim}"
            )
        return vectors

    async def embed_query(self, texts: list[str]) -> list[list[float]]:
        """Embed *texts* as queries with the model's query prompt.

        The prefix from
        :attr:`_query_prefix` — sourced from the preset's
        ``query_prefix`` — is prepended to each query text before
        embedding.  When no prefix is configured, queries pass
        straight through to :meth:`embed`.

        Args:
            texts: Query texts.

        Returns:
            List of vectors, same conventions as :meth:`embed`.
        """
        if not self._query_prefix:
            return await self.embed(texts)
        prefixed = [f"{self._query_prefix}{text}" for text in texts]
        return await self.embed(prefixed)

    async def model_id(self) -> str:
        """Return the pinned model identifier."""
        return self._model_name

    async def dim(self) -> int:
        """Return the configured dimension."""
        return self._dim

    async def window_tokens(self) -> int:
        """Return the token window size from the preset."""
        return self._window_tokens

    # -- Internal ----------------------------------------------------------

    def _ensure_engine(self) -> STEngine:
        """Return the sentence-transformers engine, loading it on first call.

        The ``sentence_transformers`` import is function-local to keep
        the module importable without PyTorch.

        Returns:
            The :class:`~sentence_transformers.SentenceTransformer` engine.
        """
        if self._engine is None:
            from sentence_transformers import SentenceTransformer

            self._engine = cast(
                STEngine,
                SentenceTransformer(
                    self._model_name,
                    cache_folder=self._cache_folder,
                ),
            )
        assert self._engine is not None
        return self._engine
