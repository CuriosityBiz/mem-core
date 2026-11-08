"""OpenAI-compatible embedding provider for tantu_core.

Wraps an OpenAI-compatible HTTP API (e.g. Lemonade GGUF engine, Ollama
with the OpenAI shim, any /v1/embeddings endpoint) behind the
:class:`tantu_core.ports.EmbeddingProvider` protocol.

**No ``to_thread``** — the provider uses ``httpx.AsyncClient`` natively
for all async operations; there is no synchronous blocking path.

**Query prefixes** — come exclusively from the
``query_prefix`` field of the :class:`~tantu_core.config.EmbeddingPreset`.
Document embeddings (``embed``) are never prefixed;
:attr:`embed_query` prepends the prefix to query texts before calling
:attr:`embed`.

**Lemonade provenance:** The Lemonade platform deploys GGUF-quantised
models behind an OpenAI-compatible API.  Query ``/v1/embeddings``
with ``input`` (string or list), ``model``, and optional
``encoding_format``.  Responses carry ``data[].embedding``.

.. warning::

   GGUF engine output is **not** bit-identical to
   ``sentence_transformers`` fp32.  Switching presets requires the
   1.18 re-embed + RESULTS provenance note documented in
   :class:`~tantu_core.config.EmbeddingPreset`.

Design source: R1-R4 of segment 1.19.2 specification.
"""

from __future__ import annotations

import os
import warnings
from typing import Any

import httpx

from tantu_core.config import EmbeddingPreset


class EngineRequestError(RuntimeError):
    """Error wrapping a non-2xx HTTP response.

    Attributes:
        status_code: The HTTP status code from the failed response.
        body_summary: First 200 characters of the response body,
            truncated with an ellipsis if longer.
    """

    def __init__(self, status_code: int, body: bytes) -> None:
        self.status_code = status_code
        decoded = body.decode("utf-8", errors="replace")
        truncated = decoded[:200]
        self.body_summary = truncated + "…" if len(decoded) > 200 else truncated
        super().__init__(f"HTTP {status_code}: {self.body_summary}")


class OpenAIEmbeddingProvider:
    """Wraps an OpenAI-compatible API server behind
    :class:`tantu_core.ports.EmbeddingProvider`.

    All communication is async via ``httpx.AsyncClient`` — no
    ``asyncio.to_thread`` anywhere.

    Explicit constructor overrides beat preset values.  When
    ``api_key`` is ``None`` and ``preset.api_key_env`` is non-empty,
    the value is read from ``os.environ[preset.api_key_env]``.
    When the resolved API key is empty, the ``Authorization`` header
    is omitted entirely (Lemonade accepts keyless requests).

    Args:
        preset: Embedding preset carrying model_id, dim,
            window_tokens, query_prefix, and engine-specific
            tunables (base_url, api_key_env, timeout).
            If ``None``, the active preset from
            :func:`~tantu_core.config.get_settings` is resolved.
        base_url: Optional explicit override for the API base URL.
            Falls back to ``preset.base_url`` when ``None``.
        api_key: Optional explicit API key.  When ``None``,
            reads from ``os.environ[preset.api_key_env]`` (when
            ``preset.api_key_env`` is non-empty).  When the
            resolved key is empty, no ``Authorization`` header
            is sent.
        timeout: Optional explicit timeout in seconds.
            Falls back to ``preset.timeout`` when ``None``.
        batch_size: Optional explicit batch size for chunking
            large input lists.  Defaults to ``preset.dim``
            (a safe heuristic; the API usually caps at 32-100).

    Example:
        >>> from tantu_core.embedding.openai_provider import (
        ...     OpenAIEmbeddingProvider,
        ... )
        >>> provider = OpenAIEmbeddingProvider()  # active preset
        >>> vectors = await provider.embed(["hello world"])
    """

    _model_name: str
    _dim: int
    _window_tokens: int
    _query_prefix: str
    _base_url: str
    _api_key: str | None
    _timeout: float
    _batch_size: int

    def __init__(
        self,
        preset: EmbeddingPreset | None = None,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float | None = None,
        batch_size: int | None = None,
    ) -> None:
        from tantu_core.config import get_settings

        settings = get_settings()
        self._preset: EmbeddingPreset = (
            preset if preset is not None else settings.active
        )
        self._model_name = self._preset.model_id
        self._dim = self._preset.dim
        self._window_tokens = self._preset.window_tokens
        self._query_prefix = self._preset.query_prefix

        # Resolve overrides: explicit > preset > empty-string default
        self._base_url = base_url if base_url is not None else self._preset.base_url
        self._timeout = timeout if timeout is not None else self._preset.timeout

        # API key resolution
        raw_key = api_key
        if raw_key is None and self._preset.api_key_env:
            raw_key = os.environ.get(self._preset.api_key_env)
        # Treat empty string as None (no header)
        self._api_key = raw_key if raw_key else None

        # Batch size: explicit > settings.batch_size > preset.dim (fallback)
        if batch_size is not None:
            self._batch_size = batch_size
        else:
            self._batch_size = settings.batch_size

        # GGUF provenance warning: fires when the GGUF (openai-engine)
        # model is actually constructed — the true "you are using GGUF"
        # moment.  Deliberately NOT emitted at preset-validation time:
        # merely defining an inactive GGUF preset must not warn on every
        # config load.
        if self._preset.engine == "openai":
            warnings.warn(
                "Preset engine 'openai' uses a GGUF-quantised model which is "
                "NOT bit-identical to the fp32 sentence_transformers embedding. "
                "Switching between these presets requires a full re-embed "
                "with RESULTS provenance — existing vectors become incompatible.",
                UserWarning,
                stacklevel=2,
            )

        self._client: httpx.AsyncClient | None = None

    # -- EmbeddingProvider -----------------------------------------------

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Produce vectors via the OpenAI-compatible API.

        Texts are chunked into batches of :attr:`_batch_size` and
        sent as separate ``POST`` requests.  Results are concatenated
        in order.

        The batch loop runs entirely async — no ``to_thread``.

        Args:
            texts: Input texts to embed.

        Returns:
            List of vectors, one per input text.

        Raises:
            EngineRequestError: On non-2xx HTTP response.
            httpx.ConnectError / httpx.ReadTimeout: On network
                failures (wrapped with clear message).
        """
        if not texts:
            return []

        client = self._ensure_client()
        vectors: list[list[float]] = []

        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            try:
                response = await client.post(
                    f"{self._base_url.rstrip('/')}/v1/embeddings",
                    json={
                        "model": self._model_name,
                        "input": batch,
                    },
                )
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                raise EngineRequestError(
                    exc.response.status_code, exc.response.content
                ) from exc
            body = response.json()
            data = body.get("data", [])
            if len(data) != len(batch):
                raise ValueError(f"expected {len(batch)} embeddings, got {len(data)}")
            # Scatter by index for safety (some servers return unordered data)
            index_scatter: dict[int, list[float]] = {}
            for item in data:
                idx = item.get("index")
                emb = item["embedding"]
                if idx is not None:
                    index_scatter[idx] = emb
            for i in range(len(batch)):
                if i in index_scatter:
                    vectors.append(index_scatter[i])
                else:
                    vectors.append(data[i]["embedding"])

        if vectors and len(vectors[0]) != self._dim:
            raise ValueError(
                f"model output dim {len(vectors[0])} != expected {self._dim}"
            )
        return vectors

    async def embed_query(self, texts: list[str]) -> list[list[float]]:
        """Embed *texts* as queries with the model's query prompt.

        The prefix from :attr:`_query_prefix` is prepended to each
        query text before embedding.  When no prefix is configured,
        queries pass straight through to :meth:`embed`.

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

    def _ensure_client(self) -> httpx.AsyncClient:
        """Return the HTTP client, creating it lazily on first call.

        Sets the ``Authorization: Bearer <key>`` header only when
        :attr:`_api_key` is non-empty.

        Returns:
            Configured :class:`httpx.AsyncClient`.
        """
        if self._client is None:
            kwargs: dict[str, Any] = {
                "base_url": self._base_url,
                "timeout": self._timeout,
                "follow_redirects": False,
            }
            if self._api_key:
                kwargs["headers"] = {"Authorization": f"Bearer {self._api_key}"}
            self._client = httpx.AsyncClient(**kwargs)
        return self._client

    async def close(self) -> None:
        """Close the underlying HTTP client.

        Call this in tests or at shutdown to avoid resource leaks.
        """
        if self._client is not None:
            await self._client.aclose()
            self._client = None
