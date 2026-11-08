"""OpenAI-compatible reranker for tantu_core.

Wraps an OpenAI-compatible rerank endpoint (e.g. Lemonade /v1/rerank,
Cohere rerank via shim) behind the :class:`tantu_core.ports.Reranker`
protocol.

**No ``to_thread``** — uses ``httpx.AsyncClient`` natively.

**Rerank response mapping:** The API returns ``results[]`` with
``index`` and ``relevance_score`` (unordered).  We scatter them
into an ordered list of length ``len(docs)``: position ``results[i].index``
gets ``results[i].relevance_score``; any position with no result
(i.e. a doc with missing index) gets ``0.0`` (unscored).

.. note::

   The documented deviation for ``/v1/rerank`` vs the OpenAI spec:
   some GGUF engines (Lemonade) return ``relevance_score`` rather
   than ``relevance_scores`` or ``logit``.  This adapter normalises
   to ``relevance_score`` — the key used by the Lemonade GGUF engine.

Design source: R3 of segment 1.19.2 specification.
"""

from __future__ import annotations

import os
from typing import Any

import httpx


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


class OpenAIReranker:
    """Wraps an OpenAI-compatible rerank endpoint behind
    :class:`tantu_core.ports.Reranker`.

    All communication is async via ``httpx.AsyncClient`` — no
    ``asyncio.to_thread``.

    API key resolution: when ``api_key`` is ``None`` and
    ``api_key_env`` is non-empty, the value is read from
    ``os.environ[api_key_env]``.  When the resolved key is empty,
    no ``Authorization`` header is sent.

    Args:
        model_id: Model identifier for the rerank endpoint.
        base_url: Base URL of the API (e.g. ``"http://localhost:8000"``).
        api_key_env: Environment variable carrying the API key.
            Defaults to ``"OPENAI_API_KEY"``.
        api_key: Optional explicit API key.  Overrides
            ``api_key_env`` when provided.
        timeout: Request timeout in seconds.  Defaults to ``60.0``.

    Example:
        >>> from tantu_core.rank.openai_reranker import OpenAIReranker
        >>> reranker = OpenAIReranker("rerank-model")
        >>> scores = await reranker.rerank("query", ["doc1", "doc2"])
    """

    def __init__(
        self,
        model_id: str,
        *,
        base_url: str = "",
        api_key_env: str = "OPENAI_API_KEY",
        timeout: float = 60.0,
        api_key: str | None = None,
    ) -> None:
        self._model_id = model_id
        self._base_url = base_url.rstrip("/") if base_url else ""
        self._timeout = timeout

        # API key resolution
        raw_key = api_key
        if raw_key is None and api_key_env:
            raw_key = os.environ.get(api_key_env)
        self._api_key = raw_key if raw_key else None

        self._client: httpx.AsyncClient | None = None

    # -- Reranker ----------------------------------------------------------

    async def rerank(self, query: str, docs: list[str]) -> list[float]:
        """Score *docs* against *query* via the rerank API.

        Sends all documents in a single request.  The API returns
        ``results[]`` with ``index`` and ``relevance_score`` —
        these are scattered into an ordered list of length ``len(docs)``.
        Documents with missing indices receive ``0.0``.

        Args:
            query: Query text.
            docs: Documents to score.

        Returns:
            List of float scores, one per document, in the same order
            as *docs*.  Higher scores indicate better relevance.

        Raises:
            EngineRequestError: On non-2xx HTTP response.
        """
        if not docs:
            return []

        client = self._ensure_client()
        try:
            response = await client.post(
                f"{self._base_url}/v1/rerank",
                json={
                    "model": self._model_id,
                    "query": query,
                    "documents": docs,
                    "top_n": len(docs),
                },
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise EngineRequestError(
                exc.response.status_code, exc.response.content
            ) from exc
        body = response.json()

        # Scatter: build result dict keyed by index
        results = body.get("results", [])
        score_map: dict[int, float] = {}
        for item in results:
            idx = item.get("index")
            score = item.get("relevance_score", 0.0)
            if idx is not None:
                score_map[idx] = score

        # Build ordered list: missing indices get 0.0
        scores = [score_map.get(i, 0.0) for i in range(len(docs))]
        return scores

    async def model_id(self) -> str:
        """Return the pinned model identifier."""
        return self._model_id

    # -- Internal ----------------------------------------------------------

    def _ensure_client(self) -> httpx.AsyncClient:
        """Return the HTTP client, creating it lazily on first call.

        Sets ``Authorization: Bearer <key>`` only when the resolved
        key is non-empty.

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
        """Close the underlying HTTP client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None
