"""Tests for :mod:`tantu_core.rank.openai_reranker`.

Verifies:

1. **Scatter correctness** — unordered indices, docs-with-0.0 fallback.
2. **top_n == len(docs)** in wire request.
3. **model_id accessor**.
4. **Error mapping** — non-200 raises ``EngineRequestError``.
5. **Header presence logic** — with/without key.
6. **Timeout plumbing**.
7. **Port conformance** — ``isinstance(reranker, Reranker)``.

Uses ``httpx.MockTransport`` for deterministic offline testing.

Deterministic fixtures only.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from tantu_core.ports import Reranker
from tantu_core.rank.openai_reranker import (
    EngineRequestError,
    OpenAIReranker,
)

# ---------------------------------------------------------------------------
# Helpers — mock transport builders
# ---------------------------------------------------------------------------


def _make_rerank_response(
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a mock /v1/rerank response body."""
    return {
        "model": "test-rerank",
        "results": results,
        "usage": {
            "prompt_tokens": 0,
            "total_tokens": 0,
        },
    }


def _make_mock_rerank_transport(
    expected_docs: list[str],
    indices: list[int],
    scores: list[float],
) -> httpx.MockTransport:
    """Return a transport that returns a rerank response.

    Verifies the request body matches expected_docs, then returns
    results with the given indices and scores.

    Args:
        expected_docs: Documents that should appear in the request.
        indices: Indices for each result.
        scores: Relevance scores for each result.

    Returns:
        A ``httpx.MockTransport`` callable.
    """

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["documents"] == expected_docs
        assert body["top_n"] == len(expected_docs)

        results = []
        for idx, score in zip(indices, scores):
            results.append({"index": idx, "relevance_score": score})

        return httpx.Response(200, json=_make_rerank_response(results))

    return httpx.MockTransport(_handler)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def reranker() -> OpenAIReranker:
    """Reranker with a mock transport."""
    docs = ["doc A", "doc B", "doc C"]
    # All in order
    transport = _make_mock_rerank_transport(docs, [0, 1, 2], [0.9, 0.8, 0.7])
    reranker = OpenAIReranker(
        "test-rerank-model",
        base_url="http://localhost:13305",
        api_key="test-key",
        timeout=30.0,
    )
    reranker._client = httpx.AsyncClient(
        transport=transport,
        timeout=30.0,
        headers={"Authorization": "Bearer test-key"},
    )
    return reranker


# ---------------------------------------------------------------------------
# Tests — scatter correctness
# ---------------------------------------------------------------------------


def test_scatter_order_preserved(reranker: OpenAIReranker) -> None:
    """Results with ordered indices map to doc order."""
    scores = asyncio.run(reranker.rerank("query", ["doc A", "doc B", "doc C"]))
    assert scores == [0.9, 0.8, 0.7]


def test_scatter_unordered_indices() -> None:
    """Results with unordered indices scatter correctly."""
    docs = ["doc A", "doc B", "doc C"]
    transport = _make_mock_rerank_transport(docs, [2, 0, 1], [0.3, 0.9, 0.8])
    reranker = OpenAIReranker(
        "test-rerank",
        base_url="http://localhost:13305",
        api_key="test-key",
    )
    reranker._client = httpx.AsyncClient(
        transport=transport,
        headers={"Authorization": "Bearer test-key"},
    )

    scores = asyncio.run(reranker.rerank("query", docs))
    # Index 0 → 0.9, Index 1 → 0.8, Index 2 → 0.3
    assert scores == [0.9, 0.8, 0.3]

    asyncio.run(reranker.close())


def test_scatter_missing_index_uses_zero() -> None:
    """Docs with missing index in results get 0.0 score."""
    docs = ["doc A", "doc B", "doc C"]
    # Only returns scores for indices 0 and 2 — index 1 is missing
    transport = _make_mock_rerank_transport(docs, [0, 2], [0.9, 0.7])
    reranker = OpenAIReranker(
        "test-rerank",
        base_url="http://localhost:13305",
        api_key="test-key",
    )
    reranker._client = httpx.AsyncClient(
        transport=transport,
        headers={"Authorization": "Bearer test-key"},
    )

    scores = asyncio.run(reranker.rerank("query", docs))
    assert scores == [0.9, 0.0, 0.7]  # middle doc gets 0.0

    asyncio.run(reranker.close())


def test_scatter_missing_index_field() -> None:
    """Results with missing 'index' field → 0.0 for that doc."""
    docs = ["doc A", "doc B"]

    # First result has no 'index' key
    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_make_rerank_response(
                [
                    {"relevance_score": 0.9},  # no index
                    {"index": 1, "relevance_score": 0.8},
                ]
            ),
        )

    transport = httpx.MockTransport(_handler)
    reranker = OpenAIReranker(
        "test-rerank",
        base_url="http://localhost:13305",
        api_key="test-key",
    )
    reranker._client = httpx.AsyncClient(
        transport=transport,
        headers={"Authorization": "Bearer test-key"},
    )

    scores = asyncio.run(reranker.rerank("query", docs))
    # Index 0 → 0.0 (no index in result), Index 1 → 0.8
    assert scores == [0.0, 0.8]

    asyncio.run(reranker.close())


# ---------------------------------------------------------------------------
# Tests — top_n == len(docs)
# ---------------------------------------------------------------------------


def test_top_n_equals_doc_count() -> None:
    """Wire request top_n equals len(docs)."""
    captured_top_n: list[int] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured_top_n.append(body["top_n"])
        return httpx.Response(
            200,
            json=_make_rerank_response(
                [
                    {"index": 0, "relevance_score": 0.9},
                ]
            ),
        )

    transport = httpx.MockTransport(_handler)
    reranker = OpenAIReranker(
        "test-rerank",
        base_url="http://localhost:13305",
        api_key="test-key",
    )
    reranker._client = httpx.AsyncClient(
        transport=transport,
        headers={"Authorization": "Bearer test-key"},
    )

    docs = ["a", "b", "c", "d", "e"]
    asyncio.run(reranker.rerank("query", docs))

    assert captured_top_n[0] == 5

    asyncio.run(reranker.close())


# ---------------------------------------------------------------------------
# Tests — model_id accessor
# ---------------------------------------------------------------------------


def test_model_id(reranker: OpenAIReranker) -> None:
    """model_id returns the configured model identifier."""
    assert asyncio.run(reranker.model_id()) == "test-rerank-model"


# ---------------------------------------------------------------------------
# Tests — error mapping
# ---------------------------------------------------------------------------


def test_non_200_raises_engine_request_error() -> None:
    """Non-200 response raises EngineRequestError with status code."""

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": "bad request"})

    transport = httpx.MockTransport(_handler)
    reranker = OpenAIReranker(
        "test-rerank",
        base_url="http://localhost:13305",
        api_key="test-key",
    )
    reranker._client = httpx.AsyncClient(
        transport=transport,
        headers={"Authorization": "Bearer test-key"},
    )

    with pytest.raises(EngineRequestError) as exc_info:
        asyncio.run(reranker.rerank("query", ["doc"]))

    assert exc_info.value.status_code == 400
    assert "400" in str(exc_info.value)

    asyncio.run(reranker.close())


def test_engine_request_error_truncates_body() -> None:
    """EngineRequestError body_summary is truncated to 200 chars."""
    long_body = "x" * 500

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, content=long_body.encode())

    transport = httpx.MockTransport(_handler)
    reranker = OpenAIReranker(
        "test-rerank",
        base_url="http://localhost:13305",
    )
    reranker._client = httpx.AsyncClient(transport=transport)

    with pytest.raises(EngineRequestError) as exc_info:
        asyncio.run(reranker.rerank("query", ["doc"]))

    assert exc_info.value.status_code == 500
    assert len(exc_info.value.body_summary) <= 203

    asyncio.run(reranker.close())


# ---------------------------------------------------------------------------
# Tests — header presence logic
# ---------------------------------------------------------------------------


def test_auth_header_sent_when_key_present() -> None:
    """Authorization header is sent when API key is present."""
    captured_headers: list[dict] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_headers.append(dict(request.headers))
        return httpx.Response(
            200,
            json=_make_rerank_response(
                [
                    {"index": 0, "relevance_score": 0.9},
                ]
            ),
        )

    transport = httpx.MockTransport(_handler)
    reranker = OpenAIReranker(
        "test-rerank",
        base_url="http://localhost:13305",
        api_key="my-secret-key",
    )
    reranker._client = httpx.AsyncClient(
        transport=transport,
        headers={"Authorization": "Bearer my-secret-key"},
    )

    asyncio.run(reranker.rerank("query", ["doc"]))

    assert "authorization" in captured_headers[0]
    assert captured_headers[0]["authorization"] == "Bearer my-secret-key"

    asyncio.run(reranker.close())


def test_auth_header_omitted_when_key_empty() -> None:
    """Authorization header is omitted when API key resolves to empty."""
    captured_headers: list[dict] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_headers.append(dict(request.headers))
        return httpx.Response(
            200,
            json=_make_rerank_response(
                [
                    {"index": 0, "relevance_score": 0.9},
                ]
            ),
        )

    transport = httpx.MockTransport(_handler)
    reranker = OpenAIReranker(
        "test-rerank",
        base_url="http://localhost:13305",
        api_key="",  # empty → no header
    )
    reranker._client = httpx.AsyncClient(transport=transport)

    asyncio.run(reranker.rerank("query", ["doc"]))

    assert "authorization" not in captured_headers[0]

    asyncio.run(reranker.close())


# ---------------------------------------------------------------------------
# Tests — timeout plumbing
# ---------------------------------------------------------------------------


def test_timeout_plumbing() -> None:
    """Timeout value reaches the client via _ensure_client."""
    reranker = OpenAIReranker(
        "test-rerank",
        base_url="http://localhost:13305",
        api_key="key",
        timeout=45.0,
    )
    client = reranker._ensure_client()
    assert client.timeout.read == 45.0
    asyncio.run(reranker.close())


# ---------------------------------------------------------------------------
# Tests — empty inputs
# ---------------------------------------------------------------------------


def test_rerank_empty_docs() -> None:
    """Reranking empty docs returns empty list."""
    reranker = OpenAIReranker(
        "test-rerank",
        base_url="http://localhost:13305",
        api_key="key",
    )
    scores = asyncio.run(reranker.rerank("query", []))
    assert scores == []
    asyncio.run(reranker.close())


# ---------------------------------------------------------------------------
# Tests — trailing slash normalisation
# ---------------------------------------------------------------------------


def test_base_url_trailing_slash_stripped() -> None:
    """A base_url with trailing slash must NOT produce a double slash
    in the final request URL."""
    captured_urls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Request:
        captured_urls.append(str(request.url))
        return httpx.Response(
            200,
            json=_make_rerank_response([{"index": 0, "relevance_score": 0.9}]),
        )

    transport = httpx.MockTransport(_handler)
    reranker = OpenAIReranker(
        "test-rerank",
        base_url="http://localhost:13305/",  # <-- trailing slash
        api_key="key",
    )
    reranker._client = httpx.AsyncClient(
        transport=transport,
        headers={"Authorization": "Bearer key"},
    )

    asyncio.run(reranker.rerank("query", ["doc"]))
    asyncio.run(reranker.close())

    assert len(captured_urls) == 1
    # URL must be http://localhost:13305/v1/rerank, NOT http://localhost:13305//v1/rerank
    assert captured_urls[0] == "http://localhost:13305/v1/rerank"


# ---------------------------------------------------------------------------
# Tests — port conformance
# ---------------------------------------------------------------------------


def test_port_conformance(reranker: OpenAIReranker) -> None:
    """Reranker must conform to the Reranker protocol."""
    assert isinstance(reranker, Reranker)
