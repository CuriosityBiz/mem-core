"""Tests for :mod:`tantu_core.embedding.openai_provider`.

Verifies:

1. **Batching** — 65 texts → 3 POST requests (32/32/1); wire body shape.
2. **Query prefix** — applied ONLY in ``embed_query``, not ``embed``.
3. **Dim/window assertions** vs preset.
4. **Error mapping** — non-200 raises ``EngineRequestError`` with status.
5. **Header presence logic** — with and without API key.
6. **Timeout plumbing** — timeout reaches the client.
7. **Port conformance** — ``isinstance(provider, EmbeddingProvider)``.

Uses ``httpx.MockTransport`` for deterministic offline testing —
no network calls.

Deterministic fixtures only.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import unittest.mock
import warnings
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from tantu_core.config import EmbeddingPreset, reload_settings
from tantu_core.embedding.openai_provider import (
    EngineRequestError,
    OpenAIEmbeddingProvider,
)
from tantu_core.ports import EmbeddingProvider

if TYPE_CHECKING:
    from collections.abc import Sequence


# ---------------------------------------------------------------------------
# Helpers — mock transport builders
# ---------------------------------------------------------------------------


def _make_embed_response(data: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a mock OpenAI /v1/embeddings response body."""
    return {
        "model": "test-model",
        "data": data,
        "usage": {
            "prompt_tokens": 0,
            "total_tokens": 0,
        },
    }


def _generate_embedding(text: str, dim: int) -> list[float]:
    """Deterministic embedding derived from text MD5 hash."""
    seed = int(hashlib.md5(text.encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)
    return [rng.gauss(0, 1) for _ in range(dim)]


def _make_mock_embed_transport(
    batch_sizes: Sequence[int],
    dim: int = 1024,
) -> httpx.MockTransport:
    """Return a transport that returns deterministic embeddings for batches.

    The returned transport handles up to ``len(batch_sizes)`` POST requests.
    Each request is expected to contain a batch of the given size, and the
    response contains that many vectors of length ``dim``.

    Args:
        batch_sizes: Expected sizes of each incoming batch.
        dim: Vector dimension per embedding.

    Returns:
        A ``httpx.MockTransport`` callable.
    """
    call_count = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        assert request.url.path == "/v1/embeddings"
        assert request.method == "POST"

        body = json.loads(request.content)
        input_list = body["input"]

        expected_size = batch_sizes[call_count]
        assert len(input_list) == expected_size, (
            f"Expected batch size {expected_size}, got {len(input_list)}"
        )

        call_count += 1

        data = []
        for i, text in enumerate(input_list):
            emb = _generate_embedding(text, dim)
            data.append({"index": i, "embedding": emb, "object": "embedding"})

        return httpx.Response(200, json=_make_embed_response(data))

    return httpx.MockTransport(_handler)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def embed_preset() -> EmbeddingPreset:
    """Embedding preset for OpenAI provider tests."""
    return EmbeddingPreset(
        model_id="test-embed-model",
        dim=1024,
        window_tokens=32768,
        query_prefix="search_query: ",
        engine="openai",
        base_url="http://localhost:13305",
        api_key_env="OPENAI_API_KEY",
        timeout=60.0,
    )


@pytest.fixture(autouse=True)
def _reload_settings() -> None:
    """Reset module-level settings cache before each test."""
    reload_settings()


# ---------------------------------------------------------------------------
# Tests — batching
# ---------------------------------------------------------------------------


def test_batching_65_texts(embed_preset: EmbeddingPreset) -> None:
    """65 texts → 3 POST requests with sizes 32/32/1."""
    batch_sizes = [32, 32, 1]
    transport = _make_mock_embed_transport(batch_sizes, dim=1024)

    provider = OpenAIEmbeddingProvider(
        preset=embed_preset,
        base_url="http://localhost:13305",
        api_key="test-key",
        batch_size=32,
    )
    provider._client = httpx.AsyncClient(
        transport=transport,
        timeout=embed_preset.timeout,
    )

    texts = [f"text-{i}" for i in range(65)]
    vectors = asyncio.run(provider.embed(texts))

    assert len(vectors) == 65
    for v in vectors:
        assert len(v) == 1024

    asyncio.run(provider.close())


def test_batch_wires_correct_body(embed_preset: EmbeddingPreset) -> None:
    """Wire body contains {model, input} with correct values."""
    recorded_bodies: list[dict] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        recorded_bodies.append(body)
        input_list = body["input"]
        data = []
        for i, text in enumerate(input_list):
            emb = _generate_embedding(text, 1024)
            data.append({"index": i, "embedding": emb, "object": "embedding"})
        return httpx.Response(200, json=_make_embed_response(data))

    transport = httpx.MockTransport(_handler)
    provider = OpenAIEmbeddingProvider(
        preset=embed_preset,
        base_url="http://localhost:13305",
        api_key="test-key",
        batch_size=3,
    )
    provider._client = httpx.AsyncClient(
        transport=transport,
        timeout=embed_preset.timeout,
    )

    texts = [f"doc-{i}" for i in range(5)]
    asyncio.run(provider.embed(texts))

    assert len(recorded_bodies) == 2  # [3, 2]
    for body in recorded_bodies:
        assert body["model"] == "test-embed-model"
        assert isinstance(body["input"], list)

    asyncio.run(provider.close())


# ---------------------------------------------------------------------------
# Tests — query prefix
# ---------------------------------------------------------------------------


def test_embed_query_prefix_applied(
    embed_preset: EmbeddingPreset,
) -> None:
    """Query prefix is prepended to query texts in embed_query."""
    prefix = embed_preset.query_prefix
    assert prefix == "search_query: "

    captured_texts: list[list[str]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured_texts.append(list(body["input"]))
        input_list = body["input"]
        data = []
        for i, text in enumerate(input_list):
            emb = _generate_embedding(text, 1024)
            data.append({"index": i, "embedding": emb, "object": "embedding"})
        return httpx.Response(200, json=_make_embed_response(data))

    transport = httpx.MockTransport(_handler)
    provider = OpenAIEmbeddingProvider(
        preset=embed_preset,
        base_url="http://localhost:13305",
        api_key="test-key",
    )
    provider._client = httpx.AsyncClient(
        transport=transport,
        timeout=embed_preset.timeout,
    )

    query_texts = ["tantu memory"]
    asyncio.run(provider.embed_query(query_texts))

    # The captured text should have the prefix
    assert captured_texts[0][0] == f"{prefix}{query_texts[0]}"

    asyncio.run(provider.close())


def test_embed_untouched_by_prefix(
    embed_preset: EmbeddingPreset,
) -> None:
    """Document embed does NOT apply query prefix."""
    captured_texts: list[list[str]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured_texts.append(list(body["input"]))
        input_list = body["input"]
        data = []
        for i, text in enumerate(input_list):
            emb = _generate_embedding(text, 1024)
            data.append({"index": i, "embedding": emb, "object": "embedding"})
        return httpx.Response(200, json=_make_embed_response(data))

    transport = httpx.MockTransport(_handler)
    provider = OpenAIEmbeddingProvider(
        preset=embed_preset,
        base_url="http://localhost:13305",
        api_key="test-key",
    )
    provider._client = httpx.AsyncClient(
        transport=transport,
        timeout=embed_preset.timeout,
    )

    doc_texts = ["tantu memory"]
    asyncio.run(provider.embed(doc_texts))

    # No prefix should be present
    assert captured_texts[0][0] == doc_texts[0]

    asyncio.run(provider.close())


# ---------------------------------------------------------------------------
# Tests — dim/window assertions
# ---------------------------------------------------------------------------


def test_dim_from_preset(embed_preset: EmbeddingPreset) -> None:
    """Provider dim matches preset dim."""
    provider = OpenAIEmbeddingProvider(preset=embed_preset)
    assert asyncio.run(provider.dim()) == 1024
    asyncio.run(provider.close())


def test_window_tokens_from_preset(
    embed_preset: EmbeddingPreset,
) -> None:
    """Provider window_tokens matches preset window_tokens."""
    provider = OpenAIEmbeddingProvider(preset=embed_preset)
    assert asyncio.run(provider.window_tokens()) == 32768
    asyncio.run(provider.close())


# ---------------------------------------------------------------------------
# Tests — error mapping
# ---------------------------------------------------------------------------


def test_non_200_raises_engine_request_error(
    embed_preset: EmbeddingPreset,
) -> None:
    """Non-200 response raises EngineRequestError with status code."""

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "invalid api key"})

    transport = httpx.MockTransport(_handler)
    provider = OpenAIEmbeddingProvider(
        preset=embed_preset,
        base_url="http://localhost:13305",
        api_key="bad-key",
    )
    provider._client = httpx.AsyncClient(
        transport=transport,
        timeout=embed_preset.timeout,
    )

    with pytest.raises(EngineRequestError) as exc_info:
        asyncio.run(provider.embed(["test"]))

    assert exc_info.value.status_code == 401
    assert "401" in str(exc_info.value)
    asyncio.run(provider.close())


def test_engine_request_error_truncates_body(
    embed_preset: EmbeddingPreset,
) -> None:
    """EngineRequestError body_summary is truncated to 200 chars."""
    long_body = "x" * 500

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, content=long_body.encode())

    transport = httpx.MockTransport(_handler)
    provider = OpenAIEmbeddingProvider(
        preset=embed_preset,
        base_url="http://localhost:13305",
    )
    provider._client = httpx.AsyncClient(
        transport=transport,
        timeout=embed_preset.timeout,
    )

    with pytest.raises(EngineRequestError) as exc_info:
        asyncio.run(provider.embed(["test"]))

    assert exc_info.value.status_code == 500
    # body_summary should be ≤ 200 chars + ellipsis
    assert len(exc_info.value.body_summary) <= 203
    asyncio.run(provider.close())


# ---------------------------------------------------------------------------
# Tests — header presence logic
# ---------------------------------------------------------------------------


def test_auth_header_sent_when_key_present(
    embed_preset: EmbeddingPreset,
) -> None:
    """Authorization header is sent when API key is present."""
    captured_headers: list[dict] = []
    captured_kwargs: list[dict] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_headers.append(dict(request.headers))
        data = [{"index": 0, "embedding": [0.1] * 1024, "object": "embedding"}]
        return httpx.Response(200, json=_make_embed_response(data))

    transport = httpx.MockTransport(_handler)

    # Capture real AsyncClient before patching
    _real_async_client = httpx.AsyncClient

    def _client_factory(**kwargs: Any) -> httpx.AsyncClient:
        captured_kwargs.append(kwargs)
        return _real_async_client(transport=transport, **kwargs)

    with unittest.mock.patch(
        "tantu_core.embedding.openai_provider.httpx.AsyncClient",
        side_effect=_client_factory,
    ):
        provider = OpenAIEmbeddingProvider(
            preset=embed_preset,
            base_url="http://localhost:13305",
            api_key="my-secret-key",
        )
        asyncio.run(provider.embed(["test"]))

    assert "authorization" in captured_headers[0]
    assert captured_headers[0]["authorization"] == "Bearer my-secret-key"
    assert "headers" in captured_kwargs[0]
    assert captured_kwargs[0]["headers"]["Authorization"] == "Bearer my-secret-key"
    asyncio.run(provider.close())


def test_auth_header_omitted_when_key_empty(
    embed_preset: EmbeddingPreset,
) -> None:
    """Authorization header is omitted when API key resolves to empty."""
    captured_headers: list[dict] = []
    captured_kwargs: list[dict] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_headers.append(dict(request.headers))
        data = [{"index": 0, "embedding": [0.1] * 1024, "object": "embedding"}]
        return httpx.Response(200, json=_make_embed_response(data))

    transport = httpx.MockTransport(_handler)
    _real_async_client = httpx.AsyncClient

    def _client_factory(**kwargs: Any) -> httpx.AsyncClient:
        captured_kwargs.append(kwargs)
        return _real_async_client(transport=transport, **kwargs)

    with unittest.mock.patch(
        "tantu_core.embedding.openai_provider.httpx.AsyncClient",
        side_effect=_client_factory,
    ):
        provider = OpenAIEmbeddingProvider(
            preset=embed_preset,
            base_url="http://localhost:13305",
            api_key="",  # empty → no header
        )
        asyncio.run(provider.embed(["test"]))

    assert "authorization" not in captured_headers[0]
    assert "headers" not in captured_kwargs[0]
    asyncio.run(provider.close())


def test_api_key_read_from_env(
    embed_preset: EmbeddingPreset,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """API key is read from preset.api_key_env when api_key is None."""
    captured_headers: list[dict] = []
    captured_kwargs: list[dict] = []
    monkeypatch.setenv("OPENAI_API_KEY", "env-key-123")

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_headers.append(dict(request.headers))
        data = [{"index": 0, "embedding": [0.1] * 1024, "object": "embedding"}]
        return httpx.Response(200, json=_make_embed_response(data))

    transport = httpx.MockTransport(_handler)
    _real_async_client = httpx.AsyncClient

    def _client_factory(**kwargs: Any) -> httpx.AsyncClient:
        captured_kwargs.append(kwargs)
        return _real_async_client(transport=transport, **kwargs)

    with unittest.mock.patch(
        "tantu_core.embedding.openai_provider.httpx.AsyncClient",
        side_effect=_client_factory,
    ):
        provider = OpenAIEmbeddingProvider(
            preset=embed_preset,
            base_url="http://localhost:13305",
            api_key=None,  # None → read from env
        )
        asyncio.run(provider.embed(["test"]))

    assert "authorization" in captured_headers[0]
    assert "env-key-123" in captured_headers[0]["authorization"]
    assert "headers" in captured_kwargs[0]
    assert captured_kwargs[0]["headers"]["Authorization"] == "Bearer env-key-123"
    asyncio.run(provider.close())


# ---------------------------------------------------------------------------
# Tests — timeout plumbing
# ---------------------------------------------------------------------------


def test_timeout_plumbing(embed_preset: EmbeddingPreset) -> None:
    """Timeout value from preset reaches the client via _ensure_client."""
    provider = OpenAIEmbeddingProvider(
        preset=embed_preset,
    )
    client = provider._ensure_client()
    assert client.timeout.read == 60.0
    asyncio.run(provider.close())


def test_override_timeout(embed_preset: EmbeddingPreset) -> None:
    """Explicit timeout overrides preset timeout."""
    provider = OpenAIEmbeddingProvider(
        preset=embed_preset,
        timeout=30.0,
    )
    client = provider._ensure_client()
    assert client.timeout.read == 30.0
    asyncio.run(provider.close())


# ---------------------------------------------------------------------------
# Tests — empty inputs
# ---------------------------------------------------------------------------


def test_embed_empty_list(embed_preset: EmbeddingPreset) -> None:
    """Embedding an empty list returns an empty list."""
    provider = OpenAIEmbeddingProvider(preset=embed_preset)
    vectors = asyncio.run(provider.embed([]))
    assert vectors == []
    asyncio.run(provider.close())


# ---------------------------------------------------------------------------
# Tests — port conformance
# ---------------------------------------------------------------------------


def test_port_conformance(embed_preset: EmbeddingPreset) -> None:
    """Provider must conform to the EmbeddingProvider protocol."""
    provider = OpenAIEmbeddingProvider(preset=embed_preset)
    assert isinstance(provider, EmbeddingProvider)
    asyncio.run(provider.close())


# ---------------------------------------------------------------------------
# Tests — GGUF warning (engine openai)
# ---------------------------------------------------------------------------


def test_openai_engine_preset_warns_on_provider_construction(
    embed_preset: EmbeddingPreset,
) -> None:
    """Constructing the provider with an engine='openai' (GGUF) preset
    must fire exactly one GGUF non-bit-identical UserWarning — the true
    "you are using GGUF" moment."""
    reload_settings()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        OpenAIEmbeddingProvider(preset=embed_preset)
    gguf_warnings = [w for w in captured if "GGUF" in str(w.message)]
    assert len(gguf_warnings) == 1
    assert issubclass(gguf_warnings[0].category, UserWarning)
    assert "bit-identical" in str(gguf_warnings[0].message)


def test_sentence_transformers_engine_preset_no_warning() -> None:
    """Constructing the provider with an engine='sentence_transformers'
    preset must NOT emit the GGUF warning."""
    reload_settings()
    st_preset = EmbeddingPreset(
        model_id="some/st-model",
        dim=384,
        window_tokens=256,
        query_prefix="",
    )
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        OpenAIEmbeddingProvider(preset=st_preset)
    assert len(captured) == 0
