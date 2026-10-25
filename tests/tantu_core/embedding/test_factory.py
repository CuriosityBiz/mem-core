"""Tests for :mod:`tantu_core.embedding.factory` and :mod:`tantu_core.rank.factory`.

Verifies:

1. **Sentence-transformers factory** — construct via factory with mxbai preset
   → :class:`SentenceTransformersProvider`, same preset, port conformance.
2. **OpenAI factory** — factory with lemonade-embed preset →
   :class:`OpenAIEmbeddingProvider`, verified via httpx.MockTransport.
3. **Invalid engine** — unknown engine raises :class:`UnknownEngineError`.
4. **Preset identity** — factory preserves preset object identity.
5. **Import smoke** — both factory modules importable without engine imports.
6. **CLI wiring** — ``_build_provider("config")`` → factory dispatch,
   ``_build_provider("fake")`` → FakeEmbedder unchanged.
7. **Reranker factory** — thin, builds OpenAIReranker with correct args.

Deterministic fixtures only (httpx.MockTransport, stub engines).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from tantu_core.config import EmbeddingPreset, get_settings, reload_settings
from tantu_core.embedding.factory import (
    UnknownEngineError,
    build_embedding_provider,
)
from tantu_core.ports import EmbeddingProvider
from tantu_core.rank.factory import (
    UnknownRerankerEngineError,
    build_reranker,
)

if TYPE_CHECKING:
    pass


# ---------------------------------------------------------------------------
# Fixtures — presets
# ---------------------------------------------------------------------------


@pytest.fixture
def mxbai_preset() -> EmbeddingPreset:
    """mxbai preset (sentence-transformers engine)."""
    return EmbeddingPreset(
        model_id="mixedbread-ai/mxbai-embed-large-v1",
        dim=1024,
        window_tokens=512,
        query_prefix="Represent this sentence for searching relevant passages: ",
        engine="sentence_transformers",
    )


@pytest.fixture
def lemonade_preset() -> EmbeddingPreset:
    """lemonade-embed preset (openai engine)."""
    return EmbeddingPreset(
        model_id="Qwen3-Embedding-0.6B-GGUF",
        dim=1024,
        window_tokens=32768,
        query_prefix="",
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
# Helpers — mock transport builders (same shape as test_openai_provider)
# ---------------------------------------------------------------------------


def _generate_embedding(text: str, dim: int) -> list[float]:
    """Deterministic embedding derived from text MD5 hash."""
    seed = int(hashlib.md5(text.encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)
    return [rng.gauss(0, 1) for _ in range(dim)]


def _make_mock_embed_transport(
    dim: int = 1024,
) -> httpx.MockTransport:
    """Return a transport that returns deterministic embeddings."""

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/embeddings"
        body = json.loads(request.content)
        input_list = body["input"]
        data = []
        for i, text in enumerate(input_list):
            emb = _generate_embedding(text, dim)
            data.append({"index": i, "embedding": emb, "object": "embedding"})
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "data": data,
                "usage": {"prompt_tokens": 0, "total_tokens": 0},
            },
        )

    return httpx.MockTransport(_handler)


# ---------------------------------------------------------------------------
# Tests — sentence-transformers factory
# ---------------------------------------------------------------------------


def test_factory_sentence_transformers(mxbai_preset: EmbeddingPreset) -> None:
    """Factory with mxbai preset → SentenceTransformersProvider."""
    from tantu_core.embedding.sentence_transformers_provider import (
        SentenceTransformersProvider,
    )

    provider = build_embedding_provider(mxbai_preset)
    assert isinstance(provider, SentenceTransformersProvider)
    assert provider._preset is mxbai_preset
    assert isinstance(provider, EmbeddingProvider)


# ---------------------------------------------------------------------------
# Tests — OpenAI factory
# ---------------------------------------------------------------------------


def test_factory_openai(lemonade_preset: EmbeddingPreset) -> None:
    """Factory with lemonade-embed preset → OpenAIEmbeddingProvider."""
    from tantu_core.embedding.openai_provider import OpenAIEmbeddingProvider

    provider = build_embedding_provider(lemonade_preset)
    assert isinstance(provider, OpenAIEmbeddingProvider)
    assert provider._preset is lemonade_preset
    assert isinstance(provider, EmbeddingProvider)
    asyncio.run(provider.close())


def test_factory_openai_offline(
    lemonade_preset: EmbeddingPreset,
) -> None:
    """OpenAI provider constructs with correct base_url/api_key_env via factory.

    Verifies that base_url flows through and that the provider builds
    without network.  No env key set → no Authorization header.
    """
    import unittest.mock

    from tantu_core.embedding.openai_provider import OpenAIEmbeddingProvider

    captured_kwargs: list[dict[str, Any]] = []
    _real_async_client = httpx.AsyncClient

    def _client_factory(**kwargs: Any) -> httpx.AsyncClient:
        captured_kwargs.append(kwargs)
        return _real_async_client(transport=_make_mock_embed_transport(), **kwargs)

    with unittest.mock.patch(
        "tantu_core.embedding.openai_provider.httpx.AsyncClient",
        side_effect=_client_factory,
    ):
        provider = build_embedding_provider(lemonade_preset)
        assert isinstance(provider, OpenAIEmbeddingProvider)
        asyncio.run(provider.embed(["test"]))

    # base_url flows through from preset
    assert captured_kwargs[0]["base_url"] == "http://localhost:13305"
    # No env key set → no Authorization header
    assert "headers" not in captured_kwargs[0]
    asyncio.run(provider.close())


# ---------------------------------------------------------------------------
# Tests — invalid engine
# ---------------------------------------------------------------------------


def test_factory_invalid_engine() -> None:
    """Unknown engine key raises UnknownEngineError."""
    preset = EmbeddingPreset(
        model_id="test-model",
        dim=384,
        window_tokens=512,
        query_prefix="",
        engine="foobar",
    )
    with pytest.raises(UnknownEngineError) as exc_info:
        build_embedding_provider(preset)

    assert exc_info.value.engine == "foobar"
    assert "foobar" in str(exc_info.value)
    assert "sentence_transformers" in str(exc_info.value)
    assert "openai" in str(exc_info.value)


# ---------------------------------------------------------------------------
# Tests — preset identity
# ---------------------------------------------------------------------------


def test_factory_preserves_preset(mxbai_preset: EmbeddingPreset) -> None:
    """Factory preserves the exact preset object (not a copy)."""
    provider = build_embedding_provider(mxbai_preset)
    assert provider._preset is mxbai_preset


# ---------------------------------------------------------------------------
# Tests — import smoke
# ---------------------------------------------------------------------------


def test_import_smoke_embedding_factory() -> None:
    """Importing embedding factory does NOT import engine modules."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import tantu_core.embedding.factory; "
                "sys.exit(0 "
                "if 'tantu_core.embedding.sentence_transformers_provider' "
                "not in sys.modules "
                "and 'tantu_core.embedding.openai_provider' not in sys.modules "
                "else 1)"
            ),
        ],
        cwd=Path(__file__).resolve().parents[3],
        timeout=20,
    )
    assert result.returncode == 0


def test_import_smoke_rank_factory() -> None:
    """Importing rank factory does NOT import engine modules."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import tantu_core.rank.factory; "
                "sys.exit(0 "
                "if 'tantu_core.rank.openai_reranker' not in sys.modules "
                "else 1)"
            ),
        ],
        cwd=Path(__file__).resolve().parents[3],
        timeout=20,
    )
    assert result.returncode == 0


# ---------------------------------------------------------------------------
# Tests — CLI wiring
# ---------------------------------------------------------------------------


def test_cli_wiring_config() -> None:
    """_build_provider('config') → factory dispatch on active preset."""
    from tantu_cli.cli import _build_provider

    provider = _build_provider("config")
    assert isinstance(provider, EmbeddingProvider)
    # Default active preset is mxbai → sentence_transformers
    from tantu_core.embedding.sentence_transformers_provider import (
        SentenceTransformersProvider,
    )

    assert isinstance(provider, SentenceTransformersProvider)


def test_cli_wiring_fake() -> None:
    """_build_provider('fake') → FakeEmbedder unchanged."""
    from tantu_cli.cli import _build_provider
    from tantu_core.embedding.fake_provider import FakeEmbedder

    provider = _build_provider("fake")
    assert isinstance(provider, FakeEmbedder)


# ---------------------------------------------------------------------------
# Tests — reranker factory
# ---------------------------------------------------------------------------


def test_reranker_factory_openai() -> None:
    """build_reranker with engine='openai' → OpenAIReranker."""
    from tantu_core.rank.openai_reranker import OpenAIReranker

    reranker = build_reranker(
        "rerank-model",
        engine="openai",
        base_url="http://localhost:13305",
        timeout=30.0,
    )
    assert isinstance(reranker, OpenAIReranker)
    assert reranker._model_id == "rerank-model"
    assert reranker._base_url == "http://localhost:13305"
    assert reranker._timeout == 30.0


def test_reranker_factory_unknown_engine() -> None:
    """Unknown reranker engine raises UnknownRerankerEngineError."""
    with pytest.raises(UnknownRerankerEngineError) as exc_info:
        build_reranker("test-model", engine="foobar")

    assert exc_info.value.engine == "foobar"


# ---------------------------------------------------------------------------
# Tests — all presets construct
# ---------------------------------------------------------------------------


def test_all_presets_construct() -> None:
    """All named presets in settings.yaml construct via factory."""
    settings = get_settings()
    for name, preset in settings.presets.items():
        if preset.engine == "sentence_transformers":
            from tantu_core.embedding.sentence_transformers_provider import (
                SentenceTransformersProvider,
            )

            provider = build_embedding_provider(preset)
            assert isinstance(provider, SentenceTransformersProvider), (
                f"preset {name} should give ST provider"
            )
        elif preset.engine == "openai":
            from tantu_core.embedding.openai_provider import OpenAIEmbeddingProvider

            provider = build_embedding_provider(preset)
            assert isinstance(provider, OpenAIEmbeddingProvider), (
                f"preset {name} should give OpenAI provider"
            )
