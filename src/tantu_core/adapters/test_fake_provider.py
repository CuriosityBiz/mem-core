"""Tests for :mod:`tantu_core.adapters.fake_provider`.

Verifies:

1. **Port conformance** — ``isinstance(provider, EmbeddingProvider)``.
2. **Determinism** — identical texts produce identical vectors across
   *two independent instances* (proves no shared state).
3. **Batch = single** — batch embed matches individual embed for
   each text.
4. **Unit length** — output vectors have L2 norm ≈ 1.0.
5. **Different texts, different vectors** — no hash collisions in
   test set.
6. **model_id** — returns ``"fake"``.

Uses the exact same determinism test approach as eval/embeddings.py.
"""

from __future__ import annotations

import asyncio
import math

from tantu_core.adapters.fake_provider import FakeEmbedder
from tantu_core.ports import EmbeddingProvider

# ---------------------------------------------------------------------------
# Tests — port conformance
# ---------------------------------------------------------------------------


def test_port_conformance() -> None:
    """FakeEmbedder must conform to the EmbeddingProvider protocol."""
    provider = FakeEmbedder()
    assert isinstance(provider, EmbeddingProvider)


# ---------------------------------------------------------------------------
# Tests — determinism (across instances)
# ---------------------------------------------------------------------------


def test_deterministic_across_instances() -> None:
    """Two independent instances must produce identical vectors for same text."""
    dim = 768
    text = "tantu memory system"
    provider_a = FakeEmbedder(dim=dim)
    provider_b = FakeEmbedder(dim=dim)
    va = asyncio.run(provider_a.embed([text]))
    vb = asyncio.run(provider_b.embed([text]))
    assert va == vb, (
        "identical text across two instances must produce identical vectors"
    )


# ---------------------------------------------------------------------------
# Tests — batch vs single consistency
# ---------------------------------------------------------------------------


def test_batch_equals_single() -> None:
    """Batch embed must equal the sum of individual embeds."""
    provider = FakeEmbedder(dim=384)
    texts = ["hello", "world", "tantu"]
    batch_v = asyncio.run(provider.embed(texts))
    for i, text in enumerate(texts):
        single_v = asyncio.run(provider.embed([text]))
        assert batch_v[i] == single_v[0], (
            f"batch vector[{i}] must equal single vector for '{text}'"
        )


# ---------------------------------------------------------------------------
# Tests — unit length
# ---------------------------------------------------------------------------


def test_unit_length() -> None:
    """Output vectors must have L2 norm ≈ 1.0."""
    provider = FakeEmbedder(dim=512)
    texts = ["unit test", "another test", "one more"]
    vectors = asyncio.run(provider.embed(texts))
    for text, vec in zip(texts, vectors):
        norm = math.sqrt(sum(v * v for v in vec))
        assert abs(norm - 1.0) < 1e-6, (
            f"vector for '{text}' has norm {norm}, expected 1.0"
        )


# ---------------------------------------------------------------------------
# Tests — different texts, different vectors
# ---------------------------------------------------------------------------


def test_different_texts_different_vectors() -> None:
    """Different input texts must produce different output vectors."""
    provider = FakeEmbedder(dim=384)
    texts = {"hello", "world", "tantu", "testing", "determinism"}
    vectors = asyncio.run(provider.embed(list(texts)))
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            assert vectors[i] != vectors[j], (
                f"vector for '{texts.pop()}' should differ from vector[{j}]"
            )


# ---------------------------------------------------------------------------
# Tests — model_id and dim
# ---------------------------------------------------------------------------


def test_model_id() -> None:
    """model_id must return 'fake'."""
    provider = FakeEmbedder()
    assert asyncio.run(provider.model_id()) == "fake"


def test_dim() -> None:
    """dim must return the configured dimension."""
    provider = FakeEmbedder(dim=768)
    assert asyncio.run(provider.dim()) == 768


def test_window_tokens() -> None:
    """window_tokens must return the configured value (default 512)."""
    provider = FakeEmbedder(window_tokens=1024)
    assert asyncio.run(provider.window_tokens()) == 1024
    # Default
    provider_default = FakeEmbedder()
    assert asyncio.run(provider_default.window_tokens()) == 512
