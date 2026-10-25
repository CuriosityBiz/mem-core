"""Tests for :mod:`tantu_core.embedding.sentence_transformers_provider`.

Verifies:

1. **Lazy load** — constructible without torch/sentence_transformers.
2. **Engine None** — engine stays ``None`` until first ``embed()``.
3. **Stub inject** — injected mock engine proves batching, prefix
   application, dim mismatch, and ``.tolist()`` conversion.
4. **Port conformance** — ``isinstance(provider, EmbeddingProvider)``.

Deterministic fixtures only (stub engine, never real model).
"""

from __future__ import annotations

import asyncio
import hashlib
import random
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest

from tantu_core.config import EmbeddingPreset, get_settings, reload_settings
from tantu_core.embedding.sentence_transformers_provider import (
    SentenceTransformersProvider,
    STEngine,
)
from tantu_core.ports import EmbeddingProvider

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any

    from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


class _StubSTEngine:
    """Deterministic stub engine for tests — no torch required.

    Produces a float vector per input text based on the first 8 bytes of
    its MD5 hash, so identical texts → identical vectors.

    Attributes:
        dim: Output vector dimension per text.
        batch_dim: Expected dimensionality of the returned array
            (must match *dim*).
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.batch_dim = dim

    def encode(
        self,
        sentences: Sequence[str],
        *,
        convert_to_numpy: bool = True,
    ) -> NDArray[Any] | list[list[float]]:
        """Return an ``N x dim`` array of deterministic floats.

        Each row is a deterministic vector derived from the text's
        MD5 hash (first 8 bytes as uint64 seed → gauss values).

        Args:
            sentences: Input texts (batch).
            convert_to_numpy: If ``True``, returns a numpy array;
                otherwise returns a list of lists.

        Returns:
            Array of shape ``(len(sentences), dim)``.
        """
        import numpy as np

        results: list[list[float]] = []
        for text in sentences:
            seed_bytes = hashlib.md5(text.encode("utf-8")).digest()[:8]
            seed = int.from_bytes(seed_bytes, byteorder="big")
            rng = random.Random(seed)
            vec = [rng.gauss(0, 1) for _ in range(self.dim)]
            results.append(vec)
        arr: NDArray[Any] = np.array(results, dtype=np.float64)
        if not convert_to_numpy:
            return cast(list[list[float]], arr.tolist())
        return arr


def _fake_embedding(text: str, dim: int) -> list[float]:
    """Deterministic embedding derived from text hash."""
    seed_bytes = hashlib.md5(text.encode("utf-8")).digest()[:8]
    seed = int.from_bytes(seed_bytes, byteorder="big")
    rng = random.Random(seed)
    return [rng.gauss(0, 1) for _ in range(dim)]


class _CountingStubEngine(_StubSTEngine):
    """Stub engine that counts encode calls and records per-batch sizes."""

    def __init__(self, dim: int = 384) -> None:
        super().__init__(dim)
        self.recorded_sizes: list[int] = []
        self.encode_call_count: int = 0

    def encode(
        self,
        sentences: Sequence[str],
        *,
        convert_to_numpy: bool = True,
    ) -> NDArray[Any] | list[list[float]]:
        self.recorded_sizes.append(len(sentences))
        self.encode_call_count += 1
        return super().encode(sentences, convert_to_numpy=convert_to_numpy)


@pytest.fixture
def st_provider(monkeypatch: pytest.MonkeyPatch) -> SentenceTransformersProvider:
    """Fixture: fresh provider with stub engine injected.

    Monkeypatches :meth:`SentenceTransformersProvider._ensure_engine`
    to return a deterministic stub engine, proving the batching loop,
    prefix application, and ``.tolist()`` conversion without torch.

    Args:
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        A :class:`SentenceTransformersProvider` with a stub engine.
    """
    reload_settings()
    provider = SentenceTransformersProvider()
    monkeypatch.setattr(
        provider,
        "_ensure_engine",
        lambda: _StubSTEngine(provider._dim),
    )
    return provider


# ---------------------------------------------------------------------------
# Tests — lazy load
# ---------------------------------------------------------------------------


def test_lazy_no_torch() -> None:
    """Constructing the provider must NOT import torch or sentence_transformers.

    Uses a subprocess to guarantee a clean interpreter — no previous test
    can pollute ``sys.modules``.  The subprocess imports the provider module
    and exits 0 only when neither ``torch`` nor ``sentence_transformers``
    appear in its ``sys.modules``.
    """
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import tantu_core.embedding.sentence_transformers_provider; "
                "sys.exit(0 "
                "if 'torch' not in sys.modules "
                "and 'sentence_transformers' not in sys.modules "
                "else 1)"
            ),
        ],
        cwd=Path(__file__).resolve().parents[3],
        timeout=40,
    )
    assert result.returncode == 0, (
        "torch or sentence_transformers was imported during provider module load"
    )


def test_engine_none_on_construction() -> None:
    """Engine must be None immediately after construction."""
    reload_settings()
    provider = SentenceTransformersProvider()
    assert provider._engine is None, "engine should be None after construction"


# ---------------------------------------------------------------------------
# Tests — embed via stub engine
# ---------------------------------------------------------------------------


def test_embed_returns_vectors(st_provider: SentenceTransformersProvider) -> None:
    """Basic embed returns correct number of vectors with correct dimension."""
    settings = get_settings()
    texts = ["hello", "world"]
    vectors = asyncio.run(st_provider.embed(texts))
    assert len(vectors) == 2, f"expected 2 vectors, got {len(vectors)}"
    assert len(vectors[0]) == settings.active.dim
    assert len(vectors[1]) == settings.active.dim
    # Each vector is deterministic (same text → same vector)
    assert vectors[0] == _fake_embedding("hello", settings.active.dim)


def test_embed_empty(st_provider: SentenceTransformersProvider) -> None:
    """Embedding an empty list returns an empty list."""
    vectors = asyncio.run(st_provider.embed([]))
    assert vectors == []


def test_embed_deterministic(st_provider: SentenceTransformersProvider) -> None:
    """Same text always produces the same vector."""
    texts = ["tantu memory system"]
    v1 = asyncio.run(st_provider.embed(texts))
    v2 = asyncio.run(st_provider.embed(texts))
    assert v1 == v2, "same text must produce identical vectors"


def test_embed_batching(
    st_provider: SentenceTransformersProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Embedding more than one batch processes all texts correctly.

    Verifies that the batching loop actually calls ``encode`` multiple
    times (not once on the full list) by instrumenting a counting stub.
    Also parametrically checks that for various batch sizes the number
    of calls and per-batch sizes match the expected arithmetic.
    """
    settings = get_settings()
    total = 70

    @pytest.mark.parametrize(
        "batch_size,expected_calls",
        [
            pytest.param(32, 3, id="batch_32"),  # 70 / 32 → [32, 32, 6]
            pytest.param(8, 9, id="batch_8"),  # 70 / 8  → [8, 8, 8, 8, 8, 8, 8, 8, 6]
            pytest.param(25, 3, id="batch_25"),  # 70 / 25 → [25, 25, 20]
        ],
    )
    def _check(batch_size: int, expected_calls: int) -> None:
        engine = _CountingStubEngine(settings.active.dim)
        st_provider._batch_size = batch_size
        monkeypatch.setattr(
            st_provider,
            "_ensure_engine",
            lambda: engine,
        )

        texts = [f"text-{i}" for i in range(total)]
        vectors = asyncio.run(st_provider.embed(texts))

        assert len(vectors) == total, f"expected {total} vectors, got {len(vectors)}"
        for i, v in enumerate(vectors):
            assert len(v) == settings.active.dim, f"vector {i} has wrong dim"

        # Must have called encode exactly the expected number of times
        assert engine.encode_call_count == expected_calls, (
            f"expected {expected_calls} encode calls (batch_size={batch_size}), "
            f"got {engine.encode_call_count}"
        )

        # Every recorded chunk must be ≤ batch_size
        for i, sz in enumerate(engine.recorded_sizes):
            assert sz <= batch_size, (
                f"batch {i} size {sz} exceeds batch_size {batch_size}"
            )

        # Last batch should contain the remainder
        remainder = total % batch_size or batch_size
        assert engine.recorded_sizes[-1] == remainder, (
            f"last batch expected {remainder}, got {engine.recorded_sizes[-1]}"
        )

    _check(32, 3)
    _check(8, 9)
    _check(25, 3)


def test_embed_query_no_prefix(st_provider: SentenceTransformersProvider) -> None:
    """When query_prefix is empty, embed_query delegates to embed directly."""
    # Use a minilm preset (empty prefix)
    minilm_preset = EmbeddingPreset(
        model_id="sentence-transformers/all-MiniLM-L6-v2",
        dim=384,
        window_tokens=256,
        query_prefix="",
    )
    reload_settings()
    provider = SentenceTransformersProvider(preset=minilm_preset)
    provider._engine = cast(STEngine, _StubSTEngine(384))

    texts = ["what is tantu"]
    query_v = asyncio.run(provider.embed_query(texts))
    direct_v = asyncio.run(provider.embed(texts))
    assert query_v == direct_v, "without prefix, embed_query must equal embed"


def test_embed_query_with_prefix(st_provider: SentenceTransformersProvider) -> None:
    """When query_prefix is set, it is prepended to query texts."""
    settings = get_settings()
    prefix = settings.active.query_prefix
    assert prefix, "active preset must have non-empty query_prefix"
    texts = ["tantu memory"]
    query_v = asyncio.run(st_provider.embed_query(texts))
    # The prefix is prepended, so the vector should match _fake_embedding
    # on the prefixed text
    expected = _fake_embedding(f"{prefix}{texts[0]}", settings.active.dim)
    assert query_v[0] == expected, "query vector must match prefixed text embedding"


def test_dim_mismatch(
    st_provider: SentenceTransformersProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stub engine returning wrong-dim vectors raises ValueError."""

    class _WrongDimEngine:
        """Returns 2-dimensional vectors when 1024 expected."""

        def encode(
            self,
            sentences: Sequence[str],
            *,
            convert_to_numpy: bool = True,
        ) -> NDArray[Any]:
            import numpy as np

            return np.array([[0.1, 0.2]], dtype=np.float64)

    monkeypatch.setattr(
        st_provider,
        "_ensure_engine",
        lambda: _WrongDimEngine(),
    )
    with pytest.raises(ValueError, match="model output dim 2 != expected 1024"):
        asyncio.run(st_provider.embed(["test"]))


# ---------------------------------------------------------------------------
# Tests — port conformance
# ---------------------------------------------------------------------------


def test_port_conformance(st_provider: SentenceTransformersProvider) -> None:
    """Provider must conform to the EmbeddingProvider protocol."""
    assert isinstance(st_provider, EmbeddingProvider)


def test_window_tokens(st_provider: SentenceTransformersProvider) -> None:
    """window_tokens returns the preset's window_tokens."""
    settings = get_settings()
    tokens = asyncio.run(st_provider.window_tokens())
    assert tokens == settings.active.window_tokens
