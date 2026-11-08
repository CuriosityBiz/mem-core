"""Tests for eval.embeddings — embedding providers.

Verifies:
- FakeEmbedder determinism across runs (same text → same vector)
- FakeEmbedder produces unit-length vectors
- FakeEmbedder model_id / dim correctness
- FakeEmbedder embeds batches correctly
- Different texts produce different vectors
- SentenceTransformersProvider is importable and constructable (no model download)
- EmbeddingProvider protocol shape
"""

from __future__ import annotations

import math

from eval._store.types import EMBEDDING_DIM
from eval.embeddings import (
    EmbeddingProvider,
    FakeEmbedder,
    SentenceTransformersProvider,
)

# ---------------------------------------------------------------------------
# FakeEmbedder: determinism
# ---------------------------------------------------------------------------


class TestFakeEmbedderDeterminism:
    """FakeEmbedder produces identical vectors for the same input across calls."""

    def test_same_text_same_vector(self) -> None:
        """Embedding of the same text is identical across calls."""
        provider = FakeEmbedder()
        v1 = provider.embed(["hello"])[0]
        v2 = provider.embed(["hello"])[0]
        assert v1 == v2

    def test_same_text_same_vector_new_instance(self) -> None:
        """New FakeEmbedder instances produce the same vectors for the same text.

        This is the core determinism gate: no internal mutable state that
        drifts between instances.
        """
        v1 = FakeEmbedder().embed(["constant"])[0]
        v2 = FakeEmbedder().embed(["constant"])[0]
        assert v1 == v2

    def test_batch_consistency(self) -> None:
        """Batch embedding produces per-text vectors identical to single calls."""
        provider = FakeEmbedder()
        texts = ["alpha", "beta", "gamma"]
        batch = provider.embed(texts)
        singles = [provider.embed([t])[0] for t in texts]
        assert len(batch) == 3
        for b, s in zip(batch, singles):
            assert b == s


# ---------------------------------------------------------------------------
# FakeEmbedder: vector properties
# ---------------------------------------------------------------------------


class TestFakeEmbedderVectorProps:
    """FakeEmbedder outputs have correct shape and magnitude."""

    def test_output_dim_default(self) -> None:
        """Default dimension matches EMBEDDING_DIM."""
        provider = FakeEmbedder()
        assert provider.dim() == EMBEDDING_DIM
        vec = provider.embed(["test"])[0]
        assert len(vec) == EMBEDDING_DIM

    def test_output_dim_custom(self) -> None:
        """Custom dimension is respected."""
        provider = FakeEmbedder(dim=128)
        assert provider.dim() == 128
        vec = provider.embed(["test"])[0]
        assert len(vec) == 128

    def test_unit_length(self) -> None:
        """Output vectors are L2-normalized (norm ≈ 1.0)."""
        provider = FakeEmbedder(dim=384)
        for seed in range(20):
            vec = provider.embed([f"text-{seed}"])[0]
            norm = math.sqrt(sum(v * v for v in vec))
            assert abs(norm - 1.0) < 1e-6, f"norm {norm} for seed {seed}"

    def test_different_texts_different_vectors(self) -> None:
        """Distinct texts produce distinct vectors (no collisions in small set)."""
        provider = FakeEmbedder()
        texts = ["cat", "dog", "bird", "fish", "horse"]
        vectors = provider.embed(texts)
        # Pairwise check — with 5 vectors this is O(n²) = 10 comparisons
        for i in range(len(vectors)):
            for j in range(i + 1, len(vectors)):
                assert vectors[i] != vectors[j], (
                    f"collision between {texts[i]!r} and {texts[j]!r}"
                )


# ---------------------------------------------------------------------------
# FakeEmbedder: protocol conformance
# ---------------------------------------------------------------------------


class TestFakeEmbedderProtocol:
    """FakeEmbedder satisfies the EmbeddingProvider protocol."""

    def test_is_embedding_provider(self) -> None:
        """FakeEmbedder is an instance of EmbeddingProvider."""
        assert isinstance(FakeEmbedder(), EmbeddingProvider)

    def test_model_id(self) -> None:
        """model_id returns 'fake'."""
        assert FakeEmbedder().model_id() == "fake"

    def test_embed_returns_list_of_lists(self) -> None:
        """embed returns list[list[float]]."""
        result = FakeEmbedder().embed(["a", "b"])
        assert isinstance(result, list)
        assert len(result) == 2
        for vec in result:
            assert isinstance(vec, list)
            assert all(isinstance(v, float) for v in vec)


# ---------------------------------------------------------------------------
# SentenceTransformersProvider: import and construction (no model download)
# ---------------------------------------------------------------------------


class TestSentenceTransformersProviderConstruction:
    """SentenceTransformersProvider can be constructed without downloading models.

    The PyTorch model is loaded lazily — constructor only stores parameters.
    """

    def test_is_embedding_provider(self) -> None:
        """SentenceTransformersProvider satisfies the protocol (duck-typing check)."""
        p = SentenceTransformersProvider()
        assert hasattr(p, "embed") and callable(p.embed)
        assert hasattr(p, "model_id") and callable(p.model_id)
        assert hasattr(p, "dim") and callable(p.dim)

    def test_model_id_default(self) -> None:
        """Default model id is MiniLM."""
        p = SentenceTransformersProvider()
        assert "MiniLM" in p.model_id()

    def test_dim_default(self) -> None:
        """Default dim is EMBEDDING_DIM."""
        p = SentenceTransformersProvider()
        assert p.dim() == EMBEDDING_DIM

    def test_custom_model_name(self) -> None:
        """Custom model name is stored."""
        p = SentenceTransformersProvider(model_name="custom/model")
        assert p.model_id() == "custom/model"

    def test_custom_dim(self) -> None:
        """Custom dim is stored."""
        p = SentenceTransformersProvider(dim=768)
        assert p.dim() == 768

    def test_no_engine_after_construct(self) -> None:
        """No sentence-transformers engine is created at construction time."""
        p = SentenceTransformersProvider()
        assert p._engine is None  # internal check — engine not loaded yet

    def test_import_available(self) -> None:
        """sentence_transformers module is importable (PyTorch backend present)."""
        import sentence_transformers  # noqa: F401 — just verify import works

        # Class is accessible
        from sentence_transformers import SentenceTransformer  # noqa: F401
