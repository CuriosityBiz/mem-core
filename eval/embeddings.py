"""Embedding provider interface and adapters for the eval harness.

Defines ``EmbeddingProvider`` protocol (``embed``, ``model_id``, ``dim``)
with two adapters:

* ``SentenceTransformersProvider`` — wraps
  ``sentence_transformers.SentenceTransformer`` (PyTorch, lazy import).
  Real model loaded only when ``embed()`` is first called.
* ``FakeEmbedder`` — deterministic text → vector mapping for tests.
  Hashes each text to a seed, generates gauss(0,1) vector, L2-normalizes.
  Same text always produces the same vector, across runs and processes.

No tantu_core imports — standalone eval module.
"""

from __future__ import annotations

import hashlib
import math
import random
from typing import Any, Protocol, runtime_checkable

from eval._store.types import EMBEDDING_DIM

# Per-model query prefixes.  sentence-transformers does not auto-apply
# these query prefixes on plain encode() — the harness prepends them itself.
# (Historical note, 2026-10-18: fastembed 0.8.1's query_embed also applied
# no prefix despite its own metadata marking prefixes necessary — verified
# identical output for mxbai and arctic.)  Passage-side prompts
# (embeddinggemma wants a task prefix on documents too) remain unwired.
_MXBAI_QUERY_PROMPT = "Represent this sentence for searching relevant passages: "
_ARCTIC_QUERY_PROMPT = "Represent this sentence for searching relevant passages: "
_GEMMA_QUERY_PROMPT = "task: search result | query: "
_EMBED_BATCH: int = 32
"""Max texts per sentence-transformers call — padding-safe batch size
(see ``SentenceTransformersProvider.embed``)."""

_QUERY_PREFIXES: dict[str, str] = {
    "mixedbread-ai/mxbai-embed-large-v1": _MXBAI_QUERY_PROMPT,
    "snowflake/snowflake-arctic-embed-m": _ARCTIC_QUERY_PROMPT,
    "snowflake/snowflake-arctic-embed-m-long": _ARCTIC_QUERY_PROMPT,
    "google/embeddinggemma-300m": _GEMMA_QUERY_PROMPT,
}

# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Embedding model interface for the eval harness.

    One model pinned per layer run (MemDelta protocol constraint).

    Methods:
        embed: Produce dense vectors for a batch of text inputs.
        embed_query: Produce vectors for QUERIES (model query prompt
            applied where the model requires one).
        model_id: Canonical identifier of the underlying model.
        dim: Dimensionality of produced vectors.
    """

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Produce dense vectors for *texts*.

        Args:
            texts: Input texts to embed.

        Returns:
            List of vectors, same length as *texts*, each of length
            ``dim()``.  Vectors are **not** guaranteed to be normalized —
            callers that need unit vectors should call
            :func:`eval._store.types.normalize_embedding`.
        """
        ...

    def embed_query(self, texts: list[str]) -> list[list[float]]:
        """Produce vectors for *texts* as QUERIES.

        Applies the model's query prompt where the model requires one.
        The harness prepends query prefixes via :data:`_QUERY_PREFIXES`
        (see :meth:`embed_query` implementation).  Retrieval
        layers use this for the question side; corpus content uses
        :meth:`embed`.

        Args:
            texts: Query texts.

        Returns:
            List of vectors, same conventions as :meth:`embed`.
        """
        ...

    def model_id(self) -> str:
        """Return the canonical model identifier."""
        ...

    def dim(self) -> int:
        """Return the output dimension of the model."""
        ...


# ---------------------------------------------------------------------------
# FakeEmbedder (deterministic, no real model)
# ---------------------------------------------------------------------------


class FakeEmbedder:
    """Deterministic embedding provider for tests.

    Maps each input text to a seed via MD5 hash, generates a gauss(0,1)
    vector with that seed, and L2-normalizes the result.  Identical texts
    always produce identical vectors, across runs and processes.

    Does **not** load or call any real model.

    Args:
        dim: Output dimension.  Defaults to :data:`EMBEDDING_DIM` (384).
    """

    _dim: int

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self._dim = dim

    # -- EmbeddingProvider -------------------------------------------------

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Produce deterministic vectors for *texts*.

        Args:
            texts: Input texts.

        Returns:
            List of L2-normalized vectors of length ``dim()``.
        """
        return [_fake_vec(text, self._dim) for text in texts]

    def embed_query(self, texts: list[str]) -> list[list[float]]:
        """Queries embed identically to passages for the fake provider.

        No prompt is required by any test model, so queries pass
        straight through to :meth:`embed`.
        """
        return self.embed(texts)

    def model_id(self) -> str:
        """Return the fake model identifier."""
        return "fake"

    def dim(self) -> int:
        """Return the configured dimension."""
        return self._dim


def _fake_vec(text: str, dim: int) -> list[float]:
    """Generate a deterministic unit vector from *text*.

    Hashes *text* to an integer seed via MD5, feeds that seed to
    ``random.Random``, draws *dim* gauss(0,1) values, and L2-normalizes.

    Args:
        text: Input text to hash.
        dim: Desired vector length.

    Returns:
        Unit-length vector (L2 norm ≈ 1.0).
    """
    seed = int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16)
    rng = random.Random(seed)
    vec = [rng.gauss(0, 1) for _ in range(dim)]
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec]


# ---------------------------------------------------------------------------
# SentenceTransformersProvider (real PyTorch model, lazy import)
# ---------------------------------------------------------------------------


class SentenceTransformersProvider:
    """Wraps ``sentence_transformers.SentenceTransformer`` behind
    :class:`EmbeddingProvider`.

    The underlying PyTorch model is imported and loaded lazily on the first
    call to :meth:`embed`.  Constructor only validates parameters.

    Args:
        model_name: HuggingFace model id.  Defaults to
            ``sentence-transformers/all-MiniLM-L6-v2`` (384d).
        cache_folder: Optional directory for cached model files.
        dim: Expected embedding dimension.  Defaults to
            :data:`EMBEDDING_DIM` (384).

    Raises:
        ValueError: If *dim* does not match the model's output size
            (checked lazily on first ``embed()`` call).
    """

    _model_name: str
    _cache_folder: str | None
    _dim: int
    _query_prefix: str
    _engine: Any | None

    def __init__(
        self,
        *,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        cache_folder: str | None = None,
        dim: int = EMBEDDING_DIM,
        query_prefix: str | None = None,
    ) -> None:
        self._model_name = model_name
        self._cache_folder = cache_folder
        self._dim = dim
        default_prefix = _QUERY_PREFIXES.get(model_name, "")
        self._query_prefix = (
            query_prefix if query_prefix is not None else default_prefix
        )
        self._engine = None

    # -- EmbeddingProvider -------------------------------------------------

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Produce vectors via sentence-transformers.

        Lazily imports ``sentence_transformers.SentenceTransformer`` and
        downloads/loads the model on first call.  Subsequent calls reuse
        the cached engine instance.  Texts are embedded in batches of
        :data:`_EMBED_BATCH` — a full-corpus single call with a
        long-window model (embeddinggemma 2048 tokens) can produce very
        large padded tensors and was OOM-killed in prior runs; batching
        keeps the padded tensor small for every model.

        Args:
            texts: Input texts to embed.

        Returns:
            List of vectors, one per input text.

        Raises:
            RuntimeError: If sentence-transformers is not installed.
        """
        engine = self._ensure_engine()
        vectors: list[list[float]] = []
        for start in range(0, len(texts), _EMBED_BATCH):
            batch = texts[start : start + _EMBED_BATCH]
            raw = engine.encode(batch, convert_to_numpy=True).tolist()
            for v in raw:
                vectors.append(list(v))
        if vectors and len(vectors[0]) != self._dim:
            raise ValueError(
                f"model output dim {len(vectors[0])} != expected {self._dim}"
            )
        return vectors

    def model_id(self) -> str:
        """Return the pinned model identifier."""
        return self._model_name

    def embed_query(self, texts: list[str]) -> list[list[float]]:
        """Embed *texts* as queries with the model's query prompt.

        sentence-transformers does not apply our manual query prefixes
        (verified 2026-10-18: mxbai/arctic model-builtin prompts differ
        from the manual prefix strings).  The prefix from
        :data:`_QUERY_PREFIXES` — or the *query_prefix* constructor
        override — is prepended here.
        """
        if not self._query_prefix:
            return self.embed(texts)
        return self.embed([f"{self._query_prefix}{text}" for text in texts])

    def dim(self) -> int:
        """Return the configured dimension."""
        return self._dim

    # -- Internal ----------------------------------------------------------

    def _ensure_engine(self) -> Any:
        """Return the sentence-transformers engine, loading it on first call."""
        if self._engine is None:
            from sentence_transformers import SentenceTransformer  # lazy heavy import

            self._engine = SentenceTransformer(
                self._model_name,
                cache_folder=self._cache_folder,
            )
        return self._engine
