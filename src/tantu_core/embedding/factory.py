"""Factory for constructing :class:`~tantu_core.ports.EmbeddingProvider` instances.

Reads ``preset.engine`` (``"sentence_transformers"`` or ``"openai"``)
and returns a concrete provider instance — **no entrypoint constructs a
provider directly**.

``FakeEmbedder`` is **not** registered in the engine-key dispatch:
it is test-only and has an incompatible constructor (``dim`` instead of
``preset``).  Callers that need the fake keep a direct import.

Engine-key dispatch
-------------------
``preset.engine`` values and their providers:

* ``"sentence_transformers"`` → :class:`SentenceTransformersProvider`
* ``"openai"``              → :class:`OpenAIEmbeddingProvider`

An unknown engine key raises :class:`UnknownEngineError`.

Usage
-----

.. code-block:: python

    from tantu_core.config import get_settings
    from tantu_core.embedding.factory import build_embedding_provider

    settings = get_settings()
    provider = build_embedding_provider(settings.active)

No optional dependencies are imported at module level — engine imports
are lazy inside each branch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from tantu_core.config import EmbeddingPreset

if TYPE_CHECKING:
    from tantu_core.embedding.openai_provider import OpenAIEmbeddingProvider
    from tantu_core.embedding.sentence_transformers_provider import (
        SentenceTransformersProvider,
    )


class UnknownEngineError(ValueError):
    """Unknown engine key in embedding preset.

    Attributes:
        engine: The unrecognised engine value from ``preset.engine``.
    """

    def __init__(self, engine: str) -> None:
        self.engine = engine
        super().__init__(
            f"Unknown embedding engine: '{engine}'. "
            f"Supported engines: sentence_transformers, openai."
        )


def build_embedding_provider(
    preset: EmbeddingPreset,
) -> SentenceTransformersProvider | OpenAIEmbeddingProvider:
    """Build an :class:`EmbeddingProvider` from a preset.

    Dispatches on ``preset.engine`` to the correct constructor.

    Args:
        preset: An :class:`EmbeddingPreset` with ``engine`` set to one of
            the supported keys.

    Returns:
        A concrete :class:`EmbeddingProvider` instance
        (:class:`~tantu_core.embedding.sentence_transformers_provider.SentenceTransformersProvider`
        or
        :class:`~tantu_core.embedding.openai_provider.OpenAIEmbeddingProvider`).

    Raises:
        UnknownEngineError: If ``preset.engine`` is not recognised.
    """
    engine = preset.engine

    if engine == "sentence_transformers":
        from tantu_core.embedding.sentence_transformers_provider import (
            SentenceTransformersProvider,
        )

        return SentenceTransformersProvider(preset=preset)

    if engine == "openai":
        from tantu_core.embedding.openai_provider import OpenAIEmbeddingProvider

        return OpenAIEmbeddingProvider(preset=preset)

    raise UnknownEngineError(engine)
