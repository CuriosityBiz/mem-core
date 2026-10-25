"""Embedding providers for tantu_core.

Adapters implementing the :class:`tantu_core.ports.EmbeddingProvider`
protocol.  Add new providers here as optional extras.

Factory
-------
Use :func:`build_embedding_provider` to construct providers from
a preset — entrypoints should never instantiate providers directly.
"""

from tantu_core.embedding.factory import build_embedding_provider

__all__ = ["build_embedding_provider"]
