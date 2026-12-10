"""Typed failures for optional vector engines and canonical index recovery."""


class VectorIndexError(RuntimeError):
    """A vector engine could not provide a complete, consistent index."""


class VectorBackendUnavailableError(VectorIndexError):
    """An explicitly selected optional engine is not installed."""
