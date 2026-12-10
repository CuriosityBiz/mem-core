"""Safe missing-memory errors at the project-bound memory interface."""


class MemoryNotFoundError(LookupError):
    """A client-safe error shared by missing and out-of-project memories."""
