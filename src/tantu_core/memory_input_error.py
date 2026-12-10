"""Safe validation errors at the project-bound memory interface."""


class MemoryInputError(ValueError):
    """A fixed, client-safe explanation of invalid memory operation input."""
