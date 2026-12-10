"""Safe authorization errors at the project-bound memory interface."""


class MemoryPermissionError(PermissionError):
    """A fixed, client-safe explanation of a denied memory operation."""
