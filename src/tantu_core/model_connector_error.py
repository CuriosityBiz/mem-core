"""Client-safe failures from an optional external model connector."""


class ModelConnectorError(RuntimeError):
    """A connection or tool protocol failed without exposing credentials."""
