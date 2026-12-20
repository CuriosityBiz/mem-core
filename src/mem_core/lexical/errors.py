"""Typed failures for the optional LanceDB lexical (native FTS) engine."""


class LexicalIndexError(RuntimeError):
    """A lexical engine could not serve a complete, consistent index."""


class LexicalBackendUnavailableError(LexicalIndexError):
    """An explicitly selected optional engine is not installed."""
