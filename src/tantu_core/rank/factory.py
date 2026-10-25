"""Factory for constructing :class:`~tantu_core.ports.Reranker` instances.

Thin — only :class:`~tantu_core.rank.openai_reranker.OpenAIReranker`
is registered today.  Future adapters (e.g. an ST CrossEncoder
reranker) are added as new entries in the dispatch map.

No optional dependencies are imported at module level — engine imports
are lazy inside each branch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tantu_core.rank.openai_reranker import OpenAIReranker


class UnknownRerankerEngineError(ValueError):
    """Unknown engine key in reranker configuration.

    Attributes:
        engine: The unrecognised engine value.
    """

    def __init__(self, engine: str) -> None:
        self.engine = engine
        super().__init__(f"Unknown reranker engine: '{engine}'.")


def build_reranker(
    model_id: str, *, engine: str = "openai", **kwargs: Any
) -> OpenAIReranker:
    """Build a :class:`Reranker` from a model id and engine key.

    Args:
        model_id: Model identifier for the rerank endpoint.
        engine: Engine key — currently only ``"openai"`` is supported.
        **kwargs: Engine-specific keyword arguments forwarded to the
            constructor (e.g. ``base_url``, ``api_key``, ``timeout``,
            ``api_key_env``).

    Returns:
        A concrete :class:`Reranker` instance.

    Raises:
        UnknownRerankerEngineError: If *engine* is not recognised.
    """
    if engine == "openai":
        from tantu_core.rank.openai_reranker import OpenAIReranker

        return OpenAIReranker(model_id, **kwargs)

    raise UnknownRerankerEngineError(engine)
