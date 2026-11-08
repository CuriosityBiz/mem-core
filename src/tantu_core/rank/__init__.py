"""Reranker adapters for tantu_core.

Adapters implementing the :class:`tantu_core.ports.Reranker` port land
here.  Placeholder — 1.19.2 adds
:mod:`~tantu_core.rank.openai_reranker.py`.

.. note::

   The Sentence-Transformers cross-encoder reranker lives in
   ``eval/layer3.py`` for now; it will be promoted to
   :mod:`tantu_core.rank` once the Reranker port is fully ratified.

Factory
-------
Use :func:`build_reranker` to construct rerankers.
"""

from tantu_core.rank.factory import build_reranker

__all__ = ["build_reranker"]
