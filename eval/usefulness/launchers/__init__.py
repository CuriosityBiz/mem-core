"""Agent launchers of the usefulness evaluation.

Each launcher turns one cell (model, task, condition) into one real
transcript and one ``run.json`` inside a per-run sandbox (plan
``docs/plan/2026-12-30-loci-usefulness-eval.md`` §4.2-§4.5, §10 row B4).
``pi`` is the primary launch path L1; the ``eval run`` driver of a later
segment calls :func:`eval.usefulness.launchers.pi.run_cell`.
"""

from __future__ import annotations
