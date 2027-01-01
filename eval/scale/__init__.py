"""Scale-stage corpus handling for loci + mem-core.

Design: ``docs/plan/2026-12-30-loci-usefulness-eval.md`` (§9 scale stage).
``fetch`` (S1) is the first module: it pins the BEAM 100K slice and records a
per-file SHA-256 manifest so every later tier build starts from verified bytes.
"""

from __future__ import annotations
