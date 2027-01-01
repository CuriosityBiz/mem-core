"""Usefulness evaluation harness for loci + mem-core.

Design: ``docs/plan/2026-12-30-loci-usefulness-eval.md`` (addenda A1-A6).
Segments land one module at a time; ``store_sandbox`` (B1) is the first —
it owns the store isolation seam that every later run depends on.
"""

from __future__ import annotations
