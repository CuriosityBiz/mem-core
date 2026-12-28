"""The wiki-compiled layer (wiki plan §3): pages compiled from memory atoms.

Mirrors :mod:`mem_core.sync.judge` (design §3.1): an opt-in pass beside
the deterministic write path, never on it (invariant 1).

Modules (design §3.1, §10 segment W7):

* :mod:`mem_core.wiki.compile` — routing, fingerprint, debounce, prompt
  assembly and validation, behind a narrow compiler protocol with a
  deterministic fake for tests.  The OpenAI endpoint adapter (W8) is a
  sibling of this package; :mod:`mem_core.wiki.lint` (W9) is the
  deterministic, no-model quality pass over the stored pages.

The package deliberately imports nothing at import time beyond the
standard library plus :mod:`mem_core.storage.page_store`; the compile
pass takes its ports (atom store, embedder, compiler) injected.
"""

from __future__ import annotations
