"""BEAM bridge: public-benchmark memory test of loci (B-BRIDGE).

A three-arm answer-level benchmark over the pinned BEAM 100K slice: the same
probing question is answered with (ON) each chat mined into a loci store
through mem-core's own save path, (FILES) the chat's raw ``chat.json`` and
``probing_questions.json`` in the run directory, and (OFF) an empty
workspace.  The instrument is separate from the pilot's usefulness harness
its own grader, its own panel and its own report, and it reuses only the
seams that must not be duplicated: the pi launcher
(:mod:`eval.usefulness.launchers.pi`), the store sandbox
(:mod:`eval.usefulness.store_sandbox`) and the paired statistics of
:mod:`eval.usefulness.report`.

Modules:

* :mod:`eval.bridge.corpus` — the 160-question panel and its gold.
* :mod:`eval.bridge.mining` — the ON arm's memories and their manifest.
* :mod:`eval.bridge.arms` — the FILES arm and the per-chat store copy.
* :mod:`eval.bridge.judge` — the blind BEAM rubric grader.
* :mod:`eval.bridge.driver` — the seeded cell schedule and the launch loop.
* :mod:`eval.bridge.report` — the three-arm table and the paired deltas.
"""
