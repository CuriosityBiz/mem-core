"""Duplicate judge (Stage J) — implementations of the judge port.

The :class:`~mem_core.ports.DuplicateJudge` contract and its verdict
schema live in ``mem_core.ports`` (segment 3.17); this package holds
the implementations — the deterministic
:mod:`~mem_core.sync.judge.fake` for tests, and (segment 3.18) an
OpenAI-compatible adapter.

Nothing here is imported by a production module unless it is the
segment 3.19 wiring: the engine's ``build_judge_pass`` hook imports
:mod:`mem_core.sync.judge.verdicts` (the pass and its verdict handling,
not an adapter — the adapter the pass wraps is selected by the caller
from ``sync.judge`` config in a later segment).  The fake is
test-only: it is deliberately not registered in any factory (same rule
as :class:`~mem_core.embedding.fake_provider.FakeEmbedder`) and must
never be imported by a production module.
"""
