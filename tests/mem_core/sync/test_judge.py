"""Tests for segment 3.17 — the ``DuplicateJudge`` port and its fake.

Verifies the segment's gate, clause by clause:

1. **Port is async and typed** — ``DuplicateJudge.judge_duplicates``
   is a coroutine function with fully annotated parameters
   (mypy strict covers the rest; this pins the runtime-visible half).
2. **Port conformance** — ``isinstance(FakeJudge(), DuplicateJudge)``.
3. **Fake is deterministic from its inputs** — identical inputs
   produce identical verdicts across *two independent instances*
   (no shared state, no clock, no global RNG).
4. **Verdict shape** — labels stay inside the fixed schema
   (``same``/``related``/``distinct``), confidence stays in
   ``[0.0, 1.0]``, and only candidate ids the caller passed come back.
5. **Judge absent while not configured** — no production module
   outside ``mem_core.sync.judge`` references the package beyond the
   two allowlisted wiring lines (the engine's ``build_judge_pass``
   hook and the CLI's enabled-branch adapter import; the audit-gap-1
   extension of the scan below).  The
   default-settings judge-off half is pinned in ``test_config.py``
   and the engine ``judge=None`` no-op in ``test_engine.py``; this
   file adds the source-level half.
6. **Write path makes zero LLM calls** — write-path modules import
   nothing judge-related and carry no LLM imports (extends the
   ``TestNoLLM`` source-grep pattern from ``test_storer.py``).

Uses the house test style: sync functions wrapping ``asyncio.run``.
"""

from __future__ import annotations

import asyncio
import inspect
from pathlib import Path

import mem_cli
import mem_core
from mem_core.ports import (
    DuplicateJudge,
    JudgeCandidate,
    JudgeVerdict,
)
from mem_core.sync.judge.fake import FakeJudge

# ---------------------------------------------------------------------------
# Tests — port is async and typed
# ---------------------------------------------------------------------------


def test_port_method_is_async_and_fully_typed() -> None:
    """judge_duplicates must be a coroutine function with annotations.

    ``from __future__ import annotations`` makes the annotations
    strings; the check is that every parameter and the return carry
    one (mypy strict does the full type check).
    """
    method = DuplicateJudge.judge_duplicates
    assert inspect.iscoroutinefunction(method), (
        "DuplicateJudge.judge_duplicates must be async"
    )
    sig = inspect.signature(method)
    params = list(sig.parameters.values())
    assert [p.name for p in params] == ["self", "memory_id", "content", "candidates"]
    for param in params[1:]:
        assert param.annotation is not inspect.Parameter.empty, (
            f"unannotated parameter: {param.name}"
        )
    assert sig.return_annotation is not inspect.Signature.empty


# ---------------------------------------------------------------------------
# Tests — port conformance
# ---------------------------------------------------------------------------


def test_port_conformance() -> None:
    """FakeJudge must conform to the DuplicateJudge protocol."""
    assert isinstance(FakeJudge(), DuplicateJudge)


def test_fake_does_not_satisfy_the_engine_judge_seam() -> None:
    """DuplicateJudge is NOT the engine's parameterless JudgePass seam.

    The engine seam (``judge() -> Any``, no parameters) is adapted by
    segment 3.19, never satisfied directly by this port or its fake —
    the two abstractions must not be conflated (gotcha 2).
    """
    fake = FakeJudge()
    assert not hasattr(fake, "judge"), (
        "FakeJudge must expose judge_duplicates, not the JudgePass "
        "seam's parameterless judge()"
    )


# ---------------------------------------------------------------------------
# Tests — determinism (across instances, inputs only)
# ---------------------------------------------------------------------------


def test_deterministic_across_instances() -> None:
    """Two independent instances must produce identical verdicts.

    Proves the fake reads nothing but its inputs — no shared state,
    no clock, no global RNG.
    """
    candidates = [
        JudgeCandidate("m2", "the sky is blue"),
        JudgeCandidate("m3", "water freezes at zero"),
    ]
    provider_a = FakeJudge()
    provider_b = FakeJudge()
    verdicts_a = asyncio.run(
        provider_a.judge_duplicates("m1", "the sky is blue-ish", candidates)
    )
    verdicts_b = asyncio.run(
        provider_b.judge_duplicates("m1", "the sky is blue-ish", candidates)
    )
    assert verdicts_a == verdicts_b, (
        "identical inputs across two instances must produce identical verdicts"
    )


def test_repeated_calls_are_stateless() -> None:
    """Repeated calls with identical inputs give identical verdicts.

    The fake accumulates call counters but never feeds them back into
    the verdict derivation — every call is a pure function of inputs.
    """
    candidates = [JudgeCandidate("m2", "a candidate"), JudgeCandidate("m3", "another")]
    fake = FakeJudge()
    first = asyncio.run(fake.judge_duplicates("m1", "a memory", candidates))
    second = asyncio.run(fake.judge_duplicates("m1", "a memory", candidates))
    assert first == second
    assert fake._judge_calls == 2


# ---------------------------------------------------------------------------
# Tests — verdict shape (fixed schema)
# ---------------------------------------------------------------------------


def test_verdicts_conform_to_fixed_schema() -> None:
    """Every verdict: schema label, confidence in range, known candidate."""
    candidates = [JudgeCandidate(f"c{i}", f"text number {i}") for i in range(12)]
    verdicts = asyncio.run(
        FakeJudge().judge_duplicates("m1", "the judged text", candidates)
    )
    assert len(verdicts) == len(candidates)
    known = {c.memory_id for c in candidates}
    for verdict in verdicts:
        assert isinstance(verdict, JudgeVerdict)
        assert verdict.label in ("same", "related", "distinct")
        assert 0.0 <= verdict.confidence <= 1.0
        assert verdict.candidate_id in known


def test_identical_content_verdicts_same() -> None:
    """Exact text match must derive ``same`` at confidence 1.0."""
    candidates = [JudgeCandidate("m2", "identical text")]
    verdicts = asyncio.run(
        FakeJudge().judge_duplicates("m1", "identical text", candidates)
    )
    assert verdicts[0].label == "same"
    assert verdicts[0].confidence == 1.0


def test_empty_candidates_produce_no_verdicts() -> None:
    """No candidates → no verdicts, no error."""
    verdicts = asyncio.run(FakeJudge().judge_duplicates("m1", "text", []))
    assert verdicts == []


def test_force_label_hook() -> None:
    """force_label drives a fixed label at confidence 1.0 for every candidate."""
    candidates = [JudgeCandidate("m2", "u"), JudgeCandidate("m3", "v")]
    verdicts = asyncio.run(
        FakeJudge(force_label="related").judge_duplicates("m1", "t", candidates)
    )
    assert [v.label for v in verdicts] == ["related", "related"]
    assert [v.confidence for v in verdicts] == [1.0, 1.0]


def test_call_counters() -> None:
    """Test-observable counters record calls and judged pairs."""
    fake = FakeJudge()
    asyncio.run(
        fake.judge_duplicates(
            "m1", "t", [JudgeCandidate("m2", "u"), JudgeCandidate("m3", "v")]
        )
    )
    assert fake._judge_calls == 1
    assert fake._judged_pairs == [("m1", "m2"), ("m1", "m3")]


# ---------------------------------------------------------------------------
# Tests — judge absent from every code path while not configured
# ---------------------------------------------------------------------------


def test_no_production_module_outside_the_package_imports_judge() -> None:
    """Source-level scan: no module outside ``mem_core.sync.judge`` may
    import the package while Stage J is unconfigured.

    Docstring mentions of the ``sync.judge`` *config path* are allowed
    (``config.py``'s ``JudgeConfig`` block documents it); the scan
    catches real imports and module references only.  The
    default-settings judge-off half is pinned in ``test_config.py``
    (``sync.judge.enabled is False``; since the 3.20 gate-J pin
    ``active_preset == "gemma4-31b"`` with one preset in the table —
    the judge stays opt-in) and the engine ``judge=None`` no-op in
    ``test_engine.py``; this scan is the source-level half.

    Segment 3.19 updated this test deliberately, as its docstring
    anticipated: the engine's ``build_judge_pass`` hook is a legitimate
    import outside the package (coordinator ruling) — the first
    allowlisted entry below.  The outcome audit added two further
    legitimate entries.  Gap 1 extended the scan to the CLI package:
    ``sync.judge`` config is now reachable, so the CLI's lazy
    OpenAI-adapter import (inside the enabled branch of ``sync``) is
    allowlisted; while the judge is disabled that line never executes —
    the judge stays absent from every path — and the behavioural half
    of the rule (disabled → zero construction, ``judge=None`` into the
    cycle) is pinned in ``test_cli.py``.  Gap 2 made the push engine
    the third entry: it imports
    :data:`~mem_core.sync.judge.verdicts.JUDGMENTS_ROOT` so the staging
    roots carry the judgments root without re-deriving the layout (the
    ``tombstone_path`` anti-drift precedent).  The fake and the OpenAI
    adapter stay package-internal — no line outside ``sync/judge/``
    may import them.
    """
    forbidden = (
        "from mem_core.sync.judge",
        "import mem_core.sync.judge",
        "sync.judge.fake",
        "sync.judge.openai",
    )
    # The allowlisted judge imports outside the package, matched per
    # line so nothing else in the file slips through: the 3.19
    # mechanical hook in engine.py, the push engine's JUDGMENTS_ROOT
    # import (audit gap 2), and the CLI's enabled-branch adapter
    # import (audit gap 1).
    allowed = {
        ("mem_core", "sync/engine.py"): "from mem_core.sync.judge.verdicts import",
        ("mem_core", "sync/push.py"): "from mem_core.sync.judge.verdicts import",
        ("mem_cli", "cli.py"): "from mem_core.sync.judge.openai_judge import",
    }
    roots = {
        "mem_core": Path(mem_core.__file__).parent,
        "mem_cli": Path(mem_cli.__file__).parent,
    }
    offenders = []
    for package, root in sorted(roots.items()):
        for path in sorted(root.rglob("*.py")):
            rel = path.relative_to(root)
            if package == "mem_core" and rel.parts[:2] == ("sync", "judge"):
                continue  # the package itself — 3.18/3.19 live here
            source = path.read_text(encoding="utf-8")
            for line in source.splitlines():
                if not any(pattern in line for pattern in forbidden):
                    continue
                allowlisted = allowed.get((package, rel.as_posix()), "\x00")
                if line.lstrip().startswith(allowlisted):
                    continue  # the allowlisted wiring line
                offenders.append(f"{package}/{rel}: {line.strip()}")
    assert offenders == [], f"judge imported outside the package: {offenders}"


# ---------------------------------------------------------------------------
# Tests — write path makes zero LLM calls (extends test_storer.py's TestNoLLM)
# ---------------------------------------------------------------------------

_WRITE_PATH_MODULES = (
    "mem_core.storer",
    "mem_core.exchange",
    "mem_core.chunking",
    "mem_core.taxonomy",
)
_JUDGE_SUBSTRINGS = ("sync.judge", "fakejudge", "duplicatejudge", "judge_duplicates")
_LLM_SUBSTRINGS = (
    "openai",
    "anthropic",
    "cohere",
    "llm",
    "transformers",
    "hf_hub",
    "huggingface",
)
# Known-benign docstring mentions, mirroring test_storer.py's exception:
# taxonomy.py:117 documents "No LLM by default."
_ALLOWED = ("no llm by default",)


def test_write_path_modules_carry_no_judge_or_llm_references() -> None:
    """Write-path sources must not import or construct anything judge- or
    LLM-related — the write path keeps making zero LLM calls."""
    import importlib

    for module_name in _WRITE_PATH_MODULES:
        module = importlib.import_module(module_name)
        source = open(module.__file__).read().lower()
        for forbidden in _JUDGE_SUBSTRINGS:
            assert forbidden not in source, f"Found '{forbidden}' in {module_name}"
        for forbidden in _LLM_SUBSTRINGS:
            assert forbidden not in source or any(
                allowed in source for allowed in _ALLOWED
            ), f"Found '{forbidden}' in {module_name}"
