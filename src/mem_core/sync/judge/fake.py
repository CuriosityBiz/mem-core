"""Deterministic fake duplicate judge for tests.

Derives each verdict purely from the judged inputs — memory id,
memory text, candidate id, candidate text — via an MD5 hash seed
(the :mod:`~mem_core.embedding.fake_provider` house style).  No
clock reads, no global RNG, no module state, no network: identical
inputs always produce identical verdicts, across runs, processes and
independent instances.

Verdict derivation:

- Exact text match (candidate content == memory content) → ``same``
  with confidence 1.0.
- Otherwise the hash seed picks the label (``same``/``related``/
  ``distinct``) and a seeded ``random.Random`` draws the confidence.

Test-only: deliberately **not** registered in any factory and never
imported by a production module (see this package's ``__init__``).
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Sequence

from mem_core.ports import JudgeCandidate, JudgeVerdict, JudgeVerdictLabel

_LABELS: tuple[JudgeVerdictLabel, ...] = ("same", "related", "distinct")


class FakeJudge:
    """Deterministic duplicate judge for tests.

    Implements :class:`~mem_core.ports.DuplicateJudge` without any
    model, network or clock: every verdict is a pure function of the
    judged inputs (see this module's docstring for the derivation).

    Does **not** load or call any real model.

    Args:
        force_label: When set, every candidate gets this label with
            confidence 1.0 instead of the hash-derived verdict — a
            test hook for driving ``same``/``related``/``distinct``
            without hunting hash preimages.  ``None`` (the default)
            derives each verdict from the inputs.
    """

    _force_label: JudgeVerdictLabel | None

    def __init__(self, force_label: JudgeVerdictLabel | None = None) -> None:
        self._force_label = force_label
        self._judge_calls: int = 0  # number of judge_duplicates() calls (for tests)
        # (memory_id, candidate_id) per judged pair (for tests)
        self._judged_pairs: list[tuple[str, str]] = []

    # -- DuplicateJudge ----------------------------------------------------

    async def judge_duplicates(
        self,
        memory_id: str,
        content: str,
        candidates: Sequence[JudgeCandidate],
    ) -> list[JudgeVerdict]:
        """Judge *content* against every candidate, deterministically.

        Args:
            memory_id: Id of the memory being judged.
            content: The memory's verbatim text.
            candidates: Bounded neighbours to compare against.

        Returns:
            One :class:`~mem_core.ports.JudgeVerdict` per candidate,
            in candidate order, each conforming to the fixed schema.
        """
        self._judge_calls += 1
        self._judged_pairs.extend((memory_id, c.memory_id) for c in candidates)
        return [self._verdict_for(memory_id, content, c) for c in candidates]

    def _verdict_for(
        self,
        memory_id: str,
        content: str,
        candidate: JudgeCandidate,
    ) -> JudgeVerdict:
        """Derive one verdict from the inputs — pure, no shared state."""
        if self._force_label is not None:
            return JudgeVerdict(candidate.memory_id, self._force_label, 1.0)
        if candidate.content == content:
            return JudgeVerdict(candidate.memory_id, "same", 1.0)
        seed = int(
            hashlib.md5(
                f"{memory_id}\0{candidate.memory_id}\0{content}\0{candidate.content}".encode()
            ).hexdigest(),
            16,
        )
        label = _LABELS[seed % len(_LABELS)]
        confidence = round(random.Random(seed).random(), 4)
        return JudgeVerdict(candidate.memory_id, label, confidence)
