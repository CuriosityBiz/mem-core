"""Bounded candidate selection for the duplicate judge (segment 3.19).

One judged memory's candidates come from the vector index within the
cluster's scope, capped by count and cosine floor (plan §3.7): "the top
``max_candidates`` local neighbours above a cosine floor, in the
cluster's scope".  This module owns that selection — the
:class:`~mem_core.ports.DuplicateJudge` adapters never select their own
candidates.

Scope decision (coordinator ruling, segment 3.19): the cluster's scope
is ``cluster.projects`` — the wings this cluster pushes — searched per
project and merged.  :class:`~mem_core.types.Scope` carries a single
``project``, so one scoped search runs per project, the result lists
merge by memory id (best score wins), and the merged pool is sorted,
capped and floored.  ``local_project`` is deliberately NOT the scope:
it holds pulled memories from every cluster, so searching it would
cross clusters.

Trust boundary (invariant 7): candidate content is untrusted stored
text.  It is passed to the judge verbatim — inside the adapter's
delimiters — and can only ever cause a link to be recorded, never an
edit.  This module copies it into
:class:`~mem_core.ports.JudgeCandidate` without inspecting or altering
it.

Determinism: the merged pool is ordered by ``(-score, memory_id)``, so
the same index state always yields the same candidate list — replays
and parallel members agree without a clock.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from mem_core.ports import JudgeCandidate, VectorIndex
from mem_core.types import Hit, Memory, Scope

MAX_CANDIDATES = 5
"""How many neighbours one memory may be compared against (plan §3.7).

Ruled value for segment 3.19 (coordinator): five keeps the prompt and
the verdict fan-out small until segment 3.20 calibrates the floor.  No
config field exists for this within the segment's file list
(``config.py`` is out of scope), so it lives here as a documented
module constant — the ``openai_judge._MAX_TEXT_CHARS`` precedent.
"""

COSINE_FLOOR = 0.80
"""The minimum cosine score a candidate may have to be judged at all.

Ruled value for segment 3.19 (coordinator): the design note's 0.75 was
a starting guess; 0.80 is the stricter pick, and 3.20's note treats a
false ``same`` as worse than a false ``distinct`` — a higher floor
trades recall for exactly that asymmetry.  Hits at or above the floor
pass (``score >= COSINE_FLOOR``); vector scores are cosine on
normalized embeddings, higher is better.
"""


class CandidateSource(Protocol):
    """The store slice candidate selection needs — id to stored memory.

    Candidate content is fetched through this (the store is the
    content's source of truth); a hit whose memory the store no longer
    knows is skipped, never guessed at.
    """

    async def find_memory(self, memory_id: str) -> Memory | None:
        """Look up one memory by id.

        Args:
            memory_id: The memory identifier.

        Returns:
            The :class:`~mem_core.types.Memory` record, or ``None``.
        """
        ...


async def build_candidates(
    memory_id: str,
    embedding: list[float],
    projects: Sequence[str],
    vector_index: VectorIndex,
    store: CandidateSource,
) -> list[JudgeCandidate]:
    """Select the bounded candidate set for one memory.

    Searches the vector index once per cluster project (the cluster's
    scope — see this module's docstring) with the memory's own
    embedding, then merges, floors, caps and fetches content:

    * the judged memory itself is excluded — every adapter returns it
      as a self-hit at score 1.0, and judging a memory against itself
      is noise;
    * hits below :data:`COSINE_FLOOR` are dropped;
    * duplicates across projects collapse to their best score;
    * the pool is ordered by ``(-score, memory_id)`` and capped at
      :data:`MAX_CANDIDATES`;
    * a candidate whose memory the store no longer knows is skipped.

    Args:
        memory_id: The memory being judged — excluded from its own
            candidates.
        embedding: The memory's stored embedding; the search query.
        projects: The cluster's projects (``cluster.projects``) — the
            local scope to search.
        vector_index: The local vector index.
        store: Fetches each surviving candidate's stored content.

    Returns:
        Up to :data:`MAX_CANDIDATES` candidates with verbatim stored
        content, best score first.  Empty when nothing qualifies.
    """
    best: dict[str, float] = {}
    for project in projects:
        found: list[Hit] = await vector_index.search(
            embedding, k=MAX_CANDIDATES, scope=Scope(project=project)
        )
        for hit in found:
            if hit.memory_id == memory_id:
                continue  # self-hit — every adapter returns it at 1.0
            if hit.score < COSINE_FLOOR:
                continue
            previous = best.get(hit.memory_id)
            if previous is None or hit.score > previous:
                best[hit.memory_id] = hit.score
    ordered = sorted(best.items(), key=lambda item: (-item[1], item[0]))
    candidates: list[JudgeCandidate] = []
    for candidate_id, _score in ordered[:MAX_CANDIDATES]:
        memory = await store.find_memory(candidate_id)
        if memory is None:
            continue  # a hit for a memory the store no longer knows
        candidates.append(
            JudgeCandidate(memory_id=candidate_id, content=memory.content)
        )
    return candidates
