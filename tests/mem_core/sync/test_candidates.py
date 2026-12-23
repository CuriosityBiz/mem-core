"""Tests for mem_core.sync.judge.candidates (segment 3.19).

Carries the candidate half of the segment's Verify clauses:

* candidates come from the vector index within the cluster's local
  scope — one project-scoped search per ``cluster.projects`` wing,
  merged, floored, capped and self-excluded (the scope reading is the
  coordinator's ruling: wings, not ``local_project``);
* the selection is deterministic — ``(-score, memory_id)`` ordering,
  no clock, no shared state.

House style (test_judge.py): sync tests wrapping ``asyncio.run``; no
network, no model — a scripted vector index and a fake store.
"""

from __future__ import annotations

import asyncio
from typing import Any

from mem_core.sync.judge.candidates import (
    COSINE_FLOOR,
    MAX_CANDIDATES,
    build_candidates,
)
from mem_core.types import Hit, Memory, Scope

_EMBEDDING = [0.1, 0.2, 0.3]


def _memory(memory_id: str, content: str, project: str = "p1") -> Memory:
    return Memory(
        memory_id=memory_id,
        project=project,
        topic_id=f"t-{project}",
        content=content,
        embedding=_EMBEDDING,
        idempotency_key=memory_id,
        embedding_model_id="fake-model",
    )


class _ScriptedIndex:
    """Vector index stand-in recording every search and replaying
    scripted hits."""

    def __init__(self, hits_by_project: dict[str, list[Hit]]) -> None:
        self._hits = hits_by_project
        self.calls: list[dict[str, Any]] = []

    async def search(
        self, query_embedding: list[float], *, k: int = 10, scope: Scope | None = None
    ) -> list[Hit]:
        project = scope.project if scope is not None else None
        self.calls.append(
            {
                "query_embedding": query_embedding,
                "k": k,
                "scope": scope,
                "project": project,
            }
        )
        return list(self._hits.get(project or "", []))


class _FakeStore:
    """Store stand-in serving scripted memories by id."""

    def __init__(self, memories: dict[str, Memory]) -> None:
        self._memories = memories
        self.lookups: list[str] = []

    async def find_memory(self, memory_id: str) -> Memory | None:
        self.lookups.append(memory_id)
        return self._memories.get(memory_id)


def _run(hits: dict[str, list[Hit]], memories: dict[str, Memory], **kw: Any):
    """Drive build_candidates with scripted deps; return (result, index,
    store)."""
    index = _ScriptedIndex(hits)
    store = _FakeStore(memories)
    kw.setdefault("memory_id", "m1")
    kw.setdefault("embedding", _EMBEDDING)
    kw.setdefault("projects", ["p1"])
    result = asyncio.run(build_candidates(vector_index=index, store=store, **kw))
    return result, index, store


# ---------------------------------------------------------------------------
# The ruled constants
# ---------------------------------------------------------------------------


def test_ruled_constants() -> None:
    """The coordinator-ruled values for segment 3.19, pinned: five
    candidates, cosine floor 0.80 (design note's 0.75 was a starting
    guess; 3.20 treats a false same as worse than a false distinct)."""
    assert MAX_CANDIDATES == 5
    assert COSINE_FLOOR == 0.80


# ---------------------------------------------------------------------------
# Scope — the cluster's wings, one search each
# ---------------------------------------------------------------------------


def test_one_project_scoped_search_per_cluster_project() -> None:
    """The cluster's scope is ``cluster.projects`` (coordinator ruling):
    one search per project, each with ``Scope(project=<wing>)`` and the
    memory's own embedding — ``local_project`` is never searched."""
    result, index, _store = _run(
        {"p1": [Hit("m2", 0.95, 1)], "p2": [Hit("m3", 0.9, 1)]},
        {"m2": _memory("m2", "two"), "m3": _memory("m3", "three")},
        projects=["p1", "p2"],
    )
    assert [call["project"] for call in index.calls] == ["p1", "p2"]
    for call in index.calls:
        assert call["scope"] == Scope(project=call["project"])
        assert call["scope"].topic is None
        assert call["query_embedding"] == _EMBEDDING
        assert call["k"] == MAX_CANDIDATES
    assert [c.memory_id for c in result] == ["m2", "m3"]


def test_empty_projects_search_nothing() -> None:
    """No wings, no searches, no candidates."""
    result, index, _store = _run({}, {}, projects=[])
    assert index.calls == []
    assert result == []


# ---------------------------------------------------------------------------
# Floor, cap, self-exclusion, merge
# ---------------------------------------------------------------------------


def test_caps_at_max_candidates_and_applies_the_cosine_floor() -> None:
    """Above the floor only, best-first, capped at MAX_CANDIDATES: the
    floor boundary itself (0.80) passes, 0.79 does not, and the pool is
    cut to five."""
    hits = {
        "p1": [
            Hit(f"h{i}", 0.99 - i * 0.05, i + 1) for i in range(8)
        ]  # 0.99 0.94 0.89 0.84 0.79 0.74 0.69 0.64
    }
    memories = {f"h{i}": _memory(f"h{i}", f"c{i}") for i in range(8)}
    result, _index, _store = _run(hits, memories)
    assert [c.memory_id for c in result] == ["h0", "h1", "h2", "h3"]
    assert len(result) <= MAX_CANDIDATES


def test_floor_boundary_is_inclusive() -> None:
    """A hit exactly at the floor passes (``score >= COSINE_FLOOR``)."""
    hits = {"p1": [Hit("at", COSINE_FLOOR, 1), Hit("below", 0.79, 2)]}
    memories = {
        "at": _memory("at", "at the floor"),
        "below": _memory("below", "below it"),
    }
    result, _index, _store = _run(hits, memories)
    assert [c.memory_id for c in result] == ["at"]


def test_excludes_the_judged_memory_itself() -> None:
    """The self-hit every adapter returns at score 1.0 is dropped — a
    memory is never a candidate for itself."""
    hits = {"p1": [Hit("m1", 1.0, 1), Hit("m2", 0.9, 2)]}
    memories = {"m2": _memory("m2", "two")}
    result, _index, _store = _run(hits, memories, memory_id="m1")
    assert [c.memory_id for c in result] == ["m2"]


def test_merges_across_projects_keeping_the_best_score() -> None:
    """A memory hit in two wings appears once, at its best score, and
    the merged pool is ordered best-first then by id (deterministic)."""
    hits = {
        "p1": [Hit("shared", 0.85, 1), Hit("b", 0.95, 2)],
        "p2": [Hit("shared", 0.92, 1)],
    }
    memories = {
        "shared": _memory("shared", "shared"),
        "b": _memory("b", "b"),
    }
    result, _index, _store = _run(hits, memories, projects=["p1", "p2"])
    assert [c.memory_id for c in result] == ["b", "shared"]


def test_candidates_missing_from_the_store_are_skipped() -> None:
    """A hit whose memory the store no longer knows is dropped, never
    guessed at."""
    hits = {"p1": [Hit("gone", 0.99, 1), Hit("known", 0.9, 2)]}
    memories = {"known": _memory("known", "known")}
    result, _index, store = _run(hits, memories)
    assert [c.memory_id for c in result] == ["known"]
    assert store.lookups == ["gone", "known"]


def test_content_comes_verbatim_from_the_store() -> None:
    """Candidate content is the stored text, unmodified (invariant 2 —
    the pass copies, never alters)."""
    hits = {"p1": [Hit("m2", 0.9, 1)]}
    memories = {"m2": _memory("m2", "  verbatim\ncontent  ")}
    result, _index, _store = _run(hits, memories)
    assert result[0].content == "  verbatim\ncontent  "


def test_no_hits_yield_no_candidates() -> None:
    """Empty index answers → empty candidate list (the pass then makes
    zero judge calls)."""
    result, _index, store = _run({"p1": []}, {})
    assert result == []
    assert store.lookups == []
