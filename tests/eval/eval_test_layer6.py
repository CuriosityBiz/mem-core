"""Tests for eval.layer6 — strand spreading (spreading activation).

Verifies:
- SpreadingConfig carries all tunables (no literals in logic)
- Scope isolation property (THE gate): under Scope(room_id=A), every
  hit — including spread-introduced hits — is a memory of room A, and
  spread-introduced hits are adjacency-reachable from seeds within
  max_hops (hypothesis-generated multi-room stores)
- Isolated memory (no edges above threshold) NEVER appears
- Spread contributions recorded and sum-checkable (total == sum of
  per-seed contributions)
- Determinism: same store + same pair -> identical output, repeated
  calls identical (scores compared with float tolerance because the
  wrapped Layer 5 reads the wall clock for recency; spread energies
  themselves are exact)
- Edge-threshold sensitivity, empty cases, adjacency caching
- RetrievalCallable protocol conformance, properties, k override
- routing_seconds forwarding from the wrapped chain
- batch_eval integration, runner registration + RESULTS.md row

Deterministic fixtures only: FakeEmbedder for queries; controlled
memory embeddings built by blending FakeEmbedder vectors (so content
queries have known cosine geometry) or by coordinate-block templates
(rooms on disjoint coordinate blocks have exactly 0.0 cross-room
cosine).  Queries/content avoid ``?`` and hyphens (FTS5 parked bug).
Coverage target >= 80%.
"""

from __future__ import annotations

import json
import math
import random
import struct
from collections.abc import Generator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from eval.fake_embedder import FakeEmbedder
from eval.layer4 import Layer4Retriever, PlacementConfig
from eval.layer5 import Layer5Retriever
from eval.layer6 import (
    Layer6Retriever,
    SpreadBreakdown,
    SpreadingConfig,
)
from eval.metrics import MetricReport, batch_eval
from eval.qa_pairs import QAPair
from eval.room import Room
from eval.spatial_store import MemoryStore
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tantu_core.storage.relational_store import normalize_embedding
from tantu_core.types import Memory, Scope

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_FORCED_RETENTION = PlacementConfig(room_fit_threshold=0.0, new_room_min_distance=2.0)
"""Forces every memory to FIT the closest room at placement time, so
controlled hand-built rooms survive the wrapped Layer 4's lazy
re-placement (same pattern as the layer 5 tests)."""

_BLOCK = 8
"""Coordinate-block width for controlled room geometry."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _make_memory(
    room_id: str,
    content: str,
    idempotency_key: str,
    *,
    embedding: list[float],
    centroid_distance: float = 0.0,
    counter: int = 0,
) -> Memory:
    """Build a Memory record for test insertion."""
    return Memory(
        memory_id=f"mem-{idempotency_key}-{counter}",
        project="",
        topic_id="",
        content=content,
        embedding=embedding,
        idempotency_key=idempotency_key,
        embedding_model_id="",
        importance=1.0,
        valid_from=_now(),
        valid_to=None,
        created_at=_now(),
        source_uri="test://fixture",
        span="0-0",
        observed_at=_now(),
        category=None,
        subcategory=None,
        room_id=room_id,
    )


def _append_memories(
    store: MemoryStore,
    room_id: str,
    template: list[float],
    contents: list[str],
    variants: list[list[float]],
) -> list[str]:
    """Ingest memories with hand-built embeddings into one room.

    Room centroid is stored as ``template``.  Returns store-assigned
    memory ids (sqlite rowids).
    """
    store.upsert_room(
        Room(
            room_id=room_id,
            name=room_id,
            centroid=template,
            entry_memory_id=None,
            visit_count=0,
            last_visited=None,
        )
    )
    ids: list[str] = []
    for idx, (content, emb) in enumerate(zip(contents, variants)):
        mem = _make_memory(
            room_id, content, f"l6:{content}", embedding=emb, counter=idx
        )
        ids.append(store.append_memory(mem))
    return ids


def _unit_block(dim: int, block_index: int) -> list[float]:
    """Unit vector with support on one coordinate block only.

    Blocks of distinct rooms are disjoint, so cross-room cosine
    similarity between template-anchored vectors is exactly 0.0.
    """
    vec = [0.0] * dim
    for i in range(block_index * _BLOCK, (block_index + 1) * _BLOCK):
        vec[i] = 1.0 / math.sqrt(_BLOCK)
    return normalize_embedding(vec)


def _blend(
    provider: FakeEmbedder, weights_texts: list[tuple[float, str]]
) -> list[float]:
    """Weighted blend of FakeEmbedder vectors, L2-normalized."""
    dim = provider.dim
    acc = [0.0] * dim
    for weight, text in weights_texts:
        vec = provider.embed([text])[0]
        for i, value in enumerate(vec):
            acc[i] += weight * value
    return normalize_embedding(acc)


def _connected_fixture(
    store: MemoryStore, provider: FakeEmbedder
) -> tuple[list[str], list[str]]:
    """Room with a controlled 3-node geometry.

    m1 = fake vector of its content; m2 = 0.9 m1 + 0.44 q
    (cos(m1, m2) about 0.90); m3 = 0.5 m1 + 0.87 q (cos(m2, m3) about
    0.83, cos(m1, m3) about 0.50).  So with edge_threshold 0.70: edges
    m1-m2 and m2-m3 exist, m1-m3 does not.

    Returns (ids, contents).
    """
    contents = [
        "The mitochondria is the powerhouse of the cell",
        "Photosynthesis converts light energy to chemical energy",
        "The Krebs cycle produces ATP through phosphorylation",
    ]
    m1 = provider.embed([contents[0]])[0]
    m2 = _blend(provider, [(0.9, contents[0]), (0.44, contents[1])])
    m3 = _blend(provider, [(0.5, contents[0]), (0.87, contents[1])])
    template = provider.embed([contents[0]])[0]
    ids = _append_memories(store, "alpha", template, contents, [m1, m2, m3])
    return ids, contents


def _ref_cos(a: list[float], b: list[float]) -> float:
    """Test-side reference cosine similarity (independent of eval code)."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _ref_adjacency(
    store: MemoryStore, room_id: str, threshold: float
) -> dict[str, dict[str, float]]:
    """Reference in-room adjacency, independently derived for the tests."""
    rows = store.conn.execute(
        "SELECT rowid, embedding FROM memories WHERE room_id = ? ORDER BY rowid",
        (room_id,),
    ).fetchall()
    if not rows:
        return {}
    dim = len(rows[0][1]) // 4
    ids = [str(r[0]) for r in rows]
    vecs = [list(struct.unpack(f"<{dim}f", r[1])) for r in rows]
    adj: dict[str, dict[str, float]] = {}
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            sim = _ref_cos(vecs[i], vecs[j])
            if sim >= threshold:
                adj.setdefault(ids[i], {})[ids[j]] = sim
                adj.setdefault(ids[j], {})[ids[i]] = sim
    return adj


def _reachable(
    adjacency: dict[str, dict[str, float]],
    seeds: set[str],
    max_hops: int,
) -> set[str]:
    """Nodes reachable from *seeds* within *max_hops* (reference BFS).

    Traverses through any node (seeds may relay, matching layer 6
    semantics); targets exclude the seeds themselves.
    """
    visited = set(seeds)
    reached: set[str] = set()
    frontier = set(seeds)
    for _ in range(max_hops):
        nxt = {
            neighbor for node in frontier for neighbor in adjacency.get(node, {})
        } - visited
        visited |= nxt
        reached |= nxt
        frontier = nxt
        if not frontier:
            break
    return reached


def _pair(question: str, answer: str = "any") -> QAPair:
    return {
        "question": question,
        "gold_answer": answer,
        "source_chunk_ids": [],
        "ability_tag": "information_extraction",
        "answer_model_family": "any",
    }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def store() -> Generator[MemoryStore]:  # type: ignore[misc]
    """In-memory store (default 384 dims)."""
    s = MemoryStore()
    yield s
    s.close()


@pytest.fixture
def small_store() -> Generator[MemoryStore]:  # type: ignore[misc]
    """In-memory store with 64-dim embeddings for controlled geometry."""
    s = MemoryStore(dim=64)
    yield s
    s.close()


@pytest.fixture
def provider() -> FakeEmbedder:
    """Fake embedding provider (default dims)."""
    return FakeEmbedder()


@pytest.fixture
def small_provider() -> FakeEmbedder:
    """Fake embedding provider matching the 64-dim store."""
    return FakeEmbedder(dim=64)


# ---------------------------------------------------------------------------
# SpreadingConfig
# ---------------------------------------------------------------------------


class TestSpreadingConfig:
    """SpreadingConfig defaults and customization."""

    def test_default_values(self) -> None:
        """Default values match documented starting guesses."""
        cfg = SpreadingConfig()
        assert cfg.edge_threshold == 0.70
        assert cfg.decay_factor == 0.70
        assert cfg.max_hops == 2
        assert cfg.spread_weight == 0.15
        assert cfg.energy_floor == 0.01

    def test_custom_values(self) -> None:
        """Custom values are stored."""
        cfg = SpreadingConfig(
            edge_threshold=0.9,
            decay_factor=0.5,
            max_hops=3,
            spread_weight=0.3,
            energy_floor=0.02,
        )
        assert cfg.edge_threshold == 0.9
        assert cfg.decay_factor == 0.5
        assert cfg.max_hops == 3
        assert cfg.spread_weight == 0.3
        assert cfg.energy_floor == 0.02


# ---------------------------------------------------------------------------
# Scope isolation — THE gate (hypothesis property)
# ---------------------------------------------------------------------------


class TestScopeIsolation:
    """Spreading never introduces a memory outside the requested scope."""

    @settings(
        max_examples=25, suppress_health_check=[HealthCheck.function_scoped_fixture]
    )
    @given(
        room_spec=st.lists(
            st.tuples(
                st.integers(min_value=0, max_value=2**30),
                st.integers(min_value=2, max_value=3),
            ),
            min_size=2,
            max_size=3,
        ),
    )
    def test_spread_respects_room_scope(self, room_spec: list[tuple[int, int]]) -> None:
        """Multi-room store: hits under Scope(room_id=A) are all in room A.

        Includes spread-introduced hits, which must additionally be
        adjacency-reachable from the seeds within ``max_hops`` (checked
        against a test-side reference BFS over an independently derived
        adjacency).  Rooms live on disjoint coordinate blocks, so
        cross-room cosine is exactly 0.0: no cross-room edge can exist.
        """
        # Fresh store per Hypothesis example (avoids fixture reuse issues).
        small_store = MemoryStore(dim=64)
        provider = FakeEmbedder(dim=64)
        template_by_room: dict[str, list[float]] = {}
        room_ids: list[str] = []

        for room_index, (room_seed, mem_count) in enumerate(room_spec):
            room_id = f"room_{room_index}"
            room_ids.append(room_id)
            template = _unit_block(64, room_index)
            template_by_room[room_id] = template
            contents: list[str] = []
            variants: list[list[float]] = []
            for mem_index in range(mem_count):
                rng = random.Random(room_seed * 1_000_003 + mem_index * 7919 + 1)
                noise = [rng.gauss(0, 1) for _ in range(_BLOCK)]
                start = room_index * _BLOCK
                emb = [0.0] * 64
                for offset in range(_BLOCK):
                    emb[start + offset] = (
                        template[start + offset] + 0.05 * noise[offset]
                    )
                contents.append(f"Room text {room_index} note {mem_index} fact")
                variants.append(normalize_embedding(emb))
            _append_memories(small_store, room_id, template, contents, variants)

        target_room = room_ids[0]
        retriever = Layer6Retriever(
            provider,
            small_store,
            SpreadingConfig(edge_threshold=0.40),
            k=2,
            placement_config=_FORCED_RETENTION,
        )
        pair = _pair("probe question for retrieval")

        scope: Scope = {"room_id": target_room}
        hits = retriever(pair, scope=scope)
        seed_hits = retriever.base(pair, k=2, scope=scope)
        seed_ids = {h.memory_id for h in seed_hits}

        cfg = retriever.config

        # Build rowid ↔ memory_id mapping for the target room.
        # The reference adjacency uses rowid-strings as keys, but hits
        # carry full memory_id strings — we need to bridge the two.
        id_map: dict[str, str] = {}  # rowid → memory_id
        rev_map: dict[str, str] = {}  # memory_id → rowid
        for row in small_store.conn.execute(
            "SELECT rowid, memory_id FROM memories WHERE room_id = ?",
            (target_room,),
        ).fetchall():
            rid = str(row[0])
            id_map[rid] = row[1]
            rev_map[row[1]] = rid

        reference = _ref_adjacency(small_store, target_room, cfg.edge_threshold)

        # Convert seed_ids (memory_ids) → rowids for reference traversal.
        seed_rowids = {rev_map[sid] for sid in seed_ids if sid in rev_map}
        reachable = _reachable(reference, seed_rowids, cfg.max_hops)

        assert len(hits) <= len(seed_ids) + len(reachable)  # no phantom hits
        for hit in hits:
            mem = small_store.find_memory(hit.memory_id)
            assert mem is not None
            assert mem.room_id == target_room, (
                f"hit {hit.memory_id} leaked out of room "
                f"{target_room} into {mem.room_id}"
            )
            if hit.memory_id not in seed_ids:
                # Spread-introduced: must be adjacency-reachable.
                hit_rowid = rev_map.get(hit.memory_id)
                assert hit_rowid is not None, (
                    f"spread hit {hit.memory_id} not found in room {target_room}"
                )
                assert hit_rowid in reachable, (
                    f"spread hit {hit.memory_id} (rowid={hit_rowid}) "
                    f"not reachable from {sorted(seed_rowids)} "
                    f"within {cfg.max_hops} hops"
                )
                breakdown = retriever.last_spreads.get(hit.memory_id)
                assert breakdown is not None
                assert set(breakdown.seeds) <= seed_ids
                assert 0 < breakdown.hops <= cfg.max_hops
                seed_sum = sum(breakdown.seeds.values())
                assert seed_sum == pytest.approx(breakdown.total, abs=1e-9)

        # Ranks sequential.
        expected_ranks = list(range(1, len(hits) + 1))
        assert [h.rank for h in hits] == expected_ranks

    def test_isolated_memory_never_appears(
        self, small_store: MemoryStore, small_provider: FakeEmbedder
    ) -> None:
        """Memory with no edges above threshold NEVER reaches the output.

        Four memories in one room: m1 (fake vector of its content), m2
        blended closely onto m1 (cosine about 0.90), an unblended third
        memory further away (cosine to m1 about 0.50), and `isolated`
        which is dominated by an unrelated fourth fake vector (all
        pairwise cosines to the room's vectors sit far below
        edge_threshold=0.5) yet weakly tied to the room for placement
        survival.  With k=2 the seeds are m1 and m2; the isolated
        memory must never appear as a hit and never in last_spreads.
        """
        contents = [
            "The mitochondria is the powerhouse of the cell",
            "Photosynthesis converts light energy to chemical energy",
            "The Krebs cycle produces ATP through phosphorylation",
            "An isolated note about a totally unrelated topic",
        ]
        m1 = small_provider.embed([contents[0]])[0]
        m2 = _blend(small_provider, [(0.9, contents[0]), (0.44, contents[1])])
        m3 = _blend(small_provider, [(0.5, contents[0]), (0.87, contents[1])])
        isolated = _blend(small_provider, [(0.15, contents[0]), (0.99, contents[3])])

        ids = _append_memories(
            small_store, "alpha", m1, contents, [m1, m2, m3, isolated]
        )
        id_isolated = ids[3]

        retriever = Layer6Retriever(
            small_provider,
            small_store,
            SpreadingConfig(edge_threshold=0.5),
            k=2,
            placement_config=_FORCED_RETENTION,
        )

        # Query is m1's own content: base retrieval scores are
        # 1.0 (m1), about 0.9 (m2), 0.5 (m3), about 0.15 (isolated);
        # k=2 keeps m1 and m2 as seeds and leaves m3 and the isolated
        # memory unseeded.  m3 is spread-reachable; the isolated
        # memory is not (no edges above threshold).
        pair = _pair(contents[0])
        hits = retriever(pair, k=2)

        final_ids = {h.memory_id for h in hits}
        assert id_isolated not in final_ids, (
            "isolated memory must never appear in spreading results"
        )
        assert id_isolated not in retriever.last_spreads
        # Sanity: the isolated memory survived placement in its room.
        mem = small_store.find_memory(id_isolated)
        assert mem is not None
        assert mem.room_id == "alpha"

    def test_resolve_rooms_defensive_clamp(
        self, small_store: MemoryStore, small_provider: FakeEmbedder
    ) -> None:
        """Room clamp is defensive: scope wins, empty clamp disables spread."""
        retriever = Layer6Retriever(small_provider, small_store)

        assert retriever._resolve_rooms({"alpha", "beta"}) == {
            "alpha",
            "beta",
        }
        scope_alpha: Scope = {"room_id": "alpha"}
        assert retriever._resolve_rooms({"alpha", "beta"}, scope_alpha) == {"alpha"}
        scope_ghost: Scope = {"room_id": "ghost"}
        assert retriever._resolve_rooms({"alpha"}, scope_ghost) == set()

    def test_no_edges_no_spread_hits(
        self, small_store: MemoryStore, small_provider: FakeEmbedder
    ) -> None:
        """A room whose members share no edges produces no spread hits."""
        contents = [
            "The mitochondria is the powerhouse of the cell",
            "An isolated note about a totally unrelated topic",
        ]
        m1 = small_provider.embed([contents[0]])[0]
        orthogonal = _blend(small_provider, [(1.0, contents[1])])

        _append_memories(small_store, "alpha", m1, contents, [m1, orthogonal])

        retriever = Layer6Retriever(
            small_provider,
            small_store,
            SpreadingConfig(edge_threshold=0.5),
            k=3,
            placement_config=_FORCED_RETENTION,
        )
        pair = _pair("mitochondria powerhouse")
        hits = retriever(pair)
        # Both memories are base hits (k=3 covers the whole room), so
        # nothing new can be spread-introduced and last_spreads is empty.
        assert len(hits) == 2
        assert retriever.last_spreads == {}

    def test_seed_not_in_adjacency_is_skipped(
        self, small_store: MemoryStore, small_provider: FakeEmbedder
    ) -> None:
        """An edge-less seed contributes nothing and must not crash."""
        contents = [
            "The mitochondria is the powerhouse of the cell",
            "Photosynthesis converts light energy to chemical energy",
            "An isolated note about a totally unrelated topic",
        ]
        m1 = small_provider.embed([contents[0]])[0]
        m2 = _blend(small_provider, [(0.9, contents[0]), (0.44, contents[1])])
        isolated = _blend(small_provider, [(0.15, contents[0]), (0.99, contents[2])])

        _ids = _append_memories(small_store, "alpha", m1, contents, [m1, m2, isolated])

        retriever = Layer6Retriever(
            small_provider,
            small_store,
            SpreadingConfig(edge_threshold=0.5),
            k=3,
            placement_config=_FORCED_RETENTION,
        )
        pair = _pair("The mitochondria is the powerhouse of the cell")
        hits = retriever(pair)

        # All three memories are base hits (k=3); m3's adjacency is
        # empty so its propagation is skipped via the `not in
        # adjacency` guard.  No spread-introduced hits at all here.
        assert len(hits) == 3
        assert retriever.last_spreads == {}


# ---------------------------------------------------------------------------
# Spread contributions — recorded and sum-checkable
# ---------------------------------------------------------------------------


class TestSpreadContributions:
    """last_spreads records per-hit contributions, sum-checkable."""

    def test_spread_introduced_hit_and_breakdown(
        self, small_store: MemoryStore, small_provider: FakeEmbedder
    ) -> None:
        """Seeds m1 and m2 spread-introduce m3 with a full breakdown.

        Expected geometry: edges m1-m2 (about 0.90) and m2-m3
        (about 0.83); m1-m3 sits at about 0.50, below the 0.70 edge
        threshold, so m3 is reached at hop 2 from seed m1 and hop 1
        from seed m2.
        """
        small_provider = FakeEmbedder(dim=64)
        ids, contents = _connected_fixture(small_store, small_provider)
        id_m1, id_m2, id_m3 = ids

        cfg = SpreadingConfig(
            edge_threshold=0.7,
            decay_factor=0.7,
            max_hops=2,
            spread_weight=0.2,
            energy_floor=1e-4,
        )
        retriever = Layer6Retriever(
            small_provider,
            small_store,
            cfg,
            k=2,
            placement_config=_FORCED_RETENTION,
        )

        # m1's own content as the query: seeds = [m1 (1.0), m2 (~0.9)].
        pair = _pair(contents[0])
        hits = retriever(pair)
        final_ids = [h.memory_id for h in hits]
        assert id_m1 in final_ids and id_m2 in final_ids
        assert id_m3 in final_ids, "m3 should be spread-introduced"

        breakdown = retriever.last_spreads.get(id_m3)
        assert breakdown is not None
        assert set(breakdown.seeds) == {id_m1, id_m2}
        assert breakdown.hops == 1

        # Independent expected values from the hand-built vectors.
        m1_vec = small_provider.embed([contents[0]])[0]
        m2_vec = _blend(small_provider, [(0.9, contents[0]), (0.44, contents[1])])
        m3_vec = _blend(small_provider, [(0.5, contents[0]), (0.87, contents[1])])
        e12 = _ref_cos(m1_vec, m2_vec)
        e23 = _ref_cos(m2_vec, m3_vec)
        expected_m1 = e12 * e23 * cfg.spread_weight * cfg.decay_factor**2
        expected_m2 = e23 * cfg.spread_weight * cfg.decay_factor**1
        total = expected_m1 + expected_m2

        assert breakdown.seeds[id_m1] == pytest.approx(expected_m1, abs=1e-9)
        assert breakdown.seeds[id_m2] == pytest.approx(expected_m2, abs=1e-9)
        assert breakdown.spread == pytest.approx(total, abs=1e-9)
        assert breakdown.total == pytest.approx(total, abs=1e-9)

        # m3's score IS its total spread energy.
        m3_hit = next(h for h in hits if h.memory_id == id_m3)
        assert m3_hit.score == pytest.approx(total, abs=1e-9)

    def test_sum_check_all_spread_hits(
        self, small_store: MemoryStore, small_provider: FakeEmbedder
    ) -> None:
        """Every breakdown: sum of per-seed energies equals total."""
        ids, contents = _connected_fixture(small_store, small_provider)

        retriever = Layer6Retriever(
            small_provider,
            small_store,
            SpreadingConfig(
                edge_threshold=0.7,
                decay_factor=0.7,
                max_hops=2,
                spread_weight=0.2,
                energy_floor=1e-4,
            ),
            k=2,
            placement_config=_FORCED_RETENTION,
        )
        retriever(_pair(contents[0]))

        assert retriever.last_spreads, "expected at least one spread hit"
        seeds = ids[:-1]  # m1, m2 are the seeds
        for mem_id, breakdown in retriever.last_spreads.items():
            assert mem_id not in seeds, "seeds must never appear in last_spreads"
            seed_sum = sum(breakdown.seeds.values())
            assert seed_sum == pytest.approx(breakdown.total, abs=1e-9), (
                f"sum check failed for {mem_id}"
            )
            assert breakdown.spread == pytest.approx(breakdown.total, abs=1e-9)

    def test_seed_scores_unchanged(
        self, small_store: MemoryStore, small_provider: FakeEmbedder
    ) -> None:
        """Base hits keep their (Layer 5) scores; spread adds only new hits."""
        _ids, contents = _connected_fixture(small_store, small_provider)

        retriever = Layer6Retriever(
            small_provider,
            small_store,
            SpreadingConfig(
                edge_threshold=0.7, decay_factor=0.7, max_hops=2, spread_weight=0.2
            ),
            k=2,
            placement_config=_FORCED_RETENTION,
        )
        pair = _pair(contents[0])

        l6_hits = retriever(pair)
        base_hits = retriever.base(pair, k=2)
        score_by_id = {h.memory_id: h.score for h in base_hits}

        for hit in l6_hits:
            if hit.memory_id in score_by_id:
                assert hit.score == pytest.approx(score_by_id[hit.memory_id], abs=1e-6)

    def test_ranks_sequential_after_merge(
        self, small_store: MemoryStore, small_provider: FakeEmbedder
    ) -> None:
        """Merged list is re-ranked 1-based sequential, descending score."""
        _ids, contents = _connected_fixture(small_store, small_provider)

        retriever = Layer6Retriever(
            small_provider,
            small_store,
            SpreadingConfig(
                edge_threshold=0.7, decay_factor=0.7, max_hops=2, spread_weight=0.2
            ),
            k=2,
            placement_config=_FORCED_RETENTION,
        )
        hits = retriever(_pair(contents[0]))

        assert [h.rank for h in hits] == list(range(1, len(hits) + 1))
        scores = [h.score for h in hits]
        assert scores == sorted(scores, reverse=True)

    def test_seeds_never_receive_spread(
        self, small_store: MemoryStore, small_provider: FakeEmbedder
    ) -> None:
        """Seed ids are never keys of last_spreads."""
        ids, contents = _connected_fixture(small_store, small_provider)

        retriever = Layer6Retriever(
            small_provider,
            small_store,
            SpreadingConfig(
                edge_threshold=0.7, decay_factor=0.7, max_hops=2, spread_weight=0.2
            ),
            k=2,
            placement_config=_FORCED_RETENTION,
        )
        retriever(_pair(contents[0]))
        for mem_id in ids[:-1]:  # m1, m2 are the seeds
            assert mem_id not in retriever.last_spreads


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


class TestDeterminism:
    """Same store + same pair -> identical output; no randomness in L6."""

    def _ready_retriever(
        self, small_store: MemoryStore, small_provider: FakeEmbedder
    ) -> tuple[Layer6Retriever, QAPair]:
        _ids, contents = _connected_fixture(small_store, small_provider)
        retriever = Layer6Retriever(
            small_provider,
            small_store,
            SpreadingConfig(
                edge_threshold=0.7, decay_factor=0.7, max_hops=2, spread_weight=0.2
            ),
            k=2,
            placement_config=_FORCED_RETENTION,
        )
        return retriever, _pair(contents[0])

    def test_repeat_calls_identical(
        self, small_store: MemoryStore, small_provider: FakeEmbedder
    ) -> None:
        """Repeated calls on one instance produce the same result."""
        retriever, pair = self._ready_retriever(small_store, small_provider)

        first = retriever(pair)
        spreads_first = dict(retriever.last_spreads)
        second = retriever(pair)

        assert [h.memory_id for h in first] == [h.memory_id for h in second]
        assert [h.rank for h in first] == [h.rank for h in second]
        # Scores: Layer 6 spread energy is clock-free and exact; the
        # wrapped Layer 5 reads the wall clock for recency, so only the
        # combined score needs a tiny tolerance.
        for a, b in zip(first, second):
            assert a.score == pytest.approx(b.score, abs=1e-6)
        assert retriever.last_spreads == spreads_first

    def test_two_instances_identical(
        self, small_store: MemoryStore, small_provider: FakeEmbedder
    ) -> None:
        """Separate instances over the same store agree."""
        retriever1, pair = self._ready_retriever(small_store, small_provider)
        retriever2, _ = self._ready_retriever(small_store, small_provider)

        hits_one = retriever1(pair)
        hits_two = retriever2(pair)
        assert [h.memory_id for h in hits_one] == [h.memory_id for h in hits_two]
        assert [h.rank for h in hits_one] == [h.rank for h in hits_two]
        for a, b in zip(hits_one, hits_two):
            assert a.score == pytest.approx(b.score, abs=1e-6)
        assert retriever1.last_spreads == retriever2.last_spreads


# ---------------------------------------------------------------------------
# Edge-threshold sensitivity
# ---------------------------------------------------------------------------


class TestEdgeThresholdSensitivity:
    """Edge threshold controls whether spread hits exist at all."""

    def test_high_threshold_no_edges(
        self, small_store: MemoryStore, small_provider: FakeEmbedder
    ) -> None:
        """Edge threshold above all pairwise sims -> no spread hits."""
        ids, contents = _connected_fixture(small_store, small_provider)

        retriever = Layer6Retriever(
            small_provider,
            small_store,
            SpreadingConfig(edge_threshold=0.99),
            k=2,
            placement_config=_FORCED_RETENTION,
        )
        pair = _pair(contents[0])
        hits = retriever(pair)

        assert [h.memory_id for h in hits] == ids[:2]
        assert retriever.last_spreads == {}

    def test_low_threshold_creates_spread(
        self, small_store: MemoryStore, small_provider: FakeEmbedder
    ) -> None:
        """Edge threshold below the m2-m3 sim -> spread hit appears."""
        ids, contents = _connected_fixture(small_store, small_provider)

        retriever = Layer6Retriever(
            small_provider,
            small_store,
            SpreadingConfig(edge_threshold=0.3),
            k=2,
            placement_config=_FORCED_RETENTION,
        )
        pair = _pair(contents[0])
        hits = retriever(pair)

        assert ids[2] in [h.memory_id for h in hits]
        assert ids[2] in retriever.last_spreads


# ---------------------------------------------------------------------------
# Adjacency cache
# ---------------------------------------------------------------------------


class TestAdjacencyCache:
    """Adjacency derived once per room and reused."""

    def test_cache_reused(
        self, small_store: MemoryStore, small_provider: FakeEmbedder
    ) -> None:
        """Second call reuses the cached room adjacency (same object)."""
        contents = [
            "The mitochondria is the powerhouse of the cell",
            "Photosynthesis converts light energy to chemical energy",
        ]
        m1 = small_provider.embed([contents[0]])[0]
        m2 = _blend(small_provider, [(0.9, contents[0]), (0.44, contents[1])])
        id_m1, _id_m2 = _append_memories(small_store, "alpha", m1, contents, [m1, m2])

        retriever = Layer6Retriever(
            small_provider,
            small_store,
            SpreadingConfig(edge_threshold=0.5),
            k=2,
            placement_config=_FORCED_RETENTION,
        )
        pair = _pair(contents[0])
        retriever(pair)

        first = retriever._adjacency_for("alpha")
        second = retriever._adjacency_for("alpha")
        assert first is second
        assert retriever._adjacency_cache["alpha"] is first
        # Edge present with the hand-built weight.
        assert first[id_m1][_id_m2] == pytest.approx(0.9, abs=1e-2)

    def test_empty_room_adjacency_empty(
        self, small_store: MemoryStore, small_provider: FakeEmbedder
    ) -> None:
        """Unknown room derives an empty (cached) adjacency."""
        retriever = Layer6Retriever(small_provider, small_store)
        assert retriever._adjacency_for("ghost") == {}
        assert retriever._adjacency_cache["ghost"] == {}


# ---------------------------------------------------------------------------
# Empty context
# ---------------------------------------------------------------------------


class TestEmptyCases:
    """Empty seeds -> base result unchanged, last_spreads empty."""

    def test_empty_store(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """Empty store -> empty list, empty last_spreads."""
        retriever = Layer6Retriever(provider, store)
        hits = retriever(_pair("anything at all"))
        assert hits == []
        assert retriever.last_spreads == {}

    def test_scope_unknown_room(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Scoped call on a nonexistent room -> empty, empty last_spreads."""
        retriever = Layer6Retriever(provider, store, k=5)
        scope: Scope = {"room_id": "ghost"}
        hits = retriever(_pair("anything at all"), scope=scope)
        assert hits == []
        assert retriever.last_spreads == {}


# ---------------------------------------------------------------------------
# RetrievalCallable protocol
# ---------------------------------------------------------------------------


class TestRetrievalCallableProtocol:
    """Layer6Retriever conforms to RetrievalCallable."""

    def test_is_callable(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """Layer6Retriever can be used as RetrievalCallable."""
        retriever = Layer6Retriever(provider, store, k=5)
        assert callable(retriever)

    def test_returns_list_of_hits(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """Return value is a list of Hit dicts with correct fields."""
        retriever = Layer6Retriever(provider, store, k=5)
        hits = retriever(_pair("cell biology", "biology"))
        assert isinstance(hits, list)
        for hit in hits:
            assert isinstance(hit.memory_id, str)
            assert isinstance(hit.score, float)
            assert isinstance(hit.rank, int)


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------


class TestProperties:
    """Layer6Retriever exposes required properties."""

    def test_model_id(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """model_id returns the provider model id."""
        retriever = Layer6Retriever(provider, store)
        assert retriever.model_id == "fake"

    def test_provider_property(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """provider property returns the same instance."""
        retriever = Layer6Retriever(provider, store)
        assert retriever.provider is provider

    def test_store_property(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """store property returns the same instance."""
        retriever = Layer6Retriever(provider, store)
        assert retriever.store is store

    def test_config_property(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """config property returns the spreading config."""
        config = SpreadingConfig(spread_weight=0.5)
        retriever = Layer6Retriever(provider, store, config)
        assert retriever.config is config

    def test_default_config(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """Default SpreadingConfig is used when None passed."""
        retriever = Layer6Retriever(provider, store)
        assert retriever.config.edge_threshold == 0.70
        assert retriever.config.max_hops == 2

    def test_base_property(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """base property returns the wrapped Layer 5 retriever."""
        retriever = Layer6Retriever(provider, store)
        assert isinstance(retriever.base, Layer5Retriever)
        assert isinstance(retriever.base.base, Layer4Retriever)


# ---------------------------------------------------------------------------
# Routing latency forwarding
# ---------------------------------------------------------------------------


class TestRoutingLatency:
    """routing_seconds forwarded from the wrapped chain."""

    def test_routing_seconds_forwarded(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """routing_seconds reflects Layer 4 routing time."""
        retriever = Layer6Retriever(provider, store, k=5)
        retriever.reset_routing_seconds()

        retriever(_pair("cell biology", "biology"))
        retriever(_pair("cell biology", "biology"))

        assert retriever.routing_seconds > 0.0
        assert retriever.routing_seconds == retriever.base.base.routing_seconds

    def test_reset_routing_seconds(
        self, store: MemoryStore, provider: FakeEmbedder
    ) -> None:
        """reset_routing_seconds zeroes the forwarded accumulator."""
        retriever = Layer6Retriever(provider, store, k=5)
        retriever.base.base.routing_seconds = 1.5
        retriever.reset_routing_seconds()
        assert retriever.routing_seconds == 0.0


# ---------------------------------------------------------------------------
# K override
# ---------------------------------------------------------------------------


def _ingest_texts(
    store: MemoryStore,
    provider: FakeEmbedder,
    contents: list[str],
    room_id: str = "eval",
) -> list[str]:
    """Ingest FakeEmbedder-embedded memories (room centroid = first text)."""
    embeddings = provider.embed(contents)
    return _append_memories(store, room_id, embeddings[0], contents, embeddings)


class TestKOverride:
    """Default k and per-call k override (base-hit portion respects k)."""

    def test_default_k(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """Constructor k bounds the base-hit portion."""
        _ingest_texts(
            store,
            provider,
            [
                "The mitochondria is the powerhouse of the cell",
                "Photosynthesis converts light energy to chemical energy",
            ],
        )
        retriever = Layer6Retriever(provider, store, k=1)
        hits = retriever(
            _pair("The mitochondria is the powerhouse of the cell", "mitochondria")
        )
        assert len(hits) <= 1

    def test_per_call_k(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """Per-call k overrides constructor k."""
        _ingest_texts(
            store,
            provider,
            [
                "The mitochondria is the powerhouse of the cell",
                "Photosynthesis converts light energy to chemical energy",
            ],
        )
        retriever = Layer6Retriever(provider, store, k=1)
        hits = retriever(
            _pair("The mitochondria is the powerhouse of the cell", "mitochondria"),
            k=5,
        )
        assert 1 <= len(hits) <= 5


# ---------------------------------------------------------------------------
# batch_eval integration
# ---------------------------------------------------------------------------


class TestBatchEvalIntegration:
    """Layer6Retriever works with batch_eval."""

    def test_batch_eval_runs(self, store: MemoryStore, provider: FakeEmbedder) -> None:
        """batch_eval completes and returns a valid report."""
        retriever = Layer6Retriever(provider, store, k=5)

        pairs: list[QAPair] = [
            _pair("mitochondria", "powerhouse"),
            _pair("photosynthesis", "light energy"),
        ]

        report = batch_eval(pairs, retriever, k=5)
        assert isinstance(report, MetricReport)
        assert len(report.timings) == 2
        # Routing seconds forwarded from the wrapped chain.
        assert retriever.routing_seconds > 0.0


# ---------------------------------------------------------------------------
# Runner integration
# ---------------------------------------------------------------------------


class TestRunnerIntegration:
    """Layer6Retriever is registered in the runner."""

    def test_layer6_in_runner_registry(self) -> None:
        """Layer6Retriever is registered under 'layer6'."""
        from eval.run_eval import _VARIANT_REGISTRY

        assert "layer6" in _VARIANT_REGISTRY
        assert _VARIANT_REGISTRY["layer6"] is Layer6Retriever

    def test_runner_writes_layer6_row(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Full CLI run with --variant layer6 writes a results row."""
        import eval.run_eval as runner_mod
        from eval.run_eval import main

        results_path = tmp_path / "RESULTS.md"
        monkeypatch.setattr(runner_mod, "RESULTS_PATH", results_path)

        # Corpus (no ? or hyphens in content or ids).
        corpus = [
            {
                "id": "docalpha",
                "content": "The mitochondria is the powerhouse of the cell",
            },
            {
                "id": "docbeta",
                "content": "Photosynthesis converts light energy to chemical energy",
            },
        ]
        corpus_path = tmp_path / "corpus.json"
        corpus_path.write_text(json.dumps(corpus), encoding="utf-8")

        # QA pairs (queries without ? or hyphens).
        qa = [
            {
                "question": "The mitochondria is the powerhouse of the cell",
                "gold_answer": "mitochondria",
                "source_chunk_ids": ["docalpha"],
                "ability_tag": "information_extraction",
                "answer_model_family": "any",
            },
        ]
        qa_path = tmp_path / "qa.json"
        qa_path.write_text(json.dumps(qa), encoding="utf-8")

        exit_code = main(
            [
                "--model",
                "fake",
                "--variant",
                "layer6",
                "--dataset",
                str(qa_path),
                "--corpus",
                str(corpus_path),
            ]
        )

        assert exit_code == 0
        assert results_path.exists()

        content = results_path.read_text(encoding="utf-8")
        assert "recall@k" in content

        # Data row with layer6 variant.
        data_rows = [
            line
            for line in content.strip().splitlines()
            if line.startswith("|") and "recall" not in line and "----" not in line
        ]
        assert len(data_rows) == 1
        assert "| layer6 " in data_rows[0]


# ---------------------------------------------------------------------------
# SpreadBreakdown TypedDict
# ---------------------------------------------------------------------------


class TestSpreadBreakdown:
    """SpreadBreakdown structure."""

    def test_breakdown_fields(self) -> None:
        """SpreadBreakdown has all required fields."""
        breakdown = SpreadBreakdown(
            spread=0.19,
            seeds={"1": 0.07, "2": 0.12},
            hops=1,
            total=0.19,
        )
        assert breakdown.spread == pytest.approx(0.19)
        assert breakdown.seeds["1"] == pytest.approx(0.07)
        assert breakdown.seeds["2"] == pytest.approx(0.12)
        assert breakdown.hops == 1
        assert breakdown.total == pytest.approx(0.19)
