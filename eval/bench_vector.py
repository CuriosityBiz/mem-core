"""Vector gate-2 benchmark (PLAN.md segment 0.15).

Compares the sqlite-vec vec0 KNN path against the pure-SQL exact-scan
fallback (and the pinned FTS5 lexical reference) at fixture room sizes,
per docs/vector-backend-comparison.md Section 7.1-7.2:

* recall@k of each backend against deterministic synthetic ground truth
  (exact-content queries, the target memory should rank top-k);
* rank agreement between vec0 and exact scan — sqlite-vec 0.1.9 is
  brute force, so rankings **must be identical**; any gap signals a
  bench bug, not an engine property;
* per-room scan latency (mean/p95, ``time.monotonic``).

The Lance flat column (plan 2026-12-19 L4) mirrors the same room fixture
into a file-backed canonical store and queries the production
:class:`~mem_core.vector.lancedb_index.LanceDBIndex` over it — same
queries, same thresholds: flat Lance ≡ vec0 ≡ exact scan is a
bit-identity gate (RESULTS.md:411-413 precedent, 68/68).  ``--lance-ann
ivf_pq`` adds a report-only ANN column (measured recall, never
bit-identity — plan §3.3).  Both columns skip with a note when the
``lancedb`` extra is not installed.

Thresholds are named as module constants **before** the first measured
run and written into ``eval/RESULTS.md`` as a preamble block preceding
any measured row (auditable ordering; see :func:`write_preamble`).
They are starting guesses, calibrated in segment 0.16 on real data.

The FTS5 lexical side is pinned per Section 7 gate 1 — lexical rows are
the fixed reference; only the vector backend varies.

Offline only: the measured path uses the deterministic
:class:`~eval.fake_embedder.FakeEmbedder` — no network, no fastembed.

Usage::

    python -m eval.bench_vector
    python -m eval.bench_vector --sizes 100 500 --queries-per-room 3
    python -m eval.bench_vector --lance-ann ivf_pq

Exit codes: 0 all thresholds pass; 1 any threshold fails; 2 argument error.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import random
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from eval.fake_embedder import FakeEmbedder
from eval.metrics import DEFAULT_K, recall_at_k
from eval.room import Room
from eval.spatial_store import MemoryStore
from mem_core.config import VectorIndexConfig
from mem_core.ports import EmbeddingProvider
from mem_core.storage.relational_store import RelationalStore
from mem_core.types import Hit, Memory, Scope
from mem_core.vector.factory import build_vector_index

if TYPE_CHECKING:
    from mem_core.vector.lancedb_index import LanceDBIndex

# -- Thresholds: pinned before the first measured run ----------------------

DIM = 384

# -- Thresholds: pinned before the first measured run ----------------------

DEFAULT_ROOM_SIZES: tuple[int, ...] = (100, 500, 2000, 5000, 10_000, 100_000)
"""Room-size ladder (small to personal-scale, plus the scale-stage tiers).

10k and 100k are the two tier sizes of plan §9; their rows are the same
fixture bench continued past the personal scale, not a tier gate.
"""

DEFAULT_QUERIES_PER_ROOM: int = 5
"""Number of timed queries per benchmarked room."""

DEFAULT_REPEATS: int = 5
"""Timed repetitions per backend per query (after one warmup call)."""

RECALL_DIFF_THRESHOLD: float = 0.0
"""Max allowed |recall@k| gap between vec0 and exact scan.

sqlite-vec 0.1.9 is brute force, so recall must be identical; any gap
> 0.0 indicates a bench bug and fails the gate.
"""

RANK_AGREEMENT_THRESHOLD: float = 1.0
"""Minimum fraction of queries with identical vec0/exact-scan top-k."""

P95_LATENCY_BUDGET_MS: dict[str, dict[int, float]] = {
    "exact_scan": {
        100: 60.0,
        500: 150.0,
        2000: 450.0,
        5000: 1200.0,
        10_000: 2400.0,
        100_000: 24_000.0,
    },
    "vec0": {
        100: 20.0,
        500: 40.0,
        2000: 120.0,
        5000: 300.0,
        10_000: 600.0,
        100_000: 6000.0,
    },
    "lexical": {
        100: 20.0,
        500: 40.0,
        2000: 120.0,
        5000: 300.0,
        10_000: 600.0,
        100_000: 6000.0,
    },
    # Lance columns (plan 2026-12-19 L4), pinned from the gate-3 probe
    # (RESULTS.md:411-421): lancedb flat ran 26.0 ms/q at 20k rows (1024d
    # random vectors) vs sqlite-vec 14.8 ms/q — ~1.75x the vec0 cost — so
    # the vec0 budgets x2 headroom, scaled down for the 384d ladder.
    # lance_ivf_pq shares the flat budget: below LanceDB's small-index
    # threshold the index stays unbuilt and falls back to flat; above it
    # the ANN leg is quality-gated — its recall is reported, never gated
    # (plan §3.3), so only the latency budget applies.
    # The 10k/100k entries are the §9 scale tiers (S3/S4-lite): a linear
    # continuation of the 5k row, so the ladder is complete — NOT a latency
    # rule pre-registered for the tiers (scout item 11).
    "lance_flat": {
        100: 40.0,
        500: 80.0,
        2000: 240.0,
        5000: 600.0,
        10_000: 1200.0,
        100_000: 12_000.0,
    },
    "lance_ivf_pq": {
        100: 40.0,
        500: 80.0,
        2000: 240.0,
        5000: 600.0,
        10_000: 1200.0,
        100_000: 12_000.0,
    },
}
"""Per-room-size p95 latency budget (ms) per backend.

Pre-calibration guesses from a dev-machine probe (exact scan ~70 µs/
memory: pure-Python cosine registered as an SQL function, evaluated
twice per row); calibrated in 0.16 with real sizes.  Sizes not listed
use :data:`DEFAULT_P95_BUDGET_MS`.
"""

DEFAULT_P95_BUDGET_MS: float = 2000.0
"""Fallback p95 budget (ms) for room sizes absent from the ladder."""

RESULTS_PATH: Path = Path(__file__).parent / "RESULTS.md"
"""Path to the append-only results file."""

_PREAMBLE_MARKER = "<!-- bench-vector: thresholds pinned before first measured run -->"
"""Audit marker proving the threshold block precedes all measured rows."""

_BENCH_RESULTS_HEADER = (
    "| date | backend | room_size | k | queries | recall@k "
    "| recall_diff_vs_exact | rank_agreement | mean_ms | p95_ms | ok |\n"
    "|------|---------|-----------|---|---------|----------|"
    "----------------------|----------------|---------|--------|-----|\n"
)

# -- Deterministic synthetic fixtures (offline) -----------------------------

_FIXTURE_SEED: int = 42
"""Fixed seed so fixtures are reproducible across runs and processes."""

_WORDS: tuple[str, ...] = (
    "alpha",
    "bravo",
    "charlie",
    "delta",
    "echo",
    "foxtrot",
    "golf",
    "hotel",
    "india",
    "juliet",
    "kilo",
    "lima",
    "mike",
    "november",
    "oscar",
    "papa",
    "quebec",
    "romeo",
    "sierra",
    "tango",
    "uniform",
    "victor",
    "whiskey",
    "xray",
)
"""Word pool for synthetic contents (alphanumeric, FTS5-MATCH-safe)."""


@dataclass(frozen=True)
class RoomFixture:
    """A benchmarked room with deterministic contents and memory ids."""

    room_id: str
    size: int
    contents: tuple[str, ...]
    memory_ids: tuple[str, ...]


@dataclass(frozen=True)
class BenchmarkFixture:
    """All benchmarked rooms, keyed by room size."""

    rooms: dict[int, RoomFixture]


def _make_content(room_id: str, idx: int) -> str:
    """Deterministic synthetic content for one memory."""
    rng = random.Random(f"{_FIXTURE_SEED}:{room_id}:{idx}")
    filler = " ".join(rng.choice(_WORDS) for _ in range(8))
    return f"room{room_id} doc{idx} {filler}"


def build_fixture(
    store: MemoryStore,
    provider: EmbeddingProvider,
    room_sizes: tuple[int, ...],
) -> BenchmarkFixture:
    """Build the deterministic fixture: one room per size, synthetic
    memories, ground-truth store ids.  Caller owns and closes *store*.
    """
    rooms: dict[int, RoomFixture] = {}
    now = datetime.now(UTC).isoformat()
    with store.tx():
        for size in room_sizes:
            room_id = f"bench-{size}"
            room = Room(
                room_id=room_id,
                name=f"Bench room {size}",
                centroid=None,
                entry_memory_id=None,
                visit_count=0,
                last_visited=None,
            )
            store.upsert_room(room)
            contents: list[str] = []
            ids: list[str] = []
            for idx in range(size):
                content = _make_content(room_id, idx)
                mem = Memory(
                    memory_id=f"bench:{room_id}:{idx}",
                    project="",
                    topic_id="",
                    content=content,
                    embedding=provider.embed([content])[0],
                    idempotency_key=f"bench:{room_id}:{idx}",
                    embedding_model_id="",
                    importance=1.0,
                    event_from=now,
                    event_to=None,
                    created_at=now,
                    source_uri=None,
                    span="0-0",
                    observed_at=now,
                    category=None,
                    subcategory=None,
                    room_id=room_id,
                )
                ids.append(store.append_memory(mem))
                contents.append(content)
            rooms[size] = RoomFixture(
                room_id=room_id,
                size=size,
                contents=tuple(contents),
                memory_ids=tuple(ids),
            )
    return BenchmarkFixture(rooms=rooms)


def _query_indices(size: int, queries_per_room: int) -> list[int]:
    """Deterministic query positions spread across a room."""
    return list(range(0, size, max(1, size // queries_per_room)))[:queries_per_room]


# -- Latency measurement ----------------------------------------------------


def _measure_latency(
    fn: Callable[..., list[Hit]], *args: object, repeats: int, **kwargs: object
) -> tuple[float, float]:
    """Mean and p95 latency (ms) of *fn* over *repeats* timed calls.

    One untimed warmup (discarded), ``time.monotonic``.  Tests assert
    shape only — never the wall-clock values themselves.
    """
    fn(*args, **kwargs)  # warmup (discarded)
    samples: list[float] = []
    for _ in range(repeats):
        start = time.monotonic()
        fn(*args, **kwargs)
        samples.append((time.monotonic() - start) * 1000.0)
    samples.sort()
    p95_idx = max(0, -(-len(samples) * 95 // 100) - 1)
    return sum(samples) / len(samples), samples[p95_idx]


# -- Benchmark execution ----------------------------------------------------


# fmt: off
@dataclass(frozen=True)
class BenchRow:
    """One measured row of the gate-2 comparison (backend x room size)."""

    backend: str       # "vec0" | "exact_scan" | "lexical" | "lance_*"
    room_size: int
    k: int
    queries: int
    recall: float
    recall_diff: float | None        # vs exact-scan recall gap
    rank_agreement: float | None     # identical top-k fraction vs exact scan
    mean_ms: float
    p95_ms: float
# fmt: on


@dataclass(frozen=True)
class LanceRoom:
    """File-backed canonical store + Lance legs for one bench room.

    The room's memories are mirrored into a canonical SQLite file (same
    ids, contents, embeddings as the spatial fixture) and the production
    Lance vector leg is built over it, so the Lance rows query the same
    candidate set the vec0/exact-scan rows do.  ``ann`` is present only
    with ``--lance-ann ivf_pq`` (separate derived directory — the ANN
    build mode is fixed per :class:`~mem_core.vector.lancedb_index.LanceDBIndex`).
    """

    directory: Path
    store: RelationalStore
    flat: LanceDBIndex
    ann: LanceDBIndex | None = None

    def close(self) -> None:
        """Close every handle and remove the derived directory."""
        import shutil

        for index in (self.flat, self.ann):
            if index is not None:
                index.close()
        self.store.close()
        shutil.rmtree(self.directory, ignore_errors=True)


def build_lance_room(
    fixture: RoomFixture,
    provider: EmbeddingProvider,
    *,
    dim: int,
    directory: Path,
    ann: str = "none",
) -> LanceRoom:
    """Mirror *fixture* into a canonical store with Lance legs.

    Writes through the shared production ingestion path
    (:func:`eval.adapter_longmemeval.append_records` — canonical append +
    ``index_memory``), then builds the flat leg (``ann="none"``, bit-identity
    gate) and optionally the IVF_PQ leg (report-only).
    """
    from eval.adapter_longmemeval import append_records

    directory.mkdir(parents=True, exist_ok=True)
    core_db = directory / "core.db"
    store = RelationalStore(core_db)
    asyncio.run(store.upsert_topic("bench", "bench", "Bench"))
    flat = build_vector_index(
        core_db,
        dim=dim,
        config=VectorIndexConfig(
            store="lance",
            backend="lancedb",
            lancedb_ann="none",
            lancedb_path=str(directory / "flat.lancedb"),
        ),
    )
    ann_index: LanceDBIndex | None = None
    if ann == "ivf_pq":
        ann_index = build_vector_index(
            core_db,
            dim=dim,
            config=VectorIndexConfig(
                store="lance",
                backend="lancedb",
                lancedb_ann="ivf_pq",
                lancedb_path=str(directory / "ivf.lancedb"),
            ),
        )
    append_records(
        store,
        flat,
        provider,
        [
            {"id": memory_id, "content": content}
            for memory_id, content in zip(fixture.memory_ids, fixture.contents)
        ],
        id_prefix="",
        project="bench",
        topic_id="bench",
        model_id="fake",
    )
    return LanceRoom(directory=directory, store=store, flat=flat, ann=ann_index)


def _lance_search_fn(index: LanceDBIndex, k: int) -> Callable[..., list[Hit]]:
    """Sync callable bridging one Lance query (async port → bench loop)."""

    def run(query_emb: list[float]) -> list[Hit]:
        return asyncio.run(index.search(query_emb, k=k, scope=None))

    return run


def _budget_for(backend: str, room_size: int) -> float:
    """p95 latency budget (ms) for *backend* at *room_size*."""
    budgets = P95_LATENCY_BUDGET_MS.get(backend, {})
    return budgets.get(room_size, DEFAULT_P95_BUDGET_MS)


def bench_room(
    store: MemoryStore,
    provider: EmbeddingProvider,
    fixture: RoomFixture,
    *,
    k: int,
    queries_per_room: int,
    repeats: int,
    lance: LanceRoom | None = None,
) -> list[BenchRow]:
    """Benchmark one room across vec0, exact scan, pinned lexical, and Lance.

    Each query is the exact content of a target memory; vec0, exact scan,
    and (when *lance* is given) the Lance flat leg are timed with recall@k /
    rank agreement measured against the exact-scan reference, FTS5 timed
    as the pinned reference (Section 7 gate 1).  With ``lance.ann`` present,
    the IVF_PQ leg is measured the same way but gated on latency only —
    its recall is report-only (plan §3.3).  Row p95 = worst query p95;
    recall/agreement averaged over queries.
    """
    scope: Scope = {"room_id": fixture.room_id}
    recalls: dict[str, list[float]] = {"vec0": [], "exact_scan": [], "lexical": []}
    agreements: list[bool] = []
    means: dict[str, list[float]] = {b: [] for b in recalls}
    p95s: dict[str, list[float]] = {b: [] for b in recalls}
    # Lance legs (optional): tracked separately — lance_flat carries the
    # vec0-style identity gates, lance_ivf_pq is report-only.
    l_recalls: list[float] = []
    l_agreements: list[bool] = []
    l_means: list[float] = []
    l_p95s: list[float] = []
    i_recalls: list[float] = []
    i_agreements: list[bool] = []
    i_means: list[float] = []
    i_p95s: list[float] = []

    # Quote the lexical query as an FTS5 phrase: contents contain hyphenated
    # tokens ("roombench-12") raw MATCH would parse as the NOT operator.
    for idx in _query_indices(fixture.size, queries_per_room):
        content = fixture.contents[idx]
        relevant = {fixture.memory_ids[idx]}
        query_emb = provider.embed([content])[0]
        lex_query = f'"{content}"'

        measurements = {
            "vec0": _measure_latency(
                store.search_vectors, query_emb, k=k, scope=scope, repeats=repeats
            ),
            "exact_scan": _measure_latency(
                store.search_vectors_exact_scan,
                query_emb,
                k=k,
                scope=scope,
                repeats=repeats,
            ),
            "lexical": _measure_latency(
                store.search_lexical, lex_query, k=k, scope=scope, repeats=repeats
            ),
        }
        if lance is not None:
            measurements["lance_flat"] = _measure_latency(
                _lance_search_fn(lance.flat, k), query_emb, repeats=repeats
            )
            if lance.ann is not None:
                measurements["lance_ivf_pq"] = _measure_latency(
                    _lance_search_fn(lance.ann, k), query_emb, repeats=repeats
                )
        for backend, (mean, p95) in measurements.items():
            if backend == "lance_flat":
                l_means.append(mean)
                l_p95s.append(p95)
            elif backend == "lance_ivf_pq":
                i_means.append(mean)
                i_p95s.append(p95)
            else:
                means[backend].append(mean)
                p95s[backend].append(p95)

        # Timed calls consumed their warmups; plain calls supply hits.
        vec0_hits = store.search_vectors(query_emb, k=k, scope=scope)
        exact_hits = store.search_vectors_exact_scan(query_emb, k=k, scope=scope)
        lex_hits = store.search_lexical(lex_query, k=k, scope=scope)

        recalls["vec0"].append(recall_at_k(vec0_hits, relevant, k=k))
        recalls["exact_scan"].append(recall_at_k(exact_hits, relevant, k=k))
        recalls["lexical"].append(recall_at_k(lex_hits, relevant, k=k))
        agreements.append(
            [h.memory_id for h in vec0_hits][:k]
            == [h.memory_id for h in exact_hits][:k]
        )

        if lance is not None:
            flat_hits = asyncio.run(lance.flat.search(query_emb, k=k, scope=None))
            l_recalls.append(recall_at_k(flat_hits, relevant, k=k))
            l_agreements.append(
                [h.memory_id for h in flat_hits][:k]
                == [h.memory_id for h in exact_hits][:k]
            )
            if lance.ann is not None:
                ivf_hits = asyncio.run(lance.ann.search(query_emb, k=k, scope=None))
                i_recalls.append(recall_at_k(ivf_hits, relevant, k=k))
                i_agreements.append(
                    [h.memory_id for h in ivf_hits][:k]
                    == [h.memory_id for h in exact_hits][:k]
                )

    n = len(recalls["vec0"])
    avg = {b: sum(v) / n for b, v in recalls.items()}
    m = {b: sum(v) / n for b, v in means.items()}
    p = {b: max(v) for b, v in p95s.items()}
    # fmt: off
    rows = [
        BenchRow("exact_scan", fixture.size, k, n, avg["exact_scan"], None, None,
                 m["exact_scan"], p["exact_scan"]),
        BenchRow("vec0", fixture.size, k, n, avg["vec0"],
                 avg["vec0"] - avg["exact_scan"], sum(agreements) / n,
                 m["vec0"], p["vec0"]),
        BenchRow("lexical", fixture.size, k, n, avg["lexical"], None, None,
                 m["lexical"], p["lexical"]),
    ]
    if lance is not None:
        rows.append(
            BenchRow("lance_flat", fixture.size, k, n, sum(l_recalls) / n,
                     sum(l_recalls) / n - avg["exact_scan"],
                     sum(l_agreements) / n,
                     sum(l_means) / n, max(l_p95s)),
        )
        if lance.ann is not None:
            rows.append(
                BenchRow("lance_ivf_pq", fixture.size, k, n, sum(i_recalls) / n,
                         sum(i_recalls) / n - avg["exact_scan"],
                         sum(i_agreements) / n,
                         sum(i_means) / n, max(i_p95s)),
            )
    return rows
    # fmt: on


def row_ok(row: BenchRow) -> bool:
    """Evaluate *row* against the pinned thresholds.

    vec0 and lance_flat rows must satisfy recall-diff, rank-agreement, and
    latency budgets (flat Lance ≡ vec0 ≡ exact scan is a bit-identity gate,
    plan §3.3); exact-scan/lexical rows only latency (FTS5 side pinned —
    only the vector backend varies).  lance_ivf_pq is quality-gated:
    recall/agreement are reported, never asserted; only the latency budget
    applies.
    """
    ok = row.p95_ms <= _budget_for(row.backend, row.room_size)
    if row.backend in ("vec0", "lance_flat"):
        assert row.recall_diff is not None
        assert row.rank_agreement is not None
        ok = (
            ok
            and abs(row.recall_diff) <= RECALL_DIFF_THRESHOLD
            and row.rank_agreement >= RANK_AGREEMENT_THRESHOLD
        )
    return ok


# -- RESULTS.md writing (append-only; preamble precedes measured rows) ------


def _threshold_block() -> str:
    """Render the pinned-threshold preamble block."""
    lines = []
    for backend, sizes in P95_LATENCY_BUDGET_MS.items():
        per_size = ", ".join(
            f"{size}->{budget:g}ms" for size, budget in sorted(sizes.items())
        )
        lines.append(f"{backend}: {per_size}")
    return (
        f"{_PREAMBLE_MARKER}\n"
        "\n"
        "## Vector gate-2 benchmark (segment 0.15)\n"
        "\n"
        "Thresholds — constants in `eval/bench_vector.py`, pinned **before**\n"
        "the first measured run (guesses pending 0.16 calibration):\n"
        "\n"
        f"- recall@k gap (vec0 vs exact scan): abs diff ≤ {RECALL_DIFF_THRESHOLD:.4f} "
        "(sqlite-vec 0.1.9 is brute force; any gap signals a bench bug)\n"
        f"- rank agreement (vec0 vs exact scan, identical top-k): "
        f"≥ {RANK_AGREEMENT_THRESHOLD:.4f}\n"
        f"- per-room p95 latency budgets (ms): {'; '.join(lines)}\n"
        f"- fallback budget for unlisted room sizes: {DEFAULT_P95_BUDGET_MS:g}ms\n"
        "\n"
        "FTS5 side pinned (vector-backend-comparison.md §7 gate 1): lexical\n"
        "rows are the fixed reference; only the vector backend varies.\n"
        "\n" + _BENCH_RESULTS_HEADER
    )


def write_preamble(path: Path) -> None:
    """Ensure the threshold preamble block exists in *path*.

    Creates the file with the block when missing; when the file exists
    without the marker (e.g. run_eval created it first) the block is
    appended — existing content never rewritten.  Idempotent.
    """
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    if _PREAMBLE_MARKER in existing:
        return
    block = _threshold_block()
    if existing and not existing.endswith("\n"):
        block = "\n" + block
    with open(path, "a", encoding="utf-8") as f:
        f.write(block)


def append_rows(path: Path, rows: list[BenchRow]) -> None:
    """Append measured rows to *path* (append-only invariant).

    *path* must already carry the threshold preamble.
    """
    lines = []
    for row in rows:
        diff = "-" if row.recall_diff is None else f"{row.recall_diff:+.4f}"
        agreement = "-" if row.rank_agreement is None else f"{row.rank_agreement:.4f}"
        verdict = "PASS" if row_ok(row) else "FAIL"
        lines.append(
            f"| {datetime.now(UTC).isoformat()} "
            f"| {row.backend} "
            f"| {row.room_size} "
            f"| {row.k} "
            f"| {row.queries} "
            f"| {row.recall:.4f} "
            f"| {diff} "
            f"| {agreement} "
            f"| {row.mean_ms:.3f} "
            f"| {row.p95_ms:.3f} "
            f"| {verdict} |"
        )
    with open(path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# -- CLI --------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """CLI entry point (``python -m eval.bench_vector``).

    Writes the threshold preamble before any measurement, then appends
    one row per backend and room size.  Returns 0 if every row passes
    the pinned thresholds, 1 otherwise, 2 on argument errors.
    """
    parser = argparse.ArgumentParser(
        description="MemCore vector gate-2 benchmark (vec0 vs exact scan)",
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=list(DEFAULT_ROOM_SIZES),
        help="Room-size ladder (default: %(default)s)",
    )
    parser.add_argument(
        "--queries-per-room",
        type=int,
        default=DEFAULT_QUERIES_PER_ROOM,
        help="Queries per room (default: %(default)s)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help="Timed repetitions per query (default: %(default)s)",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_K,
        help="Top-k for recall@k (default: %(default)s)",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=RESULTS_PATH,
        help="Results file (default: eval/RESULTS.md)",
    )
    parser.add_argument(
        "--lance-ann",
        choices=("none", "ivf_pq"),
        default="none",
        help=(
            "Lance ANN build mode for the optional report-only column "
            "(default: none — flat only). 'ivf_pq' adds a lance_ivf_pq "
            "row: measured recall vs flat, never bit-identity (plan §3.3)."
        ),
    )
    args = parser.parse_args(argv)

    if (
        args.repeats < 1
        or args.queries_per_room < 1
        or args.k < 1
        or any(s < 1 for s in args.sizes)
    ):
        parser.error("sizes, queries-per-room, repeats and k must be >= 1")

    lance_available = importlib.util.find_spec("lancedb") is not None
    if not lance_available:
        print(
            "note: lancedb extra not installed — Lance columns skipped "
            "(uv sync --extra lancedb)"
        )

    provider: EmbeddingProvider = FakeEmbedder(dim=DIM)
    store = MemoryStore()
    try:
        write_preamble(args.results)  # thresholds on record BEFORE any run

        fixture = build_fixture(store, provider, tuple(args.sizes))
        rows: list[BenchRow] = []
        lance_rooms: dict[int, LanceRoom] = {}
        with tempfile.TemporaryDirectory(prefix="bench_vector_lance_") as lance_tmp:
            try:
                for size in args.sizes:
                    lance_room: LanceRoom | None = None
                    if lance_available:
                        lance_room = build_lance_room(
                            fixture.rooms[size],
                            provider,
                            dim=DIM,
                            directory=Path(lance_tmp) / f"room-{size}",
                            ann=args.lance_ann,
                        )
                        lance_rooms[size] = lance_room
                    rows.extend(
                        bench_room(
                            store,
                            provider,
                            fixture.rooms[size],
                            k=args.k,
                            queries_per_room=args.queries_per_room,
                            repeats=args.repeats,
                            lance=lance_room,
                        )
                    )
            finally:
                for lance_room in lance_rooms.values():
                    lance_room.close()
        append_rows(args.results, rows)

        for row in rows:
            print(
                f"{row.backend:>10} room={row.room_size:>5} "
                f"recall@{row.k}={row.recall:.4f} "
                f"p95={row.p95_ms:.1f}ms "
                f"{'PASS' if row_ok(row) else 'FAIL'}"
            )
        if any(not row_ok(row) for row in rows):
            print("gate: FAIL (row(s) below thresholds)")
            return 1
        print("gate: PASS")
        return 0
    finally:
        store.close()


if __name__ == "__main__":  # pragma: no cover — subprocess entry point
    sys.exit(main())
