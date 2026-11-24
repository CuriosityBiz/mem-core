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

Exit codes: 0 all thresholds pass; 1 any threshold fails; 2 argument error.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from eval.fake_embedder import FakeEmbedder
from eval.metrics import DEFAULT_K, recall_at_k
from eval.room import Room
from eval.spatial_store import MemoryStore
from tantu_core.ports import EmbeddingProvider
from tantu_core.types import Hit, Memory, Scope

# -- Thresholds: pinned before the first measured run ----------------------

DIM = 384

# -- Thresholds: pinned before the first measured run ----------------------

DEFAULT_ROOM_SIZES: tuple[int, ...] = (100, 500, 2000, 5000)
"""Room-size ladder (small to personal-scale room subsets)."""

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
    "exact_scan": {100: 60.0, 500: 150.0, 2000: 450.0, 5000: 1200.0},
    "vec0": {100: 20.0, 500: 40.0, 2000: 120.0, 5000: 300.0},
    "lexical": {100: 20.0, 500: 40.0, 2000: 120.0, 5000: 300.0},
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
                    valid_from=now,
                    valid_to=None,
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

    backend: str       # "vec0" | "exact_scan" | "lexical"
    room_size: int
    k: int
    queries: int
    recall: float
    recall_diff: float | None        # vec0 vs exact scan recall gap
    rank_agreement: float | None     # fraction of identical top-k lists
    mean_ms: float
    p95_ms: float
# fmt: on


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
) -> list[BenchRow]:
    """Benchmark one room across vec0, exact scan, and pinned lexical.

    Each query is the exact content of a target memory; vec0 and exact
    scan are timed with recall@k / rank agreement measured, FTS5 timed
    as the pinned reference (Section 7 gate 1).  Row p95 = worst query
    p95; recall/agreement averaged over queries.
    """
    scope: Scope = {"room_id": fixture.room_id}
    recalls: dict[str, list[float]] = {"vec0": [], "exact_scan": [], "lexical": []}
    agreements: list[bool] = []
    means: dict[str, list[float]] = {b: [] for b in recalls}
    p95s: dict[str, list[float]] = {b: [] for b in recalls}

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
        for backend, (mean, p95) in measurements.items():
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

    n = len(recalls["vec0"])
    avg = {b: sum(v) / n for b, v in recalls.items()}
    m = {b: sum(v) / n for b, v in means.items()}
    p = {b: max(v) for b, v in p95s.items()}
    # fmt: off
    return [
        BenchRow("exact_scan", fixture.size, k, n, avg["exact_scan"], None, None,
                 m["exact_scan"], p["exact_scan"]),
        BenchRow("vec0", fixture.size, k, n, avg["vec0"],
                 avg["vec0"] - avg["exact_scan"], sum(agreements) / n,
                 m["vec0"], p["vec0"]),
        BenchRow("lexical", fixture.size, k, n, avg["lexical"], None, None,
                 m["lexical"], p["lexical"]),
    ]
    # fmt: on


def row_ok(row: BenchRow) -> bool:
    """Evaluate *row* against the pinned thresholds.

    vec0 rows must satisfy recall-diff, rank-agreement, and latency
    budgets; exact-scan/lexical rows only latency (FTS5 side pinned —
    only the vector backend varies).
    """
    ok = row.p95_ms <= _budget_for(row.backend, row.room_size)
    if row.backend == "vec0":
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
        description="Tantu vector gate-2 benchmark (vec0 vs exact scan)",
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
    args = parser.parse_args(argv)

    if (
        args.repeats < 1
        or args.queries_per_room < 1
        or args.k < 1
        or any(s < 1 for s in args.sizes)
    ):
        parser.error("sizes, queries-per-room, repeats and k must be >= 1")

    provider: EmbeddingProvider = FakeEmbedder(dim=DIM)
    store = MemoryStore()
    try:
        write_preamble(args.results)  # thresholds on record BEFORE any run

        fixture = build_fixture(store, provider, tuple(args.sizes))
        rows: list[BenchRow] = []
        for size in args.sizes:
            rows.extend(
                bench_room(
                    store,
                    provider,
                    fixture.rooms[size],
                    k=args.k,
                    queries_per_room=args.queries_per_room,
                    repeats=args.repeats,
                )
            )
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
