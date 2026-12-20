"""L1 ANN bench — flat exact vs IVF_PQ recall and latency (plan 2026-12-19 §5 L1).

Produces the segment-report bench row for the LanceDB ANN config gate.
Synthetic data only: deterministic clustered vectors (fixed seeds, like
real embedding clusters), no network, no LLM.  The flat leg (``ann=none``,
``bypass_vector_index``) is the recall ground truth; the ANN leg
(``ann=ivf_pq``) reports measured recall@k against it — never bit-identity.

Caveats measured, not assumed:

* LanceDB IVF training is **not seeded** upstream, so recall jitters
  between index builds.  Each ANN row rebuilds the index ``--repeats``
  times and reports min/mean/max.
* ``nprobes`` is wired through the adapter but had **no measurable effect**
  on lancedb 0.42.1 (recall within build jitter for nprobes 1..256 at 1k
  rows); measured recall-vs-flat is the gate for this opt-in.  This bench
  therefore runs the engine default.
* Tables below LanceDB's small-index threshold keep the index unbuilt and
  fall back to flat, so both sizes here are above it.

Usage::

    python eval/bench_lancedb_ann.py
    python eval/bench_lancedb_ann.py --sizes 1000 5000 --queries 100

Exit codes: 0 completed; 2 argument error.
"""

from __future__ import annotations

import argparse
import asyncio
import platform
import random
import shutil
import statistics
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lancedb

from mem_core.config import VectorIndexConfig
from mem_core.storage.relational_store import RelationalStore
from mem_core.types import Memory
from mem_core.vector.factory import build_vector_index

DIM = 384
SEED = 20261219
QUERY_SEED = 20261220
CLUSTERS = 8
NOISE = 0.25
QUERY_NOISE = 0.1
K = 10
DEFAULT_SIZES: tuple[int, ...] = (1000, 5000)
DEFAULT_QUERIES: int = 100
DEFAULT_REPEATS: int = 3


@dataclass(frozen=True)
class BenchRow:
    """One measured flat-vs-ANN row at a given corpus size."""

    size: int
    mode: str
    recall_min: float
    recall_mean: float
    recall_max: float
    latency_mean_ms: float
    latency_p95_ms: float


def _corpus(n: int, n_queries: int) -> tuple[list[list[float]], list[list[float]]]:
    """Deterministic clustered rows and near-center queries (fixed seeds)."""
    rng = random.Random(SEED)
    centers = [[rng.gauss(0.0, 1.0) for _ in range(DIM)] for _ in range(CLUSTERS)]
    rows = [
        [center + rng.gauss(0.0, NOISE) for center in centers[i % CLUSTERS]]
        for i in range(n)
    ]
    qrng = random.Random(QUERY_SEED)
    queries = [
        [center + qrng.gauss(0.0, QUERY_NOISE) for center in centers[i % CLUSTERS]]
        for i in range(n_queries)
    ]
    return rows, queries


def _populate(store: RelationalStore, rows: list[list[float]]) -> None:
    """Append every deterministic row as a canonical memory."""

    async def run() -> None:
        await store.upsert_topic("topic", "project", "Topic")
        for i, vector in enumerate(rows):
            memory_id = f"m{i:05d}"
            await store.append(
                Memory(
                    memory_id=memory_id,
                    project="project",
                    topic_id="topic",
                    content=f"Verbatim content for {memory_id}.",
                    embedding=vector,
                    idempotency_key=memory_id,
                    embedding_model_id="fake",
                )
            )

    asyncio.run(run())


def _measure(
    index: Any, queries: list[list[float]], ground_truth: list[set[str]]
) -> tuple[float, list[float]]:
    """Recall@K against the flat truth plus per-query latencies in ms."""
    recalls: list[float] = []
    latencies: list[float] = []
    for query, truth in zip(queries, ground_truth, strict=True):
        start = time.perf_counter()
        hits = asyncio.run(index.search(query, k=K))
        latencies.append((time.perf_counter() - start) * 1000)
        ids = {hit.memory_id for hit in hits}
        recalls.append(len(ids & truth) / len(truth))
    return sum(recalls) / len(recalls), latencies


def _p95(latencies: list[float]) -> float:
    """95th percentile latency (nearest-rank)."""
    ordered = sorted(latencies)
    return ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]


def bench_size(size: int, n_queries: int, repeats: int, root: Path) -> list[BenchRow]:
    """Measure flat and IVF_PQ at one corpus size over shared canonical data."""
    rows, queries = _corpus(size, n_queries)
    flat_db = root / f"flat_{size}.db"
    ann_db = root / f"ann_{size}.db"
    flat_store = RelationalStore(flat_db)
    ann_store = RelationalStore(ann_db)
    _populate(flat_store, rows)
    _populate(ann_store, rows)

    # Flat leg: deterministic ground truth (exact scan behind bypass).
    flat = build_vector_index(
        flat_db,
        dim=DIM,
        config=VectorIndexConfig(backend="lancedb", lancedb_ann="none"),
    )
    ground_truth: list[set[str]] = []
    flat_latencies: list[float] = []
    for query in queries:
        start = time.perf_counter()
        hits = asyncio.run(flat.search(query, k=K))
        flat_latencies.append((time.perf_counter() - start) * 1000)
        ground_truth.append({hit.memory_id for hit in hits})
    flat.close()

    # ANN leg: fresh derived directory per repeat — IVF training is
    # unseeded, so every build is an independent recall sample.
    recalls: list[float] = []
    latencies: list[float] = []
    ann_lancedb = Path(str(ann_db) + ".lancedb")
    for _ in range(repeats):
        shutil.rmtree(ann_lancedb, ignore_errors=True)
        ann = build_vector_index(
            ann_db,
            dim=DIM,
            config=VectorIndexConfig(backend="lancedb", lancedb_ann="ivf_pq"),
        )
        recall, batch = _measure(ann, queries, ground_truth)
        recalls.append(recall)
        latencies.extend(batch)
        ann.close()

    out = [
        BenchRow(
            size,
            "flat",
            1.0,
            1.0,
            1.0,
            statistics.fmean(flat_latencies),
            _p95(flat_latencies),
        ),
        BenchRow(
            size,
            "ivf_pq",
            min(recalls),
            statistics.fmean(recalls),
            max(recalls),
            statistics.fmean(latencies),
            _p95(latencies),
        ),
    ]
    flat_store.close()
    ann_store.close()
    return out


def main(argv: list[str] | None = None) -> int:
    """Run the bench and print the segment-report rows."""
    parser = argparse.ArgumentParser(description="Lance flat vs IVF_PQ ANN bench")
    parser.add_argument("--sizes", type=int, nargs="+", default=list(DEFAULT_SIZES))
    parser.add_argument("--queries", type=int, default=DEFAULT_QUERIES)
    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help="IVF builds per size (training is unseeded)",
    )
    args = parser.parse_args(argv)
    if not args.sizes or args.queries < K or args.repeats < 1:
        print(
            "error: sizes must be non-empty, queries >= k, repeats >= 1",
            file=sys.stderr,
        )
        return 2

    with tempfile.TemporaryDirectory(prefix="bench_lance_ann_") as tmp:
        root = Path(tmp)
        print(
            f"# mem-core L1 ANN bench — lancedb {lancedb.__version__}, "
            f"python {platform.python_version()}"
        )
        print(
            f"# dim={DIM} clusters={CLUSTERS} noise={NOISE} k={K} "
            f"seed={SEED}/{QUERY_SEED} queries={args.queries} repeats={args.repeats}"
        )
        print("| size | mode | recall@10 min/mean/max | mean ms | p95 ms |")
        print("|---:|---|---|---:|---:|")
        for size in args.sizes:
            for row in bench_size(size, args.queries, args.repeats, root):
                print(
                    f"| {row.size} | {row.mode} | {row.recall_min:.3f} / "
                    f"{row.recall_mean:.3f} / {row.recall_max:.3f} | "
                    f"{row.latency_mean_ms:.2f} | {row.latency_p95_ms:.2f} |"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
