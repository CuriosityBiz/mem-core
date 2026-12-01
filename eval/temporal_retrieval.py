"""Run judge-free evidence retrieval with Tantu's production hybrid search."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from itertools import islice
from math import ceil
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from eval.temporal_datasets import LOADERS, longmemeval
from eval.temporal_fixtures import EARLY, FIXTURES, Evidence, History
from eval.temporal_scoring import (
    FIXTURE_BUDGET,
    PROJECT,
    MemoryFactory,
    Retrieve,
    hybrid,
    score_histories,
)
from eval.temporal_scoring import score as score
from eval.temporal_scoring import scorecard_at_k as scorecard_at_k
from tantu_core.embedding.fake_provider import FakeEmbedder
from tantu_core.ports import EmbeddingProvider
from tantu_core.search import LocalSearch
from tantu_core.types import Memory

LATENCY_K = 5
PUBLIC_BUDGET = 4096
EVIDENCE_UNITS = {
    "fixtures": "memory record",
    "longmemeval": "dialogue turn",
    "locomo": "dialogue turn",
    "beam": "chat message",
    "memops": "injected dialogue turn with labeled provenance",
}


@dataclass(frozen=True)
class TimedQuery:
    """One warmed search call and its native ranked IDs."""

    elapsed_ms: float
    ranked: list[str]


def baseline_memory(item: Evidence, vector: list[float], model: str) -> Memory:
    """Build a memory using main's validity fields."""
    return Memory(
        memory_id=item.id,
        project=PROJECT,
        topic_id=PROJECT,
        content=item.text,
        embedding=vector,
        embedding_model_id=model,
        idempotency_key=item.id,
        valid_from=item.event_from or EARLY,
        valid_to=item.event_to,
        created_at=item.created_at,
        observed_at=item.observed_at,
    )


async def evaluate(
    histories: Iterable[History],
    provider: EmbeddingProvider,
    *,
    memory: MemoryFactory = baseline_memory,
    modes: dict[str, Retrieve],
    budget: int,
    progress: bool = False,
    evidence_unit: str = EVIDENCE_UNITS["fixtures"],
    reference_cutoff: int | None = None,
    latency_repeats: int = 0,
) -> dict[str, object]:
    """Run every mode against the same fresh, isolated index for each history."""
    timed: dict[str, list[dict[str, TimedQuery]]] = {
        mode: [{} for _ in range(latency_repeats)] for mode in modes
    }
    raw_reference: dict[str, list[tuple[bool, bool]]] = {}

    async def measure(search: LocalSearch, history: History) -> None:
        if reference_cutoff is not None:
            for question in history.questions:
                raw = set(await hybrid(search, question, k=reference_cutoff))
                gold = set(question.gold)
                raw_reference.setdefault(question.category, []).append(
                    (bool(raw & gold), gold.issubset(raw))
                )

        # Both retrieval paths have already run on this history. Time
        # complete query calls after warmup, outside scoring and writes.
        for mode, retrieve in modes.items():
            for pass_rows in timed[mode]:
                for question in history.questions:
                    query_started = perf_counter()
                    ranked = await retrieve(search, question, LATENCY_K)
                    elapsed_ms = (perf_counter() - query_started) * 1000
                    pass_rows[question.id] = TimedQuery(elapsed_ms, ranked)

    report = await score_histories(
        histories,
        provider,
        memory=memory,
        modes=modes,
        budget=budget,
        progress=progress,
        evidence_unit=evidence_unit,
        after_history=measure
        if reference_cutoff is not None or latency_repeats
        else None,
    )
    if reference_cutoff is not None:

        def summarize_raw(values: list[tuple[bool, bool]]) -> dict[str, float]:
            return {
                "questions": len(values),
                f"recall_any@{reference_cutoff}": mean(
                    any_hit for any_hit, _ in values
                ),
                f"recall_all@{reference_cutoff}": mean(
                    all_hit for _, all_hit in values
                ),
            }

        report["longmemeval_raw_turn_recall"] = {
            "overall": summarize_raw(
                [pair for rows in raw_reference.values() for pair in rows]
            ),
            "categories": {k: summarize_raw(v) for k, v in raw_reference.items()},
        }
    if latency_repeats:
        report["latency"] = {
            "k": LATENCY_K,
            "runner": platform.platform(),
            "architecture": platform.machine(),
            "logical_cpus": os.process_cpu_count(),
            "omp_num_threads": os.getenv("OMP_NUM_THREADS"),
            "mkl_num_threads": os.getenv("MKL_NUM_THREADS"),
            "scope": "Warm complete search call, including query embedding",
            "p95": "nearest rank",
            "modes": {
                mode: [
                    {
                        **summarize_latency(
                            [row.elapsed_ms for row in samples.values()]
                        ),
                        "questions": {qid: asdict(row) for qid, row in samples.items()},
                    }
                    for samples in passes
                ]
                for mode, passes in timed.items()
            },
        }
    return report


def summarize_latency(samples: list[float]) -> dict[str, float]:
    """Summarize a nonempty per-query pass in milliseconds."""
    ordered = sorted(samples)
    return {
        "n": len(ordered),
        "p50_ms": median(ordered),
        "p95_ms": ordered[ceil(0.95 * len(ordered)) - 1],
    }


def minilm_provider() -> EmbeddingProvider:
    """Load the pinned benchmark snapshot through the production embedder."""
    from eval.run_temporal_benchmarks import prepare_minilm
    from tantu_core.config import get_settings
    from tantu_core.embedding.factory import build_embedding_provider

    settings = get_settings()
    snapshot = prepare_minilm(settings.cache_dir_path, offline=False)
    preset = settings.get_preset("minilm").model_copy(
        update={"model_id": str(snapshot)}
    )
    return build_embedding_provider(preset)


def main() -> None:
    """Run fixture or opt-in local public-data evidence evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("fixtures", *LOADERS), default="fixtures")
    parser.add_argument(
        "--input", type=Path, help="Local official dataset file or directory"
    )
    parser.add_argument(
        "--max-histories", type=int, help="Use the first N dataset histories"
    )
    parser.add_argument("--max-per-category", type=int, help="LongMemEval pilot only")
    parser.add_argument(
        "--reference-cutoff",
        type=int,
        choices=(5, 10),
        help="Also score unbudgeted LongMemEval turn any/all recall at this cutoff",
    )
    parser.add_argument(
        "--progress", action="store_true", help="Log progress to stderr"
    )
    parser.add_argument(
        "--latency-repeats",
        type=int,
        default=0,
        help="Number of warm query-only passes at native k=5",
    )
    parser.add_argument("--model", choices=("fake", "minilm"), default="fake")
    args = parser.parse_args()
    if args.latency_repeats < 0:
        parser.error("--latency-repeats must be non-negative")
    if (args.input is None) != (args.dataset == "fixtures"):
        parser.error("--input is required exactly when using a public dataset")
    if args.max_histories is not None and args.max_histories < 1:
        parser.error("--max-histories must be positive")

    if args.max_per_category is not None and (
        args.max_per_category < 1 or args.dataset != "longmemeval"
    ):
        parser.error("--max-per-category requires a positive LongMemEval limit")

    if args.reference_cutoff is not None and args.dataset != "longmemeval":
        parser.error("--reference-cutoff is only supported for LongMemEval")

    try:
        provider = minilm_provider() if args.model == "minilm" else FakeEmbedder()
    except (OSError, ValueError) as error:
        parser.exit(1, f"Pinned MiniLM input unavailable: {error}\n")
    histories: Iterable[History]
    if args.dataset == "fixtures":
        histories = FIXTURES
    elif args.dataset == "longmemeval":
        histories = longmemeval(args.input, max_per_category=args.max_per_category)
    else:
        histories = LOADERS[args.dataset](args.input)
    if args.max_histories is not None:
        histories = islice(histories, args.max_histories)
    budget = FIXTURE_BUDGET if args.dataset == "fixtures" else PUBLIC_BUDGET
    report = asyncio.run(
        evaluate(
            histories,
            provider,
            modes={"hybrid": hybrid},
            budget=budget,
            progress=args.progress,
            evidence_unit=EVIDENCE_UNITS[args.dataset],
            reference_cutoff=args.reference_cutoff,
            latency_repeats=args.latency_repeats,
        )
    )
    if args.model == "minilm":
        from eval.run_temporal_benchmarks import MODEL_ID, MODEL_REVISION

        report.update(model=MODEL_ID, model_revision=MODEL_REVISION)
    print(json.dumps({"dataset": args.dataset, **report}, indent=2))


if __name__ == "__main__":
    main()
