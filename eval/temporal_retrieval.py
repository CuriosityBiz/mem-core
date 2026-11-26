"""Run judge-free evidence retrieval with Tantu's production hybrid search."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import sys
from collections.abc import Awaitable, Callable, Iterable
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from itertools import islice
from math import ceil
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter

from tiktoken import get_encoding

from eval.temporal_datasets import LOADERS, longmemeval
from eval.temporal_fixtures import EARLY, FIXTURES, Evidence, History, Question
from tantu_core.embedding.fake_provider import FakeEmbedder
from tantu_core.fusion.rrf_fusion import RRFFusionPolicy
from tantu_core.lexical.fts5_index import FTS5Index
from tantu_core.ports import EmbeddingProvider
from tantu_core.search import LocalSearch
from tantu_core.storage.relational_store import RelationalStore
from tantu_core.types import Memory
from tantu_core.vector.sqlite_vec_index import SqliteVecIndex

TOP_K = 3
SCORECARD_CUTOFFS = (3, 5, 10)
SCORECARD_DEPTH = max(SCORECARD_CUTOFFS)
LATENCY_K = 5
FIXTURE_BUDGET = 128
PUBLIC_BUDGET = 4096
RRF_K = 61
PROJECT = "temporal-eval"
EVIDENCE_UNITS = {
    "fixtures": "memory record",
    "longmemeval": "dialogue turn",
    "locomo": "dialogue turn",
    "beam": "chat message",
    "memops": "injected dialogue turn with labeled provenance",
}
MemoryFactory = Callable[[Evidence, list[float], str], Memory]
Retrieve = Callable[[LocalSearch, Question, int], Awaitable[list[str]]]


@dataclass(frozen=True)
class Score:
    """Evidence metrics and IDs for one question at the configured budget."""

    question_id: str
    category: str
    gold: tuple[str, ...]
    retrieved: list[str]
    context: list[str]
    missing: list[str]
    out_of_window: list[str]
    recall: float
    reciprocal_rank: float
    tokens: int


@dataclass(frozen=True)
class TimedQuery:
    """One warmed search call and its native ranked IDs."""

    elapsed_ms: float
    ranked: list[str]


def score(
    question: Question,
    ranked: list[str],
    costs: dict[str, int],
    budget: int,
    *,
    k: int = TOP_K,
) -> Score:
    """Score the ranked prefix fitting the token budget, without skipping hits."""
    context = []
    used = 0
    for result in ranked[:k]:
        if used + costs[result] > budget:
            break
        context.append(result)
        used += costs[result]
    gold = set(question.gold)
    found = gold.intersection(context)
    return Score(
        question.id,
        question.category,
        question.gold,
        ranked,
        context,
        sorted(gold - found),
        [item for item in context if item in question.excluded],
        len(found) / len(gold),
        next((1 / rank for rank, item in enumerate(context, 1) if item in gold), 0.0),
        used,
    )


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


async def hybrid(search: LocalSearch, question: Question, k: int = TOP_K) -> list[str]:
    """Call the native hybrid path with temporal arguments omitted."""
    hits, _ = await search.search(question.text, k=k)
    return [hit.memory_id for hit in hits]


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
    model = await provider.model_id()
    dim = await provider.dim()
    encoder = get_encoding("cl100k_base")
    runs: dict[str, list[Score]] = {mode: [] for mode in modes}
    scorecard: dict[str, list[Score]] = {mode: [] for mode in modes}
    timed: dict[str, list[dict[str, TimedQuery]]] = {
        mode: [{} for _ in range(latency_repeats)] for mode in modes
    }
    raw_reference: dict[str, list[tuple[bool, bool]]] = {}
    history_count = 0
    unscored_questions = 0
    for history in histories:
        history_count += 1
        unscored_questions += history.unscored_questions
        if progress and (history_count == 1 or history_count % 10 == 0):
            print(f"Processing history {history_count}", file=sys.stderr, flush=True)
        if not history.questions:
            continue
        with (
            TemporaryDirectory(prefix="tantu-temporal-") as directory,
            ExitStack() as cleanup,
        ):
            path = str(Path(directory) / "memory.db")
            RelationalStore(path).close()
            vector = SqliteVecIndex(path, dim=dim)
            cleanup.callback(vector.close)
            lexical = FTS5Index(path)
            cleanup.callback(lexical.close)
            store = RelationalStore(path, vector_index=vector, lexical_index=lexical)
            cleanup.callback(store.close)

            await store.upsert_topic(PROJECT, PROJECT, name=PROJECT)
            costs = {}
            # Bound the embedding batch and release vectors between batches.
            for start in range(0, len(history.evidence), 32):
                batch = history.evidence[start : start + 32]
                embeddings = await provider.embed([item.text for item in batch])
                with store.tx():
                    for item, embedding in zip(batch, embeddings, strict=True):
                        await store.append(memory(item, embedding, model))
                        costs[item.id] = len(encoder.encode_ordinary(item.text))
                for item, embedding in zip(batch, embeddings, strict=True):
                    await vector.index_memory(
                        item.id, embedding, project=PROJECT, topic_id=PROJECT
                    )

            search = LocalSearch(
                provider,
                store,
                RRFFusionPolicy(rrf_k=RRF_K, embedder_id=model),
                rrf_k=RRF_K,
                top_k=TOP_K,
            )
            for question in history.questions:
                for mode, retrieve in modes.items():
                    ranked = await retrieve(search, question, TOP_K)
                    runs[mode].append(score(question, ranked, costs, budget))
                    ranked_top10 = await retrieve(search, question, SCORECARD_DEPTH)
                    scorecard[mode].append(
                        score(question, ranked_top10, costs, budget, k=SCORECARD_DEPTH)
                    )
                if reference_cutoff is not None:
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

    report: dict[str, object] = {
        "histories": history_count,
        "unscored_questions": unscored_questions,
        "model": model,
        "dimension": dim,
        "top_k": TOP_K,
        "token_budget": budget,
        "evidence_unit": evidence_unit,
        "scorecard_policy": {
            "ranking_depth": SCORECARD_DEPTH,
            "cutoffs": SCORECARD_CUTOFFS,
            "context": "Longest ranked prefix fitting the literal cl100k_base budget",
            "averaging": "Per-question macro average over resolved evidence labels",
        },
        "runs": {
            mode: {**_report(rows), "scorecard": _report_scorecard(scorecard[mode])}
            for mode, rows in runs.items()
        },
    }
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


def _report(rows: list[Score]) -> dict[str, object]:
    if not rows:
        raise ValueError("Input contains no eligible evidence-labeled questions.")
    groups = {
        group: [row for row in rows if row.category == group]
        for group in sorted({row.category for row in rows})
    }
    return {
        "overall": _summary(rows),
        "categories": {group: _summary(items) for group, items in groups.items()},
        "questions": [asdict(row) for row in rows],
    }


def _report_scorecard(rows: list[Score]) -> dict[str, object]:
    groups = {
        group: [row for row in rows if row.category == group]
        for group in sorted({row.category for row in rows})
    }
    return {
        "overall": {k: scorecard_at_k(rows, k) for k in SCORECARD_CUTOFFS},
        "categories": {
            group: {k: scorecard_at_k(items, k) for k in SCORECARD_CUTOFFS}
            for group, items in groups.items()
        },
        "questions": [asdict(row) for row in rows],
    }


def scorecard_at_k(rows: list[Score], k: int) -> dict[str, float]:
    """Summarize retrieval at a cutoff of the same budgeted ranking."""
    fractions = []
    for row in rows:
        gold = set(row.gold)
        fractions.append(len(gold.intersection(row.context[:k])) / len(gold))
    return {
        "questions": len(fractions),
        "hit": mean(value > 0 for value in fractions),
        "recall": mean(fractions),
        "all_evidence": mean(value == 1 for value in fractions),
    }


def _summary(rows: list[Score]) -> dict[str, float]:
    return {
        "questions": len(rows),
        "recall": mean(row.recall for row in rows),
        "mrr": mean(row.reciprocal_rank for row in rows),
        "mean_tokens": mean(row.tokens for row in rows),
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
