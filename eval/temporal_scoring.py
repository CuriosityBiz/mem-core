"""Score evidence against native hybrid search on an isolated index per history."""

from __future__ import annotations

import sys
from collections.abc import Awaitable, Callable, Iterable
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from tiktoken import get_encoding

from eval.temporal_fixtures import Evidence, History, Question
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
FIXTURE_BUDGET = 128
RRF_K = 61
PROJECT = "temporal-eval"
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


async def hybrid(search: LocalSearch, question: Question, k: int = TOP_K) -> list[str]:
    """Call the native hybrid path with temporal arguments omitted."""
    hits, _ = await search.search(question.text, k=k)
    return [hit.memory_id for hit in hits]


async def score_histories(
    histories: Iterable[History],
    provider: EmbeddingProvider,
    *,
    memory: MemoryFactory,
    modes: dict[str, Retrieve],
    budget: int,
    progress: bool = False,
    evidence_unit: str = "memory record",
    after_history: Callable[[LocalSearch, History], Awaitable[None]] | None = None,
) -> dict[str, object]:
    """Score each mode on one fresh index per history.

    Optional reference and timing measurements can use the warmed search object
    in after_history, before the SQLite connections close.
    """
    model = await provider.model_id()
    dim = await provider.dim()
    encoder = get_encoding("cl100k_base")
    runs: dict[str, list[Score]] = {mode: [] for mode in modes}
    scorecard: dict[str, list[Score]] = {mode: [] for mode in modes}
    history_count = 0
    unscored_questions = 0
    questions_with_exclusions = 0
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
                questions_with_exclusions += bool(question.excluded)
                for mode, retrieve in modes.items():
                    ranked = await retrieve(search, question, TOP_K)
                    runs[mode].append(score(question, ranked, costs, budget))
                    ranked_top10 = await retrieve(search, question, SCORECARD_DEPTH)
                    scorecard[mode].append(
                        score(question, ranked_top10, costs, budget, k=SCORECARD_DEPTH)
                    )

            if after_history is not None:
                await after_history(search, history)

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

    if questions_with_exclusions:
        report["labeled_window_diagnostic"] = {
            "native_k": TOP_K,
            "questions_with_exclusions": questions_with_exclusions,
            "budgeted_out_of_window_hits": {
                mode: sum(len(row.out_of_window) for row in rows)
                for mode, rows in runs.items()
            },
        }
    return report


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
