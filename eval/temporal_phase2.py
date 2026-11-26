"""Compare native Phase 2 time filters with unfiltered hybrid retrieval."""

import asyncio
import json

from eval.temporal_fixtures import FIXTURES, Question
from eval.temporal_retrieval import FIXTURE_BUDGET, TOP_K, evaluate, hybrid
from tantu_core.embedding.fake_provider import FakeEmbedder
from tantu_core.search import LocalSearch


async def filtered(
    search: LocalSearch, question: Question, k: int = TOP_K
) -> list[str]:
    """Pass the fixture's explicit cutoffs to the native Phase 2 search."""
    hits, _ = await search.search(
        question.text,
        k=k,
        as_of=question.as_of,
        as_known_at=question.as_known_at,
    )
    return [hit.memory_id for hit in hits]


def main() -> None:
    """Measure both modes over the same fixture indices."""
    report = asyncio.run(
        evaluate(
            FIXTURES,
            FakeEmbedder(),
            modes={"filters-off": hybrid, "filters-on": filtered},
            budget=FIXTURE_BUDGET,
        )
    )
    print(json.dumps({"dataset": "fixtures", **report}, indent=2))


if __name__ == "__main__":
    main()
