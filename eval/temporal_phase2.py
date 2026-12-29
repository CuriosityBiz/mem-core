"""Compare native Phase 2 time filters with unfiltered hybrid retrieval."""

import asyncio
import json

from eval.temporal_fixtures import FIXTURES, Evidence, Question
from eval.temporal_scoring import (
    FIXTURE_BUDGET,
    PROJECT,
    TOP_K,
    hybrid,
    score_histories,
)
from tantu_core.embedding.fake_provider import FakeEmbedder
from tantu_core.search import LocalSearch
from tantu_core.types import Memory


def phase2_memory(item: Evidence, vector: list[float], model: str) -> Memory:
    """Build a memory with the Phase 2 temporal schema."""
    return Memory(
        memory_id=item.id,
        project=PROJECT,
        topic_id=PROJECT,
        content=item.text,
        embedding=vector,
        embedding_model_id=model,
        idempotency_key=item.id,
        event_from=item.event_from,
        event_to=item.event_to,
        expired_at=item.expired_at,
        created_at=item.created_at,
        observed_at=item.observed_at,
    )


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
        score_histories(
            FIXTURES,
            FakeEmbedder(),
            memory=phase2_memory,
            modes={"filters-off": hybrid, "filters-on": filtered},
            budget=FIXTURE_BUDGET,
        )
    )
    print(json.dumps({"dataset": "fixtures", **report}, indent=2))


if __name__ == "__main__":
    main()
