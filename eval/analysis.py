"""Knowledge-update failure attribution — stale-breakdown analysis.

Classifies every knowledge-update QA pair failure into one of three
mechanical categories and aggregates counts/rates.

Taxonomy (mechanical, exhaustive, mutually exclusive):

* ``hit`` — ≥1 of ``pair.source_chunk_ids`` present in top-k hits
  (retrieval found the updated knowledge).
* ``retrieval_miss`` — 0 gold chunks in top-k AND 0 hits sharing the
  pair's session prefix (retriever found nothing in the neighbourhood).
* ``stale_collision`` — 0 gold chunks in top-k BUT ≥1 hit sharing the
  pair's session prefix (retriever anchored on the superseded
  neighbourhood — the corpus content is current, but the retrieved
  chunks predate or are siblings of the update; this is the collision
  the future validity/supersession design targets).

Session prefix = the part of a chunk id before its last ``-``
(e.g. ``PORTFOLIO1-c016`` → ``PORTFOLIO1``), matching the pattern
used in ``eval.qa_heldout.split_report``.

Design note (design.md §7 item 3):

    "Stale-hit/miss breakdown of knowledge-update failures (baseline
    recall 0.5333, worst ability axis measured) — is the miss a
    retrieval miss or a stale-vs-current collision answer layer? Only
    then: validity windows, supersession links, the original
    "knowing what you no longer know" thesis."

The taxonomy is deliberately mechanical (no LLM judge) to uphold the
offline invariant (invariant 1: no LLM in write path, extended here
to analysis).

No tantu_core imports — standalone eval module.

Usage::

    python -m eval.analysis breakdown [--dataset] [--corpus] [--k]
    python -m eval.analysis breakdown --write [--dataset] [--corpus] [--k]

"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from eval.fake_embedder import FakeEmbedder
from eval.layer2 import Layer2Retriever
from eval.metrics import DEFAULT_K, RetrievalCallable
from eval.qa_pairs import QAPair, load_qa_pairs
from eval.run_eval import (
    _MODEL_REGISTRY,
    RESULTS_PATH,
    ST_CACHE_DIR,
    _ingest_corpus,
)
from eval.spatial_store import MemoryStore
from tantu_core.embedding.sentence_transformers_provider import (
    SentenceTransformersProvider,
)
from tantu_core.ports import EmbeddingProvider
from tantu_core.types import Hit

# ---------------------------------------------------------------------------
# Taxonomy classification (pure functions)
# ---------------------------------------------------------------------------


def _session_prefix(chunk_id: str) -> str:
    """Extract the session prefix from a chunk id.

    Session prefix = the part before the last dash.
    Matches the pattern used in ``eval.qa_heldout.split_report``.

    Args:
        chunk_id: A chunk identifier like ``PORTFOLIO1-c016``.

    Returns:
        The session prefix, e.g. ``PORTFOLIO1``.
    """
    parts = chunk_id.rsplit("-", 1)
    return parts[0] if parts else chunk_id


def classify_failure(
    pair_hits: list[str],
    gold_ids: list[str],
) -> str:
    """Classify a single knowledge-update pair retrieval outcome.

    Pure function — deterministic, no side effects, no network.

    Taxonomy (mechanical, exhaustive, mutually exclusive):

    * ``hit`` — ≥1 of ``gold_ids`` present in ``pair_hits``
      (retrieval found the updated knowledge).
    * ``retrieval_miss`` — 0 gold chunks in top-k AND 0 hits sharing the
      pair's session prefix (retriever found nothing in the
      neighbourhood).
    * ``stale_collision`` — 0 gold chunks in top-k BUT ≥1 hit sharing
      the pair's session prefix (retriever anchored on the superseded
      neighbourhood).

    If a gold id is also a hit, that is a ``hit`` regardless of
    session-sibling hits (gold match takes priority).

    Args:
        pair_hits: Hit memory_ids returned by retrieval for this pair.
        gold_ids: The ``source_chunk_ids`` from the QA pair.

    Returns:
        One of ``"hit"``, ``"retrieval_miss"``, ``"stale_collision"``.
    """
    hits_set = set(pair_hits)
    gold_set = set(gold_ids)

    # Check: any gold chunk in top-k? → hit
    if hits_set & gold_set:
        return "hit"

    # No gold chunk found — check session prefix overlap.
    hit_prefixes = {_session_prefix(h) for h in pair_hits}
    gold_prefixes = {_session_prefix(g) for g in gold_ids}

    if hit_prefixes & gold_prefixes:
        return "stale_collision"

    return "retrieval_miss"


# ---------------------------------------------------------------------------
# Aggregation (pure function)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Key:
    """Hashable key for aggregate dict ordering.

    Immutable so it can be used as a dict key in a Counter-like
    aggregation.
    """

    label: str


def aggregate(
    classifications: list[str],
) -> dict[str, float | int]:
    """Aggregate classifications into counts and rates.

    Deterministic key order: hit, retrieval_miss, stale_collision,
    total, hit_rate, miss_rate, stale_collision_rate.

    Args:
        classifications: List of classification strings from
            :func:`classify_failure`.

    Returns:
        Dict with keys in deterministic order:

        - ``hit``: count of "hit" classifications
        - ``retrieval_miss``: count of "retrieval_miss" classifications
        - ``stale_collision``: count of "stale_collision" classifications
        - ``total``: total number of classifications
        - ``hit_rate``: fraction of hits (0.0 if total == 0)
        - ``retrieval_miss_rate``: fraction of retrieval misses
        - ``stale_collision_rate``: fraction of stale collisions
    """
    counts: Counter[str] = Counter(classifications)
    total = len(classifications)
    return {
        "hit": counts.get("hit", 0),
        "retrieval_miss": counts.get("retrieval_miss", 0),
        "stale_collision": counts.get("stale_collision", 0),
        "total": total,
        "hit_rate": counts.get("hit", 0) / total if total else 0.0,
        "retrieval_miss_rate": (
            counts.get("retrieval_miss", 0) / total if total else 0.0
        ),
        "stale_collision_rate": (
            counts.get("stale_collision", 0) / total if total else 0.0
        ),
    }


# ---------------------------------------------------------------------------
# Retrieval builder (imported from run_eval to avoid cycles)
# ---------------------------------------------------------------------------


def _build_retriever(
    provider: EmbeddingProvider,
    store: MemoryStore,
    k: int = DEFAULT_K,
) -> RetrievalCallable:
    """Build a retrieval callable for the pinned knowledge-update baseline.

    Uses Layer2Retriever (hybrid vector + FTS5, RRF-fused) — the
    representative knowledge-update baseline (recall 0.5333).

    Args:
        provider: Embedding model provider.
        store: Open memory store with corpus data.
        k: Top-k for retrieval.

    Returns:
        A :class:`~eval.metrics.RetrievalCallable` that accepts a
        ``QAPair`` and returns ranked ``Hit`` objects.
    """
    retriever = Layer2Retriever(provider, store, k=k)

    def wrapped(pair: QAPair) -> list[Hit]:
        return retriever(pair)

    return wrapped


# ---------------------------------------------------------------------------
# Breakdown runner
# ---------------------------------------------------------------------------


@runtime_checkable
class _BreakdownResult(Protocol):
    """Duck-type for per-pair breakdown results.

    Used by :func:`_append_results_md` to accept both
    ``_PairResult`` (from the real module) and test stubs with the
    same shape.
    """

    question: str
    gold_ids: list[str]
    hit_ids: list[str]
    classification: str


@dataclass
class _PairResult:
    """One pair's classification result.

    Attributes:
        question: The QA pair's question (first 120 chars for display).
        gold_ids: The pair's source_chunk_ids.
        hit_ids: The memory_ids returned by retrieval (first 10 for display).
        classification: One of the taxonomy labels.
    """

    question: str
    gold_ids: list[str]
    hit_ids: list[str]
    classification: str


def run_breakdown(
    qa_path: Path,
    corpus_path: Path,
    k: int = DEFAULT_K,
    *,
    model: str = "fake",
) -> tuple[list[_PairResult], dict[str, float | int]]:
    """Run the full breakdown on knowledge-update pairs.

    Loads QA pairs filtered to ``ability_tag == "knowledge_updates"``,
    runs retrieval via the Layer2 baseline, classifies each pair, and
    returns per-pair results plus the aggregate summary.

    The corpus id → store rowid mapping is captured and reverse-mapped
    so that classify_failure and display receive canonical corpus ids
    (e.g. ``PORTFOLIO1-c016``), not opaque store rowids.

    Args:
        qa_path: Path to QA pairs JSON file.
        corpus_path: Path to corpus JSON file.
        k: Top-k for retrieval.
        model: Model short name from ``_MODEL_REGISTRY``.

    Returns:
        Tuple of (per-pair results, aggregate dict).
    """
    # Resolve model
    if model not in _MODEL_REGISTRY:
        raise ValueError(f"unknown model {model!r}. Choices: {sorted(_MODEL_REGISTRY)}")
    model_name, dim = _MODEL_REGISTRY[model]

    # Build provider
    if model == "fake":
        provider: EmbeddingProvider = FakeEmbedder(dim=dim)
    else:
        provider = SentenceTransformersProvider(
            model_name=model_name,
            dim=dim,
            cache_folder=ST_CACHE_DIR,
        )

    # Build store + ingest corpus
    store = MemoryStore(dim=dim)
    try:
        # Capture id_map: corpus_id → store rowid
        id_map = _ingest_corpus(corpus_path, provider, store)

        # Build reverse map: store rowid → corpus_id (for hit translation)
        rev_id_map: dict[str, str] = {
            store_id: corpus_id for corpus_id, store_id in id_map.items()
        }

        # Load and filter QA pairs
        all_pairs = load_qa_pairs(qa_path)
        ku_pairs: list[QAPair] = [
            p for p in all_pairs if p["ability_tag"] == "knowledge_updates"
        ]

        # Build retrieval callable
        retrieve_fn = _build_retriever(provider, store, k=k)

        # Run retrieval + classification per pair
        results: list[_PairResult] = []
        classifications: list[str] = []

        for pair in ku_pairs:
            hits = retrieve_fn(pair)
            # Reverse-map store rowids to corpus chunk ids
            hit_ids = [rev_id_map.get(h["memory_id"], h["memory_id"]) for h in hits]
            classification = classify_failure(hit_ids, pair["source_chunk_ids"])
            results.append(
                _PairResult(
                    question=pair["question"][:120],
                    gold_ids=pair["source_chunk_ids"],
                    hit_ids=hit_ids[:10],  # cap display
                    classification=classification,
                )
            )
            classifications.append(classification)

        agg = aggregate(classifications)
        return results, agg
    finally:
        store.close()


# ---------------------------------------------------------------------------
# CLI output helpers
# ---------------------------------------------------------------------------


def _print_pair_table(results: list[_PairResult]) -> None:
    """Print per-pair classification table to stdout."""
    print("=" * 80)
    print("KNOWLEDGE-UPDATE FAILURE ATTRIBUTION — Per-pair breakdown")
    print("=" * 80)
    print(f"{'#':>3s}  {'label':17s}  {'question'}")
    print(f"{'─' * 3}  {'─' * 17}  {'─' * 60}")
    for i, r in enumerate(results, 1):
        label = r.classification
        # Truncate label for display; pad
        display_label = f"{label:<17s}"
        print(f"{i:>3d}  {display_label}  {r.question}")
    print()


def _print_aggregate(agg: dict[str, float | int]) -> None:
    """Print aggregate summary table to stdout."""
    print("=" * 80)
    print("KNOWLEDGE-UPDATE FAILURE ATTRIBUTION — Aggregate summary")
    print("=" * 80)
    print(f"  {'Metric':25s}  {'Value':>12s}")
    print(f"  {'─' * 25}  {'─' * 12}")
    print(f"  {'hit':25s}  {agg['hit']:>12d}")
    print(f"  {'retrieval_miss':25s}  {agg['retrieval_miss']:>12d}")
    print(f"  {'stale_collision':25s}  {agg['stale_collision']:>12d}")
    print(f"  {'total':25s}  {agg['total']:>12d}")
    print(f"  {'hit_rate':25s}  {agg['hit_rate']:>12.4f}")
    print(f"  {'retrieval_miss_rate':25s}  {agg['retrieval_miss_rate']:>12.4f}")
    print(f"  {'stale_collision_rate':25s}  {agg['stale_collision_rate']:>12.4f}")
    print()
    print("→ Feeds future validity/supersession design (not built in this plan)")
    print("=" * 80)


# ---------------------------------------------------------------------------
# RESULTS.md append
# ---------------------------------------------------------------------------


def _append_results_md(
    path: Path,
    results: list[Any],  # _BreakdownResult duck-type
    agg: dict[str, float | int],
    model: str = "fake",
    k: int = DEFAULT_K,
) -> None:
    """Append the breakdown section to a RESULTS.md file.

    Creates the section header on first append (file doesn't exist or
    section not found).  Append-only: existing content is never
    rewritten.

    Args:
        path: Path to the RESULTS.md file.
        results: Per-pair classification results.
        agg: Aggregate summary dict.
        model: Model short name from ``_MODEL_REGISTRY``.
        k: Top-k used for retrieval.
    """
    # Resolve model name for disclosure
    model_name: str
    if model in _MODEL_REGISTRY:
        model_name = _MODEL_REGISTRY[model][0]
    else:
        model_name = model

    lines: list[str] = []

    # Section header with model disclosure
    lines.append("")
    lines.append(
        f"## Knowledge-update failure attribution (1.21) — {model_name}, k={k}"
    )
    lines.append("")

    # Taxonomy definitions (verbatim from module docstring)
    lines.append(
        "Classification taxonomy (mechanical, exhaustive, mutually exclusive):"
    )
    lines.append("")
    lines.append(
        "* ``hit`` — ≥1 of ``pair.source_chunk_ids`` in top-k "
        "(retrieval found the updated knowledge)."
    )
    lines.append(
        "* ``retrieval_miss`` — 0 gold chunks in top-k AND "
        "0 hits sharing the pair's session prefix (retriever found "
        "nothing in the neighbourhood)."
    )
    lines.append(
        "* ``stale_collision`` — 0 gold chunks in top-k BUT "
        "≥1 hit sharing the pair's session prefix (retriever anchored "
        "on the superseded neighbourhood — the corpus content is "
        "current, but the retrieved chunks predate or are siblings "
        "of the update; this is the collision the future "
        "validity/supersession design targets)."
    )
    lines.append("")
    lines.append(
        "Session prefix = chunk id before its last ``-`` "
        "(e.g. ``PORTFOLIO1-c016`` → ``PORTFOLIO1``)."
    )
    lines.append("")

    # Per-pair table
    lines.append("Per-pair breakdown:")
    lines.append("")
    lines.append("| # | question | gold_ids | hit_ids | label |")
    lines.append("|---|----------|----------|---------|-------|")
    for i, r in enumerate(results, 1):
        gold = ", ".join(r.gold_ids)
        hits = ", ".join(r.hit_ids[:5])
        lines.append(f"| {i} | {r.question} | {gold} | {hits} | {r.classification} |")
    lines.append("")

    # Aggregate summary
    lines.append("Aggregate summary:")
    lines.append("")
    lines.append(f"- **hit**: {agg['hit']} ({agg['hit_rate']:.4f})")
    lines.append(
        f"- **retrieval_miss**: {agg['retrieval_miss']} "
        f"({agg['retrieval_miss_rate']:.4f})"
    )
    lines.append(
        f"- **stale_collision**: {agg['stale_collision']} "
        f"({agg['stale_collision_rate']:.4f})"
    )
    lines.append(f"- **total**: {agg['total']}")
    lines.append("")
    lines.append(
        "→ Feeds future validity/supersession design (not built in this plan)."
    )
    lines.append("")

    content = "\n".join(lines)

    if not path.exists() or path.stat().st_size == 0:
        path.write_text(content, encoding="utf-8")
    else:
        # Check if section already exists (idempotency)
        existing = path.read_text(encoding="utf-8")
        if "## Knowledge-update failure attribution (1.21)" not in existing:
            with open(path, "a", encoding="utf-8") as f:
                f.write(content)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for knowledge-update failure attribution.

    Usage::

        python -m eval.analysis breakdown [--dataset PATH] [--corpus PATH] \
            [--k N] [--model NAME] [--write]

    Default paths:
        dataset:   eval/data/qa_pairs.json
        corpus:    eval/data/corpus.json

    Exit codes:
        0 — completed successfully.
        1 — error (bad arguments, missing files, unknown model).
    """
    parser = argparse.ArgumentParser(
        description="Knowledge-update failure attribution breakdown",
    )
    parser.add_argument(
        "command",
        choices=["breakdown"],
        help="Command to run",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("eval/data/qa_pairs.json"),
        help="Path to QA pairs JSON file (default: eval/data/qa_pairs.json)",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("eval/data/corpus.json"),
        help="Path to corpus JSON file (default: eval/data/corpus.json)",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_K,
        help=f"Top-k for retrieval (default: {DEFAULT_K})",
    )
    parser.add_argument(
        "--model",
        default="fake",
        help=(
            "Model short name from the registry. "
            "Use 'fake' for testing. "
            "Real models (e.g. 'mxbai-embed-large-v1') require "
            "sentence-transformers installed and will download the model "
            "on first run."
        ),
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help=(
            f"Append results to RESULTS.md (append-only). Defaults to {RESULTS_PATH}."
        ),
    )
    args = parser.parse_args(argv)

    # Validate inputs
    if not args.dataset.exists():
        print(f"error: dataset not found: {args.dataset}", file=sys.stderr)
        return 1

    if not args.corpus.exists():
        print(f"error: corpus not found: {args.corpus}", file=sys.stderr)
        return 1

    if args.model not in _MODEL_REGISTRY:
        print(
            f"error: unknown model {args.model!r}. Choices: {sorted(_MODEL_REGISTRY)}",
            file=sys.stderr,
        )
        return 1

    # Run breakdown
    try:
        results, agg = run_breakdown(
            qa_path=args.dataset,
            corpus_path=args.corpus,
            k=args.k,
            model=args.model,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    # Print to stdout
    _print_pair_table(results)
    _print_aggregate(agg)

    # Append to RESULTS.md if --write
    if args.write:
        _append_results_md(RESULTS_PATH, results, agg, model=args.model, k=args.k)
        print(f"→ Appended to {RESULTS_PATH}")

    return 0


if __name__ == "__main__":  # pragma: no cover — CLI entry point
    sys.exit(main())
