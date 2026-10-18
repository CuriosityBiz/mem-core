"""End-to-end eval harness runner.

Loads QA pairs, ingests a fixture corpus, runs a named retrieval variant
against the store, and appends metric rows to ``eval/RESULTS.md``.
Supports gate comparison when two variants are named
(second ≥ first on recall@k → exit 0).

Usage::

    python -m eval.run_eval --model fake --variant layer1 \
        --dataset data/qa.json --corpus data/corpus.json
    python -m eval.run_eval --model fake --variant layer1 \
        --variant layer2 --dataset data/qa.json --corpus data/corpus.json

Local fixture files (``eval/data/test_*.json``) are git-ignored and serve
as development conveniences only; they are not present on a fresh clone.

No tantu_core imports — standalone eval module.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from eval._store.types import (
    EMBEDDING_DIM,
    Hit,
    Memory,
    Room,
)
from eval.embeddings import EmbeddingProvider, FakeEmbedder, FastEmbedProvider
from eval.layer1 import Layer1Retriever
from eval.layer2 import Layer2Retriever
from eval.layer3 import Layer3Retriever
from eval.layer4 import Layer4Retriever
from eval.layer5 import Layer5Retriever
from eval.layer6 import Layer6Retriever
from eval.layer7 import Layer7Retriever
from eval.metrics import DEFAULT_K, MetricReport, batch_eval, reset_write_costs
from eval.qa_pairs import QAPair, load_qa_pairs
from eval.store import MemoryStore

# ---------------------------------------------------------------------------
# Model registry — short name → (full fastembed id, dimension)
# ---------------------------------------------------------------------------

_MODEL_REGISTRY: dict[str, tuple[str, int]] = {
    "fake": ("fake", EMBEDDING_DIM),
    "all-MiniLM-L6-v2": ("sentence-transformers/all-MiniLM-L6-v2", 384),
    "snowflake-arctic-embed-m": ("snowflake/snowflake-arctic-embed-m", 768),
    "mxbai-embed-large-v1": ("mixedbread-ai/mxbai-embed-large-v1", 1024),
}
"""Mapping of model short names to (full fastembed id, embedding dimension).

``fake`` selects :class:`~eval.embeddings.FakeEmbedder` (test-only).
All other names select :class:`~eval.embeddings.FastEmbedProvider` with
the full id as ``model_name``.
"""

# ---------------------------------------------------------------------------
# Variant registry — name → retriever constructor
# ---------------------------------------------------------------------------

_VARIANT_REGISTRY: dict[str, type] = {
    "layer1": Layer1Retriever,
    "layer2": Layer2Retriever,
    "layer3": Layer3Retriever,
    "layer4": Layer4Retriever,
    "layer5": Layer5Retriever,
    "layer6": Layer6Retriever,
    "layer7": Layer7Retriever,
}
"""Dispatch table for retrieval variants.

Values must be retriever classes accepting ``(provider, store, *, k, scope)``
and conforming to :class:`~eval.metrics.RetrievalCallable`.
"""

# ---------------------------------------------------------------------------
# RESULTS.md table header
# ---------------------------------------------------------------------------

_RESULTS_HEADER = (
    "| date | model_id | variant | dataset_tag | "
    "recall@k | mrr | tokens_loaded | mean_latency_s | "
    "routing_latency_s | write_cost_time_s | write_cost_count | per_ability |\n"
    "|------|----------|---------|-------------|"
    "----------|-----|---------------|----------------|"
    "-----------------|-------------------|------------------|-------------|\n"
)

RESULTS_PATH: Path = Path(__file__).parent / "RESULTS.md"
"""Path to the append-only results file."""


def _format_per_ability(per_ability: dict[str, MetricReport]) -> str:
    """Collapse per-ability breakdown into a compact ``tag: recall`` string."""
    parts = [f"{tag}: {data.recall:.4f}" for tag, data in per_ability.items()]
    return "; ".join(parts)


def _append_results(
    path: Path,
    *,
    model_id: str,
    variant: str,
    dataset_tag: str,
    report: MetricReport,
    mean_latency: float,
    routing_latency: float = 0.0,
) -> None:
    """Append a single run row to *path* (creating the file if needed).

    File is created with a header row on first write.  Subsequent calls
    append data rows only (append-only invariant).
    """
    write_cost = report.write_costs.get(variant)
    wc_time = write_cost.time if write_cost else 0.0
    wc_count = write_cost.count if write_cost else 0

    row = (
        f"| {datetime.now(UTC).isoformat()} "
        f"| {model_id} "
        f"| {variant} "
        f"| {dataset_tag} "
        f"| {report.recall:.4f} "
        f"| {report.mrr:.4f} "
        f"| {report.tokens_loaded} "
        f"| {mean_latency:.6f} "
        f"| {routing_latency:.6f} "
        f"| {wc_time:.6f} "
        f"| {wc_count} "
        f"| {_format_per_ability(report.per_ability)} |"
    )

    if not path.exists() or path.stat().st_size == 0:
        path.write_text(_RESULTS_HEADER + row + "\n", encoding="utf-8")
    else:
        with open(path, "a", encoding="utf-8") as f:
            f.write(row + "\n")


# ---------------------------------------------------------------------------
# Corpus ingestion
# ---------------------------------------------------------------------------


def _ingest_corpus(
    corpus_path: Path,
    provider: EmbeddingProvider,
    store: MemoryStore,
) -> dict[str, str]:
    """Load a corpus of documents into *store* for retrieval evaluation.

    Expects a JSON file containing an array of objects with ``id`` and
    ``content`` fields.  Each document is embedded via *provider* and
    stored in a default room (``eval``).  The ``id`` field becomes the
    idempotency key; the store assigns an auto-generated numeric
    ``memory_id`` (sqlite rowid).  The corpus ``id`` and the store
    ``memory_id`` are **not** the same — ``source_chunk_ids`` in QA
    pairs must
    reference the **corpus ids**, and this function returns a mapping
    from corpus ids to store ids so the eval harness can translate
    between them.

    Args:
        corpus_path: Path to the corpus JSON file.
        provider: Embedding model for encoding document content.
        store: Memory store to populate.

    Returns:
        Mapping from corpus document ids to store-assigned memory ids
        (sqlite rowids as strings).
    """
    records = json.loads(corpus_path.read_text(encoding="utf-8"))

    # Ensure the default room exists.
    store.upsert_room(
        Room(
            room_id="eval",
            name="EvalCorpus",
            centroid=None,
            entry_memory_id=None,
            visit_count=0,
            last_visited=None,
        )
    )

    # Batch-embed all content.
    contents = [r["content"] for r in records]
    embeddings = provider.embed(contents)

    now_str = datetime.now(UTC).isoformat()
    id_map: dict[str, str] = {}
    for record, embedding in zip(records, embeddings):
        doc_id = record["id"]
        mem = Memory(
            memory_id=doc_id,
            room_id="eval",
            content=record["content"],
            embedding=embedding,
            idempotency_key=f"corpus:{doc_id}",
            temporal_rank=0.0,
            centroid_distance=0.0,
            importance=1.0,
            valid_from=now_str,
            valid_to=None,
            created_at=now_str,
            source_uri=f"corpus://{doc_id}",
            span="0-0",
            observed_at=now_str,
        )
        store_id = store.append_memory(mem)
        id_map[doc_id] = store_id

    return id_map


def _run_variant(
    provider: EmbeddingProvider,
    store: MemoryStore,
    variant_name: str,
    dataset_tag: str,
    qa_pairs: list[QAPair],
    k: int,
    id_map: dict[str, str] | None = None,
) -> MetricReport:
    """Run a single variant and return its :class:`MetricReport`.

    Appends results to ``RESULTS_PATH`` and prints a one-line summary.

    Args:
        provider: Embedding model instance.
        store: Open memory store with pre-loaded data.
        variant_name: Key in :data:`_VARIANT_REGISTRY`.
        dataset_tag: Human-readable dataset identifier.
        qa_pairs: Ground-truth QA pairs.
        k: Top-k for recall@k.
        id_map: Optional mapping from corpus document ids to store
            memory ids.  If provided, hit ids returned by the store
            are translated back to corpus ids so they match the
            ``source_chunk_ids`` in *qa_pairs*.

    Returns:
        The :class:`MetricReport` for this run.

    Raises:
        ValueError: If *variant_name* is not in the registry.
    """
    if variant_name not in _VARIANT_REGISTRY:
        raise ValueError(
            f"unknown variant {variant_name!r}. Choices: {sorted(_VARIANT_REGISTRY)}"
        )

    reset_write_costs()
    retriever_class = _VARIANT_REGISTRY[variant_name]
    retriever = retriever_class(provider, store, k=k)

    # Reverse map: store_id -> corpus_id (for translating hits)
    reverse_map: dict[str, str] = {}
    if id_map is not None:
        reverse_map = {v: k for k, v in id_map.items()}

    def translate_hits(hits: list[Hit]) -> list[Hit]:
        """Translate hit memory_ids from store ids to corpus ids."""
        if not reverse_map:
            return hits
        return [
            Hit(
                memory_id=reverse_map.get(h["memory_id"], h["memory_id"]),
                score=h["score"],
                rank=h["rank"],
            )
            for h in hits
        ]

    def wrapped_retrieve(pair: QAPair) -> list[Hit]:
        return translate_hits(retriever(pair))

    # content_lookup: memory_id -> content string (for token counting).
    # batch_eval passes hit ids AFTER translate_hits, so they are corpus
    # ids; find_memory expects store ids (sqlite rowids).  Forward-map
    # corpus ids back to store ids.  Without a map (id_map is None) hits
    # already carry store ids and pass through unchanged.
    forward_map: dict[str, str] = id_map or {}

    def content_lookup(memory_id: str) -> str | None:
        store_id = forward_map.get(memory_id, memory_id)
        mem = store.find_memory(store_id)
        return mem["content"] if mem else None

    report = batch_eval(qa_pairs, wrapped_retrieve, content_lookup=content_lookup, k=k)

    # Compute mean latency
    timings = report.timings
    mean_latency = sum(t.total for t in timings) / len(timings) if timings else 0.0

    # Compute mean routing latency from retriever (layer4/layer5 forward it)
    routing_latency = 0.0
    if hasattr(retriever, "routing_seconds") and qa_pairs:
        routing_latency = retriever.routing_seconds / len(qa_pairs)

    _append_results(
        RESULTS_PATH,
        model_id=provider.model_id(),
        variant=variant_name,
        dataset_tag=dataset_tag,
        report=report,
        mean_latency=mean_latency,
        routing_latency=routing_latency,
    )

    print(f"variant={variant_name} recall@{k}={report.recall:.4f} mrr={report.mrr:.4f}")
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.  Returns the process exit code.

    Exit codes:
        0 — single variant completed, or gate comparison passed (new ≥ baseline).
        1 — gate comparison failed (new < baseline on recall@k).
        2 — argument error (unknown model/variant).
    """
    parser = argparse.ArgumentParser(
        description="Tantu eval harness runner",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Embedding model name (e.g. all-MiniLM-L6-v2, fake for tests)",
    )
    parser.add_argument(
        "--variant",
        required=True,
        action="append",
        help=(
            "Retrieval variant name(s). "
            "Supply twice for gate comparison (second vs first)."
        ),
    )
    parser.add_argument(
        "--dataset",
        required=True,
        type=Path,
        help="Path to QA pairs JSON file",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_K,
        help=f"Top-k for recall@k (default: {DEFAULT_K})",
    )
    parser.add_argument(
        "--corpus",
        required=True,
        type=Path,
        help="Path to corpus JSON file (array of {id, content} records)",
    )
    args = parser.parse_args(argv)

    if len(args.variant) > 2:
        parser.error("--variant may be specified at most twice")

    # --- construct provider --------------------------------------------------
    if args.model not in _MODEL_REGISTRY:
        msg = f"error: unknown model {args.model!r}. Choices: {sorted(_MODEL_REGISTRY)}"
        print(msg)
        return 2

    model_name, dim = _MODEL_REGISTRY[args.model]
    if args.model == "fake":
        provider: EmbeddingProvider = FakeEmbedder(dim=dim)
    else:
        provider = FastEmbedProvider(  # pragma: no cover — real model download
            model_name=model_name,
            dim=dim,
        )

    # --- construct store (shared across variants for fair comparison) ---------
    store = MemoryStore(dim=dim)

    try:
        # --- ingest corpus ---------------------------------------------------
        id_map = _ingest_corpus(args.corpus, provider, store)

        # --- load QA pairs ---------------------------------------------------
        qa_pairs = load_qa_pairs(args.dataset)
        dataset_tag = args.dataset.stem

        # --- first variant run -----------------------------------------------
        try:
            report1 = _run_variant(
                provider,
                store,
                args.variant[0],
                dataset_tag,
                qa_pairs,
                args.k,
                id_map=id_map,
            )
        except ValueError as exc:
            print(f"error: {exc}")
            return 2

        # --- comparison run --------------------------------------------------
        if len(args.variant) == 2:
            try:
                report2 = _run_variant(
                    provider,
                    store,
                    args.variant[1],
                    dataset_tag,
                    qa_pairs,
                    args.k,
                    id_map=id_map,
                )
            except ValueError as exc:
                print(f"error: {exc}")
                return 2

            # Gate: new variant wins if recall@k >= baseline
            if report2.recall >= report1.recall:
                print("gate: PASS (new >= baseline)")
                return 0
            else:
                print("gate: FAIL (new < baseline)")
                return 1

        return 0
    finally:
        store.close()


if __name__ == "__main__":  # pragma: no cover — subprocess entry point
    sys.exit(main())
