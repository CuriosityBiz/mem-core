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
    python -m eval.run_eval --variant layer1 --variant layer2 \
        --variant layer3 --stratify \
        --dataset eval/data/qa_pairs.json --corpus eval/data/corpus.json

``--stratify`` switches to comparison mode: arbitrary many variants,
no gate, metrics additionally stratified per ``answer_model_family``
(MemDelta protocol) in a dedicated RESULTS.md section, and an explicit
placement write-cost measurement (layer-4 ``place_all`` measured on a
fresh store fed the same corpus).

Core variants (segment 2.5.1): ``--variant hybrid --variant +as-of``
run on a ``mem_core`` ``LocalSearch`` built from the corpus
(records may carry an ``event_from`` ISO field) — ``hybrid`` is the
no-temporal-filter baseline, ``+as-of`` applies the per-question
``as_of`` from the ``--as-of`` sidecar (fake-embedder smoke support;
real slice runs belong to segment 2.6)::

    python -m eval.run_eval --model fake --variant hybrid \
        --variant +as-of --as-of data/as_of.json \
        --dataset data/qa.json --corpus data/corpus.json

Retrieval backend (plan 2026-12-19 L4): ``--backend sqlite|lancedb``
(default ``sqlite``) drives the core variants' production ``build_store``
legs through ``DYNACONF_`` overrides — ``lancedb`` puts both legs on one
Lance table (requires the ``lancedb`` extra).  Layer variants are
unaffected (spatial harness, out of scope).

Embedding model: pass one of :data:`_MODEL_REGISTRY`'s short names via
``--model``.  When ``--model`` is omitted the pinned default
:data:`DEFAULT_MODEL` is used.  The pin (and its evidence — the real
model-comparison section in ``eval/RESULTS.md``, segment 0.16) applies
to every Phase-0 layer run; the mem_core default stays 384d.

Local fixture files (``eval/data/test_*.json``) are git-ignored and serve
as development conveniences only; they are not present on a fresh clone.

Migration note (segment 2.0): eval now imports mem_core (ports, types,
RelationalStore).  The Phase-0 standalone rule is superseded by the
eval-on-SRC migration.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Generator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, overload

from eval.adapter_longmemeval import append_records, open_lmes_store
from eval.fake_embedder import FakeEmbedder
from eval.layer1 import Layer1Retriever, _sync_call
from eval.layer2 import Layer2Retriever
from eval.layer3 import Layer3Retriever, Reranker, SentenceTransformersReranker
from eval.layer4 import Layer4Retriever
from eval.layer5 import Layer5Retriever
from eval.layer6 import Layer6Retriever
from eval.layer7 import Layer7Retriever
from eval.metrics import DEFAULT_K, MetricReport, batch_eval, reset_write_costs
from eval.qa_pairs import QAPair, load_qa_pairs
from eval.room import Room
from eval.spatial_store import MemoryStore
from mem_core.config import EmbeddingPreset
from mem_core.embedding.fake_provider import FakeEmbedder as CoreFakeEmbedder
from mem_core.embedding.sentence_transformers_provider import (
    SentenceTransformersProvider,
)
from mem_core.fusion.rrf_fusion import RRFFusionPolicy
from mem_core.ports import EmbeddingProvider
from mem_core.search import LocalSearch
from mem_core.storage.relational_store import RelationalStore
from mem_core.types import Hit, Memory

# ---------------------------------------------------------------------------
# Typed retriever dispatch
# ---------------------------------------------------------------------------


@overload
def _make_retriever(
    variant_name: Literal["layer1"],
    retriever_cls: type[Layer1Retriever],
    provider: EmbeddingProvider,
    store: MemoryStore,
    *,
    k: int,
    reranker: Reranker | None = ...,
) -> Layer1Retriever: ...


@overload
def _make_retriever(
    variant_name: Literal["layer2"],
    retriever_cls: type[Layer2Retriever],
    provider: EmbeddingProvider,
    store: MemoryStore,
    *,
    k: int,
    reranker: Reranker | None = ...,
) -> Layer2Retriever: ...


@overload
def _make_retriever(
    variant_name: Literal["layer3"],
    retriever_cls: type[Layer3Retriever],
    provider: EmbeddingProvider,
    store: MemoryStore,
    *,
    k: int,
    reranker: Reranker | None = ...,
) -> Layer3Retriever: ...


def _make_retriever(
    variant_name: str,
    retriever_cls: Callable[..., object],
    provider: EmbeddingProvider,
    store: MemoryStore,
    *,
    k: int,
    reranker: Reranker | None = None,
) -> object:
    """Create a retriever instance with type-safe dispatch.

    Auto-wires SentenceTransformersReranker for layer3 with an ST provider.
    """
    if variant_name == "layer3" and reranker is None:
        if isinstance(provider, SentenceTransformersProvider):
            reranker = SentenceTransformersReranker(cache_folder=ST_CACHE_DIR)
        return retriever_cls(provider, store, reranker, k=k)
    return retriever_cls(provider, store, k=k)


# ---------------------------------------------------------------------------
# Default model pin (Phase-0 layer runs)
# ---------------------------------------------------------------------------

DEFAULT_MODEL: str = "mxbai-embed-large-v1"
"""Embedding model pinned for every Phase-0 layer run.

Evidence: the real-dataset model comparison sections in
``eval/RESULTS.md`` (segment 0.16, 17 QA pairs / 105-doc corpus, k=3)
— ``mxbai-embed-large-v1`` has the best recall@k and mrr on the
leading variants (layer1 0.5882 / 0.6373, layer2 0.5588 / 0.6373)
versus ``all-MiniLM-L6-v2`` (0.4706 / 0.5490) and
``snowflake-arctic-embed-m`` (0.0588 vector-only; only competitive
behind the layer3 reranker, 0.5000).  This pins only the eval-harness
runner's ``--model`` default.
"""

ST_CACHE_DIR: str = str(
    Path.home() / ".cache" / "mem-core" / "sentence-transformers",
)
"""Durable sentence-transformers model cache (invariant 3: models download once).

All Phase-0 runs point the provider and reranker at this directory
instead; the dir is user-local, git-ignored, and shared across runs.
"""

# ---------------------------------------------------------------------------
# Model registry — short name → (full sentence-transformers id, dimension)
# ---------------------------------------------------------------------------

_MODEL_REGISTRY: dict[str, tuple[str, int]] = {
    "fake": ("fake", 384),
    "all-MiniLM-L6-v2": ("sentence-transformers/all-MiniLM-L6-v2", 384),
    "snowflake-arctic-embed-m": ("snowflake/snowflake-arctic-embed-m", 768),
    "embeddinggemma-300m": ("google/embeddinggemma-300m", 1024),
    "mxbai-embed-large-v1": ("mixedbread-ai/mxbai-embed-large-v1", 1024),
}
"""Mapping of model short names to (sentence-transformers id, embedding dimension).

``fake`` selects :class:`~eval.fake_embedder.FakeEmbedder` (test-only).
All other names select :class:`~mem_core.embedding.SentenceTransformersProvider`
with the full id as ``model_name``.
"""

# Per-model query prefixes.  sentence-transformers does not auto-apply
# these on plain encode() — the harness must prepend them.
_QUERY_PREFIXES: dict[str, str] = {
    "mixedbread-ai/mxbai-embed-large-v1": (
        "Represent this sentence for searching relevant passages: "
    ),
    "snowflake/snowflake-arctic-embed-m": (
        "Represent this sentence for searching relevant passages: "
    ),
    "google/embeddinggemma-300m": "task: search result | query: ",
}


def _model_query_prefix(model_id: str) -> str:
    """Return the query prefix for a given model id."""
    return _QUERY_PREFIXES.get(model_id, "")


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

Two pseudo-variants bypass the registry and run on a ``mem_core``
``LocalSearch`` (see :data:`_CORE_VARIANTS`): the ``hybrid`` baseline
and the ``+as-of`` temporal variant (segment 2.5.1 — smoke support;
real slice runs belong to 2.6).
"""

# ---------------------------------------------------------------------------
# Core variants — mem_core LocalSearch (hybrid / +as-of)
# ---------------------------------------------------------------------------

_CORE_VARIANTS: dict[str, str] = {
    "hybrid": (
        "mem_core LocalSearch — vector+FTS legs, RRF fusion, no temporal filter"
    ),
    "+as-of": (
        "same store and fusion as hybrid, plus the per-question as_of "
        "temporal filter (requires --as-of sidecar)"
    ),
}
"""Registry-exempt variants built flag-wise (segment 2.5.1).

The sync spatial layers (1-7) cannot take ``as_of`` — the temporal
gate lives in ``mem_core.search.LocalSearch``.  These variants build
a fresh ``RelationalStore`` + ``LocalSearch`` from the corpus (with
optional ``event_from`` fields) instead of running a registry class
on the eval ``MemoryStore``.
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

# ---------------------------------------------------------------------------
# Retrieval backend switch (plan 2026-12-19 L4)
# ---------------------------------------------------------------------------

_BACKEND_ENV: dict[str, dict[str, str]] = {
    "sqlite": {
        "DYNACONF_VECTOR_INDEX__STORE": "sqlite",
        "DYNACONF_VECTOR_INDEX__BACKEND": "sqlite_vec",
        "DYNACONF_LEXICAL_INDEX__BACKEND": "fts5",
    },
    "lancedb": {
        "DYNACONF_VECTOR_INDEX__STORE": "lance",
        "DYNACONF_VECTOR_INDEX__BACKEND": "lancedb",
        "DYNACONF_LEXICAL_INDEX__BACKEND": "lancedb",
    },
}
"""CLI backend name → the ``DYNACONF_`` overrides that drive
:func:`mem_core.wiring.build_store` (the production construction the
core variants reach through ``open_lmes_store``).  The STORE and both
legs move together (plan 2026-12-21 §2.2): the Lance engine requires
``store='lance'`` (cells G/H are rejected), and Lance lexical requires
a Lance table; the ``sqlite`` entry pins the all-sqlite default cell
(store=sqlite + sqlite_vec/fts5) so the flag — not the ambient default
— decides the store too."""


@contextlib.contextmanager
def _backend_override(backend: str) -> Generator[None]:
    """Make *backend* the authoritative retrieval backend for the block.

    Sets the backend env vars explicitly for both values (the flag — not
    ambient environment — decides the legs, so the default ``sqlite``
    run is byte-for-byte the shipped default), reloads the cached
    settings so ``build_store`` picks them up, and restores the previous
    environment on exit.
    """
    from mem_core.config import reload_settings

    names = _BACKEND_ENV[backend]
    previous = {name: os.environ.get(name) for name in names}
    os.environ.update(names)
    reload_settings()
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        reload_settings()


@dataclass
class PlacementCost:
    """Explicit placement write-cost measurement (PARKED 0.10).

    Layer-4 ``place_all()`` normally runs lazily on the first query,
    hiding its cost inside query-1 latency.  The comparison runner
    measures it up front on a fresh store fed the same corpus and
    records it in the RESULTS.md comparison section.

    Attributes:
        time_s: Wall-clock seconds spent inside ``place_all()``.
        memories_placed: Number of memories assigned to a room.
        rooms_assigned: Number of distinct rooms in the assignment.
    """

    time_s: float
    memories_placed: int
    rooms_assigned: int


@dataclass
class FamilyReport:
    """Metrics for one ``answer_model_family`` subset.

    Attributes:
        family: The ``answer_model_family`` value of the subset.
        report: Aggregated metrics over the family's QA pairs.
        n_pairs: Number of QA pairs in the subset.
        mean_latency: Mean per-query total latency (seconds) in the
            subset.
    """

    family: str
    report: MetricReport
    n_pairs: int
    mean_latency: float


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
# Stratified comparison section (RESULTS.md)
# ---------------------------------------------------------------------------

_COMPARISON_HEADER = (
    "| model_id | variant | answer_model_family | n_pairs | "
    "recall@k | mrr | tokens_loaded | mean_latency_s |\n"
    "|----------|---------|---------------------|---------|"
    "---------|-----|---------------|----------------|\n"
)


def _append_comparison_section(
    path: Path,
    *,
    model_id: str,
    dataset_tag: str,
    k: int,
    placement: PlacementCost,
) -> None:
    """Open a new stratified comparison section in *path*.

    Appends an ``##`` heading, the explicit placement write-cost record
    (PARKED 0.10), and the header row of the per-family comparison
    table.  Family rows follow via :func:`_append_comparison_row`.
    Append-only: existing content is never rewritten.
    """
    heading = (
        f"\n## Embedding model comparison — {datetime.now(UTC).isoformat()} "
        f"(real dataset, {dataset_tag}, k={k})\n\n"
        "Placement write cost measured explicitly (PARKED 0.10 — layer-4 "
        "place_all on a fresh store fed the same corpus, excluded from "
        "per-query latency columns):\n\n"
        f"- model_id: {model_id}\n"
        f"- memories_placed: {placement.memories_placed}\n"
        f"- rooms_assigned: {placement.rooms_assigned}\n"
        f"- time_s: {placement.time_s:.6f}\n\n"
        "Metrics stratified per ``answer_model_family`` (MemDelta protocol):\n\n"
        + _COMPARISON_HEADER
    )
    with open(path, "a", encoding="utf-8") as f:
        f.write(heading)


def _append_comparison_row(
    path: Path,
    *,
    model_id: str,
    variant: str,
    family_report: FamilyReport,
) -> None:
    """Append one per-family row to the open comparison table in *path*."""
    row = (
        f"| {model_id} | {variant} | {family_report.family} | "
        f"{family_report.n_pairs} | {family_report.report.recall:.4f} | "
        f"{family_report.report.mrr:.4f} | "
        f"{family_report.report.tokens_loaded} | "
        f"{family_report.mean_latency:.6f} |\n"
    )
    with open(path, "a", encoding="utf-8") as f:
        f.write(row)


def _stratify_by_family(qa_pairs: list[QAPair]) -> dict[str, list[QAPair]]:
    """Group QA pairs by ``answer_model_family`` (MemDelta stratification).

    Keys are sorted for deterministic output; pairs keep their input
    order within each group.
    """
    groups: dict[str, list[QAPair]] = {}
    for pair in qa_pairs:
        groups.setdefault(pair["answer_model_family"], []).append(pair)
    return dict(sorted(groups.items()))


def _measure_placement(
    corpus_path: Path,
    provider: EmbeddingProvider,
    dim: int,
    *,
    model_id: str = "",
) -> PlacementCost:
    """Measure layer-4 placement cost on a fresh store (PARKED 0.10).

    Ingests the same corpus into a throwaway in-memory store and times
    a full ``place_all()`` pass.  The main eval store is never touched,
    so room assignments of the compared variants are unaffected.
    """
    placement_store = MemoryStore(dim=dim)
    try:
        _ingest_corpus(corpus_path, provider, placement_store, model_id=model_id)
        retriever = Layer4Retriever(provider, placement_store)
        t0 = time.monotonic()
        assignment = retriever.place_all()
        elapsed = time.monotonic() - t0
        return PlacementCost(
            time_s=elapsed,
            memories_placed=len(assignment),
            rooms_assigned=len(set(assignment.values())),
        )
    finally:
        placement_store.close()


# ---------------------------------------------------------------------------
# Core variants — corpus ingestion onto mem_core + LocalSearch
# ---------------------------------------------------------------------------


def _load_as_of_sidecar(path: Path, qa_pairs: list[QAPair]) -> dict[str, str]:
    """Load the ``as_of`` sidecar and join it to *qa_pairs* by question.

    The sidecar is a JSON array of ISO strings **index-aligned** with
    the QA pairs array (``QAPair`` carries no question id).  Returns a
    question-text → ``as_of`` map; duplicate question texts are an
    error (the join would be ambiguous).

    Raises:
        ValueError: On a non-array sidecar, length mismatch,
            non-string entries, or duplicate question texts.
    """
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError("as_of sidecar must be a JSON array of ISO strings")
    if len(entries) != len(qa_pairs):
        raise ValueError(
            f"as_of sidecar has {len(entries)} entries for {len(qa_pairs)} "
            "QA pairs — sidecar must be index-aligned with the dataset"
        )
    as_of_map: dict[str, str] = {}
    for pair, entry in zip(qa_pairs, entries):
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError("as_of sidecar entries must be non-empty ISO strings")
        if pair["question"] in as_of_map:
            raise ValueError(
                "duplicate question text in dataset — as_of sidecar join is ambiguous"
            )
        as_of_map[pair["question"]] = entry.strip()
    return as_of_map


def _ingest_corpus_core(
    corpus_path: Path,
    provider: EmbeddingProvider,
    db_path: Path,
    *,
    dim: int,
    model_id: str,
) -> tuple[RelationalStore, dict[str, str]]:
    """Ingest the corpus onto a wired ``mem_core`` store (segment 2.5.1).

    Same record schema as :func:`_ingest_corpus` (``{id, content}``)
    plus an optional ``event_from`` ISO field per record — the
    +``as_of`` variant filters on it (records without it have NULL
    ``event_from`` and are never filtered by the temporal gate).
    Uses :func:`eval.adapter_longmemeval.open_lmes_store` wiring and
    :func:`eval.adapter_longmemeval.append_records` (RelationalStore →
    SqliteVecIndex → FTS5, direct ``Memory`` appends — the Storer
    never sets ``event_from``).

    Returns:
        ``(store, id_map)`` — the wired ``RelationalStore`` (caller
        closes it) and the corpus-id → memory-id map.
    """
    records = json.loads(corpus_path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("corpus file must contain a JSON array")
    store, vector_index, _lexical_index = open_lmes_store(
        db_path, dim=dim, project="eval", topic_id="corpus"
    )
    id_map = append_records(
        store,
        vector_index,
        provider,
        records,
        id_prefix="corpus:",
        project="eval",
        topic_id="corpus",
        model_id=model_id,
    )
    return store, id_map


def _run_core_variant(
    search: LocalSearch,
    store: RelationalStore,
    qa_pairs: list[QAPair],
    k: int,
    id_map: dict[str, str],
    variant_name: str,
    dataset_tag: str,
    model_id: str,
    as_of_map: dict[str, str] | None,
) -> MetricReport:
    """Run one core variant (``hybrid`` / ``+as-of``) through LocalSearch.

    Mirrors :func:`_run_variant`'s contract (translate hits via the
    reverse id_map, count tokens via ``content_lookup``, append a
    RESULTS.md row) but retrieves through async ``LocalSearch.search``
    bridged sync via ``eval.layer1._sync_call`` — with the per-question
    ``as_of`` when *as_of_map* is provided.
    """
    reverse_map = {v: key for key, v in id_map.items()}

    def wrapped_retrieve(pair: QAPair) -> list[Hit]:
        as_of = as_of_map.get(pair["question"]) if as_of_map is not None else None
        hits, _ = _sync_call(search.search, pair["question"], k=k, as_of=as_of)
        return [
            Hit(
                memory_id=reverse_map.get(h.memory_id, h.memory_id),
                score=h.score,
                rank=h.rank,
            )
            for h in hits
        ]

    def content_lookup(memory_id: str) -> str | None:
        mem = _sync_call(store.find_memory, id_map.get(memory_id, memory_id))
        return mem.content if mem else None

    report = batch_eval(qa_pairs, wrapped_retrieve, content_lookup=content_lookup, k=k)

    timings = report.timings
    mean_latency = sum(t.total for t in timings) / len(timings) if timings else 0.0

    _append_results(
        RESULTS_PATH,
        model_id=model_id,
        variant=variant_name,
        dataset_tag=dataset_tag,
        report=report,
        mean_latency=mean_latency,
    )
    print(f"variant={variant_name} recall@{k}={report.recall:.4f} mrr={report.mrr:.4f}")
    return report


def _run_core_variants(
    args: argparse.Namespace,
    provider: EmbeddingProvider,
    model_id: str,
    dim: int,
) -> int:
    """Run the core-variant flow: ``hybrid`` baseline vs ``+as-of``.

    Builds a throwaway file-backed ``mem_core`` store from the
    corpus, then runs each named core variant (``hybrid`` first, then
    ``+as-of`` per ``--variant`` order) and applies the same gate as
    the layer flow when two variants are named.
    """
    if any(v not in _CORE_VARIANTS for v in args.variant):
        print(
            "error: core variants (hybrid, +as-of) cannot be mixed with "
            "layer variants in one run"
        )
        return 2
    if args.stratify:
        print("error: --stratify is not supported with core variants")
        return 2
    if "+as-of" in args.variant and args.as_of is None:
        print("error: variant '+as-of' requires --as-of (sidecar JSON)")
        return 2

    # LocalSearch needs the async mem_core provider protocol; the
    # eval FakeEmbedder is sync.  Swap it for the mem_core fake
    # (same deterministic MD5-seeded unit vectors).
    if model_id == "fake":
        provider = CoreFakeEmbedder(dim=dim)

    qa_pairs = load_qa_pairs(args.dataset)
    try:
        as_of_map = (
            _load_as_of_sidecar(args.as_of, qa_pairs)
            if args.as_of is not None
            else None
        )
    except ValueError as exc:
        print(f"error: {exc}")
        return 2

    tmp_dir = tempfile.mkdtemp(prefix="mem_core_eval_core_")
    store: RelationalStore | None = None
    try:
        store, id_map = _ingest_corpus_core(
            args.corpus,
            provider,
            Path(tmp_dir) / "core.db",
            dim=dim,
            model_id=model_id,
        )
        search = LocalSearch(
            provider,
            store,
            RRFFusionPolicy(),
            embedder_id=model_id,
            top_k=args.k,
        )
        dataset_tag = args.dataset.stem
        reports = [
            _run_core_variant(
                search,
                store,
                qa_pairs,
                args.k,
                id_map,
                variant_name,
                dataset_tag,
                model_id,
                as_of_map if variant_name == "+as-of" else None,
            )
            for variant_name in args.variant
        ]

        if len(reports) == 2:
            if reports[1].recall >= reports[0].recall:
                print("gate: PASS (new >= baseline)")
                return 0
            print("gate: FAIL (new < baseline)")
            return 1
        return 0
    finally:
        if store is not None:
            store.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Corpus ingestion
# ---------------------------------------------------------------------------


def _ingest_corpus(
    corpus_path: Path,
    provider: EmbeddingProvider,
    store: MemoryStore,
    *,
    model_id: str,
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
    embeddings = _sync_call(provider.embed, contents)

    now_str = datetime.now(UTC).isoformat()
    id_map: dict[str, str] = {}
    for record, embedding in zip(records, embeddings):
        doc_id = record["id"]
        mem = Memory(
            memory_id=f"corpus:{doc_id}",
            project="eval",
            topic_id="corpus",
            content=record["content"],
            embedding=embedding,
            idempotency_key=f"corpus:{doc_id}",
            importance=1.0,
            event_from=now_str,
            event_to=None,
            created_at=now_str,
            source_uri=f"corpus://{doc_id}",
            span="0-0",
            observed_at=now_str,
            embedding_model_id=model_id,
            category=None,
            subcategory=None,
            room_id="eval",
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
    *,
    stratify: bool = False,
    reranker: Reranker | None = None,
    model_id: str = "",
) -> MetricReport:
    """Run a single variant and return its :class:`MetricReport`.

    Appends results to ``RESULTS_PATH`` and prints a one-line summary.
    With *stratify* set, also appends per-``answer_model_family`` rows
    to the open comparison section (see
    :func:`_append_comparison_section`).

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
        stratify: Additionally run and append per-family subsets.
        reranker: Optional reranker for ``layer3``.  When ``None`` and
            *provider* is a :class:`SentenceTransformersProvider`, the real
            :class:`SentenceTransformersReranker` is used; for fake providers
            the layer-3 default (:class:`FakeReranker`) applies.

    Returns:
        The :class:`MetricReport` for this run (full set, unstratified).

    Raises:
        ValueError: If *variant_name* is not in the registry.
    """
    if variant_name not in _VARIANT_REGISTRY:
        raise ValueError(
            f"unknown variant {variant_name!r}. Choices: {sorted(_VARIANT_REGISTRY)}"
        )

    reset_write_costs()
    retriever_class = _VARIANT_REGISTRY[variant_name]

    # Layer 3 takes a reranker; other layers take only (provider, store).
    retriever = _make_retriever(
        variant_name, retriever_class, provider, store, k=k, reranker=reranker
    )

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
                memory_id=reverse_map.get(h.memory_id, h.memory_id),
                score=h.score,
                rank=h.rank,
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
        return mem.content if mem else None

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
        model_id=model_id,
        variant=variant_name,
        dataset_tag=dataset_tag,
        report=report,
        mean_latency=mean_latency,
        routing_latency=routing_latency,
    )

    if stratify:
        for family, subset in _stratify_by_family(qa_pairs).items():
            sub_report = batch_eval(
                subset, wrapped_retrieve, content_lookup=content_lookup, k=k
            )
            sub_timings = sub_report.timings
            sub_latency = (
                sum(t.total for t in sub_timings) / len(sub_timings)
                if sub_timings
                else 0.0
            )
            _append_comparison_row(
                RESULTS_PATH,
                model_id=model_id,
                variant=variant_name,
                family_report=FamilyReport(
                    family=family,
                    report=sub_report,
                    n_pairs=len(subset),
                    mean_latency=sub_latency,
                ),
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
        description="MemCore eval harness runner",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=(
            "Embedding model name (e.g. all-MiniLM-L6-v2, fake for tests). "
            f"Defaults to {DEFAULT_MODEL!r} — the model pinned for every "
            "Phase-0 layer run (evidence: the model-comparison section "
            "in eval/RESULTS.md)."
        ),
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
    parser.add_argument(
        "--as-of",
        type=Path,
        default=None,
        help=(
            "Path to the as_of sidecar JSON (array of ISO strings "
            "index-aligned with the dataset). Required by the '+as-of' "
            "variant; ignored otherwise."
        ),
    )
    parser.add_argument(
        "--stratify",
        action="store_true",
        help=(
            "Comparison mode: any number of --variant values, no gate; "
            "metrics additionally stratified per answer_model_family "
            "(MemDelta) in a dedicated RESULTS.md section, plus an explicit "
            "placement write-cost measurement."
        ),
    )
    parser.add_argument(
        "--backend",
        choices=("sqlite", "lancedb"),
        default="sqlite",
        help=(
            "Retrieval backend for the core variants (hybrid/+as-of): the "
            "production build_store legs via DYNACONF_ overrides (plan "
            "2026-12-19 L4). 'sqlite' (default) = sqlite_vec + fts5 — "
            "unchanged behaviour; 'lancedb' = both legs on one Lance table "
            "(requires the lancedb extra). Layer variants run on the "
            "spatial harness and reject non-default backends."
        ),
    )
    args = parser.parse_args(argv)

    if len(args.variant) > 2 and not args.stratify:
        parser.error("--variant may be specified at most twice")

    if args.backend != "sqlite" and not any(v in _CORE_VARIANTS for v in args.variant):
        print(
            "error: --backend switches the mem_core production store "
            "(core variants hybrid/+as-of only); layer variants run on the "
            "spatial harness, which is out of scope for the LanceDB move"
        )
        return 2

    # --- construct provider --------------------------------------------------
    if args.model not in _MODEL_REGISTRY:
        msg = f"error: unknown model {args.model!r}. Choices: {sorted(_MODEL_REGISTRY)}"
        print(msg)
        return 2

    model_id, registry_dim = _MODEL_REGISTRY[args.model]

    if args.model == "fake":
        provider: EmbeddingProvider = FakeEmbedder(dim=registry_dim)
    else:
        preset = EmbeddingPreset(
            model_id=model_id,
            dim=registry_dim,
            window_tokens=512,
            query_prefix=_model_query_prefix(model_id),
        )
        provider = SentenceTransformersProvider(  # pragma: no cover
            preset=preset,
            cache_dir=ST_CACHE_DIR,
        )

    if args.as_of is not None and not any(v in _CORE_VARIANTS for v in args.variant):
        print("error: --as-of is only used by the '+as-of' variant")
        return 2

    # --- core variants (mem_core LocalSearch; +as_of temporal) ----------
    if any(v in _CORE_VARIANTS for v in args.variant):
        with _backend_override(args.backend):
            return _run_core_variants(args, provider, model_id, registry_dim)

    # --- construct store (shared across variants for fair comparison) ---------
    store = MemoryStore(dim=registry_dim)

    try:
        # --- ingest corpus ---------------------------------------------------
        id_map = _ingest_corpus(args.corpus, provider, store, model_id=model_id)

        # --- load QA pairs ---------------------------------------------------
        qa_pairs = load_qa_pairs(args.dataset)
        dataset_tag = args.dataset.stem

        # --- stratified comparison mode ---------------------------------------
        if args.stratify:
            placement = _measure_placement(
                args.corpus,
                provider,
                registry_dim,
                model_id=model_id,
            )
            _append_comparison_section(
                RESULTS_PATH,
                model_id=model_id,
                dataset_tag=dataset_tag,
                k=args.k,
                placement=placement,
            )
            try:
                for variant_name in args.variant:
                    _run_variant(
                        provider,
                        store,
                        variant_name,
                        dataset_tag,
                        qa_pairs,
                        args.k,
                        id_map=id_map,
                        stratify=True,
                        model_id=model_id,
                    )
            except ValueError as exc:
                print(f"error: {exc}")
                return 2
            return 0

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
                model_id=model_id,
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
                    model_id=model_id,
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
