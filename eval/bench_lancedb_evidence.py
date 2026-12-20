"""L4 evidence gate — LanceDB-move rows on the real pinned pipeline.

Plan 2026-12-19 §4 L4 / §5 L4.  Produces the evidence rows the
``eval/RESULTS.md`` "LanceDB move evidence, 2026-12-19" section reports
on the real corpus (229 chunks) and the 68-question QA set:

1. ``agreement`` — Lance-flat ≡ sqlite-vec top-k agreement on the real
   corpus (68/68 expected, RESULTS.md:411-413 precedent).  One canonical
   store; the Lance table is recovered from it through the production
   factory (the reconcile path), so both legs query identical vectors.
2. ``hybrid`` — the production harness (``open_lmes_store`` →
   ``build_store`` → ``LocalSearch`` + ``RRFFusionPolicy``) run on both
   backends (``sqlite`` = sqlite_vec+fts5, ``lancedb`` = both legs on one
   Lance table), per-question recall@k/MRR, and the paired bootstrap CI
   the file already uses (``eval/data/tools/bootstrap_chain.py`` method:
   10k resamples, seed 42, percentile CI, scorable = non-abstention —
   the same exclusion ``eval.metrics.batch_eval`` applies globally).
   Absolute numbers are reported beside baseline B (RESULTS.md:367).
3. per-room p95 latency is ``eval/bench_vector.py``'s job (Lance
   columns) — not repeated here.
4. ``reconcile`` — slow-path reconcile cost after an overwrite at ~5k
   synthetic rows (deterministic seeded vectors, L1 bench style scaled
   up): canonical append + re-embed mutations force the full
   snapshot → overwrite republish; the Lance lexical leg's overwrite
   hook rebuilds the FTS index inside the same reconcile.  Vector-only
   vs full builds decompose the FTS rebuild share.
5. ``native-hybrid`` — informational (plan §3.1): lancedb native
   ``RRFReranker(K=61)`` hybrid vs our RRF fusion top-k agreement on
   the corpus.  Per-leg fetch matches our 2x top-k; tie order and the
   lexical query normalizer differ by construction — the number puts a
   price on §3.1's decision, it is not a gate.

Model pin: ``eval.run_eval.DEFAULT_MODEL`` (mxbai-embed-large-v1, the
pinned eval model — RESULTS.md:367 evidence), embedded through
``SentenceTransformersProvider`` with the harness query prefix.  Pass
``--cache-dir`` at a populated HF cache (no download); the runs are
offline — no external API calls, the sync judge is not on this branch.

Usage::

    python -m eval.bench_lancedb_evidence agreement --cache-dir <hf-cache>
    python -m eval.bench_lancedb_evidence hybrid --cache-dir <hf-cache>
    python -m eval.bench_lancedb_evidence reconcile
    python -m eval.bench_lancedb_evidence native-hybrid --cache-dir <hf-cache>
    python -m eval.bench_lancedb_evidence all --cache-dir <hf-cache>

Per-question data is written as JSON under ``--out-dir`` (audit trail);
markdown rows go to stdout for the RESULTS.md append.  Exit codes:
0 completed; 2 argument error.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from eval._compat import _sync_call
from eval.adapter_longmemeval import append_records, open_lmes_store
from eval.metrics import first_reciprocal_rank, recall_at_k
from eval.qa_pairs import load_qa_pairs
from eval.run_eval import (
    _MODEL_REGISTRY,
    DEFAULT_MODEL,
    ST_CACHE_DIR,
    _backend_override,
    _model_query_prefix,
)
from mem_core.config import EmbeddingPreset, VectorIndexConfig
from mem_core.embedding.sentence_transformers_provider import (
    SentenceTransformersProvider,
)
from mem_core.fusion.rrf_fusion import RRFFusionPolicy
from mem_core.search import LocalSearch
from mem_core.types import Hit, Memory
from mem_core.vector.factory import build_vector_index

# -- Pinned constants ---------------------------------------------------------

N_BOOT: int = 10_000
"""Paired-bootstrap resample count — the method RESULTS.md:489 cites
(``eval/data/tools/bootstrap_chain.py``: 10k resamples, percentile CIs)."""

BOOT_SEED: int = 42
"""Bootstrap seed — same as ``bootstrap_chain.py`` (reproducible CIs)."""

RECONCILE_ROWS: int = 5000
"""Reconcile-bench corpus size (plan §4 L4: "~5k rows")."""

RECONCILE_DIM: int = 384
RECONCILE_SEED: int = 20261219
"""L1 bench seed (``eval/bench_lancedb_ann.py``) — same fixture style."""

RECONCILE_CLUSTERS: int = 8
RECONCILE_NOISE: float = 0.25
RECONCILE_CYCLES: int = 3
"""Mutate → reconcile cycles per build (same deterministic pattern)."""

RECONCILE_APPEND: int = 25
RECONCILE_UPDATE: int = 25
"""Per-cycle canonical mutations: new rows + re-embedded rows.  Either
alone forces the slow-path full republish (count / fingerprint change)."""

NATIVE_RRF_K: int = 61
"""Native ``RRFReranker(K=61)`` — our pinned fusion constant
(settings.yaml ``fusion.k``), so K is not the confound (plan §3.1)."""


# -- Shared machinery ----------------------------------------------------------


def _build_provider(cache_dir: str) -> SentenceTransformersProvider:
    """The harness-pinned embedding provider (run_eval.DEFAULT_MODEL)."""
    model_id, dim = _MODEL_REGISTRY[DEFAULT_MODEL]
    preset = EmbeddingPreset(
        model_id=model_id,
        dim=dim,
        window_tokens=512,
        query_prefix=_model_query_prefix(model_id),
    )
    return SentenceTransformersProvider(preset=preset, cache_dir=cache_dir)


def _ingest(
    args: argparse.Namespace,
    provider: SentenceTransformersProvider,
    db_path: Path,
    backend: str,
    *,
    model_id: str,
    dim: int,
) -> tuple[Any, Any, Any, dict[str, str]]:
    """Ingest the corpus through the production wiring under *backend*.

    Mirrors ``run_eval._ingest_corpus_core`` (same ``open_lmes_store`` +
    ``append_records`` path, same project/topic ids) but keeps the index
    handles; the backend env override is active for the construction.
    """
    records = json.loads(args.corpus.read_text(encoding="utf-8"))
    with _backend_override(backend):
        store, vector_index, lexical_index = open_lmes_store(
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
    return store, vector_index, lexical_index, id_map


def _paired_bootstrap(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Paired bootstrap of the mean difference (a - b) over questions.

    Method copied from ``eval/data/tools/bootstrap_chain.py`` (the CI
    code RESULTS.md cites): 10k resamples, ``default_rng(42)``,
    percentile 2.5/97.5 CI, P(diff <= 0).
    """
    rng = np.random.default_rng(BOOT_SEED)
    n = len(a)
    diffs = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, n, n)
        diffs[i] = a[idx].mean() - b[idx].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "mean_diff": float(a.mean() - b.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_le_0": float((diffs <= 0).mean()),
    }


def _now() -> str:
    return datetime.now(UTC).isoformat()


# -- Phase 1: Lance-flat ≡ vec0 top-k agreement on the real corpus ------------


def phase_agreement(
    args: argparse.Namespace,
    provider: SentenceTransformersProvider,
    model_id: str,
    dim: int,
    workdir: Path,
) -> dict[str, Any]:
    """(1) Lance-flat vs sqlite-vec top-k agreement, real corpus."""
    pairs = load_qa_pairs(args.dataset)
    db_path = workdir / "agreement.db"
    store, _vec, _lex, id_map = _ingest(
        args, provider, db_path, "sqlite", model_id=model_id, dim=dim
    )
    # The Lance leg recovers the table from the SAME canonical SQLite —
    # the production reconcile path (plan §3.4: rebuildable, never loss).
    lance = build_vector_index(
        db_path,
        dim=dim,
        config=VectorIndexConfig(backend="lancedb"),
    )
    reverse = {v: k for k, v in id_map.items()}
    try:
        agree = 0
        per_question: list[dict[str, Any]] = []
        for pair in pairs:
            query_emb = _sync_call(provider.embed_query, [pair["question"]])[0]
            vec_hits = _sync_call(store.search_vectors, query_emb, k=args.k)
            lance_hits = _sync_call(lance.search, query_emb, k=args.k)
            vec_top = [h.memory_id for h in vec_hits][: args.k]
            lance_top = [h.memory_id for h in lance_hits][: args.k]
            identical = vec_top == lance_top
            agree += identical
            # Context recall: translate store ids (corpus:<id>) back to
            # the corpus ids the QA gold references.
            gold = set(pair["source_chunk_ids"])

            def _translate(hits: list[Hit]) -> list[Hit]:
                return [
                    Hit(
                        memory_id=reverse.get(h.memory_id, h.memory_id),
                        score=h.score,
                        rank=h.rank,
                    )
                    for h in hits
                ]

            vec_recall = recall_at_k(_translate(vec_hits), gold, k=args.k)
            lance_recall = recall_at_k(_translate(lance_hits), gold, k=args.k)
            per_question.append(
                {
                    "question": pair["question"],
                    "ability_tag": pair["ability_tag"],
                    "identical": identical,
                    "vec0_recall": vec_recall,
                    "lance_recall": lance_recall,
                    "vec0_top": vec_top,
                    "lance_top": lance_top,
                }
            )
        n = len(pairs)
        print(f"## (1) agreement — Lance-flat ≡ sqlite-vec top-{args.k}, real corpus")
        print(
            f"- model: {model_id} (harness pin, eval.run_eval.DEFAULT_MODEL); "
            f"corpus: {args.corpus.name} ({len(id_map)} chunks); "
            f"questions: {n}; k={args.k}"
        )
        print(f"- agreement: **{agree}/{n}**")
        print(
            f"- vector-only recall@{args.k}: vec0 "
            f"{np.mean([q['vec0_recall'] for q in per_question]):.4f} / lance "
            f"{np.mean([q['lance_recall'] for q in per_question]):.4f} "
            "(context; gate-3 precedent RESULTS.md:411)"
        )
        return {
            "phase": "agreement",
            "date": _now(),
            "model_id": model_id,
            "k": args.k,
            "n_questions": n,
            "agreement": agree,
            "per_question": per_question,
        }
    finally:
        lance.close()
        store.close()


# -- Phase 2: hybrid recall/MRR, both backends, paired bootstrap --------------


def phase_hybrid(
    args: argparse.Namespace,
    provider: SentenceTransformersProvider,
    model_id: str,
    dim: int,
    workdir: Path,
) -> dict[str, Any]:
    """(2) Production-harness hybrid on both backends + paired bootstrap."""
    pairs = load_qa_pairs(args.dataset)
    scorable = np.array([p["ability_tag"] != "abstention" for p in pairs])
    per_backend: dict[str, dict[str, Any]] = {}
    for backend in ("sqlite", "lancedb"):
        db_path = workdir / f"hybrid-{backend}.db"
        store, vec, lex, id_map = _ingest(
            args, provider, db_path, backend, model_id=model_id, dim=dim
        )
        search = LocalSearch(
            provider,
            store,
            RRFFusionPolicy(),
            embedder_id=model_id,
            top_k=args.k,
        )
        reverse = {v: k for k, v in id_map.items()}
        recalls: list[float] = []
        rrs: list[float] = []
        latencies: list[float] = []
        tops: list[list[str]] = []
        try:
            for pair in pairs:
                start = time.perf_counter()
                hits, _explanation = _sync_call(
                    search.search, pair["question"], k=args.k
                )
                latencies.append(time.perf_counter() - start)
                hits = [
                    Hit(
                        memory_id=reverse.get(h.memory_id, h.memory_id),
                        score=h.score,
                        rank=h.rank,
                    )
                    for h in hits
                ]
                gold = set(pair["source_chunk_ids"])
                recalls.append(recall_at_k(hits, gold, k=args.k))
                rrs.append(first_reciprocal_rank(hits, gold))
                tops.append([h.memory_id for h in hits[: args.k]])
        finally:
            store.close()
            vec.close()
            lex.close()
        per_backend[backend] = {
            "recalls": recalls,
            "rrs": rrs,
            "latencies": latencies,
            "tops": tops,
            # batch_eval convention: global recall/mrr exclude abstention.
            "recall": float(np.mean(np.array(recalls)[scorable])),
            "mrr": float(np.mean(np.array(rrs)[scorable])),
            "recall_all68": float(np.mean(recalls)),
            "mrr_all68": float(np.mean(rrs)),
            "mean_latency_s": float(np.mean(latencies)),
        }

    sqlite_r = np.array(per_backend["sqlite"]["recalls"])[scorable]
    lance_r = np.array(per_backend["lancedb"]["recalls"])[scorable]
    sqlite_rr = np.array(per_backend["sqlite"]["rrs"])[scorable]
    lance_rr = np.array(per_backend["lancedb"]["rrs"])[scorable]
    boot = {
        "recall": _paired_bootstrap(lance_r, sqlite_r),
        "mrr": _paired_bootstrap(lance_rr, sqlite_rr),
    }

    print("## (2) hybrid recall/MRR — production harness, both backends")
    print(
        f"- model: {model_id}; corpus: {args.corpus.name}; "
        f"questions: {len(pairs)} (scorable {int(scorable.sum())}); k={args.k}"
    )
    print(
        "- baseline B (RESULTS.md:367, layer2 hybrid, recorded): "
        "recall 0.5515 / mrr 0.5662"
    )
    for backend in ("sqlite", "lancedb"):
        data = per_backend[backend]
        print(
            f"- {backend}: recall@{args.k} {data['recall']:.4f} / "
            f"mrr {data['mrr']:.4f} "
            f"(all-68: {data['recall_all68']:.4f} / {data['mrr_all68']:.4f}; "
            f"mean query latency {data['mean_latency_s'] * 1000:.1f} ms)"
        )
    for metric in ("recall", "mrr"):
        stats = boot[metric]
        print(
            f"- paired bootstrap (lancedb - sqlite, scorable-{int(scorable.sum())}, "
            f"{N_BOOT} resamples, seed {BOOT_SEED}) {metric}: "
            f"mean diff {stats['mean_diff']:+.4f} | 95% CI "
            f"[{stats['ci_lo']:+.4f}, {stats['ci_hi']:+.4f}] | "
            f"P(diff<=0) = {stats['p_le_0']:.4f}"
        )
    return {
        "phase": "hybrid",
        "date": _now(),
        "model_id": model_id,
        "k": args.k,
        "n_questions": len(pairs),
        "scorable": int(scorable.sum()),
        "backends": per_backend,
        "bootstrap": boot,
    }


# -- Phase 4: reconcile-after-overwrite cost at ~5k rows (synthetic) ----------


def _reconcile_corpus(n: int) -> list[list[float]]:
    """Deterministic clustered vectors — L1 bench fixture style, scaled."""
    rng = random.Random(RECONCILE_SEED)
    centers = [
        [rng.gauss(0.0, 1.0) for _ in range(RECONCILE_DIM)]
        for _ in range(RECONCILE_CLUSTERS)
    ]
    return [
        [
            centers[i % RECONCILE_CLUSTERS][d] + rng.gauss(0.0, RECONCILE_NOISE)
            for d in range(RECONCILE_DIM)
        ]
        for i in range(n)
    ]


def _populate(store: Any, rows: list[list[float]]) -> None:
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

    _sync_call(run)


def _mutate(store: Any, rows: list[list[float]], cycle: int) -> None:
    """Deterministic slow-path trigger: append new rows + re-embed rows.

    New rows are perturbations of existing corpus vectors (cluster-like,
    like the L1 fixture); re-embedded rows get fresh perturbed vectors.
    Either mutation alone forces the full snapshot republish (row count /
    fingerprint change) — the overwrite path plan §3.4 sizes.
    """
    rng = random.Random(RECONCILE_SEED + 1000 + cycle)
    base = RECONCILE_ROWS + cycle * RECONCILE_APPEND

    def _perturb(i: int) -> list[float]:
        return [v + rng.gauss(0.0, RECONCILE_NOISE) for v in rows[i % len(rows)]]

    async def run() -> None:
        for j in range(RECONCILE_APPEND):
            memory_id = f"m{base + j:05d}"
            await store.append(
                Memory(
                    memory_id=memory_id,
                    project="project",
                    topic_id="topic",
                    content=f"Verbatim content for {memory_id}.",
                    embedding=_perturb(base + j),
                    idempotency_key=memory_id,
                    embedding_model_id="fake",
                )
            )
        for j in range(RECONCILE_UPDATE):
            memory_id = f"m{j:05d}"
            await store.update_embedding(
                memory_id,
                _perturb(j),
                "fake-cycle",
            )

    _sync_call(run)


def phase_reconcile(args: argparse.Namespace, workdir: Path) -> dict[str, Any]:
    """(4) Reconcile-after-overwrite cost at ~5k synthetic rows.

    Two builds over the same canonical data: vector-only
    (LanceDBIndex, no lexical adapter) and full (production
    ``build_store`` with the Lance lexical leg — the overwrite hook
    rebuilds the FTS index inside the reconcile).  Each cycle mutates
    the canonical store (append + re-embed) and times the next Lance
    query — the production read path that runs the slow-path
    snapshot → overwrite republish → hooks.
    """
    from mem_core.storage.relational_store import RelationalStore
    from mem_core.wiring import build_store

    rows = _reconcile_corpus(RECONCILE_ROWS)
    query = rows[0]
    results: dict[str, Any] = {}
    for variant in ("vector_only", "full"):
        db_path = workdir / f"reconcile-{variant}.db"
        cycle_times: list[float] = []
        if variant == "full":
            with _backend_override("lancedb"):
                store, vec, lex = build_store(db_path, dim=RECONCILE_DIM)
        else:
            store = RelationalStore(db_path)
            vec = build_vector_index(
                db_path,
                dim=RECONCILE_DIM,
                config=VectorIndexConfig(backend="lancedb"),
            )
            lex = None
        try:
            _populate(store, rows)
            # Warm: build the table + (full variant) the FTS index.
            _sync_call(vec.search, query, k=3)
            if lex is not None:
                _sync_call(lex.search, "verbatim content", k=3)
            for cycle in range(RECONCILE_CYCLES):
                _mutate(store, rows, cycle)
                start = time.perf_counter()
                _sync_call(vec.search, query, k=3)
                cycle_times.append((time.perf_counter() - start) * 1000.0)
        finally:
            if lex is not None:
                lex.close()
            vec.close()
            store.close()
        results[variant] = cycle_times

    print("## (4) reconcile-after-overwrite cost, ~5k rows (synthetic, deterministic)")
    print(
        f"- corpus: {RECONCILE_ROWS} rows x {RECONCILE_DIM}d (seed "
        f"{RECONCILE_SEED}, L1 bench style); {RECONCILE_CYCLES} cycles; per "
        "cycle: append "
        f"{RECONCILE_APPEND} + re-embed {RECONCILE_UPDATE} → slow-path "
        "republish (overwrite drops indices; hooks rebuild)"
    )
    for variant, times in results.items():
        rendered = ", ".join(f"{t:.1f} ms" for t in times)
        print(f"- {variant}: reconcile wall time per cycle — {rendered}")
    full_mean = float(np.mean(results["full"]))
    vec_mean = float(np.mean(results["vector_only"]))
    total_rows = RECONCILE_ROWS + RECONCILE_CYCLES * RECONCILE_APPEND
    print(
        f"- FTS-rebuild share (mean full - mean vector-only): "
        f"{full_mean - vec_mean:.1f} ms at {total_rows} rows"
    )
    return {
        "phase": "reconcile",
        "date": _now(),
        "rows": RECONCILE_ROWS,
        "dim": RECONCILE_DIM,
        "cycles": RECONCILE_CYCLES,
        "results": results,
    }


# -- Phase 5: native RRFReranker(K=61) vs our RRF (informational) -------------


def phase_native_hybrid(
    args: argparse.Namespace,
    provider: SentenceTransformersProvider,
    model_id: str,
    dim: int,
    workdir: Path,
) -> dict[str, Any]:
    """(5) Native lancedb hybrid RRF vs our RRF fusion top-k agreement.

    Informational only (plan §3.1): the native leg gets the same
    per-leg fetch (``limit = 2x top_k``) and the same RRF constant
    (K=61), but its tie order (score only), its lexical query parsing
    (raw text through Lance's tokenizer, not ``fts5_escape`` tokens),
    and its ``_rowid`` fusion key differ by construction.
    """
    from datetime import timedelta

    import lancedb
    from lancedb.rerankers.rrf import RRFReranker

    pairs = load_qa_pairs(args.dataset)
    db_path = workdir / "native-hybrid.db"
    store, vec, lex, _id_map = _ingest(
        args, provider, db_path, "lancedb", model_id=model_id, dim=dim
    )
    search = LocalSearch(
        provider,
        store,
        RRFFusionPolicy(),
        embedder_id=model_id,
        top_k=args.k,
    )
    # Warm: guarantee the FTS index exists (lazy adapter behaviour)
    # BEFORE opening the probe handle — a table handle opened before the
    # index exists plans against stale metadata ("no INVERTED index").
    _sync_call(search.search, pairs[0]["question"], k=args.k)
    # Open the shared table directly for the native hybrid probe (the
    # adapters hide it; this phase measures the engine's own fusion).
    # read_consistency_interval=0: always see the latest published
    # version, same as both adapters.
    conn = lancedb.connect(vec.index_path, read_consistency_interval=timedelta(0))  # type: ignore[union-attr]
    table = conn.open_table(vec.table_name)  # type: ignore[union-attr]
    try:
        agree = 0
        per_question: list[dict[str, Any]] = []
        for pair in pairs:
            question = pair["question"]
            query_emb = _sync_call(provider.embed_query, [question])[0]
            ours, _explanation = _sync_call(search.search, question, k=args.k)
            ours_top = [h.memory_id for h in ours][: args.k]
            rows = (
                table.search(query_type="hybrid")
                .vector(query_emb)
                .text(question)
                .rerank(RRFReranker(K=NATIVE_RRF_K))
                .limit(args.k * 2)  # per-leg fetch = our 2x top_k
                .to_list()
            )
            native_top = [str(row["memory_id"]) for row in rows][: args.k]
            identical = native_top == ours_top
            agree += identical
            per_question.append(
                {
                    "question": question,
                    "ability_tag": pair["ability_tag"],
                    "identical": identical,
                    "ours_top": ours_top,
                    "native_top": native_top,
                }
            )
        n = len(pairs)
        print("## (5) native RRFReranker(K=61) hybrid vs our RRF — informational")
        print(
            f"- top-{args.k} agreement: **{agree}/{n}** "
            f"({agree / n:.4f}); per-leg fetch {args.k * 2} both sides, "
            "K=61 both sides"
        )
        print(
            "- differences by construction (plan §3.1): native tie order is "
            "score-only (no memory_id tie-break), the native lexical leg "
            "parses the raw question (our leg uses fts5_escape tokens), "
            "fusion keys on _rowid"
        )
        return {
            "phase": "native_hybrid",
            "date": _now(),
            "model_id": model_id,
            "k": args.k,
            "n_questions": n,
            "agreement": agree,
            "per_question": per_question,
        }
    finally:
        store.close()
        vec.close()
        lex.close()


# -- CLI -----------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """CLI entry point (``python -m eval.bench_lancedb_evidence ...``)."""
    parser = argparse.ArgumentParser(
        description="L4 evidence rows on the real pinned pipeline "
        "(plan 2026-12-19 §4 L4)",
    )
    parser.add_argument(
        "phase",
        choices=("agreement", "hybrid", "reconcile", "native-hybrid", "all"),
        help="Which evidence row(s) to produce",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).parent / "data" / "qa_pairs.json",
        help="QA pairs JSON (default: eval/data/qa_pairs.json)",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path(__file__).parent / "data" / "corpus.json",
        help="Corpus JSON (default: eval/data/corpus.json)",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=3,
        help="Top-k (default: 3 — the baseline-B protocol)",
    )
    parser.add_argument(
        "--cache-dir",
        default=ST_CACHE_DIR,
        help=(
            "Sentence-transformers HF cache (default: the harness "
            "ST_CACHE_DIR). Point it at a populated cache to stay offline."
        ),
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=None,
        help="Directory for the phase stores (default: a temp directory)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).parent / "data" / "l4-evidence",
        help="Per-question JSON audit trail (default: eval/data/l4-evidence)",
    )
    args = parser.parse_args(argv)

    model_id, dim = _MODEL_REGISTRY[DEFAULT_MODEL]
    provider: SentenceTransformersProvider | None = None
    if args.phase != "reconcile":
        provider = _build_provider(args.cache_dir)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    phases = (
        ("agreement", "hybrid", "reconcile", "native-hybrid")
        if args.phase == "all"
        else (args.phase,)
    )
    outputs: list[dict[str, Any]] = []
    if args.workdir is not None:
        args.workdir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.workdir) as tmp:
            _run_phases(args, phases, provider, model_id, dim, Path(tmp), outputs)
    else:
        with tempfile.TemporaryDirectory(prefix="bench_lancedb_evidence_") as tmp:
            _run_phases(args, phases, provider, model_id, dim, Path(tmp), outputs)

    for output in outputs:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        out_path = args.out_dir / f"{output['phase']}-{stamp}.json"
        out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
        print(f"# per-question data: {out_path}", file=sys.stderr)
    return 0


def _run_phases(
    args: argparse.Namespace,
    phases: tuple[str, ...],
    provider: SentenceTransformersProvider | None,
    model_id: str,
    dim: int,
    workdir: Path,
    outputs: list[dict[str, Any]],
) -> None:
    for phase in phases:
        print(f"\n# phase: {phase} @ {_now()}")
        if phase == "agreement":
            assert provider is not None
            outputs.append(phase_agreement(args, provider, model_id, dim, workdir))
        elif phase == "hybrid":
            assert provider is not None
            outputs.append(phase_hybrid(args, provider, model_id, dim, workdir))
        elif phase == "reconcile":
            outputs.append(phase_reconcile(args, workdir))
        elif phase == "native-hybrid":
            assert provider is not None
            outputs.append(phase_native_hybrid(args, provider, model_id, dim, workdir))


if __name__ == "__main__":  # pragma: no cover — subprocess entry point
    raise SystemExit(main())
