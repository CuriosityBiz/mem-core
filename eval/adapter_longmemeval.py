"""LongMemEval-S adapter for the tantu eval harness.

Evaluates retrieval (layer1 vector-only, layer2 hybrid RRF) on the
LongMemEval-S dataset. Downloads, parses, builds corpus, embeds,
times, and runs per-instance evaluation with aggregation.

Key invariants:
- Recall/MRR operate in turn-id space (F1 fix).
- Per-ability aggregation is per-instance mean (F2 fix).
- Probe-fail uses fixed sample with RESULTS note (F3 fix).
- Oracle run restricts store to evidence sessions only (F4 fix).
- Summary uses aggregate values (F5 fix).
- Round-robin sampling across type groups (F6 fix).
- No dead MetricReport construction (F9 fix).
- All tunables are module-level CONSTANTS (F12 + constants).

Dataset source::

    HF: xiaowu0162/longmemeval-cleaned
    S  : longmemeval_s_cleaned.json

Usage — orchestrator smoke test (NOT a pytest; documented in module
docstring per R8)::

    python -m eval.adapter_longmemeval --model mxbai
    python -m eval.adapter_longmemeval --model fake  # test-mode only

No tantu_core imports — standalone eval module.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

from eval._lmes_dataset import (
    PROBE_TIMEOUT_S,
    SAMPLE_FALLBACK_N,
    SAMPLE_SEED,
    ParsedInstance,
    _append_results,
    _build_instance_store,
    _probe_timing,
    _sample_instances,
    build_global_corpus,
    download_dataset,
    download_oracle,
    embed_corpus,
    file_sha256,
    parse_dataset,
    write_annotation,
)
from eval._store.types import Hit
from eval.embeddings import (
    EmbeddingProvider,
    FakeEmbedder,
    SentenceTransformersProvider,
)
from eval.layer1 import Layer1Retriever
from eval.layer2 import Layer2Retriever
from eval.metrics import (
    DEFAULT_K,
    MetricReport,
    RetrievalTiming,
    first_reciprocal_rank,
    get_write_costs,
    recall_at_k,
    reset_write_costs,
    tokens_loaded,
)

# -- Evaluate one instance (F1: turn-id space; F4: oracle mode) --


def _evaluate_instance(
    provider: EmbeddingProvider,
    instance: ParsedInstance,
    variant_name: str,
    embed_cache: dict[str, list[float]],
    k: int = DEFAULT_K,
    *,
    oracle: bool = False,
) -> tuple[MetricReport, float, float, dict[str, float]]:
    """Evaluate one instance with a single variant.

    (F1 fix) Translates hits from memory_id space to turn_id space
    BEFORE recall_at_k / first_reciprocal_rank / content-lookup, so
    that source_chunk_ids (turn_ids) are compared in the same space.

    (F4 fix) When ``oracle=True``, the instance store is built with
    only the answer-session turns (evidence sessions), producing a
    genuinely different evaluation.

    Args:
        provider: Embedding provider.
        instance: ParsedInstance with turn metadata.
        variant_name: Variant key (``layer1`` or ``layer2``).
        embed_cache: Global embedding cache.
        k: Top-k for recall@k.
        oracle: If True, restrict store to evidence sessions only.

    Returns:
        Tuple of (report, mean_latency_s, evidence_turn_coverage, stats).
    """
    # Build per-instance store with pre-embedded turns
    store, turn_id_to_memory_id = _build_instance_store(provider, instance, embed_cache)
    # (F4) Oracle mode: filter turns to evidence sessions only
    if oracle:
        evidence_turn_ids = list(instance.answer_turn_set)
        if evidence_turn_ids:
            _keep_rows: set[int] = set()
            for rowid, idem_key in store.conn.execute(
                "SELECT rowid, idempotency_key FROM memories"
            ).fetchall():
                for tid in evidence_turn_ids:
                    if idem_key == f"lmes:{tid}":
                        _keep_rows.add(rowid)
                        break
            _ph = ",".join("?" * len(_keep_rows)) if _keep_rows else "NULL"
            if _keep_rows:
                store.conn.execute(
                    f"DELETE FROM memories_fts WHERE rowid NOT IN ({_ph})",
                    list(_keep_rows),
                )
                store.conn.execute(
                    f"DELETE FROM memories_vec WHERE memory_id NOT IN ({_ph})",
                    list(_keep_rows),
                )
                store.conn.execute(
                    f"DELETE FROM memories WHERE rowid NOT IN ({_ph})",
                    list(_keep_rows),
                )
            else:
                store.conn.execute("DELETE FROM memories_fts")
                store.conn.execute("DELETE FROM memories_vec")
                store.conn.execute("DELETE FROM memories")
            store.conn.commit()

    # Attach mapping so evidence coverage can resolve turn_ids
    instance.turn_id_to_memory_id = turn_id_to_memory_id

    # (F1) Build reverse lookup: memory_id → turn_id
    memory_id_to_turn_id: dict[str, str] = {
        v: k for k, v in turn_id_to_memory_id.items()
    }

    try:
        # Reset write costs for this variant
        reset_write_costs()

        # Build retriever — duck-typed callable (F9)
        retriever: Any
        if variant_name == "layer1":
            retriever = Layer1Retriever(provider, store, k=k)
        elif variant_name == "layer2":
            retriever = Layer2Retriever(provider, store, k=k)
        else:
            raise ValueError(f"unknown variant {variant_name!r}")

        # content_lookup: turn_id → content
        content_lookup: dict[str, str] = instance.turn_contents

        # Single-query evaluation
        timing = RetrievalTiming()
        timing.mark_routing()
        hits = retriever(instance.qa_pair)
        timing.mark_search()
        timing.mark_ranking()
        timing.finalize()

        # (F1) Translate hits' memory_ids → turn_ids BEFORE recall
        translated_hits: list[Hit] = [
            Hit(
                memory_id=memory_id_to_turn_id.get(h["memory_id"], h["memory_id"]),
                score=h["score"],
                rank=h["rank"],
            )
            for h in hits
        ]

        # source_chunk_ids are turn_ids — same space as translated hits
        relevant = set(instance.qa_pair["source_chunk_ids"])
        recall_score = (
            recall_at_k(translated_hits, relevant, k=k) if translated_hits else 0.0
        )
        rr_score = (
            first_reciprocal_rank(translated_hits, relevant) if translated_hits else 0.0
        )
        # Content lookup using translated (turn_id) space
        if content_lookup and translated_hits:
            contents = [
                content_lookup[h["memory_id"]]
                for h in translated_hits
                if content_lookup.get(h["memory_id"]) is not None
            ]
            total_tokens = tokens_loaded(contents)
        else:
            total_tokens = 0

        # F1 fix: evidence coverage uses turn_ids (same space as translated_hits)
        if translated_hits and instance.answer_turn_set:
            found = {
                h["memory_id"] for h in translated_hits[:k]
            } & instance.answer_turn_set
            evidence_coverage = len(found) / len(instance.answer_turn_set)
        else:
            evidence_coverage = 0.0

        # Per-ability report (single instance)
        report = MetricReport(
            recall=recall_score,
            mrr=rr_score,
            tokens_loaded=total_tokens,
            timings=[timing],
            write_costs=get_write_costs(),
            per_ability={
                instance.qa_pair["ability_tag"]: MetricReport(
                    recall=recall_score,
                    mrr=rr_score,
                    tokens_loaded=total_tokens,
                    timings=[timing],
                    write_costs={},
                    per_ability={},
                )
            },
        )

        mean_latency = timing.total

        stats: dict[str, float] = {
            "unique_embeds": len(instance.turn_ids),
            "turn_count": len(instance.turn_ids),
            "recall": report.recall,
            "mrr": report.mrr,
            "evidence_turn_coverage": evidence_coverage,
        }

        return report, mean_latency, evidence_coverage, stats
    finally:
        store.close()


def run_adapter(
    model: str = "mxbai",
    variants: list[str] | None = None,
    k: int = DEFAULT_K,
    sample_size: int | None = None,
) -> dict[str, Any]:
    """Run the full LongMemEval-S adapter evaluation.

    Downloads the dataset (if needed), builds the global turn corpus,
    embeds globally, runs timing probe, then executes layer1 and layer2
    evaluation.  Results are appended to ``eval/RESULTS.md``.

    (F4 fix) Runs both full and oracle variants — oracle restricts each
    instance's store to only its answer-session turns (evidence sessions).

    Args:
        model: Embedding model short name (``fake`` or ``mxbai``).
        variants: Variants to run. Defaults to ``["layer1", "layer2"]``.
        k: Top-k for recall@k.
        sample_size: Force a specific sample size. If ``None``, uses
            probe-based selection (full if ≤ 1200s projected).

    Returns:
        Summary dict with run statistics.
    """
    if variants is None:
        variants = ["layer1", "layer2"]

    results_path = Path(__file__).parent / "RESULTS.md"

    # --- Download dataset ---
    dataset_path = download_dataset()
    dataset_sha = file_sha256(dataset_path)
    oracle_path = download_oracle()
    oracle_sha = file_sha256(oracle_path) if oracle_path else None
    print(f"Dataset SHA-256: {dataset_sha}")

    # --- Parse dataset ---
    raw_instances = parse_dataset(dataset_path)
    print(f"Loaded {len(raw_instances)} instances")

    # --- Build global corpus ---
    global_turns, parsed = build_global_corpus(raw_instances)
    print(
        f"Global corpus: {len(global_turns)} unique turns across "
        f"{len(parsed)} instances"
    )

    # --- Construct provider ---
    if model == "fake":
        provider: EmbeddingProvider = FakeEmbedder(dim=384)
    else:
        provider = SentenceTransformersProvider(
            model_name="mixedbread-ai/mxbai-embed-large-v1",
            dim=1024,
            cache_folder=str(
                Path.home() / ".cache" / "tantu" / "sentence-transformers"
            ),
        )

    # --- Embed global corpus ONCE ---
    print(f"Embedding {len(global_turns)} unique turns ...")
    embed_cache = embed_corpus(provider, global_turns)
    print(f"  Embedded {len(embed_cache)} unique turns")

    # --- Timing probe (R3) ---
    probe_exceeded = False  # (F3) flag for annotation
    if sample_size is None:
        final_sample_size, probe_stats = _probe_timing(provider, parsed, embed_cache)
    else:
        final_sample_size = sample_size
        probe_stats = {
            "probe_count": sample_size,
            "probe_elapsed_s": 0.0,
            "projected_500_s": 0.0,
            "final_sample_size": sample_size,
        }

    is_full = final_sample_size is not None and final_sample_size >= len(parsed)

    # (F3) Probe-failed path: fallback to fixed sample
    if not is_full and final_sample_size is None:
        final_sample_size = SAMPLE_FALLBACK_N
        probe_exceeded = True
        print(
            f"  Probe exceeded budget ({probe_stats.get('projected_500_s', '?')}s > "
            f"{PROBE_TIMEOUT_S}s) — using fixed sample of {final_sample_size}"
        )

    # --- Select instances ---
    if is_full:
        instances = parsed
    else:
        assert final_sample_size is not None
        instances = _sample_instances(parsed, final_sample_size, seed=SAMPLE_SEED)

    print(
        f"Running with {len(instances)} instances ({'full' if is_full else 'sampled'})"
    )

    # --- Run variants (both full and oracle, F4) ---
    all_results: dict[str, dict[str, list[MetricReport]]] = {}
    all_latencies: dict[str, dict[str, list[float]]] = {}
    all_coverage: dict[str, dict[str, list[float]]] = {}

    for variant in variants:
        for run_tag, oracle_mode in [("full", False), ("oracle", True)]:
            variant_reports: list[MetricReport] = []
            variant_latencies: list[float] = []
            variant_coverage: list[float] = []

            print(f"\nVariant: {variant} ({run_tag})")
            t0 = time.monotonic()

            for idx, inst in enumerate(instances):
                try:
                    report, mean_lat, coverage, _ = _evaluate_instance(
                        provider, inst, variant, embed_cache, k=k, oracle=oracle_mode
                    )
                    variant_reports.append(report)
                    variant_latencies.append(mean_lat)
                    variant_coverage.append(coverage)
                except Exception as exc:
                    print(f"  Instance {idx} ({inst['question_id']}) FAILED: {exc}")
                    report = MetricReport(
                        recall=0.0,
                        mrr=0.0,
                        tokens_loaded=0,
                        timings=[],
                        write_costs={},
                        per_ability={},
                    )
                    variant_reports.append(report)
                    variant_latencies.append(0.0)
                    variant_coverage.append(0.0)

                if (idx + 1) % 10 == 0:
                    elapsed = time.monotonic() - t0
                    remaining = (len(instances) - idx - 1) * (elapsed / (idx + 1))
                    print(
                        f"  [{idx + 1}/{len(instances)}] elapsed={elapsed:.1f}s "
                        f"remaining≈{remaining:.0f}s"
                    )

            total_elapsed = time.monotonic() - t0

            # (F2) Aggregate: collect per-instance values, then mean
            recalls = [r.recall for r in variant_reports]
            mrrs = [r.mrr for r in variant_reports]
            total_tokens = sum(r.tokens_loaded for r in variant_reports)

            # Per-ability: collect per-instance recall, then mean per tag
            per_ability_agg: dict[str, list[float]] = {}
            for r in variant_reports:
                for tag, sub_report in r.per_ability.items():
                    per_ability_agg.setdefault(tag, []).append(sub_report.recall)

            agg_per_ability: dict[str, float] = {}
            for tag, recalls_list in per_ability_agg.items():
                agg_per_ability[tag] = (
                    sum(recalls_list) / len(recalls_list) if recalls_list else 0.0
                )

            agg_report = MetricReport(
                recall=sum(recalls) / len(recalls) if recalls else 0.0,
                mrr=sum(mrrs) / len(mrrs) if mrrs else 0.0,
                tokens_loaded=total_tokens,
                timings=[],
                write_costs=get_write_costs(),
                per_ability={
                    tag: MetricReport(
                        recall=agg_per_ability[tag],
                        mrr=0.0,
                        tokens_loaded=0,
                        timings=[],
                        write_costs={},
                        per_ability={},
                    )
                    for tag in agg_per_ability
                },
            )

            mean_latency = (
                sum(variant_latencies) / len(variant_latencies)
                if variant_latencies
                else 0.0
            )

            all_results.setdefault(variant, {})[run_tag] = variant_reports
            all_latencies.setdefault(variant, {})[run_tag] = variant_latencies
            all_coverage.setdefault(variant, {})[run_tag] = variant_coverage

            # (F5) Write using aggregate values
            _append_results(
                results_path,
                model_id=provider.model_id(),
                variant=variant,
                dataset_tag=f"longmemeval_{run_tag}",
                report=agg_report,
                mean_latency=mean_latency,
            )

            print(
                f"  {variant}/{run_tag}: recall@{k}={agg_report.recall:.4f} "
                f"mrr={agg_report.mrr:.4f} "
                f"tokens={total_tokens} "
                f"elapsed={total_elapsed:.1f}s"
            )

    # --- Write annotation ---
    write_annotation(
        results_path,
        model_id=provider.model_id(),
        dataset_sha=dataset_sha,
        oracle_sha=oracle_sha,
        sample_size=len(instances),
        sample_seed=17 if not is_full else 0,
        is_full=is_full,
        probe_stats=probe_stats,
        probe_exceeded=probe_exceeded,
    )

    # --- Summary ---
    summary: dict[str, Any] = {
        "dataset_sha": dataset_sha,
        "oracle_sha": oracle_sha,
        "model_id": provider.model_id(),
        "total_instances": len(parsed),
        "unique_turns": len(global_turns),
        "final_sample_size": len(instances),
        "is_full": is_full,
        "variants": {},
        "probe_stats": probe_stats,
    }
    for variant in variants:
        for run_tag in ["full", "oracle"]:
            vdata = all_results[variant][run_tag]
            if not vdata:
                continue
            # (F5) Use aggregate values, not first instance
            summary["variants"].setdefault(f"{variant}_{run_tag}", {})
            summary["variants"][f"{variant}_{run_tag}"] = {
                "recall": sum(r.recall for r in vdata) / len(vdata),
                "mrr": sum(r.mrr for r in vdata) / len(vdata),
                "mean_latency": (
                    sum(all_latencies[variant][run_tag])
                    / len(all_latencies[variant][run_tag])
                    if all_latencies[variant][run_tag]
                    else 0.0
                ),
                "mean_coverage": (
                    sum(all_coverage[variant][run_tag])
                    / len(all_coverage[variant][run_tag])
                    if all_coverage[variant][run_tag]
                    else 0.0
                ),
            }

    print(f"\n{'=' * 60}")
    print("LongMemEval-S evaluation complete")
    print(f"  Dataset: {len(parsed)} instances, {len(global_turns)} unique turns")
    print(f"  Model: {provider.model_id()}")
    for key, vdata in summary["variants"].items():
        print(
            f"  {key}: recall@{k}={vdata['recall']:.4f} "
            f"mrr={vdata['mrr']:.4f} "
            f"coverage={vdata['mean_coverage']:.4f}"
        )
    print(f"Results appended to {results_path}")

    return summary


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Usage::

        python -m eval.adapter_longmemeval --model mxbai
        python -m eval.adapter_longmemeval --model fake
        python -m eval.adapter_longmemeval --model fake --k 5
        python -m eval.adapter_longmemeval --model fake \
            --variants layer1 layer2

    Args:
        argv: Command-line arguments (defaults to ``sys.argv[1:]``).

    Returns:
        Exit code (0 = success, 1 = error).
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="LongMemEval-S adapter — ingestion + retrieval evaluation",
    )
    parser.add_argument(
        "--model",
        default="fake",
        choices=["fake", "mxbai"],
        help="Embedding model (default: fake for tests)",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_K,
        help=f"Top-k for recall@k (default: {DEFAULT_K})",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["layer1", "layer2"],
        help="Variants to run (default: layer1 layer2)",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Force sample size (skip probe)",
    )
    args = parser.parse_args(argv)

    try:
        run_adapter(
            model=args.model,
            variants=args.variants,
            k=args.k,
            sample_size=args.sample_size,
        )
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
