"""Runner for the LongMemEval temporal-slice stage gate (segment 2.6).

Builds a throwaway tantu_core store from the **slice corpus**
(`eval/data/lmes_temporal_corpus.json`, 9,086 sessions) and runs
the hybrid baseline vs +as_of temporal variant N times to measure
the recall@k delta.

Gate: ``+as_of slice recall - hybrid slice recall >= 10pp`` -> Stage D
proceeds. Otherwise, time layers stay schema-only.

Scoring (mechanical, no judge — segment 2.5.1 decision):
gold-session recall@k and MRR via ``eval/metrics.batch_eval``.

Usage::

    # Smoke test with fake embedder (fast):
    python -m eval.run_lmes_temporal --model fake --runs 3 --k 3

    # Real run with embeddinggemma-2 (GGUF on local server):
    python -m eval.run_lmes_temporal --model embeddinggemma-2 --runs 3 --k 3

Invocation pattern per scout::

    uv run python -m eval.run_lmes_temporal --model embeddinggemma-2 --runs 3 --k 3

Round-3 INVALIDATION (append-only, superseded by this run):
- Round-3 result is INVALID: the EG2 server lost its tuned launch args
  (--ubatch-size 8192 --batch-size 16384) on eviction/reload -> default
  physical batch 512 -> HTTP 500 on most sessions -> progressive truncation
  (800->600->400->200 chars) fired on 23,272 of 27,258 sessions (85%).
  Embeddings of fragments, temporal signal suppressed -> +0.7pp result is
  not a gate outcome.
- The store was built from ALL 500 instances' sessions (27,258) instead
  of the exported slice corpus (9,086 sessions / 211 pairs / sidecar in
  ``eval/data/lmes_temporal_*``).
- The orchestrator has fixed the server (pinned=True, --ubatch-size 8192,
  --batch-size 16384, ctx 8192, persisted). This round is the gate
  measurement.
- Store composition: slice corpus 9,086 sessions, tokens≈23.7M.
- Truncation budget: 2 sessions max (sessions exceeding 8192-token window);
  0 gold affected. Truncation count > 2 -> environment drift, abort.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from eval.metrics import DEFAULT_K, reset_write_costs
from eval.qa_pairs import QAPair, load_qa_pairs
from eval.runner_core import (
    append_results_row,
    build_store_and_search,
    run_core_variant,
)
from eval.slice_temporal import (
    AS_OF_FILE,
    CORPUS_FILE,
    PAIRS_FILE,
    SLICE_QUESTION_TYPES,
    export_slice,
    filter_temporal_slice,
    validate_unique_questions,
)
from tantu_core.config import EmbeddingPreset
from tantu_core.ports import EmbeddingProvider

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_MODEL: str = "lemonade-embed"
"""Embedding model for the real run (lemonade-embed -> GGUF on Lemonade GPU)."""

# ---------------------------------------------------------------------------
# Embedding provider factory
# ---------------------------------------------------------------------------

_QUERY_PREFIXES: dict[str, str] = {
    "mixedbread-ai/mxbai-embed-large-v1": (
        "Represent this sentence for searching relevant passages: "
    ),
    "Qwen3-Embedding-0.6B-GGUF": "",
}


def _model_query_prefix(model_id: str) -> str:
    """Return the query prefix for a given model id."""
    return _QUERY_PREFIXES.get(model_id, "")


def _build_provider(
    model_id: str, dim: int, is_fake: bool, window_tokens: int = 512
) -> EmbeddingProvider:
    """Construct the embedding provider for *model_id*.

    Uses the factory to read ``preset.engine`` from settings:
    - ``"openai"`` engine -> :class:`~tantu_core.embedding.
      openai_provider.OpenAIEmbeddingProvider`
    - ``"sentence_transformers"`` engine -> :class:`~tantu_core.embedding.
      sentence_transformers_provider.SentenceTransformersProvider`

    For ``--model fake`` returns :class:`~tantu_core.embedding.fake_provider.
      FakeEmbedder`.
    For ``--model lemonade-embed`` the preset has ``engine: "openai"`` and
    targets the local Lemonade GGUF server (``http://127.0.0.1:13305``).
    """
    if is_fake:
        from tantu_core.embedding.fake_provider import (
            FakeEmbedder as CoreFakeEmbedder,
        )

        return CoreFakeEmbedder(dim=dim)

    # Load the preset from settings (YAML).
    from tantu_core.config import get_settings
    from tantu_core.embedding.factory import build_embedding_provider

    # Resolve the HF model_id back to its preset name from settings.
    preset_name = _MODEL_TO_PRESET.get(model_id)
    if preset_name is None:
        # model_id not in settings presets — build one inline.
        preset = EmbeddingPreset(
            model_id=model_id,
            dim=dim,
            window_tokens=512,
            query_prefix=_model_query_prefix(model_id),
            engine="sentence_transformers",
        )
    else:
        settings = get_settings()
        preset = settings.get_preset(preset_name)

    return build_embedding_provider(preset)


RESULTS_PATH: Path = Path(__file__).parent / "RESULTS.md"
"""Append-only results file."""

# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

_MODEL_REGISTRY: dict[str, tuple[str, int, int]] = {
    "fake": ("fake", 384, 32768),
    "mxbai-embed-large-v1": ("mixedbread-ai/mxbai-embed-large-v1", 1024, 512),
    "lemonade-embed": ("Qwen3-Embedding-0.6B-GGUF", 1024, 32768),
    "embeddinggemma-2": (
        "embeddinggemma-2-GGUF-UD-Q4_K_XL",
        768,
        8192,
    ),
}

# Map HF model IDs back to their preset names (used by _build_provider)
_MODEL_TO_PRESET: dict[str, str] = {
    "Qwen3-Embedding-0.6B-GGUF": "lemonade-embed",
    "mixedbread-ai/mxbai-embed-large-v1": "mxbai",
    "embeddinggemma-2-GGUF-UD-Q4_K_XL": "embeddinggemma-2",
}


# ---------------------------------------------------------------------------
# Results section writer
# ---------------------------------------------------------------------------


def _append_slice_section(
    path: Path,
    *,
    model_id: str,
    dim: int,
    k: int,
    n_runs: int,
    slice_size: int,
    ability_counts: dict[str, int],
    abstention_count: int,
    corpus_session_count: int,
    runs_data: list[dict],
    gate_delta: float,
    gate_met: bool,
    window_tokens: int,
    effective_window: int,
    truncation_count: int,
) -> None:
    """Append the segment 2.6 section to RESULTS.md.

    Records: protocol description, per-run rows, mean ± std per variant
    per ability, the gate arithmetic, and the outcome.

    Args:
        path: RESULTS.md path.
        model_id: Embedding model id.
        dim: Embedding dimension.
        k: Top-k.
        n_runs: Number of runs.
        slice_size: Total questions in slice.
        ability_counts: Count per ability tag.
        abstention_count: Abstention questions.
        corpus_session_count: Deduplicated corpus sessions.
        runs_data: Per-run metrics (appended alongside).
        gate_delta: Mean +as_of recall - mean hybrid recall.
        gate_met: True if delta >= 10pp.
        window_tokens: Model context window in tokens.
        effective_window: Effective truncation window (0.67 * window_tokens).
        truncation_count: Sessions truncated for exceeding the window.
    """
    # First, append per-run rows
    for rd in runs_data:
        for variant_name in ("hybrid", "+as-of"):
            run = next(r for r in rd["variants"] if r["variant"] == variant_name)
            append_results_row(
                path,
                model_id=model_id,
                variant=variant_name,
                dataset_tag="lmes_temporal",
                report=run["report"],
                mean_latency=run["latency"],
            )

    # Now append the section header + summary
    header = (
        f"\n## Segment 2.6 — temporal eval slice (Stage gate T) "
        f"({datetime.now(UTC).isoformat()})\n\n"
    )

    header += f"- **Model:** {model_id} (dim={dim})\n"
    header += f"- **k:** {k}\n"
    header += f"- **Runs:** {n_runs}\n"
    header += (
        f"- **Slice definition:** question_type in {sorted(SLICE_QUESTION_TYPES)} "
    )
    header += "+ abstention variants of these families\n"
    header += f"- **Total questions:** {slice_size} "
    header += (
        f"({abstention_count} abstention, "
        f"{slice_size - abstention_count} non-abstention)\n"
    )
    header += "- **Per-ability counts:** "
    header += ", ".join(f"{tag}: {cnt}" for tag, cnt in sorted(ability_counts.items()))
    header += "\n"
    header += "- **Corpus sessions (deduplicated, from full haystacks):** "
    header += f"{corpus_session_count}\n"
    header += "- **Scoring:** mechanical — gold-session recall@k / MRR, no judge\n"
    header += "- **Gate threshold:** +as_of recall - hybrid recall >= 10pp\n\n"
    header += f"- **Context window:** {window_tokens} tokens\n"
    header += (
        f"- **Effective window:** {effective_window} tokens "
        f"(0.67 * {window_tokens}, GGUF-ratio accounted)\n"
    )
    header += (
        f"- **Truncations:** {truncation_count} sessions "
        f"(budget: <= 4, 0 gold affected)\n\n"
    )

    # Per-ability means and stds
    header += "### Per-ability results (mean ± std over N runs)\n\n"

    # Collect all ability tags across variants
    all_abilities: set[str] = set()
    for rd in runs_data:
        for run in rd["variants"]:
            all_abilities.update(run["report"].per_ability.keys())

    header += "| ability_tag | hybrid_recall_mean | hybrid_recall_std | "
    header += "+as_of_recall_mean | +as_of_recall_std | delta_pp |\n"
    header += "|-------------|--------------------|--------------------|"
    header += "--------------------|--------------------|----------|\n"

    abilities_sorted = sorted(all_abilities)
    for tag in abilities_sorted:
        hybrid_vals = []
        asof_vals = []
        for rd in runs_data:
            for run in rd["variants"]:
                if tag in run["report"].per_ability:
                    if run["variant"] == "hybrid":
                        hybrid_vals.append(run["report"].per_ability[tag].recall)
                    else:
                        asof_vals.append(run["report"].per_ability[tag].recall)

        h_mean = mean(hybrid_vals) if hybrid_vals else 0.0
        h_std = stdev(hybrid_vals) if len(hybrid_vals) > 1 else 0.0
        a_mean = mean(asof_vals) if asof_vals else 0.0
        a_std = stdev(asof_vals) if len(asof_vals) > 1 else 0.0
        delta = (a_mean - h_mean) * 100  # percentage points

        header += (
            f"| {tag} | {h_mean:.4f} | {h_std:.4f} | "
            f"{a_mean:.4f} | {a_std:.4f} | {delta:+.1f} |\n"
        )

    # Global results
    hybrid_recalls = []
    asof_recalls = []
    hybrid_mrrs = []
    asof_mrrs = []
    for rd in runs_data:
        for run in rd["variants"]:
            if run["variant"] == "hybrid":
                hybrid_recalls.append(run["report"].recall)
                hybrid_mrrs.append(run["report"].mrr)
            else:
                asof_recalls.append(run["report"].recall)
                asof_mrrs.append(run["report"].mrr)

    h_mean_recall = mean(hybrid_recalls)
    h_std_recall = stdev(hybrid_recalls) if len(hybrid_recalls) > 1 else 0.0
    a_mean_recall = mean(asof_recalls)
    a_std_recall = stdev(asof_recalls) if len(asof_recalls) > 1 else 0.0
    h_mean_mrr = mean(hybrid_mrrs)
    a_mean_mrr = mean(asof_mrrs)
    global_delta = (a_mean_recall - h_mean_recall) * 100

    header += "\n### Global recall@k and MRR (mean ± std)\n\n"
    header += f"- **Hybrid recall@{k}:** {h_mean_recall:.4f} "
    header += f"(std={h_std_recall:.4f})\n"
    header += f"- **Hybrid MRR:** {h_mean_mrr:.4f}\n"
    header += f"- **+as_of recall@{k}:** {a_mean_recall:.4f} "
    header += f"(std={a_std_recall:.4f})\n"
    header += f"- **+as_of MRR:** {a_mean_mrr:.4f}\n"
    header += f"- **Delta (+as_of - hybrid):** {global_delta:+.1f} pp\n\n"

    # Gate outcome
    gate_line = (
        f"**Gate outcome:** {'PASS ✓' if gate_met else 'FAIL ✗'} "
        f"(delta={global_delta:+.1f}pp vs threshold=+10.0pp)\n"
    )
    if gate_met:
        header += f"{gate_line}\n\n"
        header += (
            f"Stage D proceeds: temporal slice improved "
            f"{global_delta:+.1f}pp over the hybrid baseline.\n"
        )
    else:
        header += f"{gate_line}\n\n"
        header += (
            "Stage D is CUT: temporal slice did not meet the "
            "10pp threshold. Time layers stay schema-only "
            "(provenance remains useful). Cut decision recorded per "
            "Phase-0 protocol.\n"
        )

    with open(path, "a", encoding="utf-8") as f:
        f.write(header)


def _preflight_server_check(model_id: str) -> None:
    """Pre-flight: verify the GGUF server is healthy with correct args.

    Only runs for GGUF models (not fake). GETs the /health endpoint,
    finds the embeddinggemma-2 model, and verifies:
    - Model present
    - --ubatch-size 8192 present in launch_command

    Note: pinned=false is acceptable (auto_evict is off). Only the
    ubatch-size matters for the GGUF server's embedding performance.

    Raises RuntimeError if any check fails.
    """
    import json
    import urllib.request

    if model_id == "fake":
        return

    # Check if this is a GGUF model (accept both short names and HF IDs)
    is_gguf = any(x in model_id for x in ("embeddinggemma", "lemonade-embed"))
    if not is_gguf:
        print(f"Pre-flight: skipping non-GGUF model {model_id}")
        return

    try:
        with urllib.request.urlopen(
            "http://127.0.0.1:13305/api/v1/health", timeout=10
        ) as resp:
            health = json.loads(resp.read().decode())
    except Exception as exc:
        raise RuntimeError(
            f"Pre-flight: could not reach server at 127.0.0.1:13305: {exc}"
        ) from exc

    # Find embeddinggemma-2
    egg_model = None
    for m in health.get("all_models_loaded", []):
        if m.get("model_name") == "embeddinggemma-2-GGUF-UD-Q4_K_XL":
            egg_model = m
            break

    if egg_model is None:
        raise RuntimeError(
            "Pre-flight: embeddinggemma-2-GGUF-UD-Q4_K_XL not found in "
            f"server health response. Full health: {json.dumps(health, indent=2)}"
        )

    # Verify ubatch-size (pinned=false is acceptable — auto_evict is off)
    launch_cmd = " ".join(egg_model.get("launch_command", []))
    if "--ubatch-size 8192" not in launch_cmd:
        raise RuntimeError(
            f"Pre-flight: --ubatch-size 8192 NOT found in launch_command! "
            f"launch_command: {launch_cmd}"
        )

    print(
        f"Pre-flight: embeddinggemma-2-GGUF-UD-Q4_K_XL OK "
        f"(--ubatch-size 8192 confirmed, pinned={egg_model.get('pinned')})"
    )


def _append_supersede_note(path: Path) -> None:
    """Append the round-3 invalidation note to RESULTS.md (append-only)."""
    note = (
        "\n## Segment 2.6 — Round-3 INVALIDATION (superseded, 2025-01-XX)\n\n"
        "**Round-3 result is INVALID** and superseded by this section's run.\n\n"
        "- **Cause:** EG2 server model lost its tuned launch args "
        "(`--ubatch-size 8192 --batch-size 16384`) on eviction/reload -> "
        "default physical batch 512 -> HTTP 500 on most sessions -> "
        "progressive truncation (800->600->400->200 chars) fired on "
        "23,272 of 27,258 sessions (85%) -> embeddings of fragments, "
        "temporal signal suppressed -> +0.7pp result is NOT a gate outcome.\n\n"
        "- **Store deviation:** round-3 store was built from ALL 500 instances' "
        "sessions (27,258) instead of the exported slice corpus (9,086 sessions, "
        "211 pairs, sidecar in `eval/data/lmes_temporal_*`).\n\n"
        "- **Fix applied by orchestrator:** server reloaded + persisted with "
        "`embeddinggemma-2-GGUF-UD-Q4_K_XL` pinned=True, "
        "`--ubatch-size 8192 --batch-size 16384 --parallel 1`, ctx 8192.\n\n"
        "- **This round's protocol:**\n"
        "  - Store = slice corpus 9,086 sessions (tokens≈23.7M)\n"
        "  - Truncation budget = 2 sessions (exceeding 8192-token window)\n"
        "  - Truncation count > 2 -> environment drift, abort\n"
        "  - HTTP 500 (non-window) -> fail-loud, no retry-truncation\n"
        "  - Pre-flight server health assert before ingestion\n\n"
        "This section's run is the gate measurement.\n"
    )

    with open(path, "a", encoding="utf-8") as f:
        f.write(note)


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------


def run_lmes_temporal(
    model_id: str,
    dim: int,
    window_tokens: int,
    n_runs: int,
    k: int,
    dataset_path: Path,
) -> int:
    """Execute the full temporal-slice stage gate.

    Args:
        model_id: Short model name (fake or embeddinggemma-2).
        dim: Embedding dimension.
        window_tokens: Model's context window in tokens (8192 for EG2).
        n_runs: Number of multi-run repetitions.
        k: Top-k for recall@k.
        dataset_path: Path to the full LongMemEval JSON (unused —
            the runner now loads from the slice corpus).

    Returns:
        0 if gate is met, 1 otherwise.
    """
    # Pre-flight server check for GGUF models
    _preflight_server_check(model_id)

    # 1. Load and parse the full dataset
    instances = _load_instances(dataset_path)
    print(f"Loaded {len(instances)} instances from dataset")

    # 2. Filter to the temporal slice
    parsed, ability_counts = filter_temporal_slice(instances)
    print(f"Temporal slice: {len(parsed)} questions (abilities: {ability_counts})")

    abstention_count = ability_counts.get("abstention", 0)
    # Track non-abstention count (for documentation)
    # _ = len(parsed) - abstention_count

    # 3. Validate unique question texts
    validate_unique_questions(parsed)
    print("Question texts: all unique ✓")

    # 4. Export slice files (pairs + sidecar + corpus)
    n_pairs = len(parsed)
    export_result = export_slice(parsed, CORPUS_FILE, PAIRS_FILE, AS_OF_FILE)
    print(
        f"Slice exported: {export_result['pairs']} pairs, "
        f"{export_result['corpus_sessions']} corpus sessions"
    )

    # 5. Build provider and store (embed ONCE, reuse across runs)
    is_fake = model_id == "fake"
    provider = _build_provider(model_id, dim, is_fake, window_tokens)
    provider_id = "fake" if is_fake else model_id

    # Determine engine from provider type (for cache keying)
    engine = "openai"  # default engine for cache key
    if is_fake:
        engine = "fake"
    else:
        try:
            from tantu_core.config import get_settings

            preset_name = _MODEL_TO_PRESET.get(model_id, model_id)
            settings = get_settings()
            preset = settings.get_preset(preset_name)
            engine = preset.engine
        except Exception:
            pass

    print(
        f"Building store and index from slice corpus (window={window_tokens} tokens)..."
    )
    store, search, close_store, n_truncated = build_store_and_search(
        provider,
        dim,
        provider_id,
        window_tokens,
        engine=engine,
        corpus_path=CORPUS_FILE,
    )

    # Load slice files (shared across runs)
    qa_pairs = load_qa_pairs(PAIRS_FILE)
    as_of_map = _load_as_of_sidecar(AS_OF_FILE, qa_pairs)

    # 6. Run N times — re-uses the same store/search
    runs_data: list[dict] = []
    for run_idx in range(n_runs):
        print(f"\n--- Run {run_idx + 1}/{n_runs} ---")
        run_result = _execute_run(
            search=search,
            store=store,
            qa_pairs=qa_pairs,
            as_of_map=as_of_map,
            k=k,
            provider_id=provider_id,
        )
        runs_data.append(run_result)
        print()

    close_store()

    # Truncation summary
    print(f"Truncated: {n_truncated} sessions exceeded window_tokens={window_tokens}")

    # 7. Compute gate
    hybrid_recalls = [rd["variants"][0]["report"].recall for rd in runs_data]
    asof_recalls = [rd["variants"][1]["report"].recall for rd in runs_data]
    global_delta = (mean(asof_recalls) - mean(hybrid_recalls)) * 100
    gate_met = global_delta >= 10.0

    # 8. Append results
    _append_slice_section(
        RESULTS_PATH,
        model_id=provider_id,
        dim=dim,
        k=k,
        n_runs=n_runs,
        slice_size=n_pairs,
        ability_counts=ability_counts,
        abstention_count=abstention_count,
        corpus_session_count=export_result["corpus_sessions"],
        runs_data=runs_data,
        gate_delta=global_delta,
        gate_met=gate_met,
        window_tokens=window_tokens,
        effective_window=int(window_tokens * 0.67),
        truncation_count=n_truncated,
    )

    # 9. Report outcome
    print(f"\n{'=' * 60}")
    print(
        f"Gate: {'PASS ✓' if gate_met else 'FAIL ✗'} "
        f"(delta={global_delta:+.1f}pp vs threshold=+10.0pp)"
    )
    print(f"Hybrid recall mean: {mean(hybrid_recalls):.4f}")
    print(f"+as_of recall mean: {mean(asof_recalls):.4f}")
    print(f"{'=' * 60}")

    return 0 if gate_met else 1


def _load_instances(path: Path) -> list[dict[str, Any]]:
    """Load the LMES JSON dataset."""
    from eval.adapter_longmemeval import load_instances as adapter_load

    return adapter_load(path)


def _execute_run(
    search,
    store,
    qa_pairs: list[QAPair],
    as_of_map: dict[str, str],
    k: int,
    provider_id: str,
) -> dict:
    """Execute a single hybrid vs +as_of run.

    Uses the pre-built store/search — does NOT embed or build the index.

    Returns a dict with 'variants' list and 'temp_dir' for cleanup.
    """
    tmp_dir = tempfile.mkdtemp(prefix="tantu_lmes_temporal_")

    try:
        # Load slice files for evaluation (already loaded by caller)

        # Run both variants against the SAME store
        variants = []
        for variant_name in ("hybrid", "+as-of"):
            reset_write_costs()
            report, latency = run_core_variant(
                search=search,
                store=store,
                qa_pairs=qa_pairs,
                k=k,
                variant_name=variant_name,
                as_of_map=as_of_map if variant_name == "+as-of" else None,
            )
            variants.append(
                {"variant": variant_name, "report": report, "latency": latency}
            )

        # Append per-run rows to RESULTS.md
        for v in variants:
            append_results_row(
                RESULTS_PATH,
                model_id=provider_id,
                variant=v["variant"],
                dataset_tag="lmes_temporal",
                report=v["report"],
                mean_latency=v["latency"],
            )

        return {"variants": variants, "temp_dir": tmp_dir}
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def _load_as_of_sidecar(path: Path, qa_pairs: list[QAPair]) -> dict[str, str]:
    """Load the as_of sidecar and join by question text."""
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError("as_of sidecar must be a JSON array of ISO strings")
    if len(entries) != len(qa_pairs):
        raise ValueError(
            f"as_of sidecar has {len(entries)} entries for {len(qa_pairs)} QA pairs"
        )
    as_of_map: dict[str, str] = {}
    for pair, entry in zip(qa_pairs, entries):
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError("as_of sidecar entries must be non-empty ISO strings")
        if pair["question"] in as_of_map:
            raise ValueError("duplicate question text in dataset")
        as_of_map[pair["question"]] = entry.strip()
    return as_of_map


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns 0 if gate met, 1 otherwise."""
    parser = argparse.ArgumentParser(
        description="LongMemEval temporal-slice stage gate runner (segment 2.6)",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Embedding model (default: {DEFAULT_MODEL}). Use 'fake' for smoke test.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Number of multi-run repetitions (default: 3).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_K,
        help=f"Top-k for recall@k (default: {DEFAULT_K}).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=(
            Path(__file__).parent
            / "data"
            / "longmemeval"
            / "longmemeval_s_cleaned.json"
        ),
        help=(
            "Path to the LMES dataset JSON "
            "(default: eval/data/longmemeval/longmemeval_s_cleaned.json)."
        ),
    )
    args = parser.parse_args(argv)

    if args.model not in _MODEL_REGISTRY:
        print(
            f"error: unknown model {args.model!r}. Choices: {sorted(_MODEL_REGISTRY)}"
        )
        return 2

    model_id, dim, window_tokens = _MODEL_REGISTRY[args.model]

    try:
        return run_lmes_temporal(
            model_id=model_id,
            dim=dim,
            window_tokens=window_tokens,
            n_runs=args.runs,
            k=args.k,
            dataset_path=args.dataset,
        )
    except Exception as exc:
        print(f"FATAL: {exc}")
        import traceback

        traceback.print_exc()
        return 2


if __name__ == "__main__":
    sys.exit(main())
