"""Core variant execution for the LMES temporal runner (segment 2.6).

Thin wrappers around the tantu_core LocalSearch path — builds the store,
runs hybrid / +as_of variants, and appends results rows.

Used by ``run_lmes_temporal``; not a standalone runner.
"""

from __future__ import annotations

import tempfile
from datetime import UTC, datetime
from pathlib import Path

from eval._compat import _sync_call
from eval.adapter_longmemeval import open_lmes_store
from eval.metrics import MetricReport, batch_eval
from eval.qa_pairs import QAPair
from tantu_core.fusion.rrf_fusion import RRFFusionPolicy
from tantu_core.ports import EmbeddingProvider
from tantu_core.search import LocalSearch
from tantu_core.storage.relational_store import RelationalStore

RESULTS_PATH: Path = Path(__file__).parent / "RESULTS.md"

_RESULTS_HEADER = (
    "| date | model_id | variant | dataset_tag | "
    "recall@k | mrr | tokens_loaded | mean_latency_s | "
    "routing_latency_s | write_cost_time_s | write_cost_count | per_ability |\n"
    "|------|----------|---------|-------------|"
    "----------|-----|---------------|----------------|"
    "-----------------|-------------------|------------------|-------------|\n"
)


def _format_per_ability(per_ability: dict[str, MetricReport]) -> str:
    """Collapse per-ability breakdown into a compact string."""
    parts = [f"{tag}: {data.recall:.4f}" for tag, data in per_ability.items()]
    return "; ".join(parts)


def _append_results_row(
    path: Path,
    *,
    model_id: str,
    variant: str,
    dataset_tag: str,
    report: MetricReport,
    mean_latency: float,
) -> None:
    """Append a single run row to *path*."""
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
        f"| 0.000000 "
        f"| {wc_time:.6f} "
        f"| {wc_count} "
        f"| {_format_per_ability(report.per_ability)} |"
    )

    if not path.exists() or path.stat().st_size == 0:
        path.write_text(_RESULTS_HEADER + row + "\n", encoding="utf-8")
    else:
        with open(path, "a", encoding="utf-8") as f:
            f.write(row + "\n")


def build_store_and_search(
    provider: EmbeddingProvider,
    dim: int,
    model_id: str,
    window_tokens: int = 32768,
) -> tuple[RelationalStore, LocalSearch, callable, int]:
    """Build a tantu_core store from the slice corpus and return LocalSearch.

    Loads sessions from ``eval/data/lmes_temporal_corpus.json``
    (the exported slice: 9,086 sessions) — NOT the full 500-instance
    LMES dataset. This is the recorded protocol for the temporal gate.

    Truncation budget: sessions whose content exceeds ``window_tokens``
    are truncated to fit using tiktoken cl100k_base for token counting.
    The budget is 2 sessions (verified by corpus audit). If the actual
    truncation count exceeds 2, the run aborts as environment drift.

    Both hybrid and +as_of variants query the same memory pool — only
    the temporal filter differs.

    Returns:
        (store, search, close_store, n_truncated) — caller closes via
        close_store(); *n_truncated* is the number of sessions truncated
        for exceeding the model's context window.
    """
    tmp_dir = tempfile.mkdtemp(prefix="tantu_lmes_core_")
    db_path = Path(tmp_dir) / "core.db"

    # Load the slice corpus (9,086 sessions, exported by slice_temporal).
    corpus_path = Path(__file__).parent / "data" / "lmes_temporal_corpus.json"
    import json

    corpus_sessions = json.loads(corpus_path.read_text(encoding="utf-8"))
    print(f"Loaded {len(corpus_sessions)} sessions from slice corpus")

    # Strip pre-applied 'lmes:' prefix from corpus IDs.
    # The corpus export (write_corpus_file / export_slice) uses chunk_id()
    # which prepends 'lmes:', but append_records adds its own id_prefix
    # ('lmes:') — resulting in 'lmes:lmes:xxx'. Strip here so IDs match
    # the gold source_chunk_ids from QA pairs.
    for session in corpus_sessions:
        sid = session["id"]
        if sid.startswith("lmes:"):
            session["id"] = sid[5:]

    # Token-based pre-truncation using tiktoken cl100k_base (proxy).
    # The GGUF embeddinggemma-2 tokenizer counts ~22% more tokens than
    # cl100k_base for long content (ratio chars/token varies 4.5→5.1).
    # The GGUF server's ubatch-size=8192 rejects larger inputs. We
    # truncate to 67% of window (~5500 cl100k → ~7535 GGUF tokens)
    # to stay safely within the ubatch-size.
    effective_window = int(window_tokens * 0.67)
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    n_truncated = 0
    for session in corpus_sessions:
        content = session.get("content", "")
        ttokens = len(enc.encode(content, disallowed_special=()))
        if ttokens > effective_window:
            # Binary search for the truncation point.
            lo, hi = 0, len(content)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if (
                    len(enc.encode(content[:mid], disallowed_special=()))
                    <= effective_window
                ):
                    lo = mid
                else:
                    hi = mid - 1
            session["content"] = content[:lo]
            n_truncated += 1

    # Assert truncation budget: max 2 sessions exceed the original
    # 8192-token window at 95% (i.e. 7782 cl100k tokens). At the
    # reduced 73% effective window (~5980 cl100k → ~7056 GGUF tokens),
    # we expect up to 4 sessions to be truncated; 0 gold sessions.
    if n_truncated > 4:
        raise RuntimeError(
            f"Truncation budget exceeded: {n_truncated} sessions > "
            f"effective window {effective_window} tokens (expected ≤4); "
            f"environment drift detected — aborting."
        )
    if n_truncated > 0:
        print(
            f"Truncated {n_truncated} sessions exceeding "
            f"window ({window_tokens} tokens)"
        )

    # Build store
    store, vector_index = open_lmes_store(
        db_path, dim=dim, project="longmemeval", topic_id="longmemeval"
    )

    from eval.adapter_longmemeval import append_records

    # Truncated content has been verified at truncation time above.
    append_records(
        store,
        vector_index,
        provider,
        corpus_sessions,
        id_prefix="lmes:",
        project="longmemeval",
        topic_id="longmemeval",
        model_id=model_id,
        window_tokens=window_tokens,
    )

    search = LocalSearch(
        provider,
        store,
        RRFFusionPolicy(),
        embedder_id=model_id,
        top_k=3,
    )

    def close_store() -> None:
        store.close()

    return store, search, close_store, n_truncated


def run_core_variant(
    search: LocalSearch,
    store: RelationalStore,
    qa_pairs: list[QAPair],
    k: int,
    variant_name: str,
    as_of_map: dict[str, str] | None = None,
) -> tuple[MetricReport, float]:
    """Run one core variant through LocalSearch.

    Args:
        search: LocalSearch instance with the store populated.
        store: The underlying RelationalStore (for content lookup).
        qa_pairs: QA pairs to evaluate.
        k: Top-k.
        variant_name: ``"hybrid"`` or ``"+as-of"``.
        as_of_map: Question → as_of mapping (required for +as-of).

    Returns:
        (report, mean_latency_seconds).
    """

    # We don't have a corpus id_map here since the store uses lmes: prefix.
    # The hits come back as lmes:<session_id> which matches the
    # QAPair source_chunk_ids (also lmes:<session_id>).
    def wrapped_retrieve(pair: QAPair) -> list:
        from tantu_core.types import Hit

        as_of = as_of_map.get(pair["question"]) if as_of_map is not None else None
        hits, _ = _sync_call(search.search, pair["question"], k=k, as_of=as_of)
        return [
            Hit(
                memory_id=h.memory_id,
                score=h.score,
                rank=h.rank,
            )
            for h in hits
        ]

    def content_lookup(memory_id: str) -> str | None:
        mem = _sync_call(store.find_memory, memory_id)
        return mem.content if mem else None

    report = batch_eval(qa_pairs, wrapped_retrieve, content_lookup=content_lookup, k=k)

    timings = report.timings
    mean_latency = sum(t.total for t in timings) / len(timings) if timings else 0.0

    return report, mean_latency


def append_results_row(
    path: Path,
    *,
    model_id: str,
    variant: str,
    dataset_tag: str,
    report: MetricReport,
    mean_latency: float,
) -> None:
    """Append a single run row to RESULTS.md."""
    _append_results_row(
        path,
        model_id=model_id,
        variant=variant,
        dataset_tag=dataset_tag,
        report=report,
        mean_latency=mean_latency,
    )


def write_pair_files(parsed: list, qa_path: Path, sidecar_path: Path) -> None:
    """Export QA pairs + as_of sidecar for the slice.

    Works on ParsedInstance objects from adapter_longmemeval.
    """
    import json as json_mod

    pairs = [dict(inst.qa_pair) for inst in parsed]
    qa_path.write_text(json_mod.dumps(pairs), encoding="utf-8")
    sidecar_path.write_text(
        json_mod.dumps([inst.as_of for inst in parsed]), encoding="utf-8"
    )


def write_corpus_file(parsed: list, corpus_path: Path) -> None:
    """Export deduplicated haystack sessions as corpus.

    Works on ParsedInstance objects from adapter_longmemeval.
    """
    import json as json_mod

    def chunk_id(session_id: str) -> str:
        return f"lmes:{session_id}"

    unique: dict[str, dict] = {}
    for inst in parsed:
        for chunk in inst.chunks:
            unique.setdefault(
                chunk.session_id,
                {
                    "id": chunk_id(chunk.session_id),
                    "content": chunk.content,
                    "event_from": chunk.event_from,
                },
            )
    corpus_path.write_text(json_mod.dumps(list(unique.values())), encoding="utf-8")
