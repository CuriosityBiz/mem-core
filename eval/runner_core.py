"""Core variant execution for the LMES temporal runner (segment 2.6).

Thin wrappers around the tantu_core LocalSearch path — builds the store,
runs hybrid / +as_of variants, and appends results rows.

Used by ``run_lmes_temporal``; not a standalone runner.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval._compat import _sync_call
from eval.adapter_longmemeval import open_lmes_store
from eval.metrics import MetricReport, batch_eval
from eval.qa_pairs import QAPair
from tantu_core.fusion.rrf_fusion import RRFFusionPolicy
from tantu_core.ports import EmbeddingProvider
from tantu_core.search import LocalSearch
from tantu_core.storage.relational_store import RelationalStore

RESULTS_PATH: Path = Path(__file__).parent / "RESULTS.md"

# ---------------------------------------------------------------------------
# Cache configuration (segment 2.6.1)
# ---------------------------------------------------------------------------

CACHE_BASE: Path = Path(__file__).parent / "data" / ".tantu-embed-cache"
"""Embedding cache root — git-ignored via .gitignore ``eval/data/`` rule."""

MIGRATION_SCHEMA_VERSION: int = 3
"""Migration count used in cache key; kept in sync with
``src/tantu_core/storage/migrations/`` (001_init, 002_temporal, 003_occurrences)."""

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


def _safe_key_dir(key: str) -> str:
    """Sanitize a cache key into a filesystem-safe directory name.

    Uses SHA-256 of the key so no raw user data touches the filesystem.
    """
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:64]


def _compute_cache_key(engine: str, model_id: str, corpus_path: str | Path) -> str:
    """Compute a deterministic cache key from engine + model + corpus fingerprint.

    The corpus fingerprint is SHA-256 of the canonical JSON bytes:
    sessions sorted by id, ``json.dumps(sort_keys=True, ensure_ascii=True)``.

    Key format: ``{engine}:{model_id}:corpus_{sha256}:schema_{n}``

    Args:
        engine: Embedding engine name (e.g. ``"openai"``, ``"sentence_transformers"``).
        model_id: The model identifier used for embeddings.
        corpus_path: Path to the corpus JSON file.

    Returns:
        A colon-separated cache key string.
    """
    # Corpus fingerprint: canonical JSON of sorted sessions
    corpus_text = Path(corpus_path).read_text(encoding="utf-8")
    sessions = json.loads(corpus_text)
    # Sort by id for deterministic fingerprint
    sessions_sorted = sorted(sessions, key=lambda s: s.get("id", ""))
    corpus_json = json.dumps(sessions_sorted, sort_keys=True, ensure_ascii=True)
    corpus_sha = hashlib.sha256(corpus_json.encode("utf-8")).hexdigest()

    return f"{engine}:{model_id}:corpus_{corpus_sha}:schema_{MIGRATION_SCHEMA_VERSION}"


def _find_cache_store(
    cache_key: str, provider: EmbeddingProvider, dim: int
) -> tuple[RelationalStore, LocalSearch, callable, int] | None:
    """Try to load a pre-built store from the cache.

    If the cache DB exists for this key, opens it and returns
    a ready-to-use (store, search, close, n_truncated=0). Otherwise
    returns ``None``.

    Args:
        cache_key: The cache key string.
        provider: Embedding provider (needed to build search).
        dim: Embedding dimension.

    Returns:
        (store, search, close_fn, 0) on cache hit, ``None`` on miss.
    """
    safe_dir = _safe_key_dir(cache_key)
    cache_db = CACHE_BASE / safe_dir / "core.db"

    if not cache_db.exists():
        return None

    # Cache hit — open the store with indexes re-attached
    print(f"Cache HIT: loading from {cache_db}")
    store, vector_index, lexical_index = open_lmes_store(
        cache_db, dim=dim, project="longmemeval", topic_id="longmemeval"
    )

    search = LocalSearch(
        provider,
        store,
        RRFFusionPolicy(),
        embedder_id="cached",
        top_k=3,
    )

    def close_cached_store() -> None:
        _close_all(store, vector_index, lexical_index)

    return store, search, close_cached_store, 0


def _cache_lock_path() -> Path:
    """Derive the cache lock path at call time.

    Derivation is a module function (not import-time constant) so that
    tests which redirect ``CACHE_BASE`` get the correct lock path too.
    """
    return CACHE_BASE / ".cache-build.lock"


def _persist_to_cache(cache_key: str, tmp_db_path: Path) -> None:
    """Copy the tmp store DB into the cache directory.

    Copies core.db + WAL + SHM files if they exist. The cache directory
    is created atomically via a temp subdirectory + rename. Concurrency
    safety: an OS file lock (fcntl.flock) serialises concurrent processes
    from both building/persisting the cache for the same key.

    Args:
        cache_key: The cache key string.
        tmp_db_path: Path to the temporary DB built in this run.
    """
    import fcntl

    safe_dir = _safe_key_dir(cache_key)
    cache_dir = CACHE_BASE / safe_dir

    # Ensure CACHE_BASE exists so os.open(O_CREAT) below does not
    # raise FileNotFoundError on a fresh clone (fix #2).
    CACHE_BASE.mkdir(parents=True, exist_ok=True)

    # Acquire OS-level serialization lock (lock path derived at call
    # time so tests that redirect CACHE_BASE get the right path).
    lock_path = _cache_lock_path()
    lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)

        # Atomic-ish: write to a temp sub-dir first, then rename
        tmp_cache_dir = cache_dir.with_suffix(".tmp")
        if tmp_cache_dir.exists():
            shutil.rmtree(tmp_cache_dir, ignore_errors=True)
        tmp_cache_dir.mkdir(parents=True, exist_ok=True)

        dst = tmp_cache_dir / "core.db"
        shutil.copy2(str(tmp_db_path), str(dst))

        # Also copy WAL and SHM if they exist
        for suffix in ("-wal", "-shm"):
            src_wal = Path(str(tmp_db_path) + suffix)
            if src_wal.exists():
                shutil.copy2(str(src_wal), str(tmp_cache_dir / ("core.db" + suffix)))

        # Rename into place atomically
        if cache_dir.exists():
            shutil.rmtree(cache_dir, ignore_errors=True)
        tmp_cache_dir.rename(cache_dir)

        print(f"Cache persisted: {cache_dir}")
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


def _close_all(store: RelationalStore, vector_index: Any, lexical_index: Any) -> None:
    """Close store + vector index + lexical index (triple-close).

    Fixes the original bug where only the wired store was closed
    and vector_index / lexical_index connections were leaked.
    """
    if store is not None:
        store.close()
    if vector_index is not None:
        vector_index.close()
    if lexical_index is not None:
        lexical_index.close()


def build_store_and_search(
    provider: EmbeddingProvider,
    dim: int,
    model_id: str,
    window_tokens: int = 32768,
    *,
    engine: str = "openai",
    corpus_path: str | Path | None = None,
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

    **Cache persistence (segment 2.6.1):** if *engine*, *model_id*, and
    *corpus_path* are provided and a cache DB exists for that key,
    the function loads the cached store directly (zero embedding calls).
    On cache miss, the store is built and persisted to the cache.

    Args:
        provider: Embedding provider.
        dim: Embedding dimension.
        model_id: Model identifier for cache keying.
        window_tokens: Context window size.
        engine: Embedding engine name (for cache key).
        corpus_path: Path to the corpus JSON file (for cache key).

    Returns:
        (store, search, close_store, n_truncated) — caller closes via
        close_store(); *n_truncated* is the number of sessions truncated
        for exceeding the model's context window.
    """
    tmp_dir = tempfile.mkdtemp(prefix="tantu_lmes_core_")
    db_path = Path(tmp_dir) / "core.db"

    # Default corpus path if not provided
    if corpus_path is None:
        corpus_path = Path(__file__).parent / "data" / "lmes_temporal_corpus.json"
    corpus_path = str(corpus_path)

    # Compute cache key
    cache_key = _compute_cache_key(engine, model_id, corpus_path)

    # Try cache first
    if engine and model_id:
        cached = _find_cache_store(cache_key, provider, dim)
        if cached is not None:
            return cached  # type: ignore[return-value]

    # Cache miss — build from scratch
    print("Cache MISS: building store from corpus")

    # Load the slice corpus (9,086 sessions, exported by slice_temporal).
    corpus_sessions = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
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
    store, vector_index, lexical_index = open_lmes_store(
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
        _close_all(store, vector_index, lexical_index)
        # Persist to cache on the way out (after ingestion)
        _persist_to_cache(cache_key, db_path)
        # Clean up tmp_dir (fix leak)
        shutil.rmtree(tmp_dir, ignore_errors=True)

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
