"""LongMemEval-S dataset utilities — download, parse, corpus, embeddings.

Split from adapter_longmemeval.py (F11). Imported by adapter and tests.

Key invariants:
- ONE global unique-turn corpus (by ``(session_id, turn_idx)``), embedded once.
- Per-instance: ``MemoryStore`` with only that instance's turns.
- Download is idempotent. Synthetic fixture for tests.
"""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from eval._store.types import Memory, Room
from eval.embeddings import EmbeddingProvider
from eval.layer1 import Layer1Retriever
from eval.metrics import DEFAULT_K, MetricReport
from eval.qa_pairs import QAPair
from eval.store import MemoryStore

# ---------------------------------------------------------------------------
# Aggregation helpers (extracted from adapter_longmemeval for testability)
# ---------------------------------------------------------------------------


def aggregate_recall(reports: list[MetricReport]) -> float:
    """Compute mean recall across reports.

    Args:
        reports: List of MetricReport objects from per-instance evaluations.

    Returns:
        Arithmetic mean of recall values, or 0.0 if empty.
    """
    recalls = [r.recall for r in reports]
    return sum(recalls) / len(recalls) if recalls else 0.0


def aggregate_mrr(reports: list[MetricReport]) -> float:
    """Compute mean MRR across reports.

    Args:
        reports: List of MetricReport objects from per-instance evaluations.

    Returns:
        Arithmetic mean of MRR values, or 0.0 if empty.
    """
    mrrs = [r.mrr for r in reports]
    return sum(mrrs) / len(mrrs) if mrrs else 0.0


def aggregate_per_ability(
    reports: list[MetricReport],
) -> dict[str, float]:
    """Aggregate per-ability recall as mean per ability tag.

    Collects recall values from each report's per_ability dict, grouped
    by tag, then computes the arithmetic mean per tag.

    Args:
        reports: List of MetricReport objects from per-instance evaluations.

    Returns:
        Dict mapping ability tag to mean recall for that tag.
    """
    per_ability_agg: dict[str, list[float]] = {}
    for r in reports:
        for tag, sub_report in r.per_ability.items():
            per_ability_agg.setdefault(tag, []).append(sub_report.recall)

    return {
        tag: sum(recalls_list) / len(recalls_list) if recalls_list else 0.0
        for tag, recalls_list in per_ability_agg.items()
    }


DATASET_URL: str = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/"
    "resolve/main/longmemeval_s_cleaned.json"
)
ORACLE_URL: str = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/"
    "resolve/main/longmemeval_s_oracle.json"
)
DATA_DIR: Path = Path(__file__).parent / "data" / "longmemeval"
EXPECTED_MIN_BYTES: int = 200_000_000
ORACLE_MIN_BYTES: int = 1_000_000

_ABILITY_MAP: dict[str, str] = {
    "single-session-user": "information_extraction",
    "single-session-assistant": "information_extraction",
    "single-session-preference": "information_extraction",
    "temporal-reasoning": "temporal_reasoning",
    "knowledge-update": "knowledge_updates",
    "multi-session": "multi_session_reasoning",
}

PROBE_TIMEOUT_S: int = 1200
SAMPLE_PROBE_N: int = 20
SAMPLE_PER_TYPE: int = 10
SAMPLE_FALLBACK_N: int = 50
SAMPLE_SEED: int = 17


def _download_file(
    url: str,
    dest: Path,
    expected_min_bytes: int = EXPECTED_MIN_BYTES,
) -> None:
    """Download *url* to *dest* with ``curl -sL``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        ["curl", "-sL", "-o", str(dest), url],
        capture_output=True,
        text=True,
        timeout=600,
    )
    if result.returncode != 0:
        raise RuntimeError(f"curl failed for {url}: {result.stderr.strip()}")
    size = dest.stat().st_size
    if size < expected_min_bytes:
        raise RuntimeError(
            f"Downloaded file {dest} is only {size} bytes "
            f"(expected > {expected_min_bytes})"
        )


def file_sha256(path: Path) -> str:
    """Compute SHA-256 of *path*."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_dataset() -> Path:
    """Download dataset if not cached. Idempotent."""
    dest = DATA_DIR / "longmemeval_s_cleaned.json"
    if dest.exists() and dest.stat().st_size >= EXPECTED_MIN_BYTES:
        return dest
    print(f"Downloading LongMemEval-S from {DATASET_URL} ...")
    _download_file(DATASET_URL, dest, expected_min_bytes=EXPECTED_MIN_BYTES)
    print(f"  Downloaded: {dest} ({dest.stat().st_size / 1_048_576:.1f} MB)")
    return dest


def download_oracle() -> Path | None:
    """Download oracle file if available."""
    dest = DATA_DIR / "longmemeval_oracle.json"
    if dest.exists() and dest.stat().st_size >= ORACLE_MIN_BYTES:
        return dest
    try:
        _download_file(ORACLE_URL, dest, expected_min_bytes=ORACLE_MIN_BYTES)
        print(f"  Oracle downloaded: {dest} ({dest.stat().st_size / 1_048_576:.1f} MB)")
        return dest
    except RuntimeError:
        print("  Oracle file not found or download failed — skipping.")
        return None


def _turn_id(session_id: str, turn_idx: int) -> str:
    """Generate deterministic turn id: ``lmes-s{id}-t{idx}``."""
    return f"lmes-s{session_id}-t{turn_idx}"


def parse_dataset(path: Path) -> list[dict[str, Any]]:
    """Load and parse the LongMemEval-S JSON file."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)  # type: ignore[no-any-return]


def _is_abstention(instance: dict[str, Any]) -> bool:
    """``True`` if question_id ends with ``_abs``."""
    qid: str = instance.get("question_id", "")
    return qid.endswith("_abs")


def _map_question_type(question_type: str, is_abstention: bool) -> str:
    """Map question_type to ability_tag. Abstention always → 'abstention'."""
    if is_abstention:
        return "abstention"
    return _ABILITY_MAP.get(question_type, "information_extraction")


@dataclass
class ParsedInstance:
    """Parsed LongMemEval instance ready for eval."""

    qa_pair: QAPair
    turn_ids: list[str]
    turn_contents: dict[str, str]
    answer_turn_set: set[str]
    turn_id_to_memory_id: dict[str, str] = field(default_factory=dict)


def build_global_corpus(
    instances: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, str]], list[ParsedInstance]]:
    """Build global unique-turn corpus and parsed instances.

    Each unique turn (by session_id + turn_idx) stored once.
    """
    global_turns: dict[str, dict[str, str]] = {}
    parsed: list[ParsedInstance] = []

    for inst in instances:
        is_abst = _is_abstention(inst)
        ability_tag = _map_question_type(inst["question_type"], is_abst)
        session_ids = inst["haystack_session_ids"]
        sessions = inst["haystack_sessions"]
        answer_ids = set(inst["answer_session_ids"])
        all_turn_ids: list[str] = []
        turn_contents: dict[str, str] = {}
        evidence_turns: set[str] = set()

        for sid, session in zip(session_ids, sessions):
            for tidx, turn in enumerate(session):
                tid = _turn_id(sid, tidx)
                content = turn.get("content", "")
                if tid not in global_turns:
                    global_turns[tid] = {
                        "session_id": sid,
                        "turn_idx": str(tidx),
                        "content": content,
                    }
                all_turn_ids.append(tid)
                turn_contents[tid] = content
                if sid in answer_ids:
                    evidence_turns.add(tid)

        qa_pair = QAPair(
            question=inst["question"].strip(),
            gold_answer=str(inst["answer"]).strip(),
            source_chunk_ids=list(evidence_turns),
            ability_tag=ability_tag,
            answer_model_family="lmes",
        )
        parsed.append(
            ParsedInstance(
                qa_pair=qa_pair,
                turn_ids=all_turn_ids,
                turn_contents=turn_contents,
                answer_turn_set=evidence_turns,
            )
        )

    return global_turns, parsed


def embed_corpus(
    provider: EmbeddingProvider,
    global_turns: dict[str, dict[str, str]],
) -> dict[str, list[float]]:
    """Embed all unique turns in the global corpus."""
    texts = [t["content"] for t in global_turns.values()]
    embeddings = provider.embed(texts)
    return {tid: emb for (tid, _), emb in zip(global_turns.items(), embeddings)}


def _build_instance_store(
    provider: EmbeddingProvider,
    instance: ParsedInstance,
    embed_cache: dict[str, list[float]],
) -> tuple[MemoryStore, dict[str, str]]:
    """Build per-instance MemoryStore from pre-embedded turns."""
    store = MemoryStore(dim=provider.dim())
    store.upsert_room(
        Room(
            room_id="eval",
            name="LongMemEval",
            centroid=None,
            entry_memory_id=None,
            visit_count=0,
            last_visited=None,
        )
    )
    now_str = datetime.now(UTC).isoformat()
    turn_id_to_memory_id: dict[str, str] = {}
    for tid in instance.turn_ids:
        emb = embed_cache[tid]
        mem = Memory(
            memory_id="",
            room_id="eval",
            content=instance.turn_contents[tid],
            embedding=emb,
            idempotency_key=f"lmes:{tid}",
            temporal_rank=0.0,
            centroid_distance=0.0,
            importance=1.0,
            valid_from=now_str,
            valid_to=None,
            created_at=now_str,
            source_uri=f"lmes://{tid}",
            span="0-0",
            observed_at=now_str,
        )
        mem_id = store.append_memory(mem)
        turn_id_to_memory_id[tid] = mem_id
    return store, turn_id_to_memory_id


def _probe_timing(
    provider: EmbeddingProvider,
    parsed: list[ParsedInstance],
    embed_cache: dict[str, list[float]],
    sample_size: int = SAMPLE_PROBE_N,
) -> tuple[int | None, dict[str, Any]]:
    """Run a timing probe (R3). Returns (final_sample_size, stats)."""
    rng = random.Random(42)
    probe_ids = sorted(rng.sample(range(len(parsed)), min(sample_size, len(parsed))))
    probe_instances = [parsed[i] for i in probe_ids]
    print(f"Timing probe: {len(probe_instances)} instances ...")
    t0 = time.monotonic()
    for inst in probe_instances:
        store, _ = _build_instance_store(provider, inst, embed_cache)
        retriever = Layer1Retriever(provider, store, k=DEFAULT_K)
        retriever(inst.qa_pair)
        store.close()
    elapsed = time.monotonic() - t0
    per_instance_ms = (elapsed / len(probe_instances)) * 1000
    projected_500_s = per_instance_ms * 500 / 1000
    is_full = projected_500_s <= PROBE_TIMEOUT_S
    stats = {
        "probe_count": len(probe_instances),
        "probe_elapsed_s": round(elapsed, 3),
        "per_instance_ms": round(per_instance_ms, 2),
        "projected_500_s": round(projected_500_s, 1),
        "final_sample_size": len(parsed) if is_full else None,
    }
    print(
        f"  Probe: {elapsed:.1f}s for {len(probe_instances)} instances, "
        f"{per_instance_ms:.0f}ms/instance, projected 500: {projected_500_s:.0f}s"
    )
    return cast(int | None, stats["final_sample_size"]), stats


def _sample_instances(
    parsed: list[ParsedInstance],
    n: int,
    seed: int = SAMPLE_SEED,
) -> list[ParsedInstance]:
    """Stratified sample: round-robin per type, seed 17 (R3, F6 fix)."""
    rng = random.Random(seed)
    # Group by ability_tag
    groups: dict[str, list[ParsedInstance]] = {}
    for inst in parsed:
        groups.setdefault(inst.qa_pair["ability_tag"], []).append(inst)
    # Sample up to SAMPLE_PER_TYPE from each type
    sampled: dict[str, list[ParsedInstance]] = {}
    for tag, members in groups.items():
        take = min(SAMPLE_PER_TYPE, len(members))
        sampled[tag] = rng.sample(members, take)
    # Round-robin build: take one from each type per round
    current: list[ParsedInstance] = []
    tags = sorted(sampled.keys())
    idx = [0] * len(tags)  # per-tag index
    while len(current) < n:
        made = False
        for i, tag in enumerate(tags):
            if idx[i] < len(sampled[tag]):
                current.append(sampled[tag][idx[i]])
                idx[i] += 1
                made = True
        if not made:
            break
    return current[:n]


_RESULTS_HEADER = (
    "| date | model_id | variant | dataset_tag | "
    "recall@k | mrr | tokens_loaded | mean_latency_s | "
    "routing_latency_s | write_cost_time_s | write_cost_count | per_ability |\n"
    "|------|----------|---------|-------------|"
    "----------|-----|---------------|----------------|"
    "-----------------|-------------------|------------------|-------------|\n"
)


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
    """Append a run row to RESULTS.md."""
    we = report.write_costs.get(variant)
    wc_time = we.time if we else 0.0
    wc_count = we.count if we else 0
    parts = [f"{tag}: {data.recall:.4f}" for tag, data in report.per_ability.items()]
    per_ability_str = "; ".join(parts)
    row = (
        f"| {datetime.now(UTC).isoformat()} "
        f"| {model_id} | {variant} | {dataset_tag} "
        f"| {report.recall:.4f} | {report.mrr:.4f} "
        f"| {report.tokens_loaded} "
        f"| {mean_latency:.6f} | {routing_latency:.6f} "
        f"| {wc_time:.6f} | {wc_count} "
        f"| {per_ability_str} |"
    )
    if not path.exists() or path.stat().st_size == 0:
        path.write_text(_RESULTS_HEADER + row + "\n", encoding="utf-8")
    elif _RESULTS_HEADER not in path.read_text(encoding="utf-8"):
        # File exists with content but no header: rewrite with header prepended
        existing = path.read_text(encoding="utf-8")
        path.write_text(_RESULTS_HEADER + existing + row + "\n", encoding="utf-8")
    else:
        with open(path, "a", encoding="utf-8") as f:
            f.write(row + "\n")


def write_annotation(
    path: Path,
    *,
    model_id: str,
    dataset_sha: str,
    oracle_sha: str | None,
    sample_size: int,
    sample_seed: int,
    is_full: bool,
    probe_stats: dict[str, Any],
    probe_exceeded: bool = False,
) -> None:
    """Write an annotation block to RESULTS.md with run metadata."""
    lines = [
        f"\n## LongMemEval-S evaluation — {datetime.now(UTC).isoformat()}",
        f"\n- model_id: {model_id}",
        f"- dataset_sha256: {dataset_sha}",
    ]
    if oracle_sha:
        lines.append(f"- oracle_sha256: {oracle_sha}")
    else:
        lines.append("- oracle_sha256: none (not downloaded)")
    lines.append(f"- sample_size: {sample_size}")
    if not is_full:
        lines.append(f"- sample_seed: {sample_seed}")
    lines.append(f"- full_run: {is_full}")
    if probe_stats:
        lines.append(
            f"- probe: {probe_stats.get('probe_count', '?')} instances, "
            f"{probe_stats.get('probe_elapsed_s', '?')}s, "
            f"projected 500: {probe_stats.get('projected_500_s', '?')}s"
        )
    if probe_exceeded:
        lines.append(f"- probe_exceeded: True — sampled {SAMPLE_FALLBACK_N} instances")
    lines.append(
        "- ability_map: "
        "single-session-user|assistant|preference → "
        "information_extraction; temporal-reasoning → "
        "temporal_reasoning; knowledge-update → knowledge_updates; "
        "multi-session → multi_session_reasoning; abstention → abstention"
    )
    lines.append("")
    with open(path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
