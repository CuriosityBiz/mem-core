"""Paired per-tier scorecard (S3 of the scale stage).

The scale stage (§9 of ``docs/plan/2026-12-30-loci-usefulness-eval.md``) runs
the same fixed 100-question panel against the S2 tier stores (10k and 100k
records) and asks one question per tier: which engine row answers the panel
better, and at what latency?  This module is the instrument; the stores are
built by :mod:`eval.scale.tiers` and are reused as they are.

What is measured, and against which convention:

1. **Quality — the shared scorecard of plan §3.2.**  Native top-10 is queried
   once per question; ranked prefixes are scored at cut-offs 3, 5 and 10
   under the literal ``cl100k_base`` evidence budget of 4,096 tokens, and the
   result is macro-averaged over the fully labelled questions of the tier
   panel: Hit@k, Fractional Recall@k and All-evidence@k.  The native
   (unbudgeted) row is recall@3 and MRR, reusing :func:`eval.metrics.recall_at_k`
   and :func:`eval.metrics.first_reciprocal_rank` so this file adds no second
   definition of recall.  A question with no gold id is counted as unresolved
   and excluded from the macro (§2's "scored / unresolved" convention), never
   scored as a miss.
2. **Latency — the warm-timing protocol of plan §3.2.**  Native k=5, one
   warming call per question, then two timed passes; p50 is the median and
   p95 the nearest rank over the timed calls.  The wall-clock is measured
   around the whole retrieval call — query embedding, vector leg, FTS5 leg
   and RRF fusion — so the number is the memory lookup an agent would pay,
   not a vector-engine microbenchmark.
3. **Recall under approximation — the IVF_PQ switch-on gate (scout item 14).**
   LanceDB IVF_PQ training is unseeded and ``nprobes`` showed no measurable
   effect on lancedb 0.42.1, so the 100k ANN row is reported only as measured
   recall@10 against the flat table over at least three independent builds
   (min/mean/max), never as bit-identity.  One build — the median-recall one —
   also carries the full scorecard, so the ANN row is comparable with the
   others.

No pass rule is pre-registered for latency or for RAM/disk on the tiers: the
``bench_vector`` p95 budgets are the synthetic bench's, and the §9 load
protocol lists memory and disk as *reported per point*.  This instrument
therefore thresholds nothing on those columns and says so in the report it
writes.  It also declares what it cannot claim: the sqlite-vec row at 100k is
a brute-force scan of ~0.4 GB per query, so its latency is expected to be
seconds and is not a regression.

Engine rows, all through the product read path (``LocalSearch`` +
``RRFFusionPolicy``, the same RRF constant the server uses):

* ``sqlite-vec+fts5`` — mem-core's shipped default cell: vec0 for the vector
  leg, FTS5 for the lexical leg, the tier's own canonical database.
* ``lance-flat`` — the same database and the same FTS5 lexical leg, but the
  vector leg reads the flat Lance table the S2 build published from those
  same vectors (``lancedb_ann="none"``, exact search).
* ``lance-ivf-pq`` (100k only) — the same row after an IVF_PQ index build.

The Lance rows are opened directly on the tier's published table rather than
through the factory's copy-first feed: the table already carries every stored
vector (the S2 manifest records ``vector_ids_match``), so re-running the feed
would read and discard the whole vec0 table and change nothing.  The ANN
builds work on a scratch copy of that directory, which leaves the tier's flat
table untouched.  A tier directory copied to another working tree must have
its Lance table re-published from its own vec0 rows first, because the table
records a digest of its canonical database's path and refuses a different
owner; the live run below did exactly that, from the same stored vectors.

Live run (the stores are git-ignored and built by S2)::

    python -m eval.scale.tier_scorecard --sizes 10000 100000

The tests drive the same functions on a tiny fixture tier with the
deterministic fake embedder — no socket, no model call.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import shutil
import sqlite3
import statistics
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol, cast

from eval._compat import async_run
from eval.metrics import first_reciprocal_rank, recall_at_k
from eval.scale import tiers as tier_build
from mem_core.config import VectorIndexConfig, get_settings
from mem_core.embedding.factory import build_embedding_provider
from mem_core.fusion.rrf_fusion import RRFFusionPolicy
from mem_core.lexical.fts5_index import FTS5Index
from mem_core.ports import EmbeddingProvider
from mem_core.search import LocalSearch
from mem_core.storage.relational_store import RelationalStore
from mem_core.types import Hit, Scope
from mem_core.vector.factory import build_vector_index

if TYPE_CHECKING:
    from mem_core.vector.sqlite_vec_index import SqliteVecIndex

# ---------------------------------------------------------------------------
# Protocol constants (pinned before the first measured run)
# ---------------------------------------------------------------------------

#: Scorecard cut-offs of the shared scorer (plan §3.2).
CUTOFFS: Final[tuple[int, ...]] = (3, 5, 10)

#: Literal ``cl100k_base`` evidence budget for public data (plan §3.2).
PUBLIC_BUDGET: Final[int] = 4096

#: Native top-n queried once per question (plan §3.2 "native top 10 queried
#: once").
NATIVE_K: Final[int] = 10

#: Cut-off of the scorecard's native recall row.
NATIVE_RECALL_K: Final[int] = 3

#: Latency protocol: native k=5, two passes, one warming call (plan §3.2).
LATENCY_K: Final[int] = 5
LATENCY_PASSES: Final[int] = 2
WARMUP_CALLS: Final[int] = 1

#: IVF_PQ switch-on gate: at least three unseeded builds (scout item 14).
ANN_BUILDS: Final[int] = 3

#: Token encoding of the evidence budget.
TOKEN_ENCODING: Final[str] = "cl100k_base"

#: Engine row names as they appear in the report.
ENGINE_SQLITE: Final[str] = "sqlite-vec+fts5"
ENGINE_LANCE_FLAT: Final[str] = "lance-flat"
ENGINE_LANCE_ANN: Final[str] = "lance-ivf-pq"

#: Store file names inside a tier directory (the S2 build's layout).
SQLITE_NAME: Final[str] = "sqlite.db"
LANCE_NAME: Final[str] = "lance.lancedb"
MANIFEST_NAME: Final[str] = tier_build.MANIFEST_NAME

#: Scope of the tier's rows (the S2 build's own constants).
PROJECT: Final[str] = tier_build.PROJECT
TOPIC_ID: Final[str] = tier_build.TOPIC_ID

_REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
DEFAULT_TIERS_DIR: Final[Path] = tier_build.DEFAULT_TIERS_DIR
DEFAULT_SCORECARD: Final[Path] = _REPO_ROOT / "eval" / "data" / "scale" / "scorecard.md"


class ScorecardError(RuntimeError):
    """A tier cannot be scored as its manifest says it should be."""


# ---------------------------------------------------------------------------
# Pure scoring: questions, prefixes, aggregates
# ---------------------------------------------------------------------------


class SearchFn(Protocol):
    """One engine row's retrieval call: question text in, ranked hits out."""

    def __call__(self, question: str, k: int) -> list[Hit]: ...


class TokenCounter(Protocol):
    """Token count of one stored memory's content (the evidence budget unit)."""

    def __call__(self, memory_id: str) -> int: ...


@dataclass(frozen=True, slots=True)
class Question:
    """One panel question with its gold evidence ids.

    ``gold`` is empty for a question whose labels the corpus could not
    resolve; such a question is counted as unresolved and excluded from the
    macro, exactly like the published scorecards' "scored / unresolved"
    columns.
    """

    question_id: str
    ability: str
    text: str
    gold: tuple[str, ...]

    @property
    def labeled(self) -> bool:
        """Whether every gold id of this question resolved."""
        return bool(self.gold)


@dataclass(frozen=True, slots=True)
class QuestionScore:
    """The shared scorecard's per-question readings."""

    question_id: str
    hit: dict[int, float]
    frac: dict[int, float]
    all_evidence: dict[int, float]
    recall_native: float
    rr: float


@dataclass(frozen=True, slots=True)
class QualityRow:
    """One engine row's macro-averaged quality at one tier."""

    tier: int
    engine: str
    cutoffs: tuple[int, ...]
    scored: int
    unresolved: int
    hit: dict[int, float]
    frac: dict[int, float]
    all_evidence: dict[int, float]
    recall_native: float
    mrr: float
    native_k: int


@dataclass(frozen=True, slots=True)
class LatencyRow:
    """One engine row's warm retrieval latency at one tier."""

    engine: str
    k: int
    calls: int
    warmups: int
    p50_ms: float
    p95_ms: float


@dataclass(frozen=True, slots=True)
class AnnBuild:
    """One unseeded IVF_PQ build's measured recall and latency."""

    build: int
    recall: float
    p50_ms: float
    p95_ms: float


@dataclass(frozen=True, slots=True)
class AnnRow:
    """The IVF_PQ recall-vs-flat gate: min/mean/max over independent builds."""

    engine: str
    tier: int
    builds: tuple[AnnBuild, ...]
    nprobes: int | None

    def _recalls(self) -> tuple[float, ...]:
        if not self.builds:
            raise ScorecardError("an ANN row needs at least one build")
        return tuple(build.recall for build in self.builds)

    @property
    def recall_min(self) -> float:
        """Lowest recall@k against flat over the builds."""
        return min(self._recalls())

    @property
    def recall_mean(self) -> float:
        """Mean recall@k against flat over the builds."""
        return statistics.fmean(self._recalls())

    @property
    def recall_max(self) -> float:
        """Highest recall@k against flat over the builds."""
        return max(self._recalls())

    def median_build(self) -> AnnBuild:
        """The build whose recall is the median of the measured builds."""
        ordered = sorted(self.builds, key=lambda build: (build.recall, build.build))
        return ordered[len(ordered) // 2]


@dataclass(frozen=True, slots=True)
class EnginePoint:
    """One engine row at one tier: quality, latency, ANN gate, resources."""

    quality: QualityRow
    latency: LatencyRow
    ann: AnnRow | None
    ram_mb: float
    store_bytes: int


@dataclass(frozen=True, slots=True)
class TierReport:
    """One tier: its size and every engine point measured on it."""

    size: int
    points: tuple[EnginePoint, ...]


@dataclass(frozen=True, slots=True)
class Scorecard:
    """The whole run: both tiers, every engine row, the protocol it used."""

    generated_at: str
    preset: str
    model_id: str
    dim: int
    budget: int
    cutoffs: tuple[int, ...]
    native_k: int
    latency_k: int
    passes: int
    warmups: int
    ann_builds: int
    tiers: tuple[TierReport, ...]


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile of *values* (no interpolation).

    Args:
        values: Measured samples (non-empty).
        q: Quantile in ``(0, 1]``.

    Returns:
        The sample at rank ``ceil(q * n)``, 1-based.

    Raises:
        ValueError: *values* is empty or *q* is outside ``(0, 1]``.
    """
    if not values:
        raise ValueError("percentile of an empty sample")
    if not 0.0 < q <= 1.0:
        raise ValueError(f"quantile must be in (0, 1], not {q}")
    ordered = sorted(values)
    rank = math.ceil(q * len(ordered))
    return ordered[min(max(rank, 1), len(ordered)) - 1]


def p50(values: Sequence[float]) -> float:
    """Median of *values* (the scorecard's p50)."""
    if not values:
        raise ValueError("median of an empty sample")
    return statistics.median(values)


def p95(values: Sequence[float]) -> float:
    """95th percentile of *values*, nearest rank."""
    return percentile(values, 0.95)


def budget_prefix(
    ranked_ids: Sequence[str],
    token_counts: Sequence[int],
    budget: int,
) -> tuple[str, ...]:
    """The longest ranked prefix whose evidence fits *budget* literal tokens.

    Ranked order is preserved and the walk stops at the first item that would
    exceed the budget — the prefix semantics of the shared scorer, not a
    greedier packing.

    Args:
        ranked_ids: Retrieved memory ids in rank order.
        token_counts: cl100k token count of each id's content, same order.
        budget: Token budget (4,096 on public data).

    Returns:
        The ids that fit, in rank order (possibly empty).

    Raises:
        ValueError: the two sequences differ in length or a count is negative.
    """
    if len(ranked_ids) != len(token_counts):
        raise ValueError(
            f"{len(ranked_ids)} ids against {len(token_counts)} token counts"
        )
    if budget < 0:
        raise ValueError(f"token budget must not be negative, not {budget}")
    kept: list[str] = []
    used = 0
    for memory_id, count in zip(ranked_ids, token_counts, strict=True):
        if count < 0:
            raise ValueError(f"token count for {memory_id!r} is negative: {count}")
        if used + count > budget:
            break
        used += count
        kept.append(memory_id)
    return tuple(kept)


def _as_hits(ranked_ids: Sequence[str]) -> list[Hit]:
    """Wrap ranked ids as :class:`~mem_core.types.Hit` for metric reuse."""
    return [
        Hit(memory_id=memory_id, score=1.0 / (rank + 1), rank=rank + 1)
        for rank, memory_id in enumerate(ranked_ids)
    ]


def score_question(
    question: Question,
    ranked_ids: Sequence[str],
    token_counts: Sequence[int] | None,
    *,
    budget: int = PUBLIC_BUDGET,
    cutoffs: Sequence[int] = CUTOFFS,
    native_k: int = NATIVE_K,
) -> QuestionScore:
    """Score one question at every cut-off under the evidence budget.

    Args:
        question: The panel question and its gold ids.
        ranked_ids: Native ranked ids (up to :data:`NATIVE_K`).
        token_counts: cl100k counts of those ids' contents, or ``None`` for an
            unbudgeted prefix.
        budget: Evidence budget in cl100k tokens.
        cutoffs: Scorecard cut-offs.
        native_k: Native prefix length used for recall@k and MRR.

    Returns:
        Hit / fractional recall / all-evidence at each cut-off, plus the
        native recall@3 and reciprocal rank.  An unlabelled question scores
        zero on the macro metrics and is counted separately by
        :func:`aggregate_quality`.
    """
    gold = set(question.gold)
    prefix = (
        tuple(ranked_ids)
        if token_counts is None
        else budget_prefix(ranked_ids, token_counts, budget)
    )
    native = tuple(ranked_ids)[:native_k]
    native_hits = _as_hits(native)
    hit: dict[int, float] = {}
    frac: dict[int, float] = {}
    all_evidence: dict[int, float] = {}
    for cutoff in cutoffs:
        window = set(prefix[:cutoff])
        found = window & gold
        hit[cutoff] = 1.0 if found else 0.0
        frac[cutoff] = len(found) / len(gold) if gold else 0.0
        all_evidence[cutoff] = 1.0 if gold and gold <= window else 0.0
    return QuestionScore(
        question_id=question.question_id,
        hit=hit,
        frac=frac,
        all_evidence=all_evidence,
        recall_native=recall_at_k(native_hits, gold, k=NATIVE_RECALL_K),
        rr=first_reciprocal_rank(native_hits, gold),
    )


def aggregate_quality(
    tier: int,
    engine: str,
    scores: Sequence[QuestionScore],
    *,
    unresolved: int = 0,
    cutoffs: Sequence[int] = CUTOFFS,
    native_k: int = NATIVE_K,
) -> QualityRow:
    """Macro-average per-question readings over the fully labelled questions.

    Args:
        tier: Tier size in records.
        engine: Engine row name.
        scores: The scored (labelled) questions.
        unresolved: Questions excluded because no gold id resolved.
        cutoffs: Scorecard cut-offs.
        native_k: Native prefix length.

    Returns:
        The macro row; an empty *scores* yields zeros rather than an error, so
        a tier whose panel resolved nothing reports as scored 0 instead of
        crashing the run.

    Raises:
        ValueError: a score is missing one of *cutoffs*.
    """
    if not scores:
        zeros = {cutoff: 0.0 for cutoff in cutoffs}
        return QualityRow(
            tier=tier,
            engine=engine,
            cutoffs=tuple(cutoffs),
            scored=0,
            unresolved=unresolved,
            hit=dict(zeros),
            frac=dict(zeros),
            all_evidence=dict(zeros),
            recall_native=0.0,
            mrr=0.0,
            native_k=native_k,
        )
    for score in scores:
        if set(score.hit) != set(cutoffs):
            raise ValueError(
                f"{score.question_id}: scored at {sorted(score.hit)}, "
                f"asked at {list(cutoffs)}"
            )
    return QualityRow(
        tier=tier,
        engine=engine,
        cutoffs=tuple(cutoffs),
        scored=len(scores),
        unresolved=unresolved,
        hit={
            cutoff: statistics.fmean(score.hit[cutoff] for score in scores)
            for cutoff in cutoffs
        },
        frac={
            cutoff: statistics.fmean(score.frac[cutoff] for score in scores)
            for cutoff in cutoffs
        },
        all_evidence={
            cutoff: statistics.fmean(score.all_evidence[cutoff] for score in scores)
            for cutoff in cutoffs
        },
        recall_native=statistics.fmean(score.recall_native for score in scores),
        mrr=statistics.fmean(score.rr for score in scores),
        native_k=native_k,
    )


def rank_ids(
    search: SearchFn,
    questions: Sequence[Question],
    *,
    k: int = NATIVE_K,
) -> list[list[str]]:
    """Query every question once natively; return the ranked ids per question."""
    return [
        [hit.memory_id for hit in search(question.text, k)][:k]
        for question in questions
    ]


def score_ranked(
    tier: int,
    engine: str,
    questions: Sequence[Question],
    ranked: Sequence[Sequence[str]],
    tokens: TokenCounter,
    *,
    budget: int = PUBLIC_BUDGET,
    cutoffs: Sequence[int] = CUTOFFS,
    native_k: int = NATIVE_K,
) -> QualityRow:
    """Score pre-computed native rankings (no retrieval, no embedding)."""
    if len(ranked) != len(questions):
        raise ValueError(f"{len(ranked)} rankings against {len(questions)} questions")
    scores: list[QuestionScore] = []
    unresolved = 0
    for question, ids in zip(questions, ranked, strict=True):
        if not question.labeled:
            unresolved += 1
            continue
        scores.append(
            score_question(
                question,
                ids,
                [tokens(memory_id) for memory_id in ids],
                budget=budget,
                cutoffs=cutoffs,
                native_k=native_k,
            )
        )
    return aggregate_quality(
        tier,
        engine,
        scores,
        unresolved=unresolved,
        cutoffs=cutoffs,
        native_k=native_k,
    )


def score_engine(
    tier: int,
    engine: str,
    search: SearchFn,
    questions: Sequence[Question],
    tokens: TokenCounter,
    *,
    budget: int = PUBLIC_BUDGET,
    cutoffs: Sequence[int] = CUTOFFS,
    native_k: int = NATIVE_K,
) -> QualityRow:
    """Retrieve natively once per question and score the budgeted prefixes."""
    ranked = rank_ids(search, questions, k=native_k)
    return score_ranked(
        tier,
        engine,
        questions,
        ranked,
        tokens,
        budget=budget,
        cutoffs=cutoffs,
        native_k=native_k,
    )


def time_engine(
    engine: str,
    search: SearchFn,
    questions: Sequence[Question],
    *,
    k: int = LATENCY_K,
    passes: int = LATENCY_PASSES,
    warmups: int = WARMUP_CALLS,
) -> LatencyRow:
    """Time the whole retrieval call per question: one warm-up, two passes.

    The clock wraps the full ``LocalSearch`` call, so query embedding, the
    vector leg, the FTS5 leg and RRF fusion are all inside the measurement.

    Args:
        engine: Engine row name.
        search: The row's retrieval call.
        questions: Panel questions.
        k: Native k of the latency protocol (5).
        passes: Timed passes per question (2).
        warmups: Untimed warming calls per question (1).

    Returns:
        p50 (median) and p95 (nearest rank) over every timed call.

    Raises:
        ValueError: *passes* or *warmups* is negative, or *k* is not positive.
    """
    if passes < 0 or warmups < 0:
        raise ValueError("passes and warmups must not be negative")
    if k < 1:
        raise ValueError(f"latency k must be positive, not {k}")
    samples: list[float] = []
    for question in questions:
        for _ in range(warmups):
            search(question.text, k)
        for _ in range(passes):
            started = time.perf_counter()
            search(question.text, k)
            samples.append((time.perf_counter() - started) * 1000.0)
    if not samples:
        raise ValueError("no timed calls: nothing to report")
    return LatencyRow(
        engine=engine,
        k=k,
        calls=len(samples),
        warmups=warmups,
        p50_ms=p50(samples),
        p95_ms=p95(samples),
    )


def recall_against_flat(
    flat: Sequence[Sequence[str]],
    ann: Sequence[Sequence[str]],
    *,
    k: int = NATIVE_K,
) -> float:
    """Mean recall@k of the ANN rankings against the flat rankings.

    Args:
        flat: Flat (exact) ranked ids per question.
        ann: Approximate ranked ids per question, same order.
        k: Cut-off of the comparison.

    Returns:
        The mean share of each flat top-k that the ANN top-k reproduced.
    """
    if len(flat) != len(ann):
        raise ValueError(f"{len(flat)} flat rankings against {len(ann)} ANN ones")
    if not flat:
        raise ValueError("no questions to compare")
    shares = []
    for exact, approx in zip(flat, ann, strict=True):
        truth = set(exact[:k])
        shares.append(len(truth & set(approx[:k])) / k if truth else 0.0)
    return statistics.fmean(shares)


# ---------------------------------------------------------------------------
# Resource reporting (plan §9 load protocol: reported per point)
# ---------------------------------------------------------------------------


def ram_mb() -> float:
    """Peak resident set size of this process since the last peak reset, in MiB."""
    try:
        with open("/proc/self/status", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def reset_ram_peak() -> bool:
    """Reset this process's RSS high-water mark to its current RSS (Linux).

    Without the reset the peak is monotone over the whole run and every row
    after a big one would report its predecessor's memory.  The §9 load
    protocol asks for memory per point, so each engine row is measured from
    its own reset.

    Returns:
        ``True`` when the kernel accepted the reset, ``False`` when the
        platform has no ``clear_refs`` (the peak is then the whole run's).
    """
    try:
        Path("/proc/self/clear_refs").write_text("5", encoding="ascii")
    except OSError:
        return False
    return True


def file_bytes(path: Path) -> int:
    """Size of a file in bytes (0 when absent)."""
    return path.stat().st_size if path.is_file() else 0


def dir_bytes(path: Path) -> int:
    """Total size of a directory tree in bytes (0 when absent)."""
    if not path.is_dir():
        return 0
    return sum(entry.stat().st_size for entry in path.rglob("*") if entry.is_file())


def store_bytes(tier_dir: Path, *, lance: bool) -> int:
    """Bytes this engine row stores at *tier_dir* (sqlite file or Lance dir)."""
    return (
        dir_bytes(tier_dir / LANCE_NAME)
        if lance
        else file_bytes(tier_dir / SQLITE_NAME)
    )


# ---------------------------------------------------------------------------
# Evidence budget: cl100k token counts of stored contents
# ---------------------------------------------------------------------------


class ContentTokens:
    """cl100k token counts of stored memory contents, cached per id.

    The budget is literal text, so it is counted on the stored content the
    retrieval actually returns — never on an estimate from character length.

    Args:
        db_path: The tier's canonical SQLite database.
        encoding: tiktoken encoding name (``cl100k_base``).
    """

    _conn: sqlite3.Connection
    _encoding: Any
    _cache: dict[str, int]

    def __init__(self, db_path: Path, *, encoding: str = TOKEN_ENCODING) -> None:
        path = Path(db_path)
        if not path.is_file():
            raise ScorecardError(f"no store to count evidence against at {path}")
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.execute("PRAGMA busy_timeout = 5000")
        self._encoding = None
        self._cache = {}

    def _encoder(self) -> Any:
        if self._encoding is None:
            import tiktoken  # type: ignore[import-not-found]

            self._encoding = tiktoken.get_encoding(TOKEN_ENCODING)
        return self._encoding

    def __call__(self, memory_id: str) -> int:
        """Token count of *memory_id*'s stored content (0 when absent)."""
        cached = self._cache.get(memory_id)
        if cached is not None:
            return cached
        row = self._conn.execute(
            "SELECT content FROM memories WHERE memory_id = ?", (memory_id,)
        ).fetchone()
        count = 0 if row is None else len(self._encoder().encode(str(row[0])))
        self._cache[memory_id] = count
        return count

    def close(self) -> None:
        """Close the counting connection."""
        self._conn.close()


# ---------------------------------------------------------------------------
# Tier manifests
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TierPanel:
    """A built tier as its manifest describes it, with the panel resolved."""

    root: Path
    size: int
    dim: int
    model_id: str
    preset: str
    memory_count: int
    questions: tuple[Question, ...]

    @property
    def sqlite_path(self) -> Path:
        """The tier's canonical SQLite database."""
        return self.root / SQLITE_NAME

    @property
    def lance_path(self) -> Path:
        """The tier's published flat Lance table directory."""
        return self.root / LANCE_NAME


def load_tier(root: Path) -> TierPanel:
    """Read one tier directory and resolve its panel into questions.

    Args:
        root: Tier directory holding ``manifest.json`` plus both stores.

    Returns:
        The tier as built, with ``gold_record_ids`` as the questions' gold.

    Raises:
        ScorecardError: the manifest is missing, not the S2 schema, or a store
            file is missing, or the stores disagree with the tier size.
    """
    tier_dir = Path(root)
    manifest_file = tier_dir / MANIFEST_NAME
    if not manifest_file.is_file():
        raise ScorecardError(f"no tier manifest at {manifest_file}")
    try:
        document = json.loads(manifest_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ScorecardError(f"{manifest_file}: not JSON ({exc})") from exc
    if not isinstance(document, dict):
        raise ScorecardError(f"{manifest_file}: manifest root is not an object")
    if document.get("schema") != tier_build.MANIFEST_SCHEMA:
        raise ScorecardError(
            f"{manifest_file}: schema is {document.get('schema')!r}, "
            f"expected {tier_build.MANIFEST_SCHEMA!r}"
        )
    tier = document.get("tier")
    measured = document.get("measured")
    panel = document.get("panel")
    if not isinstance(tier, dict) or not isinstance(panel, dict):
        raise ScorecardError(f"{manifest_file}: no tier or panel block")
    size = int(tier.get("size", 0))
    if size < 1:
        raise ScorecardError(f"{manifest_file}: tier size is {size}")
    embedding = measured.get("embedding") if isinstance(measured, dict) else None
    if not isinstance(embedding, dict):
        raise ScorecardError(f"{manifest_file}: no measured embedding block")
    entries = panel.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ScorecardError(f"{manifest_file}: the panel has no entries")
    questions = tuple(_question(entry, manifest_file) for entry in entries)
    for name in (SQLITE_NAME, LANCE_NAME):
        if not (tier_dir / name).exists():
            raise ScorecardError(f"{tier_dir}: missing {name}")
    conn = sqlite3.connect(str(tier_dir / SQLITE_NAME))
    try:
        row = conn.execute("SELECT COUNT(*) FROM memories").fetchone()
    finally:
        conn.close()
    memory_count = int(row[0]) if row is not None else 0
    if memory_count != size:
        raise ScorecardError(
            f"{tier_dir}: {memory_count} stored memories against a tier of {size}"
        )
    return TierPanel(
        root=tier_dir,
        size=size,
        dim=int(embedding.get("dim", 0)),
        model_id=str(embedding.get("model_id", "")),
        preset=str(embedding.get("preset", "")),
        memory_count=memory_count,
        questions=questions,
    )


def _question(entry: object, where: Path) -> Question:
    """One manifest panel entry as a :class:`Question`."""
    if not isinstance(entry, dict):
        raise ScorecardError(f"{where}: panel entry is not an object")
    gold = entry.get("gold_record_ids")
    if gold is None:
        gold = []
    if not isinstance(gold, list):
        raise ScorecardError(f"{where}: gold_record_ids is not a list")
    question_id = entry.get("question_id")
    text = entry.get("question")
    if not isinstance(question_id, str) or not isinstance(text, str):
        raise ScorecardError(f"{where}: panel entry lacks a question id or text")
    return Question(
        question_id=question_id,
        ability=str(entry.get("ability", "")),
        text=text,
        gold=tuple(str(memory_id) for memory_id in gold),
    )


# ---------------------------------------------------------------------------
# Engine rows (the product read path)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Engine:
    """An open engine row: its retrieval call, its resources, its close."""

    name: str
    search: SearchFn
    close: Callable[[], None]
    bytes: int
    nprobes: int | None = None


def _search_fn(searcher: LocalSearch) -> SearchFn:
    """Bridge one async ``LocalSearch`` call to the sync bench loop."""

    def run(question: str, k: int) -> list[Hit]:
        # One persistent loop (eval._compat), not ``asyncio.run`` per call: the
        # preset's HTTP client is created inside the loop and is reused.
        hits, _explanation = async_run(searcher.search(question, k=k))
        return cast("list[Hit]", hits)

    return run


def _scope() -> Scope:
    """The tier's row scope (one project, one topic)."""
    return Scope(project=PROJECT, topic=TOPIC_ID)


def _searcher(
    store: RelationalStore,
    provider: EmbeddingProvider,
    model_id: str,
) -> LocalSearch:
    """The product's hybrid read path over *store* (vec leg + FTS5 + RRF)."""
    return LocalSearch(
        provider,
        store,
        RRFFusionPolicy(),
        embedder_id=model_id,
        top_k=NATIVE_K,
        scope=_scope(),
    )


def open_sqlite_engine(
    panel: TierPanel,
    provider: EmbeddingProvider,
    *,
    dim: int,
) -> Engine:
    """The shipped default cell: vec0 vector leg + FTS5 lexical leg."""
    db_path = str(panel.sqlite_path)
    vector = cast(
        "SqliteVecIndex",
        build_vector_index(
            db_path,
            dim=dim,
            config=VectorIndexConfig(store="sqlite", backend="sqlite_vec"),
        ),
    )
    lexical = FTS5Index(db_path)
    store = RelationalStore(db_path, vector_index=vector, lexical_index=lexical)
    searcher = _searcher(store, provider, panel.model_id)

    def close() -> None:
        store.close()
        lexical.close()
        vector.close()

    return Engine(
        name=ENGINE_SQLITE,
        search=_search_fn(searcher),
        close=close,
        bytes=store_bytes(panel.root, lance=False),
    )


def open_lance_engine(
    panel: TierPanel,
    provider: EmbeddingProvider,
    *,
    dim: int,
    ann: str = "none",
    lancedb_path: Path | None = None,
    nprobes: int | None = None,
    store_bytes_: int | None = None,
) -> Engine:
    """The Lance row: Lance vector leg + the tier's FTS5 lexical leg.

    The table is opened where the S2 build published it (or, for an ANN build,
    on the scratch copy of that directory); the lexical leg is the same FTS5
    index the sqlite row uses, so the two rows differ only in where the
    vectors live and how they are searched.

    Args:
        panel: The tier.
        provider: Query embedder.
        dim: Embedding dimension.
        ann: ``"none"`` (flat, exact) or ``"ivf_pq"``.
        lancedb_path: Lance directory; defaults to the tier's published table.
        nprobes: IVF probe count (engine default when ``None``).
        store_bytes_: Override for the reported store size (scratch builds).

    Returns:
        The open engine row.
    """
    db_path = str(panel.sqlite_path)
    index_dir = lancedb_path if lancedb_path is not None else panel.lance_path
    # Built directly rather than through the factory: the tier's table already
    # carries every stored vector (the S2 manifest records vector_ids_match), so
    # the copy-first feed would read and discard the whole vec0 table.
    from mem_core.vector.lancedb_index import LanceDBIndex as LanceIndex

    vector = LanceIndex(
        db_path,
        dim=dim,
        lancedb_path=str(index_dir),
        table_name="memories",
        ann=ann,
        nprobes=nprobes,
    )
    lexical = FTS5Index(db_path)
    store = RelationalStore(db_path, vector_index=vector, lexical_index=lexical)
    searcher = _searcher(store, provider, panel.model_id)
    name = ENGINE_LANCE_FLAT if ann == "none" else ENGINE_LANCE_ANN

    def close() -> None:
        store.close()
        lexical.close()
        vector.close()

    return Engine(
        name=name,
        search=_search_fn(searcher),
        close=close,
        bytes=(
            store_bytes_
            if store_bytes_ is not None
            else store_bytes(panel.root, lance=True)
        ),
        nprobes=nprobes,
    )


# ---------------------------------------------------------------------------
# The IVF_PQ switch-on gate
# ---------------------------------------------------------------------------


def build_ann_candidates(
    panel: TierPanel,
    provider: EmbeddingProvider,
    flat_ranked: Sequence[Sequence[str]],
    *,
    dim: int,
    builds: int = ANN_BUILDS,
    nprobes: int | None = None,
    scratch_root: Path,
) -> tuple[AnnBuild, ...]:
    """Build IVF_PQ *builds* times from a scratch copy; measure recall vs flat.

    Every build gets a fresh copy of the tier's flat Lance directory, so the
    training sample is independent and the tier's published table is never
    written to.  LanceDB's IVF training is unseeded; that is exactly why the
    row is a min/mean/max over builds and not a single number.

    Args:
        panel: The tier.
        provider: Query embedder.
        flat_ranked: Flat (exact) ranked ids per question, the recall truth.
        dim: Embedding dimension.
        builds: Number of independent builds (>= 3 per the gate).
        nprobes: IVF probe count (engine default when ``None``).
        scratch_root: Directory that holds one scratch copy per build.

    Returns:
        One measured build per repetition, in build order.

    Raises:
        ScorecardError: fewer than one build was asked for.
    """
    if builds < 1:
        raise ScorecardError(f"an ANN row needs at least one build, not {builds}")
    scratch_root = Path(scratch_root)
    measured: list[AnnBuild] = []
    for build in range(builds):
        directory = scratch_root / f"build-{build}" / LANCE_NAME
        shutil.rmtree(directory.parent, ignore_errors=True)
        directory.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(panel.lance_path, directory)
        reset_ram_peak()
        engine = open_lance_engine(
            panel,
            provider,
            dim=dim,
            ann="ivf_pq",
            lancedb_path=directory,
            nprobes=nprobes,
            store_bytes_=dir_bytes(directory),
        )
        try:
            ann_ranked = rank_ids(engine.search, panel.questions)
            samples: list[float] = []
            for question in panel.questions:
                started = time.perf_counter()
                engine.search(question.text, NATIVE_K)
                samples.append((time.perf_counter() - started) * 1000.0)
        finally:
            engine.close()
        measured.append(
            AnnBuild(
                build=build,
                recall=recall_against_flat(flat_ranked, ann_ranked),
                p50_ms=p50(samples),
                p95_ms=p95(samples),
            )
        )
    return tuple(measured)


def score_tier(
    panel: TierPanel,
    provider: EmbeddingProvider,
    *,
    dim: int,
    budget: int = PUBLIC_BUDGET,
    cutoffs: Sequence[int] = CUTOFFS,
    native_k: int = NATIVE_K,
    latency_k: int = LATENCY_K,
    passes: int = LATENCY_PASSES,
    warmups: int = WARMUP_CALLS,
    ann_builds: int = 0,
    nprobes: int | None = None,
    scratch_root: Path | None = None,
) -> TierReport:
    """Measure every engine row of one tier: sqlite, Lance flat, Lance IVF_PQ.

    Args:
        panel: The tier to score.
        provider: Query embedder (the preset's, on the live path).
        dim: Embedding dimension.
        budget: Evidence budget in cl100k tokens.
        cutoffs: Scorecard cut-offs.
        native_k: Native prefix length for the shared scorecard.
        latency_k: Native k of the latency protocol.
        passes: Timed passes per question.
        warmups: Warming calls per question.
        ann_builds: IVF_PQ builds at this tier (0 = do not run the gate).
        nprobes: IVF probe count.
        scratch_root: Scratch directory for the ANN build copies.

    Returns:
        Both tiers' engine points as measured, with the ANN row when asked for.
    """
    tokens = ContentTokens(panel.sqlite_path)
    points: list[EnginePoint] = []
    flat_ranked: list[list[str]] = []
    try:
        reset_ram_peak()
        points.append(
            _point(
                open_sqlite_engine(panel, provider, dim=dim),
                panel,
                tokens,
                budget=budget,
                cutoffs=cutoffs,
                native_k=native_k,
                latency_k=latency_k,
                passes=passes,
                warmups=warmups,
            )
        )
        reset_ram_peak()
        flat = open_lance_engine(panel, provider, dim=dim)
        try:
            flat_ranked = rank_ids(flat.search, panel.questions, k=native_k)
            flat_quality = score_ranked(
                panel.size,
                flat.name,
                panel.questions,
                flat_ranked,
                tokens,
                budget=budget,
                cutoffs=cutoffs,
                native_k=native_k,
            )
            flat_latency = time_engine(
                flat.name,
                flat.search,
                panel.questions,
                k=latency_k,
                passes=passes,
                warmups=warmups,
            )
            points.append(
                EnginePoint(
                    quality=flat_quality,
                    latency=flat_latency,
                    ann=None,
                    ram_mb=ram_mb(),
                    store_bytes=flat.bytes,
                )
            )
        finally:
            flat.close()

        if ann_builds > 0:
            builds = build_ann_candidates(
                panel,
                provider,
                flat_ranked,
                dim=dim,
                builds=ann_builds,
                nprobes=nprobes,
                scratch_root=(
                    Path(scratch_root)
                    if scratch_root is not None
                    else panel.root / "ann-scratch"
                ),
            )
            ann_row = AnnRow(
                engine=ENGINE_LANCE_ANN,
                tier=panel.size,
                builds=builds,
                nprobes=nprobes,
            )
            points.append(
                _ann_point(
                    panel,
                    provider,
                    tokens,
                    ann_row,
                    dim=dim,
                    scratch_root=(
                        Path(scratch_root)
                        if scratch_root is not None
                        else panel.root / "ann-scratch"
                    ),
                    budget=budget,
                    cutoffs=cutoffs,
                    native_k=native_k,
                    latency_k=latency_k,
                    passes=passes,
                    warmups=warmups,
                )
            )
    finally:
        tokens.close()
    return TierReport(size=panel.size, points=tuple(points))


def _point(
    engine: Engine,
    panel: TierPanel,
    tokens: TokenCounter,
    *,
    budget: int,
    cutoffs: Sequence[int],
    native_k: int,
    latency_k: int,
    passes: int,
    warmups: int,
) -> EnginePoint:
    """Score and time one open engine row, then close it."""
    try:
        quality = score_engine(
            panel.size,
            engine.name,
            engine.search,
            panel.questions,
            tokens,
            budget=budget,
            cutoffs=cutoffs,
            native_k=native_k,
        )
        latency = time_engine(
            engine.name,
            engine.search,
            panel.questions,
            k=latency_k,
            passes=passes,
            warmups=warmups,
        )
        return EnginePoint(
            quality=quality,
            latency=latency,
            ann=None,
            ram_mb=ram_mb(),
            store_bytes=engine.bytes,
        )
    finally:
        engine.close()


def _ann_point(
    panel: TierPanel,
    provider: EmbeddingProvider,
    tokens: TokenCounter,
    ann_row: AnnRow,
    *,
    dim: int,
    scratch_root: Path,
    budget: int,
    cutoffs: Sequence[int],
    native_k: int,
    latency_k: int,
    passes: int,
    warmups: int,
) -> EnginePoint:
    """Score the median-recall IVF_PQ build so the ANN row is comparable."""
    median = ann_row.median_build()
    directory = Path(scratch_root) / f"build-{median.build}" / LANCE_NAME
    reset_ram_peak()
    engine = open_lance_engine(
        panel,
        provider,
        dim=dim,
        ann="ivf_pq",
        lancedb_path=directory,
        nprobes=ann_row.nprobes,
        store_bytes_=dir_bytes(directory),
    )
    try:
        quality = score_engine(
            panel.size,
            engine.name,
            engine.search,
            panel.questions,
            tokens,
            budget=budget,
            cutoffs=cutoffs,
            native_k=native_k,
        )
        latency = time_engine(
            engine.name,
            engine.search,
            panel.questions,
            k=latency_k,
            passes=passes,
            warmups=warmups,
        )
        return EnginePoint(
            quality=quality,
            latency=latency,
            ann=ann_row,
            ram_mb=ram_mb(),
            store_bytes=engine.bytes,
        )
    finally:
        engine.close()


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _pct(value: float) -> str:
    """A share as a percentage with two decimals."""
    return f"{100.0 * value:.2f}%"


def _mb(count: int) -> str:
    """Bytes as MiB with one decimal."""
    return f"{count / (1024.0 * 1024.0):.1f}"


def render(scorecard: Scorecard) -> str:
    """Render the scorecard as the markdown report (git-ignored output)."""
    cutoffs = list(scorecard.cutoffs)
    head = [f"Hit@{cutoff}" for cutoff in cutoffs]
    frac = [f"FracRec@{cutoff}" for cutoff in cutoffs]
    all_ev = [f"AllEv@{cutoff}" for cutoff in cutoffs]
    columns = [
        "engine",
        "scored",
        "unresolved",
        *head,
        *frac,
        *all_ev,
        f"recall@{NATIVE_RECALL_K}",
        "MRR",
        "latency k",
        "p50 ms",
        "p95 ms",
        "calls",
        "RAM MiB",
        "store MiB",
    ]
    lines = [
        "# Scale scorecard — paired per-tier (plan §3.2 + §9)",
        "",
        f"- generated: {scorecard.generated_at}",
        f"- embedder: {scorecard.model_id} ({scorecard.preset}, "
        f"{scorecard.dim}-d) — query embedding is inside every latency call",
        f"- quality: Hit / Fractional Recall / All-evidence at "
        f"{', '.join(str(cutoff) for cutoff in cutoffs)} under the literal "
        f"cl100k budget of {scorecard.budget} tokens; native top "
        f"{scorecard.native_k} queried once per question; macro over the "
        "fully labelled questions of the tier panel",
        f"- latency: native k={scorecard.latency_k}, "
        f"{scorecard.warmups} warming call then {scorecard.passes} timed "
        "passes per question, wall-clock around the full retrieval call "
        "(query embedding + vector leg + FTS5 + RRF)",
        f"- IVF_PQ gate: recall@{scorecard.native_k} against flat over "
        f"{scorecard.ann_builds} unseeded builds (min/mean/max); the median "
        "build carries the row's quality and latency",
        "- no pass rule is pre-registered for latency, RAM or disk on the "
        "tiers: the bench_vector p95 budgets are the synthetic bench's, and "
        "the §9 load protocol lists memory and disk as reported per point — "
        "so every number below is reported, none is thresholded",
        "- RAM is the process's peak resident set from the moment that row "
        "was opened (the RSS high-water mark is reset per point); store MiB "
        "is the bytes that row occupies on disk",
        "- engine rows share one canonical SQLite database, one FTS5 lexical "
        "index and one set of stored vectors; they differ in where the "
        "vectors live and how they are searched",
        "",
    ]
    for tier in scorecard.tiers:
        lines.append(f"## {tier.size:,} records")
        lines.append("")
        lines.append("| " + " | ".join(columns) + " |")
        lines.append("|" + "---|" * len(columns))
        for point in tier.points:
            quality = point.quality
            latency = point.latency
            cells = [
                quality.engine,
                str(quality.scored),
                str(quality.unresolved),
                *[_pct(quality.hit[cutoff]) for cutoff in scorecard.cutoffs],
                *[_pct(quality.frac[cutoff]) for cutoff in scorecard.cutoffs],
                *[_pct(quality.all_evidence[cutoff]) for cutoff in scorecard.cutoffs],
                _pct(quality.recall_native),
                f"{quality.mrr:.4f}",
                str(latency.k),
                f"{latency.p50_ms:.2f}",
                f"{latency.p95_ms:.2f}",
                str(latency.calls),
                f"{point.ram_mb:.1f}",
                _mb(point.store_bytes),
            ]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
        ann_points = [point for point in tier.points if point.ann is not None]
        for point in ann_points:
            ann = point.ann
            assert ann is not None  # narrowed by the filter above
            verdict = (
                "min/mean/max recall@"
                f"{scorecard.native_k}: {_pct(ann.recall_min)} / "
                f"{_pct(ann.recall_mean)} / {_pct(ann.recall_max)} over "
                f"{len(ann.builds)} builds; nprobes "
                f"{'engine default' if ann.nprobes is None else ann.nprobes}"
            )
            lines.append(f"### {tier.size:,} — IVF_PQ recall vs flat")
            lines.append("")
            lines.append("| build | recall vs flat | p50 ms | p95 ms |")
            lines.append("|---|---:|---:|---:|")
            for build in ann.builds:
                lines.append(
                    f"| {build.build} | {_pct(build.recall)} | "
                    f"{build.p50_ms:.2f} | {build.p95_ms:.2f} |"
                )
            lines.append("")
            lines.append(f"- {verdict}")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_report(scorecard: Scorecard, path: Path) -> Path:
    """Write the rendered scorecard to *path* (creating its directory)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render(scorecard), encoding="utf-8")
    return target


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_provider(preset: str) -> EmbeddingProvider:
    """The embedding provider for *preset* (``lemonade-embed`` on the live path)."""
    settings = get_settings()
    if preset not in settings.presets:
        raise ScorecardError(
            f"unknown embedding preset {preset!r}; have {sorted(settings.presets)}"
        )
    return build_embedding_provider(settings.presets[preset])


def collect(
    roots: Iterable[Path],
    *,
    provider: EmbeddingProvider,
    dim: int,
    preset: str = "",
    budget: int = PUBLIC_BUDGET,
    cutoffs: Sequence[int] = CUTOFFS,
    native_k: int = NATIVE_K,
    latency_k: int = LATENCY_K,
    passes: int = LATENCY_PASSES,
    warmups: int = WARMUP_CALLS,
    ann_sizes: Sequence[int] = (),
    ann_builds: int = ANN_BUILDS,
    nprobes: int | None = None,
    scratch_root: Path | None = None,
) -> Scorecard:
    """Score every tier directory in *roots* and return the whole scorecard."""
    tiers: list[TierReport] = []
    model_id = ""
    for root in roots:
        panel = load_tier(root)
        model_id = model_id or panel.model_id
        tiers.append(
            score_tier(
                panel,
                provider,
                dim=dim,
                budget=budget,
                cutoffs=cutoffs,
                native_k=native_k,
                latency_k=latency_k,
                passes=passes,
                warmups=warmups,
                ann_builds=ann_builds if panel.size in set(ann_sizes) else 0,
                nprobes=nprobes,
                scratch_root=scratch_root,
            )
        )
    return Scorecard(
        generated_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        preset=preset,
        model_id=model_id,
        dim=dim,
        budget=budget,
        cutoffs=tuple(cutoffs),
        native_k=native_k,
        latency_k=latency_k,
        passes=passes,
        warmups=warmups,
        ann_builds=ann_builds,
        tiers=tuple(tiers),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m eval.scale.tier_scorecard`` — score the tier stores."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tiers-dir", type=Path, default=DEFAULT_TIERS_DIR)
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=list(tier_build.TIER_SIZES)
    )
    parser.add_argument("--preset", default=tier_build.EMBED_PRESET)
    parser.add_argument("--budget", type=int, default=PUBLIC_BUDGET)
    parser.add_argument("--cutoffs", type=int, nargs="+", default=list(CUTOFFS))
    parser.add_argument("--native-k", type=int, default=NATIVE_K)
    parser.add_argument("--latency-k", type=int, default=LATENCY_K)
    parser.add_argument("--passes", type=int, default=LATENCY_PASSES)
    parser.add_argument("--warmups", type=int, default=WARMUP_CALLS)
    parser.add_argument(
        "--ann-sizes",
        type=int,
        nargs="+",
        default=[max(tier_build.TIER_SIZES)],
        help="tiers that get the IVF_PQ recall-vs-flat gate",
    )
    parser.add_argument("--ann-builds", type=int, default=ANN_BUILDS)
    parser.add_argument(
        "--nprobes",
        type=int,
        default=None,
        help="IVF probe count (engine default when omitted)",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_SCORECARD)
    parser.add_argument(
        "--scratch-dir",
        type=Path,
        default=None,
        help="where the ANN build copies live (default: <tier>/ann-scratch)",
    )
    args = parser.parse_args(argv)
    if not args.sizes or args.budget < 1 or args.native_k < 1:
        print(
            "error: sizes must be non-empty and budget/native-k positive",
            file=sys.stderr,
        )
        return 2
    roots = [args.tiers_dir / str(size) for size in args.sizes]
    missing = [str(root) for root in roots if not (root / MANIFEST_NAME).is_file()]
    if missing:
        print(f"error: no tier manifest at {', '.join(missing)}", file=sys.stderr)
        return 2
    try:
        provider = build_provider(args.preset)
        dim = get_settings().presets[args.preset].dim
        scorecard = collect(
            roots,
            provider=provider,
            dim=dim,
            preset=args.preset,
            budget=args.budget,
            cutoffs=args.cutoffs,
            native_k=args.native_k,
            latency_k=args.latency_k,
            passes=args.passes,
            warmups=args.warmups,
            ann_sizes=args.ann_sizes,
            ann_builds=args.ann_builds,
            nprobes=args.nprobes,
            scratch_root=args.scratch_dir,
        )
    except (ScorecardError, tier_build.TierBuildError) as exc:
        print(f"scorecard: {exc}", file=sys.stderr)
        return 1
    path = write_report(scorecard, args.out)
    print(render(scorecard))
    print(f"# report: {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
