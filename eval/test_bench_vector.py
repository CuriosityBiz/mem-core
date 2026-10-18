"""Tests for eval.bench_vector — vector gate-2 benchmark.

Verifies (never wall-clock values):
- deterministic synthetic fixtures (same contents/ids across builds)
- vec0 vs exact-scan top-k identical at all fixture room sizes
- recall@k shape (value in [0, 1]; exactly 1.0 for exact-content queries)
- BenchRow structure and threshold evaluation branches
- threshold preamble written before any measured row (auditable order),
  idempotent, and safe to append to a pre-existing file
- append-only row writing without header duplication
- CLI exit codes: 0 (pass), 1 (threshold failure), 2 (argument error)

Tests use a tiny offline ladder (FakeEmbedder, in-memory store) for speed.
"""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from typing import ClassVar

import pytest

import eval.bench_vector as bench
from eval._store.types import EMBEDDING_DIM, Scope
from eval.bench_vector import (
    RANK_AGREEMENT_THRESHOLD,
    RECALL_DIFF_THRESHOLD,
    RESULTS_PATH,
    BenchmarkFixture,
    BenchRow,
    append_rows,
    bench_room,
    build_fixture,
    row_ok,
    write_preamble,
)
from eval.embeddings import FakeEmbedder
from eval.metrics import DEFAULT_K
from eval.store import MemoryStore

# Tiny offline ladder: fast, deterministic, exercises every code path that
# the real ladder (100/500/2000/5000) exercises.
_SIZES: tuple[int, ...] = (12, 24)
_QUERIES = 2
_REPEATS = 2


@pytest.fixture
def store() -> Generator[MemoryStore]:
    """In-memory store for a single test."""
    s = MemoryStore(dim=EMBEDDING_DIM)
    yield s
    s.close()


@pytest.fixture
def provider() -> FakeEmbedder:
    """Deterministic fake embedder (no network, no real model)."""
    return FakeEmbedder(dim=EMBEDDING_DIM)


@pytest.fixture
def fixture(store: MemoryStore, provider: FakeEmbedder) -> BenchmarkFixture:
    """Tiny synthetic fixture ingested into an in-memory store."""
    return build_fixture(store, provider, _SIZES)


@pytest.fixture
def results_file(tmp_path: Path) -> Path:
    """Isolated results path (module RESULTS_PATH is monkeypatched)."""
    return tmp_path / "RESULTS.md"


# ---------------------------------------------------------------------------
# Threshold constants pinned before any measured run
# ---------------------------------------------------------------------------


class TestThresholdConstants:
    def test_recall_equivalence_is_exact(self) -> None:
        """sqlite-vec 0.1.9 is brute force — permitted gap must be zero."""
        assert RECALL_DIFF_THRESHOLD == 0.0

    def test_rank_agreement_requires_identity(self) -> None:
        """Every query must produce an identical vec0/exact top-k."""
        assert RANK_AGREEMENT_THRESHOLD == 1.0

    def test_latency_budgets_cover_ladder_and_default(self) -> None:
        """Budgets exist per backend for every ladder size, plus fallback."""
        expected_sizes = {100, 500, 2000, 5000}
        assert bench.DEFAULT_ROOM_SIZES == (100, 500, 2000, 5000)
        for backend in ("exact_scan", "vec0", "lexical"):
            assert set(bench.P95_LATENCY_BUDGET_MS[backend]) == expected_sizes
            assert all(v > 0.0 for v in bench.P95_LATENCY_BUDGET_MS[backend].values())
        assert bench.DEFAULT_P95_BUDGET_MS > 0.0

    def test_budget_fallback_for_unlisted_size(self) -> None:
        """Sizes outside the ladder use the documented fallback budget."""
        assert bench._budget_for("vec0", 7) == bench.DEFAULT_P95_BUDGET_MS
        assert (
            bench._budget_for("exact_scan", 100)
            == (bench.P95_LATENCY_BUDGET_MS["exact_scan"][100])
        )


# ---------------------------------------------------------------------------
# Deterministic fixtures
# ---------------------------------------------------------------------------


class TestFixture:
    def test_deterministic_across_stores(
        self, provider: FakeEmbedder, fixture: BenchmarkFixture
    ) -> None:
        """Two independent builds produce identical contents and ids."""
        with MemoryStore(dim=EMBEDDING_DIM) as other:
            f2 = build_fixture(other, provider, _SIZES)
        f1 = fixture
        assert f1.rooms.keys() == f2.rooms.keys()
        for size in _SIZES:
            assert f1.rooms[size].contents == f2.rooms[size].contents
            assert f1.rooms[size].memory_ids == f2.rooms[size].memory_ids

    def test_counts_match_ladder(self, fixture: BenchmarkFixture) -> None:
        """Each room holds exactly its requested number of memories."""
        for size in _SIZES:
            room = fixture.rooms[size]
            assert room.size == size
            assert len(room.contents) == size
            assert len(room.memory_ids) == size
            assert len(set(room.memory_ids)) == size

    def test_contents_have_unique_doc_token(self, fixture: BenchmarkFixture) -> None:
        """Each content carries a unique ``doc{i}`` token (FTS-friendly)."""
        for size in _SIZES:
            contents = fixture.rooms[size].contents
            assert all(f"doc{idx} " in contents[idx] for idx in range(size))


# ---------------------------------------------------------------------------
# Backend equivalence + recall shape
# ---------------------------------------------------------------------------


class TestBackendEquivalence:
    def test_vec0_exact_identical_top_k(
        self,
        store: MemoryStore,
        provider: FakeEmbedder,
        fixture: BenchmarkFixture,
    ) -> None:
        """vec0 and exact scan return identical top-k id lists (brute force)."""
        for size in _SIZES:
            room = fixture.rooms[size]
            for idx in range(room.size):
                emb = provider.embed([room.contents[idx]])[0]
                scope: Scope = {"room_id": room.room_id}
                vec0 = store.search_vectors(emb, k=DEFAULT_K, scope=scope)
                exact = store.search_vectors_exact_scan(emb, k=DEFAULT_K, scope=scope)
                assert [h["memory_id"] for h in vec0] == [h["memory_id"] for h in exact]


class TestBenchRoom:
    def test_row_structure(
        self,
        store: MemoryStore,
        provider: FakeEmbedder,
        fixture: BenchmarkFixture,
    ) -> None:
        """bench_room returns one row per backend with sane fields."""
        rows = bench_room(
            store,
            provider,
            fixture.rooms[_SIZES[0]],
            k=DEFAULT_K,
            queries_per_room=_QUERIES,
            repeats=_REPEATS,
        )
        assert len(rows) == 3
        assert [r.backend for r in rows] == ["exact_scan", "vec0", "lexical"]
        for row in rows:
            assert row.room_size == _SIZES[0]
            assert row.k == DEFAULT_K
            assert row.queries == _QUERIES
            assert 0.0 <= row.recall <= 1.0
            assert row.mean_ms >= 0.0
            assert row.p95_ms >= row.mean_ms  # p95 of non-negative samples
            if row.backend == "vec0":
                assert row.recall_diff is not None
                assert abs(row.recall_diff) <= RECALL_DIFF_THRESHOLD
                assert row.rank_agreement == 1.0
            else:
                assert row.recall_diff is None
                assert row.rank_agreement is None

    def test_recall_is_perfect_for_exact_content_queries(
        self,
        store: MemoryStore,
        provider: FakeEmbedder,
        fixture: BenchmarkFixture,
    ) -> None:
        """Ground truth (own content) must be recalled at 1.0 by all backends."""
        rows = bench_room(
            store,
            provider,
            fixture.rooms[_SIZES[1]],
            k=DEFAULT_K,
            queries_per_room=_QUERIES,
            repeats=_REPEATS,
        )
        assert all(row.recall == 1.0 for row in rows)

    def test_row_ok_branches(self, results_file: Path) -> None:
        """Threshold evaluation covers pass, latency fail, and recall fail."""
        base = BenchRow(
            backend="vec0",
            room_size=100,
            k=DEFAULT_K,
            queries=1,
            recall=1.0,
            recall_diff=0.0,
            rank_agreement=1.0,
            mean_ms=1.0,
            p95_ms=1.0,
        )
        assert row_ok(base)
        slow = BenchRow(
            backend="vec0",
            room_size=100,
            k=DEFAULT_K,
            queries=1,
            recall=1.0,
            recall_diff=0.0,
            rank_agreement=1.0,
            mean_ms=10_000.0,
            p95_ms=10_000.0,
        )
        assert not row_ok(slow)
        recall_gap = BenchRow(
            backend="vec0",
            room_size=100,
            k=DEFAULT_K,
            queries=1,
            recall=0.5,
            recall_diff=0.5,
            rank_agreement=1.0,
            mean_ms=1.0,
            p95_ms=1.0,
        )
        assert not row_ok(recall_gap)
        rank_gap = BenchRow(
            backend="vec0",
            room_size=100,
            k=DEFAULT_K,
            queries=1,
            recall=1.0,
            recall_diff=0.0,
            rank_agreement=0.5,
            mean_ms=1.0,
            p95_ms=1.0,
        )
        assert not row_ok(rank_gap)
        lexical = BenchRow(
            backend="lexical",
            room_size=100,
            k=DEFAULT_K,
            queries=1,
            recall=1.0,
            recall_diff=None,
            rank_agreement=None,
            mean_ms=1.0,
            p95_ms=1.0,
        )
        assert row_ok(lexical)  # pinned reference: latency only
        assert not row_ok(
            BenchRow(
                backend="lexical",
                room_size=100,
                k=DEFAULT_K,
                queries=1,
                recall=1.0,
                recall_diff=None,
                rank_agreement=None,
                mean_ms=10_000.0,
                p95_ms=10_000.0,
            )
        )


# ---------------------------------------------------------------------------
# RESULTS.md: preamble-before-rows ordering, append-only
# ---------------------------------------------------------------------------


class TestResultsFile:
    def _rows(self, ok: bool) -> list[BenchRow]:
        return [
            BenchRow(
                backend="vec0",
                room_size=12,
                k=DEFAULT_K,
                queries=1,
                recall=1.0,
                recall_diff=0.0,
                rank_agreement=1.0,
                mean_ms=0.1,
                p95_ms=0.2 if ok else 10_000.0,
            ),
        ]

    def test_preamble_precedes_measured_rows(self, results_file: Path) -> None:
        """Threshold block is written before the first measured row."""
        write_preamble(results_file)
        append_rows(results_file, self._rows(ok=True))
        content = results_file.read_text(encoding="utf-8")
        marker_idx = content.index(bench._PREAMBLE_MARKER)
        budgets_idx = content.index("recall@k gap")
        first_row_idx = content.index("| vec0 ")
        assert marker_idx < budgets_idx < first_row_idx
        assert "| date | backend |" in content

    def test_preamble_idempotent(self, results_file: Path) -> None:
        """Rewriting the preamble never duplicates the marker."""
        write_preamble(results_file)
        write_preamble(results_file)
        content = results_file.read_text(encoding="utf-8")
        assert content.count(bench._PREAMBLE_MARKER) == 1

    def test_preamble_appends_to_existing_file(self, results_file: Path) -> None:
        """A file first written by run_eval gets the block appended."""
        results_file.write_text("| date | model_id | variant |\n", encoding="utf-8")
        write_preamble(results_file)
        content = results_file.read_text(encoding="utf-8")
        assert content.startswith("| date | model_id |")  # untouched
        assert bench._PREAMBLE_MARKER in content

    def test_append_only_no_header_duplication(self, results_file: Path) -> None:
        """Second row append adds rows only — header written exactly once."""
        write_preamble(results_file)
        append_rows(results_file, self._rows(ok=True))
        append_rows(results_file, self._rows(ok=True))
        content = results_file.read_text(encoding="utf-8")
        assert content.count("| date | backend |") == 1
        assert content.count("| vec0 ") == 2

    def test_row_content_and_verdict(self, results_file: Path) -> None:
        """Rows carry backend, size, recall, and PASS/FAIL verdict."""
        write_preamble(results_file)
        append_rows(results_file, self._rows(ok=True))
        append_rows(results_file, self._rows(ok=False))
        content = results_file.read_text(encoding="utf-8")
        assert "| vec0 | 12 | 3 | 1 | 1.0000 | +0.0000 | 1.0000 |" in content
        assert " PASS |" in content
        assert " FAIL |" in content

    def test_default_results_path_points_at_eval(self) -> None:
        """RESULTS_PATH matches the run_eval writer location."""
        assert RESULTS_PATH.name == "RESULTS.md"
        assert RESULTS_PATH.parent.name == "eval"


# ---------------------------------------------------------------------------
# CLI exit codes
# ---------------------------------------------------------------------------


class TestMain:
    _argv: ClassVar[list[str]] = [
        "--sizes",
        "12",
        "24",
        "--queries-per-room",
        "2",
        "--repeats",
        "2",
    ]

    def test_exit_0_all_thresholds_pass(
        self, monkeypatch: pytest.MonkeyPatch, results_file: Path
    ) -> None:
        """Tiny ladder run passes all pinned thresholds."""
        monkeypatch.setattr(bench, "RESULTS_PATH", results_file)
        assert bench.main(self._argv) == 0
        content = results_file.read_text(encoding="utf-8")
        assert content.count("| vec0 ") == 2  # one per ladder size
        assert bench._PREAMBLE_MARKER in content

    def test_exit_1_on_latency_failure(
        self, monkeypatch: pytest.MonkeyPatch, results_file: Path
    ) -> None:
        """Zero latency budgets force every row below threshold → exit 1."""
        monkeypatch.setattr(bench, "RESULTS_PATH", results_file)
        monkeypatch.setattr(
            bench,
            "P95_LATENCY_BUDGET_MS",
            {
                b: {s: 0.0 for s in (100, 500, 2000, 5000)}
                for b in ("exact_scan", "vec0", "lexical")
            },
        )
        # Sizes outside the ladder use the fallback budget — zero it too.
        monkeypatch.setattr(bench, "DEFAULT_P95_BUDGET_MS", 0.0)
        assert bench.main(self._argv) == 1

    def test_exit_1_on_recall_equivalence_violation(
        self, monkeypatch: pytest.MonkeyPatch, results_file: Path
    ) -> None:
        """A negative permitted recall gap makes vec0 rows fail."""
        monkeypatch.setattr(bench, "RESULTS_PATH", results_file)
        monkeypatch.setattr(bench, "RECALL_DIFF_THRESHOLD", -0.5)
        assert bench.main(self._argv) == 1

    def test_exit_2_on_argument_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Invalid sizes/repeats/k are rejected with exit code 2."""
        for argv in (
            ["--sizes", "0"],
            ["--repeats", "0"],
            ["--queries-per-room", "0"],
            ["--k", "0"],
        ):
            with pytest.raises(SystemExit) as exc:
                bench.main(argv)
            assert exc.value.code == 2


# (end of tests)
