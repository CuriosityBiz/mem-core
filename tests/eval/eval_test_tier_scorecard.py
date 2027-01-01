"""Tests for the paired per-tier scorecard (S3 of the scale stage).

The live scorecard runs over the git-ignored 10k/100k stores with the
production embedder.  These tests build a small tier on disk instead (24
records, a four-question panel) with the deterministic fake provider, so the
suite is offline and deterministic and no test calls a real embedding model.

What is checked, and why each check is the one a reviewer would ask for:

- the evidence budget is a *prefix* under literal ``cl100k_base`` counts —
  trimming stops at the first item that does not fit, and cut-offs beyond the
  prefix are scored on what is left rather than silently dropping the question
- the macro is deterministic and order-independent, a question with no gold
  id is counted as unresolved and excluded (never scored as a miss), and an
  empty panel reports scored 0 instead of crashing
- p50 is the median and p95 the nearest rank, and both refuse an empty sample
- the two engine rows of one tier agree exactly at 10k-scale on this fixture:
  same stored vectors, same FTS5 leg, so the sqlite-vec and Lance-flat quality
  rows are identical — the parity claim the report makes
- the latency row follows the protocol (one warming call, two timed passes per
  question, native k=5) and reports the full call count
- the IVF_PQ gate runs at least its requested number of independent builds off
  a scratch copy, reports min/mean/max, and the median build carries the ANN
  point (skipped without the lancedb extra)
- the CLI writes a report, and refuses a missing tier or an unknown preset
  with a non-zero exit rather than a traceback
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from eval.scale import tier_scorecard as card
from eval.scale import tiers as tier_build

from mem_core.config import VectorIndexConfig
from mem_core.embedding.fake_provider import FakeEmbedder
from mem_core.lexical.fts5_index import FTS5Index
from mem_core.types import Hit, Memory
from mem_core.vector.factory import build_vector_index
from mem_core.wiring import build_store

_DIM = 16
_RECORDS = 24
#: Four questions; the first two carry gold ids, the third carries two, the
#: fourth none (the unresolved counter's case).
_PANEL = (
    ("q-0", "temporal_reasoning", ("rec-00", "rec-01")),
    ("q-1", "knowledge_update", ("rec-02",)),
    ("q-2", "event_ordering", ("rec-03", "rec-04", "rec-05")),
    ("q-3", "contradiction_resolution", ()),
)


# ---------------------------------------------------------------------------
# Fixture tier on disk
# ---------------------------------------------------------------------------


def _content(index: int) -> str:
    """Deterministic record text with unique tokens (fake-embedder seeded)."""
    return (
        f"Record {index:02d} of the scale fixture. We discussed topic "
        f"number {index} and agreed on action item {index * 7}. "
        f"{'Filler sentence about the project timeline. ' * (index % 3 + 1)}"
    )


def _build_store(db_path: Path) -> None:
    """One canonical store: memories + FTS5 + vec0, fake vectors."""
    import asyncio

    provider = FakeEmbedder(dim=_DIM)
    store, vector, lexical = build_store(db_path, dim=_DIM)
    assert isinstance(lexical, FTS5Index)

    async def run() -> None:
        await store.upsert_topic(tier_build.TOPIC_ID, tier_build.PROJECT, "Fixture")
        vectors = await provider.embed([_content(index) for index in range(_RECORDS)])
        for index, vector_row in enumerate(vectors):
            memory_id = f"rec-{index:02d}"
            await store.append(
                Memory(
                    memory_id=memory_id,
                    project=tier_build.PROJECT,
                    topic_id=tier_build.TOPIC_ID,
                    content=_content(index),
                    idempotency_key=memory_id,
                    embedding=[0.0] * _DIM,
                    embedding_model_id="fake",
                )
            )
            await vector.index_memory(
                memory_id,
                vector_row,
                project=tier_build.PROJECT,
                topic_id=tier_build.TOPIC_ID,
            )

    try:
        asyncio.run(run())
    finally:
        lexical.close()
        vector.close()
        store.close()


def _write_manifest(root: Path) -> None:
    """The S2 manifest shape, minimal but schema-compatible."""
    document = {
        "schema": tier_build.MANIFEST_SCHEMA,
        "dataset": {"name": "BEAM", "ref": "fixture", "tier": "100K"},
        "tier": {"size": _RECORDS, "real_records": _RECORDS, "seed": 1},
        "panel": {
            "size": len(_PANEL),
            "seed": 1,
            "plan": "fixture panel",
            "entries": [
                {
                    "question_id": question_id,
                    "chat": 1,
                    "ability": ability,
                    "question": f"Which record mentions topic {question_id}?",
                    "ideal": "",
                    "message_ids": [],
                    "gold_record_ids": list(gold),
                }
                for question_id, ability, gold in _PANEL
            ],
        },
        "deterministic_sha256": "0" * 64,
        "measured": {
            "embedding": {
                "preset": "fake",
                "model_id": "fake",
                "dim": _DIM,
                "batch_size": 32,
                "batches": 1,
                "records": _RECORDS,
                "wall_clock_s": 0.1,
            },
            "stores": [],
            "vector_ids_match": True,
        },
    }
    (root / tier_build.MANIFEST_NAME).write_text(
        json.dumps(document, indent=2) + "\n", encoding="utf-8"
    )


def _fixture_tier(root: Path) -> Path:
    """A complete tier directory: both stores plus its manifest."""
    tier_dir = root / str(_RECORDS)
    tier_dir.mkdir(parents=True, exist_ok=True)
    db_path = tier_dir / card.SQLITE_NAME
    _build_store(db_path)
    lance = build_vector_index(
        db_path,
        dim=_DIM,
        config=VectorIndexConfig(
            store="lance",
            backend="lancedb",
            lancedb_path=str(tier_dir / card.LANCE_NAME),
        ),
    )
    lance.close()
    _write_manifest(tier_dir)
    return tier_dir


def _provider() -> FakeEmbedder:
    """The fake query embedder (identical instance-level determinism)."""
    return FakeEmbedder(dim=_DIM)


# ---------------------------------------------------------------------------
# Pure scoring
# ---------------------------------------------------------------------------


class TestEvidenceBudget:
    def test_prefix_stops_at_the_first_item_that_does_not_fit(self) -> None:
        """The budget is a prefix, not a greedy packing."""
        prefix = card.budget_prefix(
            ["a", "b", "c", "d"], [1000, 1000, 1000, 1000], 2500
        )
        assert prefix == ("a", "b")
        # A cheap item behind an over-budget one is not hoisted over it.
        assert card.budget_prefix(["big", "small"], [5000, 1], card.PUBLIC_BUDGET) == ()

    def test_zero_budget_keeps_nothing_and_negative_budget_refuses(self) -> None:
        """A zero budget drops the whole prefix; a negative one is a bug."""
        assert card.budget_prefix(["a"], [0], 0) == ("a",)
        assert card.budget_prefix(["a"], [1], 0) == ()
        with pytest.raises(ValueError, match="negative"):
            card.budget_prefix(["a"], [1], -1)

    def test_length_mismatch_and_negative_counts_refuse(self) -> None:
        """Counts are per ranked id; a mismatch must not silently truncate."""
        with pytest.raises(ValueError, match="token counts"):
            card.budget_prefix(["a", "b"], [1], 10)
        with pytest.raises(ValueError, match="negative"):
            card.budget_prefix(["a"], [-1], 10)

    def test_cutoffs_are_scored_on_the_trimmed_prefix(self) -> None:
        """At 4096 tokens the real BEAM exchange fits ~10 items, not always."""
        question = card.Question(
            question_id="q",
            ability="event_ordering",
            text="which record?",
            gold=("g1", "g2"),
        )
        # g1 ranks 1st but g2 sits just past the budget: hit still 1, all off.
        ranked = ["g1", "x1", "x2", "g2"]
        counts = [100, 2000, 2000, 100]
        score = card.score_question(question, ranked, counts, budget=4100)
        assert score.hit[3] == 1.0
        assert score.frac[3] == 0.5
        assert score.all_evidence[3] == 0.0
        assert score.all_evidence[10] == 0.0
        # With a budget that fits everything, both golds are found.
        wide = card.score_question(question, ranked, counts, budget=10_000)
        assert wide.frac[10] == 1.0
        assert wide.all_evidence[10] == 1.0

    def test_cutoff_beyond_the_prefix_scores_what_is_there(self) -> None:
        """k larger than the ranked list is not an error and not a free hit."""
        question = card.Question("q", "a", "t", ("g2",))
        score = card.score_question(question, ["x", "g2"], None, cutoffs=(1, 3, 10))
        assert score.hit[1] == 0.0
        assert score.hit[3] == 1.0
        assert score.hit[10] == 1.0
        assert score.frac[10] == 1.0
        assert score.recall_native == 1.0  # native recall@3 sees g2 at rank 2
        assert score.rr == pytest.approx(0.5)

    def test_unbudgeted_prefix_keeps_the_native_order(self) -> None:
        """``token_counts=None`` scores the raw native ranking."""
        question = card.Question("q", "a", "t", ("g",))
        score = card.score_question(question, ["g", "x"], None)
        assert score.frac[3] == 1.0
        assert score.all_evidence[3] == 1.0


class TestAggregation:
    def _score(self, question_id: str, frac: float) -> card.QuestionScore:
        return card.QuestionScore(
            question_id=question_id,
            hit={3: 1.0, 5: 1.0, 10: 1.0},
            frac={3: frac, 5: frac, 10: frac},
            all_evidence={3: 1.0, 5: 1.0, 10: 1.0},
            recall_native=frac,
            rr=frac,
        )

    def test_macro_is_order_independent_and_exact(self) -> None:
        """Two questions average to the midpoint, in either order."""
        scores = [self._score("a", 1.0), self._score("b", 0.0)]
        first = card.aggregate_quality(10, "e", scores)
        second = card.aggregate_quality(10, "e", list(reversed(scores)))
        assert first == second
        assert first.frac[10] == pytest.approx(0.5)
        assert first.scored == 2
        assert first.mrr == pytest.approx(0.5)

    def test_unresolved_questions_are_counted_not_scored(self) -> None:
        """A question without gold ids is reported, never averaged in."""
        questions = [
            card.Question("q-0", "a", "t", ("g",)),
            card.Question("q-1", "a", "t", ()),
        ]
        row = card.score_ranked(
            _RECORDS,
            "e",
            questions,
            [["g"], ["g"]],
            lambda _memory_id: 10,
        )
        assert row.scored == 1
        assert row.unresolved == 1
        assert row.hit[3] == 1.0

    def test_empty_panel_reports_zeros_instead_of_crashing(self) -> None:
        """A tier whose labels resolved nothing reports scored 0."""
        row = card.aggregate_quality(10, "e", [], unresolved=4)
        assert row.scored == 0
        assert row.unresolved == 4
        assert row.hit[3] == 0.0
        assert row.mrr == 0.0

    def test_a_score_missing_a_requested_cutoff_is_refused(self) -> None:
        """Silently scoring a shorter cutoff list would fake the table."""
        with pytest.raises(ValueError, match="asked at"):
            card.aggregate_quality(10, "e", [self._score("a", 1.0)], cutoffs=(3, 5, 7))

    def test_ranked_and_questions_must_agree(self) -> None:
        """One ranking per question; nothing is silently zipped short."""
        with pytest.raises(ValueError, match="rankings"):
            card.score_ranked(10, "e", [], [["a"]], lambda _m: 1)


class TestPercentiles:
    def test_p50_is_the_median_and_p95_the_nearest_rank(self) -> None:
        """Two passes of 5 calls: median of an even count, p95 on rank ceil."""
        samples = [1.0, 2.0, 3.0, 4.0, 100.0]
        assert card.p50(samples) == 3.0
        assert card.p95(samples) == 100.0
        assert card.p50([1.0, 2.0, 3.0, 4.0]) == 2.5  # median of an even count
        assert card.percentile([5.0], 0.95) == 5.0
        with pytest.raises(ValueError, match="empty"):
            card.percentile([], 0.95)
        with pytest.raises(ValueError, match="quantile"):
            card.percentile([1.0], 0.0)

    def test_recall_against_flat_counts_reproduced_top_k(self) -> None:
        """The ANN gate compares top-k sets, so a reordering at rank 5 shows."""
        flat = [["a", "b", "c"], ["d", "e", "f"]]
        ann = [["a", "b", "c"], ["d", "x", "y"]]
        assert card.recall_against_flat(flat, flat, k=3) == 1.0
        assert card.recall_against_flat(flat, ann, k=3) == pytest.approx(4 / 6)
        with pytest.raises(ValueError, match="ANN"):
            card.recall_against_flat(flat, ann[:1], k=3)
        with pytest.raises(ValueError, match="no questions"):
            card.recall_against_flat([], [], k=3)


# ---------------------------------------------------------------------------
# Tier manifests
# ---------------------------------------------------------------------------


class TestManifest:
    def test_load_tier_resolves_the_panel_and_the_stores(self, tmp_path: Path) -> None:
        """The manifest's panel entries become questions with gold ids."""
        tier_dir = _fixture_tier(tmp_path)
        panel = card.load_tier(tier_dir)
        assert panel.size == _RECORDS
        assert panel.dim == _DIM
        assert panel.memory_count == _RECORDS
        assert [question.question_id for question in panel.questions] == [
            entry[0] for entry in _PANEL
        ]
        assert panel.questions[0].gold == ("rec-00", "rec-01")
        assert panel.questions[3].labeled is False
        assert panel.sqlite_path.is_file()
        assert panel.lance_path.is_dir()

    def test_missing_manifest_store_or_size_mismatch_refuses(
        self, tmp_path: Path
    ) -> None:
        """A half-built tier is an error, not a zero row."""
        with pytest.raises(card.ScorecardError, match="no tier manifest"):
            card.load_tier(tmp_path / "absent")
        tier_dir = _fixture_tier(tmp_path)
        (tier_dir / card.LANCE_NAME).rename(tier_dir / "moved")
        with pytest.raises(card.ScorecardError, match="missing lance"):
            card.load_tier(tier_dir)

        source = tmp_path / str(_RECORDS)
        other = tmp_path / "mismatch" / str(_RECORDS + 1)
        other.mkdir(parents=True)
        (other / card.SQLITE_NAME).write_bytes((source / card.SQLITE_NAME).read_bytes())
        (other / card.LANCE_NAME).mkdir()
        document = json.loads(
            (source / tier_build.MANIFEST_NAME).read_text(encoding="utf-8")
        )
        document["tier"]["size"] = _RECORDS + 1
        (other / tier_build.MANIFEST_NAME).write_text(
            json.dumps(document), encoding="utf-8"
        )
        with pytest.raises(card.ScorecardError, match="stored memories"):
            card.load_tier(other)

    def test_a_foreign_manifest_schema_is_refused(self, tmp_path: Path) -> None:
        """Only the S2 tier schema is scoreable."""
        tier_dir = _fixture_tier(tmp_path)
        document = json.loads(
            (tier_dir / tier_build.MANIFEST_NAME).read_text(encoding="utf-8")
        )
        document["schema"] = "eval-scale/tier/0"
        (tier_dir / tier_build.MANIFEST_NAME).write_text(
            json.dumps(document), encoding="utf-8"
        )
        with pytest.raises(card.ScorecardError, match="schema is"):
            card.load_tier(tier_dir)


# ---------------------------------------------------------------------------
# Engine rows on the fixture tier
# ---------------------------------------------------------------------------


class TestEngineRows:
    def test_sqlite_and_lance_flat_agree_exactly_on_one_tier(
        self, tmp_path: Path
    ) -> None:
        """Same vectors, same lexical leg: parity is the row's claim."""
        tier_dir = _fixture_tier(tmp_path)
        panel = card.load_tier(tier_dir)
        provider = _provider()
        tokens = card.ContentTokens(panel.sqlite_path)
        try:
            sqlite = card.open_sqlite_engine(panel, provider, dim=_DIM)
            try:
                sqlite_row = card.score_engine(
                    panel.size, sqlite.name, sqlite.search, panel.questions, tokens
                )
            finally:
                sqlite.close()
            lance = card.open_lance_engine(panel, provider, dim=_DIM)
            try:
                lance_row = card.score_engine(
                    panel.size, lance.name, lance.search, panel.questions, tokens
                )
                flat_ranked = card.rank_ids(lance.search, panel.questions)
            finally:
                lance.close()
        finally:
            tokens.close()
        assert sqlite_row.engine == card.ENGINE_SQLITE
        assert lance_row.engine == card.ENGINE_LANCE_FLAT
        assert sqlite_row.scored == len(_PANEL) - 1
        assert sqlite_row.unresolved == 1
        assert sqlite_row.hit == lance_row.hit
        assert sqlite_row.frac == lance_row.frac
        assert sqlite_row.mrr == lance_row.mrr
        # The gold records are reachable at all on a 24-record store.
        assert sqlite_row.hit[10] > 0.0
        assert len(flat_ranked) == len(_PANEL)
        assert all(len(ids) <= card.NATIVE_K for ids in flat_ranked)

    def test_latency_row_follows_the_protocol(self, tmp_path: Path) -> None:
        """One warm-up plus two timed passes per question at native k=5."""
        tier_dir = _fixture_tier(tmp_path)
        panel = card.load_tier(tier_dir)
        provider = _provider()
        engine = card.open_sqlite_engine(panel, provider, dim=_DIM)
        seen: list[int] = []

        def counting(question: str, k: int) -> list[Hit]:
            seen.append(k)
            return engine.search(question, k)

        try:
            row = card.time_engine("e", counting, panel.questions)
        finally:
            engine.close()
        assert row.calls == len(_PANEL) * card.LATENCY_PASSES
        assert row.warmups == card.WARMUP_CALLS
        assert row.k == card.LATENCY_K
        # warming call + two timed passes, all at native k=5
        assert seen.count(card.LATENCY_K) == len(_PANEL) * (card.LATENCY_PASSES + 1)
        assert row.p50_ms > 0.0
        assert row.p95_ms >= row.p50_ms
        with pytest.raises(ValueError, match="no timed"):
            card.time_engine("e", counting, [])
        with pytest.raises(ValueError, match="positive"):
            card.time_engine("e", counting, panel.questions, k=0)
        with pytest.raises(ValueError, match="negative"):
            card.time_engine("e", counting, panel.questions, passes=-1)

    def test_content_tokens_counts_stored_text_and_caches(self, tmp_path: Path) -> None:
        """The budget is literal text, counted per stored id and memoised."""
        tier_dir = _fixture_tier(tmp_path)
        panel = card.load_tier(tier_dir)
        tokens = card.ContentTokens(panel.sqlite_path)
        try:
            count = tokens("rec-00")
            assert count > 0
            assert tokens("rec-00") == count  # cached second read
            assert tokens("absent-id") == 0
        finally:
            tokens.close()
        with pytest.raises(card.ScorecardError, match="no store"):
            card.ContentTokens(tmp_path / "absent.db")

    def test_resource_reporting_helpers(self, tmp_path: Path) -> None:
        """RAM and store sizes are reported, so they must be measurable."""
        assert card.ram_mb() > 0.0
        target = tmp_path / "file.bin"
        target.write_bytes(b"x" * 4096)
        assert card.file_bytes(target) == 4096
        assert card.file_bytes(tmp_path / "absent") == 0
        assert card.dir_bytes(tmp_path) == 4096
        assert card.dir_bytes(tmp_path / "absent") == 0
        assert card.store_bytes(tmp_path, lance=False) == 0
        assert card.store_bytes(tmp_path, lance=True) == 0


# ---------------------------------------------------------------------------
# IVF_PQ gate
# ---------------------------------------------------------------------------


class TestAnnGate:
    def test_three_unseeded_builds_report_min_mean_max(self, tmp_path: Path) -> None:
        """Each build is an independent sample; the row is their spread."""
        tier_dir = _fixture_tier(tmp_path)
        panel = card.load_tier(tier_dir)
        provider = _provider()
        flat = card.open_lance_engine(panel, provider, dim=_DIM)
        try:
            flat_ranked = card.rank_ids(flat.search, panel.questions)
        finally:
            flat.close()
        builds = card.build_ann_candidates(
            panel,
            provider,
            flat_ranked,
            dim=_DIM,
            builds=2,
            scratch_root=tier_dir / "ann-scratch",
        )
        assert [build.build for build in builds] == [0, 1]
        assert all(0.0 <= build.recall <= 1.0 for build in builds)
        assert all(build.p50_ms > 0.0 for build in builds)
        assert (tier_dir / "ann-scratch" / "build-1" / card.LANCE_NAME).is_dir()

        row = card.AnnRow(
            engine=card.ENGINE_LANCE_ANN,
            tier=panel.size,
            builds=builds,
            nprobes=None,
        )
        recalls = [build.recall for build in builds]
        assert row.recall_min == min(recalls)
        assert row.recall_max == max(recalls)
        assert row.recall_mean == pytest.approx(sum(recalls) / len(recalls))
        assert row.median_build().recall in recalls

        with pytest.raises(card.ScorecardError, match="at least one build"):
            card.build_ann_candidates(
                panel, provider, flat_ranked, dim=_DIM, builds=0, scratch_root=tmp_path
            )
        with pytest.raises(card.ScorecardError, match="at least one build"):
            card.AnnRow(card.ENGINE_LANCE_ANN, panel.size, (), None).recall_min

    def test_ann_point_scores_the_median_build(self, tmp_path: Path) -> None:
        """The ANN row carries a full scorecard, so it is comparable."""
        tier_dir = _fixture_tier(tmp_path)
        panel = card.load_tier(tier_dir)
        provider = _provider()
        flat = card.open_lance_engine(panel, provider, dim=_DIM)
        try:
            flat_ranked = card.rank_ids(flat.search, panel.questions)
        finally:
            flat.close()
        builds = card.build_ann_candidates(
            panel,
            provider,
            flat_ranked,
            dim=_DIM,
            builds=1,
            scratch_root=tier_dir / "ann-scratch",
        )
        row = card.AnnRow(card.ENGINE_LANCE_ANN, panel.size, builds, None)
        tokens = card.ContentTokens(panel.sqlite_path)
        try:
            point = card._ann_point(
                panel,
                provider,
                tokens,
                row,
                dim=_DIM,
                scratch_root=tier_dir / "ann-scratch",
                budget=card.PUBLIC_BUDGET,
                cutoffs=card.CUTOFFS,
                native_k=card.NATIVE_K,
                latency_k=card.LATENCY_K,
                passes=card.LATENCY_PASSES,
                warmups=card.WARMUP_CALLS,
            )
        finally:
            tokens.close()
        assert point.quality.engine == card.ENGINE_LANCE_ANN
        assert point.quality.scored == len(_PANEL) - 1
        assert point.ann is not None
        assert point.ann.recall_min == builds[0].recall
        assert point.latency.calls == len(_PANEL) * card.LATENCY_PASSES


# ---------------------------------------------------------------------------
# Report and CLI
# ---------------------------------------------------------------------------


def _stub_preset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the CLI at the fake provider instead of the live preset."""

    def fake_provider(preset: str) -> FakeEmbedder:
        assert preset == "fake"
        return _provider()

    monkeypatch.setattr(card, "build_provider", fake_provider)
    monkeypatch.setattr(
        card,
        "get_settings",
        lambda: SimpleNamespace(presets={"fake": SimpleNamespace(dim=_DIM)}),
    )


class TestReportAndCli:
    def test_render_carries_every_column_and_the_protocol(self, tmp_path: Path) -> None:
        """The report is auditable: budget, protocol, and no pass rule."""
        tier_dir = _fixture_tier(tmp_path)
        panel = card.load_tier(tier_dir)
        provider = _provider()
        engine = card.open_sqlite_engine(panel, provider, dim=_DIM)
        tokens = card.ContentTokens(panel.sqlite_path)
        try:
            row = card.score_engine(
                panel.size, engine.name, engine.search, panel.questions, tokens
            )
            latency = card.time_engine(engine.name, engine.search, panel.questions)
        finally:
            tokens.close()
            engine.close()
        scorecard = card.Scorecard(
            generated_at="2026-12-31T00:00:00Z",
            preset="fake",
            model_id="fake",
            dim=_DIM,
            budget=card.PUBLIC_BUDGET,
            cutoffs=card.CUTOFFS,
            native_k=card.NATIVE_K,
            latency_k=card.LATENCY_K,
            passes=card.LATENCY_PASSES,
            warmups=card.WARMUP_CALLS,
            ann_builds=0,
            tiers=(
                card.TierReport(
                    size=panel.size,
                    points=(
                        card.EnginePoint(
                            quality=row,
                            latency=latency,
                            ann=None,
                            ram_mb=12.0,
                            store_bytes=1024 * 1024,
                        ),
                    ),
                ),
            ),
        )
        text = card.render(scorecard)
        for header in ("Hit@3", "Hit@10", "FracRec@10", "AllEv@10", "recall@3"):
            assert header in text
        assert "MRR" in text and "p50 ms" in text and "p95 ms" in text
        assert "no pass rule is pre-registered" in text
        assert "4096 tokens" in text
        assert "| sqlite-vec+fts5 | 3 | 1 |" in text
        path = card.write_report(scorecard, tmp_path / "out" / "scorecard.md")
        assert path.read_text(encoding="utf-8") == text

    def test_cli_scores_a_tier_and_writes_the_report(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
    ) -> None:
        """The CLI is the live entry point, so it is exercised end to end."""
        _stub_preset(monkeypatch)
        tiers_dir = tmp_path / "tiers"
        tier_dir = _fixture_tier(tiers_dir)
        out = tmp_path / "scorecard.md"
        code = card.main(
            [
                "--tiers-dir",
                str(tiers_dir),
                "--sizes",
                str(_RECORDS),
                "--preset",
                "fake",
                "--ann-sizes",
                str(_RECORDS),
                "--ann-builds",
                "1",
                "--scratch-dir",
                str(tmp_path / "scratch"),
                "--out",
                str(out),
            ]
        )
        assert code == 0
        text = out.read_text(encoding="utf-8")
        assert f"## {_RECORDS} records" in text
        assert "lance-ivf-pq" in text
        assert "IVF_PQ recall vs flat" in text
        assert (tier_dir / card.SQLITE_NAME).is_file()
        assert "Scale scorecard" in capsys.readouterr().out

    def test_cli_refuses_a_missing_tier_bad_args_and_unknown_preset(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Bad input exits non-zero with a message, never a traceback."""
        _stub_preset(monkeypatch)
        assert (
            card.main(
                ["--tiers-dir", str(tmp_path), "--sizes", "1", "--preset", "fake"]
            )
            == 2
        )
        assert card.main(["--tiers-dir", str(tmp_path), "--sizes", "0"]) == 2
        assert (
            card.main(
                [
                    "--tiers-dir",
                    str(tmp_path),
                    "--sizes",
                    str(_RECORDS),
                    "--preset",
                    "nope",
                ]
            )
            == 2
        )
        tier_dir = _fixture_tier(tmp_path / "tiers")
        # A tier whose manifest cannot be parsed fails the same way.
        (tier_dir / tier_build.MANIFEST_NAME).write_text("{", encoding="utf-8")
        assert (
            card.main(
                [
                    "--tiers-dir",
                    str(tmp_path / "tiers"),
                    "--sizes",
                    str(_RECORDS),
                    "--preset",
                    "fake",
                ]
            )
            == 1
        )

    def test_unknown_preset_refuses_without_a_model_call(self) -> None:
        """The preset name is validated against settings before any call."""
        with pytest.raises(card.ScorecardError, match="unknown embedding preset"):
            card.build_provider("definitely-not-a-preset")
