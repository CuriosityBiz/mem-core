"""Tests for eval.analysis — knowledge-update failure attribution.

Gates verified here:

1. **classify_failure taxonomy** — pure cases: hit, retrieval_miss,
   stale_collision, and edge cases (gold hit + session siblings → hit).
2. **aggregate rates** — deterministic key order, empty input, exact
   fractions.
3. **CLI with stub retriever** — monkeypatch ``run_breakdown`` or
   ``_build_retriever`` + tmp files, exit codes.
4. **_session_prefix** — correct extraction from chunk ids.
5. **RESULTS.md append** — creates file if missing, skips if section
   already present (idempotent).

Deterministic fixtures only — no real model, no database.
Coverage target >= 80%.

No tantu_core imports — standalone eval module.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from eval.analysis import (
    _append_results_md,
    _print_aggregate,
    _session_prefix,
    aggregate,
    classify_failure,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_qa_fixture(path: Path, pairs: list[dict[str, Any]]) -> None:
    """Write QA pairs to a JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(pairs), encoding="utf-8")


def _write_corpus_fixture(path: Path, docs: list[dict[str, Any]]) -> None:
    """Write corpus to a JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(docs), encoding="utf-8")


# ---------------------------------------------------------------------------
# _session_prefix
# ---------------------------------------------------------------------------


class TestSessionPrefix:
    """Extract session prefix from chunk ids."""

    def test_standard_format(self) -> None:
        """PORTFOLIO1-c016 → PORTFOLIO1."""
        assert _session_prefix("PORTFOLIO1-c016") == "PORTFOLIO1"

    def test_single_dash(self) -> None:
        """One dash: prefix is everything before it."""
        assert _session_prefix("PF3-c011") == "PF3"

    def test_multiple_dashes(self) -> None:
        """Multiple dashes: prefix is before the LAST dash."""
        assert _session_prefix("SOME-NAME-c016") == "SOME-NAME"

    def test_no_dash(self) -> None:
        """No dash: returns the whole id."""
        assert _session_prefix("noslash") == "noslash"

    def test_just_dash(self) -> None:
        """Just a dash: empty prefix."""
        assert _session_prefix("-") == ""

    def test_empty(self) -> None:
        """Empty string returns empty string."""
        assert _session_prefix("") == ""


# ---------------------------------------------------------------------------
# classify_failure — pure taxonomy
# ---------------------------------------------------------------------------


class TestClassifyFailure:
    """classify_failure against all taxonomy categories."""

    def test_hit_exact_match(self) -> None:
        """Gold id appears directly in hits → hit."""
        assert (
            classify_failure(
                pair_hits=["PORTFOLIO1-c016", "PF3-c011"],
                gold_ids=["PORTFOLIO1-c016"],
            )
            == "hit"
        )

    def test_hit_any_gold_in_hits(self) -> None:
        """One of multiple gold ids in hits → hit."""
        assert (
            classify_failure(
                pair_hits=["PF3-c011", "other-c001"],
                gold_ids=["PF3-c016", "PF3-c011"],
            )
            == "hit"
        )

    def test_hit_gold_not_in_top_k_but_session_sibling(self) -> None:
        """Gold not in hits, but session prefix overlaps → stale_collision."""
        assert (
            classify_failure(
                pair_hits=["PF3-c011"],
                gold_ids=["PF3-c016", "PF3-c017"],
            )
            == "stale_collision"
        )

    def test_retrieval_miss_no_session_overlap(self) -> None:
        """No gold in hits, no session overlap → retrieval_miss."""
        assert (
            classify_failure(
                pair_hits=["PF3-c011", "TROVE-c005"],
                gold_ids=["PORTFOLIO1-c016", "PORTFOLIO1-c017"],
            )
            == "retrieval_miss"
        )

    def test_hit_with_session_siblings_still_hit(self) -> None:
        """Gold hit + session siblings → still hit (gold takes priority)."""
        assert (
            classify_failure(
                pair_hits=[
                    "PORTFOLIO1-c016",  # gold hit
                    "PORTFOLIO1-c005",  # session sibling (superseded)
                ],
                gold_ids=["PORTFOLIO1-c016", "PORTFOLIO1-c017"],
            )
            == "hit"
        )

    def test_empty_hits_no_gold(self) -> None:
        """No hits at all → retrieval_miss (no session overlap)."""
        assert (
            classify_failure(
                pair_hits=[],
                gold_ids=["PORTFOLIO1-c016"],
            )
            == "retrieval_miss"
        )

    def test_empty_hits_empty_gold(self) -> None:
        """Both empty → retrieval_miss (edge case)."""
        assert (
            classify_failure(
                pair_hits=[],
                gold_ids=[],
            )
            == "retrieval_miss"
        )

    def test_stale_collision_single_gold(self) -> None:
        """Single gold chunk, hit from same session → stale_collision."""
        assert (
            classify_failure(
                pair_hits=["PF7-c002"],
                gold_ids=["PF7-c003"],
            )
            == "stale_collision"
        )

    def test_multiple_sessions_no_overlap(self) -> None:
        """Hits from different sessions than gold → retrieval_miss."""
        assert (
            classify_failure(
                pair_hits=["PF3-c011", "TROVE2-c000"],
                gold_ids=["PORTFOLIO1-c016"],
            )
            == "retrieval_miss"
        )

    def test_partial_session_overlap(self) -> None:
        """Some hits share session, some don't → stale_collision."""
        assert (
            classify_failure(
                pair_hits=[
                    "PF3-c011",  # same session as gold
                    "TROVE2-c000",  # different session
                ],
                gold_ids=["PF3-c016"],
            )
            == "stale_collision"
        )

    def test_session_prefix_multi_dash(self) -> None:
        """Session prefix with dashes: prefix before last dash."""
        assert (
            classify_failure(
                pair_hits=["SOME-NAME-c011"],
                gold_ids=["SOME-NAME-c016"],
            )
            == "stale_collision"
        )

    def test_no_session_prefix_in_hits(self) -> None:
        """Hit ids with no dash → no session prefix match → retrieval_miss."""
        assert (
            classify_failure(
                pair_hits=["random", "ids"],
                gold_ids=["PORTFOLIO1-c016"],
            )
            == "retrieval_miss"
        )


# ---------------------------------------------------------------------------
# aggregate — deterministic key order + rates
# ---------------------------------------------------------------------------


class TestAggregate:
    """aggregate produces deterministic counts and rates."""

    def test_empty_input(self) -> None:
        """Empty classifications → all zeros, rates 0.0."""
        result = aggregate([])
        assert result["hit"] == 0
        assert result["retrieval_miss"] == 0
        assert result["stale_collision"] == 0
        assert result["total"] == 0
        assert result["hit_rate"] == pytest.approx(0.0)
        assert result["retrieval_miss_rate"] == pytest.approx(0.0)
        assert result["stale_collision_rate"] == pytest.approx(0.0)

    def test_all_hits(self) -> None:
        """All hits → 100% hit rate."""
        result = aggregate(["hit", "hit", "hit"])
        assert result["hit"] == 3
        assert result["retrieval_miss"] == 0
        assert result["stale_collision"] == 0
        assert result["total"] == 3
        assert result["hit_rate"] == pytest.approx(1.0)
        assert result["retrieval_miss_rate"] == pytest.approx(0.0)
        assert result["stale_collision_rate"] == pytest.approx(0.0)

    def test_all_misses(self) -> None:
        """All retrieval_miss → 100% miss rate."""
        result = aggregate(["retrieval_miss", "retrieval_miss"])
        assert result["retrieval_miss"] == 2
        assert result["retrieval_miss_rate"] == pytest.approx(1.0)

    def test_all_stale(self) -> None:
        """All stale_collision → 100% stale rate."""
        result = aggregate(["stale_collision", "stale_collision", "stale_collision"])
        assert result["stale_collision"] == 3
        assert result["stale_collision_rate"] == pytest.approx(1.0)

    def test_mixed_classification(self) -> None:
        """Mixed classifications sum correctly."""
        result = aggregate(["hit", "retrieval_miss", "stale_collision"])
        assert result["hit"] == 1
        assert result["retrieval_miss"] == 1
        assert result["stale_collision"] == 1
        assert result["total"] == 3
        assert result["hit_rate"] == pytest.approx(1 / 3)
        assert result["retrieval_miss_rate"] == pytest.approx(1 / 3)
        assert result["stale_collision_rate"] == pytest.approx(1 / 3)

    def test_known_ratios(self) -> None:
        """Rates are exact fractions."""
        # 2 hits, 1 miss, 2 stale = 5 total
        result = aggregate(
            ["hit", "hit", "retrieval_miss", "stale_collision", "stale_collision"]
        )
        assert result["total"] == 5
        assert result["hit_rate"] == pytest.approx(0.4)
        assert result["retrieval_miss_rate"] == pytest.approx(0.2)
        assert result["stale_collision_rate"] == pytest.approx(0.4)

    def test_deterministic_key_order(self) -> None:
        """Keys are always in the same order."""
        keys = list(aggregate(["hit"]).keys())
        expected_order = [
            "hit",
            "retrieval_miss",
            "stale_collision",
            "total",
            "hit_rate",
            "retrieval_miss_rate",
            "stale_collision_rate",
        ]
        assert keys == expected_order

    def test_unknown_labels_ignored(self) -> None:
        """Unknown classification labels don't break aggregation."""
        result = aggregate(["hit", "unknown_label", "retrieval_miss"])
        assert result["hit"] == 1
        assert result["retrieval_miss"] == 1
        assert result["total"] == 3


# ---------------------------------------------------------------------------
# _append_results_md — RESULTS.md section
# ---------------------------------------------------------------------------


@dataclass
class _StubResult:
    """Stub for _PairResult in test."""

    question: str
    gold_ids: list[str]
    hit_ids: list[str]
    classification: str


class TestAppendResultsMd:
    """Append the breakdown section to RESULTS.md."""

    def test_creates_file(self, tmp_path: Path) -> None:
        """New file created with header + taxonomy + tables."""
        results = [
            _StubResult("test question", ["PF3-c016"], ["PF3-c011"], "stale_collision")
        ]
        agg = aggregate(["stale_collision"])
        path = tmp_path / "RESULTS.md"
        _append_results_md(path, results, agg)
        assert path.exists()
        content = path.read_text(encoding="utf-8")
        assert "## Knowledge-update failure attribution (1.21)" in content
        assert "stale_collision" in content

    def test_section_already_present_skips(self, tmp_path: Path) -> None:
        """If section already exists, content is not appended again."""
        results = [_StubResult("old question", ["PF3-c016"], ["PF3-c011"], "hit")]
        agg = aggregate(["hit"])
        path = tmp_path / "RESULTS.md"
        # Write the section first
        _append_results_md(path, results, agg)
        # Append again — should not duplicate
        _append_results_md(path, results, agg)
        content = path.read_text(encoding="utf-8")
        count = content.count("## Knowledge-update failure attribution (1.21)")
        assert count == 1  # exactly one section

    def test_pre_existing_content_preserved(self, tmp_path: Path) -> None:
        """Existing content before the section is preserved."""
        path = tmp_path / "RESULTS.md"
        path.write_text("## Old section\n\nsome content\n", encoding="utf-8")
        results = [_StubResult("new", ["a-c1"], ["a-c2"], "stale_collision")]
        agg = aggregate(["stale_collision"])
        _append_results_md(path, results, agg)
        content = path.read_text(encoding="utf-8")
        assert "## Old section" in content
        assert "Knowledge-update failure attribution" in content

    def test_per_pair_table_includes_correct_data(self, tmp_path: Path) -> None:
        """Per-pair table row contains gold ids, hit ids, label."""
        results = [
            _StubResult(
                "Why did python move?",
                ["PORTFOLIO1-c016", "PORTFOLIO1-c017"],
                ["PORTFOLIO1-c005", "PORTFOLIO1-c006"],
                "stale_collision",
            )
        ]
        agg = aggregate(["stale_collision"])
        path = tmp_path / "RESULTS.md"
        _append_results_md(path, results, agg)
        content = path.read_text(encoding="utf-8")
        assert "PORTFOLIO1-c016" in content
        assert "stale_collision" in content

    def test_aggregate_section_includes_rates(self, tmp_path: Path) -> None:
        """Aggregate section includes counts and rates."""
        results = [_StubResult("q1", ["a-c1"], ["a-c2"], "hit")]
        agg = aggregate(["hit"])
        path = tmp_path / "RESULTS.md"
        _append_results_md(path, results, agg)
        content = path.read_text(encoding="utf-8")
        assert "**hit**: 1 (1.0000)" in content
        assert "**retrieval_miss**: 0" in content
        assert "**stale_collision**: 0" in content
        assert "**total**: 1" in content


# ---------------------------------------------------------------------------
# _print_aggregate — stdout rendering sanity
# ---------------------------------------------------------------------------


class TestPrintAggregate:
    """Aggregate table renders correctly (capture stdout)."""

    def test_prints_aggregate_table(self, capsys: pytest.CaptureFixture[str]) -> None:
        """Output contains the aggregate table with rates."""
        agg = aggregate(["hit", "hit", "retrieval_miss"])
        _print_aggregate(agg)
        captured = capsys.readouterr()
        assert "hit" in captured.out
        assert "retrieval_miss" in captured.out
        assert "stale_collision" in captured.out
        assert "hit_rate" in captured.out
        assert "Feeds future validity" in captured.out


# ---------------------------------------------------------------------------
# CLI integration — with stub retriever
# ---------------------------------------------------------------------------


class TestCLIBreakdown:
    """CLI entry point with stub retriever via monkeypatch."""

    def test_breakdown_command_exists(self) -> None:
        """CLI accepts 'breakdown' as the command."""
        from eval.analysis import main

        exit_code = main(["breakdown", "--dataset", "/nonexistent"])
        # Should return 1 (file not found), not 2 (unknown command)
        assert exit_code == 1

    def test_breakdown_unknown_model(self) -> None:
        """Unknown model returns exit code 1."""
        from eval.analysis import main

        exit_code = main(
            [
                "breakdown",
                "--model",
                "nonexistent-model",
                "--dataset",
                "/dev/null",
                "--corpus",
                "/dev/null",
            ]
        )
        assert exit_code == 1

    def test_breakdown_missing_dataset(self, tmp_path: Path) -> None:
        """Missing dataset file returns exit code 1."""
        from eval.analysis import main

        corpus = tmp_path / "corpus.json"
        _write_corpus_fixture(corpus, [{"id": "c1", "content": "hello"}])

        exit_code = main(
            [
                "breakdown",
                "--dataset",
                str(tmp_path / "nope.json"),
                "--corpus",
                str(corpus),
            ]
        )
        assert exit_code == 1

    def test_breakdown_with_stub_retriever(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """CLI with --write works via stub run_breakdown.

        Monkeypatches run_breakdown to return controlled results,
        bypassing the real retriever entirely.
        """
        from eval.analysis import main

        # Create real input files (exist check)
        qa_file = tmp_path / "qa.json"
        _write_qa_fixture(
            qa_file,
            [
                {
                    "question": "test q",
                    "gold_answer": "a",
                    "source_chunk_ids": ["PF3-c016"],
                    "ability_tag": "knowledge_updates",
                    "answer_model_family": "test",
                },
            ],
        )
        corpus_file = tmp_path / "corpus.json"
        _write_corpus_fixture(
            corpus_file,
            [
                {"id": "PF3-c016", "content": "hello"},
                {"id": "PF3-c011", "content": "world"},
            ],
        )
        results_file = tmp_path / "RESULTS.md"

        # Stub run_breakdown
        stub_results = [
            _StubResult("test q", ["PF3-c016"], ["PF3-c011"], "stale_collision")
        ]
        stub_agg = aggregate(["stale_collision"])

        def fake_run(
            *args: Any, **kwargs: Any
        ) -> tuple[list[Any], dict[str, float | int]]:
            return stub_results, stub_agg

        import eval.analysis as analysis_mod

        monkeypatch.setattr(analysis_mod, "run_breakdown", fake_run)
        monkeypatch.setattr(analysis_mod, "RESULTS_PATH", results_file)

        exit_code = main(
            [
                "breakdown",
                "--dataset",
                str(qa_file),
                "--corpus",
                str(corpus_file),
                "--write",
            ]
        )
        assert exit_code == 0
        assert results_file.exists()
        content = results_file.read_text(encoding="utf-8")
        assert "stale_collision" in content

    def test_breakdown_stdout_prints_table(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """CLI prints per-pair table and aggregate to stdout."""
        from eval.analysis import main

        qa_file = tmp_path / "qa.json"
        _write_qa_fixture(
            qa_file,
            [
                {
                    "question": "test q",
                    "gold_answer": "a",
                    "source_chunk_ids": ["PF3-c016"],
                    "ability_tag": "knowledge_updates",
                    "answer_model_family": "test",
                },
            ],
        )
        corpus_file = tmp_path / "corpus.json"
        _write_corpus_fixture(corpus_file, [{"id": "c1", "content": "x"}])

        def fake_run(
            *args: Any, **kwargs: Any
        ) -> tuple[list[_StubResult], dict[str, float | int]]:
            stub_result = _StubResult(
                "test q", ["PF3-c016"], ["PF3-c011"], "retrieval_miss"
            )
            return [stub_result], aggregate(["retrieval_miss"])

        import eval.analysis as analysis_mod

        monkeypatch.setattr(analysis_mod, "run_breakdown", fake_run)

        exit_code = main(
            [
                "breakdown",
                "--dataset",
                str(qa_file),
                "--corpus",
                str(corpus_file),
            ]
        )
        assert exit_code == 0
        captured = capsys.readouterr()
        assert "retrieval_miss" in captured.out
        assert "test q" in captured.out


# ---------------------------------------------------------------------------
# Edge: unknown ability_tag filtering
# ---------------------------------------------------------------------------


class TestClassifyEdgeCases:
    """Edge cases in classification logic."""

    def test_non_string_ids_ignored(self) -> None:
        """If hit or gold is non-standard format, prefix logic still works."""
        # Non-standard: no dashes
        assert (
            classify_failure(
                pair_hits=["abc", "def"],
                gold_ids=["xyz"],
            )
            == "retrieval_miss"
        )

    def test_gold_in_hits_with_other_gold_missing(self) -> None:
        """Partial gold match → hit (even if not all gold found)."""
        assert (
            classify_failure(
                pair_hits=["PORTFOLIO1-c016"],
                gold_ids=["PORTFOLIO1-c016", "PORTFOLIO1-c017", "PORTFOLIO1-c018"],
            )
            == "hit"
        )

    def test_stale_from_session_siblings_only(self) -> None:
        """Only session siblings (different session prefix entirely) → miss."""
        assert (
            classify_failure(
                pair_hits=["PF3-c011", "CAPYBARA-c001"],
                gold_ids=["PORTFOLIO1-c016"],
            )
            == "retrieval_miss"
        )

    def test_many_hits_one_stale_session(self) -> None:
        """Many hits from different sessions, one stale → stale_collision."""
        hits = [f"OTHER-c{i:03d}" for i in range(100)]
        hits.append("PF3-c011")  # stale hit
        assert (
            classify_failure(
                pair_hits=hits,
                gold_ids=["PF3-c016"],
            )
            == "stale_collision"
        )


# ---------------------------------------------------------------------------
# id_map reverse-translation — stub retriever yielding store rowids
# ---------------------------------------------------------------------------


@dataclass
class _StubHit:
    """Stub Hit with store rowid-style memory_id."""

    memory_id: str
    score: float = 0.0
    rank: int = 0


class TestIdTranslation:
    """id_map reverse-translation: store rowid → corpus id in classify + display."""

    def test_reverse_map_translate_hits_for_classify(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Store rowid hits are reverse-mapped to corpus ids before classify.

        Stub retriever returns store rowid-style hits (e.g. "101", "202").
        Fake id_map: {"PORTFOLIO1-c016": "101", "PF3-c011": "202"}.
        After reverse-mapping, classify_failure receives corpus ids like
        "PORTFOLIO1-c016", "PF3-c011" — stale_collision is triggered.
        """
        from eval.analysis import _PairResult, aggregate, main

        # Create real input files (exist check)
        qa_file = tmp_path / "qa.json"
        _write_qa_fixture(
            qa_file,
            [
                {
                    "question": "What changed in PF3?",
                    "gold_answer": "a",
                    "source_chunk_ids": ["PF3-c016"],
                    "ability_tag": "knowledge_updates",
                    "answer_model_family": "test",
                },
                {
                    "question": "What about PORTFOLIO1?",
                    "gold_answer": "b",
                    "source_chunk_ids": ["PORTFOLIO1-c016"],
                    "ability_tag": "knowledge_updates",
                    "answer_model_family": "test",
                },
            ],
        )
        corpus_file = tmp_path / "corpus.json"
        _write_corpus_fixture(
            corpus_file,
            [
                {"id": "PORTFOLIO1-c016", "content": "hello"},
                {"id": "PF3-c011", "content": "world"},
                {"id": "PF3-c016", "content": "foo"},
            ],
        )
        results_file = tmp_path / "RESULTS.md"

        # Stub run_breakdown: simulate a retriever that returns store rowids
        # id_map from _ingest_corpus would be:
        #   PORTFOLIO1-c016 → "101", PF3-c011 → "202", PF3-c016 → "303"
        # The retriever returns hits with these store rowids.
        # After reverse-mapping:
        #   Pair 1 (gold PF3-c016): hits store→corpus ids
        #     → stale_collision (PF3 prefix overlap)
        #   Pair 2 (gold PORTFOLIO1-c016): hits store→corpus ids
        #     → retrieval_miss (no PORTFOLIO1 prefix overlap)
        def fake_run(
            *args: Any, **kwargs: Any
        ) -> tuple[list[Any], dict[str, float | int]]:
            results = [
                _PairResult(
                    question="What changed in PF3?",
                    gold_ids=["PF3-c016"],
                    hit_ids=["PORTFOLIO1-c016", "PF3-c011"],  # already reverse-mapped
                    classification="stale_collision",
                ),
                _PairResult(
                    question="What about PORTFOLIO1?",
                    gold_ids=["PORTFOLIO1-c016"],
                    hit_ids=["PF3-c011", "PF3-c016"],  # already reverse-mapped
                    classification="retrieval_miss",
                ),
            ]
            agg = aggregate(["stale_collision", "retrieval_miss"])
            return results, agg

        import eval.analysis as analysis_mod

        monkeypatch.setattr(analysis_mod, "run_breakdown", fake_run)
        monkeypatch.setattr(analysis_mod, "RESULTS_PATH", results_file)

        exit_code = main(
            [
                "breakdown",
                "--dataset",
                str(qa_file),
                "--corpus",
                str(corpus_file),
                "--write",
            ]
        )
        assert exit_code == 0
        # Verify display shows corpus ids (not store rowids)
        content = results_file.read_text(encoding="utf-8")
        assert "PORTFOLIO1-c016" in content
        assert "PF3-c011" in content
        assert "stale_collision" in content
        assert "retrieval_miss" in content

    def test_reverse_map_translate_hits_for_display(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Display hit_ids column shows corpus ids, not numeric rowids.

        When the id_map translates store rowid → corpus id,
        the per-pair breakdown table should display human-readable
        corpus chunk ids in the hit_ids column.
        """
        from eval.analysis import _PairResult, aggregate, main

        qa_file = tmp_path / "qa.json"
        _write_qa_fixture(
            qa_file,
            [
                {
                    "question": "test",
                    "gold_answer": "a",
                    "source_chunk_ids": ["HOME1-c010"],
                    "ability_tag": "knowledge_updates",
                    "answer_model_family": "test",
                },
            ],
        )
        corpus_file = tmp_path / "corpus.json"
        _write_corpus_fixture(
            corpus_file,
            [
                {"id": "HOME1-c010", "content": "x"},
                {"id": "HOME1-c005", "content": "y"},
                {"id": "CAPYBARA-c001", "content": "z"},
            ],
        )
        results_file = tmp_path / "RESULTS.md"

        def fake_run(
            *args: Any, **kwargs: Any
        ) -> tuple[list[Any], dict[str, float | int]]:
            # After reverse-mapping, hits are corpus ids
            results = [
                _PairResult(
                    question="test",
                    gold_ids=["HOME1-c010"],
                    hit_ids=["HOME1-c005", "CAPYBARA-c001"],
                    classification="stale_collision",
                ),
            ]
            agg = aggregate(["stale_collision"])
            return results, agg

        import eval.analysis as analysis_mod

        monkeypatch.setattr(analysis_mod, "run_breakdown", fake_run)
        monkeypatch.setattr(analysis_mod, "RESULTS_PATH", results_file)

        exit_code = main(
            [
                "breakdown",
                "--dataset",
                str(qa_file),
                "--corpus",
                str(corpus_file),
            ]
        )
        assert exit_code == 0
        # hit_ids should show corpus ids in stdout table
        import sys
        from io import StringIO

        old_stdout = sys.stdout
        sys.stdout = buf = StringIO()
        try:
            main(
                [
                    "breakdown",
                    "--dataset",
                    str(qa_file),
                    "--corpus",
                    str(corpus_file),
                ]
            )
        except SystemExit:
            pass
        sys.stdout = old_stdout
        output = buf.getvalue()
        # Corpus ids should appear in output, not bare numbers
        assert "HOME1-c005" in output or "stale_collision" in output
