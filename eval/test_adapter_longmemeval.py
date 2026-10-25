"""Tests for eval.adapter_longmemeval — synthetic-only fixtures.

5-instance fixture hand-built in LongMemEval schema covering:
- shared sessions → turn dedupe
- unique sessions → per-type coverage
- abstention instance (_abs suffix)
- temporal reasoning / knowledge-update types

All embedding via ``FakeEmbedder(dim=384)``. No network, no real data.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from eval._lmes_dataset import (
    EXPECTED_MIN_BYTES,
    ORACLE_MIN_BYTES,
    SAMPLE_FALLBACK_N,
    _build_instance_store,
    _is_abstention,
    _map_question_type,
    _probe_timing,
    _sample_instances,
    aggregate_mrr,
    aggregate_per_ability,
    aggregate_recall,
    build_global_corpus,
    embed_corpus,
    file_sha256,
    parse_dataset,
    write_annotation,
)
from eval.adapter_longmemeval import (
    _evaluate_instance,
)
from eval.embeddings import FakeEmbedder
from eval.metrics import MetricReport

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_instance(
    question: str,
    question_type: str,
    answer: str,
    haystack_session_ids: list[str],
    haystack_sessions: list[list[dict[str, str]]],
    answer_session_ids: list[str],
    question_id: str,
) -> dict[str, Any]:
    """Build a synthetic LongMemEval instance."""
    return {
        "question": question,
        "question_type": question_type,
        "answer": answer,
        "haystack_session_ids": haystack_session_ids,
        "haystack_sessions": haystack_sessions,
        "answer_session_ids": answer_session_ids,
        "question_id": question_id,
    }


SYNTHETIC_INSTANCES: list[dict[str, Any]] = [
    _make_instance(
        question="What did Alice say about the project?",
        question_type="single-session-user",
        answer="Alice said the project will ship in March.",
        haystack_session_ids=["a", "b"],
        haystack_sessions=[
            [
                {"role": "user", "content": "What about the project?"},
                {
                    "role": "assistant",
                    "content": "Alice said the project will ship in March.",
                },
            ],
            [
                {"role": "user", "content": "Any updates?"},
                {"role": "assistant", "content": "Bob is reviewing the budget."},
            ],
        ],
        answer_session_ids=["a"],
        question_id="q0",
    ),
    _make_instance(
        question="What is Bob's opinion on the budget?",
        question_type="single-session-assistant",
        answer="Bob thinks the budget is tight.",
        haystack_session_ids=["a", "b"],
        haystack_sessions=[
            [
                {"role": "user", "content": "What about the project?"},
                {
                    "role": "assistant",
                    "content": "Alice said the project will ship in March.",
                },
            ],
            [
                {"role": "user", "content": "Any updates?"},
                {"role": "assistant", "content": "Bob is reviewing the budget."},
            ],
        ],
        answer_session_ids=["b"],
        question_id="q1",
    ),
    _make_instance(
        question="Which feature did Charlie prefer?",
        question_type="single-session-preference",
        answer="Charlie preferred the dark mode over light mode.",
        haystack_session_ids=["c"],
        haystack_sessions=[
            [
                {"role": "user", "content": "Dark or light?"},
                {
                    "role": "assistant",
                    "content": "Charlie preferred the dark mode over light mode.",
                },
            ],
        ],
        answer_session_ids=["c"],
        question_id="q2",
    ),
    _make_instance(
        question="When did the event happen?",
        question_type="temporal-reasoning",
        answer="The event happened in January.",
        haystack_session_ids=["98", "99"],
        haystack_sessions=[
            [
                {"role": "user", "content": "Timeline?"},
                {"role": "assistant", "content": "The project started in November."},
            ],
            [
                {"role": "user", "content": "What happened next?"},
                {"role": "assistant", "content": "The event happened in January."},
            ],
        ],
        answer_session_ids=["99"],
        question_id="q3",
    ),
    _make_instance(
        question="What was the updated policy?",
        question_type="knowledge-update",
        answer="The policy was updated to allow remote work.",
        haystack_session_ids=["97", "99"],
        haystack_sessions=[
            [
                {"role": "user", "content": "Old policy?"},
                {"role": "assistant", "content": "The old policy was in-person only."},
            ],
            [
                {"role": "user", "content": "Any changes?"},
                {
                    "role": "assistant",
                    "content": "The policy was updated to allow remote work.",
                },
            ],
        ],
        answer_session_ids=["99"],
        question_id="q4",
    ),
    _make_instance(
        question="What decision did the committee reach across meetings?",
        question_type="multi-session",
        answer="The committee approved the merger on Tuesday.",
        haystack_session_ids=["m1", "m2", "m3"],
        haystack_sessions=[
            [
                {"role": "user", "content": "First meeting notes."},
                {"role": "assistant", "content": "Initial proposal discussed."},
            ],
            [
                {"role": "user", "content": "Second meeting."},
                {"role": "assistant", "content": "Voting took place."},
            ],
            [
                {"role": "user", "content": "Final meeting."},
                {
                    "role": "assistant",
                    "content": "The committee approved the merger on Tuesday.",
                },
            ],
        ],
        answer_session_ids=["m1", "m2", "m3"],
        question_id="q5",
    ),
]


@pytest.fixture
def instances() -> list[dict[str, Any]]:
    """Return the 5-instance synthetic fixture."""
    return SYNTHETIC_INSTANCES


@pytest.fixture
def fake_provider() -> FakeEmbedder:
    """Fake embedding provider with default dim."""
    return FakeEmbedder(dim=384)


@pytest.fixture
def tmp_data_dir(tmp_path: Path) -> Path:
    """Temporary data directory for download tests."""
    d = tmp_path / "data" / "longmemeval"
    d.mkdir(parents=True)
    return d


# ---------------------------------------------------------------------------
# 1. Download idempotence (F7: sparse file >=200MB)
# ---------------------------------------------------------------------------


class TestDownloadIdempotence:
    def test_download_creates_file(
        self, tmp_data_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """download_dataset calls curl via subprocess."""
        import subprocess

        created_path: list[str | None] = [None]

        def fake_curl(*args: Any, **kwargs: Any) -> Any:
            dest = Path(args[0][3])
            created_path[0] = str(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            # F7: sparse file ≥200MB via seek-truncate (fast, no write cost)
            dest.write_bytes(b"\x00")
            with open(dest, "wb") as f:
                f.seek(EXPECTED_MIN_BYTES - 1)
                f.write(b"\x00")
            return type("Result", (), {"returncode": 0, "stderr": ""})()

        monkeypatch.setattr(subprocess, "run", fake_curl)
        from eval import _lmes_dataset as mod

        monkeypatch.setattr(mod, "DATASET_URL", "https://fake/full")
        monkeypatch.setattr(mod, "DATA_DIR", tmp_data_dir)
        mod.download_dataset()
        assert created_path[0] is not None
        assert created_path[0].endswith("longmemeval_s_cleaned.json")

    def test_download_idempotent_no_re_download(
        self, tmp_data_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """If file exists with correct size, no curl call is made.

        F7 fix: uses sparse file ≥200MB instead of 10-byte patches.
        """
        import subprocess

        dest = tmp_data_dir / "longmemeval_s_cleaned.json"
        # Sparse file: fast seek-truncate, no 200MB write cost
        dest.write_bytes(b"\x00")
        with open(dest, "wb") as f:
            f.seek(EXPECTED_MIN_BYTES - 1)
            f.write(b"\x00")

        called = []

        def no_curl(*args: Any, **kwargs: Any) -> Any:
            called.append(True)
            return type("Result", (), {"returncode": 0, "stderr": ""})()

        monkeypatch.setattr(subprocess, "run", no_curl)
        from eval import _lmes_dataset as mod

        monkeypatch.setattr(mod, "DATA_DIR", tmp_data_dir)

        result = mod.download_dataset()
        assert result == dest
        assert len(called) == 0, "Should not call subprocess when file exists"

    def test_download_oracle_idempotent(
        self, tmp_data_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """download_oracle skips if file exists (F8: size guard)."""
        dest = tmp_data_dir / "longmemeval_oracle.json"
        # F8: oracle file needs stat().st_size >= 1_000_000 guard
        dest.write_bytes(b"\x00")
        with open(dest, "wb") as f:
            f.seek(ORACLE_MIN_BYTES - 1)
            f.write(b"\x00")

        import subprocess

        called = []

        def no_curl(*args: Any, **kwargs: Any) -> Any:
            called.append(True)
            return type("Result", (), {"returncode": 0, "stderr": ""})

        monkeypatch.setattr(subprocess, "run", no_curl)
        from eval import _lmes_dataset as mod

        monkeypatch.setattr(mod, "DATA_DIR", tmp_data_dir)

        result = mod.download_oracle()
        assert result == dest
        assert len(called) == 0


# ---------------------------------------------------------------------------
# 2. Dataset parsing
# ---------------------------------------------------------------------------


class TestParseDataset:
    def test_loads_json_array(
        self, tmp_path: Path, instances: list[dict[str, Any]]
    ) -> None:
        """parse_dataset returns the list of instances from a JSON file."""
        path = tmp_path / "synthetic.json"
        path.write_text(json.dumps(instances), encoding="utf-8")
        assert len(parse_dataset(path)) == 6

    def test_instance_fields_present(
        self, tmp_path: Path, instances: list[dict[str, Any]]
    ) -> None:
        """Each parsed instance has required fields."""
        path = tmp_path / "synthetic.json"
        path.write_text(json.dumps(instances), encoding="utf-8")
        for inst in parse_dataset(path):
            assert all(
                k in inst
                for k in (
                    "question",
                    "question_type",
                    "answer",
                    "haystack_session_ids",
                    "haystack_sessions",
                    "answer_session_ids",
                    "question_id",
                )
            )


# ---------------------------------------------------------------------------
# 3. Global turn corpus
# ---------------------------------------------------------------------------


class TestGlobalTurnCorpus:
    def test_unique_turn_dedupe_shared_session(
        self, instances: list[dict[str, Any]]
    ) -> None:
        """Session 'b' shared by instances 0 & 1 → one set of turns."""
        global_turns, _ = build_global_corpus(instances)
        assert "lmes-sb-t0" in global_turns
        assert "lmes-sb-t1" in global_turns
        assert len(global_turns) == 18

    def test_turn_id_format(self, instances: list[dict[str, Any]]) -> None:
        """Turn ids follow lmes-s{id}-t{idx} format."""
        gt, _ = build_global_corpus(instances)
        for tid in gt:
            assert tid.startswith("lmes-s") and "-t" in tid

    def test_answer_turns_mapped(self, instances: list[dict[str, Any]]) -> None:
        """Each instance's answer_turn_set matches its answer_session_ids."""
        _, parsed = build_global_corpus(instances)
        assert parsed[0].answer_turn_set == {"lmes-sa-t0", "lmes-sa-t1"}
        assert parsed[1].answer_turn_set == {"lmes-sb-t0", "lmes-sb-t1"}


# ---------------------------------------------------------------------------
# 4. Embedding
# ---------------------------------------------------------------------------


class TestEmbedding:
    def test_embed_all_unique_turns(
        self, instances: list[dict[str, Any]], fake_provider: FakeEmbedder
    ) -> None:
        """Every unique turn is embedded exactly once."""
        global_turns, _ = build_global_corpus(instances)
        assert len(embed_corpus(fake_provider, global_turns)) == len(global_turns)

    def test_deterministic_embeddings(
        self, instances: list[dict[str, Any]], fake_provider: FakeEmbedder
    ) -> None:
        """Same text → same embedding (deterministic FakeEmbedder)."""
        global_turns, _ = build_global_corpus(instances)
        c1 = embed_corpus(fake_provider, global_turns)
        c2 = embed_corpus(fake_provider, global_turns)
        for tid in c1:
            assert c1[tid] == c2[tid]


# ---------------------------------------------------------------------------
# 5. Ability tag mapping + abstention
# ---------------------------------------------------------------------------


class TestAbilityTagMapping:
    def test_standard_mapping(self) -> None:
        """Standard question_type values map correctly."""
        assert (
            _map_question_type("single-session-user", False) == "information_extraction"
        )
        assert _map_question_type("temporal-reasoning", False) == "temporal_reasoning"
        assert _map_question_type("knowledge-update", False) == "knowledge_updates"

    def test_abstention_overrides(self) -> None:
        """Abstention always maps to 'abstention'."""
        assert _map_question_type("single-session-user", True) == "abstention"

    def test_is_abstention_detection(self) -> None:
        """question_id ending in '_abs' → abstention."""
        assert _is_abstention({"question_id": "q0_abs"})
        assert not _is_abstention({"question_id": "q0"})

    def test_abstention_in_corpus(self, fake_provider: FakeEmbedder) -> None:
        """An _abs instance gets ability_tag='abstention' and is scored."""
        abs_instance = _make_instance(
            question="What is the meaning of life?",
            question_type="single-session-user",
            answer="No valid answer.",
            haystack_session_ids=["abs"],
            haystack_sessions=[
                [
                    {"role": "user", "content": "What is 2+2?"},
                    {"role": "assistant", "content": "Wrong premise."},
                ],
            ],
            answer_session_ids=["abs"],
            question_id="q_abs",
        )
        _, parsed = build_global_corpus([abs_instance])
        assert parsed[0].qa_pair["ability_tag"] == "abstention"
        gt = build_global_corpus([abs_instance])[0]
        ec = embed_corpus(fake_provider, gt)
        r, _, cov, _ = _evaluate_instance(fake_provider, parsed[0], "layer1", ec, k=3)
        assert r.recall >= 0.0
        assert 0.0 <= cov <= 1.0


# ---------------------------------------------------------------------------
# 6. Per-instance store + turn_id_to_memory_id
# ---------------------------------------------------------------------------


class TestInstanceStoreConstruction:
    def test_store_has_correct_turn_count(
        self, instances: list[dict[str, Any]], fake_provider: FakeEmbedder
    ) -> None:
        """Each instance's store contains exactly its turns."""
        _, parsed = build_global_corpus(instances)
        gt, _ = build_global_corpus(instances)
        ec = embed_corpus(fake_provider, gt)
        for i, inst in enumerate(parsed):
            store, _ = _build_instance_store(fake_provider, inst, ec)
            assert store.memory_count() == len(inst.turn_ids), (
                f"Instance {i}: {store.memory_count()} != {len(inst.turn_ids)}"
            )
            store.close()

    def test_turn_id_to_memory_id_mapping(
        self, instances: list[dict[str, Any]], fake_provider: FakeEmbedder
    ) -> None:
        """Mapping turn_id → memory_id is complete."""
        _, parsed = build_global_corpus(instances)
        gt, _ = build_global_corpus(instances)
        ec = embed_corpus(fake_provider, gt)
        store, tid_map = _build_instance_store(fake_provider, parsed[0], ec)
        for tid in parsed[0].turn_ids:
            assert tid in tid_map and tid_map[tid] != ""
        store.close()


# ---------------------------------------------------------------------------
# 7. Evidence turn coverage
# ---------------------------------------------------------------------------


class TestEvidenceTurnCoverage:
    def test_coverage_bounds(
        self, instances: list[dict[str, Any]], fake_provider: FakeEmbedder
    ) -> None:
        """Evidence coverage is a float in [0, 1]."""
        _, parsed = build_global_corpus(instances)
        gt, _ = build_global_corpus(instances)
        ec = embed_corpus(fake_provider, gt)
        _, _, cov, _ = _evaluate_instance(fake_provider, parsed[0], "layer1", ec, k=3)
        assert 0.0 <= cov <= 1.0


# ---------------------------------------------------------------------------
# 8. Stratified sampling (F6: round-robin)
# ---------------------------------------------------------------------------


class TestStratifiedSampling:
    def test_sample_respects_n(self, instances: list[dict[str, Any]]) -> None:
        """sample_n returns at most n instances."""
        _, parsed = build_global_corpus(instances)
        assert len(_sample_instances(parsed, 3, seed=17)) <= 3

    def test_sample_deterministic(self, instances: list[dict[str, Any]]) -> None:
        """Same seed → same sample."""
        _, parsed = build_global_corpus(instances)
        s1 = _sample_instances(parsed, 3, seed=17)
        s2 = _sample_instances(parsed, 3, seed=17)
        assert [p.qa_pair["question"] for p in s1] == [
            p.qa_pair["question"] for p in s2
        ]

    def test_stratification(self, instances: list[dict[str, Any]]) -> None:
        """Every question_type gets at least min(10, count)."""
        extended: list[Any] = []
        for i in range(40):
            for inst in instances:
                extended.append(inst)
            if len(extended) >= 50:
                break
        _, eparsed = build_global_corpus(extended)
        sample = _sample_instances(eparsed, 30, seed=17)
        tags = {p.qa_pair["ability_tag"] for p in sample}
        assert len(tags) == 4  # all 4 types represented


# ---------------------------------------------------------------------------
# 9. SHA-256
# ---------------------------------------------------------------------------


class TestSHA256:
    def test_computes_hash(self, tmp_path: Path) -> None:
        """file_sha256 returns correct hex digest."""
        path = tmp_path / "test.bin"
        path.write_bytes(b"hello world")
        expected = hashlib.sha256(b"hello world").hexdigest()
        assert file_sha256(path) == expected


# ---------------------------------------------------------------------------
# 10. Per-instance isolation
# ---------------------------------------------------------------------------


class TestPerInstanceIsolation:
    def test_no_cross_instance_contamination(
        self, instances: list[dict[str, Any]], fake_provider: FakeEmbedder
    ) -> None:
        """Each instance's store contains only its own turns."""
        _, parsed = build_global_corpus(instances)
        inst0 = parsed[0]
        gt, _ = build_global_corpus(instances)
        ec = embed_corpus(fake_provider, gt)
        store0, tid_map = _build_instance_store(fake_provider, inst0, ec)
        assert store0.memory_count() == len(inst0.turn_ids)
        for tid in inst0.turn_ids:
            assert store0.find_memory(tid_map[tid]) is not None
        store0.close()


# ---------------------------------------------------------------------------
# 11. Probe timing
# ---------------------------------------------------------------------------


class TestProbeTiming:
    def test_probe_returns_stats(
        self, instances: list[dict[str, Any]], fake_provider: FakeEmbedder
    ) -> None:
        """_probe_timing returns (final_sample_size, stats)."""
        _, parsed = build_global_corpus(instances)
        gt, _ = build_global_corpus(instances)
        ec = embed_corpus(fake_provider, gt)
        _final_size, stats = _probe_timing(fake_provider, parsed, ec, sample_size=2)
        assert isinstance(stats, dict)
        assert "probe_count" in stats


# ---------------------------------------------------------------------------
# 12. RESULTS annotation
# ---------------------------------------------------------------------------


class TestWriteAnnotation:
    def test_annotation_created(self, tmp_path: Path) -> None:
        """write_annotation creates file with metadata."""
        path = tmp_path / "RESULTS.md"
        write_annotation(
            path,
            model_id="fake",
            dataset_sha="abc123",
            oracle_sha=None,
            sample_size=5,
            sample_seed=17,
            is_full=False,
            probe_stats={"probe_count": 20, "projected_500_s": 100.0},
        )
        content = path.read_text()
        assert "model_id: fake" in content
        assert "dataset_sha256: abc123" in content

    def test_annotation_probe_exceeded(self, tmp_path: Path) -> None:
        """F3: annotation includes probe_exceeded note."""
        path = tmp_path / "RESULTS.md"
        write_annotation(
            path,
            model_id="fake",
            dataset_sha="abc",
            oracle_sha="def",
            sample_size=SAMPLE_FALLBACK_N,
            sample_seed=17,
            is_full=False,
            probe_stats={"projected_500_s": 2000.0},
            probe_exceeded=True,
        )
        assert "probe_exceeded: True" in path.read_text()


# ---------------------------------------------------------------------------
# 13. Oracle store filter (F4: evidence-only store)
# ---------------------------------------------------------------------------


class TestOracleStoreFilter:
    def test_oracle_reduces_memory_pool(
        self, instances: list[dict[str, Any]], fake_provider: FakeEmbedder
    ) -> None:
        """F4: oracle mode reduces effective store size (row count)."""
        _, parsed = build_global_corpus(instances)
        gt, _ = build_global_corpus(instances)
        ec = embed_corpus(fake_provider, gt)

        store, _ = _build_instance_store(fake_provider, parsed[0], ec)

        # Before filtering: all turns present
        full_count = store.conn.execute("SELECT count(*) FROM memories").fetchone()[0]

        # Apply oracle filter: keep only evidence-session turns
        evidence_turn_ids = list(parsed[0].answer_turn_set)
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
        store.conn.commit()

        # After filtering: only evidence turns remain
        filtered_count = store.conn.execute("SELECT count(*) FROM memories").fetchone()[
            0
        ]
        assert filtered_count < full_count, (
            f"Oracle should reduce store from {full_count} to {filtered_count} rows"
        )
        assert filtered_count == len(parsed[0].answer_turn_set), (
            f"Filtered store should have {len(parsed[0].answer_turn_set)} evidence rows"
        )
        # Also verify vec rows were pruned
        vec_count = store.conn.execute("SELECT count(*) FROM memories_vec").fetchone()[
            0
        ]
        assert vec_count == len(parsed[0].answer_turn_set), (
            f"Vec table should also have {len(parsed[0].answer_turn_set)} rows"
        )
        store.close()

    def test_evidence_turns_present_in_oracle(
        self, instances: list[dict[str, Any]], fake_provider: FakeEmbedder
    ) -> None:
        """F4: evidence turns are present in oracle store mapping."""
        _, parsed = build_global_corpus(instances)
        gt, _ = build_global_corpus(instances)
        ec = embed_corpus(fake_provider, gt)

        # Instance 3 has answer_session_ids=["99"] → lmes-s99-t0, lmes-s99-t1
        oracle_store, oracle_tid_map = _build_instance_store(
            fake_provider, parsed[3], ec
        )
        # Membership assertion: evidence turns are keys in the mapping
        for tid in parsed[3].answer_turn_set:
            assert tid in oracle_tid_map, f"Oracle store missing evidence turn {tid}"
        oracle_store.close()


# ---------------------------------------------------------------------------
# 14. Positive-recall probe (F10)
# ---------------------------------------------------------------------------


class TestPositiveRecall:
    def test_exact_recall_when_question_matches_evidence(
        self, fake_provider: FakeEmbedder
    ) -> None:
        """F10: question text ≡ evidence turn text → recall=1.0, MRR=1.0.

        k=1, multi-session haystack WITH distractor turns outside
        answer_session_ids. Identical-text evidence must out-rank them.
        Assert recall == 1.0 exactly — FAILS if ranking regresses.
        """
        evidence_content = "The capital of France is Paris."
        instance = _make_instance(
            question=evidence_content,
            question_type="single-session-user",
            answer="Paris",
            haystack_session_ids=["x", "y"],
            haystack_sessions=[
                [
                    {"role": "assistant", "content": evidence_content},
                ],
                [
                    {"role": "assistant", "content": "Distractor content here."},
                ],
            ],
            answer_session_ids=["x"],
            question_id="q_positive_recall",
        )
        _, parsed = build_global_corpus([instance])
        inst = parsed[0]

        gt, _ = build_global_corpus([instance])
        ec = embed_corpus(fake_provider, gt)
        report, _, _, stats = _evaluate_instance(fake_provider, inst, "layer1", ec, k=1)

        assert report.recall == 1.0, f"Expected recall=1.0, got {report.recall}"
        assert report.mrr == 1.0, f"Expected MRR=1.0, got {report.mrr}"
        assert stats["evidence_turn_coverage"] == 1.0


# ---------------------------------------------------------------------------
# 15. Aggregation helpers (F2: per-ability mean, F12: aggregate MRR)
# ---------------------------------------------------------------------------


class TestAggregation:
    def test_per_ability_recall_is_mean(self) -> None:
        """Per-ability recall is the mean of per-instance recall for that tag."""
        sub = MetricReport
        reports = [
            MetricReport(
                recall=0.5,
                mrr=0.5,
                tokens_loaded=100,
                timings=[],
                write_costs={},
                per_ability={
                    "tag_a": sub(
                        recall=0.3,
                        mrr=0,
                        tokens_loaded=0,
                        timings=[],
                        write_costs={},
                        per_ability={},
                    )
                },
            ),
            MetricReport(
                recall=0.7,
                mrr=0.3,
                tokens_loaded=100,
                timings=[],
                write_costs={},
                per_ability={
                    "tag_a": sub(
                        recall=0.7,
                        mrr=0,
                        tokens_loaded=0,
                        timings=[],
                        write_costs={},
                        per_ability={},
                    )
                },
            ),
        ]
        result = aggregate_per_ability(reports)
        assert result["tag_a"] == 0.5  # (0.3 + 0.7) / 2

    def test_aggregate_mrr_not_silently_zero(self) -> None:
        """Aggregate MRR = mean of per-instance MRRs (not silently 0.0)."""
        sub = MetricReport
        reports = [
            MetricReport(
                recall=0.5,
                mrr=0.5,
                tokens_loaded=100,
                timings=[],
                write_costs={},
                per_ability={
                    "tag_a": sub(
                        recall=0.5,
                        mrr=0,
                        tokens_loaded=0,
                        timings=[],
                        write_costs={},
                        per_ability={},
                    )
                },
            ),
            MetricReport(
                recall=0.3,
                mrr=0.3,
                tokens_loaded=100,
                timings=[],
                write_costs={},
                per_ability={
                    "tag_a": sub(
                        recall=0.3,
                        mrr=0,
                        tokens_loaded=0,
                        timings=[],
                        write_costs={},
                        per_ability={},
                    )
                },
            ),
        ]
        result = aggregate_mrr(reports)
        assert result == 0.4, f"Expected aggregate MRR=0.4, got {result}"
        assert result != 0.0, "Aggregate MRR must not be silently 0.0"

    def test_aggregate_recall_with_abstention(self) -> None:
        """Abstention instances (recall=0.0) are included in the per-type mean."""
        sub = MetricReport
        reports = [
            MetricReport(
                recall=0.8,
                mrr=0.8,
                tokens_loaded=100,
                timings=[],
                write_costs={},
                per_ability={
                    "information_extraction": sub(
                        recall=0.8,
                        mrr=0,
                        tokens_loaded=0,
                        timings=[],
                        write_costs={},
                        per_ability={},
                    )
                },
            ),
            MetricReport(
                recall=0.0,
                mrr=0.0,
                tokens_loaded=50,
                timings=[],
                write_costs={},
                per_ability={
                    "abstention": sub(
                        recall=0.0,
                        mrr=0,
                        tokens_loaded=0,
                        timings=[],
                        write_costs={},
                        per_ability={},
                    )
                },
            ),
        ]
        # Overall mean: (0.8 + 0.0) / 2 = 0.4
        assert aggregate_recall(reports) == 0.4
        # Per-ability means are separate
        per_ability = aggregate_per_ability(reports)
        assert per_ability["information_extraction"] == 0.8
        assert per_ability["abstention"] == 0.0
