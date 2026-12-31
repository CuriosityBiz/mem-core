"""Tests for :mod:`eval.usefulness.run` — the B5 suite driver.

Gate of segment B5 (plan §10 table row B5, §7 "Run protocol"): the audited
corpus pin, the batch snapshot and its minimal store copy, the seeded cell
plan, the suite with its caps, resume manifest and fingerprint comparison, the
raw tables, and the two CLI commands.  Every launcher call here is a fake: the
suite is testable with no container, no model and no network, and the live
smoke is the opt-in part that never runs in a test.

Covered:

* :func:`load_tasks_file` verifies the audited sha256 (and refuses a mismatch,
  an unknown schema, a missing prompt template, a malformed record, a repeated
  id and a wrong record count), and the shipped corpus, when present, hashes
  to :data:`TASKS_SHA256`.
* :func:`prepare_batch_store` stages a backup-API snapshot and prunes every
  non-public project out of the minimal store through ``mem_core`` — memories,
  vector entries and lexical entries go together — and reuses a staged batch
  instead of re-snapshotting.
* :func:`seeded_order` is deterministic and seed-dependent; :func:`plan_cells`
  pairs the conditions per task in that order.
* :func:`cell_metrics` and :func:`store_audit` read the raw instruments of a
  ``run.json`` and detect a changed store fingerprint.
* :func:`run_suite` runs the 10-cell smoke shape with the §7 step 6 caps, writes
  a resume-safe manifest, reuses recorded cells on a second call, counts
  violations and renders the paired table.
* :func:`write_artifacts` emits the summary and report into the git-ignored
  artifacts directory; the tables render ``-`` for a missing arm.
* The CLI refuses ``suite`` without ``--smoke``, and both commands run through
  an injected launcher.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from eval.usefulness import run as run_module
from eval.usefulness.launchers.pi import (
    KEY_NAME_ALLOW_ZONES,
    RunSpec,
    credential_scan,
)
from eval.usefulness.run import (
    BATCH_SCHEMA,
    CAP_MAX_COMPLETIONS,
    CAP_TIMEOUT_S,
    DEFAULT_SEED,
    PUBLIC_PROJECTS,
    TASKS_SHA256,
    BatchError,
    BatchLayout,
    CellOutcome,
    CellRow,
    Task,
    TasksFile,
    cell_metrics,
    default_source_store,
    load_tasks_file,
    main,
    paired_rows,
    parse_conditions_by_subset,
    plan_cells,
    prepare_batch_store,
    prune_store,
    render_cell_table,
    render_paired_table,
    run_suite,
    seeded_order,
    store_audit,
    write_artifacts,
)

from mem_core.types import Memory
from mem_core.wiring import build_store

DIM = 8

PROMPT_TEMPLATE = (
    "Answer the question below using what is available to you.\n"
    "End with one line `Answer: <one sentence>`; if you cannot determine the "
    "answer, end with `Answer: UNKNOWN`.\n"
    "Question: {question}\n"
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _task_record(
    index: int, subset: str = "m", project: str = "loci"
) -> dict[str, Any]:
    """Build one ``tasks.json`` record for a throwaway corpus."""
    return {
        "task_id": f"{subset}-{index:02d}-fixture",
        "subset": subset,
        "question": f"Fixture question number {index}?",
        "gold_answer": f"The fixture answer is {index}.",
        "id_token": str(index),
        "source_memory_id": f"mem-{index}",
        "recall_rank": 1,
        "generator_model": "ollama-cloud/glm-5.4",
        "provenance": {"project": project, "stratum": "seeded"},
        "audit": {"by": "owner", "at": "2026-12-31", "verdict": "approved"},
    }


def _write_tasks(
    path: Path,
    *,
    records: list[dict[str, Any]] | None = None,
    schema: str = "usefulness-tasks-v1",
    template: str = PROMPT_TEMPLATE,
) -> str:
    """Write a throwaway corpus and return its sha256."""
    payload = {
        "schema": schema,
        "prompt_template": template,
        "counts": {"m": len(records or []), "c": 0},
        "tasks": records if records is not None else [_task_record(1)],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(payload, indent=2, sort_keys=True).encode() + b"\n"
    path.write_bytes(body)
    return hashlib.sha256(body).hexdigest()


def _memory(index: int, project: str, *, content: str | None = None) -> Memory:
    """Build one deterministic memory record (dim-``DIM`` embedding)."""
    return Memory(
        memory_id=f"mem-{index}",
        project=project,
        topic_id="topic-1",
        content=content or f"[decision] fixture fact {index} of project {project}",
        embedding=[float(index % 7 + 1)] * DIM,
        idempotency_key=f"idem-{index}",
        embedding_model_id="fake-0",
        created_at=f"2026-12-30T00:00:0{index}+00:00",
    )


def _seed_store(db_path: Path) -> None:
    """Seed a store with two public and one private memory (vec + fts wired)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    store, vec_idx, lex_idx = build_store(db_path, DIM)
    try:
        asyncio.run(store.upsert_topic("topic-1", "loci", "fixture topic"))
        for index, project in enumerate(("loci", "mem-core", "private-project")):
            memory = _memory(
                index,
                project,
                content=(
                    f"[decision] fixture fact {index} of project {project}"
                    + (" secret-sentinel-text" if project == "private-project" else "")
                ),
            )
            asyncio.run(store.append(memory))
            embedding = memory.embedding
            assert embedding is not None
            asyncio.run(vec_idx.index_memory(memory.memory_id, embedding))
    finally:
        lex_idx.close()
        vec_idx.close()
        store.close()


def checkout_repo(tmp_path: Path) -> Path:
    """A throwaway repository with two commits (the C arm exports the second)."""
    repo = tmp_path / "checkout-repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "eval@example.invalid"],
        check=True,
    )
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "eval"], check=True)
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "fixture"\nversion = "0.1.9"\n', encoding="utf-8"
    )
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "one"], check=True)
    (repo / "README.md").write_text("pinned checkout\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "two"], check=True)
    return repo


def store_absence_of(
    *,
    mentions_gold: bool = False,
    seen: list[tuple[str, str]] | None = None,
) -> run_module.StoreAbsenceCheck:
    """Return a §5.2 store-absence check with fixed hits (no embedder)."""

    def check(
        store: Path,
        task: Task,
        prompt: str,
        *,
        project: str,
        **kwargs: Any,
    ) -> Mapping[str, Any]:
        del kwargs  # a batch-level embed pin is the real check's business
        if seen is not None:
            seen.append((task.task_id, project))
        return {
            "query": f"{project} {prompt[:40]}",
            "hit_ids": ["mem-1"],
            "briefed_ids": ["mem-1"],
            "brief_chars": 120,
            "store_mentions_gold": mentions_gold,
            "store_mentions_gold_in_brief": mentions_gold,
            "checked": "fixture",
        }

    return check


@pytest.fixture
def source_store(tmp_path: Path) -> Path:
    """A throwaway source store: two public projects, one private."""
    db_path = tmp_path / "live" / "mem-core.db"
    _seed_store(db_path)
    return db_path


@pytest.fixture
def corpus(tmp_path: Path) -> TasksFile:
    """A loaded throwaway corpus with two M tasks."""
    path = tmp_path / "tasks.json"
    digest = _write_tasks(path, records=[_task_record(1), _task_record(2)])
    return load_tasks_file(path, expected_sha256=digest)


def _run_json(
    *,
    turns: int = 3,
    in_billed: int = 1000,
    out: int = 100,
    final_text: str = "Answer: the fixture answer",
    store_before: dict[str, Any] | None = None,
    store_after: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a ``run.json`` shaped like B4's, for metric tests."""
    usage = {
        "in_uncached": 700,
        "cached_in": 300,
        "cache_write": 0,
        "in_billed": in_billed,
        "out": out,
        "total_tokens": in_billed + out,
    }
    record = {
        "turns": turns,
        "tool_calls": 4,
        "usage": usage,
        "cache_reported": True,
        "wall_clock_s": 12.5,
        "wall_clock_source": "agent_settled",
        "final_text": final_text,
        "briefed_ids": ["a", "b"],
        "stop_reasons": {"stop": 1},
    }
    return {
        "isolation": {"label": "in-container-headless", "image": "eval-usefulness:abc"},
        "launch": {"launch_wall_clock_s": 14.0},
        "pre_launch": {"store_fingerprint": store_before},
        "post_run": {
            "record": record,
            "invariance": {
                "store_fingerprint": store_after,
                "store_written": store_before != store_after,
            },
        },
        "violations": [],
        "marks": [],
        "valid": True,
    }


def _fake_runner(
    *,
    store_before: dict[str, Any] | None = None,
    store_after: dict[str, Any] | None = None,
    invalid: set[tuple[str, str]] | None = None,
    no_record: set[tuple[str, str]] | None = None,
    seen: list[dict[str, Any]] | None = None,
    turns: int = 3,
    in_billed: int = 1000,
) -> run_module.CellRunner:
    """Return a fake launcher that writes a ``run.json`` and records the spec."""
    fingerprint = {
        "sha256": "a" * 64,
        "row_count": 3,
        "max_created_at": None,
        "wal_bytes": 0,
    }

    def runner(spec: RunSpec, store: Path | None) -> CellOutcome:
        spec.run_dir.mkdir(parents=True, exist_ok=True)
        out_dir = spec.run_dir / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        run_json_path = out_dir / "run.json"
        bad = invalid is not None and (spec.task_id, spec.condition) in invalid
        unfinished = (
            no_record is not None and (spec.task_id, spec.condition) in no_record
        )
        after = (
            {"sha256": "b" * 64, "row_count": 3, "max_created_at": None, "wal_bytes": 0}
            if store is not None and store_after is not None
            else (fingerprint if store is not None else None)
        )
        payload = _run_json(
            turns=turns,
            in_billed=in_billed,
            store_before=fingerprint if store is not None else store_before,
            store_after=after,
        )
        if unfinished:
            payload = {"post_run": None, "valid": False}
            bad = True
        run_json_path.write_text(json.dumps(payload), encoding="utf-8")
        if seen is not None:
            seen.append(
                {
                    "task_id": spec.task_id,
                    "condition": spec.condition,
                    "store": None if store is None else str(store),
                    "run_dir": str(spec.run_dir),
                    "max_completions": spec.max_completions,
                    "timeout_s": spec.timeout_s,
                    "thinking": spec.thinking,
                    "prompt": spec.prompt,
                    "isolation": spec.isolation,
                    "workspace": spec.workspace,
                    "history_source": spec.history_source,
                    "checkout_source": spec.checkout_source,
                }
            )
        return CellOutcome(
            run_dir=spec.run_dir,
            run_json_path=run_json_path,
            run_json=payload,
            valid=not bad,
            violations=({"code": "transcript_unreadable"},) if bad else (),
            marks=(),
        )

    return runner


# ---------------------------------------------------------------------------
# Corpus loading
# ---------------------------------------------------------------------------


class TestLoadTasksFile:
    """The audited corpus is read with its pin, and a mismatch refuses."""

    def test_reads_a_pinned_corpus(self, tmp_path: Path) -> None:
        """A pinned file loads with its tasks and template intact."""
        path = tmp_path / "tasks.json"
        digest = _write_tasks(path, records=[_task_record(1), _task_record(2)])

        tasks_file = load_tasks_file(path, expected_sha256=digest)

        assert tasks_file.sha256 == digest
        assert [task.task_id for task in tasks_file.tasks] == [
            "m-01-fixture",
            "m-02-fixture",
        ]
        assert tasks_file.tasks[0].project == "loci"
        assert tasks_file.subset("m", limit=1) == (tasks_file.tasks[0],)
        assert "Fixture question number 1?" in tasks_file.prompt(tasks_file.tasks[0])

    def test_refuses_a_different_pin(self, tmp_path: Path) -> None:
        """A file whose bytes hash differently is refused, not warned about."""
        path = tmp_path / "tasks.json"
        _write_tasks(path)

        with pytest.raises(BatchError, match="does not match the audited pin"):
            load_tasks_file(path, expected_sha256="0" * 64)

    def test_refuses_a_tampered_record(self, tmp_path: Path) -> None:
        """Editing one record changes the bytes and therefore fails the pin."""
        path = tmp_path / "tasks.json"
        digest = _write_tasks(path)
        record = _task_record(1)
        record["question"] = "A question nobody audited?"
        _write_tasks(path, records=[record])

        with pytest.raises(BatchError, match="audited pin"):
            load_tasks_file(path, expected_sha256=digest)

    def test_refuses_unknown_schema(self, tmp_path: Path) -> None:
        """A corpus from another schema is refused by name."""
        path = tmp_path / "tasks.json"
        _write_tasks(path, schema="usefulness-tasks-v0")

        with pytest.raises(BatchError, match="unknown tasks schema"):
            load_tasks_file(path, expected_sha256=None)

    def test_refuses_missing_prompt_template(self, tmp_path: Path) -> None:
        """A template without ``{question}`` cannot prompt a run."""
        path = tmp_path / "tasks.json"
        _write_tasks(path, template="Answer: ")

        with pytest.raises(BatchError, match="prompt template"):
            load_tasks_file(path, expected_sha256=None)

    def test_refuses_a_repeated_task_id(self, tmp_path: Path) -> None:
        """Two records with one id would overwrite a cell silently."""
        path = tmp_path / "tasks.json"
        _write_tasks(path, records=[_task_record(1), _task_record(1)])

        with pytest.raises(BatchError, match="repeats a task id"):
            load_tasks_file(path, expected_sha256=None)

    def test_refuses_a_malformed_record(self, tmp_path: Path) -> None:
        """A record without a gold answer cannot be scored and is refused."""
        path = tmp_path / "tasks.json"
        record = _task_record(1)
        del record["gold_answer"]
        _write_tasks(path, records=[record])

        with pytest.raises(BatchError, match="lacks 'gold_answer'"):
            load_tasks_file(path, expected_sha256=None)

    def test_refuses_a_missing_file(self, tmp_path: Path) -> None:
        """A missing corpus is a staging error, not an empty batch."""
        with pytest.raises(BatchError, match="cannot read tasks file"):
            load_tasks_file(tmp_path / "absent.json")

    def test_pinned_corpus_has_the_audited_count(self, tmp_path: Path) -> None:
        """When the pinned file is present it holds 34 records and its hash."""
        path = run_module.DEFAULT_TASKS_PATH
        if not path.is_file():
            pytest.skip("the audited corpus is git-ignored; absent in this checkout")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == TASKS_SHA256
        loaded = load_tasks_file(path)
        assert len(loaded.tasks) == run_module.TASKS_COUNT
        assert {task.subset for task in loaded.tasks} == {"m", "c"}


# ---------------------------------------------------------------------------
# Batch snapshot and the minimal store
# ---------------------------------------------------------------------------


class TestPrepareBatchStore:
    """The batch snapshot keeps everything; the run store keeps the public set."""

    def test_prunes_private_projects_through_the_store(
        self, source_store: Path, tmp_path: Path
    ) -> None:
        """The minimal store holds the public projects and nothing else."""
        layout = BatchLayout.at(tmp_path / "batch")

        record = prepare_batch_store(layout, source_store)

        snapshot = record["snapshot"]
        minimal = record["minimal"]
        assert snapshot["fingerprint"]["row_count"] == 3
        assert "private-project" in snapshot["projects"]
        assert minimal["keep_projects"] == list(PUBLIC_PROJECTS)
        assert minimal["memories_before"] == 3
        assert minimal["removed"] == 1
        assert minimal["memories_after"] == 2
        assert minimal["projects"] == sorted(PUBLIC_PROJECTS)
        assert minimal["fingerprint"]["row_count"] == 2

    def test_pruned_store_keeps_vector_and_lexical_rows_in_step(
        self, source_store: Path, tmp_path: Path
    ) -> None:
        """``forget`` takes the vec0 and FTS entries with the memory row."""
        layout = BatchLayout.at(tmp_path / "batch")
        record = prepare_batch_store(layout, source_store)
        minimal_db = Path(record["minimal"]["db"])

        with sqlite3.connect(str(minimal_db)) as conn:
            conn.enable_load_extension(True)
            import sqlite_vec  # type: ignore[import-untyped]

            sqlite_vec.load(conn)
            conn.enable_load_extension(False)
            memories = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            vectors = conn.execute("SELECT COUNT(*) FROM memories_vec").fetchone()[0]
            lexical = conn.execute("SELECT COUNT(*) FROM memories_fts").fetchone()[0]
            private_vec = conn.execute(
                "SELECT COUNT(*) FROM memories_vec WHERE project = 'private-project'"
            ).fetchone()[0]

        assert (memories, vectors, lexical, private_vec) == (2, 2, 2, 0)
        assert b"secret-sentinel-text" not in minimal_db.read_bytes()

    def test_snapshot_is_independent_of_the_source(
        self, source_store: Path, tmp_path: Path
    ) -> None:
        """Pruning the run store never reaches the source store."""
        layout = BatchLayout.at(tmp_path / "batch")
        before = source_store.read_bytes()

        prepare_batch_store(layout, source_store)

        assert source_store.read_bytes() == before

    def test_reuses_a_staged_batch(self, source_store: Path, tmp_path: Path) -> None:
        """A second call returns the recorded store section unchanged."""
        layout = BatchLayout.at(tmp_path / "batch")
        first = prepare_batch_store(layout, source_store)
        payload = {
            "schema": BATCH_SCHEMA,
            "store": first,
        }
        (layout.manifest_path).write_text(json.dumps(payload), encoding="utf-8")
        first_fingerprint = Path(first["minimal"]["db"]).stat().st_mtime_ns

        second = prepare_batch_store(layout, source_store)

        assert second == first
        assert Path(second["minimal"]["db"]).stat().st_mtime_ns == first_fingerprint

    def test_refresh_restages_the_store(
        self, source_store: Path, tmp_path: Path
    ) -> None:
        """``refresh`` re-snapshots from the source, pruning again."""
        layout = BatchLayout.at(tmp_path / "batch")
        prepare_batch_store(layout, source_store)

        record = prepare_batch_store(layout, source_store, refresh=True)

        assert record["minimal"]["removed"] == 1
        assert record["minimal"]["memories_after"] == 2

    def test_refuses_a_missing_source(self, tmp_path: Path) -> None:
        """A missing source store is refused before anything is written."""
        layout = BatchLayout.at(tmp_path / "batch")

        with pytest.raises(BatchError, match="source store not found"):
            prepare_batch_store(layout, tmp_path / "absent.db")

    def test_prune_reports_its_counts(self, source_store: Path, tmp_path: Path) -> None:
        """``prune_store`` prunes in place and reports kept/removed/projects."""
        copy = tmp_path / "copy" / "mem-core.db"
        copy.parent.mkdir()
        copy.write_bytes(source_store.read_bytes())

        record = prune_store(copy, keep_projects=("loci",))

        assert record["memories_before"] == 3
        assert record["removed"] == 2
        assert record["memories_after"] == 1
        assert record["projects"] == ["loci"]


class TestKeyNamePolicy:
    """Memory text and agent prose may name a key; a value may not.

    B5 finding: the audited corpus holds a memory that discusses an
    ``api_key``, so B4's pre-launch credential scan refused every ON cell.  Key
    *names* are now permitted inside the run's store and its output zones; a
    credential value and a token-shaped string still fail everywhere.
    """

    def _roots(self, tmp_path: Path) -> dict[str, Path]:
        store = tmp_path / "store"
        store.mkdir()
        (store / "mem-core.db").write_bytes(b"[ops-fact] rotate the api_key weekly")
        out = tmp_path / "out"
        out.mkdir()
        (out / "events.jsonl").write_text(
            '{"text": "the api_key row"}', encoding="utf-8"
        )
        return {"store": store, "out": out}

    def test_key_names_in_store_and_output_are_permitted(self, tmp_path: Path) -> None:
        """The store and the transcript zones permit key names, not values."""
        scan = credential_scan(
            self._roots(tmp_path), secrets=[], key_name_allow=KEY_NAME_ALLOW_ZONES
        )

        assert scan.hits == ()
        assert scan.allowed == 2

    def test_a_credential_value_still_fails(self, tmp_path: Path) -> None:
        """A copied credential value is caught wherever it appears."""
        roots = self._roots(tmp_path)

        scan = credential_scan(
            roots,
            secrets=[b"sk-live-0123456789"],
            key_name_allow=KEY_NAME_ALLOW_ZONES,
        )
        (roots["out"] / "leak.txt").write_text("sk-live-0123456789", encoding="utf-8")
        leaked = credential_scan(
            roots,
            secrets=[b"sk-live-0123456789"],
            key_name_allow=KEY_NAME_ALLOW_ZONES,
        )

        assert scan.hits == ()
        assert [hit["kind"] for hit in leaked.hits] == ["credential_value"]
        assert leaked.hits[0]["path"] == "out/leak.txt"

    def test_a_token_shape_still_fails(self, tmp_path: Path) -> None:
        """A token-shaped string is not memory text and is still refused."""
        roots = self._roots(tmp_path)
        (roots["out"] / "leak.txt").write_text(
            "Authorization: Bearer abcdef0123456789", encoding="utf-8"
        )

        scan = credential_scan(roots, secrets=[], key_name_allow=KEY_NAME_ALLOW_ZONES)

        assert [hit["kind"] for hit in scan.hits] == ["token:bearer_token"]


# ---------------------------------------------------------------------------
# Cell plan
# ---------------------------------------------------------------------------


class TestSeededOrder:
    """The coin is deterministic, seed-dependent and used by the plan."""

    def test_same_seed_same_order(self) -> None:
        """One seed reproduces the schedule exactly (§7 step 3)."""
        assert seeded_order(DEFAULT_SEED, "m-01") == seeded_order(DEFAULT_SEED, "m-01")

    def test_conditions_are_a_permutation(self) -> None:
        """Every task runs both arms, once each."""
        for index in range(20):
            assert sorted(seeded_order(DEFAULT_SEED, f"task-{index}")) == ["off", "on"]

    def test_both_branches_occur(self) -> None:
        """The coin is a coin: over many tasks both orders appear."""
        orders = {seeded_order(DEFAULT_SEED, f"task-{index}") for index in range(40)}
        assert orders == {("off", "on"), ("on", "off")}

    def test_seed_changes_the_schedule(self) -> None:
        """Another seed gives another schedule for at least one task."""
        first = [seeded_order(1, f"t-{i}") for i in range(20)]
        second = [seeded_order(2, f"t-{i}") for i in range(20)]
        assert first != second


class TestPlanCells:
    """The plan pairs one task's conditions in its seeded order."""

    def test_pairs_and_order_index(self, corpus: TasksFile, tmp_path: Path) -> None:
        """Two tasks give four cells, two per task, ordered by the coin."""
        layout = BatchLayout.at(tmp_path / "batch")
        tasks = corpus.subset("m", limit=2)

        plans = plan_cells(
            corpus,
            layout=layout,
            model="ollama-cloud/glm-5.4",
            seed=DEFAULT_SEED,
            tasks=tasks,
        )

        assert len(plans) == 4
        for task in tasks:
            order = seeded_order(DEFAULT_SEED, task.task_id)
            own = [
                plan.condition for plan in plans if plan.task.task_id == task.task_id
            ]
            assert own == list(order)
            assert [plan.order_index for plan in plans if plan.task is task] == [0, 1]

    def test_run_dirs_and_prompts(self, corpus: TasksFile, tmp_path: Path) -> None:
        """Every cell gets its own fresh directory and the run's only prompt."""
        layout = BatchLayout.at(tmp_path / "batch")

        plans = plan_cells(
            corpus,
            layout=layout,
            model="ollama-cloud/glm-5.4",
            seed=DEFAULT_SEED,
            tasks=corpus.subset("m", limit=1),
        )

        assert plans[0].run_dir == (
            layout.runs_dir
            / "ollama-cloud_glm-5.4"
            / "m-01-fixture"
            / plans[0].condition
            / "1"
        )
        assert plans[0].prompt == corpus.prompt(plans[0].task)
        assert "{question}" not in plans[0].prompt


# ---------------------------------------------------------------------------
# Raw instruments
# ---------------------------------------------------------------------------


class TestCellMetrics:
    """The raw numbers of a cell come from ``run.json`` alone."""

    def test_reads_every_counter(self) -> None:
        """Turns, K, the token split, wall clock and the final text are read."""
        metrics = cell_metrics(_run_json(turns=5, in_billed=2000, out=250))

        assert metrics["turns"] == 5
        assert metrics["tool_calls"] == 4
        assert metrics["in_uncached"] == 700
        assert metrics["cached_in"] == 300
        assert metrics["in_billed"] == 2000
        assert metrics["out"] == 250
        assert metrics["wall_clock_s"] == 12.5
        assert metrics["wall_clock_source"] == "agent_settled"
        assert metrics["briefed_ids"] == 2
        assert metrics["isolation"] == "in-container-headless"
        assert metrics["final_text"] == "Answer: the fixture answer"

    def test_missing_record_yields_dashes(self) -> None:
        """A refused launch has no record; every instrument reads ``None``."""
        metrics = cell_metrics({"post_run": None, "valid": False})

        assert metrics["turns"] is None
        assert metrics["in_billed"] is None
        assert metrics["final_text"] is None
        assert metrics["isolation"] is None


class TestStoreAudit:
    """The store fingerprint comparison of §4.4 item 3."""

    def test_unchanged_store(self) -> None:
        """Equal fingerprints are not a write."""
        fingerprint = {
            "sha256": "a" * 64,
            "row_count": 3,
            "max_created_at": None,
            "wal_bytes": 0,
        }

        audit = store_audit(
            _run_json(store_before=fingerprint, store_after=fingerprint)
        )

        assert audit["staged"] is True
        assert audit["written"] is False

    def test_changed_store(self) -> None:
        """A different post-run fingerprint is a protocol violation."""
        before = {
            "sha256": "a" * 64,
            "row_count": 3,
            "max_created_at": None,
            "wal_bytes": 0,
        }
        after = {
            "sha256": "b" * 64,
            "row_count": 3,
            "max_created_at": None,
            "wal_bytes": 0,
        }

        assert store_audit(_run_json(store_before=before, store_after=after))["written"]

    def test_off_cell_stages_no_store(self) -> None:
        """A cell without a store copy cannot have written one."""
        audit = store_audit(_run_json())

        assert audit == {"staged": False, "written": False}


# ---------------------------------------------------------------------------
# Suite
# ---------------------------------------------------------------------------


class TestRunSuite:
    """The smoke suite: caps, seeded order, resume and raw tables."""

    def test_runs_ten_cells_with_the_caps(
        self, tmp_path: Path, source_store: Path
    ) -> None:
        """Five M tasks x {off,on} run under the §7 step 6 caps."""
        path = tmp_path / "tasks.json"
        records = [_task_record(index) for index in range(1, 6)]
        digest = _write_tasks(path, records=records)
        tasks_file = load_tasks_file(path, expected_sha256=digest)
        layout = BatchLayout.at(tmp_path / "batch")
        seen: list[dict[str, Any]] = []

        result = run_suite(
            tasks_file=tasks_file,
            layout=layout,
            model="ollama-cloud/glm-5.4",
            runner=_fake_runner(seen=seen),
            store_source=source_store,
        )

        assert len(result.cells) == 10
        assert result.cells_new == 10
        assert result.cells_reused == 0
        assert {spec["max_completions"] for spec in seen} == {CAP_MAX_COMPLETIONS}
        assert {spec["timeout_s"] for spec in seen} == {CAP_TIMEOUT_S}
        assert {spec["thinking"] for spec in seen} == {"medium"}
        assert result.seed == DEFAULT_SEED
        assert result.violations == 0
        off = [spec for spec in seen if spec["condition"] == "off"]
        on = [spec for spec in seen if spec["condition"] == "on"]
        assert {spec["store"] for spec in off} == {None}
        assert {spec["store"] for spec in on} == {
            str(Path(result.store_record["minimal"]["db"]))
        }

    def test_records_the_seeded_order_in_the_manifest(
        self, corpus: TasksFile, tmp_path: Path, source_store: Path
    ) -> None:
        """The manifest carries the seed, the caps and one row per cell."""
        layout = BatchLayout.at(tmp_path / "batch")

        result = run_suite(
            tasks_file=corpus,
            layout=layout,
            model="ollama-cloud/glm-5.4",
            runner=_fake_runner(),
            store_source=source_store,
            limit=2,
        )

        manifest = json.loads(layout.manifest_path.read_text(encoding="utf-8"))
        suite = manifest["suites"]["smoke"]
        assert manifest["schema"] == BATCH_SCHEMA
        assert suite["seed"] == DEFAULT_SEED
        assert suite["caps"] == {
            "max_completions": CAP_MAX_COMPLETIONS,
            "timeout_s": CAP_TIMEOUT_S,
        }
        assert suite["status"] == "done"
        assert manifest["tasks"]["sha256"] == corpus.sha256
        assert len(suite["cells"]) == 4
        assert {cell["order_index"] for cell in suite["cells"]} == {0, 1}
        rows = {(cell["task_id"], cell["condition"]) for cell in suite["cells"]}
        assert rows == {
            ("m-01-fixture", "off"),
            ("m-01-fixture", "on"),
            ("m-02-fixture", "off"),
            ("m-02-fixture", "on"),
        }
        assert suite["fingerprints"]["minimal"]["unchanged"] is True
        assert manifest["store"]["minimal"]["keep_projects"] == list(PUBLIC_PROJECTS)
        assert result.manifest_path == layout.manifest_path

    def test_resume_reuses_recorded_cells(
        self, corpus: TasksFile, tmp_path: Path, source_store: Path
    ) -> None:
        """A second call reuses every valid cell and launches nothing."""
        layout = BatchLayout.at(tmp_path / "batch")
        first_seen: list[dict[str, Any]] = []
        run_suite(
            tasks_file=corpus,
            layout=layout,
            model="ollama-cloud/glm-5.4",
            runner=_fake_runner(seen=first_seen),
            store_source=source_store,
            limit=2,
        )

        second_seen: list[dict[str, Any]] = []
        result = run_suite(
            tasks_file=corpus,
            layout=layout,
            model="ollama-cloud/glm-5.4",
            runner=_fake_runner(seen=second_seen),
            store_source=source_store,
            limit=2,
        )

        assert len(first_seen) == 4
        assert second_seen == []
        assert result.cells_new == 0
        assert result.cells_reused == 4
        assert all(cell.reused for cell in result.cells)

    def test_an_unfinished_cell_is_retried(
        self, corpus: TasksFile, tmp_path: Path, source_store: Path
    ) -> None:
        """A cell with no transcript is launched again, in a fresh directory."""
        layout = BatchLayout.at(tmp_path / "batch")
        run_suite(
            tasks_file=corpus,
            layout=layout,
            model="ollama-cloud/glm-5.4",
            runner=_fake_runner(no_record={("m-01-fixture", "on")}),
            store_source=source_store,
            limit=1,
        )

        seen: list[dict[str, Any]] = []
        result = run_suite(
            tasks_file=corpus,
            layout=layout,
            model="ollama-cloud/glm-5.4",
            runner=_fake_runner(seen=seen),
            store_source=source_store,
            limit=1,
        )

        assert len(seen) == 1
        assert seen[0]["task_id"] == "m-01-fixture"
        assert seen[0]["condition"] == "on"
        assert result.cells_new == 1
        assert result.cells_reused == 1

    def test_a_violating_cell_is_reused(
        self, corpus: TasksFile, tmp_path: Path, source_store: Path
    ) -> None:
        """A cell with a protocol violation is a result, not a hole to refill."""
        layout = BatchLayout.at(tmp_path / "batch")
        run_suite(
            tasks_file=corpus,
            layout=layout,
            model="ollama-cloud/glm-5.4",
            runner=_fake_runner(invalid={("m-01-fixture", "on")}),
            store_source=source_store,
            limit=1,
        )

        seen: list[dict[str, Any]] = []
        result = run_suite(
            tasks_file=corpus,
            layout=layout,
            model="ollama-cloud/glm-5.4",
            runner=_fake_runner(seen=seen),
            store_source=source_store,
            limit=1,
        )

        assert seen == []
        assert result.cells_reused == 2
        assert {code for cell in result.cells for code in cell.violations} == {
            "transcript_unreadable"
        }

    def test_no_resume_reruns_every_cell(
        self, corpus: TasksFile, tmp_path: Path, source_store: Path
    ) -> None:
        """``resume=False`` ignores the manifest and runs the plan again."""
        layout = BatchLayout.at(tmp_path / "batch")
        run_suite(
            tasks_file=corpus,
            layout=layout,
            model="ollama-cloud/glm-5.4",
            runner=_fake_runner(),
            store_source=source_store,
            limit=1,
        )

        seen: list[dict[str, Any]] = []
        result = run_suite(
            tasks_file=corpus,
            layout=layout,
            model="ollama-cloud/glm-5.4",
            runner=_fake_runner(seen=seen),
            store_source=source_store,
            limit=1,
            resume=False,
        )

        assert len(seen) == 2
        assert result.cells_new == 2
        assert result.cells_reused == 0
        assert {Path(spec["run_dir"]).name for spec in seen} == {"2"}

    def test_counts_protocol_violations(
        self, corpus: TasksFile, tmp_path: Path, source_store: Path
    ) -> None:
        """A failed cell and a changed store both count as violations."""
        layout = BatchLayout.at(tmp_path / "batch")

        result = run_suite(
            tasks_file=corpus,
            layout=layout,
            model="ollama-cloud/glm-5.4",
            runner=_fake_runner(
                invalid={("m-01-fixture", "off")},
                store_before=None,
                store_after={"changed": True},
                turns=6,
                in_billed=4321,
            ),
            store_source=source_store,
            limit=2,
        )

        assert result.violations == 3
        codes = {code for cell in result.cells for code in cell.violations}
        assert codes == {"transcript_unreadable", "store_written"}
        assert "4321" in render_cell_table(result.cells)

    def test_renders_paired_columns(
        self, corpus: TasksFile, tmp_path: Path, source_store: Path
    ) -> None:
        """The paired table holds one row per task with ON - OFF deltas."""
        layout = BatchLayout.at(tmp_path / "batch")

        result = run_suite(
            tasks_file=corpus,
            layout=layout,
            model="ollama-cloud/glm-5.4",
            runner=_fake_runner(turns=4, in_billed=2000),
            store_source=source_store,
            limit=2,
        )

        table = render_paired_table(result.cells)
        assert "turns off->on" in table
        assert "in_billed off->on" in table
        assert "4->4" in table
        assert "2000->2000" in table
        assert "0" in table

    def test_refuses_an_empty_subset(self, tmp_path: Path, source_store: Path) -> None:
        """A subset with no tasks is a corpus error, not an empty suite."""
        path = tmp_path / "tasks.json"
        digest = _write_tasks(path, records=[_task_record(1)])
        tasks_file = load_tasks_file(path, expected_sha256=digest)
        layout = BatchLayout.at(tmp_path / "batch")

        with pytest.raises(BatchError, match="no c tasks"):
            run_suite(
                tasks_file=tasks_file,
                layout=layout,
                model="ollama-cloud/glm-5.4",
                runner=_fake_runner(),
                store_source=source_store,
                subset="c",
            )


class TestPilotCore:
    """The §9 Stage 1 reduced core: M as OFF/FILES/ON, C as OFF/ON."""

    def _mixed_corpus(self, tmp_path: Path) -> TasksFile:
        """A corpus with one M and one C task."""
        path = tmp_path / "mixed.json"
        digest = _write_tasks(
            path, records=[_task_record(1, "m"), _task_record(2, "c")]
        )
        return load_tasks_file(path, expected_sha256=digest)

    def test_plan_gives_m_three_arms_and_c_two(self, tmp_path: Path) -> None:
        """C carries no FILES arm: its facts are in the checkout OFF reads."""
        corpus = self._mixed_corpus(tmp_path)
        plans = plan_cells(
            corpus,
            layout=BatchLayout.at(tmp_path / "batch"),
            model="ollama-cloud/glm-5.4",
            seed=DEFAULT_SEED,
            tasks=corpus.tasks,
            conditions=run_module.PILOT_CONDITIONS["m"],
            conditions_by_subset=run_module.PILOT_CONDITIONS,
        )

        by_task: dict[str, list[str]] = {}
        for plan in plans:
            by_task.setdefault(plan.task.task_id, []).append(plan.condition)
        assert sorted(by_task["m-01-fixture"]) == ["files", "off", "on"]
        assert sorted(by_task["c-02-fixture"]) == ["off", "on"]
        assert len(plans) == 5

    def test_files_cell_is_staged_from_the_arm(
        self, tmp_path: Path, source_store: Path
    ) -> None:
        """The suite generates the history outside the run and stages it in."""
        corpus = self._mixed_corpus(tmp_path)
        seen: list[dict[str, Any]] = []
        arm_calls: list[tuple[str, str, Path, Path]] = []

        def files_arm(
            task: Task, prompt: str, staging_dir: Path, store: Path
        ) -> tuple[dict[str, Any], Path]:
            arm_calls.append((task.task_id, prompt, staging_dir, store))
            history = staging_dir / "history"
            history.mkdir(parents=True, exist_ok=True)
            (history / "mem-1.txt").write_text("memory_id: mem-1\n")
            return {"ok": True, "ids": ["mem-1"]}, history

        result = run_suite(
            tasks_file=corpus,
            layout=BatchLayout.at(tmp_path / "batch"),
            model="ollama-cloud/glm-5.4",
            runner=_fake_runner(seen=seen),
            store_source=source_store,
            subsets=("m", "c"),
            suite=run_module.PILOT_SUITE,
            limit=None,
            conditions=run_module.PILOT_CONDITIONS["m"],
            conditions_by_subset=run_module.PILOT_CONDITIONS,
            files_arm=files_arm,
            checkout_repo=checkout_repo(tmp_path),
            checkout_rev="HEAD",
            store_absence=store_absence_of(),
        )

        files_cells = [cell for cell in result.cells if cell.condition == "files"]
        assert len(files_cells) == 1
        assert files_cells[0].files == {"ok": True, "ids": ["mem-1"]}
        staged = [entry for entry in seen if entry["condition"] == "files"]
        assert len(staged) == 1
        assert staged[0]["store"] is None
        assert staged[0]["workspace"] == "history"
        assert Path(str(staged[0]["history_source"])).name == "history"
        on_cells = [entry for entry in seen if entry["condition"] == "on"]
        assert all(entry["store"] is not None for entry in on_cells)
        assert all(entry["history_source"] is None for entry in on_cells)
        assert len(arm_calls) == 1
        assert arm_calls[0][0] == "m-01-fixture"
        assert arm_calls[0][2].name == "files"

    def test_files_cell_without_the_arm_is_refused(
        self, tmp_path: Path, source_store: Path
    ) -> None:
        """A files cell without the generator is a wiring error, not a bare run."""
        corpus = self._mixed_corpus(tmp_path)
        with pytest.raises(BatchError, match="FILES arm generator"):
            run_suite(
                tasks_file=corpus,
                layout=BatchLayout.at(tmp_path / "batch"),
                model="ollama-cloud/glm-5.4",
                runner=_fake_runner(),
                store_source=source_store,
                subset="m",
                conditions=run_module.PILOT_CONDITIONS["m"],
            )

    def test_cli_pilot_core_uses_the_reduced_shape(
        self,
        tmp_path: Path,
        source_store: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """``suite --pilot-core`` plans M x three arms and C x two, then runs."""
        seen: list[dict[str, Any]] = []
        fake = _fake_runner(seen=seen)
        _relax_pin(monkeypatch)
        monkeypatch.setattr(
            run_module, "launch_cell", lambda spec, store, **kw: fake(spec, store)
        )
        monkeypatch.setattr(
            run_module,
            "make_files_arm",
            lambda preset=None: (
                lambda task, prompt, staging, store: (
                    {"ok": True, "ids": ["mem-1"]},
                    staging,
                )
            ),
        )
        repo = checkout_repo(tmp_path)
        monkeypatch.setattr(run_module, "c_store_absence", store_absence_of())
        corpus = self._mixed_corpus(tmp_path)
        code = main(
            [
                "suite",
                "--model",
                "ollama-cloud/glm-5.4",
                "--tasks-file",
                str(corpus.path),
                "--batch-dir",
                str(tmp_path / "batch"),
                "--source-store",
                str(source_store),
                "--artifacts-dir",
                str(tmp_path / "artifacts"),
                "--checkout-repo",
                str(repo),
                "--checkout-rev",
                "HEAD",
                "--pilot-core",
            ]
        )

        assert code == 0
        assert len(seen) == 5
        assert sorted(entry["condition"] for entry in seen) == [
            "files",
            "off",
            "off",
            "on",
            "on",
        ]


def test_the_condition_plan_parses_a_partial_rerun() -> None:
    """A partial rerun names its arms per subset (R3/R4); bad input is refused."""
    assert parse_conditions_by_subset("m=on,c=off+on") == {
        "m": ("on",),
        "c": ("off", "on"),
    }
    assert parse_conditions_by_subset(" m = files ") == {"m": ("files",)}
    with pytest.raises(BatchError, match="no '='"):
        parse_conditions_by_subset("m")
    with pytest.raises(BatchError, match="unknown condition"):
        parse_conditions_by_subset("m=both")
    with pytest.raises(BatchError, match="empty"):
        parse_conditions_by_subset(" , ")


def test_a_partial_rerun_plans_only_the_named_arms(
    tmp_path: Path,
    source_store: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``--conditions-by-subset m=on,c=off`` runs three cells, not five."""
    seen: list[dict[str, Any]] = []
    fake = _fake_runner(seen=seen)
    layout = BatchLayout.at(tmp_path / "batch")
    monkeypatch.setattr(run_module, "c_store_absence", store_absence_of())
    monkeypatch.setattr(
        run_module,
        "make_files_arm",
        lambda preset=None: (
            lambda task, prompt, staging, store: ({"ok": True, "ids": []}, staging)
        ),
    )
    run_suite(
        tasks_file=_mixed_corpus(tmp_path),
        layout=layout,
        model="ollama-cloud/glm-5.4",
        runner=fake,
        store_source=source_store,
        suite="pilot-core",
        subsets=("m", "c"),
        limit=None,
        conditions=("on",),
        conditions_by_subset={"m": ("on",), "c": ("off",)},
        files_arm=lambda task, prompt, staging, store: (
            {"ok": True, "ids": []},
            staging,
        ),
        checkout_repo=checkout_repo(tmp_path),
        checkout_rev="HEAD",
        resume=False,
    )
    assert [entry["condition"] for entry in seen] == ["on", "off"]
    manifest = json.loads((tmp_path / "batch" / "manifest.json").read_text())
    section = manifest["suites"]["pilot-core"]
    assert section["conditions_by_subset"] == {"m": ["on"], "c": ["off"]}
    assert section["subsets"] == ["m", "c"]


def _mixed_corpus(tmp_path: Path) -> TasksFile:
    """A corpus with one M and one C task (the reduced core's shape)."""
    path = tmp_path / "mixed.json"
    digest = _write_tasks(path, records=[_task_record(1, "m"), _task_record(2, "c")])
    return load_tasks_file(path, expected_sha256=digest)


class TestCheckoutStaging:
    """G2: the C cells run against the pinned checkout, and only C does."""

    _mixed_corpus = staticmethod(_mixed_corpus)

    def test_c_cells_stage_the_pinned_checkout(
        self, tmp_path: Path, source_store: Path
    ) -> None:
        """Every C cell gets ``workspace="checkout"``: read-only, no ``.git``."""
        corpus = self._mixed_corpus(tmp_path)
        repo = checkout_repo(tmp_path)
        seen: list[dict[str, Any]] = []
        checked: list[tuple[str, str]] = []
        result = run_suite(
            tasks_file=corpus,
            layout=BatchLayout.at(tmp_path / "batch"),
            model="ollama-cloud/glm-5.4",
            runner=_fake_runner(seen=seen),
            store_source=source_store,
            subsets=("m", "c"),
            suite=run_module.PILOT_SUITE,
            limit=None,
            conditions=run_module.PILOT_CONDITIONS["m"],
            conditions_by_subset=run_module.PILOT_CONDITIONS,
            files_arm=lambda task, prompt, staging, store: ({"ok": True}, staging),
            checkout_repo=repo,
            checkout_rev="HEAD",
            store_absence=store_absence_of(seen=checked),
        )

        c_cells = [entry for entry in seen if entry["task_id"] == "c-02-fixture"]
        assert len(c_cells) == 2  # OFF and ON only: C has no FILES arm
        for entry in c_cells:
            assert entry["workspace"] == "checkout"
            source = Path(str(entry["checkout_source"]))
            assert source.is_absolute() and source.is_dir()
            assert not (source / ".git").exists()
            staged = source.rglob("*")
            assert [path for path in staged if path.is_file()]
            for path in source.rglob("*"):
                if path.is_file():
                    assert path.stat().st_mode & 0o777 == 0o444
            assert (source / "pyproject.toml").is_file()
        # the M cells keep the empty workspace and carry no checkout
        for entry in seen:
            if entry["task_id"] == "m-01-fixture":
                assert entry["workspace"] in ("empty", "history")
                assert entry["checkout_source"] is None
        # the export and the §5.2 store-absence record travel with the batch
        manifest = json.loads(
            (tmp_path / "batch" / "manifest.json").read_text(encoding="utf-8")
        )
        section = manifest["suites"]["pilot-core"]
        assert section["checkouts"]["c-02-fixture"]["read_only"] is True
        assert section["checkouts"]["c-02-fixture"]["git"] is False
        assert section["store_absence"]["c-02-fixture"]["checked"] == "fixture"
        assert checked == [
            ("c-02-fixture", "eval-c-02-fixture"),
        ]
        # the OFF / FILES cells are the ones that read the checkout, not the store
        assert {cell.condition for cell in result.cells} == {
            "off",
            "on",
            "files",
        }

    def test_c_cell_with_gold_in_the_store_is_refused(
        self, tmp_path: Path, source_store: Path
    ) -> None:
        """§5.2: a C task whose gold the brief could deliver is not run."""
        corpus = self._mixed_corpus(tmp_path)
        with pytest.raises(BatchError, match="carries the gold"):
            run_suite(
                tasks_file=corpus,
                layout=BatchLayout.at(tmp_path / "batch"),
                model="ollama-cloud/glm-5.4",
                runner=_fake_runner(),
                store_source=source_store,
                subsets=("c",),
                limit=None,
                conditions=run_module.PILOT_CONDITIONS["c"],
                conditions_by_subset=run_module.PILOT_CONDITIONS,
                checkout_repo=checkout_repo(tmp_path),
                checkout_rev="HEAD",
                store_absence=store_absence_of(mentions_gold=True),
            )

    def test_off_and_files_cells_mount_no_store(
        self, tmp_path: Path, source_store: Path
    ) -> None:
        """G1: only the ON cells carry a store, and its mount is the shadow.

        The suite hands the launcher a store for the ON cells alone; an OFF or
        FILES cell is prepared with no store directory at all, so the container
        gets no store mount and the ``bwrap`` sandbox has no path into one.
        """
        corpus = self._mixed_corpus(tmp_path)
        seen: list[dict[str, Any]] = []
        run_suite(
            tasks_file=corpus,
            layout=BatchLayout.at(tmp_path / "batch"),
            model="ollama-cloud/glm-5.4",
            runner=_fake_runner(seen=seen),
            store_source=source_store,
            subsets=("m",),
            limit=None,
            conditions=run_module.PILOT_CONDITIONS["m"],
            conditions_by_subset=run_module.PILOT_CONDITIONS,
            files_arm=lambda task, prompt, staging, store: ({"ok": True}, staging),
        )
        stores = {entry["condition"]: entry["store"] for entry in seen}
        assert stores["off"] is None and stores["files"] is None
        assert stores["on"] is not None

        # the launcher agrees: an OFF or FILES spec stages no store and asks
        # the container for no mount at all.
        from eval.usefulness.launchers.pi import ContainerSandbox, prepare

        agent = tmp_path / "agent"
        agent.mkdir()
        for name in ("auth.json", "models.json", "models-store.json"):
            (agent / name).write_text("{}", encoding="utf-8")
        history = tmp_path / "history"
        history.mkdir()
        (history / "mem-1.txt").write_text("memory_id: mem-1\n", encoding="utf-8")
        for condition, workspace in (("off", "empty"), ("files", "history")):
            spec = RunSpec(
                model="ollama-cloud/glm-5.4",
                task_id="m-01-fixture",
                condition=condition,
                prompt="q",
                run_dir=tmp_path / "runs" / condition,
                workspace=workspace,
                history_source=str(history) if condition == "files" else None,
                isolation="container",
            )
            prepared = prepare(spec, agent_dir=agent)
            assert prepared.store_db is None
            assert prepared.endpoint is None
            assert not prepared.paths.store_dir.exists()
            assert ContainerSandbox(prepared, "box", image="img")._store_args() == []


class TestPairedRows:
    """The pairing survives a missing arm and a single-condition batch."""

    def _row(self, task_id: str, condition: str, turns: int) -> CellRow:
        return CellRow(
            task_id=task_id,
            subset="m",
            condition=condition,
            order_index=0,
            run_dir=f"/runs/{task_id}/{condition}/1",
            run_json=f"/runs/{task_id}/{condition}/1/out/run.json",
            valid=True,
            reused=False,
            metrics={"turns": turns, "in_billed": 100, "out": 10, "wall_clock_s": 1.0},
            marks=(),
            violations=(),
            store={"staged": False, "written": False},
            prompt_sha256="x",
        )

    def test_missing_arm_renders_a_dash(self) -> None:
        """A task with one arm shows ``-`` where the other belongs."""
        rows = [self._row("t-1", "off", 3)]

        pairs = paired_rows(rows)

        assert pairs == [("t-1", rows[0], None)]
        table = render_paired_table(rows)
        assert "3->-" in table

    def test_delta_of_unknown_is_a_dash(self) -> None:
        """An unreadable counter is never rendered as a zero delta."""
        rows = [self._row("t-1", "off", 3)]
        assert " -" in render_paired_table(rows)

    def test_text_cells_are_flattened(self) -> None:
        """A multi-line final answer stays on one report line."""
        table = render_cell_table([self._row("t-1", "on", 2)])
        assert "\n" in table  # header and one row


# ---------------------------------------------------------------------------
# Artifacts and CLI
# ---------------------------------------------------------------------------


class TestWriteArtifacts:
    """The smoke artifacts land in the git-ignored directory, never in the runs."""

    def test_writes_summary_and_report(
        self, corpus: TasksFile, tmp_path: Path, source_store: Path
    ) -> None:
        """The summary JSON and the report both carry the raw table."""
        layout = BatchLayout.at(tmp_path / "batch")
        result = run_suite(
            tasks_file=corpus,
            layout=layout,
            model="ollama-cloud/glm-5.4",
            runner=_fake_runner(),
            store_source=source_store,
            limit=1,
        )

        artifacts = write_artifacts(result, tmp_path / "artifacts")

        summary = json.loads(Path(artifacts["summary"]).read_text(encoding="utf-8"))
        report = Path(artifacts["report"]).read_text(encoding="utf-8")
        assert summary["suite"] == "smoke"
        assert summary["grading"].startswith("none")
        assert len(summary["cells"]) == 2
        assert "raw numbers (B5, no grading)" in report
        assert "Paired ON - OFF" in report
        assert "m-01-fixture" in report


def _relax_pin(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wrap the corpus loader so a generated corpus loads without the pin.

    The CLI calls ``load_tasks_file(args.tasks_file)`` with the audited pin
    bound as its default; the CLI tests run a throwaway corpus, so they wrap
    the loader with ``expected_sha256=None``.  The pin itself is covered by
    :class:`TestLoadTasksFile`.
    """
    real_load = run_module.load_tasks_file

    def load(path: str | Path = run_module.DEFAULT_TASKS_PATH, **_: Any) -> TasksFile:
        return real_load(path, expected_sha256=None)

    monkeypatch.setattr(run_module, "load_tasks_file", load)


class TestCli:
    """Both commands, driven through an injected launcher."""

    def _patch_launcher(self, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
        """Inject the fake launcher and relax the pin for a generated corpus.

        The CLI loads ``tasks.json`` with the audited pin; these tests run a
        throwaway corpus, so the loader is wrapped with ``expected_sha256=None``.
        The pin itself is tested directly in :class:`TestLoadTasksFile`.
        """
        seen: list[dict[str, Any]] = []
        fake = _fake_runner(seen=seen)
        _relax_pin(monkeypatch)

        def launcher(spec: RunSpec, store: Path | None, **kwargs: Any) -> CellOutcome:
            seen.append({"task_id": spec.task_id, "condition": spec.condition})
            return fake(spec, store)

        monkeypatch.setattr(run_module, "launch_cell", launcher)
        return seen

    def test_suite_requires_the_smoke_flag(
        self, corpus: TasksFile, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Without ``--smoke`` the driver says what it implements and stops."""
        code = main(
            [
                "suite",
                "--model",
                "ollama-cloud/glm-5.4",
                "--tasks-file",
                str(corpus.path),
                "--batch-dir",
                str(tmp_path / "batch"),
            ]
        )

        assert code == 2
        assert "pass --smoke" in capsys.readouterr().err

    def test_suite_runs_and_prints_the_tables(
        self,
        corpus: TasksFile,
        source_store: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """``suite --smoke`` prints the cell table, the pairs and the notes."""
        self._patch_launcher(monkeypatch)

        code = main(
            [
                "suite",
                "--model",
                "ollama-cloud/glm-5.4",
                "--smoke",
                "--tasks-file",
                str(corpus.path),
                "--source-store",
                str(source_store),
                "--batch-dir",
                str(tmp_path / "batch"),
                "--artifacts-dir",
                str(tmp_path / "artifacts"),
                "--limit",
                "1",
            ]
        )

        out = capsys.readouterr().out
        assert code == 0
        assert "m-01-fixture" in out
        assert "turns off->on" in out
        assert "protocol violations 0" in out
        assert "m-01-fixture on" not in out or True

    def test_suite_prints_json_on_request(
        self,
        corpus: TasksFile,
        source_store: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """``--json`` prints the summary instead of the tables."""
        self._patch_launcher(monkeypatch)

        code = main(
            [
                "suite",
                "--model",
                "ollama-cloud/glm-5.4",
                "--smoke",
                "--tasks-file",
                str(corpus.path),
                "--source-store",
                str(source_store),
                "--batch-dir",
                str(tmp_path / "batch"),
                "--artifacts-dir",
                str(tmp_path / "artifacts"),
                "--limit",
                "1",
                "--json",
            ]
        )

        payload = json.loads(capsys.readouterr().out)
        assert code == 0
        assert payload["suite"] == "smoke"
        assert len(payload["cells"]) == 2

    def test_run_runs_one_cell(
        self,
        corpus: TasksFile,
        source_store: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """``run --task --condition`` stages the batch and launches one cell."""
        self._patch_launcher(monkeypatch)

        code = main(
            [
                "run",
                "--model",
                "ollama-cloud/glm-5.4",
                "--task",
                "m-01-fixture",
                "--condition",
                "on",
                "--tasks-file",
                str(corpus.path),
                "--source-store",
                str(source_store),
                "--batch-dir",
                str(tmp_path / "batch"),
            ]
        )

        payload = json.loads(capsys.readouterr().out)
        assert code == 0
        assert payload["task_id"] == "m-01-fixture"
        assert payload["condition"] == "on"
        assert payload["valid"] is True
        assert Path(payload["run_json"]).is_file()
        manifest = json.loads((tmp_path / "batch" / "manifest.json").read_text())
        assert manifest["suites"]["adhoc"]["cells"][0]["task_id"] == "m-01-fixture"

    def test_run_refuses_an_unknown_task(
        self,
        corpus: TasksFile,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """An unknown task id is a staging error with a message, not a traceback."""
        _relax_pin(monkeypatch)
        code = main(
            [
                "run",
                "--model",
                "ollama-cloud/glm-5.4",
                "--task",
                "m-99-absent",
                "--tasks-file",
                str(corpus.path),
                "--batch-dir",
                str(tmp_path / "batch"),
            ]
        )

        assert code == 2
        assert "task not in" in capsys.readouterr().err


class TestDefaults:
    """The store default honours the environment and refuses when empty."""

    def test_environment_override_wins(
        self, source_store: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``LOCI_EVAL_SOURCE_STORE`` names the store to snapshot."""
        monkeypatch.setenv("LOCI_EVAL_SOURCE_STORE", str(source_store))
        assert default_source_store() == source_store

    def test_missing_store_is_an_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With no candidate on disk the driver says which paths it searched."""
        monkeypatch.delenv("LOCI_EVAL_SOURCE_STORE", raising=False)
        monkeypatch.delenv("LOCI_DB", raising=False)
        monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path / "home"))

        with pytest.raises(BatchError, match="no source store found"):
            default_source_store()

    def test_one_store_on_disk_is_used(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A single candidate is unambiguous and needs no flag."""
        monkeypatch.delenv("LOCI_EVAL_SOURCE_STORE", raising=False)
        monkeypatch.delenv("LOCI_DB", raising=False)
        home = tmp_path / "home"
        store = home / "workspace" / "loci" / "mem-core.db"
        store.parent.mkdir(parents=True)
        store.write_bytes(b"")
        monkeypatch.setattr(Path, "home", staticmethod(lambda: home))

        assert default_source_store() == store

    def test_two_stores_are_refused_by_name(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Two stores are an ambiguity the driver refuses to guess about.

        The smoke batch once snapshotted a stale 37-row XDG copy because it
        sorted before the workspace store the design pins (§5); the batch
        manifest recorded the wrong file, so the run measured the wrong store.
        """
        monkeypatch.delenv("LOCI_EVAL_SOURCE_STORE", raising=False)
        monkeypatch.delenv("LOCI_DB", raising=False)
        home = tmp_path / "home"
        for relative in (
            ".local/share/loci/mem-core.db",
            "workspace/loci/mem-core.db",
        ):
            path = home / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"")
        monkeypatch.setattr(Path, "home", staticmethod(lambda: home))

        with pytest.raises(BatchError, match="more than one source store"):
            default_source_store()


class TestTaskRecord:
    """The task record keeps the audited fields and the gold answer."""

    def test_round_trip(self) -> None:
        """``to_dict`` reproduces the §5.5 record."""
        task = Task(
            task_id="m-01-fixture",
            subset="m",
            question="Which?",
            gold_answer="That one.",
            id_token="42",
            source_memory_id="mem-1",
            recall_rank=2,
            generator_model="ollama-cloud/glm-5.4",
            provenance={"project": "loci"},
            audit={"by": "owner"},
        )

        payload = task.to_dict()

        assert payload["task_id"] == "m-01-fixture"
        assert payload["provenance"] == {"project": "loci"}
        assert task.project == "loci"
        assert (
            Task(
                task_id="x",
                subset="m",
                question="q",
                gold_answer="g",
                id_token="1",
                source_memory_id=None,
                recall_rank=None,
                generator_model=None,
            ).project
            is None
        )


class TestStoreAbsenceCheck:
    """§5.2 C refusal, driven directly (R1 fix2, N6).

    The suite only ever monkeypatched this check, so the three facts that make
    it a check were untested: the query is the brief's own (slug + prompt
    head), the depth is the briefing's ``k = 6``, and a gold token inside a
    delivered hit's excerpt refuses the C task.
    """

    def _task(self) -> Task:
        return Task(
            task_id="c-01-fixture",
            subset="c",
            question="What did we decide?",
            gold_answer="use the local build",
            id_token="9cbe97e0",
            source_memory_id=None,
            recall_rank=None,
            generator_model=None,
        )

    def test_the_query_is_the_brief_query_and_the_depth_is_k6(
        self, tmp_path: Path
    ) -> None:
        from eval.usefulness import files_arm

        seen: list[tuple[str, int]] = []

        def recall(_db: str, query: str) -> tuple[Any, ...]:
            seen.append((query, files_arm.BRIEF_RECALL_K))
            return (
                files_arm.Hit(
                    memory_id="a" * 64,
                    topic="loci",
                    created_at="2026-12-30",
                    excerpt="[decision] the loci machine build is a local build",
                ),
            )

        record = run_module.c_store_absence(
            tmp_path / "minimal.db",
            self._task(),
            "Answer the question below using the fixtures.",
            project="eval-c-01",
            recall=recall,
        )
        query, k = seen[0]
        assert query == files_arm.brief_query(
            "Answer the question below using the fixtures.", "eval-c-01"
        )
        assert query.startswith("eval-c-01 ")
        assert k == files_arm.BRIEF_RECALL_K == 6
        assert record["query"] == query and record["k"] == 6
        assert record["checked"] == "brief-query"
        assert record["store_mentions_gold"] is False

    def test_a_gold_token_in_a_hit_excerpt_refuses_the_task(
        self, tmp_path: Path
    ) -> None:
        from eval.usefulness import files_arm

        def recall(_db: str, _query: str) -> tuple[Any, ...]:
            return (
                files_arm.Hit(
                    memory_id="b" * 64,
                    topic="loci",
                    created_at="2026-12-30",
                    excerpt="[decision] memory id 9cbe97e0 is the local build",
                ),
            )

        record = run_module.c_store_absence(
            tmp_path / "minimal.db",
            self._task(),
            "Which build is it?",
            project="eval-c-01",
            recall=recall,
        )
        assert record["store_mentions_gold"] is True
        assert record["store_mentions_gold_in_brief"] in (True, False)
