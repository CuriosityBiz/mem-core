"""End-to-end tests for the mem-core CLI.

Tests every command against a tmp_path-backed store with --provider fake.
Verifies exception translation, deferred commands (exit 2), help text,
and the version command.
"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import os
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from mem_cli import app
from mem_cli import cli as cli_module
from mem_cli.cli import _build_provider
from mem_core.config import ClusterConfig, JudgePreset
from mem_core.storage.relational_store import RelationalStore
from mem_core.sync import layout
from mem_core.sync.engine import CycleReport
from mem_core.sync.judge.verdicts import DuplicateJudgePass
from mem_core.sync.pull import PullReport
from mem_core.sync.push import PushReport
from mem_core.sync.state import SyncState
from mem_core.sync.state import save as save_sync_state

runner = CliRunner()


# ---------------------------------------------------------------------------
# Optional-engine gate (house pattern: tests/mem_core/vector, test_wiring.py)
# ---------------------------------------------------------------------------


def _require_lance() -> None:
    """Skip without the extra; hard-fail in the required-extra Lance job.

    The default engines are sqlite-vec + FTS5 (plan §11, 2026-12-20), but
    single-copy embeddings (plan §10) make the shared Lance table the
    vector store of record under BOTH engine choices — the default CLI
    flow derives its vectors from Lance — so the exit-0 tests below still
    need the extra.  Without it the CLI reports the explicit
    mem-core[lancedb] error (exit 1), which these flows must not treat as
    a pass.
    """
    if importlib.util.find_spec("lancedb") is None:
        if os.environ.get("MEM_CORE_REQUIRE_LANCEDB") == "1":
            pytest.fail("LanceDB is required by this test job")
        pytest.skip("Install the lancedb extra to exercise the default backend")


@pytest.fixture()
def lance_installed() -> None:
    _require_lance()


# ---------------------------------------------------------------------------
# Fixture: JSONL transcript content
# ---------------------------------------------------------------------------

_JSONL_CONTENT: str = (
    '{"session": {"id": "sess-1"}, "role": "user", "timestamp": 1700000000000, '
    '"content": "How do I authenticate with the API?"}\n'
    '{"session": {"id": "sess-1"}, "role": "assistant", "timestamp": 1700000001000, '
    '"content": "You need to use an API key in the Authorization header."}\n'
    '{"session": {"id": "sess-1"}, "role": "user", "timestamp": 1700000002000, '
    '"content": "What is the best Python web framework?"}\n'
)


@pytest.fixture()
def transcript_file(tmp_path: Path) -> Path:
    """Write JSONL transcript content to a temp file and return its path."""
    path = tmp_path / "transcript.jsonl"
    path.write_text(_JSONL_CONTENT, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Version
# ---------------------------------------------------------------------------


def test_version() -> None:
    """The version command prints a version string."""
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.startswith("mem-core ")


# ---------------------------------------------------------------------------
# Help text for every command
# ---------------------------------------------------------------------------


def test_help_output() -> None:
    """The CLI --help flag produces output with all commands."""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "Local-first AI memory system" in result.stdout
    # Verify all 9 core commands appear (typer normalizes names)
    for cmd in [
        "ingest",
        "recall",
        "status",
        "forget",
        "sync",
        "sync-status",
        "re-embed",
        "export",
        "import",
    ]:
        assert cmd in result.stdout, f"Command '{cmd}' missing from --help"


def test_help_ingest() -> None:
    """ingest --help shows help text."""
    result = runner.invoke(app, ["ingest", "--help"])
    assert result.exit_code == 0
    assert "Ingest a transcript" in result.stdout


def test_help_recall() -> None:
    """recall --help shows help text."""
    result = runner.invoke(app, ["recall", "--help"])
    assert result.exit_code == 0
    assert "Search the mem-core" in result.stdout


def test_recall_as_of_help() -> None:
    """recall --help lists the temporal options --as-of and --as-known-at."""
    result = runner.invoke(app, ["recall", "--help"])
    assert result.exit_code == 0
    # CI runners color-force the rich console, which injects ANSI codes
    # inside hyphenated option names (--as-of -> --as-\x1b[..m of). Strip
    # ANSI so the assertion is render-stable across colored/plain consoles.
    plain = re.sub(r"\x1b\[[0-9;]*m", "", result.stdout)
    assert "--as-of" in plain
    assert "--as-known-at" in plain


def test_help_status() -> None:
    """status --help shows help text."""
    result = runner.invoke(app, ["status", "--help"])
    assert result.exit_code == 0
    assert "memory store statistics" in result.stdout


def test_help_forget() -> None:
    """forget --help shows help text."""
    result = runner.invoke(app, ["forget", "--help"])
    assert result.exit_code == 0
    assert "Permanently delete a memory" in result.stdout


def test_help_re_embed() -> None:
    """re-embed --help shows help text."""
    result = runner.invoke(app, ["re-embed", "--help"])
    assert result.exit_code == 0
    assert "Re-embed existing" in result.stdout


def test_help_export() -> None:
    """export --help shows help text."""
    result = runner.invoke(app, ["export", "--help"])
    assert result.exit_code == 0
    assert "Export memories" in result.stdout


def test_help_import() -> None:
    """import --help shows help text."""
    result = runner.invoke(app, ["import", "--help"])
    assert result.exit_code == 0
    assert "Import memories" in result.stdout


# ---------------------------------------------------------------------------
# Deferred commands (exit 2, specific message)
# ---------------------------------------------------------------------------


def test_export_deferred() -> None:
    """export exits 2 with pending message."""
    result = runner.invoke(app, ["export", "--db", "/tmp/x.db"])
    assert result.exit_code == 2
    assert "export core feature not yet available" in result.stdout


def test_import_deferred() -> None:
    """import exits 2 with pending message."""
    result = runner.invoke(app, ["import", "/tmp/x.data", "--db", "/tmp/x.db"])
    assert result.exit_code == 2
    assert "import core feature not yet available" in result.stdout


# ---------------------------------------------------------------------------
# Re-embed CLI e2e
# ---------------------------------------------------------------------------


def test_e2e_re_embed_fake(
    lance_installed: None, tmp_path: Path, transcript_file: Path
) -> None:
    """Re-embed with --provider fake on a tmp db works (exit 0)."""
    db_path = tmp_path / "mem-core.db"

    # -- ingest -----------------------------------------------------------
    result = runner.invoke(
        app,
        [
            "ingest",
            str(transcript_file),
            "--db",
            str(db_path),
            "--provider",
            "fake",
            "--project",
            "test",
        ],
    )
    assert result.exit_code == 0, f"ingest failed: {result.stdout}\n{result.stderr}"
    assert "ingested" in result.stdout

    # -- re-embed ---------------------------------------------------------
    result = runner.invoke(
        app,
        [
            "re-embed",
            "--db",
            str(db_path),
            "--provider",
            "fake",
            "--dim",
            "384",
        ],
    )
    assert result.exit_code == 0, f"re-embed failed: {result.stdout}\n{result.stderr}"
    assert "re-embed complete" in result.stdout
    assert "memories" in result.stdout


def test_e2e_re_embed_dim_change(
    lance_installed: None, tmp_path: Path, transcript_file: Path
) -> None:
    """Re-embed with different dimension works (exit 0)."""
    db_path = tmp_path / "mem-core.db"

    # -- ingest -----------------------------------------------------------
    result = runner.invoke(
        app,
        [
            "ingest",
            str(transcript_file),
            "--db",
            str(db_path),
            "--provider",
            "fake",
            "--project",
            "test",
        ],
    )
    assert result.exit_code == 0

    # -- re-embed with 256-dim fake ---------------------------------------
    result = runner.invoke(
        app,
        [
            "re-embed",
            "--db",
            str(db_path),
            "--provider",
            "fake",
            "--dim",
            "256",
        ],
    )
    assert result.exit_code == 0, f"re-embed failed: {result.stdout}\n{result.stderr}"
    assert "re-embed complete" in result.stdout


# ---------------------------------------------------------------------------
# Exception translation — no traceback leak
# ---------------------------------------------------------------------------


def test_ingest_bad_file_no_traceback(lance_installed: None, tmp_path: Path) -> None:
    """Ingesting a non-existent file prints error, exit 1, no traceback."""
    result = runner.invoke(
        app,
        [
            "ingest",
            "/no/such/file.jsonl",
            "--provider",
            "fake",
            "--db",
            str(tmp_path / "test.db"),
        ],
    )
    assert result.exit_code == 1
    assert "error:" in result.stdout or "error:" in result.stderr
    assert "Traceback" not in result.stdout
    assert "Traceback" not in result.stderr


# ---------------------------------------------------------------------------
# End-to-end: ingest → status → recall
# ---------------------------------------------------------------------------


def test_e2e_ingest_status_recall(
    lance_installed: None, tmp_path: Path, transcript_file: Path
) -> None:
    """Full pipeline: ingest a transcript, check status, then recall."""
    db_path = tmp_path / "mem-core.db"

    # -- ingest -----------------------------------------------------------
    result = runner.invoke(
        app,
        [
            "ingest",
            str(transcript_file),
            "--db",
            str(db_path),
            "--provider",
            "fake",
            "--project",
            "test",
        ],
    )
    assert result.exit_code == 0, f"ingest failed: {result.stdout}\n{result.stderr}"
    assert "ingested" in result.stdout
    assert "memories" in result.stdout
    assert str(db_path) in result.stdout

    # -- status -----------------------------------------------------------
    result = runner.invoke(
        app,
        ["status", "--db", str(db_path)],
    )
    assert result.exit_code == 0, f"status failed: {result.stdout}\n{result.stderr}"
    assert "memories:" in result.stdout
    assert "topics:" in result.stdout
    assert "strands:" in result.stdout
    assert str(db_path) in result.stdout
    assert "RelationalStore" in result.stdout
    # Should have at least 1 memory
    lines = result.stdout.strip().splitlines()
    mem_line = next(line for line in lines if line.startswith("memories:"))
    mem_count = int(mem_line.split(":")[1].strip())
    assert mem_count >= 1

    # -- recall -----------------------------------------------------------
    result = runner.invoke(
        app,
        [
            "recall",
            "authenticate",
            "--db",
            str(db_path),
            "--provider",
            "fake",
            "-k",
            "3",
        ],
    )
    assert result.exit_code == 0, f"recall failed: {result.stdout}\n{result.stderr}"
    # Hits printed as "rank. memory_id score=..."
    lines = result.stdout.strip().splitlines()
    assert len(lines) >= 1
    assert "1." in lines[0]
    assert "score=" in lines[0]


def test_e2e_recall_explain(
    lance_installed: None, tmp_path: Path, transcript_file: Path
) -> None:
    """Recall with --explain prints explanation lines."""
    db_path = tmp_path / "mem-core.db"

    runner.invoke(
        app,
        [
            "ingest",
            str(transcript_file),
            "--db",
            str(db_path),
            "--provider",
            "fake",
            "--project",
            "test",
        ],
    )

    result = runner.invoke(
        app,
        [
            "recall",
            "authenticate",
            "--db",
            str(db_path),
            "--provider",
            "fake",
            "--explain",
        ],
    )
    assert result.exit_code == 0
    assert "embedder:" in result.stdout
    assert "fused_order:" in result.stdout


def test_e2e_recall_no_matches(
    lance_installed: None, tmp_path: Path, transcript_file: Path
) -> None:
    """Recall that returns no hits prints nothing (no traceback)."""
    db_path = tmp_path / "mem-core.db"

    runner.invoke(
        app,
        [
            "ingest",
            str(transcript_file),
            "--db",
            str(db_path),
            "--provider",
            "fake",
            "--project",
            "test",
        ],
    )

    result = runner.invoke(
        app,
        [
            "recall",
            "zzzznonexistent",
            "--db",
            str(db_path),
            "--provider",
            "fake",
        ],
    )
    assert result.exit_code == 0
    assert "Traceback" not in result.stdout
    assert "Traceback" not in result.stderr


# ---------------------------------------------------------------------------
# End-to-end: forget (segment 3.16)
# ---------------------------------------------------------------------------


def _memories_count(db_path: Path) -> int:
    """The memories line of ``status`` as an int (test helper)."""
    result = runner.invoke(app, ["status", "--db", str(db_path)])
    assert result.exit_code == 0
    line = next(
        line for line in result.stdout.splitlines() if line.startswith("memories:")
    )
    return int(line.split(":")[1].strip())


def test_e2e_forget_removes_memory(
    lance_installed: None, tmp_path: Path, transcript_file: Path
) -> None:
    """Ingest → recall → forget the top hit → the id is gone from
    recall and the status count drops by one; an unknown id is a
    silent no-op with exit 0."""
    db_path = tmp_path / "mem-core.db"

    runner.invoke(
        app,
        [
            "ingest",
            str(transcript_file),
            "--db",
            str(db_path),
            "--provider",
            "fake",
            "--project",
            "test",
        ],
    )

    # -- recall: take the top hit's id from the CLI surface ----------------
    result = runner.invoke(
        app,
        [
            "recall",
            "authenticate",
            "--db",
            str(db_path),
            "--provider",
            "fake",
            "-k",
            "5",
        ],
    )
    assert result.exit_code == 0, f"recall failed: {result.stdout}\n{result.stderr}"
    first_line = result.stdout.strip().splitlines()[0]
    memory_id = first_line.split()[1]
    assert re.fullmatch(r"[0-9a-f]{64}", memory_id)
    before = _memories_count(db_path)

    # -- forget -------------------------------------------------------------
    result = runner.invoke(
        app,
        ["forget", memory_id, "--db", str(db_path), "--provider", "fake"],
    )
    assert result.exit_code == 0, f"forget failed: {result.stdout}\n{result.stderr}"
    assert memory_id in result.stdout
    assert "Traceback" not in result.stdout

    # -- status: the count dropped by exactly one --------------------------
    assert _memories_count(db_path) == before - 1

    # -- recall: the forgotten id no longer surfaces -----------------------
    result = runner.invoke(
        app,
        [
            "recall",
            "authenticate",
            "--db",
            str(db_path),
            "--provider",
            "fake",
            "-k",
            "5",
        ],
    )
    assert result.exit_code == 0
    assert memory_id not in result.stdout

    # -- unknown id: silent no-op, exit 0, nothing changes ------------------
    result = runner.invoke(
        app,
        ["forget", "0" * 64, "--db", str(db_path), "--provider", "fake"],
    )
    assert result.exit_code == 0
    assert "Traceback" not in result.stdout
    assert _memories_count(db_path) == before - 1


# ---------------------------------------------------------------------------
# _build_provider validation (N5)
# ---------------------------------------------------------------------------


def test_build_provider_rejects_unknown() -> None:
    """_build_provider raises ValueError for names other than config/fake —
    the same check the CLI commands apply, now covering every entrypoint."""
    with pytest.raises(ValueError, match="Unknown provider: 'bogus'"):
        _build_provider("bogus")


# ---------------------------------------------------------------------------
# Temporal recall e2e — as-of / as-known-at threading
# ---------------------------------------------------------------------------


def test_recall_as_of(
    lance_installed: None, tmp_path: Path, transcript_file: Path
) -> None:
    """--as-of reaches the recall port: result set differs inside vs outside
    the memory's event window, and the predicate is echoed with --explain."""
    db_path = tmp_path / "mem-core.db"

    ingest = runner.invoke(
        app,
        [
            "ingest",
            str(transcript_file),
            "--db",
            str(db_path),
            "--provider",
            "fake",
            "--project",
            "test",
        ],
    )
    assert ingest.exit_code == 0, f"ingest failed: {ingest.stdout}\n{ingest.stderr}"

    # Baseline recall (no temporal args) — grab the top hit's memory id.
    base = runner.invoke(
        app,
        ["recall", "authenticate", "--db", str(db_path), "--provider", "fake"],
    )
    assert base.exit_code == 0, f"baseline recall failed: {base.stdout}"
    hits = [ln for ln in base.stdout.strip().splitlines() if "score=" in ln]
    assert hits, f"baseline recall returned no hits: {base.stdout}"
    mem_id = hits[0].split(". ", 1)[1].split(" score=", 1)[0]

    # Patch the memory's event window via direct SQL (fixture isolation).
    store = RelationalStore(str(db_path))
    try:
        store._conn.execute(
            "UPDATE memories SET event_from = ?, event_to = ? WHERE memory_id = ?",
            ("2024-01-01T00:00:00+00:00", "2024-06-01T00:00:00+00:00", mem_id),
        )
        store._conn.commit()
    finally:
        store.close()

    # Inside the window: as_of=2024-03-01 keeps the memory.
    inside = runner.invoke(
        app,
        [
            "recall",
            "authenticate",
            "--db",
            str(db_path),
            "--provider",
            "fake",
            "--as-of",
            "2024-03-01T00:00:00+00:00",
            "--explain",
        ],
    )
    assert inside.exit_code == 0, f"inside recall failed: {inside.stdout}"
    assert mem_id in inside.stdout, f"expected hit inside window: {inside.stdout}"
    assert "event_time_predicate: as_of=2024-03-01T00:00:00+00:00" in inside.stdout

    # Outside the window: as_of=2024-09-01 drops the memory.
    outside = runner.invoke(
        app,
        [
            "recall",
            "authenticate",
            "--db",
            str(db_path),
            "--provider",
            "fake",
            "--as-of",
            "2024-09-01T00:00:00+00:00",
        ],
    )
    assert outside.exit_code == 0, f"outside recall failed: {outside.stdout}"
    assert mem_id not in outside.stdout, (
        f"expected patched memory filtered out: {outside.stdout}"
    )

    # No temporal args → same result set as baseline (no behavior change).
    after = runner.invoke(
        app,
        ["recall", "authenticate", "--db", str(db_path), "--provider", "fake"],
    )
    assert after.exit_code == 0
    assert [ln for ln in after.stdout.splitlines() if "score=" in ln] == hits


# ---------------------------------------------------------------------------
# Sync commands (3.11)
# ---------------------------------------------------------------------------


_HAS_GIT = shutil.which("git") is not None

_NEEDS_GIT = pytest.mark.skipif(
    not _HAS_GIT, reason="git executable not found; sync tests need real git"
)


def _git(*args: str, cwd: Path | None = None) -> str:
    """Run a real git command synchronously for fixture setup.

    Test-only fixture code may drive git directly; the adapters under
    test are the only things held to create_subprocess_exec.
    """
    result = subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    )
    return result.stdout


def _init_bare_remote(path: Path) -> Path:
    """Create a bare remote at *path* whose HEAD names the cluster branch."""
    _git("init", "--bare", "-b", "main", str(path))
    return path


def _seed_empty_commit(remote: Path, tmp_path: Path) -> str:
    """Push one empty commit to *remote* so a fetch has a ref to follow.

    The cluster layout needs no files for a first sync; an empty commit
    gives ``refs/heads/main`` a tip without planting memory files.
    """
    seed = tmp_path / "seed"
    _git("clone", "-q", str(remote), str(seed))
    _git("-C", str(seed), "config", "user.email", "t@example.invalid")
    _git("-C", str(seed), "config", "user.name", "t")
    _git("-C", str(seed), "commit", "-q", "--allow-empty", "-m", "seed")
    _git("-C", str(seed), "push", "-q", "origin", "HEAD:refs/heads/main")
    return _git("-C", str(seed), "rev-parse", "HEAD").strip()


@pytest.fixture()
def work_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Configure cluster 'work' at a local bare remote; no network.

    The CLI reads settings through ``mem_cli.cli.get_settings``; the
    fake keeps the cluster table deterministic (the cached real settings
    must not depend on the host's user config file).  Returns the
    remote's path — git tests initialise it themselves.
    """
    # Single-copy embeddings (plan §10, L5b): every sync flow builds a
    # store whose vector leg derives from the shared Lance table, so
    # the lancedb extra is required (the house _require_lance gate).
    _require_lance()
    remote = tmp_path / "remote.git"
    fake = SimpleNamespace(
        sync=SimpleNamespace(
            clusters={
                "work": ClusterConfig(
                    remote=str(remote), branch="main", projects=["default"]
                )
            },
            outbox_threshold=200,
            source_paths=False,
            judge=SimpleNamespace(enabled=False, active_preset=""),
        ),
        judge_presets={},
    )
    monkeypatch.setattr("mem_cli.cli.get_settings", lambda: fake)
    return remote


def _empty_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the CLI at a settings object with no clusters configured."""
    fake = SimpleNamespace(
        sync=SimpleNamespace(
            clusters={},
            outbox_threshold=200,
            source_paths=False,
            judge=SimpleNamespace(enabled=False, active_preset=""),
        ),
        judge_presets={},
    )
    monkeypatch.setattr("mem_cli.cli.get_settings", lambda: fake)


def test_help_sync() -> None:
    """sync --help lists every trigger flag."""
    result = runner.invoke(app, ["sync", "--help"])
    assert result.exit_code == 0
    # CI runners color-force the rich console (ANSI inside hyphenated
    # option names); strip ANSI so the assertion is render-stable.
    plain = re.sub(r"\x1b\[[0-9;]*m", "", result.stdout)
    assert "Sync a cluster" in plain
    for flag in [
        "--db",
        "--provider",
        "--dry-run",
        "--loop",
        "--interval",
        "--threshold",
    ]:
        assert flag in plain, f"{flag} missing from sync --help"


def test_help_sync_status() -> None:
    """sync-status --help shows help text."""
    result = runner.invoke(app, ["sync-status", "--help"])
    assert result.exit_code == 0
    assert "sync state" in result.stdout


def test_sync_unknown_cluster(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unknown cluster exits 1 in the handler's error style."""
    _empty_settings(monkeypatch)
    result = runner.invoke(app, ["sync", "nowhere"])
    assert result.exit_code == 1
    assert "error: unknown cluster: 'nowhere'" in result.stderr
    assert "Traceback" not in result.stderr


def test_sync_status_unknown_cluster(monkeypatch: pytest.MonkeyPatch) -> None:
    """sync-status rejects an unknown cluster in the same error style."""
    _empty_settings(monkeypatch)
    result = runner.invoke(app, ["sync-status", "nowhere"])
    assert result.exit_code == 1
    assert "error: unknown cluster: 'nowhere'" in result.stderr
    assert "Traceback" not in result.stderr


def test_sync_unopenable_db(work_settings: Path) -> None:
    """A --db whose parent cannot be opened exits 1 in the error style."""
    db_path = work_settings.parent / "no" / "such" / "dir" / "x.db"
    result = runner.invoke(
        app, ["sync", "work", "--db", str(db_path), "--provider", "fake"]
    )
    assert result.exit_code == 1
    assert "error:" in result.stderr
    assert "Traceback" not in result.stderr


def test_sync_dry_run_and_loop_rejected(work_settings: Path) -> None:
    """--dry-run with --loop is rejected (dry-run is a one-shot path)."""
    result = runner.invoke(
        app, ["sync", "work", "--dry-run", "--loop", "--provider", "fake"]
    )
    assert result.exit_code == 1
    assert "error: --dry-run cannot be combined with --loop" in result.stderr
    assert "Traceback" not in result.stderr


def test_sync_loop_passes_flags_and_defaults(
    work_settings: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--loop hands run_loop the flag values, defaulting to 15m/200."""
    captured: dict[str, object] = {}

    async def _fake_loop(
        runners: object, outbox: object, *, threshold: int, interval: float
    ) -> None:
        captured["runners"] = dict(runners)  # type: ignore[arg-type]
        captured["threshold"] = threshold
        captured["interval"] = interval

    monkeypatch.setattr("mem_cli.cli.run_loop", _fake_loop)
    monkeypatch.setattr(
        "mem_cli.cli._cluster_checkout", lambda name: tmp_path / "checkout"
    )

    explicit = runner.invoke(
        app,
        [
            "sync",
            "work",
            "--loop",
            "--interval",
            "5",
            "--threshold",
            "7",
            "--db",
            str(tmp_path / "explicit.db"),
            "--provider",
            "fake",
        ],
    )
    assert explicit.exit_code == 0, explicit.stdout + explicit.stderr
    assert set(captured["runners"]) == {"work"}  # type: ignore[union-attr]
    assert captured["threshold"] == 7
    assert captured["interval"] == 5.0

    defaulted = runner.invoke(
        app,
        [
            "sync",
            "work",
            "--loop",
            "--db",
            str(tmp_path / "default.db"),
            "--provider",
            "fake",
        ],
    )
    assert defaulted.exit_code == 0, defaulted.stdout + defaulted.stderr
    assert captured["threshold"] == 200  # settings sync.outbox_threshold
    assert captured["interval"] == 900.0  # parse_interval("15m")


def test_sync_loop_runner_calls_run_cycle(
    work_settings: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The loop's runner closure calls run_cycle with the wired args."""
    captured: dict[str, object] = {}

    async def _fake_loop(runners: dict, outbox: object, **kwargs: object) -> None:
        await runners["work"]()

    async def _fake_cycle(
        store: object,
        outbox: object,
        transport: object,
        files: object,
        cluster: object,
        **kwargs: object,
    ) -> CycleReport:
        captured["cluster"] = cluster
        captured["kwargs"] = kwargs
        return CycleReport(dry_run=True, planned_changes=1)

    monkeypatch.setattr("mem_cli.cli.run_loop", _fake_loop)
    monkeypatch.setattr("mem_cli.cli.run_cycle", _fake_cycle)
    monkeypatch.setattr(
        "mem_cli.cli._cluster_checkout", lambda name: tmp_path / "checkout"
    )
    monkeypatch.setattr(
        "mem_cli.cli._echo_cycle_report", lambda report: captured.update(echoed=report)
    )

    result = runner.invoke(
        app,
        [
            "sync",
            "work",
            "--loop",
            "--db",
            str(tmp_path / "runner.db"),
            "--provider",
            "fake",
        ],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    assert captured["kwargs"]["cluster_name"] == "work"  # type: ignore[index]
    assert captured["kwargs"]["checkout"] == tmp_path / "checkout"  # type: ignore[index]
    assert captured["kwargs"]["source_paths"] is False  # type: ignore[index]
    assert captured["kwargs"].get("dry_run", False) is False  # type: ignore[union-attr]
    assert isinstance(captured.get("echoed"), CycleReport)


# ---------------------------------------------------------------------------
# Stage J wiring — the sync.judge config reaches the cycle (audit gap 1)
# ---------------------------------------------------------------------------


def _forbidden_judge(*args: object, **kwargs: object) -> None:
    raise AssertionError("OpenAIJudge must not be constructed on this path")


def test_sync_judge_disabled_builds_no_judge(
    work_settings: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stage J off (the default): no judge object is constructed — the
    OpenAI adapter is poisoned, so any construction attempt fails the
    test — and run_cycle receives ``judge=None``."""
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        "mem_core.sync.judge.openai_judge.OpenAIJudge", _forbidden_judge
    )

    async def _fake_cycle(*args: object, **kwargs: object) -> CycleReport:
        captured["judge"] = kwargs.get("judge")
        return CycleReport(dry_run=True)

    monkeypatch.setattr("mem_cli.cli.run_cycle", _fake_cycle)
    monkeypatch.setattr(
        "mem_cli.cli._cluster_checkout", lambda name: tmp_path / "checkout"
    )

    result = runner.invoke(
        app,
        ["sync", "work", "--db", str(tmp_path / "judge.db"), "--provider", "fake"],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    assert captured["judge"] is None


def test_sync_judge_enabled_empty_preset_warns_and_runs_judge_free(
    work_settings: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Enabled but no active preset: a WARNING ("enabled but no
    preset"), a judge-free cycle, no crash (audit gap 1)."""
    fake = cli_module.get_settings()
    fake.sync.judge = SimpleNamespace(enabled=True, active_preset="")
    monkeypatch.setattr(
        "mem_core.sync.judge.openai_judge.OpenAIJudge", _forbidden_judge
    )
    captured: dict[str, object] = {}

    async def _fake_cycle(*args: object, **kwargs: object) -> CycleReport:
        captured["judge"] = kwargs.get("judge")
        return CycleReport(dry_run=True)

    monkeypatch.setattr("mem_cli.cli.run_cycle", _fake_cycle)
    monkeypatch.setattr(
        "mem_cli.cli._cluster_checkout", lambda name: tmp_path / "checkout"
    )

    with caplog.at_level(logging.WARNING):
        result = runner.invoke(
            app,
            [
                "sync",
                "work",
                "--db",
                str(tmp_path / "judge.db"),
                "--provider",
                "fake",
            ],
        )
    assert result.exit_code == 0, result.stdout + result.stderr
    assert captured["judge"] is None
    assert any("no active preset" in rec.getMessage() for rec in caplog.records)


def test_sync_judge_enabled_with_preset_builds_the_pass(
    work_settings: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enabled with a resolvable preset: the CLI constructs the OpenAI
    adapter from the preset, wraps it through the engine's
    ``build_judge_pass`` and hands the pass to ``run_cycle`` (audit gap
    1 — the single-shot path)."""
    fake = cli_module.get_settings()
    preset = JudgePreset(model_id="test-model", base_url="http://judge.invalid/v1")
    fake.sync.judge = SimpleNamespace(enabled=True, active_preset="test-preset")
    fake.judge_presets = {"test-preset": preset}
    constructed: list[object] = []

    class _SentinelJudge:
        def __init__(self, preset_arg: object) -> None:
            constructed.append(preset_arg)

    monkeypatch.setattr("mem_core.sync.judge.openai_judge.OpenAIJudge", _SentinelJudge)
    captured: dict[str, object] = {}

    async def _fake_cycle(*args: object, **kwargs: object) -> CycleReport:
        captured["judge"] = kwargs.get("judge")
        return CycleReport(dry_run=True)

    monkeypatch.setattr("mem_cli.cli.run_cycle", _fake_cycle)
    monkeypatch.setattr(
        "mem_cli.cli._cluster_checkout", lambda name: tmp_path / "checkout"
    )

    result = runner.invoke(
        app,
        ["sync", "work", "--db", str(tmp_path / "judge.db"), "--provider", "fake"],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    assert isinstance(captured["judge"], DuplicateJudgePass)
    assert constructed == [preset]


def test_sync_loop_passes_the_judge_pass(
    work_settings: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The loop runner closure carries the same judge pass (audit gap
    1 — the loop path, not only the one-shot path)."""
    fake = cli_module.get_settings()
    fake.sync.judge = SimpleNamespace(enabled=True, active_preset="test-preset")
    fake.judge_presets = {
        "test-preset": JudgePreset(
            model_id="test-model", base_url="http://judge.invalid/v1"
        )
    }

    class _SentinelJudge:
        def __init__(self, preset_arg: object) -> None:
            return None

    monkeypatch.setattr("mem_core.sync.judge.openai_judge.OpenAIJudge", _SentinelJudge)
    captured: dict[str, object] = {}

    async def _fake_loop(runners: dict, outbox: object, **kwargs: object) -> None:
        await runners["work"]()

    async def _fake_cycle(*args: object, **kwargs: object) -> CycleReport:
        captured["judge"] = kwargs.get("judge")
        return CycleReport(dry_run=True)

    monkeypatch.setattr("mem_cli.cli.run_loop", _fake_loop)
    monkeypatch.setattr("mem_cli.cli.run_cycle", _fake_cycle)
    monkeypatch.setattr(
        "mem_cli.cli._cluster_checkout", lambda name: tmp_path / "checkout"
    )

    result = runner.invoke(
        app,
        [
            "sync",
            "work",
            "--loop",
            "--db",
            str(tmp_path / "judge-loop.db"),
            "--provider",
            "fake",
        ],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    assert isinstance(captured["judge"], DuplicateJudgePass)


def test_sync_judge_enabled_unknown_preset_errors(
    work_settings: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enabled with an unresolvable preset name: the CLI's error exit
    (a config error surfaces to the caller, never a bare KeyError)."""
    fake = cli_module.get_settings()
    fake.sync.judge = SimpleNamespace(enabled=True, active_preset="missing")
    fake.judge_presets = {}
    monkeypatch.setattr(
        "mem_core.sync.judge.openai_judge.OpenAIJudge", _forbidden_judge
    )

    result = runner.invoke(
        app,
        ["sync", "work", "--db", str(tmp_path / "judge.db"), "--provider", "fake"],
    )
    assert result.exit_code == 1
    assert "error: unknown judge preset: 'missing'" in result.stderr
    assert "Traceback" not in result.stderr


def test_sync_status_first_run(
    work_settings: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No state file is a first run: every field prints as '-'."""
    checkout = tmp_path / "checkout"
    monkeypatch.setattr("mem_cli.cli._cluster_checkout", lambda name: checkout)
    result = runner.invoke(app, ["sync-status", "work"])
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "cluster: work" in result.stdout
    assert "last_synced_commit: -" in result.stdout
    assert "last_run: -" in result.stdout
    assert "exported_projects: -" in result.stdout


def test_sync_status_shows_state(
    work_settings: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A saved state file's fields print as ids/timestamps only."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    save_sync_state(
        checkout,
        SyncState(
            last_synced_commit="abc1234",
            last_run="2026-06-01T00:00:00+00:00",
            exported_projects=("proj-a", "proj-b"),
        ),
    )
    monkeypatch.setattr("mem_cli.cli._cluster_checkout", lambda name: checkout)
    result = runner.invoke(app, ["sync-status", "work"])
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "last_synced_commit: abc1234" in result.stdout
    assert "last_run: 2026-06-01T00:00:00+00:00" in result.stdout
    assert "exported_projects: proj-a, proj-b" in result.stdout


@_NEEDS_GIT
def test_sync_dry_run_errors_on_an_absent_checkout(
    work_settings: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--dry-run never clones (review fix): an absent checkout is a
    precondition error — exit 1 with the message, nothing materialised."""
    remote = _init_bare_remote(work_settings)
    _seed_empty_commit(remote, tmp_path)
    checkout = tmp_path / "checkout"
    monkeypatch.setattr("mem_cli.cli._cluster_checkout", lambda name: checkout)

    result = runner.invoke(
        app,
        [
            "sync",
            "work",
            "--dry-run",
            "--db",
            str(tmp_path / "mem-core.db"),
            "--provider",
            "fake",
        ],
    )
    assert result.exit_code == 1
    assert "dry-run requires an existing checkout" in result.stderr
    assert not (checkout / ".git").exists()  # nothing was cloned


@_NEEDS_GIT
def test_sync_dry_run_plans_against_an_existing_checkout(
    work_settings: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--dry-run refreshes an existing clone and plans, writing nothing."""
    remote = _init_bare_remote(work_settings)
    _seed_empty_commit(remote, tmp_path)
    checkout = tmp_path / "checkout"
    _git("clone", "-q", str(remote), str(checkout))
    _git("-C", str(checkout), "config", "user.email", "t@example.invalid")
    _git("-C", str(checkout), "config", "user.name", "t")
    monkeypatch.setattr("mem_cli.cli._cluster_checkout", lambda name: checkout)

    result = runner.invoke(
        app,
        [
            "sync",
            "work",
            "--dry-run",
            "--db",
            str(tmp_path / "mem-core.db"),
            "--provider",
            "fake",
        ],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "dry-run: planned_changes=" in result.stdout
    assert (checkout / ".git").exists()
    # Dry-run writes no state (the state file is a checkout sibling).
    assert not (tmp_path / "checkout.sync.json").exists()


@_NEEDS_GIT
def test_sync_push_e2e(
    work_settings: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    transcript_file: Path,
) -> None:
    """Ingest then sync: memories land in the remote, counts only."""
    remote = _init_bare_remote(work_settings)
    seed_sha = _seed_empty_commit(remote, tmp_path)

    # Pre-create the checkout with a git identity so the push can commit.
    checkout = tmp_path / "checkout"
    _git("clone", "-q", str(remote), str(checkout))
    _git("-C", str(checkout), "config", "user.email", "t@example.invalid")
    _git("-C", str(checkout), "config", "user.name", "t")
    monkeypatch.setattr("mem_cli.cli._cluster_checkout", lambda name: checkout)

    db_path = tmp_path / "mem-core.db"
    ingested = runner.invoke(
        app,
        ["ingest", str(transcript_file), "--db", str(db_path), "--provider", "fake"],
    )
    assert ingested.exit_code == 0, ingested.stdout + ingested.stderr

    result = runner.invoke(
        app, ["sync", "work", "--db", str(db_path), "--provider", "fake"]
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "committed=True" in result.stdout
    assert "pushed=True" in result.stdout

    # The remote advanced and the memories sit under their TOPIC
    # folders — layout v2 browses by topic, never by project
    # (plan v3 §2).
    assert _git("-C", str(remote), "rev-parse", "main").strip() != seed_sha
    memory_files = [
        path.relative_to(checkout).as_posix() for path in checkout.rglob("*.md")
    ]
    assert memory_files, "no memory files in cluster"
    store = RelationalStore(str(db_path))
    try:
        memories = asyncio.run(store.list_memories())
    finally:
        store.close()
    assert memories
    topic_slugs = {layout.slugify(mem.topic_id) or "memory" for mem in memories}
    # Every memory file sits under a topic folder — two to four
    # segments, the file name ``<64 hex>.md``.
    for rel in memory_files:
        parts = rel.split("/")
        assert 2 <= len(parts) <= 4, rel
        assert parts[0] in topic_slugs, rel
        assert re.fullmatch(r"[0-9a-f]{64}\.md", parts[-1]), rel
    # Each memory lies at the exact topic-folder path the layout
    # derives from its topic, category and sub-category.
    for mem in memories:
        rel = layout.memory_path(
            topic=mem.topic_id,
            category=mem.category,
            subcategory=mem.subcategory,
            memory_id=mem.memory_id,
        )
        assert (checkout / rel).is_file(), rel

    # Counts and ids only — never memory content (plan §3.4).
    assert "authenticate" not in result.stdout

    # A second sync: the rows are already acked, the push is a noop.
    again = runner.invoke(
        app, ["sync", "work", "--db", str(db_path), "--provider", "fake"]
    )
    assert again.exit_code == 0, again.stdout + again.stderr
    assert "noop=True" in again.stdout


@_NEEDS_GIT
def test_sync_e2e_delete_reaches_a_second_store(
    work_settings: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    transcript_file: Path,
) -> None:
    """The real-git end-to-end of plan v3 §3: a delete on one member
    reaches a second member at its next cycle — the file leaves the
    remote through the delete row's push, and the second store's pull
    forgets the memory through the deletion rule.  No tombstone is
    written anywhere; git history is the record."""
    remote = _init_bare_remote(work_settings)
    _seed_empty_commit(remote, tmp_path)

    # Member A: ingest, then sync the memories into the cluster.
    checkout_a = tmp_path / "checkout-a"
    _git("clone", "-q", str(remote), str(checkout_a))
    _git("-C", str(checkout_a), "config", "user.email", "t@example.invalid")
    _git("-C", str(checkout_a), "config", "user.name", "t")
    holder = {"checkout": checkout_a}
    monkeypatch.setattr(
        "mem_cli.cli._cluster_checkout", lambda name: holder["checkout"]
    )

    db_a = tmp_path / "a.db"
    ingested = runner.invoke(
        app,
        ["ingest", str(transcript_file), "--db", str(db_a), "--provider", "fake"],
    )
    assert ingested.exit_code == 0, ingested.stdout + ingested.stderr
    pushed = runner.invoke(
        app, ["sync", "work", "--db", str(db_a), "--provider", "fake"]
    )
    assert pushed.exit_code == 0, pushed.stdout + pushed.stderr
    assert "pushed=True" in pushed.stdout

    store_a = RelationalStore(str(db_a))
    try:
        memories = asyncio.run(store_a.list_memories())
    finally:
        store_a.close()
    assert memories

    # Member B: a second checkout and store, synced once — it pulls
    # the cluster's memories.
    checkout_b = tmp_path / "checkout-b"
    _git("clone", "-q", str(remote), str(checkout_b))
    _git("-C", str(checkout_b), "config", "user.email", "t@example.invalid")
    _git("-C", str(checkout_b), "config", "user.name", "t")
    holder["checkout"] = checkout_b
    db_b = tmp_path / "b.db"
    pulled = runner.invoke(
        app, ["sync", "work", "--db", str(db_b), "--provider", "fake"]
    )
    assert pulled.exit_code == 0, pulled.stdout + pulled.stderr
    store_b = RelationalStore(str(db_b))
    try:
        pulled_ids = {m.memory_id for m in asyncio.run(store_b.list_memories())}
    finally:
        store_b.close()
    assert pulled_ids == {m.memory_id for m in memories}

    # Member A forgets one memory (the delete row records first) and
    # syncs: the push removes the file from the cluster.
    holder["checkout"] = checkout_a
    deleted_id = memories[0].memory_id
    forgot = runner.invoke(
        app, ["forget", deleted_id, "--db", str(db_a), "--provider", "fake"]
    )
    assert forgot.exit_code == 0, forgot.stdout + forgot.stderr
    deleted = runner.invoke(
        app, ["sync", "work", "--db", str(db_a), "--provider", "fake"]
    )
    assert deleted.exit_code == 0, deleted.stdout + deleted.stderr
    assert "removed=1" in deleted.stdout
    remote_files = _git("-C", str(remote), "ls-tree", "-r", "--name-only", "main")
    assert deleted_id not in remote_files

    # Member B's next cycle pulls the deletion: the deletion rule
    # forgets the memory — no tombstone involved, git is the record.
    holder["checkout"] = checkout_b
    again = runner.invoke(
        app, ["sync", "work", "--db", str(db_b), "--provider", "fake"]
    )
    assert again.exit_code == 0, again.stdout + again.stderr
    assert "noop=True" in again.stdout
    store_b = RelationalStore(str(db_b))
    try:
        remaining = {m.memory_id for m in asyncio.run(store_b.list_memories())}
    finally:
        store_b.close()
    # The deleted memory is gone from B's store; the untouched
    # memories survived — the deletion took exactly one file.
    assert deleted_id not in remaining
    assert remaining == pulled_ids - {deleted_id}


@pytest.mark.parametrize(
    ("report", "expected_exit"),
    [
        # A push rejected after replays — the sync failed (review fix).
        (CycleReport(push=PushReport(committed=True, pushed=False, retries=2)), 2),
        # The judge pass failed.
        (CycleReport(judge_status="failed"), 2),
        # Cluster files were quarantined as invalid.
        (CycleReport(pull=PullReport(skipped_invalid=1)), 2),
        # A converged cycle — the empty plan is a success.
        (CycleReport(push=PushReport(noop=True)), 0),
        # Strays only, dropped — nothing was rejected, success.
        (CycleReport(push=PushReport(acknowledged=2)), 0),
        # A dry-run planned everything and ran nothing, success.
        (CycleReport(dry_run=True, planned_changes=3), 0),
    ],
)
def test_sync_exit_code_follows_the_report(
    work_settings: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    report: CycleReport,
    expected_exit: int,
) -> None:
    """The one-shot sync exits 2 exactly when the report says the sync
    failed (review fix): a push rejected after replays, a failed judge
    pass, or quarantined cluster files.  Scripts/CI can now detect a
    failed sync; a converged cycle stays exit 0."""

    async def _fake_cycle(*args: object, **kwargs: object) -> CycleReport:
        return report

    monkeypatch.setattr("mem_cli.cli.run_cycle", _fake_cycle)
    monkeypatch.setattr(
        "mem_cli.cli._cluster_checkout", lambda name: tmp_path / "checkout"
    )
    result = runner.invoke(
        app,
        ["sync", "work", "--db", str(tmp_path / "db"), "--provider", "fake"],
    )
    assert result.exit_code == expected_exit, result.stdout + result.stderr
