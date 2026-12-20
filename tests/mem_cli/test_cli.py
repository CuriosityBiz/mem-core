"""End-to-end tests for the mem-core CLI.

Tests every command against a tmp_path-backed store with --provider fake.
Verifies exception translation, deferred commands (exit 2), help text,
and the version command.
"""

from __future__ import annotations

import importlib.util
import os
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mem_cli import app
from mem_cli.cli import _build_provider
from mem_core.storage.relational_store import RelationalStore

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
    # Verify all 6 core commands appear (typer normalizes names)
    for cmd in ["ingest", "recall", "status", "re-embed", "export", "import"]:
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
