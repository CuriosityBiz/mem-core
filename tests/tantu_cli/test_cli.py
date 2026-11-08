"""End-to-end tests for the tantu CLI.

Tests every command against a tmp_path-backed store with --provider fake.
Verifies exception translation, deferred commands (exit 2), help text,
and the version command.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from tantu_cli import app
from tantu_cli.cli import _build_provider

runner = CliRunner()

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
    assert result.stdout.startswith("tantu ")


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
    assert "Search the tantu" in result.stdout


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


def test_e2e_re_embed_fake(tmp_path: Path, transcript_file: Path) -> None:
    """Re-embed with --provider fake on a tmp db works (exit 0)."""
    db_path = tmp_path / "tantu.db"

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


def test_e2e_re_embed_dim_change(tmp_path: Path, transcript_file: Path) -> None:
    """Re-embed with different dimension works (exit 0)."""
    db_path = tmp_path / "tantu.db"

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


def test_ingest_bad_file_no_traceback(tmp_path: Path) -> None:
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


def test_e2e_ingest_status_recall(tmp_path: Path, transcript_file: Path) -> None:
    """Full pipeline: ingest a transcript, check status, then recall."""
    db_path = tmp_path / "tantu.db"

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


def test_e2e_recall_explain(tmp_path: Path, transcript_file: Path) -> None:
    """Recall with --explain prints explanation lines."""
    db_path = tmp_path / "tantu.db"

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


def test_e2e_recall_no_matches(tmp_path: Path, transcript_file: Path) -> None:
    """Recall that returns no hits prints nothing (no traceback)."""
    db_path = tmp_path / "tantu.db"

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
