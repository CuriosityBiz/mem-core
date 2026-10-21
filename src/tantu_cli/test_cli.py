"""Smoke test for the tantu CLI entry point."""

from typer.testing import CliRunner

from tantu_cli import app

runner = CliRunner()


def test_cli_help() -> None:
    """The CLI --help flag produces output."""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "Local-first AI memory system" in result.stdout


def test_cli_version() -> None:
    """The version command prints a version string."""
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.startswith("tantu ")


def test_cli_mem_stub() -> None:
    """The mem subcommand runs without error (stub)."""
    result = runner.invoke(app, ["mem", "test-memory"])
    assert result.exit_code == 0
    assert "creating memory: test-memory" in result.stdout
