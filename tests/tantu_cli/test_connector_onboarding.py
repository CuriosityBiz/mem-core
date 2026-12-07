"""Exercise the user-facing onboarding commands through an actual MCP process."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from typer.testing import CliRunner

from tantu_cli import app


def test_init_and_doctor_complete_first_use(tmp_path: Path) -> None:
    """A generated configuration launches and verifies the complete memory loop."""

    def run(*arguments: str) -> subprocess.CompletedProcess[str]:
        # CliRunner's replaced stderr has no fileno(), which the actual MCP
        # child process needs. Exercise the installed command with real pipes.
        return subprocess.run(
            [sys.executable, "-m", "tantu_cli.connectors", *arguments],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=30,
        )

    config = tmp_path / "connector.yaml"
    created = run("init", "--output", str(config))
    assert created.returncode == 0, created.stdout + created.stderr
    config.write_text(
        config.read_text(encoding="utf-8")
        .replace('provider: "config"', 'provider: "fake"')
        .replace("allow_write: false", "allow_write: true"),
        encoding="utf-8",
    )
    checked = run("doctor", "--config", str(config), "--round-trip")
    assert checked.returncode == 0, checked.stdout + checked.stderr
    report = json.loads(checked.stdout)
    assert report["initialization"] == report["discovery"] == "passed"
    assert report["round_trip"] == "passed"
    assert report["hosted_client_verified"] is False
    assert (tmp_path / "tantu.db").is_file()
    # A second startup finds the first diagnostic memory, without another write.
    again = run("doctor", "--config", str(config))
    assert again.returncode == 0, again.stdout + again.stderr
    second = json.loads(again.stdout)
    assert second["status"]["memories"] == 1
    assert "test_memory_id" not in second


def test_doctor_failed_setup_is_actionable_and_masks_input(tmp_path: Path) -> None:
    """An invalid configuration exits unsuccessfully without leaking its values."""
    config = tmp_path / "invalid.yaml"
    config.write_text(
        "project: test\naccidental_secret: sensitive-fixture-value\n",
        encoding="utf-8",
    )
    result = CliRunner().invoke(app, ["connectors", "doctor", "--config", str(config)])
    assert result.exit_code == 1
    assert "Connection check failed" in result.output
    assert "YAML" in result.output
    assert "credentials" in result.output
    assert "sensitive-fixture-value" not in result.output
