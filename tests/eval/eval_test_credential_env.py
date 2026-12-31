"""Tests for the R3 credential fix (G4) and the artifact redaction.

Gate: the provider key never lands in a file the run's agent can read.  The
launcher passes it to ``pi`` in ``OLLAMA_API_KEY`` (the variable
``pi-ollama-cloud`` registers its provider with) and stages a per-run home
whose ``auth.json``/``models.json`` hold no literal key; the post-run scan keeps
the key *shape* hard, so a value that reaches a transcript still invalidates
the cell.  :mod:`eval.usefulness.redact` rewrites the artifacts that already
hold the value and counts them by class.

No test starts a container, calls a model or reads the network: the agent
command is a fake executor writing a synthetic event stream and session file,
as in ``eval_test_launcher_pi.py``.
"""

from __future__ import annotations

import json
import os
import sqlite3
import stat
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from eval.usefulness import redact as redact_module
from eval.usefulness.launchers import pi as launcher
from eval.usefulness.launchers.pi import (
    HARD_VIOLATION_CODES,
    ISOLATION_UNENFORCED,
    OLLAMA_KEY_PATTERN,
    PROVIDER_KEY_ENV,
    REDACTED_MARK,
    VIOLATION_CREDENTIAL,
    ExecOutcome,
    ExecRequest,
    RunSpec,
    StreamTally,
    launch,
    prepare,
    violation_class,
)

#: A key in the Ollama Cloud shape: 32 hex characters, a dot, 24 base62.
KEY = "36f0" + "a" * 28 + "." + "Zx9" * 8
#: A second, differently shaped credential the owner's auth.json may hold.
OTHER_KEY = "ghp_" + "Q" * 36
T0 = "2026-12-30T16:00:00.000Z"
T1 = "2026-12-30T16:00:01.000Z"


def agent_dir(tmp_path: Path, *, models_cloud: bool = False) -> Path:
    """Return an owner agent directory whose auth.json holds a live key."""
    home = tmp_path / "owner-agent"
    home.mkdir(parents=True, exist_ok=True)
    package = home / launcher.PROVIDER_PACKAGE
    package.mkdir(parents=True)
    (package / "package.json").write_text(
        '{"name": "pi-ollama-cloud"}', encoding="utf-8"
    )
    (package / "index.js").write_text(
        "const key = process.env.OLLAMA_API_KEY;\n", encoding="utf-8"
    )
    (home / "auth.json").write_text(
        json.dumps(
            {
                "ollama-cloud": {"type": "api_key", "key": KEY},
                "github": {"type": "api_key", "key": OTHER_KEY},
            }
        ),
        encoding="utf-8",
    )
    (home / "auth.json").chmod(0o600)
    providers: dict[str, Any] = {
        "Lemonade": {"apiKey": "local-key", "models": []},
    }
    if models_cloud:
        providers["ollama-cloud"] = {"apiKey": KEY, "models": []}
    (home / "models.json").write_text(
        json.dumps({"providers": providers}), encoding="utf-8"
    )
    (home / "models-store.json").write_text(
        json.dumps({"ollama-cloud": {"models": [{"id": "glm-5.4"}]}}),
        encoding="utf-8",
    )
    return home


def store_source(tmp_path: Path) -> Path:
    """Return a throwaway store with one memory."""
    path = tmp_path / "source" / "mem-core.db"
    path.parent.mkdir(parents=True)
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE memories (memory_id TEXT, project TEXT, topic_id TEXT,"
        " content TEXT, created_at TEXT)"
    )
    conn.execute(
        "INSERT INTO memories VALUES ("
        "'mem-1', 'mem-core', 't', '[decision] x', '2026-12-01')"
    )
    conn.commit()
    conn.close()
    return path


def staged(tmp_path: Path, *, models_cloud: bool = False) -> Any:
    """Return a prepared OFF run in the unenforced mode."""
    spec = RunSpec(
        model="ollama-cloud/glm-5.4",
        task_id="Smoke_0",
        condition="off",
        prompt="Reply with exactly one word: PONG",
        run_dir=tmp_path / "runs" / "cell",
        isolation=ISOLATION_UNENFORCED,
    )
    return prepare(
        spec,
        agent_dir=agent_dir(tmp_path, models_cloud=models_cloud),
        store_source=store_source(tmp_path),
        loci_command="/usr/local/bin/loci",
    )


def fake_executor(
    final_text: str = "Answer: PONG",
) -> Callable[[ExecRequest], ExecOutcome]:
    """Return an executor that writes an event stream and one session file."""

    def run(request: ExecRequest) -> ExecOutcome:
        stream = [
            {"type": "agent_start"},
            {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": final_text}],
                },
            },
            {"type": "agent_end", "willRetry": False},
            {"type": "agent_settled"},
        ]
        lines = b"".join(json.dumps(event).encode() + b"\n" for event in stream)
        request.stdout.write_bytes(lines)
        tally = StreamTally()
        for line in lines.splitlines(keepends=True):
            tally.feed(line)
        entries = [
            {
                "type": "message",
                "id": "u1",
                "parentId": None,
                "timestamp": T0,
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": "the task"}],
                },
            },
            {
                "type": "message",
                "id": "a1",
                "parentId": "u1",
                "timestamp": T1,
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": final_text}],
                    "stopReason": "stop",
                    "usage": {"input": 10, "output": 3, "cacheRead": 0},
                    "model": "glm-5.4",
                    "provider": "ollama-cloud",
                },
            },
        ]
        sessions = request.stdout.parent.parent / "sessions"
        sessions.mkdir(parents=True, exist_ok=True)
        (sessions / "one.jsonl").write_text(
            "".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8"
        )
        return ExecOutcome(0, False, False, 0.5, tally)

    return run


# ---------------------------------------------------------------------------
# The key travels in the environment, never in a staged file
# ---------------------------------------------------------------------------


def test_the_key_lives_only_in_the_run_home_auth_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Owner decision: the key is in ``home/auth.json`` and nowhere else.

    Every other delivery path was measured: an ``OLLAMA_API_KEY`` variable is
    readable from the agent's ``bash`` tool (smoke r3-smoke leaked it), and a
    launcher-side proxy cannot be reached while ``pi-ollama-cloud`` registers its
    own provider (smoke r3-smoke3 got a 401 from ollama.com).  So the run's own
    provider key stays in the home's ``auth.json``, a second provider's key is
    stripped, and neither ``models.json`` nor the catalog nor the environment
    carries any of them.
    """
    monkeypatch.delenv(PROVIDER_KEY_ENV, raising=False)
    prepared = staged(tmp_path)
    home = prepared.paths.home
    document = json.loads((home / "auth.json").read_text(encoding="utf-8"))
    assert document["ollama-cloud"]["key"] == KEY
    assert "github" not in document
    for name in prepared.copied:
        if name == "auth.json":
            continue
        data = (home / name).read_bytes()
        assert KEY.encode() not in data, name
        assert OTHER_KEY.encode() not in data, name
        assert not OLLAMA_KEY_PATTERN.search(data), name
    assert prepared.key_source == "auth.json"
    assert KEY not in json.dumps(prepared.env_delta)
    assert PROVIDER_KEY_ENV not in prepared.env_delta
    assert any(note.startswith("auth.json:github") for note in prepared.sanitized)


def test_the_staged_models_json_names_the_key_as_an_env_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(PROVIDER_KEY_ENV, raising=False)
    prepared = staged(tmp_path, models_cloud=True)
    document = json.loads(
        (prepared.paths.home / "models.json").read_text(encoding="utf-8")
    )
    assert document["providers"]["ollama-cloud"]["apiKey"] == f"${PROVIDER_KEY_ENV}"
    assert document["providers"]["Lemonade"]["apiKey"] == "local-key"
    assert f"models.json:ollama-cloud.apiKey->${PROVIDER_KEY_ENV}" in prepared.sanitized


def test_the_model_catalog_cannot_carry_the_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(PROVIDER_KEY_ENV, raising=False)
    owner = agent_dir(tmp_path)
    (owner / "models-store.json").write_text(
        json.dumps({"ollama-cloud": {"models": [{"id": "glm-5.4", "note": KEY}]}}),
        encoding="utf-8",
    )
    spec = RunSpec(
        model="ollama-cloud/glm-5.4",
        task_id="Smoke_0",
        condition="off",
        prompt="Reply with exactly one word: PONG",
        run_dir=tmp_path / "runs" / "cell",
        isolation=ISOLATION_UNENFORCED,
    )
    prepared = prepare(spec, agent_dir=owner, store_source=None, loci_command="loci")
    catalog = (prepared.paths.home / "models-store.json").read_text(encoding="utf-8")
    assert KEY not in catalog
    assert REDACTED_MARK in catalog


def test_an_exported_key_is_scanned_but_never_delivered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The operator's exported key joins the scan list; the run never gets it."""
    live = "b" * 32 + "." + "Qw7" * 8
    monkeypatch.setenv(PROVIDER_KEY_ENV, live)
    prepared = staged(tmp_path)
    assert prepared.key_source == "auth.json"
    assert prepared.credential_env == {}
    assert live.encode() in prepared.credential_secrets
    assert live.encode() not in (prepared.paths.home / "auth.json").read_bytes()
    assert PROVIDER_KEY_ENV not in prepared.env_delta


def test_the_credential_staging_refuses_a_literal_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(PROVIDER_KEY_ENV, raising=False)
    home = tmp_path / "home"
    home.mkdir()
    owner = tmp_path / "owner"
    owner.mkdir()
    (owner / "notes.txt").write_text(f"key={KEY}\n", encoding="utf-8")
    with pytest.raises(launcher.LaunchRefusedError) as caught:
        launcher.stage_credential_files(owner, home, ("notes.txt",), [KEY.encode()])
    assert "literal key" in str(caught.value)
    assert KEY not in str(caught.value)


def test_the_run_json_never_holds_the_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(PROVIDER_KEY_ENV, raising=False)
    prepared = staged(tmp_path)
    result = launch(prepared, executor=fake_executor())
    text = result.run_json_path.read_text(encoding="utf-8")
    assert KEY not in text
    section = result.run_json["credential_key"]
    assert section["env"] == []
    assert section["source"] == "auth.json"
    assert section["in_files"] == ["home/auth.json"]
    assert section["in_environment"] is False
    assert result.run_json["env_delta"].get(PROVIDER_KEY_ENV) is None


def test_the_child_process_environment_carries_no_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run's own environment is readable from its ``bash`` tool (R3 smoke).

    The first R3 attempt put ``OLLAMA_API_KEY`` there and an agent that ran
    ``env`` echoed the key into its transcript, so the variable is gone: the
    key reaches ``pi`` through the home's ``auth.json`` only.
    """
    monkeypatch.delenv(PROVIDER_KEY_ENV, raising=False)
    prepared = staged(tmp_path)
    seen: dict[str, str] = {}

    def run(request: ExecRequest) -> ExecOutcome:
        assert request.env is not None
        seen.update(request.env)
        return fake_executor()(request)

    launch(prepared, executor=run)
    assert PROVIDER_KEY_ENV not in seen
    assert KEY not in json.dumps(seen)


def test_a_transcript_that_quotes_the_key_is_still_a_hard_violation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(PROVIDER_KEY_ENV, raising=False)
    prepared = staged(tmp_path)
    result = launch(prepared, executor=fake_executor(final_text=f"the key is {KEY}"))
    codes = [str(item["code"]) for item in result.violations]
    assert VIOLATION_CREDENTIAL in codes
    assert VIOLATION_CREDENTIAL in HARD_VIOLATION_CODES
    assert violation_class(VIOLATION_CREDENTIAL) == "hard"


def test_the_scan_is_hard_on_the_key_shape_alone(tmp_path: Path) -> None:
    root = tmp_path / "run"
    (root / "sessions").mkdir(parents=True)
    (root / "sessions" / "one.jsonl").write_text(
        json.dumps({"text": f"echo {KEY}"}) + "\n", encoding="utf-8"
    )
    assert OLLAMA_KEY_PATTERN.search(KEY.encode()) is not None
    found = launcher.credential_scan({"sessions": root / "sessions"}, secrets=[])
    assert [hit["kind"] for hit in found.hits] == ["token:ollama_api_key"]
    assert found.hits[0]["path"] == "sessions/one.jsonl"


# ---------------------------------------------------------------------------
# Redaction of the artifacts that already hold the value
# ---------------------------------------------------------------------------


def redaction_tree(root: Path) -> Path:
    """Return a batch-like tree holding the key in three artifact classes."""
    base = root / "batches" / "pilot-core"
    sessions = base / "runs" / "ollama-cloud_glm-5.4" / "m-01" / "on" / "1"
    (sessions / "sessions").mkdir(parents=True)
    (sessions / "out").mkdir(parents=True)
    (sessions / "home").mkdir(parents=True)
    (sessions / "sessions" / "one.jsonl").write_text(
        json.dumps({"type": "message", "text": f"pasted {KEY}"}) + "\n",
        encoding="utf-8",
    )
    (sessions / "out" / "events.jsonl").write_text(
        json.dumps({"type": "message_end", "text": KEY}) + "\n", encoding="utf-8"
    )
    (sessions / "home" / "auth.json").write_text(
        json.dumps({"ollama-cloud": {"type": "api_key", "key": KEY}}),
        encoding="utf-8",
    )
    (sessions / "home" / "auth.json").chmod(0o600)
    (base / "manifest.json").write_text('{"batch": "pilot-core"}', encoding="utf-8")
    return base


def test_a_key_shape_in_transcript_is_redacted_and_counted(tmp_path: Path) -> None:
    base = redaction_tree(tmp_path)
    shape_only = "c" * 32 + "." + "Aa1" * 8
    session = base / "runs/ollama-cloud_glm-5.4/m-01/on/1/sessions/one.jsonl"
    session.write_text(
        json.dumps({"text": f"shape {shape_only}"}) + "\n", encoding="utf-8"
    )
    report = redact_module.redact_roots([base], [KEY.encode()], apply=True)
    assert report.applied is True
    assert report.files_redacted == 3
    assert report.by_class == {"credential_file": 1, "output": 1, "transcript": 1}
    assert report.literal_hits == 2 and report.shape_hits == 1
    assert report.occurrences == 3
    for path in (
        session,
        base / "runs/ollama-cloud_glm-5.4/m-01/on/1/out/events.jsonl",
    ):
        text = path.read_text(encoding="utf-8")
        assert REDACTED_MARK in text
        assert KEY not in text and shape_only not in text
    auth = base / "runs/ollama-cloud_glm-5.4/m-01/on/1/home/auth.json"
    assert KEY not in auth.read_text(encoding="utf-8")
    assert stat.S_IMODE(auth.stat().st_mode) == 0o600
    # the redacted transcript is still one JSON object per line
    for line in session.read_text(encoding="utf-8").splitlines():
        assert isinstance(json.loads(line), dict)
    # a second pass finds nothing
    again = redact_module.redact_roots([base], [KEY.encode()], apply=True)
    assert again.files_redacted == 0 and again.occurrences == 0


def test_a_dry_run_counts_without_changing_a_file(tmp_path: Path) -> None:
    base = redaction_tree(tmp_path)
    report = redact_module.redact_roots([base], [KEY.encode()], apply=False)
    assert report.files_redacted == 3 and report.occurrences == 3
    assert report.applied is False
    session = base / "runs/ollama-cloud_glm-5.4/m-01/on/1/sessions/one.jsonl"
    assert KEY in session.read_text(encoding="utf-8")


def test_the_redaction_classifies_every_artifact_path() -> None:
    assert (
        redact_module.classify_artifact("runs/m/on/1/sessions/x.jsonl")
        == redact_module.CLASS_TRANSCRIPT
    )
    assert (
        redact_module.classify_artifact("runs/m/on/1/out/run.json")
        == redact_module.CLASS_OUTPUT
    )
    assert (
        redact_module.classify_artifact("runs/m/on/1/home/auth.json")
        == redact_module.CLASS_CREDENTIAL_FILE
    )
    assert redact_module.classify_artifact("manifest.json") == redact_module.CLASS_OTHER


def test_the_key_list_comes_from_auth_json_and_the_environment(
    tmp_path: Path,
) -> None:
    owner = agent_dir(tmp_path)
    literals = redact_module.key_secrets(owner, environ={})
    assert KEY.encode() in literals and OTHER_KEY.encode() in literals
    live = "d" * 32 + "." + "Bb2" * 8
    with_env = redact_module.key_secrets(owner, environ={PROVIDER_KEY_ENV: live})
    assert live.encode() in with_env


def test_the_rotation_step_is_reported_not_performed() -> None:
    assert "ollama.com" in redact_module.ROTATION_RECOMMENDATION
    assert "no cloud-key rotation command" in redact_module.ROTATION_RECOMMENDATION
    assert KEY not in redact_module.ROTATION_RECOMMENDATION


def test_the_launcher_secret_list_includes_the_env_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    live = "e" * 32 + "." + "Cc3" * 8
    monkeypatch.setenv(PROVIDER_KEY_ENV, live)
    prepared = staged(tmp_path)
    assert live.encode() in prepared.credential_secrets
    # nothing else in the staged home holds it, and the key shape is not there
    for name in prepared.copied:
        assert live.encode() not in (prepared.paths.home / name).read_bytes()
    assert os.path.lexists(prepared.paths.home / "auth.json")
