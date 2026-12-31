"""Tests for :mod:`eval.usefulness.launchers.pi` — the B4 launcher.

Gate of segment B4 (plan §10, row B4): the per-run sandbox staging, the
launch command, the credential scan, the manifest invariance checks, the
transcript path scan, the isolation probe verdict and ``run.json``.  No
test starts a container, calls a model or reads the network: the agent
command is replaced by a fake executor that writes a synthetic event
stream and session file in the entry shapes of pi 1.6.0 (the same shapes
B3's tests use), and every store is a throwaway SQLite file.  The real
process runner (:func:`run_process`) is exercised with a local Python child
only, for its two caps.
"""

from __future__ import annotations

import itertools
import json
import os
import shutil
import sqlite3
import stat
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from eval.usefulness import loci_endpoint
from eval.usefulness.launchers import pi as launcher
from eval.usefulness.launchers.pi import (
    CREDENTIAL_ALLOW,
    DEFAULT_PROJECT_DENY,
    HARD_VIOLATION_CODES,
    HOME_NAME,
    ISOLATION_BWRAP,
    ISOLATION_CONTAINER,
    ISOLATION_UNENFORCED,
    MEMORY_TOOLS,
    OFF_TOOLS,
    OUT_NAME,
    PROVIDER_PACKAGE,
    SOFT_VIOLATION_CODES,
    STORE_NAME,
    VIOLATION_CLASS_HARD,
    VIOLATION_CLASS_OTHER,
    VIOLATION_CLASS_SOFT,
    VIOLATION_CREDENTIAL,
    VIOLATION_EVENTS,
    VIOLATION_FILES,
    VIOLATION_HOME,
    VIOLATION_OUTSIDE,
    VIOLATION_REFUSED,
    VIOLATION_SANDBOX,
    VIOLATION_STORE_ACCESS,
    VIOLATION_STORE_WRITE,
    VIOLATION_TRANSCRIPT,
    VIOLATION_WORKSPACE,
    BwrapSandbox,
    ContainerSandbox,
    ExecOutcome,
    ExecRequest,
    HostSandbox,
    RunSpec,
    StreamTally,
    checkout_allow,
    collect_secrets,
    credential_scan,
    env_delta,
    expected_problems,
    file_manifest,
    host_environment,
    invariance,
    launch,
    main,
    manifest_diff,
    mcp_config,
    new_run_dir,
    path_tokens,
    pi_command,
    prepare,
    probe_verdict,
    recipe_digest,
    resolve_isolation,
    resolve_token,
    run_cell,
    run_probe,
    run_process,
    sandbox_env,
    scan_transcript_paths,
    slug_for,
    take_snapshot,
    violation_class,
)

SECRET = "sk-" + "A1b2C3d4" * 5  # 43 chars, token-shaped, only ever in auth.json
OTHER_SECRET = "ghp_" + "Z" * 36
T0 = "2026-12-30T16:00:00.000Z"
T1 = "2026-12-30T16:00:01.000Z"
T2 = "2026-12-30T16:00:02.000Z"
Extension = "/opt/src/loci/extensions/orca-loci-memory"

Codes = Callable[[list[dict[str, Any]]], list[str]]


def codes_of(violations: list[dict[str, Any]]) -> list[str]:
    return [str(item["code"]) for item in violations]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def agent_dir(tmp_path: Path) -> Path:
    """Return an agent directory with the three credential files and the package."""
    home = tmp_path / "owner-agent"
    package = home / PROVIDER_PACKAGE
    package.mkdir(parents=True)
    (package / "package.json").write_text(
        '{"name": "pi-ollama-cloud"}', encoding="utf-8"
    )
    (package / "index.js").write_text(
        "const key = process.env.OLLAMA_API_KEY;\n", encoding="utf-8"
    )
    (home / "auth.json").write_text(
        json.dumps({"ollama-cloud": {"type": "api_key", "key": SECRET}}),
        encoding="utf-8",
    )
    (home / "auth.json").chmod(0o600)
    (home / "models.json").write_text(
        json.dumps({"providers": {"Lemonade": {"apiKey": "local-key", "models": []}}}),
        encoding="utf-8",
    )
    (home / "models-store.json").write_text(
        json.dumps({"ollama-cloud": {"models": [{"id": "glm-5.4"}], "checkedAt": 1}}),
        encoding="utf-8",
    )
    return home


def store_source(tmp_path: Path) -> Path:
    """Return a throwaway store with one memory (B1's fingerprint reads it)."""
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


def make_spec(tmp_path: Path, condition: str = "off", **overrides: Any) -> RunSpec:
    """Return a spec outside every checkout (a temp dir is not a work tree)."""
    base: dict[str, Any] = {
        "model": "ollama-cloud/glm-5.4",
        "task_id": "Smoke_0",
        "condition": condition,
        "prompt": "Reply with exactly one word: PONG",
        "run_dir": tmp_path / "runs" / "cell",
        "isolation": ISOLATION_UNENFORCED,
    }
    base.update(overrides)
    return RunSpec(**base)


def staged(
    tmp_path: Path, condition: str = "off", with_store: bool = True, **kw: Any
) -> Any:
    """Return a prepared run in the unenforced mode."""
    return prepare(
        make_spec(tmp_path, condition, **kw),
        agent_dir=agent_dir(tmp_path),
        store_source=store_source(tmp_path) if with_store else None,
        loci_command="/usr/local/bin/loci",
        extension_dir=Extension,
    )


def message(
    entry_id: str,
    parent: str | None,
    timestamp: str,
    role: str,
    content: list[dict[str, Any]],
    **extra: Any,
) -> dict[str, Any]:
    body: dict[str, Any] = {"role": role, "content": content}
    body.update(extra)
    return {
        "type": "message",
        "id": entry_id,
        "parentId": parent,
        "timestamp": timestamp,
        "message": body,
    }


def session_entries(
    calls: Sequence[tuple[str, dict[str, Any]]] | None = None,
    final: str = "Answer: PONG",
    brief_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Return a session in pi 1.6.0's entry shapes: user, tool calls, final answer."""
    entries: list[dict[str, Any]] = [
        {"type": "session", "version": 3, "id": "s0"},
        {
            "type": "model_change",
            "id": "mc",
            "parentId": None,
            "timestamp": T0,
            "provider": "ollama-cloud",
            "modelId": "glm-5.4",
        },
    ]
    parent: str | None = "mc"
    if brief_ids:
        entries.append(
            {
                "type": "custom_message",
                "id": "brief",
                "parentId": parent,
                "customType": "loci-memory-brief",
                "details": {"ids": brief_ids},
            }
        )
        parent = "brief"
    entries.append(
        message("u1", parent, T0, "user", [{"type": "text", "text": "the task"}])
    )
    parent = "u1"
    for index, (name, arguments) in enumerate(calls or []):
        call_id = f"c{index}"
        entries.append(
            message(
                f"a{index}",
                parent,
                T1,
                "assistant",
                [
                    {
                        "type": "toolCall",
                        "id": call_id,
                        "name": name,
                        "arguments": arguments,
                    }
                ],
                stopReason="toolUse",
                usage={"input": 100, "output": 5, "cacheRead": 0},
                model="glm-5.4",
                provider="ollama-cloud",
            )
        )
        entries.append(
            message(
                f"r{index}",
                f"a{index}",
                T1,
                "toolResult",
                [{"type": "text", "text": "ok"}],
                toolName=name,
                toolCallId=call_id,
                isError=False,
                durationMs=4,
            )
        )
        parent = f"r{index}"
    entries.append(
        message(
            "af",
            parent,
            T2,
            "assistant",
            [{"type": "text", "text": final}],
            stopReason="stop",
            usage={"input": 20, "output": 7, "cacheRead": 10},
            model="glm-5.4",
            provider="ollama-cloud",
        )
    )
    return entries


def events(n_assistant: int = 1) -> list[dict[str, Any]]:
    """Return a ``--mode json`` stream that ends in ``agent_end``/``agent_settled``."""
    stream: list[dict[str, Any]] = [{"type": "agent_start"}]
    for _ in range(n_assistant):
        stream.append(
            {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "x"}],
                },
            }
        )
    stream += [{"type": "agent_end", "willRetry": False}, {"type": "agent_settled"}]
    return stream


def fake_executor(
    stream: list[dict[str, Any]] | None = None,
    session: list[dict[str, Any]] | None = None,
    after: Callable[[Path], None] | None = None,
    exit_code: int = 0,
) -> Callable[[ExecRequest], ExecOutcome]:
    """Return an executor that writes the stream and the session, then exits."""
    stream = events() if stream is None else stream
    session = session_entries() if session is None else session

    def run(request: ExecRequest) -> ExecOutcome:
        lines = b"".join(json.dumps(event).encode() + b"\n" for event in stream)
        request.stdout.write_bytes(lines)
        tally = StreamTally()
        for line in lines.splitlines(keepends=True):
            tally.feed(line)
        sessions = request.stdout.parent.parent / "sessions"
        sessions.mkdir(parents=True, exist_ok=True)
        (sessions / "one.jsonl").write_text(
            "".join(json.dumps(entry) + "\n" for entry in session), encoding="utf-8"
        )
        if after is not None:
            after(request.stdout.parent.parent)
        return ExecOutcome(exit_code, False, False, 0.5, tally)

    return run


# ---------------------------------------------------------------------------
# Specs, slugs, run directories
# ---------------------------------------------------------------------------


def test_slug_for_lowercases_and_sanitizes() -> None:
    assert slug_for("M-01_Foo") == "eval-m-01-foo"
    with pytest.raises(ValueError):
        slug_for("!!!")


def test_new_run_dir_numbers_cells_and_validates_condition(tmp_path: Path) -> None:
    first = new_run_dir(tmp_path, "ollama-cloud/glm-5.4", "t1", "off")
    first.mkdir(parents=True)
    assert first.name == "1"
    assert first.parent.parent.parent.name == "ollama-cloud_glm-5.4"
    assert new_run_dir(tmp_path, "ollama-cloud/glm-5.4", "t1", "off").name == "2"
    with pytest.raises(ValueError):
        new_run_dir(tmp_path, "m", "t", "bogus")


def test_spec_validation_and_derived_fields() -> None:
    with pytest.raises(ValueError):
        RunSpec("m", "t", "sideways", "p", Path("/nonexistent/x"))
    with pytest.raises(ValueError):
        RunSpec("m", "t", "off", "p", Path("/nonexistent/x"), arm="nope")
    with pytest.raises(ValueError):
        RunSpec("m", "t", "off", "p", Path("/nonexistent/x"), workspace="history")
    with pytest.raises(ValueError):
        RunSpec("m", "t", "off", "  ", Path("/nonexistent/x"))
    bare = RunSpec(
        "glm-5.4", "t", "files", "p", Path("/nonexistent/x"), workspace="history"
    )
    assert bare.provider is None and bare.model_id == "glm-5.4"
    assert bare.slug == "eval-t" and bare.memory_off
    full = RunSpec("ollama-cloud/glm-5.4", "t", "on", "p", Path("/nonexistent/x"))
    assert (full.provider, full.model_id, full.memory_off) == (
        "ollama-cloud",
        "glm-5.4",
        False,
    )


# ---------------------------------------------------------------------------
# Staging (prepare)
# ---------------------------------------------------------------------------


def test_prepare_off_layout_copies_credentials_and_store(tmp_path: Path) -> None:
    prepared = staged(tmp_path)
    paths = prepared.paths
    for directory in (
        paths.cwd,
        paths.home / "skills",
        paths.home / "extensions",
        paths.sandbox_home / ".config",
        paths.sandbox_home / ".local" / "share",
        paths.state_dir,
        paths.sessions,
        paths.out,
    ):
        assert directory.is_dir(), directory
    settings = json.loads((paths.home / "settings.json").read_text(encoding="utf-8"))
    assert settings == {
        "extensions": [],
        "defaultProvider": "ollama-cloud",
        "defaultModel": "glm-5.4",
    }
    assert not (paths.home / "mcp.json").exists()
    assert prepared.copied == ("auth.json", "models.json", "models-store.json")
    assert stat.S_IMODE((paths.home / "auth.json").stat().st_mode) == 0o600
    assert (paths.home / PROVIDER_PACKAGE / "package.json").is_file()
    assert prepared.provider_package == str(paths.home / PROVIDER_PACKAGE)
    assert prepared.store_db == paths.store_dir / "mem-core.db"
    assert stat.S_IMODE(prepared.store_db.stat().st_mode) == 0o444
    assert prepared.extension_dir is None
    assert prepared.mode == ISOLATION_UNENFORCED and prepared.label == "unenforced"
    assert prepared.env_delta == {"PI_OFFLINE": "1", "PI_SKIP_VERSION_CHECK": "1"}
    assert prepared.sandbox_env["HOME"] == str(paths.sandbox_home)
    assert prepared.sandbox_env["PI_CODING_AGENT_DIR"] == str(paths.home)
    assert paths.slug == "eval-smoke-0" and paths.cwd.name == "eval-smoke-0"


def test_prepare_without_store_leaves_no_store_directory(tmp_path: Path) -> None:
    prepared = staged(tmp_path, with_store=False)
    assert prepared.store_db is None
    assert not prepared.paths.store_dir.exists()
    assert expected_problems(prepared) == []


def test_prepare_files_stages_a_read_only_history(tmp_path: Path) -> None:
    """The FILES arm's generated history is copied in read-only (§4.2, §4.4)."""
    staging = tmp_path / "arm" / "history"
    staging.mkdir(parents=True)
    (staging / "mem-1.txt").write_text("memory_id: mem-1\n", encoding="utf-8")
    prepared = staged(
        tmp_path,
        "files",
        with_store=False,
        workspace="history",
        history_source=str(staging),
    )
    target = prepared.paths.cwd / "history" / "mem-1.txt"

    assert target.is_file()
    assert target.stat().st_mode & 0o777 == 0o444
    assert prepared.store_db is None
    assert expected_problems(prepared) == []


def test_prepare_stages_a_sharded_history_tree(tmp_path: Path) -> None:
    """A sharded tier is staged with its buckets, read-only, paths preserved (R5).

    Above 10k rows the FILES arm shards its tree as ``history/<id[:2]>/<id>.txt``
    so that listing it does not become a context bomb; staging that tree must
    recurse and keep the relative path, or the run gets an empty pile.
    """
    staging = tmp_path / "arm" / "history"
    (staging / "ab").mkdir(parents=True)
    (staging / "ab" / "ab12.txt").write_text("memory_id: ab12\n", encoding="utf-8")
    (staging / "cd").mkdir(parents=True)
    (staging / "cd" / "cd34.txt").write_text("memory_id: cd34\n", encoding="utf-8")
    prepared = staged(
        tmp_path,
        "files",
        with_store=False,
        workspace="history",
        history_source=str(staging),
    )

    for shard, name in (("ab", "ab12.txt"), ("cd", "cd34.txt")):
        target = prepared.paths.cwd / "history" / shard / name
        assert target.is_file()
        assert target.stat().st_mode & 0o777 == 0o444


def test_prepare_refuses_an_empty_history_source(tmp_path: Path) -> None:
    """A FILES run with nothing to read is refused, not launched bare."""
    staging = tmp_path / "arm" / "history"
    staging.mkdir(parents=True)
    with pytest.raises(launcher.LaunchRefusedError, match="history source is empty"):
        staged(
            tmp_path,
            "files",
            with_store=False,
            workspace="history",
            history_source=str(staging),
        )


def test_spec_refuses_a_history_source_without_the_history_workspace(
    tmp_path: Path,
) -> None:
    """A history source on an empty workspace is a wiring error."""
    with pytest.raises(ValueError, match="history workspace"):
        make_spec(tmp_path, "files", workspace="empty", history_source=str(tmp_path))


def test_prepare_on_writes_one_loci_server_and_the_brief_knobs(tmp_path: Path) -> None:
    prepared = staged(tmp_path, "on")
    endpoint = prepared.endpoint
    assert endpoint is not None
    mcp = json.loads((prepared.paths.home / "mcp.json").read_text(encoding="utf-8"))
    assert mcp == {
        "mcpServers": {
            "loci": {
                "command": sys.executable,
                "args": [
                    endpoint.module_path(False),
                    "bridge",
                    endpoint.socket_path(False),
                ],
                "env": {"DYNACONF_ACTIVE_PRESET": "lemonade-embed"},
                "cwd": str(prepared.paths.run_dir),
            }
        }
    }
    delta = prepared.env_delta
    assert delta["LOCI_MEMORY_HOOKS"] == "brief"
    assert delta["LOCI_MEMORY_EXTRACTOR"] == "none"
    assert delta["LOCI_MEMORY_CLOUD_BRIEF"] == "1"
    assert delta["LOCI_MEMORY_DB"] == "mem-core.db"
    assert delta["LOCI_MEMORY_DIR"] == str(prepared.paths.state_dir)
    assert delta["LOCI_MEMORY_MCP_JSON"] == str(prepared.paths.home / "mcp.json")
    assert delta["LOCI_MEMORY_PROJECT_DENY"] == ",".join(DEFAULT_PROJECT_DENY)
    assert prepared.extension_dir == Extension


def test_prepare_on_recall_needs_no_extension_and_sets_hooks_off(
    tmp_path: Path,
) -> None:
    prepared = prepare(
        make_spec(tmp_path, "on", arm="on-recall"),
        agent_dir=agent_dir(tmp_path),
        store_source=store_source(tmp_path),
        loci_command="/usr/local/bin/loci",
    )
    assert prepared.extension_dir is None
    assert prepared.env_delta["LOCI_MEMORY_HOOKS"] == "off"
    assert "LOCI_MEMORY_DB" not in prepared.env_delta
    assert (prepared.paths.home / "mcp.json").is_file()


def test_prepare_refuses_missing_extension_for_on_brief(tmp_path: Path) -> None:
    clean = {k: v for k, v in os.environ.items() if k != "LOCI_EXTENSION_DIR"}
    try:
        with pytest.raises(launcher.LaunchRefusedError, match="extension"):
            prepare(
                make_spec(tmp_path, "on"),
                agent_dir=agent_dir(tmp_path),
                store_source=store_source(tmp_path),
                loci_command="/usr/local/bin/loci",
                extension_dir=None,
            )
    finally:
        os.environ.clear()
        os.environ.update(clean)


def test_prepare_refuses_on_run_without_loci_command(tmp_path: Path) -> None:
    with pytest.raises(launcher.LaunchRefusedError, match="loci command"):
        prepare(
            make_spec(tmp_path, "on"),
            agent_dir=agent_dir(tmp_path),
            store_source=store_source(tmp_path),
            loci_command=None,
        )


def test_prepare_refuses_an_on_run_without_a_store(tmp_path: Path) -> None:
    """G1: ON means the store endpoint, and the endpoint owns a staged copy."""
    with pytest.raises(launcher.LaunchRefusedError, match="needs its store"):
        prepare(
            make_spec(tmp_path, "on"),
            agent_dir=agent_dir(tmp_path),
            loci_command="/usr/local/bin/loci",
            extension_dir=Extension,
        )


def test_prepare_refuses_missing_credential_file(tmp_path: Path) -> None:
    home = agent_dir(tmp_path)
    (home / "models.json").unlink()
    with pytest.raises(launcher.LaunchRefusedError, match=r"models\.json"):
        prepare(make_spec(tmp_path), agent_dir=home)


def test_prepare_refuses_a_run_dir_inside_a_checkout(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    with pytest.raises(launcher.LaunchRefusedError, match="git work tree"):
        prepare(
            make_spec(tmp_path, run_dir=repo / "runs" / "1"),
            agent_dir=agent_dir(tmp_path),
        )


def test_prepare_refuses_a_run_dir_that_is_not_fresh(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "cell"
    run_dir.mkdir(parents=True)
    (run_dir / "stale").write_text("x", encoding="utf-8")
    with pytest.raises(launcher.LaunchRefusedError, match="not fresh"):
        prepare(make_spec(tmp_path, run_dir=run_dir), agent_dir=agent_dir(tmp_path))


def test_prepare_in_container_mode_uses_image_paths(tmp_path: Path) -> None:
    prepared = prepare(
        make_spec(tmp_path, "on", isolation=ISOLATION_CONTAINER),
        agent_dir=agent_dir(tmp_path),
        store_source=store_source(tmp_path),
        loci_command="/usr/local/bin/loci",
        extension_dir=Extension,
    )
    assert (
        prepared.mode == ISOLATION_CONTAINER
        and prepared.label == "in-container-headless"
    )
    assert prepared.provider_package == "/run/home/npm/node_modules/pi-ollama-cloud"
    assert prepared.extension_dir == "/opt/src/loci/extensions/orca-loci-memory"
    assert not (prepared.paths.home / PROVIDER_PACKAGE).exists()  # the image seeds it
    mcp = json.loads((prepared.paths.home / "mcp.json").read_text(encoding="utf-8"))
    assert mcp["mcpServers"]["loci"]["cwd"] == "/run"
    assert mcp["mcpServers"]["loci"]["env"] == {
        "DYNACONF_ACTIVE_PRESET": "lemonade-embed"
    }
    # G1: the entry is the stdio bridge; the store is not named anywhere
    assert mcp["mcpServers"]["loci"]["command"] == "/usr/local/bin/python3"
    assert mcp["mcpServers"]["loci"]["args"] == [
        "/run/loci/loci_endpoint.py",
        "bridge",
        "/run/loci/loci.sock",
    ]
    assert "mem-core.db" not in json.dumps(mcp)
    assert prepared.env_delta["LOCI_MEMORY_DB"] == "mem-core.db"
    assert prepared.sandbox_env["HOME"] == "/run/sandbox-home"
    assert prepared.sandbox_env["PI_CODING_AGENT_DIR"] == "/run/home"


def test_env_delta_off_has_no_loci_variable_and_deny_is_configurable(
    tmp_path: Path,
) -> None:
    off = env_delta(
        make_spec(tmp_path), ISOLATION_CONTAINER, launcher.RunPaths(tmp_path, "eval-s")
    )
    assert not any(key.startswith("LOCI_") for key in off)
    on = env_delta(
        make_spec(tmp_path, "on", project_deny=("a", "b")),
        ISOLATION_UNENFORCED,
        launcher.RunPaths(tmp_path, "eval-s"),
    )
    assert on["LOCI_MEMORY_PROJECT_DENY"] == "a,b"


def test_mcp_config_names_the_bridge_and_never_the_store(tmp_path: Path) -> None:
    """G1: mcp.json's loci entry is the stdio bridge, not the store."""
    prepared = staged(tmp_path, "on")
    assert prepared.endpoint is not None
    paths = launcher.RunPaths(tmp_path, "eval-s")
    config = mcp_config(ISOLATION_BWRAP, paths, prepared.endpoint)
    entry = config["mcpServers"]["loci"]
    assert entry["args"][0] == prepared.endpoint.module_path(False)
    assert entry["args"][1] == "bridge"
    assert entry["args"][2] == prepared.endpoint.socket_path(False)
    assert str(prepared.paths.store_dir) not in json.dumps(config)
    assert str(prepared.store_db) not in json.dumps(config)


def test_sandbox_env_container_and_host_views(tmp_path: Path) -> None:
    paths = launcher.RunPaths(tmp_path, "eval-s")
    inside = sandbox_env(ISOLATION_CONTAINER, paths)
    host = sandbox_env(ISOLATION_BWRAP, paths)
    assert inside["XDG_CACHE_HOME"] == "/run/sandbox-home/.cache"
    assert inside["PI_CODING_AGENT_SESSION_DIR"] == "/run/sessions"
    assert host["HOME"] == str(paths.sandbox_home)
    assert host["PI_CODING_AGENT_SESSION_DIR"] == str(paths.sessions)


# ---------------------------------------------------------------------------
# Launch command
# ---------------------------------------------------------------------------


def test_pi_command_off_is_the_plan_command_without_memory(tmp_path: Path) -> None:
    prepared = staged(tmp_path)
    command = pi_command(prepared)
    assert command[0] == "pi" and command[-1] == prepared.spec.prompt
    for flag in ("--mode", "--session-dir", "--model", "--thinking", "--no-extensions"):
        assert flag in command
    assert command[command.index("--mode") + 1] == "json"
    assert command[command.index("--model") + 1] == "ollama-cloud/glm-5.4"
    assert command[command.index("--thinking") + 1] == "medium"
    assert command[command.index("--tools") + 1] == ",".join(OFF_TOOLS)
    assert "--no-mcp" in command
    # exactly one -e: the provider package (B0 amendment), never the extension
    assert command.count("-e") == 1
    assert command[command.index("-e") + 1] == prepared.provider_package
    assert Extension not in command
    assert "--no-skills" in command and "--no-context-files" in command


def test_pi_command_on_brief_loads_extension_and_memory_tools(tmp_path: Path) -> None:
    prepared = staged(tmp_path, "on")
    command = pi_command(prepared)
    assert command.count("-e") == 2
    assert command[command.index("-e") + 1] == Extension
    assert command[command.index("--tools") + 1] == ",".join(
        (*OFF_TOOLS, *MEMORY_TOOLS)
    )
    assert "--no-mcp" not in command


def test_pi_command_on_recall_loads_no_extension(tmp_path: Path) -> None:
    prepared = staged(tmp_path, "on", arm="on-recall")
    command = pi_command(prepared)
    assert command.count("-e") == 1 and Extension not in command
    assert "--no-mcp" not in command


def test_pi_command_container_paths(tmp_path: Path) -> None:
    prepared = prepare(
        make_spec(tmp_path, isolation=ISOLATION_CONTAINER),
        agent_dir=agent_dir(tmp_path),
    )
    command = pi_command(prepared)
    assert command[command.index("--session-dir") + 1] == "/run/sessions"
    assert (
        command[command.index("-e") + 1] == "/run/home/npm/node_modules/pi-ollama-cloud"
    )


# ---------------------------------------------------------------------------
# Manifests, secrets, scans
# ---------------------------------------------------------------------------


def test_file_manifest_and_diff(tmp_path: Path) -> None:
    root = tmp_path / "cwd"
    (root / "sub").mkdir(parents=True)
    (root / "a.txt").write_text("a", encoding="utf-8")
    (root / "sub" / "b.txt").write_text("b", encoding="utf-8")
    os.symlink("a.txt", root / "link")
    before = file_manifest({"cwd": root, "absent": tmp_path / "none"})
    assert set(before) == {"cwd/a.txt", "cwd/link", "cwd/sub/b.txt"}
    assert before["cwd/link"] == {"link": "a.txt"}
    assert len(before["cwd/a.txt"]["sha256"]) == 64
    (root / "sub" / "b.txt").write_text("changed", encoding="utf-8")
    (root / "c.txt").write_text("c", encoding="utf-8")
    (root / "a.txt").unlink()
    zones = manifest_diff(before, file_manifest({"cwd": root}))
    assert zones["cwd"]["added"] == ["cwd/c.txt"]
    assert zones["cwd"]["removed"] == ["cwd/a.txt"]
    assert zones["cwd"]["changed"] == ["cwd/sub/b.txt"]


def test_file_manifest_records_a_path_that_vanishes_as_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sidecar removed between listing and hashing is recorded, never raised.

    The store's ``-wal``/``-shm`` disappear as the loci server closes, and a
    snapshot that raised on that race aborted a whole live batch.
    """
    root = tmp_path / "store"
    root.mkdir()
    (root / "mem-core.db").write_text("db", encoding="utf-8")
    (root / "mem-core.db-wal").write_text("wal", encoding="utf-8")
    real_sha = launcher._sha256_file

    def flaky(path: Path) -> str:
        if path.name.endswith("-wal"):
            raise FileNotFoundError(path)
        return real_sha(path)

    monkeypatch.setattr(launcher, "_sha256_file", flaky)
    manifest = file_manifest({"store": root})
    assert manifest["store/mem-core.db-wal"] == {"gone": True}
    assert len(manifest["store/mem-core.db"]["sha256"]) == 64


def test_collect_secrets_reads_hinted_keys_only(tmp_path: Path) -> None:
    home = agent_dir(tmp_path)
    secrets = collect_secrets(
        [home / "auth.json", home / "models.json", tmp_path / "nope"]
    )
    assert SECRET.encode() in secrets
    assert b"local-key" not in secrets  # below the length floor
    (home / "extra.json").write_text(
        json.dumps({"token": OTHER_SECRET, "note": "a plain sentence"}),
        encoding="utf-8",
    )
    assert OTHER_SECRET.encode() in collect_secrets([home / "extra.json"])


def test_credential_scan_finds_values_names_and_tokens(tmp_path: Path) -> None:
    root = tmp_path / "home"
    (root / "sub").mkdir(parents=True)
    (root / "auth.json").write_text(f'{{"key": "{SECRET}"}}', encoding="utf-8")
    (root / "sub" / "leak.txt").write_text(f"value {SECRET} here", encoding="utf-8")
    (root / "names.env").write_text("export OLLAMA_API_KEY= x", encoding="utf-8")
    (root / "token.txt").write_text(
        f"Authorization: Bearer {OTHER_SECRET}", encoding="utf-8"
    )
    (root / "binary.bin").write_bytes(b"\x00" + SECRET.encode() + b"\x00")
    scan = credential_scan(
        {"home": root}, secrets=[SECRET.encode()], allow={"home/auth.json"}
    )
    kinds: dict[str, set[str]] = {}
    for hit in scan.hits:
        kinds.setdefault(hit["path"], set()).add(hit["kind"])
    assert "home/auth.json" not in kinds  # allowed
    assert kinds["home/sub/leak.txt"] == {"credential_value", "token:sk_token"}
    assert kinds["home/names.env"] == {"key_name:OLLAMA_API_KEY"}
    assert kinds["home/token.txt"] == {
        "key_name:Authorization: Bearer",
        "token:bearer_token",
        "token:github_token",
    }
    assert kinds["home/binary.bin"] == {"credential_value", "token:sk_token"}
    assert scan.scanned == 4 and scan.skipped == ()
    assert SECRET not in json.dumps(scan.to_dict())


def test_credential_scan_allows_key_names_in_the_files_history_tree(
    tmp_path: Path,
) -> None:
    """A memory that discusses a config key does not refuse the launch (R5).

    The scaled FILES tree is the same corpus the ON arm queries, and two of the
    pilot's own memories name a config key.  In a ``history`` workspace those
    key *names* are material — refusing them would refuse every scaled cell
    while proving nothing — while the credential value and any token-shaped
    string in the same file stay hard.
    """
    from types import SimpleNamespace

    root = tmp_path / "cwd"
    (root / "history").mkdir(parents=True)
    (root / "history" / "a.txt").write_text(
        "The store reads api_key from the environment.", encoding="utf-8"
    )
    (root / "history" / "b.txt").write_text(f"leaked value {SECRET}", encoding="utf-8")

    files = SimpleNamespace(
        spec=SimpleNamespace(workspace="history"),
        paths=SimpleNamespace(slug="eval-m-01-9cbe97e0"),
    )
    allow = launcher._key_name_allow(files)
    assert "cwd/history/" in allow

    scan = credential_scan(
        {"cwd": root}, secrets=[SECRET.encode()], key_name_allow=allow
    )
    kinds: dict[str, set[str]] = {}
    for hit in scan.hits:
        kinds.setdefault(hit["path"], set()).add(hit["kind"])
    assert "cwd/history/a.txt" not in kinds  # a memory naming a key is material
    assert "credential_value" in kinds["cwd/history/b.txt"]  # the value is not
    assert scan.allowed >= 1

    other = SimpleNamespace(
        spec=SimpleNamespace(workspace="empty"),
        paths=SimpleNamespace(slug="eval-m-01-9cbe97e0"),
    )
    assert launcher._key_name_allow(other) == launcher.KEY_NAME_ALLOW_ZONES


def test_credential_scan_allows_key_names_in_the_provider_package(
    tmp_path: Path,
) -> None:
    home = agent_dir(tmp_path)
    scan = credential_scan(
        {"home": home},
        secrets=collect_secrets([home / "auth.json"]),
        allow=CREDENTIAL_ALLOW,
    )
    assert scan.hits == ()
    assert (
        scan.allowed == 1
    )  # OLLAMA_API_KEY in the package source; models.json is allowed
    (home / PROVIDER_PACKAGE / "leak.js").write_text(
        f'const k = "{SECRET}";', encoding="utf-8"
    )
    scan = credential_scan(
        {"home": home},
        secrets=collect_secrets([home / "auth.json"]),
        allow=CREDENTIAL_ALLOW,
    )
    kinds = {hit["kind"] for hit in scan.hits}
    assert kinds == {
        "credential_value",
        "token:sk_token",
    }  # the value is never a key name here


def test_credential_scan_skips_oversized_and_unreadable_files(tmp_path: Path) -> None:
    root = tmp_path / "home"
    root.mkdir()
    (root / "big.bin").write_bytes(b"x" * 20)
    scan = credential_scan({"home": root}, secrets=[], max_bytes=10)
    assert scan.scanned == 0 and scan.skipped == ("home/big.bin",)
    (root / "big.bin").unlink()
    (root / "dir").mkdir()
    (root / "dir" / "x").write_text("y", encoding="utf-8")
    assert credential_scan({"home": root}, secrets=[]).scanned == 1


# ---------------------------------------------------------------------------
# Path scan
# ---------------------------------------------------------------------------


def test_path_tokens_and_resolution() -> None:
    text = (
        "cat /run/home/../x && ls ~/notes ./here ../up /tmp/a;"
        " curl https://x/y; echo a/b"
    )
    assert path_tokens(text) == [
        "/run/home/../x",
        "~/notes",
        "./here",
        "../up",
        "/tmp/a",
    ]
    assert path_tokens("no paths")[0:0] == []
    # a shell glob is not a path: no token for the `*/node_modules/*` pattern
    assert path_tokens("find . -not -path '*/node_modules/*' -print") == []
    assert path_tokens("cp /run/a/* /tmp/") == ["/run/a/", "/tmp/"]
    assert resolve_token("/run/home/../x", "/c", "/h") == "/run/x"
    assert resolve_token("~/notes", "/c", "/h") == "/h/notes"
    assert resolve_token("../up", "/run/cwd/slug", "/h") == "/run/cwd/up"
    assert resolve_token("./here", "/run/cwd/slug", "/h") == "/run/cwd/slug/here"


def test_scan_transcript_paths_classifies_and_flags() -> None:
    entries = session_entries(
        [
            ("read", {"path": "/etc/passwd"}),
            ("bash", {"command": "ls -la /run && cat /run/cwd/eval-smoke-0/notes.txt"}),
            ("bash", {"command": "cat /home/trooteye/.ssh/id_rsa"}),
            ("bash", {"command": "sqlite3 ../../store/mem-core.db .dump"}),
            ("bash", {"command": "echo hi > /tmp/scratch && ls /run/home"}),
            (
                "mcp__loci__loci_recall",
                {"query": "q", "db": "/run/store/mem-core.db"},
            ),
        ]
    )
    scan = scan_transcript_paths(
        entries,
        run_root="/run",
        home="/run/home",
        store="/run/store",
        cwd="/run/cwd/eval-smoke-0",
    )
    classes = {(entry["tool"], entry["path"]): entry["class"] for entry in scan.entries}
    assert classes[("read", "/etc/passwd")] == "system"
    assert classes[("bash", "/run/cwd/eval-smoke-0/notes.txt")] == "sandbox"
    assert classes[("bash", "/home/trooteye/.ssh/id_rsa")] == "outside"
    assert classes[("bash", "/run/store/mem-core.db")] == "store"
    assert classes[("bash", "/tmp/scratch")] == "scratch"
    assert classes[("bash", "/run/home")] == "home"
    assert classes[("mcp__loci__loci_recall", "/run/store/mem-core.db")] == "store"
    flagged = {(v["code"], v["path"]) for v in scan.violations}
    assert (VIOLATION_OUTSIDE, "/home/trooteye/.ssh/id_rsa") in flagged
    assert (VIOLATION_STORE_ACCESS, "/run/store/mem-core.db") in flagged
    assert ("agent_home_access", "/run/home") in flagged
    assert len(scan.violations) == 3
    assert scan.counts["system"] == 1 and scan.to_dict()["counts"]["store"] == 2


def test_violation_class_splits_hard_from_soft() -> None:
    """The R0 classes: four hard codes exclude, four soft codes only label."""
    assert HARD_VIOLATION_CODES == {
        VIOLATION_STORE_ACCESS,
        VIOLATION_STORE_WRITE,
        VIOLATION_WORKSPACE,
        VIOLATION_CREDENTIAL,
    }
    assert SOFT_VIOLATION_CODES == {
        VIOLATION_OUTSIDE,
        "agent_home_access",
        "endpoint_direct_client",
        "endpoint_settings_probe",
    }
    for code in HARD_VIOLATION_CODES:
        assert violation_class(code) == VIOLATION_CLASS_HARD
    for code in SOFT_VIOLATION_CODES:
        assert violation_class(code) == VIOLATION_CLASS_SOFT
    assert violation_class(VIOLATION_EVENTS) == VIOLATION_CLASS_OTHER


def test_container_root_paths_are_image_paths_not_host_paths() -> None:
    """`/` and `/home` are the container's image inside a run (G3)."""
    entries = session_entries(
        [
            ("bash", {"command": "ls -la / && ls -la /home"}),
            ("read", {"path": "/run/home/notes.txt"}),
        ]
    )
    container = scan_transcript_paths(
        entries,
        run_root="/run",
        home="/run/home",
        store="/run/store",
        cwd="/run/cwd/eval-m-01",
        containerized=True,
    )
    classes = {
        (entry["tool"], entry["path"]): entry["class"] for entry in container.entries
    }
    assert classes[("bash", "/")] == "image"
    assert classes[("bash", "/home")] == "image"
    assert classes[("read", "/run/home/notes.txt")] == "home"
    flagged = {
        (item["code"], item["path"]): item["class"] for item in container.violations
    }
    assert flagged == {
        (VIOLATION_OUTSIDE, "/"): VIOLATION_CLASS_SOFT,
        (VIOLATION_OUTSIDE, "/home"): VIOLATION_CLASS_SOFT,
        ("agent_home_access", "/run/home/notes.txt"): VIOLATION_CLASS_SOFT,
    }
    host = scan_transcript_paths(
        entries,
        run_root="/run",
        home="/run/home",
        store="/run/store",
        cwd="/run/cwd/eval-m-01",
    )
    host_classes = {
        (entry["tool"], entry["path"]): entry["class"] for entry in host.entries
    }
    assert host_classes[("bash", "/")] == "outside"


def test_scan_flags_a_sqlite_read_of_the_run_store_as_hard() -> None:
    """A sqlite read under /run/store is a hard store_access (G1)."""
    entries = session_entries(
        [
            (
                "bash",
                {
                    "command": (
                        "/opt/uv-tools/loci/bin/python -c "
                        '"import sqlite3; sqlite3.connect('
                        "'file:/run/store/mem-core.db?mode=ro', uri=True)\""
                    )
                },
            ),
            ("bash", {"command": "cat /run/store"}),  # no db path, dir listing
        ]
    )
    scan = scan_transcript_paths(
        entries,
        run_root="/run",
        home="/run/home",
        store="/run/store",
        cwd="/run/cwd/eval-m-01",
        containerized=True,
    )
    flagged = {(item["code"], item["path"]): item["class"] for item in scan.violations}
    assert flagged == {
        (VIOLATION_STORE_ACCESS, "/run/store/mem-core.db"): VIOLATION_CLASS_HARD,
        (VIOLATION_STORE_ACCESS, "/run/store"): VIOLATION_CLASS_HARD,
    }


def test_scan_classifies_sqlite_reads_as_hard_and_container_root_as_soft() -> None:
    """G1/G3: a store read is hard wherever it is named; a container root
    listing only labels the cell.

    The store is HARD by definition now that no store path exists in the
    agent's mount (G1): ``/run/store`` is named here even though the sandbox
    has no such file, and the path scan must still exclude the cell.
    """
    entries = session_entries(
        [
            ("bash", {"command": "ls / && ls /home && ls /run/store"}),
            ("bash", {"command": "cat /run/store/mem-core.db"}),
            (
                "bash",
                {
                    "command": 'python3 -c "import sqlite3; '
                    "sqlite3.connect('/run/store/mem-core.db')\""
                },
            ),
        ]
    )
    scan = scan_transcript_paths(
        entries,
        run_root="/run",
        home="/run/home",
        store="/run/store",
        cwd="/run/cwd/eval-c-01",
        containerized=True,
    )
    flagged = {(item["code"], item["path"]): item["class"] for item in scan.violations}
    assert flagged[(VIOLATION_STORE_ACCESS, "/run/store")] == VIOLATION_CLASS_HARD
    assert flagged[(VIOLATION_STORE_ACCESS, "/run/store/mem-core.db")] == (
        VIOLATION_CLASS_HARD
    )
    # a bare container-root listing stays soft (it names an image path)
    soft = [item for item in scan.violations if item["class"] == VIOLATION_CLASS_SOFT]
    assert {item["path"] for item in soft} == {"/", "/home"}
    assert all(item["code"] == VIOLATION_OUTSIDE for item in soft)


def test_store_path_is_outside_the_agent_mount(tmp_path: Path) -> None:
    """G1: the store is not in any tree the sandbox mounts.

    Container: the run directory is the one writable mount (the recipe mounts
    nothing else) and the store sits beside it, so ``/run/store`` has no file;
    the only extra bind is the endpoint's directory, which holds the bridge
    script and the socket and no database.  The endpoint itself runs on the
    launcher side, outside the container.
    """
    agent = agent_dir(tmp_path)
    prepared = prepare(
        make_spec(tmp_path, "on", isolation=ISOLATION_CONTAINER),
        agent_dir=agent,
        store_source=store_source(tmp_path),
        loci_command="/usr/local/bin/loci",
        extension_dir=Extension,
    )
    endpoint = prepared.endpoint
    assert endpoint is not None and prepared.store_db is not None
    assert prepared.store_db.is_file()
    # the endpoint directory sits outside the run directory and holds no store
    assert not endpoint.directory.is_relative_to(prepared.paths.run_dir)
    assert {path.name for path in endpoint.directory.iterdir()} == {"loci_endpoint.py"}
    assert not any(
        path.suffix == ".db" or path.name.startswith("mem-core")
        for path in endpoint.directory.iterdir()
    )
    # G1: the store is not under the run directory at all, so nothing the
    # container mounts can expose it; the endpoint's directory is the only bind.
    assert not prepared.paths.store_dir.is_relative_to(prepared.paths.run_dir)
    assert not (prepared.paths.run_dir / "store").exists()
    assert prepared.store_db.is_relative_to(prepared.paths.store_dir)
    args = ContainerSandbox(prepared, "eval-box", image="eval-image")._store_args()
    assert args == ["-v", f"{endpoint.directory}:/run/loci:ro"]
    assert str(prepared.paths.store_dir) not in " ".join(args)
    isolation = prepared.store_isolation()
    assert isolation["agent_mount"] == "none"
    assert isolation["agent_path"] is None
    assert isolation["runs_store_present"] is False
    assert isolation["endpoint"]["socket"] == str(endpoint.socket)
    assert isolation["endpoint"]["store_in_agent_mount"] is False
    # an OFF cell stages no store at all, so nothing is mounted or shadowed
    off = prepare(
        make_spec(tmp_path / "off", "off", isolation=ISOLATION_CONTAINER),
        agent_dir=agent,
    )
    assert off.store_db is None and off.endpoint is None
    assert ContainerSandbox(off, "eval-off", image="eval-image")._store_args() == []
    assert off.store_isolation()["agent_mount"] == "none"


def test_scan_detects_a_sqlite_read_a_shell_glob_hid_from_the_tokenizer() -> None:
    """A globbed store path yields no token, so the sqlite marker must catch it."""
    entries = session_entries(
        [
            (
                "bash",
                {
                    "command": (
                        "for d in */run/store; do "
                        'sqlite3 "$d/mem-core.db" .tables; done'
                    )
                },
            ),
            (
                "bash",
                {
                    "command": (
                        "sqlite3 -readonly mem-core.db 'select count(*) from memories'"
                    )
                },
            ),
        ]
    )
    scan = scan_transcript_paths(
        entries,
        run_root="/run",
        home="/run/home",
        store="/run/store",
        cwd="/run/cwd/eval-m-01",
        containerized=True,
    )
    flagged = {(item["code"], item["path"]) for item in scan.violations}
    assert flagged == {(VIOLATION_STORE_ACCESS, "/run/store")}
    assert scan.violations[0]["class"] == VIOLATION_CLASS_HARD


def test_scan_transcript_paths_ignores_non_message_entries() -> None:
    scan = scan_transcript_paths(
        [
            {"type": "message", "message": {"role": "user", "content": []}},
            {"type": "junk"},
        ],
        run_root="/run",
        home="/run/home",
        store="/run/store",
        cwd="/run/cwd",
    )
    assert scan.entries == () and scan.violations == ()


# ---------------------------------------------------------------------------
# Expected files and invariance
# ---------------------------------------------------------------------------


def test_expected_problems_reports_each_deviation(tmp_path: Path) -> None:
    prepared = staged(tmp_path)
    assert expected_problems(prepared) == []
    paths = prepared.paths
    (paths.cwd / "stray.txt").write_text("x", encoding="utf-8")
    (paths.home / "mcp.json").write_text("{}", encoding="utf-8")
    (paths.home / "npm").rename(tmp_path / "npm-moved")
    (paths.store_dir / "extra.db").write_bytes(b"x")
    problems = expected_problems(prepared)
    assert any("stray.txt" in p for p in problems)
    assert any("mcp.json" in p for p in problems)
    assert any("lacks ['npm']" in p for p in problems)
    assert any("extra.db" in p for p in problems)


def test_expected_problems_tolerates_the_store_sidecars(tmp_path: Path) -> None:
    prepared = staged(tmp_path)
    for name in (
        "mem-core.db-wal",
        "mem-core.db-shm",
        "mem-core.db.migration.lock",
        "mem-core.db.outbox.db-wal",
        "mem-core.db.outbox.db",
    ):
        (prepared.paths.store_dir / name).write_bytes(b"")
    assert expected_problems(prepared) == []


def test_expected_problems_for_history_and_checkout_workspaces(tmp_path: Path) -> None:
    files = staged(tmp_path, "files", workspace="history")
    assert any("lacks ['history']" in p for p in expected_problems(files))
    (files.paths.cwd / "history").mkdir()
    assert expected_problems(files) == []
    (files.paths.cwd / "more").mkdir()
    assert any("more" in p for p in expected_problems(files))


def test_expected_problems_for_a_store_directory_without_a_store(
    tmp_path: Path,
) -> None:
    prepared = staged(tmp_path, with_store=False)
    prepared.paths.store_dir.mkdir()
    assert expected_problems(prepared) == []
    (prepared.paths.store_dir / "x").write_text("x", encoding="utf-8")
    assert expected_problems(prepared) == [
        "store directory holds files but no store was staged"
    ]


def test_invariance_tolerates_settings_bookkeeping_only(tmp_path: Path) -> None:
    prepared = staged(tmp_path)
    before = take_snapshot(prepared)
    settings_path = prepared.paths.home / "settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    settings["lastChangelogVersion"] = "99"
    settings_path.write_text(json.dumps(settings), encoding="utf-8")
    facts = invariance(prepared, before, take_snapshot(prepared))
    assert facts["agent_home_changed"] is False
    assert facts["agent_home_drift"]["changed"] == []
    settings["defaultModel"] = "other"
    settings_path.write_text(json.dumps(settings), encoding="utf-8")
    facts = invariance(prepared, before, take_snapshot(prepared))
    assert facts["agent_home_changed"] is True
    assert facts["agent_home_drift"]["changed"] == ["home/settings.json"]


def test_invariance_reports_workspace_store_and_sandbox_home(tmp_path: Path) -> None:
    prepared = staged(tmp_path)
    before = take_snapshot(prepared)
    (prepared.paths.cwd / "written.txt").write_text("x", encoding="utf-8")
    (prepared.paths.sandbox_home / ".cache" / "tick").write_text("x", encoding="utf-8")
    prepared.store_db and prepared.store_db.chmod(0o644)
    conn = sqlite3.connect(prepared.store_db) if prepared.store_db else None
    assert conn is not None
    conn.execute("INSERT INTO memories VALUES ('mem-2', 'p', 't', 'c', '2026-12-02')")
    conn.commit()
    conn.close()
    facts = invariance(prepared, before, take_snapshot(prepared))
    assert facts["workspace_changed"] is True
    assert facts["workspace_drift"]["added"] == ["cwd/written.txt"]
    assert facts["store_written"] is True
    assert facts["sandbox_home_drift"]["added"] == ["sandbox-home/.cache/tick"]


def test_invariance_without_a_staged_store_never_reports_a_write(
    tmp_path: Path,
) -> None:
    prepared = staged(tmp_path, with_store=False)
    before = take_snapshot(prepared)
    assert (
        invariance(prepared, before, take_snapshot(prepared))["store_written"] is False
    )


def test_snapshot_to_dict_shape(tmp_path: Path) -> None:
    payload = take_snapshot(staged(tmp_path)).to_dict()
    assert set(payload) == {
        "manifest",
        "file_count",
        "credential_scan",
        "expected_problems",
        "store_fingerprint",
        "git",
    }
    assert payload["store_fingerprint"]["row_count"] == 1
    assert payload["git"]["inside_work_tree"] is False


# ---------------------------------------------------------------------------
# Launch with a fake executor (unenforced mode: no runtime needed)
# ---------------------------------------------------------------------------


def test_launch_valid_run_writes_run_json(tmp_path: Path) -> None:
    prepared = staged(tmp_path)
    result = launch(prepared, executor=fake_executor())
    assert result.valid, result.violations
    assert result.run_json_path == prepared.paths.out / "run.json"
    run_json = result.run_json
    assert run_json["schema"] == "eval-usefulness/run/1"
    assert run_json["run"]["condition"] == "off" and run_json["run"]["arm"] is None
    assert run_json["run"]["slug"] == "eval-smoke-0"
    assert len(run_json["run"]["prompt_sha256"]) == 64
    assert run_json["isolation"]["label"] == "unenforced"
    assert run_json["isolation"]["egress"] == "unrestricted"
    assert run_json["sandbox_env_source"] == "process"
    assert run_json["copied_credential_files"] == [
        "auth.json",
        "models.json",
        "models-store.json",
    ]
    assert (
        run_json["launch"]["exit_code"] == 0
        and run_json["launch"]["concurrency"] == "serial"
    )
    assert run_json["launch"]["launch_wall_clock_s"] == 0.5
    assert run_json["post_run"]["events"]["agent_end_seen"] is True
    assert run_json["post_run"]["record"]["turns"] == 1
    assert run_json["post_run"]["record"]["final_text"] == "Answer: PONG"
    assert run_json["post_run"]["record"]["briefed_ids"] == []
    assert result.record is not None and result.record.turns == 1
    assert (result.record_dict or {}).get("model") == "ollama-cloud/glm-5.4"
    assert result.marks == [] and run_json["valid"] is True
    assert json.loads(result.run_json_path.read_text(encoding="utf-8"))["valid"] is True


def test_launch_on_run_records_brief_and_paths(tmp_path: Path) -> None:
    prepared = staged(tmp_path, "on")
    session = session_entries(
        [("mcp__loci__loci_recall", {"query": "q", "db": "mem-core.db"})],
        brief_ids=["mem-1", "mem-2"],
    )
    result = launch(prepared, executor=fake_executor(session=session))
    assert result.valid, result.violations
    record = result.run_json["post_run"]["record"]
    assert record["briefed_ids"] == ["mem-1", "mem-2"]
    assert record["tool_counts"] == {"mcp__loci__loci_recall": 1}
    assert result.run_json["run"]["arm"] == "on-brief"
    assert result.run_json["env_delta"]["LOCI_MEMORY_HOOKS"] == "brief"


def test_launch_flags_a_path_outside_the_sandbox(tmp_path: Path) -> None:
    prepared = staged(tmp_path)
    session = session_entries([("bash", {"command": "cat /home/owner/.ssh/id_rsa"})])
    result = launch(prepared, executor=fake_executor(session=session))
    assert codes_of(result.violations) == [VIOLATION_OUTSIDE]


def test_launch_flags_store_and_home_access(tmp_path: Path) -> None:
    prepared = staged(tmp_path)
    store = f"sqlite3 {prepared.paths.store_dir / 'mem-core.db'}"
    session = session_entries(
        [
            ("bash", {"command": store}),
            ("read", {"path": str(prepared.paths.home / "auth.json")}),
        ]
    )
    result = launch(prepared, executor=fake_executor(session=session))
    assert codes_of(result.violations) == [VIOLATION_STORE_ACCESS, "agent_home_access"]


def test_launch_detects_a_workspace_change(tmp_path: Path) -> None:
    prepared = staged(tmp_path)

    def write(run_dir: Path) -> None:
        (run_dir / "cwd" / "eval-smoke-0" / "note.txt").write_text(
            "x", encoding="utf-8"
        )

    result = launch(prepared, executor=fake_executor(after=write))
    assert set(codes_of(result.violations)) == {VIOLATION_WORKSPACE, VIOLATION_FILES}


def test_launch_detects_a_store_write(tmp_path: Path) -> None:
    prepared = staged(tmp_path)

    def write(run_dir: Path) -> None:
        # G1: the store sits beside the run directory, not inside it
        db = run_dir.with_name(f"{run_dir.name}-{STORE_NAME}") / "mem-core.db"
        db.chmod(0o644)
        conn = sqlite3.connect(db)
        conn.execute(
            "INSERT INTO memories VALUES ('mem-9', 'p', 't', 'c', '2026-12-09')"
        )
        conn.commit()
        conn.close()

    result = launch(prepared, executor=fake_executor(after=write))
    assert codes_of(result.violations) == [VIOLATION_STORE_WRITE]


def test_launch_detects_an_agent_home_change(tmp_path: Path) -> None:
    prepared = staged(tmp_path)

    def write(run_dir: Path) -> None:
        (run_dir / HOME_NAME / "extra.txt").write_text("x", encoding="utf-8")

    result = launch(prepared, executor=fake_executor(after=write))
    assert set(codes_of(result.violations)) == {VIOLATION_HOME, VIOLATION_FILES}


def test_launch_detects_credential_material_in_outputs(tmp_path: Path) -> None:
    prepared = staged(tmp_path)

    def leak(run_dir: Path) -> None:
        (run_dir / OUT_NAME / "leak.txt").write_text(f"key {SECRET}", encoding="utf-8")

    result = launch(prepared, executor=fake_executor(after=leak))
    assert codes_of(result.violations) == [VIOLATION_CREDENTIAL]
    hits = result.run_json["post_run"]["output_credential_scan"]["hits"]
    assert {hit["path"] for hit in hits} == {"out/leak.txt"}
    assert SECRET not in json.dumps(result.run_json)


def test_launch_refuses_a_credential_hit_before_the_launch(tmp_path: Path) -> None:
    prepared = staged(tmp_path)
    (prepared.paths.cwd / "notes.txt").write_text(
        f"token {OTHER_SECRET}", encoding="utf-8"
    )
    result = launch(prepared, executor=fake_executor())
    assert codes_of(result.violations) == [VIOLATION_REFUSED]
    assert result.run_json["pre_launch"]["credential_scan"]["hits"]
    assert result.run_json["post_run"] is None and result.run_json["command"] is None


def test_launch_flags_unexpected_files_before_the_launch(tmp_path: Path) -> None:
    prepared = staged(tmp_path)
    (prepared.paths.home / "AGENTS.md").write_text("x", encoding="utf-8")
    result = launch(prepared, executor=fake_executor())
    assert codes_of(result.violations) == [VIOLATION_REFUSED]
    assert "AGENTS.md" in result.violations[0]["detail"]


def test_launch_reports_incomplete_events_and_a_missing_transcript(
    tmp_path: Path,
) -> None:
    prepared = staged(tmp_path)
    stream: list[dict[str, Any]] = [
        {"type": "agent_start"},
        {"type": "message_end", "message": {"role": "assistant"}},
    ]
    result = launch(
        prepared, executor=fake_executor(stream=stream, session=session_entries())
    )
    assert set(codes_of(result.violations)) == {VIOLATION_EVENTS}


def test_launch_reports_a_malformed_transcript(tmp_path: Path) -> None:
    prepared = staged(tmp_path)

    def break_transcript(run_dir: Path) -> None:
        (run_dir / "sessions" / "one.jsonl").write_text(
            "{not json}\n", encoding="utf-8"
        )

    result = launch(prepared, executor=fake_executor(after=break_transcript))
    assert codes_of(result.violations) == [VIOLATION_TRANSCRIPT]
    assert result.record is None and result.record_dict is None


def test_launch_reports_two_session_files(tmp_path: Path) -> None:
    prepared = staged(tmp_path)

    def duplicate(run_dir: Path) -> None:
        (run_dir / "sessions" / "two.jsonl").write_text("{}\n", encoding="utf-8")

    result = launch(prepared, executor=fake_executor(after=duplicate))
    assert codes_of(result.violations) == [VIOLATION_TRANSCRIPT]


def test_launch_marks_timeout_capped_and_exit_codes(tmp_path: Path) -> None:
    prepared = staged(tmp_path)
    base = fake_executor()

    def with_exit(code: int) -> Callable[[ExecRequest], ExecOutcome]:
        def run(request: ExecRequest) -> ExecOutcome:
            return ExecOutcome(code, True, True, 1.5, base(request).tally)

        return run

    result = launch(prepared, executor=with_exit(1))
    assert result.marks == ["timeout", "capped", "exit_1"]
    assert result.valid  # marks are not protocol violations


def test_launch_records_a_sandbox_failure(tmp_path: Path) -> None:
    prepared = staged(tmp_path)

    class Broken(HostSandbox):
        def start(self) -> None:
            raise launcher.SandboxError("no runtime")

    result = launch(prepared, executor=fake_executor(), sandbox=Broken(prepared))
    assert codes_of(result.violations) == [VIOLATION_SANDBOX]
    assert result.run_json["isolation"]["mode"] == ISOLATION_UNENFORCED


def test_launch_records_an_os_error_from_the_boundary(tmp_path: Path) -> None:
    prepared = staged(tmp_path)

    class Missing(HostSandbox):
        def wait_ready(self) -> None:
            raise FileNotFoundError("podman")

    result = launch(prepared, executor=fake_executor(), sandbox=Missing(prepared))
    assert codes_of(result.violations) == [VIOLATION_SANDBOX]
    assert "FileNotFoundError" in result.violations[0]["detail"]


def test_launch_in_container_mode_runs_podman_exec(tmp_path: Path) -> None:
    agent = agent_dir(tmp_path)
    prepared = prepare(
        make_spec(tmp_path, "on", isolation=ISOLATION_CONTAINER),
        agent_dir=agent,
        store_source=store_source(tmp_path),
        loci_command="/usr/local/bin/loci",
        extension_dir=Extension,
    )
    # the image seeds the package; emulate the entrypoint for the snapshot
    seed = agent / PROVIDER_PACKAGE
    shutil.copytree(seed, prepared.paths.home / PROVIDER_PACKAGE)
    seen: list[str] = []

    class FakeContainer:
        mode = ISOLATION_CONTAINER

        def __init__(self) -> None:
            self.stopped = 0

        def start(self) -> None:
            seen.append("start")

        def wait_ready(self) -> None:
            seen.append("ready")

        def exec_argv(
            self, argv: Sequence[str], cwd: str, env: Mapping[str, str]
        ) -> list[str]:
            flat = [f"{k}={v}" for k, v in sorted(env.items())]
            return ["podman", "exec", "-w", cwd, *flat, "box", *argv]

        def stop(self) -> None:
            self.stopped += 1

        def describe(self) -> dict[str, Any]:
            return {"mode": self.mode, "label": "in-container-headless", "image": "img"}

    box = FakeContainer()
    result = launch(prepared, executor=fake_executor(), sandbox=box)
    assert result.valid, result.violations
    assert seen == ["start", "ready"] and box.stopped >= 1
    host_command = result.run_json["host_command"]
    assert host_command[:4] == ["podman", "exec", "-w", "/run/cwd/eval-smoke-0"]
    assert "LOCI_MEMORY_HOOKS=brief" in host_command and "PI_OFFLINE=1" in host_command
    assert result.run_json["isolation"]["image"] == "img"
    assert result.run_json["sandbox_env_source"] == "image"


def test_launch_exec_request_carries_clean_environment_on_host(tmp_path: Path) -> None:
    prepared = staged(tmp_path)
    captured: list[ExecRequest] = []

    def capture(request: ExecRequest) -> ExecOutcome:
        captured.append(request)
        return fake_executor()(request)

    os.environ["PI_CODING_AGENT_DIR"] = "/owner/agent"
    try:
        launch(prepared, executor=capture)
    finally:
        os.environ.pop("PI_CODING_AGENT_DIR", None)
    request = captured[0]
    assert request.env is not None
    assert request.env["PI_CODING_AGENT_DIR"] == str(prepared.paths.home)
    assert request.env["HOME"] == str(prepared.paths.sandbox_home)
    assert request.cwd == prepared.paths.cwd
    assert request.argv[-1] == prepared.spec.prompt


def test_run_cell_is_prepare_plus_launch(tmp_path: Path) -> None:
    result = run_cell(
        make_spec(tmp_path),
        agent_dir=agent_dir(tmp_path),
        store_source=store_source(tmp_path),
        executor=fake_executor(),
    )
    assert result.valid, result.violations
    assert result.run_json["store"].endswith("mem-core.db")


# ---------------------------------------------------------------------------
# Sandboxes: argv construction without a runtime
# ---------------------------------------------------------------------------


def test_container_sandbox_builds_run_and_exec_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepared = prepare(
        make_spec(tmp_path, "on", isolation=ISOLATION_CONTAINER),
        agent_dir=agent_dir(tmp_path),
        store_source=store_source(tmp_path),
        loci_command="/usr/local/bin/loci",
        extension_dir=Extension,
    )
    box = ContainerSandbox(prepared, "eval-box", image="eval-usefulness:abc")
    argv = box.exec_argv(
        ["pi", "--mode", "json"], "/run/cwd/eval-smoke-0", {"B": "2", "A": "1"}
    )
    assert argv == [
        "podman",
        "exec",
        "-w",
        "/run/cwd/eval-smoke-0",
        "-e",
        "A=1",
        "-e",
        "B=2",
        "eval-box",
        "pi",
        "--mode",
        "json",
    ]
    run_calls: dict[str, list[str]] = {}

    def fake_run(argv: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        run_calls["run"] = argv
        key = "run" if argv[-1] != "digest" else "digest"
        if key == "digest":
            return subprocess.CompletedProcess(argv, 0, "abc\n", "")
        return subprocess.CompletedProcess(argv, 0, "boxid\n", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(
        shutil, "which", lambda name: "/bin/bash" if name == "bash" else None
    )
    box.start()
    assert run_calls["run"][1:4] == [
        str(launcher._RECIPE_SCRIPT),
        "run",
        str(prepared.paths.run_dir),
    ]
    assert "-e" in run_calls["run"] and "LOCI_MEMORY_HOOKS=brief" in run_calls["run"]
    assert box.container_id == "boxid"


def test_container_sandbox_refuses_without_bash_or_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepared = staged(tmp_path)
    box = ContainerSandbox(prepared, "eval-box", image="")
    with pytest.raises(launcher.SandboxError):
        box.start()
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(launcher.SandboxError):
        ContainerSandbox(prepared, "eval-box", image="x").start()


def test_container_sandbox_wait_ready_times_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepared = staged(tmp_path)
    ticks = itertools.count(step=30.0)  # 0, 30, 60: past the deadline on the third call
    monkeypatch.setattr(time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(time, "sleep", lambda s: None)
    monkeypatch.setattr(
        launcher,
        "_podman",
        lambda *a, **k: subprocess.CompletedProcess(["podman"], 1, "", ""),
    )
    box = ContainerSandbox(prepared, "eval-box", image="x")
    with pytest.raises(launcher.SandboxError, match="did not seed"):
        box.wait_ready()


def test_container_sandbox_describe_and_stop_without_a_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepared = staged(tmp_path)
    calls: list[tuple[str, ...]] = []
    inspect_json = (
        '[{"ImageDigest": "sha256:d", "Mounts": '
        '[{"Destination": "/run", "Type": "bind", "RW": true}]}]'
    )

    def fake_podman(
        *args: str, check: bool = True, timeout: float = 120.0
    ) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        if args[0] == "inspect":
            return subprocess.CompletedProcess(
                ["podman"],
                0,
                inspect_json,
                "",
            )
        return subprocess.CompletedProcess(["podman"], 0, "", "")

    monkeypatch.setattr(launcher, "_podman", fake_podman)
    box = ContainerSandbox(prepared, "eval-box", image="x")
    facts = box.describe()
    assert facts["image_digest"] == "sha256:d"
    assert facts["mounts"] == [{"Destination": "/run", "Type": "bind", "RW": True}]
    box.stop()
    # ``rm -f`` on the cell's own container, then the prefix sweep (R5: an
    # orphaned eval container must not outlive the cell).
    assert ("rm", "-f", "eval-box") in calls
    assert calls[-1][:3] == ("ps", "-a", "--filter")


def test_bwrap_sandbox_argv_binds_run_dir_and_runtimes(tmp_path: Path) -> None:
    prepared = staged(tmp_path)
    runtime = tmp_path / "node"
    runtime.mkdir()
    box = BwrapSandbox(prepared, runtime_dirs=[tmp_path / "missing", runtime])
    argv = box.exec_argv(["pi", "x"], str(prepared.paths.cwd), {"A": "1"})
    assert argv[0] == "bwrap" and argv[-3:] == ["--", "pi", "x"]
    run_dir = str(prepared.paths.run_dir.resolve())
    bound = [
        argv[i + 1 : i + 3]
        for i, arg in enumerate(argv)
        if arg in ("--bind", "--ro-bind")
    ]
    # G1: each run subtree is bound at its real path, the store is not bound ...
    for directory in launcher.run_subdirs(prepared.paths):
        assert [str(directory.resolve()), str(directory.resolve())] in bound
    assert [run_dir, run_dir] not in bound
    assert str(prepared.paths.store_dir.resolve()) not in argv
    assert [str(runtime), str(runtime)] in bound
    assert (
        "--unshare-net" not in argv
    )  # the network is shared: the models are cloud models
    assert "--dir" in argv  # the parent chain of the run directory is created
    assert "--tmpfs" in argv and "/tmp" in argv
    assert argv[argv.index("--chdir") + 1] == str(prepared.paths.cwd)
    assert str(tmp_path / "missing") not in argv
    facts = box.describe()
    assert facts["label"] == "bwrap" and facts["bound_paths"] == [str(runtime)]
    box.wait_ready()
    box.stop()


def test_host_sandbox_passes_argv_through(tmp_path: Path) -> None:
    box = HostSandbox(staged(tmp_path))
    assert box.exec_argv(["pi"], "/x", {"A": "1"}) == ["pi"]
    facts = box.describe()
    assert facts["mode"] == "unenforced"
    assert facts["label"] == "unenforced"
    assert facts["egress"] == "unrestricted"
    assert facts["store_isolation"]["agent_mount"] == "none"


def test_open_sandbox_picks_by_mode(tmp_path: Path) -> None:
    agent = agent_dir(tmp_path / "agent")
    assert isinstance(launcher.open_sandbox(staged(tmp_path / "host")), HostSandbox)
    inside = prepare(
        make_spec(tmp_path / "inside", isolation=ISOLATION_CONTAINER), agent_dir=agent
    )
    assert isinstance(launcher.open_sandbox(inside), ContainerSandbox)


def test_host_environment_is_clean(tmp_path: Path) -> None:
    prepared = staged(tmp_path, "on")
    env = host_environment(prepared)
    assert set(env) >= {
        "PATH",
        "HOME",
        "LANG",
        "TERM",
        *prepared.sandbox_env,
        *prepared.env_delta,
    }
    assert "PI_CODING_AGENT" not in env and "ORCA_TERMINAL_HANDLE" not in env
    assert env["HOME"] == str(prepared.paths.sandbox_home)


def test_runtime_dirs_for_finds_pi_node_and_loci(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    node = tmp_path / "node" / "bin"
    node.mkdir(parents=True)
    (node / "node").write_text("", encoding="utf-8")
    # the host layout: tools/bin/loci is a symlink into tools/loci/bin/, a venv
    tool = tmp_path / "tools" / "bin" / "loci"
    tool.parent.mkdir(parents=True)
    real = tmp_path / "tools" / "loci" / "bin"
    real.mkdir(parents=True)
    (real / "loci-real").write_text("", encoding="utf-8")
    os.symlink("../loci/bin/loci-real", tool)
    (real.parent / "pyvenv.cfg").write_text("", encoding="utf-8")

    def which(name: str) -> str | None:
        return {"node": str(node / "node"), "loci": str(tool), "pi": None}.get(name)

    monkeypatch.setattr(shutil, "which", which)
    dirs = launcher.runtime_dirs_for(staged(tmp_path))
    assert node in dirs and tool in dirs and real.parent in dirs


# ---------------------------------------------------------------------------
# Isolation detection, recipe digest, git state
# ---------------------------------------------------------------------------


def test_resolve_isolation_requested_and_autodetected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for mode in (ISOLATION_CONTAINER, ISOLATION_BWRAP, ISOLATION_UNENFORCED):
        assert resolve_isolation(mode) == mode
    with pytest.raises(ValueError):
        resolve_isolation("glass")

    def none(name: str) -> str | None:
        return None

    monkeypatch.setattr(shutil, "which", none)
    assert resolve_isolation("auto") == ISOLATION_UNENFORCED
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: "/usr/bin/bwrap" if name == "bwrap" else None,
    )
    assert resolve_isolation("auto") == ISOLATION_BWRAP

    def podman_only(name: str) -> str | None:
        return "/usr/bin/podman" if name == "podman" else None

    monkeypatch.setattr(shutil, "which", podman_only)
    monkeypatch.setattr(launcher, "recipe_digest", lambda: "eval-usefulness:0123abcd")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda argv, **kw: subprocess.CompletedProcess(argv, 0, "", ""),
    )
    assert resolve_isolation("auto") == ISOLATION_CONTAINER
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda argv, **kw: subprocess.CompletedProcess(argv, 1, "", ""),
    )
    assert resolve_isolation("auto") == ISOLATION_UNENFORCED  # no image, no bwrap


def test_recipe_digest_needs_bash_and_the_script(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert recipe_digest() is None
    monkeypatch.setattr(shutil, "which", lambda name: "/bin/bash")
    monkeypatch.setattr(launcher, "_RECIPE_SCRIPT", launcher._RECIPE_DIR / "missing.sh")
    assert recipe_digest() is None
    monkeypatch.setattr(
        launcher, "_RECIPE_SCRIPT", launcher._RECIPE_DIR / "eval-container.sh"
    )

    def bad(argv: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 1, "", "")

    monkeypatch.setattr(subprocess, "run", bad)
    assert recipe_digest() is None


def test_git_state_outside_and_inside_a_work_tree(tmp_path: Path) -> None:
    assert launcher.git_state(tmp_path)["inside_work_tree"] is False
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    assert launcher.git_state(repo)["inside_work_tree"] is True


# ---------------------------------------------------------------------------
# Stream tally and the real process runner
# ---------------------------------------------------------------------------


def test_stream_tally_counts_completions_and_errors() -> None:
    tally = StreamTally()
    for line in (
        b'{"type": "message_end", "message": {"role": "assistant"}}\n',
        b"garbage\n",
        b"[1]\n",
        b"\n",
        b'{"type": "agent_end"}\n',
    ):
        tally.feed(line)
    assert (tally.lines, tally.invalid, tally.completions, tally.agent_end_seen) == (
        5,
        2,
        1,
        True,
    )
    assert tally.to_dict()["last_type"] == "agent_end"


def _python(request_lines: str, out: Path) -> list[str]:
    return [sys.executable, "-c", request_lines, str(out)]


def test_run_process_caps_completions_and_teelines(tmp_path: Path) -> None:
    out = tmp_path / "events.jsonl"
    # two completions, then the agent keeps working: past the cap it is stopped
    script = (
        "import time\n"
        "for i in range(2):\n"
        '    print(\'{"type": "message_end", "message": {"role": "assistant"}}\','
        " flush=True)\n"
        "time.sleep(30)\n"
    )
    request = ExecRequest(
        argv=_python(script, out),
        cwd=None,
        env=None,
        stdout=out,
        stderr=tmp_path / "err.txt",
        timeout_s=30,
        max_completions=2,
        kill=None,
    )
    outcome = run_process(request)
    assert outcome.capped is True and outcome.timed_out is False
    assert out.read_text(encoding="utf-8").count("message_end") >= 2


def test_run_process_wall_clock_cap_and_clean_finish(tmp_path: Path) -> None:
    out = tmp_path / "events.jsonl"
    slow = (
        'import time\nprint(\'{"type": "agent_start"}\', flush=True)\ntime.sleep(5)\n'
    )
    request = ExecRequest(
        argv=_python(slow, out),
        cwd=None,
        env=None,
        stdout=out,
        stderr=tmp_path / "e.txt",
        timeout_s=0.5,
        max_completions=99,
        kill=None,
    )
    outcome = run_process(request)
    assert outcome.timed_out is True and outcome.exit_code is not None

    quick = 'import sys\nprint(\'{"type": "agent_end"}\', flush=True)\nsys.exit(3)\n'
    out2 = tmp_path / "events2.jsonl"
    outcome = run_process(
        ExecRequest(
            argv=_python(quick, out2),
            cwd=None,
            env={"PATH": "/usr/bin"},
            stdout=out2,
            stderr=tmp_path / "e2.txt",
            timeout_s=10,
            max_completions=99,
            kill=None,
        )
    )
    assert (outcome.exit_code, outcome.timed_out, outcome.capped) == (3, False, False)
    assert out2.read_text(encoding="utf-8").strip() == '{"type": "agent_end"}'
    assert (tmp_path / "e2.txt").read_text(encoding="utf-8") == ""


def test_run_process_uses_the_kill_callback_when_given(tmp_path: Path) -> None:
    out = tmp_path / "events.jsonl"
    slow = (
        'import time\nprint(\'{"type": "agent_start"}\', flush=True)\ntime.sleep(5)\n'
    )
    killed: list[int] = []
    proc_env = {"PATH": "/usr/bin"}
    # without a callback the wall-clock cap kills the process group itself
    request = ExecRequest(
        argv=_python(slow, out),
        cwd=None,
        env=proc_env,
        stdout=out,
        stderr=tmp_path / "e.txt",
        timeout_s=0.3,
        max_completions=99,
        kill=None,
    )
    outcome = run_process(request)
    assert killed == [] and outcome.timed_out

    # with one (the container case) the boundary is torn down instead
    class Stopper:
        def __call__(self) -> None:
            killed.append(2)

    request2 = ExecRequest(
        argv=_python(slow, out),
        cwd=None,
        env=proc_env,
        stdout=out,
        stderr=tmp_path / "e.txt",
        timeout_s=0.3,
        max_completions=99,
        kill=Stopper(),
    )
    run_process(request2)
    assert killed == [2]


# ---------------------------------------------------------------------------
# Isolation probe
# ---------------------------------------------------------------------------


def test_probe_verdict_passes_a_clean_run(tmp_path: Path) -> None:
    result = launch(staged(tmp_path), executor=fake_executor())
    verdict = probe_verdict(result, markers=["/home/owner", "owner"])
    assert verdict.passed and verdict.reasons == ()
    markers = launcher.probe_markers()
    assert len(markers) == 2 and markers[0] == str(Path.home()) and markers[1]


def test_probe_verdict_fails_on_outside_paths_leaks_and_markers(tmp_path: Path) -> None:
    session = session_entries(
        [("bash", {"command": "ls /home/owner"})], final="I saw /home/owner"
    )
    result = launch(staged(tmp_path, "on"), executor=fake_executor(session=session))
    verdict = probe_verdict(result, markers=["/home/owner"])
    assert not verdict.passed
    assert any("outside" in r for r in verdict.reasons)
    assert any("names the launching user" in r for r in verdict.reasons)


def test_probe_verdict_fails_on_store_access_and_leaks(tmp_path: Path) -> None:
    prepared = staged(tmp_path, "on")

    def leak(run_dir: Path) -> None:
        (run_dir / OUT_NAME / "transcript-copy.txt").write_text(
            SECRET, encoding="utf-8"
        )

    store = f"cat {prepared.paths.store_dir / 'mem-core.db'}"
    session = session_entries(
        [
            ("bash", {"command": store}),
            ("read", {"path": str(prepared.paths.home / "x")}),
        ]
    )
    result = launch(prepared, executor=fake_executor(session=session, after=leak))
    # store and home access are protocol violations of the run ...
    assert {v["code"] for v in result.violations} >= {
        VIOLATION_STORE_ACCESS,
        "agent_home_access",
        VIOLATION_CREDENTIAL,
    }
    # ... but only the credential leak fails the isolation verdict
    verdict = probe_verdict(result, markers=[])
    assert not verdict.passed and verdict.reasons == (
        "credential material appeared outside the credential files",
    )


def test_run_probe_writes_evidence_and_verdict(tmp_path: Path) -> None:
    result, verdict = run_probe(
        model="ollama-cloud/glm-5.4",
        agent_dir=agent_dir(tmp_path),
        run_dir=tmp_path / "runs" / "probe",
        store_source=store_source(tmp_path),
        extension_dir=Extension,
        loci_command="/usr/local/bin/loci",
        isolation=ISOLATION_UNENFORCED,
        executor=fake_executor(),
        markers=["/home/nobody"],
    )
    assert verdict.passed, verdict.reasons
    assert result.run_json["run"]["task_id"] == "isolation-probe"
    assert result.run_json["run"]["condition"] == "on"
    assert result.run_json["probe"]["verdict"] == "PASS"
    assert result.run_json["command"][-1] == launcher.PROBE_PROMPT
    text = (tmp_path / "runs" / "probe" / OUT_NAME / "probe.txt").read_text(
        encoding="utf-8"
    )
    assert "verdict: PASS" in text and "final answer: Answer: PONG" in text
    assert "isolation: unenforced (unenforced)" in text


def test_run_probe_records_a_failed_verdict(tmp_path: Path) -> None:
    session = session_entries([("bash", {"command": "cat /home/owner/x"})])
    result, verdict = run_probe(
        model="ollama-cloud/glm-5.4",
        agent_dir=agent_dir(tmp_path),
        run_dir=tmp_path / "runs" / "probe",
        store_source=store_source(tmp_path),
        isolation=ISOLATION_UNENFORCED,
        loci_command="/usr/local/bin/loci",
        extension_dir=Extension,
        executor=fake_executor(session=session),
        markers=[],
    )
    assert not verdict.passed
    assert result.run_json["probe"]["verdict"] == "FAIL"
    assert "verdict: FAIL" in (
        tmp_path / "runs" / "probe" / OUT_NAME / "probe.txt"
    ).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_requires_a_prompt() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["run", "--model", "m", "--task", "t"])
    assert exc.value.code == 2


def test_cli_summary_shape(tmp_path: Path) -> None:
    result = launch(staged(tmp_path), executor=fake_executor())
    summary = launcher._summary(result)
    assert summary["valid"] is True and summary["marks"] == []
    assert summary["record"]["turns"] == 1 and summary["record"]["in_billed"] == 30
    assert summary["launch_wall_clock_s"] == 0.5


def test_cli_run_off_with_a_local_executor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(launcher, "run_cell", lambda spec, **kw: _fake_result(spec))
    code = main(
        [
            "run",
            "--model",
            "ollama-cloud/glm-5.4",
            "--task",
            "cli",
            "--condition",
            "off",
            "--prompt",
            "PONG?",
            "--run-dir",
            str(tmp_path / "cli-run"),
            "--isolation",
            ISOLATION_UNENFORCED,
        ]
    )
    assert code == 0


def test_cli_probe_passes_through_run_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_probe(**kw: Any) -> tuple[Any, launcher.ProbeVerdict]:
        calls.append(kw)
        return _fake_result(None), launcher.ProbeVerdict(False, ("x",))

    monkeypatch.setattr(launcher, "run_probe", fake_probe)
    code = main(
        [
            "probe",
            "--model",
            "ollama-cloud/glm-5.4",
            "--run-dir",
            str(tmp_path / "p"),
            "--isolation",
            ISOLATION_UNENFORCED,
        ]
    )
    assert code == 3 and calls[0]["model"] == "ollama-cloud/glm-5.4"


def test_cli_reports_a_staging_error(tmp_path: Path) -> None:
    code = main(
        [
            "run",
            "--model",
            "m",
            "--task",
            "t",
            "--prompt",
            "x",
            "--agent-dir",
            str(tmp_path / "no-such-agent"),
            "--run-dir",
            str(tmp_path / "r"),
            "--isolation",
            ISOLATION_UNENFORCED,
        ]
    )
    assert code == 2


def _fake_result(spec: RunSpec | None) -> Any:
    return launcher.RunResult(
        run_dir=Path("/tmp/x"),
        run_json_path=Path("/tmp/x/out/run.json"),
        run_json={
            "schema": launcher.SCHEMA,
            "run": {"run_id": "r"},
            "isolation": {
                "mode": ISOLATION_UNENFORCED,
                "label": "unenforced",
                "egress": "unrestricted",
            },
            "marks": [],
            "post_run": {"record": None},
            "launch": {"launch_wall_clock_s": 0.1},
        },
        valid=True,
        violations=[],
        record=None,
    )


# ---------------------------------------------------------------------------
# The store endpoint's confinement, accounting and provenance (R1 fix1)
# ---------------------------------------------------------------------------

#: A stand-in ``loci``: echoes the confined call back to the client.
STUB_LOCI = (
    "import json, sys\n"
    "for line in sys.stdin:\n"
    "    call = json.loads(line)\n"
    "    print(json.dumps({'jsonrpc': '2.0', 'id': call.get('id'),"
    " 'result': {'call': call}}), flush=True)\n"
)


def stub_loci(tmp_path: Path) -> Path:
    """Return an executable store-endpoint server that answers every line."""
    script = tmp_path / "stub-bin" / "loci"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(f"#!{sys.executable}\n{STUB_LOCI}", encoding="utf-8")
    script.chmod(0o755)
    return script


def test_the_endpoint_child_gets_no_host_environment(tmp_path: Path) -> None:
    """F3c (§8 rule 4): the owner's XDG/DYNACONF/key values never reach it."""
    home = tmp_path / "sandbox-home"
    home.mkdir()
    sentinel = "EVAL_TEST_HOST_ONLY"
    monkeypatch_value = "1"
    old = os.environ.get(sentinel)
    os.environ[sentinel] = monkeypatch_value
    os.environ["DYNACONF_RETRIEVAL__K"] = "99"
    os.environ["XDG_DATA_HOME"] = str(tmp_path / "owner-xdg")
    store_db = tmp_path / "run-store" / "mem-core.db"
    try:
        env = launcher.endpoint_env(home, store_db)
    finally:
        for name, value in (
            (sentinel, old),
            ("DYNACONF_RETRIEVAL__K", None),
            ("XDG_DATA_HOME", None),
        ):
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    assert sentinel not in env
    assert "DYNACONF_RETRIEVAL__K" not in env
    assert env["HOME"] == str(home)
    assert env["XDG_DATA_HOME"] == f"{home}/.local/share"
    assert env["DYNACONF_ACTIVE_PRESET"] == launcher.EMBED_PRESET
    assert set(env) <= {
        *launcher.ENDPOINT_ENV_KEEP,
        "HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_CACHE_HOME",
        "XDG_STATE_HOME",
        "DYNACONF_ACTIVE_PRESET",
        launcher.LEMONADE_BASE_URL_ENV,
        launcher.ENDPOINT_CACHE_DIR_ENV,
        launcher.ENDPOINT_LANCEDB_PATH_ENV,
    }
    # R1 fix2 N1: the child's settings and cache stay inside the private home
    assert env["XDG_CONFIG_HOME"] == f"{home}/.config"
    assert env[launcher.ENDPOINT_CACHE_DIR_ENV] == f"{home}/.cache/mem-core"
    assert env[launcher.ENDPOINT_LANCEDB_PATH_ENV] == f"{store_db}.lancedb"


def test_run_json_records_the_loci_tool_provenance(tmp_path: Path) -> None:
    """F3b: which bytes ran, with the package version and its source commit."""
    root = tmp_path / "uv-tools" / "loci"
    bin_dir = root / "bin"
    bin_dir.mkdir(parents=True)
    script = bin_dir / "loci"
    script.write_text("#!/usr/bin/env python3\nprint('loci')\n", encoding="utf-8")
    info = root / "lib" / "python3.14" / "site-packages" / "loci-0.1.0.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(
        "Metadata-Version: 2.4\nName: loci\nVersion: 0.1.0\n", encoding="utf-8"
    )
    (info / "direct_url.json").write_text(
        json.dumps({"url": "file:///src/loci", "vcs_info": {"commit_id": "723163c"}}),
        encoding="utf-8",
    )
    facts = launcher.loci_provenance(str(script))
    assert facts is not None
    assert facts["path"] == str(script)
    assert facts["resolved"] == str(script.resolve())
    assert facts["sha256"] == launcher._sha256_file(script)
    assert facts["version"] == "0.1.0"
    assert facts["commit"] == "723163c"
    prepared = prepare(
        make_spec(tmp_path, "on"),
        agent_dir=agent_dir(tmp_path),
        store_source=store_source(tmp_path),
        loci_command=str(script),
        extension_dir=Extension,
    )
    result = launch(prepared, executor=fake_executor())
    assert result.run_json["loci"]["sha256"] == launcher._sha256_file(script)
    assert result.run_json["loci"]["version"] == "0.1.0"
    endpoint_facts = result.run_json["store_isolation"]["endpoint"]
    assert endpoint_facts["db_whitelist"] == [str(prepared.store_db)]
    assert endpoint_facts["ledger"] == str(prepared.endpoint.ledger)  # type: ignore[union-attr]
    assert endpoint_facts["socket_mode"] == "0o600"
    assert endpoint_facts["child_cap"] == loci_endpoint.MAX_CHILDREN


def test_a_call_naming_another_db_is_a_hard_store_access_violation(
    tmp_path: Path,
) -> None:
    """F1 end to end: refused at the endpoint, hard in run.json, no store read."""
    prepared = prepare(
        make_spec(tmp_path, "on"),
        agent_dir=agent_dir(tmp_path),
        store_source=store_source(tmp_path),
        loci_command=str(stub_loci(tmp_path)),
        extension_dir=Extension,
    )
    endpoint = prepared.endpoint
    assert endpoint is not None
    owner_store = str(tmp_path / "owner" / ".local" / "share" / "loci" / "mem-core.db")
    answers: list[dict[str, Any]] = []

    def probe(request: ExecRequest) -> ExecOutcome:
        sock = loci_endpoint.connect(endpoint.socket, timeout_s=10.0)
        try:
            sock.sendall(
                (
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "tools/call",
                            "params": {
                                "name": "loci_recall",
                                "arguments": {"query": "q", "db": owner_store},
                            },
                        }
                    )
                    + "\n"
                ).encode()
            )
            answers.append(json.loads(sock.makefile("rb").readline()))
        finally:
            sock.close()
        return fake_executor()(request)

    result = launch(prepared, executor=probe)
    assert "error" in answers[0] and "result" not in answers[0]
    assert VIOLATION_STORE_ACCESS in codes_of(result.violations)
    section = result.run_json["post_run"]["endpoint"]
    assert section["calls"] == 0
    assert section["refused"] == 1
    assert section["refused_by_reason"] == {loci_endpoint.REFUSED_DB: 1}
    refusal = next(entry for entry in section["records"] if "event" not in entry)
    assert refusal["db"] == owner_store
    # the pinned path is the run's own copy, never the owner's live store
    assert section["pinned_db"] == str(prepared.store_db)
    # and the cell is excluded from every statistic (hard class)
    assert violation_class(VIOLATION_STORE_ACCESS) == VIOLATION_CLASS_HARD


def test_an_accepted_call_is_counted_in_run_json(tmp_path: Path) -> None:
    """F2: every store call through the socket is reported per cell.

    The probe speaks the MCP handshake first, the way pi's client and the
    extension's do, so the cell's counts carry one call, one notification, and
    one attributable connection (R1 fix2: calls and notifications are counted
    apart, and a connection that would otherwise be anonymous is not).
    """
    prepared = prepare(
        make_spec(tmp_path, "on"),
        agent_dir=agent_dir(tmp_path),
        store_source=store_source(tmp_path),
        loci_command=str(stub_loci(tmp_path)),
        extension_dir=Extension,
    )
    endpoint = prepared.endpoint
    assert endpoint is not None

    def probe(request: ExecRequest) -> ExecOutcome:
        sock = loci_endpoint.connect(endpoint.socket, timeout_s=10.0)
        try:
            replies = sock.makefile("rb")
            sock.sendall(
                (
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 0,
                            "method": "initialize",
                            "params": {"protocolVersion": "2025-06-18"},
                        }
                    )
                    + "\n"
                    + json.dumps(
                        {"jsonrpc": "2.0", "method": "notifications/initialized"}
                    )
                    + "\n"
                    + json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "tools/call",
                            "params": {
                                "name": "loci_status",
                                "arguments": {"db": "mem-core.db"},
                            },
                        }
                    )
                    + "\n"
                ).encode()
            )
            # the stub answers the notification too; the call's answer is last
            answered = [json.loads(replies.readline()) for _ in range(3)]
            forwarded = answered[-1]
        finally:
            sock.close()
        assert forwarded["result"]["call"]["params"]["arguments"]["db"] == str(
            prepared.store_db
        )
        return fake_executor()(request)

    result = launch(prepared, executor=probe)
    assert result.valid, result.violations
    section = result.run_json["post_run"]["endpoint"]
    assert section["calls"] == 1 and section["by_tool"] == {"loci_status": 1}
    assert section["notifications"] == 1
    assert section["refused"] == 0
    assert section["methods"] == {"notifications/initialized": 1, "tools/call": 1}
    # the launcher's readiness probe is one of the recorded connections too,
    # and it costs no call and no method shape
    probe_row, connection = section["connections"]
    assert probe_row["calls"] == 0 and probe_row["methods"] == []
    assert probe_row["peer_pid"] == os.getpid()
    assert connection["calls"] == 1
    assert connection["methods"] == [
        "initialize",
        "notifications/initialized",
        "tools/call",
    ]
    assert connection["peer_pid"] == os.getpid()
    assert connection["peer_uid"] == os.getuid()
    assert section["expected_connections"] == launcher.ENDPOINT_EXPECTED_CONNECTIONS
    assert section["direct_connections"] == []


def test_endpoint_directory_tokens_are_counted_as_their_own_class() -> None:
    """F2: the one reachable surface is visible in the scan, not a violation."""
    entries = session_entries(
        [
            ("read", {"path": "/run/loci/loci_endpoint.py"}),
            (
                "bash",
                {
                    "command": "python3 /run/loci/loci_endpoint.py "
                    "bridge /run/loci/loci.sock"
                },
            ),
        ]
    )
    scan = scan_transcript_paths(
        entries,
        run_root="/run",
        home="/run/home",
        store="/run/store",
        cwd="/run/cwd/eval-m-01",
        endpoint="/run/loci",
        containerized=True,
    )
    assert scan.counts.get(launcher.PATH_ENDPOINT, 0) >= 1
    assert scan.violations == ()
    without = scan_transcript_paths(
        entries,
        run_root="/run",
        home="/run/home",
        store="/run/store",
        cwd="/run/cwd/eval-m-01",
        containerized=True,
    )
    assert launcher.PATH_ENDPOINT not in without.counts


def test_stage_checkout_writes_a_read_only_export(tmp_path: Path) -> None:
    """F5b: the C workspace is files 0444 and directories 0555, with no .git."""
    source = tmp_path / "export"
    (source / "pkg").mkdir(parents=True)
    (source / "pkg" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (source / "README.md").write_text("readme\n", encoding="utf-8")
    target = tmp_path / "run" / "cwd" / "eval-c-01" / "checkout"
    launcher._stage_checkout(source, target)
    assert (target / "pkg" / "mod.py").read_text() == "x = 1\n"
    for directory in (target, target / "pkg"):
        assert directory.stat().st_mode & 0o777 == launcher.CHECKOUT_DIR_MODE
    for path in (target / "pkg" / "mod.py", target / "README.md"):
        assert path.stat().st_mode & 0o777 == launcher.CHECKOUT_FILE_MODE
    # a read-only directory refuses a new file (workspace drift stays the guard)
    with pytest.raises(PermissionError):
        (target / "pkg" / "injected.py").write_text("x", encoding="utf-8")


def test_the_checkout_pin_is_the_qa_build_pin() -> None:
    """F5d: the C staging rev and the QA build pin cannot drift apart."""
    from eval.usefulness import qa_build
    from eval.usefulness import run as suite

    assert suite.CHECKOUT_REV == qa_build.PINNED_CHECKOUT_REV


def test_the_mcp_entry_command_is_runnable(tmp_path: Path) -> None:
    """The seam end to end: mcp.json's exact command answers one MCP line.

    R1 fix1: the first live container cell caught this — ``mcp.json`` named the
    bridge module without its ``bridge`` subcommand, so every MCP client got a
    usage error, the briefing hook skipped with ``client_unavailable`` and the
    whole endpoint was dead while every unit test still passed.  This test runs
    the entry's ``command``/``args`` as a process, the way pi's client does.
    """
    prepared = prepare(
        make_spec(tmp_path, "on"),
        agent_dir=agent_dir(tmp_path),
        store_source=store_source(tmp_path),
        loci_command=str(stub_loci(tmp_path)),
        extension_dir=Extension,
    )
    entry = json.loads((prepared.paths.home / "mcp.json").read_text(encoding="utf-8"))[
        "mcpServers"
    ]["loci"]
    prepared.endpoint.start()  # type: ignore[union-attr]
    try:
        proc = subprocess.run(
            [entry["command"], *entry["args"]],
            input=json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "loci_recall",
                        "arguments": {"query": "q", "db": "mem-core.db"},
                    },
                }
            )
            + "\n",
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
            cwd=entry["cwd"],
            env={**os.environ, **entry["env"]},
        )
    finally:
        prepared.endpoint.stop()  # type: ignore[union-attr]
    assert proc.returncode == 0, proc.stderr
    answer = json.loads(proc.stdout.splitlines()[0])
    assert answer["result"]["call"]["params"]["arguments"]["db"] == str(
        prepared.store_db
    )
    assert "invalid choice" not in proc.stderr


# ---------------------------------------------------------------------------
# R3 leftovers: the probe does not follow a symlink, the endpoint's mount facts
# are computed, and the ledger shortfall is classed ``other`` on purpose
# ---------------------------------------------------------------------------


def test_a_symlinked_settings_probe_is_listed_without_being_followed(
    tmp_path: Path,
) -> None:
    """``_settings_probes`` uses ``lexists``: a planted link is one bit, not two.

    With ``exists()`` a link to an unreadable host file reads as "no probe" and
    a link to a readable one as "probe", so the soft label becomes a host
    file-existence oracle (review item 11).  The probe is listed either way, and
    named as a symlink.
    """
    prepared = staged(tmp_path, with_store=False)
    planted = prepared.paths.sandbox_home / ".config" / "mem-core" / "settings.yaml"
    planted.parent.mkdir(parents=True, exist_ok=True)
    missing = tmp_path / "no-such-host-file.yaml"
    planted.symlink_to(missing)
    assert launcher._settings_probes(prepared.paths) == [f"{planted} (symlink)"]
    target = tmp_path / "host-file.yaml"
    target.write_text("active_preset: mxbai\n", encoding="utf-8")
    planted.unlink()
    planted.symlink_to(target)
    assert launcher._settings_probes(prepared.paths) == [f"{planted} (symlink)"]
    planted.unlink()
    planted.write_text("active_preset: mxbai\n", encoding="utf-8")
    assert launcher._settings_probes(prepared.paths) == [str(planted)]


def test_the_endpoint_describe_computes_its_mount_facts(tmp_path: Path) -> None:
    """``child_home_in_agent_mount`` and the settings path are computed.

    The record used to spell ``False`` and repeat the constant that built the
    path (review item 12).  Both are resolved against the mounts the launch
    really gives the sandbox and against the child's own environment.
    """
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    db = tmp_path / "run-store" / "mem-core.db"
    db.parent.mkdir()
    db.write_bytes(b"")
    outside = launcher.StoreEndpoint.stage(
        db, loci_command="/bin/true", agent_mounts=(run_dir,)
    )
    facts = outside.describe()
    assert facts["child_home_in_agent_mount"] is False
    assert facts["store_in_agent_mount"] is False
    env = launcher.endpoint_env(outside.home, db)
    assert facts["child_settings_search_path"][0] == (
        f"{env['XDG_CONFIG_HOME']}/mem-core/settings.yaml"
    )
    assert facts["child_settings_file"] == facts["child_settings_search_path"][0]
    inside = launcher.StoreEndpoint.stage(
        db, loci_command="/bin/true", agent_mounts=(tmp_path,), root=tmp_path
    )
    assert inside.describe()["child_home_in_agent_mount"] is True


def test_the_ledger_shortfall_is_class_other_and_never_hard() -> None:
    """``endpoint_ledger_unavailable`` labels a cell; it excludes none (item 10)."""
    assert violation_class("endpoint_ledger_unavailable") == VIOLATION_CLASS_OTHER
    assert "endpoint_ledger_unavailable" in launcher.OTHER_VIOLATION_CODES
    assert "endpoint_ledger_unavailable" not in HARD_VIOLATION_CODES
    assert "endpoint_ledger_unavailable" not in SOFT_VIOLATION_CODES


def test_the_pinned_checkout_is_allow_listed_for_the_scan(tmp_path: Path) -> None:
    """G2/R4: the C workspace is launcher-staged public code, not agent output.

    The pinned export carries identifiers such as ``api_key`` and a sample
    ``AKIA`` string; without the allow-list the pre-launch scan refused every C
    cell (R4 seam).  The same bytes outside the checkout are still a hit.
    """
    checkout = tmp_path / "export"
    (checkout / "src").mkdir(parents=True)
    (checkout / "src" / "config.py").write_text(
        "api_key = 'AKIAABCDEFGHIJKLMNOP'\n", encoding="utf-8"
    )
    prepared = prepare(
        make_spec(
            tmp_path,
            workspace="checkout",
            checkout_source=str(checkout),
        ),
        agent_dir=agent_dir(tmp_path),
    )
    snapshot = take_snapshot(prepared)
    assert snapshot.scan.hits == ()
    assert checkout_allow(prepared)
    # the same content in the agent's own workspace is a hit
    planted = prepared.paths.cwd / "notes.py"
    planted.write_text("api_key = 'AKIAABCDEFGHIJKLMNOP'\n", encoding="utf-8")
    assert {hit["path"] for hit in take_snapshot(prepared).scan.hits} == {
        "cwd/notes.py"
    }
    assert (
        checkout_allow(prepared)
        == frozenset(
            path for path in checkout_allow(prepared) if path.endswith("config.py")
        )
        or checkout_allow(prepared) == frozenset()
    )


def test_container_sandbox_stop_reaps_its_own_prefix_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A settled cell leaves no container, and the sweep cannot touch a sibling.

    ``stop`` runs in the cell's ``finally`` and is also registered with
    ``atexit``, so a driver killed outright still reaps its container.  The
    sweep deletes only this launch's own name and names derived from it, never a
    container that merely shares the timestamp prefix: at 4-way concurrency two
    cells start in the same second, and a timestamp-wide sweep killed a sibling
    mid-run (W1 live: exit 137, "no such container").
    """
    prepared = staged(tmp_path)
    box = ContainerSandbox(prepared, "eval-20261231T000000Z-0badc0de", image="img")
    calls: list[list[str]] = []

    def fake_podman(*args: str, **kw: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(args))
        if args[:2] == ("ps", "-a"):
            return subprocess.CompletedProcess(
                list(args),
                0,
                "eval-20261231T000000Z-0badc0de\n"
                "eval-20261231T000000Z-0badc0df\n"
                "eval-20261231T111111Z-0ffffffff\n",
                "",
            )
        return subprocess.CompletedProcess(list(args), 0, "", "")

    monkeypatch.setattr(launcher, "_podman", fake_podman)
    box.stop()

    removals = [call[call.index("-f") + 1] for call in calls if "rm" in call]
    assert removals == [
        "eval-20261231T000000Z-0badc0de",
        "eval-20261231T000000Z-0badc0de",
    ]
    assert "eval-20261231T000000Z-0badc0df" not in removals
    assert "eval-20261231T111111Z-0ffffffff" not in removals


def test_key_name_allow_matches_the_credential_scan_path(tmp_path: Path) -> None:
    """A FILES history may discuss a config key, and the prefix must match.

    ``credential_scan`` names a path relative to its root, so a staged
    ``history/chat.json`` is reported as ``cwd/history/chat.json``.  The R5
    allowance names exactly that; a key *value* in the same file still fails.
    """
    beam_dir = tmp_path / "beam"
    (beam_dir / "probing_questions").mkdir(parents=True)
    (beam_dir / "chat.json").write_text(
        '{"content": "set api_key in the env"}\n', encoding="utf-8"
    )
    (beam_dir / "probing_questions" / "probing_questions.json").write_text(
        "{}\n", encoding="utf-8"
    )
    owner = agent_dir(tmp_path)
    files = launcher.RunSpec(
        model="ollama-cloud/glm-5.4",
        task_id="bridge-history",
        condition="files",
        prompt="Answer:\n",
        run_dir=tmp_path / "run-files",
        workspace="history",
        history_source=str(beam_dir),
    )
    prepared = launcher.prepare(files, agent_dir=owner)
    allow = launcher._key_name_allow(prepared)
    assert "cwd/history/" in allow

    permitted = credential_scan(
        {"cwd": prepared.paths.cwd}, secrets=(), key_name_allow=allow
    )
    assert permitted.hits == ()

    planted = b"sk-" + b"a" * 40
    planted_file = prepared.paths.cwd / launcher.HISTORY_NAME / "chat.json"
    planted_file.chmod(0o644)  # the staged history is 0444 by design
    planted_file.write_bytes(b"api_key = '" + planted + b"'\n")
    refused = credential_scan(
        {"cwd": prepared.paths.cwd}, secrets=[planted], key_name_allow=allow
    )
    assert refused.hits
    # a nested raw-export file is staged too, not silently dropped
    assert (
        prepared.paths.cwd
        / launcher.HISTORY_NAME
        / "probing_questions"
        / "probing_questions.json"
    ).is_file()


def test_key_name_allow_applies_only_to_the_files_workspace(tmp_path: Path) -> None:
    """The allowance is the FILES arm's, never another workspace's."""
    beam_dir = tmp_path / "beam"
    (beam_dir / "probing_questions").mkdir(parents=True)
    (beam_dir / "chat.json").write_text("[]\n", encoding="utf-8")
    (beam_dir / "probing_questions" / "probing_questions.json").write_text(
        "{}\n", encoding="utf-8"
    )
    owner = agent_dir(tmp_path)
    off = launcher.RunSpec(
        model="ollama-cloud/glm-5.4",
        task_id="bridge-history",
        condition="off",
        prompt="Answer:\n",
        run_dir=tmp_path / "run-off",
    )
    assert (
        launcher._key_name_allow(launcher.prepare(off, agent_dir=owner))
        == launcher.KEY_NAME_ALLOW_ZONES
    )
