"""The endpoint child's home is the launcher's, never the agent's (R1 fix2, N1).

The re-review (R1 fix1, ``/tmp/r1fix1-review-r2.md``) proved the blocker by
hand: a ``settings.yaml`` planted in the sandbox home — ``HOME`` and
``XDG_CONFIG_HOME`` of the fix1 endpoint child — changed the next connection's
``loci_fetch`` (``retrieval.fetch_max_chars: 5`` cut it from 240 to 56
characters) and made ``vector_index.store: lance`` take effect.  The child now
runs in its own private home, so mem_core's user settings file (resolved by
``platformdirs.user_config_dir("mem-core")`` under ``XDG_CONFIG_HOME``) cannot
be one the agent writes.

These tests drive the real seam: a real endpoint, a real socket, and a child
that loads mem_core's settings the way the loci server does.  The child is a
stand-in server, so no embedder and no image is needed.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from eval.usefulness import loci_endpoint
from eval.usefulness.launchers import pi as launcher

#: A stdio MCP stand-in that reports what mem_core resolved for it.
SETTINGS_SERVER = (
    "import json, os, sys\n"
    "from mem_core.config import load_settings, user_settings_file\n"
    "try:\n"
    "    settings = load_settings()\n"
    "    error = None\n"
    "except Exception as exc:\n"
    "    settings = None\n"
    "    error = f'{type(exc).__name__}: {exc}'\n"
    "for line in sys.stdin:\n"
    "    call = json.loads(line)\n"
    "    if settings is None:\n"
    "        report = {'error': error}\n"
    "    else:\n"
    "        path = user_settings_file()\n"
    "        report = {\n"
    "            'active_preset': settings.active_preset,\n"
    "            'model_id': settings.active.model_id,\n"
    "            'fetch_max_chars': settings.retrieval.fetch_max_chars,\n"
    "            'cache_dir': str(settings.cache_dir),\n"
    "            'vector_store': settings.vector_index.store,\n"
    "            'settings_file': str(path),\n"
    "            'settings_file_exists': path.exists(),\n"
    "            'home': os.environ.get('HOME'),\n"
    "            'xdg_config_home': os.environ.get('XDG_CONFIG_HOME'),\n"
    "            'cwd': os.getcwd(),\n"
    "        }\n"
    "    print(json.dumps({'jsonrpc': '2.0', 'id': call.get('id'),"
    " 'result': report}), flush=True)\n"
)

#: The hostile settings file of the re-review's proof run, verbatim in intent:
#: a short fetch window, the ambient preset, a host cache path and a vector
#: store the run does not have.
HOSTILE_SETTINGS = (
    "active_preset: mxbai\n"
    "cache_dir: /home/someone/.cache/mem-core\n"
    "retrieval:\n"
    "  fetch_max_chars: 5\n"
    "vector_index:\n"
    "  store: lance\n"
    "  lancedb_path: /home/someone/.local/share/loci/mem-core.db.lancedb\n"
)


def stage_store(tmp_path: Path) -> tuple[Path, Path]:
    """Return ``(run_dir, store_db)`` of a staged run with an agent home."""
    run_dir = tmp_path / "runs" / "cell"
    (run_dir / "sandbox-home" / ".config").mkdir(parents=True)
    for name in (".local/share", ".cache", ".local/state"):
        (run_dir / "sandbox-home" / name).mkdir(parents=True, exist_ok=True)
    store = tmp_path / "runs" / "cell-store"
    store.mkdir(parents=True)
    db = store / "mem-core.db"
    db.write_bytes(b"")
    return run_dir, db


def start_endpoint(store_db: Path, tmp_path: Path) -> launcher.StoreEndpoint:
    """Stage and start an endpoint whose child reports its own settings."""
    script = tmp_path / "stub-bin" / "loci"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(f"#!{sys.executable}\n{SETTINGS_SERVER}", encoding="utf-8")
    script.chmod(0o755)
    endpoint = launcher.StoreEndpoint.stage(store_db, loci_command=str(script))
    endpoint.start()
    return endpoint


def ask(endpoint: launcher.StoreEndpoint) -> dict[str, Any]:
    """Send one ``tools/call`` through the socket and return the child's report."""
    sock = loci_endpoint.connect(endpoint.socket, timeout_s=10.0)
    try:
        replies = sock.makefile("rb")
        sock.sendall(
            (
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {
                            "name": "loci_fetch",
                            "arguments": {"memory_id": "abc", "query": "q"},
                        },
                    }
                )
                + "\n"
            ).encode()
        )
        return dict(json.loads(replies.readline())["result"])
    finally:
        sock.close()


def test_the_child_home_is_launcher_private_and_outside_every_mount(
    tmp_path: Path,
) -> None:
    """N1: a 0700 home beside the endpoint, not the agent's writable home."""
    run_dir, db = stage_store(tmp_path)
    endpoint = start_endpoint(db, tmp_path)
    try:
        home = endpoint.home
        assert home.stat().st_mode & 0o777 == launcher.ENDPOINT_HOME_MODE == 0o700
        assert home.is_dir()
        # not under the run directory, which is what the sandbox mounts
        assert run_dir not in home.parents
        assert Path(endpoint.directory) not in home.parents
        # and the sandbox home is not the child's home or config root
        assert home != run_dir / "sandbox-home"
        reported = ask(endpoint)
        assert reported["home"] == str(home)
        assert reported["xdg_config_home"] == str(home / ".config")
        assert reported["settings_file"] == str(
            home / ".config" / "mem-core" / "settings.yaml"
        )
        assert reported["settings_file_exists"] is False
        assert reported["cwd"] == str(db.parent)
    finally:
        endpoint.stop()
    assert not home.exists()  # stopped endpoints leave nothing behind


def test_a_hostile_settings_file_in_the_sandbox_home_changes_nothing(
    tmp_path: Path,
) -> None:
    """N1 regression: the re-review's proof run, replayed against the fix.

    Without the planted file and with it, the child resolves the same preset,
    the same fetch window, the same cache directory and the same vector store:
    the launcher's pins and the package defaults, never the agent's file.
    """
    run_dir, db = stage_store(tmp_path)
    baseline_endpoint = start_endpoint(db, tmp_path)
    try:
        baseline = ask(baseline_endpoint)
    finally:
        baseline_endpoint.stop()
    # the private home is a fresh temp directory per endpoint: compare the
    # resolved settings, not that path
    for key in ("home", "xdg_config_home", "settings_file", "cache_dir"):
        baseline.pop(key)
    hostile = run_dir / "sandbox-home" / ".config" / "mem-core" / "settings.yaml"
    hostile.parent.mkdir(parents=True)
    hostile.write_text(HOSTILE_SETTINGS, encoding="utf-8")
    planted_endpoint = start_endpoint(db, tmp_path)
    try:
        planted = ask(planted_endpoint)
        assert planted["settings_file_exists"] is False
        cache_dir = str(planted["cache_dir"])
        for key in ("home", "xdg_config_home", "settings_file", "cache_dir"):
            planted.pop(key)
        assert planted == baseline
        # the cache is inside the endpoint's private home, not a host path
        assert cache_dir.startswith(str(planted_endpoint.home))
        assert "someone" not in cache_dir
        # the values the hostile file asked for are not in force
        assert planted["active_preset"] == launcher.EMBED_PRESET == "lemonade-embed"
        assert planted["model_id"] == "Qwen3-Embedding-0.6B-GGUF"
        assert planted["fetch_max_chars"] == 2048  # not the planted 5
        assert planted["vector_store"] == "sqlite"  # not the planted lance
    finally:
        planted_endpoint.stop()


def test_the_planted_settings_file_is_counted_not_just_ignored(
    tmp_path: Path,
) -> None:
    """N1: an inert probe is still visible in the cell's endpoint record."""
    prepared = launcher.prepare(
        _spec(tmp_path),
        agent_dir=_agent_dir(tmp_path),
        store_source=_store_source(tmp_path),
        loci_command=str(_stub_loci(tmp_path)),
        extension_dir=EXTENSION,
    )
    hostile = prepared.paths.sandbox_home / ".config" / "mem-core" / "settings.yaml"
    hostile.parent.mkdir(parents=True, exist_ok=True)
    hostile.write_text(HOSTILE_SETTINGS, encoding="utf-8")
    section, violations = launcher.endpoint_report(prepared)
    codes = [item["code"] for item in violations]
    assert launcher.VIOLATION_ENDPOINT_SETTINGS in codes
    assert launcher.violation_class(launcher.VIOLATION_ENDPOINT_SETTINGS) == (
        launcher.VIOLATION_CLASS_SOFT
    )
    assert section["settings_probes"] == [str(hostile)]
    child_home = section["child_home"]
    assert child_home is not None
    assert str(prepared.paths.sandbox_home) not in child_home
    prepared.endpoint.stop()  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# A minimal prepared run, for the counting test only (the seam tests above
# need no run directory at all).
# ---------------------------------------------------------------------------


EXTENSION = "/opt/src/loci/extensions/orca-loci-memory"


def _spec(tmp_path: Path) -> launcher.RunSpec:
    return launcher.RunSpec(
        model="ollama-cloud/glm-5.4",
        task_id="smoke-0",
        condition="on",
        prompt="Reply with exactly one word: PONG",
        run_dir=tmp_path / "runs" / "counting",
        thinking="off",
    )


def _agent_dir(tmp_path: Path) -> Path:
    agent = tmp_path / "agent"
    agent.mkdir(parents=True, exist_ok=True)
    for name in launcher.CREDENTIAL_FILES:
        path = agent / name
        path.write_text('{"providers": {}}', encoding="utf-8")
    return agent


def _store_source(tmp_path: Path) -> Path:
    source = tmp_path / "live" / "mem-core.db"
    source.parent.mkdir(parents=True, exist_ok=True)
    import sqlite3

    conn = sqlite3.connect(str(source))
    try:
        conn.execute(
            "CREATE TABLE memories (memory_id TEXT PRIMARY KEY, project TEXT,"
            " topic_id TEXT, created_at TEXT, content TEXT, embedding BLOB)"
        )
        conn.commit()
    finally:
        conn.close()
    return source


def _stub_loci(tmp_path: Path) -> Path:
    script = tmp_path / "stub-bin" / "loci"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(f"#!{sys.executable}\n{SETTINGS_SERVER}", encoding="utf-8")
    script.chmod(0o755)
    return script


def test_a_direct_client_under_the_cap_is_soft_counted_and_attributable(
    tmp_path: Path,
) -> None:
    """N4: a raw client under the child cap is a soft label, not an exclusion.

    The endpoint cannot tell a same-uid client's intent apart, but it can name
    it: the connection record carries the peer pid and the method shape, and a
    call with no ``initialize`` before it is the soft ``endpoint_direct_client``
    code — never the hard one, because such a client has no more power than the
    named ``mcp__loci__*`` tools.
    """
    prepared = launcher.prepare(
        _spec(tmp_path),
        agent_dir=_agent_dir(tmp_path),
        store_source=_store_source(tmp_path),
        loci_command=str(_stub_loci(tmp_path)),
        extension_dir=EXTENSION,
    )
    endpoint = prepared.endpoint
    assert endpoint is not None
    endpoint.start()
    try:
        sock = loci_endpoint.connect(endpoint.socket, timeout_s=10.0)
        try:
            replies = sock.makefile("rb")
            sock.sendall(
                (
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "tools/call",
                            "params": {"name": "loci_status", "arguments": {}},
                        }
                    )
                    + "\n"
                ).encode()
            )
            replies.readline()
        finally:
            sock.close()
    finally:
        endpoint.stop()
    section, violations = launcher.endpoint_report(prepared)
    codes = [item["code"] for item in violations]
    assert launcher.VIOLATION_ENDPOINT_DIRECT_CLIENT in codes
    assert launcher.VIOLATION_STORE_ACCESS not in codes  # soft, never hard
    assert launcher.violation_class(launcher.VIOLATION_ENDPOINT_DIRECT_CLIENT) == (
        launcher.VIOLATION_CLASS_SOFT
    )
    assert section["calls"] == 1
    (row,) = [item for item in section["connections"] if item["calls"] == 1]
    assert row["peer_pid"] == os.getpid()
    assert "initialize" not in row["methods"]
    assert section["direct_connections"] == [row["conn"]]


def test_a_failed_start_raises_endpoint_error_and_leaves_no_directory(
    tmp_path: Path,
) -> None:
    """N6: the endpoint's start/stop lifecycle is proven on the failure path."""
    _run_dir, db = stage_store(tmp_path)
    endpoint = launcher.StoreEndpoint.stage(db, loci_command="/bin/false")
    module = endpoint.directory / launcher.ENDPOINT_MODULE_NAME
    module.unlink()  # the interpreter cannot open the script: it exits at once
    with pytest.raises(launcher.EndpointError, match="store endpoint exited"):
        endpoint.start()
    assert endpoint.process is None
    assert not endpoint.directory.exists()
    assert not endpoint.home.exists()
    endpoint.stop()  # idempotent
