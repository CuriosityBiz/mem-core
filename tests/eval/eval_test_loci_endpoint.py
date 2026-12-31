"""Tests for the store endpoint and its stdio bridge (G1).

The endpoint owns the run store on the launcher side and serves the loci MCP
server's stdio on a Unix socket; the sandbox starts the bridge in place of
``loci``.  These tests drive both halves with a stand-in MCP server, so the
seam is proven without an image, a container, or an embedder.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from eval.usefulness import loci_endpoint

#: A one-file stdio "MCP server": echoes one JSON line per input line.
ECHO_SERVER = (
    "import json, sys\n"
    "for line in sys.stdin:\n"
    "    call = json.loads(line)\n"
    "    print(json.dumps({'jsonrpc': '2.0', 'id': call.get('id'),"
    " 'result': {'echo': call.get('method')}}), flush=True)\n"
)


def _serve(socket_path: Path, stop: threading.Event, **kw: object) -> threading.Thread:
    thread = threading.Thread(
        target=loci_endpoint.serve,
        args=(socket_path, [sys.executable, "-c", ECHO_SERVER]),
        kwargs={"stop": stop, **kw},
        daemon=True,
    )
    thread.start()
    return thread


def test_bridge_round_trips_stdio_over_the_socket(tmp_path: Path) -> None:
    """One JSON-RPC line in, the server's answer out — byte for byte."""
    socket_path = tmp_path / "loci.sock"
    stop = threading.Event()
    thread = _serve(socket_path, stop)
    try:
        sock = loci_endpoint.connect(socket_path)
        try:
            sock.sendall(b'{"jsonrpc": "2.0", "id": 1, "method": "initialize"}\n')
            reply = sock.makefile("rb").readline()
        finally:
            sock.close()
        assert json.loads(reply) == {
            "jsonrpc": "2.0",
            "id": 1,
            "result": {"echo": "initialize"},
        }
    finally:
        stop.set()
        thread.join(timeout=5.0)
    assert socket_path.exists()  # the server leaves the socket file behind


def test_serve_runs_the_child_in_the_store_directory(tmp_path: Path) -> None:
    """The tool's default ``db="mem-core.db"`` resolves inside the store."""
    store = tmp_path / "store"
    store.mkdir()
    (store / "mem-core.db").write_bytes(b"")
    socket_path = tmp_path / "loci.sock"
    stop = threading.Event()
    server = (
        "import os, sys\n"
        "print(os.getcwd(), flush=True)\n"
        "print(sorted(os.listdir('.')), flush=True)\n"
    )
    thread = threading.Thread(
        target=loci_endpoint.serve,
        args=(socket_path, [sys.executable, "-c", server]),
        kwargs={"cwd": store, "stop": stop},
        daemon=True,
    )
    thread.start()
    try:
        sock = loci_endpoint.connect(socket_path)
        try:
            reader = sock.makefile("rb")
            cwd = reader.readline().decode().strip()
            listing = reader.readline().decode().strip()
        finally:
            sock.close()
    finally:
        stop.set()
        thread.join(timeout=5.0)
    assert Path(cwd).resolve() == store.resolve()
    assert "mem-core.db" in listing


def test_bridge_reports_a_missing_endpoint(tmp_path: Path) -> None:
    """No endpoint means a one-line error and a non-zero exit, not a hang."""
    code = loci_endpoint.bridge(tmp_path / "absent.sock", timeout_s=0.2)
    assert code == 1


def test_connect_times_out_on_a_socket_that_never_answers(tmp_path: Path) -> None:
    """A stale socket file is not an endpoint: connect gives up by deadline."""
    socket_path = tmp_path / "stale.sock"
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(socket_path))
    server.close()  # the file stays, nothing listens
    with pytest.raises((TimeoutError, OSError)):
        loci_endpoint.connect(socket_path, timeout_s=0.2)


def test_stage_module_copies_a_runnable_bridge(tmp_path: Path) -> None:
    """The sandbox gets the module's own bytes, read-only, at a fixed name."""
    staged = loci_endpoint.stage_module(tmp_path / "loci")
    assert staged.name == "loci_endpoint.py"
    assert staged.stat().st_mode & 0o777 == 0o555
    assert staged.read_bytes() == Path(loci_endpoint.__file__).read_bytes()
    help_run = subprocess.run(
        [sys.executable, str(staged), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_run.returncode == 0
    assert "serve" in help_run.stdout and "bridge" in help_run.stdout


def test_cli_serve_requires_a_server_command(tmp_path: Path) -> None:
    """A usage error, not a listening socket with nothing to serve."""
    code = loci_endpoint.main(["serve", "--socket", str(tmp_path / "x.sock")])
    assert code == 2


def test_main_bridges_to_a_missing_socket(tmp_path: Path) -> None:
    """The CLI's bridge command reports the failure as its exit status."""
    code = loci_endpoint.main(
        ["bridge", str(tmp_path / "absent.sock"), "--timeout-s", "0.2"]
    )
    assert code == 1


def test_endpoint_survives_a_server_that_cannot_start(tmp_path: Path) -> None:
    """A broken ``loci`` command closes the client's side instead of hanging."""
    socket_path = tmp_path / "loci.sock"
    stop = threading.Event()
    thread = threading.Thread(
        target=loci_endpoint.serve,
        args=(socket_path, [str(tmp_path / "no-such-loci")]),
        kwargs={"stop": stop},
        daemon=True,
    )
    thread.start()
    try:
        sock = loci_endpoint.connect(socket_path)
        try:
            sock.sendall(b'{"jsonrpc": "2.0", "id": 1, "method": "initialize"}\n')
            # the endpoint cannot start the server, so the client sees EOF
            with pytest.raises((ConnectionResetError, OSError)):
                assert sock.makefile("rb").readline() == b""
        finally:
            sock.close()
    finally:
        stop.set()
        thread.join(timeout=5.0)
