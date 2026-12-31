"""Tests for the store endpoint and its stdio bridge (G1).

The endpoint owns the run store on the launcher side and serves the loci MCP
server's stdio on a Unix socket; the sandbox starts the bridge in place of
``loci``.  These tests drive both halves with a stand-in MCP server, so the
seam is proven without an image, a container, or an embedder.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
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

#: The same, but it echoes the call it received, so a test can see exactly
#: what the endpoint let through to the child.
ECHO_CALL_SERVER = (
    "import json, sys\n"
    "for line in sys.stdin:\n"
    "    call = json.loads(line)\n"
    "    print(json.dumps({'jsonrpc': '2.0', 'id': call.get('id'),"
    " 'result': {'call': call}}), flush=True)\n"
)


def _store(tmp_path: Path) -> Path:
    """Return a staged store copy named like a run's, with its database."""
    store = tmp_path / "run-store"
    store.mkdir(parents=True, exist_ok=True)
    db = store / "mem-core.db"
    db.write_bytes(b"")
    return db


def _serve(
    socket_path: Path,
    stop: threading.Event,
    *,
    store_db: Path | None = None,
    server: str = ECHO_SERVER,
    **kw: object,
) -> threading.Thread:
    """Serve ``server`` on ``socket_path``, confined to ``store_db``."""
    if store_db is None:
        store_db = _store(socket_path.parent)
    thread = threading.Thread(
        target=loci_endpoint.serve,
        args=(socket_path, [sys.executable, "-c", server]),
        kwargs={"stop": stop, "store_db": store_db, **kw},
        daemon=True,
    )
    thread.start()
    return thread


def _call(
    socket_path: Path, payload: dict[str, object], stop: threading.Event
) -> dict[str, object]:
    """Send one JSON-RPC line through a fresh connection and read one answer."""
    del stop  # the endpoint is already listening
    sock = loci_endpoint.connect(socket_path, timeout_s=5.0)
    try:
        sock.sendall((json.dumps(payload) + "\n").encode())
        reply = sock.makefile("rb").readline()
    finally:
        sock.close()
    result: dict[str, object] = json.loads(reply)
    return result


def _wait_for(path: Path, tries: int = 250) -> None:
    """Block until ``path`` exists (the endpoint thread creates it)."""
    for _ in range(tries):
        if path.exists():
            return
        time.sleep(0.02)
    raise AssertionError(f"{path} never appeared")


def _ledger(store_db: Path) -> list[dict[str, object]]:
    """Return the endpoint's records beside ``store_db``."""
    path = store_db.parent / loci_endpoint.LEDGER_NAME
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _calls(store_db: Path) -> list[dict[str, object]]:
    """Return the ledger's call and refusal records, without connection events."""
    return [entry for entry in _ledger(store_db) if "event" not in entry]


def _connections(store_db: Path) -> list[dict[str, object]]:
    """Return the ledger's connection-lifecycle records."""
    return [entry for entry in _ledger(store_db) if "event" in entry]


def test_bridge_round_trips_stdio_over_the_socket(tmp_path: Path) -> None:
    """One JSON-RPC line in, the server's answer out — byte for byte."""
    socket_path = tmp_path / "loci.sock"
    stop = threading.Event()
    thread = _serve(socket_path, stop, store_db=_store(tmp_path))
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
        kwargs={"cwd": store, "stop": stop, "store_db": store / "mem-core.db"},
        daemon=True,
    )
    thread.start()
    try:
        sock = loci_endpoint.connect(socket_path)
        try:
            # the child starts on the connection's first line, so a client has
            # to speak before the server's own output can arrive
            sock.sendall(b'{"jsonrpc": "2.0", "id": 1, "method": "initialize"}\n')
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
        kwargs={"stop": stop, "store_db": _store(tmp_path)},
        daemon=True,
    )
    thread.start()
    try:
        sock = loci_endpoint.connect(socket_path)
        try:
            sock.sendall(b'{"jsonrpc": "2.0", "id": 1, "method": "initialize"}\n')
            # the endpoint cannot start the server, so the client sees EOF
            assert sock.makefile("rb").readline() == b""
        finally:
            sock.close()
    finally:
        stop.set()
        thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# Confinement (R1 fix1): the endpoint is the only store surface, and the only
# db any call may name is the run's own copy.
# ---------------------------------------------------------------------------


def test_a_call_without_db_reaches_the_child_with_the_pinned_store(
    tmp_path: Path,
) -> None:
    """The endpoint pins ``db``: the child never resolves a path itself."""
    db = _store(tmp_path)
    socket_path = tmp_path / "loci.sock"
    stop = threading.Event()
    thread = _serve(socket_path, stop, store_db=db, server=ECHO_CALL_SERVER)
    try:
        reply = _call(
            socket_path,
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {"name": "loci_recall", "arguments": {"query": "x", "k": 6}},
            },
            stop,
        )
        forwarded = reply["result"]["call"]  # type: ignore[index]
        assert forwarded["params"]["arguments"]["db"] == str(db)
        assert forwarded["params"]["arguments"]["query"] == "x"
    finally:
        stop.set()
        thread.join(timeout=5.0)
    records = _calls(db)
    assert records[-1]["tool"] == "loci_recall"
    assert records[-1]["refused"] is None
    assert records[-1]["args_sha256"] and "x" not in json.dumps(records[-1])


def test_the_bare_file_name_is_the_run_store(tmp_path: Path) -> None:
    """The extension's own spelling (``LOCI_MEMORY_DB=mem-core.db``) is kept."""
    db = _store(tmp_path)
    socket_path = tmp_path / "loci.sock"
    stop = threading.Event()
    thread = _serve(socket_path, stop, store_db=db, server=ECHO_CALL_SERVER)
    try:
        reply = _call(
            socket_path,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "loci_recall",
                    "arguments": {"query": "x", "db": "mem-core.db"},
                },
            },
            stop,
        )
        forwarded = reply["result"]["call"]  # type: ignore[index]
        assert forwarded["params"]["arguments"]["db"] == str(db)
    finally:
        stop.set()
        thread.join(timeout=5.0)


def test_another_db_is_refused_and_the_call_never_reaches_the_child(
    tmp_path: Path,
) -> None:
    """F1: a host path is an error to the client and a record, not a read."""
    db = _store(tmp_path)
    socket_path = tmp_path / "loci.sock"
    stop = threading.Event()
    thread = _serve(socket_path, stop, store_db=db, server=ECHO_CALL_SERVER)
    host_store = str(tmp_path / "owner" / "mem-core.db")
    try:
        refused = _call(
            socket_path,
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {
                    "name": "loci_recall",
                    "arguments": {"query": "owner secrets", "db": host_store},
                },
            },
            stop,
        )
        assert refused["error"]["message"].startswith("loci endpoint refused")  # type: ignore[index]
        assert "result" not in refused
    finally:
        stop.set()
        thread.join(timeout=5.0)
    records = _calls(db)
    assert records[-1]["refused"] == loci_endpoint.REFUSED_DB
    assert records[-1]["db"] == host_store
    assert records[-1]["tool"] == "loci_recall"


def test_every_store_call_is_recorded_launcher_side_without_its_text(
    tmp_path: Path,
) -> None:
    """F2: the count lives beside the store copy, and holds no content."""
    db = _store(tmp_path)
    socket_path = tmp_path / "loci.sock"
    stop = threading.Event()
    thread = _serve(socket_path, stop, store_db=db, server=ECHO_CALL_SERVER)
    try:
        for query in ("first query", "second query"):
            _call(
                socket_path,
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "loci_fetch",
                        "arguments": {"memory_id": "abc", "query": query},
                    },
                },
                stop,
            )
    finally:
        stop.set()
        thread.join(timeout=5.0)
    ledger = db.parent / loci_endpoint.LEDGER_NAME
    assert ledger.stat().st_mode & 0o777 == 0o600
    text = ledger.read_text()
    assert "first query" not in text
    records = _calls(db)
    assert [entry["tool"] for entry in records] == ["loci_fetch", "loci_fetch"]
    assert len({entry["args_sha256"] for entry in records}) == 2


def test_the_socket_is_launcher_only(tmp_path: Path) -> None:
    """F2: owner-only socket in an owner-only directory, not 0666 in a mount."""
    db = _store(tmp_path)
    directory = tmp_path / "endpoint"
    directory.mkdir(mode=0o755)
    socket_path = directory / "loci.sock"
    stop = threading.Event()
    thread = _serve(socket_path, stop, store_db=db)
    try:
        _wait_for(socket_path)
        assert socket_path.stat().st_mode & 0o777 == loci_endpoint.SOCKET_MODE
        assert loci_endpoint.SOCKET_MODE == 0o600
        assert directory.stat().st_mode & 0o777 == loci_endpoint.DIRECTORY_MODE
        assert loci_endpoint.DIRECTORY_MODE == 0o700
    finally:
        stop.set()
        thread.join(timeout=5.0)


def test_a_method_outside_the_allow_list_is_refused(tmp_path: Path) -> None:
    """F1: only store-free MCP methods are forwarded; the rest is an error."""
    db = _store(tmp_path)
    socket_path = tmp_path / "loci.sock"
    stop = threading.Event()
    thread = _serve(socket_path, stop, store_db=db, server=ECHO_CALL_SERVER)
    try:
        reply = _call(
            socket_path,
            {"jsonrpc": "2.0", "id": 3, "method": "sampling/createMessage"},
            stop,
        )
        assert reply["error"]["code"] == loci_endpoint.REFUSAL_CODE  # type: ignore[index]
    finally:
        stop.set()
        thread.join(timeout=5.0)
    assert _calls(db)[-1]["refused"] == loci_endpoint.REFUSED_METHOD


def test_a_line_that_is_not_mcp_json_closes_the_connection(tmp_path: Path) -> None:
    """F1: fail closed — a client speaking no MCP gets no child."""
    db = _store(tmp_path)
    socket_path = tmp_path / "loci.sock"
    stop = threading.Event()
    thread = _serve(socket_path, stop, store_db=db, server=ECHO_CALL_SERVER)
    try:
        sock = loci_endpoint.connect(socket_path)
        try:
            sock.sendall(b"not json at all\n")
            assert sock.makefile("rb").readline() == b""
        finally:
            sock.close()
    finally:
        stop.set()
        thread.join(timeout=5.0)
    assert _calls(db)[-1]["refused"] == loci_endpoint.REFUSED_MALFORMED


def test_a_connection_beyond_the_child_cap_is_closed_and_counted(
    tmp_path: Path,
) -> None:
    """F4: a connect loop is refused at once, and the refusal is a record."""
    db = _store(tmp_path)
    socket_path = tmp_path / "loci.sock"
    stop = threading.Event()
    idle = "import sys\nsys.stdin.read()\n"
    thread = _serve(
        socket_path,
        stop,
        store_db=db,
        server=idle,
        max_children=1,
    )
    try:
        held = loci_endpoint.connect(socket_path)
        try:
            # let the accept loop start the one permitted child
            for _ in range(50):
                if (db.parent / loci_endpoint.LEDGER_NAME).exists():
                    break
                time.sleep(0.02)
            second = loci_endpoint.connect(socket_path)
            try:
                assert second.makefile("rb").readline() == b""
            finally:
                second.close()
        finally:
            held.close()
    finally:
        stop.set()
        thread.join(timeout=5.0)
    assert _calls(db)[-1]["refused"] == loci_endpoint.REFUSED_CONNECTION


def test_serve_refuses_to_start_without_a_store(tmp_path: Path) -> None:
    """F1: an unconfined endpoint is not a valid mode of this module."""
    with pytest.raises(ValueError, match="confine"):
        loci_endpoint.serve(tmp_path / "loci.sock", [sys.executable, "-c", "pass"])


def test_cli_serve_requires_the_store_db(tmp_path: Path) -> None:
    """F1: the CLI reports the missing pin as a usage error, not a socket."""
    code = loci_endpoint.main(
        ["serve", "--socket", str(tmp_path / "x.sock"), "--", sys.executable]
    )
    assert code == 2
    assert not (tmp_path / "x.sock").exists()


# ---------------------------------------------------------------------------
# Accounting and attribution (R1 fix2): notifications are not calls, every
# connection is attributable, a line has a bound and a broken ledger refuses.
# ---------------------------------------------------------------------------


def test_a_notification_is_recorded_but_is_not_a_call(tmp_path: Path) -> None:
    """N3: the handshake notification is counted apart from ``tools/call``."""
    db = _store(tmp_path)
    socket_path = tmp_path / "loci.sock"
    stop = threading.Event()
    thread = _serve(socket_path, stop, store_db=db, server=ECHO_SERVER)
    try:
        sock = loci_endpoint.connect(socket_path)
        try:
            replies = sock.makefile("rb")
            for payload in (
                {"jsonrpc": "2.0", "id": 0, "method": "initialize"},
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "loci_status", "arguments": {}},
                },
            ):
                sock.sendall((json.dumps(payload) + "\n").encode())
            for _ in range(2):  # the stub answers the notification too
                replies.readline()
        finally:
            sock.close()
    finally:
        stop.set()
        thread.join(timeout=5.0)
    ledger = _ledger(db)
    methods = [entry.get("method") for entry in ledger if "event" not in entry]
    assert methods == ["notifications/initialized", "tools/call"]
    assert [entry.get("refused") for entry in ledger if "event" not in entry] == [
        None,
        None,
    ]


def test_a_connection_is_recorded_with_its_peer_and_its_method_shape(
    tmp_path: Path,
) -> None:
    """N4: a raw client under the cap is attributable, not anonymous."""
    db = _store(tmp_path)
    socket_path = tmp_path / "loci.sock"
    stop = threading.Event()
    thread = _serve(socket_path, stop, store_db=db, server=ECHO_SERVER)
    try:
        sock = loci_endpoint.connect(socket_path)
        try:
            sock.sendall(
                (
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "tools/call",
                            "params": {"name": "loci_recall", "arguments": {}},
                        }
                    )
                    + "\n"
                ).encode()
            )
            sock.makefile("rb").readline()
        finally:
            sock.close()
    finally:
        stop.set()
        thread.join(timeout=5.0)
    opened, method, closed = _connections(db)
    assert opened["event"] == loci_endpoint.EVENT_OPEN
    assert opened["peer_pid"] == os.getpid()
    assert opened["peer_uid"] == os.getuid()
    assert method["event"] == loci_endpoint.EVENT_METHOD
    assert method["methods"] == ["tools/call"]  # no initialize: a raw client
    assert closed["event"] == loci_endpoint.EVENT_CLOSE
    assert closed["calls"] == 1
    assert closed["methods"] == ["tools/call"]


def test_an_unbounded_line_is_refused_unread(tmp_path: Path) -> None:
    """N5: the endpoint never buffers a line past its cap."""
    db = _store(tmp_path)
    socket_path = tmp_path / "loci.sock"
    stop = threading.Event()
    thread = _serve(socket_path, stop, store_db=db, server=ECHO_CALL_SERVER)
    try:
        sock = loci_endpoint.connect(socket_path)
        try:
            sock.sendall(b"{" + b" " * (loci_endpoint.MAX_LINE_BYTES + 64))
            answer = sock.makefile("rb").readline()
            assert b"line_too_long" in answer
            assert sock.makefile("rb").readline() == b""  # the connection ends
        finally:
            sock.close()
    finally:
        stop.set()
        thread.join(timeout=5.0)
    assert _calls(db)[-1]["refused"] == loci_endpoint.REFUSED_LINE
    assert loci_endpoint.MAX_LINE_BYTES == 1 << 20


def test_a_broken_ledger_refuses_the_call_it_could_not_count(tmp_path: Path) -> None:
    """N5: fail closed — a call with no ledger record is never forwarded."""
    db = _store(tmp_path)
    socket_path = tmp_path / "loci.sock"
    stop = threading.Event()
    # a directory where the ledger file should be: every write fails
    ledger = tmp_path / "unwritable"
    ledger.mkdir()
    thread = _serve(
        socket_path, stop, store_db=db, server=ECHO_CALL_SERVER, ledger=ledger
    )
    try:
        refused = _call(
            socket_path,
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "loci_status", "arguments": {}},
            },
            stop,
        )
        assert refused["error"]["message"].endswith(loci_endpoint.REFUSED_LEDGER)  # type: ignore[index]
        assert "result" not in refused
    finally:
        stop.set()
        thread.join(timeout=5.0)
