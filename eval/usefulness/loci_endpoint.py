"""Store endpoint + stdio bridge: the store outside the agent's namespace (G1).

Strategy review 2026-12-31, gap G1: the run store used to sit inside the
agent's only read-write mount (``/run/store`` in the B0 container), so an
agent could open it with ``sqlite3`` over ``bash`` — 15 pilot cells did.
Plan 2026-12-30 §4.4 already names the preferred layout: "the store outside
the agent's mount namespace, the loci server reached over a loopback MCP
endpoint".  This module is that layout's plumbing:

* :func:`serve` — the **endpoint**, a launcher-side (host) process that owns
  the run's store copy and speaks the loci MCP server's stdio on a Unix
  socket, one ``loci`` child per connection, with the store directory as its
  working directory so the tool's default ``db="mem-core.db"`` resolves to the
  run's copy.  The store is never mounted into the agent's container.
* :func:`bridge` — the **bridge**, a byte-for-byte stdio↔socket proxy that
  the agent's sandbox starts in place of ``loci`` (``mcp.json``'s ``loci``
  entry).  Both pi's own MCP client and the ``orca-loci-memory`` extension's
  private client spawn that entry, so the briefing hook reaches recall exactly
  as before while the database itself stays outside the sandbox.

The bridge speaks the same stdio MCP the extension already expects, which is
why no extension change is needed: the sandboxed process only ever holds a
socket to the endpoint, never a path into the store directory.

The module is standalone (standard library only) because it is copied into
the agent's sandbox verbatim; :mod:`eval.usefulness.launchers.pi` stages the
copy and starts the endpoint.  It is import-safe and runs as::

    python -m eval.usefulness.loci_endpoint serve --socket S --cwd DIR -- loci
    python -m eval.usefulness.loci_endpoint bridge S
"""

from __future__ import annotations

import argparse
import contextlib
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path

#: Bytes moved per pump step (a tool result can be larger than a pipe buffer).
CHUNK_BYTES = 65536

#: Listen backlog of the endpoint: one slot per MCP client plus headroom.
BACKLOG = 8

#: How long :func:`connect` retries a socket that is not accepting yet.
CONNECT_TIMEOUT_S = 15.0

#: How long :func:`connect` sleeps between attempts.
CONNECT_POLL_S = 0.05

#: Mode of the endpoint socket: the sandboxed uid must be able to connect.
SOCKET_MODE = 0o666


def _pump(source: object, sink: object) -> None:
    """Copy ``source`` into ``sink`` until ``source`` reaches end of file.

    Both ends are binary-mode file objects (a pipe or a socket makefile);
    the copy is unidirectional so one thread per direction suffices.
    """
    reader = getattr(source, "read1", None) or getattr(source, "read")
    writer = getattr(sink, "write")
    flush = getattr(sink, "flush", None)
    while True:
        try:
            chunk = reader(CHUNK_BYTES)
        except OSError:
            break
        if not chunk:
            break
        try:
            writer(chunk)
            if flush is not None:
                flush()
        except OSError:
            break


def connect(
    socket_path: str | Path, *, timeout_s: float = CONNECT_TIMEOUT_S
) -> socket.socket:
    """Return a connected Unix socket at ``socket_path``.

    Args:
        socket_path: The endpoint's socket file.
        timeout_s: How long to keep retrying a socket that is not accepting.

    Returns:
        The connected socket.

    Raises:
        TimeoutError: When no connection succeeds inside ``timeout_s``.
        OSError: When the last attempt failed for a reason other than a
            missing socket file.
    """
    path = str(socket_path)
    deadline = time.monotonic() + timeout_s
    while True:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.connect(path)
        except OSError as exc:
            sock.close()
            if time.monotonic() >= deadline:
                raise TimeoutError(f"no endpoint at {path}: {exc}") from exc
            time.sleep(CONNECT_POLL_S)
            continue
        return sock


def bridge(socket_path: str | Path, *, timeout_s: float = CONNECT_TIMEOUT_S) -> int:
    """Proxy stdio to the endpoint's socket until either side closes.

    Args:
        socket_path: The endpoint's socket file.
        timeout_s: How long to retry the first connection.

    Returns:
        Process exit status: 0 when the conversation ended cleanly.
    """
    try:
        sock = connect(socket_path, timeout_s=timeout_s)
    except (OSError, TimeoutError) as exc:
        print(f"loci bridge: {exc}", file=sys.stderr)
        return 1
    with contextlib.closing(sock):
        writer = sock.makefile("wb")

        def upstream() -> None:
            """Copy stdin to the endpoint, then end our half of the socket.

            The EOF has to travel as a half-close: the endpoint's ``loci``
            child exits when its stdin reaches end of file, and until it does
            the answer stream stays open.
            """
            _pump(sys.stdin.buffer, writer)
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_WR)

        to_endpoint = threading.Thread(target=upstream, daemon=True)
        to_endpoint.start()
        _pump(sock.makefile("rb"), sys.stdout.buffer)
        to_endpoint.join(timeout=5.0)
    return 0


def _handle(conn: socket.socket, command: Sequence[str], cwd: Path | None) -> None:
    """Run one ``loci`` child for ``conn`` and pump both directions."""
    with contextlib.closing(conn):
        try:
            child = subprocess.Popen(
                list(command),
                cwd=None if cwd is None else str(cwd),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=dict(os.environ),
            )
        except OSError as exc:
            print(f"loci endpoint: cannot start {command[0]}: {exc}", file=sys.stderr)
            return
        if child.stdin is None or child.stdout is None:  # pragma: no cover - pipes
            child.kill()
            return

        def upstream() -> None:
            """Copy the client's bytes into the child, then end its stdin.

            A stdio MCP server exits when its stdin reaches end of file, so
            the EOF of the client's side has to travel as a close of the
            child's stdin — otherwise a well-behaved server waits forever.
            """
            _pump(conn.makefile("rb"), child.stdin)
            with contextlib.suppress(OSError, ValueError):
                child.stdin.close()  # type: ignore[union-attr]

        thread = threading.Thread(target=upstream, daemon=True)
        thread.start()
        _pump(child.stdout, conn.makefile("wb"))
        with contextlib.suppress(OSError, ValueError):
            child.stdin.close()
        with contextlib.suppress(OSError):
            conn.shutdown(socket.SHUT_RDWR)
        thread.join(timeout=5.0)
        with contextlib.suppress(subprocess.TimeoutExpired):
            child.wait(timeout=10.0)
        if child.poll() is None:  # pragma: no cover - a hung child
            child.kill()
            child.wait()


def serve(
    socket_path: str | Path,
    command: Sequence[str],
    *,
    cwd: str | Path | None = None,
    ready: Callable[[], None] | None = None,
    stop: threading.Event | None = None,
) -> None:
    """Serve ``command``'s stdio MCP on the Unix socket at ``socket_path``.

    One child per accepted connection, so a dropped client (pi reconnecting,
    the extension's one respawn) always gets a fresh server without touching
    the store.  The socket file is created with :data:`SOCKET_MODE` so the
    sandboxed uid can connect through the read-only bind the launcher mounts.

    Args:
        socket_path: Socket file to create (a stale one is removed first).
        command: The MCP server command (``loci``).
        cwd: Working directory of each child — the store directory, so the
            tool's default ``db="mem-core.db"`` names the run's copy.
        ready: Called once the socket accepts, before the accept loop.
        stop: Set to leave the accept loop (the launcher stops it on cleanup).
    """
    path = Path(socket_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        path.unlink()
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    with contextlib.closing(server):
        server.bind(str(path))
        path.chmod(SOCKET_MODE)
        server.listen(BACKLOG)
        server.settimeout(0.1)
        if ready is not None:
            ready()
        while stop is None or not stop.is_set():
            try:
                conn, _ = server.accept()
            except TimeoutError:
                continue
            threading.Thread(
                target=_handle,
                args=(conn, tuple(command), None if cwd is None else Path(cwd)),
                daemon=True,
            ).start()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.usefulness.loci_endpoint",
        description="Store endpoint and stdio bridge for the loci run store (G1).",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    serve_cmd = commands.add_parser("serve", help="serve a stdio MCP on a Unix socket")
    serve_cmd.add_argument("--socket", required=True, type=Path)
    serve_cmd.add_argument("--cwd", type=Path, help="working directory of each child")
    serve_cmd.add_argument(
        "server", nargs=argparse.REMAINDER, help="server command, after --"
    )
    bridge_cmd = commands.add_parser(
        "bridge", help="proxy stdio to the endpoint socket"
    )
    bridge_cmd.add_argument("socket", type=Path)
    bridge_cmd.add_argument("--timeout-s", type=float, default=CONNECT_TIMEOUT_S)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the endpoint or the bridge.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        0 on a clean exit, 2 on a usage or socket error.
    """
    args = _build_parser().parse_args(argv)
    if args.command == "bridge":
        return bridge(args.socket, timeout_s=args.timeout_s)
    command = list(args.server)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        print("loci endpoint: no server command given", file=sys.stderr)
        return 2
    try:
        serve(args.socket, command, cwd=args.cwd)
    except OSError, KeyboardInterrupt:
        return 2
    return 0


def stage_module(target_dir: str | Path) -> Path:
    """Copy this module into ``target_dir`` and return the copy's path.

    The sandbox starts the bridge from a copy inside the run, so the agent
    image needs no extra file and the bridge's bytes are recorded with the
    run.

    Args:
        target_dir: Directory that receives the copy (created if missing).

    Returns:
        Path of the copied module.
    """
    destination = Path(target_dir) / Path(__file__).name
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(__file__).resolve(), destination)
    destination.chmod(0o555)
    return destination


if __name__ == "__main__":
    raise SystemExit(main())
