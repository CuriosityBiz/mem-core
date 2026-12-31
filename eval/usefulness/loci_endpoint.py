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

Confinement (review R1/R2, F1/F2/F4).  A raw pump made the endpoint a
host-filesystem primitive: every loci tool takes a ``db`` argument
(``loci/server.py``), the child used to receive it verbatim, and a sandboxed
caller could name the owner's live store or any launcher-writable path.  The
endpoint now reads the client's lines (MCP stdio is newline-delimited JSON)
and confines them before they reach the child:

* only store-free MCP methods are forwarded (:data:`ALLOWED_METHODS`);
* every ``tools/call`` has its ``arguments.db`` **pinned** to the run's own
  store copy — a call naming any other path is refused with a JSON-RPC error
  and never reaches the child (fail closed, one whitelisted path);
* every ``tools/call`` and every refusal is appended to a launcher-side
  ledger (:data:`LEDGER_NAME`, mode 0600) inside the store directory, which
  no mount reaches, so the launcher can count the store surface per cell and
  turn a refused ``db`` into a hard ``store_access`` violation;
* every connection is recorded too — its peer credentials (``SO_PEERCRED``),
  the first method names it sent and how many calls it made — so a client
  that is not pi's MCP client or the extension's is attributable rather than
  anonymous (R1 fix2, F2);
* a line longer than :data:`MAX_LINE_BYTES` is refused unread, and a ledger
  write that fails refuses the call it could not count (fail closed);
* at most :data:`MAX_CHILDREN` children run at once, so a connect loop cannot
  spend the launcher's processes or the run's wall clock.

The socket itself is the only surface a sandboxed client can reach (mode
:data:`SOCKET_MODE`, inside the endpoint directory that the launcher creates
0600/0700 and mounts read-only): the store directory, the database file and
the ledger stay outside every namespace the agent can name.

The module is standalone (standard library only) because it is copied into
the agent's sandbox verbatim; :mod:`eval.usefulness.launchers.pi` stages the
copy and starts the endpoint.  It is import-safe and runs as::

    python -m eval.usefulness.loci_endpoint serve --socket S \
        --store-db DB [--cwd DIR] [--ledger L] -- loci
    python -m eval.usefulness.loci_endpoint bridge S
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

#: Bytes moved per pump step (a tool result can be larger than a pipe buffer).
CHUNK_BYTES = 65536

#: Listen backlog of the endpoint: one slot per MCP client plus headroom.
BACKLOG = 8

#: How long :func:`connect` retries a socket that is not accepting yet.
CONNECT_TIMEOUT_S = 15.0

#: How long :func:`connect` sleeps between attempts.
CONNECT_POLL_S = 0.05

#: Mode of the endpoint socket: owner only.  The sandboxed uid is the
#: launcher's uid (``--userns=keep-id`` inside the container, the same process
#: owner under ``bwrap``), so no group or other access is needed.
SOCKET_MODE = 0o600

#: Mode of the endpoint directory: the launcher alone creates and lists it.
DIRECTORY_MODE = 0o700

#: Children served at once.  ``BACKLOG`` bounds the accept queue; this bounds
#: the host processes a connect loop can spawn (R1/R2 F4).  A child starts on
#: the first line of a connection, so the launcher's reachability probe (a
#: bare connect and close) spends no child and no slot.  A run's legitimate
#: clients are pi's MCP client and the extension's, plus a respawn; a client
#: beyond the cap is refused and counted as a direct one.
MAX_CHILDREN = 4

#: Ledger of every store call, written next to the store copy.  The store
#: directory sits beside the run directory and no mount reaches it, so the
#: agent can neither read nor rewrite the count (R1/R2 F2).
LEDGER_NAME = "endpoint.jsonl"

#: Longest client line the endpoint buffers (R1 fix2).  MCP stdio is
#: newline-delimited JSON and no real request comes near a mebibyte; the cap
#: keeps four connections from exhausting launcher memory with one endless
#: line.  A longer line is refused and its connection closed.
MAX_LINE_BYTES = 1 << 20

#: How many method names of a connection are recorded as its shape (R1 fix2):
#: enough to tell an MCP handshake (``initialize`` first) from a raw client
#: that goes straight to ``tools/call``.
METHODS_RECORDED = 8

#: Connection-lifecycle events in the ledger (R1 fix2, F2 visibility).
#: A method event is written as soon as a forwarded line names a method, so a
#: connection's shape survives a client that is still connected when the
#: launcher stops the endpoint; the close event adds the totals.
EVENT_OPEN = "open"
EVENT_METHOD = "method"
EVENT_CLOSE = "close"

#: MCP methods the endpoint forwards.  Every one of them is store-free; the
#: only method that names a database is ``tools/call``, and that one is
#: confined below.  A notification is always forwarded (a client's handshake
#: must not break) and recorded when it is not one of the known ones.
ALLOWED_METHODS = frozenset(
    {
        "initialize",
        "ping",
        "tools/list",
        "tools/call",
        "resources/list",
        "resources/templates/list",
        "prompts/list",
        "logging/setLevel",
        "completion/complete",
    }
)
NOTIFICATION_PREFIX = "notifications/"

#: Refusal reasons recorded in the ledger;
#: :data:`REFUSED_DB` is the one the launcher classifies as a hard
#: ``store_access`` violation.
REFUSED_DB = "db_not_the_run_store"
REFUSED_METHOD = "method_not_allowed"
REFUSED_MALFORMED = "malformed_line"
REFUSED_CONNECTION = "too_many_children"
REFUSED_LINE = "line_too_long"
#: A call this endpoint could not record is not forwarded: the count is the
#: contract, so a broken ledger fails closed (R1 fix2, F2).
REFUSED_LEDGER = "ledger_unavailable"

#: JSON-RPC error code of a refused call (MCP: invalid params).
REFUSAL_CODE = -32602

_MISSING = object()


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


class _LockedWriter:
    """Write to one socket without interleaving two threads' chunks."""

    def __init__(self, writer: Any, lock: threading.Lock) -> None:
        self.writer = writer
        self.lock = lock

    def write(self, chunk: bytes) -> int:
        with self.lock:
            written: int = self.writer.write(chunk)
            return written

    def flush(self) -> None:
        with self.lock:
            self.writer.flush()


class _RefusedError(Exception):
    """The client sent a line the endpoint must not forward."""


class LedgerError(RuntimeError):
    """The ledger could not be written, so the call must not be served."""


def peer_credentials(conn: socket.socket) -> tuple[int | None, int | None]:
    """Return the ``(pid, uid)`` of the process on the other end, if known.

    ``SO_PEERCRED`` is the one identity a Unix socket carries: with it a
    connection record names the process on the host (the sandbox shares the
    launcher's uid, so the pid is what tells the clients apart).  Platforms
    without the option report ``(None, None)`` and keep the method shape as
    the only identity (R1 fix2, F2).
    """
    option = getattr(socket, "SO_PEERCRED", None)
    if option is None:  # pragma: no cover - non-Linux host
        return None, None
    try:
        raw = conn.getsockopt(socket.SOL_SOCKET, option, struct.calcsize("3i"))
    except OSError:  # pragma: no cover - a socket already closed
        return None, None
    pid, uid, _gid = struct.unpack("3i", raw)
    return pid, uid


class Guard:
    """Confine the client's MCP lines to the run's own store copy.

    One instance per endpoint (one per served socket), shared by every
    connection thread: the ledger is appended under a lock and the pinned
    path is fixed at construction, so no client can move it.
    """

    def __init__(
        self,
        store_db: str | Path,
        ledger: str | Path | None = None,
        *,
        max_records: int = 4096,
    ) -> None:
        """Pin ``store_db`` and open (create mode 0600) its ledger.

        Args:
            store_db: The run's store copy — the only ``db`` any call may name.
            ledger: Where to append the call records (default:
                ``<store db's directory>/endpoint.jsonl``).
            max_records: How many records this process keeps in memory.
        """
        self.store_db = Path(store_db)
        self.store_path = os.path.normpath(str(self.store_db))
        self.ledger = (
            Path(ledger) if ledger is not None else (self.store_db.parent / LEDGER_NAME)
        )
        self.max_records = max_records
        self._lock = threading.Lock()
        self._records: list[dict[str, Any]] = []

    # -- the whitelist -----------------------------------------------------

    def is_run_store(self, value: object) -> bool:
        """Return whether ``value`` names the run's store copy and nothing else.

        Exactly two spellings are accepted: the bare file name, which the
        child resolves against its own working directory (the store
        directory), and the copy's absolute path.  Everything else — the
        owner's live store, ``../..``, a symlink, a URL, a non-string — is
        refused.
        """
        if not isinstance(value, str) or not value.strip():
            return False
        if value == self.store_db.name:
            return True
        return os.path.normpath(value) == self.store_path

    # -- the ledger --------------------------------------------------------

    def _append(self, entry: Mapping[str, Any]) -> None:
        """Append one entry to the ledger, or raise :class:`LedgerError`.

        The write is the endpoint's only proof that a call happened, so a
        failure is reported to the caller instead of being printed and
        swallowed: a call that cannot be counted is not served (R1 fix2).
        """
        line = (json.dumps(entry, sort_keys=True) + "\n").encode()
        with self._lock:
            try:
                fd = os.open(
                    self.ledger,
                    os.O_WRONLY | os.O_CREAT | os.O_APPEND,
                    0o600,
                )
            except OSError as exc:
                raise LedgerError(
                    f"loci endpoint: no ledger at {self.ledger}: {exc}"
                ) from exc
            try:
                os.write(fd, line)
            except OSError as exc:
                raise LedgerError(
                    f"loci endpoint: cannot write the ledger at {self.ledger}: {exc}"
                ) from exc
            finally:
                os.close(fd)
            if len(self._records) < self.max_records:
                self._records.append(dict(entry))

    def record(
        self,
        *,
        conn: int,
        method: str | None,
        tool: str | None = None,
        db: object = None,
        args: Mapping[str, Any] | None = None,
        refused: str | None = None,
    ) -> dict[str, Any]:
        """Append one call or refusal to the ledger and return the record.

        Raises:
            LedgerError: When the ledger cannot be written; the caller then
                refuses the call it could not count.
        """
        digest = hashlib.sha256(
            json.dumps(args, sort_keys=True, separators=(",", ":")).encode()
            if args is not None
            else b""
        ).hexdigest()
        entry: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "conn": conn,
            "method": method,
            "tool": tool,
            "db": db if isinstance(db, str) else None,
            "args_sha256": digest,
            "refused": refused,
        }
        self._append(entry)
        return entry

    def record_connection(
        self,
        *,
        conn: int,
        event: str,
        peer_pid: int | None = None,
        peer_uid: int | None = None,
        methods: Sequence[str] | None = None,
        calls: int | None = None,
    ) -> dict[str, Any] | None:
        """Append one connection-lifecycle record, ``None`` when unrecorded.

        This is attribution, not accounting: a connection whose record cannot
        be written does not stop the connection, because any call it makes
        still has to pass (and be recorded by) :meth:`confine`.
        """
        entry: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "conn": conn,
            "event": event,
            "peer_pid": peer_pid,
            "peer_uid": peer_uid,
            "methods": list(methods) if methods is not None else None,
            "calls": calls,
        }
        try:
            self._append(entry)
        except LedgerError as exc:
            print(f"loci endpoint: {exc}", file=sys.stderr)
            return None
        return entry

    def records(self) -> list[dict[str, Any]]:
        """Return the records this process wrote, in order."""
        with self._lock:
            return [dict(entry) for entry in self._records]

    # -- confinement -------------------------------------------------------

    def confine(self, raw: bytes, conn: int) -> tuple[bytes | None, bytes | None]:
        """Return ``(to_child, to_client)`` for one client line.

        ``to_child`` is ``None`` when the line is refused (the child never
        sees it) and ``to_client`` carries the JSON-RPC error; a forwarded
        call returns the rewritten line and ``None``.

        Raises:
            _RefusedError: When the line is not MCP JSON at all — the connection
                is closed rather than guessed at.
            LedgerError: When the call or refusal cannot be counted; the
                connection is closed instead of serving an uncounted call.
        """
        text = raw.strip()
        if not text:
            return raw, None
        try:
            message: Any = json.loads(text)
        except ValueError as exc:
            self.record(
                conn=conn,
                method=None,
                refused=REFUSED_MALFORMED,
            )
            raise _RefusedError(str(exc)) from exc
        if not isinstance(message, dict):
            self.record(conn=conn, method=None, refused=REFUSED_MALFORMED)
            raise _RefusedError("message is not an object")
        method = message.get("method")
        if not isinstance(method, str):
            # A response or a bare notification without a method is not a
            # client request; the child must not see it.
            self.record(conn=conn, method=None, refused=REFUSED_MALFORMED)
            raise _RefusedError("no method")
        if method == "tools/call":
            return self._confine_call(message, conn)
        if method in ALLOWED_METHODS or method.startswith(NOTIFICATION_PREFIX):
            if method not in ALLOWED_METHODS:
                # a notification is forwarded even when it cannot be recorded:
                # it carries no store argument, so nothing is uncounted
                with contextlib.suppress(LedgerError):
                    self.record(conn=conn, method=method)
            return raw, None
        with contextlib.suppress(LedgerError):
            self.record(conn=conn, method=method, refused=REFUSED_METHOD)
        return None, _error(message, REFUSED_METHOD, method)

    def _confine_call(
        self, message: dict[str, Any], conn: int
    ) -> tuple[bytes | None, bytes | None]:
        """Pin ``arguments.db`` or refuse the call.

        Both branches are fail closed: a call is forwarded only after its
        ledger record landed, so a broken ledger can never leave a store
        access uncounted (R1 fix2, F2).
        """
        params = message.get("params")
        if not isinstance(params, dict):
            with contextlib.suppress(LedgerError):
                self.record(conn=conn, method="tools/call", refused=REFUSED_MALFORMED)
            return None, _error(message, REFUSED_MALFORMED, "tools/call")
        name = params.get("name")
        tool = name if isinstance(name, str) else None
        arguments = params.get("arguments")
        args: dict[str, Any] = dict(arguments) if isinstance(arguments, dict) else {}
        if "db" in args and not self.is_run_store(args["db"]):
            with contextlib.suppress(LedgerError):
                self.record(
                    conn=conn,
                    method="tools/call",
                    tool=tool,
                    db=args["db"],
                    args=args,
                    refused=REFUSED_DB,
                )
            return None, _error(message, REFUSED_DB, tool or "tools/call")
        pinned = {**args, "db": str(self.store_db)}
        try:
            self.record(
                conn=conn,
                method="tools/call",
                tool=tool,
                db=str(self.store_db),
                args=args,
            )
        except LedgerError as exc:
            print(f"loci endpoint: {exc}", file=sys.stderr)
            return None, _error(message, REFUSED_LEDGER, tool or "tools/call")
        rewritten = {**message, "params": {**params, "arguments": pinned}}
        return (json.dumps(rewritten, separators=(",", ":")) + "\n").encode(), None


def _error(message: Mapping[str, Any], reason: str, what: str) -> bytes:
    """Return the JSON-RPC error that answers a refused ``message``."""
    reply = {
        "jsonrpc": "2.0",
        "id": message.get("id"),
        "error": {
            "code": REFUSAL_CODE,
            "message": f"loci endpoint refused {what}: {reason}",
        },
    }
    return (json.dumps(reply, separators=(",", ":")) + "\n").encode()


def _method_of(raw: bytes) -> str | None:
    """Return the JSON-RPC method of one client line, ``None`` when unreadable.

    Used for the connection's recorded shape only; :meth:`Guard.confine` makes
    the decision, so a parse failure here changes no forwarding.
    """
    try:
        message: Any = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(message, dict):
        return None
    method = message.get("method")
    return method if isinstance(method, str) else None


def _handle(
    conn: socket.socket,
    command: Sequence[str],
    cwd: Path | None,
    guard: Guard,
    conn_id: int,
) -> None:
    """Serve one connection: confine the client's lines into one ``loci`` child.

    The child starts on the connection's first forwarded line, not on accept,
    so a reachability probe (connect and close) costs no process — the
    launcher's own probe would otherwise hold a child slot while it boots and
    could refuse a real client (R1 fix1: the second live cell showed exactly
    that, and the brief was skipped with ``client_unavailable``).

    The connection itself is recorded twice, open and close, with the peer's
    pid and uid and the first method names it sent: an MCP client opens with
    ``initialize``, so a connection that goes straight to ``tools/call`` is
    attributable even when it is under the child cap (R1 fix2, F2).
    """
    children: list[subprocess.Popen[bytes]] = []
    pumps: list[threading.Thread] = []
    peer_pid, peer_uid = peer_credentials(conn)
    shape: list[str] = []
    calls = 0
    with contextlib.closing(conn):
        sending = threading.Lock()
        writer = _LockedWriter(conn.makefile("wb"), sending)
        guard.record_connection(
            conn=conn_id,
            event=EVENT_OPEN,
            peer_pid=peer_pid,
            peer_uid=peer_uid,
        )

        def start() -> subprocess.Popen[bytes] | None:
            """Start the child and its output pump, once."""
            if children:
                return children[0]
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
                print(
                    f"loci endpoint: cannot start {command[0]}: {exc}", file=sys.stderr
                )
                return None
            if child.stdin is None or child.stdout is None:  # pragma: no cover
                child.kill()
                return None
            children.append(child)
            pump = threading.Thread(
                target=_pump, args=(child.stdout, writer), daemon=True
            )
            pumps.append(pump)
            pump.start()
            return child

        try:
            reader = conn.makefile("rb")
            while True:
                raw = reader.readline(MAX_LINE_BYTES + 1)
                if not raw:
                    break
                if len(raw) > MAX_LINE_BYTES:
                    # never buffer an unbounded line in launcher memory
                    with contextlib.suppress(LedgerError):
                        guard.record(conn=conn_id, method=None, refused=REFUSED_LINE)
                    with contextlib.suppress(OSError):
                        writer.write(_error({}, REFUSED_LINE, "line"))
                        writer.flush()
                    break
                method = _method_of(raw)
                try:
                    to_child, to_client = guard.confine(raw, conn_id)
                except _RefusedError:
                    break
                except LedgerError as exc:
                    print(f"loci endpoint: {exc}", file=sys.stderr)
                    break
                if method is not None and to_child is not None:
                    if len(shape) < METHODS_RECORDED:
                        shape.append(method)
                        guard.record_connection(
                            conn=conn_id,
                            event=EVENT_METHOD,
                            peer_pid=peer_pid,
                            peer_uid=peer_uid,
                            methods=[method],
                        )
                if method == "tools/call" and to_child is not None:
                    calls += 1
                if to_client is not None:
                    with contextlib.suppress(OSError):
                        writer.write(to_client)
                        writer.flush()
                if to_child is None:
                    continue
                child = start()
                if child is None or child.stdin is None:  # pragma: no cover
                    break
                child.stdin.write(to_child)
                child.stdin.flush()
        except OSError, ValueError:
            pass
        finally:
            guard.record_connection(
                conn=conn_id,
                event=EVENT_CLOSE,
                peer_pid=peer_pid,
                peer_uid=peer_uid,
                methods=shape,
                calls=calls,
            )
            if children:
                child = children[0]
                # a stdio MCP server exits when its stdin reaches end of file
                with contextlib.suppress(OSError, ValueError):
                    if child.stdin is not None:
                        child.stdin.close()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    child.wait(timeout=10.0)
                if child.poll() is None:  # pragma: no cover - a hung child
                    child.kill()
                    child.wait()
                # the answer can still be in the child's pipe when it exits:
                # let the pump drain it before the socket goes away, or the
                # last reply of a closing client is lost
                for pump in pumps:
                    pump.join(timeout=10.0)
                with contextlib.suppress(OSError):
                    conn.shutdown(socket.SHUT_RDWR)


def serve(
    socket_path: str | Path,
    command: Sequence[str],
    *,
    store_db: str | Path | None = None,
    ledger: str | Path | None = None,
    cwd: str | Path | None = None,
    ready: Callable[[], None] | None = None,
    stop: threading.Event | None = None,
    max_children: int = MAX_CHILDREN,
) -> None:
    """Serve ``command``'s stdio MCP on the Unix socket at ``socket_path``.

    One child per accepted connection, so a dropped client (pi reconnecting,
    the extension's one respawn) always gets a fresh server without touching
    the store, up to ``max_children`` at once: a client beyond the cap is
    closed at once and recorded, never served.  The socket file is created
    with :data:`SOCKET_MODE` (owner only) inside a directory made
    :data:`DIRECTORY_MODE`, so only the launcher and the uid the sandbox
    shares with it can connect.

    Args:
        socket_path: Socket file to create (a stale one is removed first).
        command: The MCP server command (``loci``).
        store_db: The run's store copy — the only ``db`` a call may name.
        ledger: Where the call records are appended (default: beside the
            store copy).
        cwd: Working directory of each child — the store directory, so the
            tool's default ``db="mem-core.db"`` names the run's copy.
        ready: Called once the socket accepts, before the accept loop.
        stop: Set to leave the accept loop (the launcher stops it on cleanup).
        max_children: Children served at once; extras are closed and counted.

    Raises:
        ValueError: When ``store_db`` is missing — without it the endpoint
            would be an unconfined bridge, which is the defect it exists to
            close (R1/R2 F1).
    """
    if store_db is None:
        raise ValueError("the store endpoint needs the run's store db to confine")
    guard = Guard(store_db, ledger)
    child_cwd = Path(cwd) if cwd is not None else Path(store_db).parent
    path = Path(socket_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.parent.chmod(DIRECTORY_MODE)
    if path.exists() or path.is_symlink():
        path.unlink()
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    permits = threading.Semaphore(max_children)
    next_conn = 0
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
            next_conn += 1
            conn_id = next_conn
            if not permits.acquire(blocking=False):
                with contextlib.suppress(LedgerError):
                    guard.record(conn=conn_id, method=None, refused=REFUSED_CONNECTION)
                with contextlib.suppress(OSError):
                    conn.close()
                continue
            threading.Thread(
                target=_serve_connection,
                args=(conn, tuple(command), child_cwd, guard, conn_id, permits),
                daemon=True,
            ).start()


def _serve_connection(
    conn: socket.socket,
    command: Sequence[str],
    cwd: Path,
    guard: Guard,
    conn_id: int,
    permits: threading.Semaphore,
) -> None:
    """Handle one connection and release its child slot, whatever happens."""
    try:
        _handle(conn, command, cwd, guard, conn_id)
    finally:
        permits.release()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.usefulness.loci_endpoint",
        description="Store endpoint and stdio bridge for the loci run store (G1).",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    serve_cmd = commands.add_parser("serve", help="serve a stdio MCP on a Unix socket")
    serve_cmd.add_argument("--socket", required=True, type=Path)
    serve_cmd.add_argument(
        "--store-db", type=Path, help="the run's store copy; the only db allowed"
    )
    serve_cmd.add_argument("--cwd", type=Path, help="working directory of each child")
    serve_cmd.add_argument(
        "--ledger", type=Path, help="call ledger (default: store dir)"
    )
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
    if args.store_db is None:
        print("loci endpoint: --store-db is required (confinement)", file=sys.stderr)
        return 2
    try:
        serve(
            args.socket,
            command,
            store_db=args.store_db,
            ledger=args.ledger,
            cwd=args.cwd,
        )
    except (OSError, KeyboardInterrupt, ValueError) as exc:
        print(f"loci endpoint: {exc}", file=sys.stderr)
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
