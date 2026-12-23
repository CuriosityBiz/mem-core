"""Cluster git transport — the git adapter behind ``ClusterTransport``.

Segment 3.6 of the clusters plan: the transport moves one cluster checkout
between the local machine and its remote git repository.  It is mem_core's
first process launcher — every git call runs through
``asyncio.create_subprocess_exec`` with an argument list, never a shell
(invariant 6) — and no git library is added.

Credentials are left entirely to git: the adapter passes no askpass
handling, no prompt interception and no credential material of any kind;
a local-path remote needs none, and a network remote uses whatever git
itself is configured with.

The transport owns the remote side of the checkout only — ``open`` clones
when the checkout is absent, ``fetch_fast_forward`` updates it by
fast-forward (raising :class:`DivergedError` when the checkout diverged),
``changed_paths`` reports what moved
since a synced commit and ``push`` reports a rejection as a false return.
Staging, committing and the work-tree plan are the push engine's job
(segment 3.8); the pre-git ``Exchange.sync`` stub in ``mem_core.exchange``
is superseded by this adapter.

Typed failures are module-local here, mirroring ``exchange.py``'s
module-local ``ExchangeError`` family; ``sync/errors.py`` stays the
Cluster* record-format family.  Every error message carries the failing
command's stderr tail only — never the full output, and never memory
content.
"""

from __future__ import annotations

import asyncio
import re
import shutil
from pathlib import Path

from mem_core.config import ClusterConfig

# ---------------------------------------------------------------------------
# Typed transport errors (module-local; sync/errors.py keeps the Cluster*
# record-format family — see the module docstring)
# ---------------------------------------------------------------------------


class ClusterTransportError(Exception):
    """Base exception for cluster git-transport failures."""


class GitMissingError(ClusterTransportError):
    """The git executable is not present.

    Raised when the OS cannot launch the git executable at all — the
    transport never falls back to a shell or to a git library.
    """


class GitCommandError(ClusterTransportError):
    """A git command exited non-zero.

    The message carries the tail of the command's stderr only — never
    its full output, and never memory content.
    """


class GitTimeoutError(ClusterTransportError):
    """A git command ran past the transport timeout and was killed."""


class DivergedError(ClusterTransportError):
    """The checkout diverged from the remote branch — fast-forward refused.

    Raised by :meth:`GitClusterTransport.fetch_fast_forward` when
    ``merge --ff-only`` refuses because the checkout carries local
    commits the remote does not have (typically an unpushed crash
    leftover).  The engine recovers by taking the remote tree (fetch +
    ``reset --hard``) and retrying — the same recovery the push replay
    uses for a rejection — because every local write is an idempotent
    upsert the pure plan re-derives from the store.
    """


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_GIT_TIMEOUT_SECONDS = 120.0
"""Default per-command timeout, in seconds, for one git invocation."""

_STDERR_TAIL_CHARS = 2000
"""How many trailing characters of a failing command's stderr an error message keeps."""

_REJECTION_MARKERS = (
    "[rejected]",
    "non-fast-forward",
    "fetch first",
    "updates were rejected",
)
"""stderr markers that turn a failing ``git push`` into a rejection (``False``).

git push exits non-zero for both a non-fast-forward rejection and a hard
failure (credentials, network); these markers appear only in the
rejection output — the ``! [rejected] …`` ref line and the "Updates were
rejected because …" hint.
"""

_DIVERGENCE_MARKERS = ("not possible to fast-forward",)
"""stderr markers that turn a failing ``git merge --ff-only`` into a
:class:`DivergedError`.

git's merge failure output for a diverged checkout is "fatal: Not
possible to fast-forward, aborting."; other merge failures (a dirty
worktree, unrelated histories) stay :class:`GitCommandError` — only the
 divergence is recoverable by taking the remote tree.
"""


# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------


# Review fix: git echoes the remote URL in failure messages ("fatal:
# unable to access 'https://user:token@host/cluster.git/': ..."), and
# the loop logs every cluster failure's message — a token-bearing
# remote would leak it into the logs.  Redact the whole userinfo;
# scheme, host and path stay for debugging.
_USERINFO_IN_URL = re.compile(r"://[^/\s@]*@")


def _redact_url_userinfo(text: str) -> str:
    """Replace URL userinfo (``user:token@``) with ``[redacted]@``."""
    return _USERINFO_IN_URL.sub("://[redacted]@", text)


def _stderr_tail(stderr: str) -> str:
    """Return the last ``_STDERR_TAIL_CHARS`` characters of *stderr*.

    URL userinfo is redacted BEFORE truncation (review fix — see
    :data:`_USERINFO_IN_URL`): a tail cut that drops the ``://``
    prefix must never expose a partial token.
    """
    redacted = _redact_url_userinfo(stderr)
    if len(redacted) <= _STDERR_TAIL_CHARS:
        return redacted
    return "…" + redacted[-_STDERR_TAIL_CHARS:]


def _parse_name_status(output: str) -> list[tuple[str, str]]:
    """Parse ``git diff --name-status -z`` output into ``(status, path)`` pairs.

    The stream is NUL-separated: a status token followed by one path per
    entry, or two paths for a rename/copy (an ``R``/``C`` status).  A
    rename or copy reports its *destination* path; the source path is
    omitted.  The rename branch is kept for robustness only: the sole
    caller runs the diff with ``--no-renames`` (segment 6), so ``R`` and
    ``C`` statuses never appear — a move arrives as a ``D`` of the old
    path plus an ``A`` of the new one, and a deletion is always a ``D``.
    """
    tokens = output.split("\0")
    if tokens and tokens[-1] == "":
        tokens.pop()
    entries: list[tuple[str, str]] = []
    i = 0
    while i < len(tokens):
        status = tokens[i]
        i += 1
        if status[0:1] in ("R", "C") and i + 1 < len(tokens):
            entries.append((status, tokens[i + 1]))
            i += 2
        elif i < len(tokens):
            entries.append((status, tokens[i]))
            i += 1
    return entries


def _is_rejection(stderr: str) -> bool:
    """True when *stderr* shows git refused the push as non-fast-forward."""
    lowered = stderr.lower()
    return any(marker in lowered for marker in _REJECTION_MARKERS)


def _is_diverged(stderr: str) -> bool:
    """True when *stderr* shows ``merge --ff-only`` refused a diverged checkout."""
    lowered = stderr.lower()
    return any(marker in lowered for marker in _DIVERGENCE_MARKERS)


# ---------------------------------------------------------------------------
# The adapter
# ---------------------------------------------------------------------------


class GitClusterTransport:
    """Drives one cluster checkout's git remote (cluster plan §3.6).

    Every git call runs through ``asyncio.create_subprocess_exec`` with
    an argument list — never a shell (invariant 6) — and no git library
    is added.  Credentials are left entirely to git: the adapter passes
    no askpass handling, no prompt interception and no credential
    material; the spawned git inherits the environment as-is.

    The transport owns the remote side of the checkout only: ``open``
    clones when the checkout is absent, ``fetch_fast_forward`` updates it
    by fast-forward, ``changed_paths`` reports what moved since a synced
    commit and ``push`` reports a rejection as a false return.  Staging,
    committing and the work-tree plan are the push engine's job (segment
    3.8), not this adapter's.
    """

    def __init__(
        self,
        cluster: ClusterConfig,
        checkout: Path,
        *,
        git: str = "git",
        timeout: float = _GIT_TIMEOUT_SECONDS,
    ) -> None:
        """Bind the transport to one cluster and its local checkout.

        Args:
            cluster: The cluster configuration; only ``remote`` and
                ``branch`` are used — projects and scopes are the sync
                engine's concern, never the transport's.
            checkout: Local directory the cluster clones into and syncs
                in; its parent directory must exist (``git clone``
                creates only the final directory).
            git: Git executable to launch — ``"git"`` by default; tests
                point it at a fake executable.  An implementation detail
                of the adapter, not a protocol member.
            timeout: Per-command timeout, in seconds.
        """
        self._remote = cluster.remote
        self._branch = cluster.branch
        self._checkout = checkout
        self._git = git
        self._timeout = timeout

    async def open(self) -> None:
        """Open the checkout: clone the remote when it is absent.

        When ``.git`` is already present the checkout counts as open and
        nothing runs.  A clone of an empty remote succeeds with a warning
        and no commits — the first :meth:`fetch_fast_forward` then
        fast-forwards the unborn branch onto the remote's branch; the
        local branch name never matters because every push uses the
        explicit ``HEAD:refs/heads/<branch>`` refspec.

        A ``.git``-less, non-empty checkout is removed before cloning
        (review fix): a clone killed mid-way used to leave such debris
        behind, and ``git clone`` refuses a non-empty target — every
        later clone would fail forever.  The checkout location is
        sync-owned (plan §3.8: the CLI pre-creates the directory), so
        debris there can only come from a failed clone; a ``.git``
        checkout is never touched.
        """
        if (self._checkout / ".git").exists():
            return
        if self._checkout.exists() and any(self._checkout.iterdir()):
            shutil.rmtree(self._checkout)
        await self._run("clone", ["clone", self._remote, str(self._checkout)])

    async def fetch_fast_forward(self) -> None:
        """Fetch the cluster branch and fast-forward the checkout onto it.

        The fetch uses an explicit refspec that mirrors the remote branch
        into ``refs/remotes/origin/<branch>`` (force-updated, like a
        remote-tracking ref), then a single ``merge --ff-only`` performs
        the atomic fast-forward: a diverged checkout raises
        :class:`DivergedError` instead of silently merging — the sync
        engine recovers by taking the remote tree (the push replay's
        ``reset --hard`` recovery) and retrying the pull (plan §3.4).
        """
        tracking = f"refs/remotes/origin/{self._branch}"
        await self._run(
            "fetch",
            self._checkout_argv(
                [
                    "fetch",
                    "--no-tags",
                    "origin",
                    f"+refs/heads/{self._branch}:{tracking}",
                ]
            ),
        )
        returncode, _stdout, stderr = await self._spawn(
            "merge", self._checkout_argv(["merge", "--ff-only", tracking])
        )
        if returncode != 0:
            if _is_diverged(stderr):
                raise DivergedError(
                    f"checkout diverged from origin/{self._branch} — "
                    f"merge --ff-only refused (exit {returncode})"
                )
            raise GitCommandError(
                f"git merge failed (exit {returncode}): {_stderr_tail(stderr)}"
            )

    async def changed_paths(self, since: str | None) -> list[tuple[str, str]]:
        """List ``(status, path)`` for everything changed since *since*.

        *since* is a commit id in the checkout — the last synced commit —
        and the diff runs ``<since>..HEAD`` with ``--no-renames``.  ``None``
        means a first sync: every tracked file is reported as added (``"A"``).

        Statuses are git's verbatim ``--name-status`` codes (``A``, ``M``,
        ``D``, …).  With ``--no-renames`` a deletion is always reported as a
        ``D`` and a move as a ``D`` of the old path plus an ``A`` of the
        new path (segment 6) — that is what lets pull's deletion rule trust
        a ``D``.  Rename and copy statuses never appear.
        """
        if since is None:
            output = await self._run(
                "ls-files", self._checkout_argv(["ls-files", "-z"])
            )
            return [("A", path) for path in output.split("\0") if path]
        output = await self._run(
            "diff",
            self._checkout_argv(
                ["diff", "--no-renames", "--name-status", "-z", since, "HEAD"]
            ),
        )
        return _parse_name_status(output)

    async def push(self) -> bool:
        """Push the checkout's HEAD onto the cluster branch.

        Returns ``True`` when the remote accepted the push (including
        "Everything up-to-date").  A non-fast-forward rejection — the
        remote moved ahead — returns ``False``; any other failure
        (credentials, network, a missing remote ref) raises a typed error
        carrying the stderr tail.
        """
        returncode, _stdout, stderr = await self._spawn(
            "push",
            self._checkout_argv(["push", "origin", f"HEAD:refs/heads/{self._branch}"]),
        )
        if returncode == 0:
            return True
        if _is_rejection(stderr):
            return False
        raise GitCommandError(
            f"git push failed (exit {returncode}): {_stderr_tail(stderr)}"
        )

    # -- internals ----------------------------------------------------------

    def _checkout_argv(self, args: list[str]) -> list[str]:
        """Prefix *args* with the checkout's ``git -C`` directory.

        Every in-checkout command runs with ``-C <checkout>`` so the
        adapter never changes the process's working directory; ``clone``
        is the exception — the checkout does not exist yet.
        """
        return ["-C", str(self._checkout), *args]

    async def _spawn(self, name: str, argv: list[str]) -> tuple[int, str, str]:
        """Launch git with *argv* (a full argument list — never a shell).

        Returns ``(returncode, stdout, stderr)``.  The executable and the
        environment are inherited as-is: no credential handling of any
        kind (credentials are left entirely to git).  A missing git
        executable raises :class:`GitMissingError`; a command that runs
        past the timeout is killed and raises :class:`GitTimeoutError`.
        """
        try:
            proc = await asyncio.create_subprocess_exec(
                self._git,
                *argv,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            raise GitMissingError(f"git executable not found: {self._git!r}") from exc
        try:
            out, err = await asyncio.wait_for(proc.communicate(), self._timeout)
        except TimeoutError:
            proc.kill()
            await proc.communicate()
            raise GitTimeoutError(
                f"git {name} timed out after {self._timeout:g}s and was killed"
            ) from None
        returncode = proc.returncode if proc.returncode is not None else -1
        return (
            returncode,
            out.decode("utf-8", "replace"),
            err.decode("utf-8", "replace"),
        )

    async def _run(self, name: str, argv: list[str]) -> str:
        """Run git with *argv*, raising a typed error on any failure.

        Returns stdout (decoded, replacement characters for invalid
        bytes).  A non-zero exit raises :class:`GitCommandError` carrying
        the stderr tail only.
        """
        returncode, stdout, stderr = await self._spawn(name, argv)
        if returncode != 0:
            raise GitCommandError(
                f"git {name} failed (exit {returncode}): {_stderr_tail(stderr)}"
            )
        return stdout
