"""Tests for mem_core.sync.git_cluster — the cluster git transport.

Segment 3.6 verify gate: every git call runs through
``asyncio.create_subprocess_exec`` with an argument list and never a
shell; missing git, a failing command and a timeout raise typed errors
carrying only the stderr tail; open clones when the checkout is absent
and fetches with fast-forward when it is; ``changed_paths(since)``
returns status and path; ``push`` reports a rejection as a false return
rather than an exception (checked against real git in an integration
test); credentials are left entirely to git; unit tests use a fake git
executable, and the real-git tests skip with a reason when git is absent.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from mem_core.config import ClusterConfig
from mem_core.ports import ClusterTransport
from mem_core.sync import git_cluster
from mem_core.sync.git_cluster import (
    _STDERR_TAIL_CHARS,
    DivergedError,
    GitClusterTransport,
    GitCommandError,
    GitMissingError,
    GitTimeoutError,
    _stderr_tail,
)

_REMOTE = "https://example.invalid/cluster.git"

# ---------------------------------------------------------------------------
# The fake git executable (unit tests only)
# ---------------------------------------------------------------------------

_FAKE_GIT_IMPL = '''\
"""Fake git executable (test-local — segment 3.6 unit tests).

Reads a JSON scenario from ``$FAKE_GIT_SCENARIO`` mapping a git
subcommand to ``{"rc", "stdout", "stderr"}`` (plus an optional
``sleep``), logs every invocation's argv to ``$FAKE_GIT_LOG`` as one
JSON array per line, then plays the scenario.  An unhandled subcommand
exits 1 with a loud message so a test typo never passes silently.
"""

import json
import os
import sys
import time


def main() -> int:
    argv = sys.argv[1:]
    with open(os.environ["FAKE_GIT_LOG"], "a", encoding="utf-8") as log:
        log.write(json.dumps(argv) + "\\n")
    while argv and argv[0] == "-C":  # the transport's checkout prefix
        argv = argv[2:]
    command = argv[0] if argv else ""
    with open(os.environ["FAKE_GIT_SCENARIO"], encoding="utf-8") as handle:
        scenario = json.load(handle)
    spec = scenario.get(command, scenario.get("default"))
    if spec is None:
        sys.stderr.write(f"fake-git: no scenario for {command!r}\\n")
        return 1
    if spec.get("sleep"):
        time.sleep(float(spec["sleep"]))
    sys.stdout.write(spec.get("stdout", ""))
    sys.stderr.write(spec.get("stderr", ""))
    return int(spec.get("rc", 0))


if __name__ == "__main__":
    sys.exit(main())
'''


def _write_fake_git(tmp_path: Path) -> Path:
    """Write a fake git executable for this platform; return its path.

    POSIX gets a shebang script (the implementation inlined after the
    interpreter line); Windows gets a ``.cmd`` shim forwarding to the
    shared implementation file — CreateProcess runs ``.cmd`` files
    directly.  The adapter only ever sees an executable name; the fake
    is an implementation detail of the tests, not of the protocol.
    """
    impl = tmp_path / "fake_git_impl.py"
    impl.write_text(_FAKE_GIT_IMPL, encoding="utf-8")
    if sys.platform == "win32":
        exe = tmp_path / "fake-git.cmd"
        exe.write_text(
            f'@echo off\r\n"{sys.executable}" "{impl}" %*\r\n',
            encoding="utf-8",
        )
    else:
        exe = tmp_path / "fake-git"
        exe.write_text(f"#!{sys.executable}\n" + _FAKE_GIT_IMPL, encoding="utf-8")
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return exe


def _arm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: dict[str, object],
) -> Path:
    """Install a fake-git scenario; return the invocation-log path."""
    scenario_file = tmp_path / "scenario.json"
    scenario_file.write_text(json.dumps(scenario), encoding="utf-8")
    log = tmp_path / "invocations.log"
    monkeypatch.setenv("FAKE_GIT_SCENARIO", str(scenario_file))
    monkeypatch.setenv("FAKE_GIT_LOG", str(log))
    return log


def _invocations(log: Path) -> list[list[str]]:
    """Read the fake's invocation log (one argv list per line)."""
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def _subcommands(invocations: list[list[str]]) -> list[str]:
    """Extract each invocation's git subcommand (past any ``-C <dir>``)."""
    return [argv[2] if argv[0] == "-C" else argv[0] for argv in invocations]


def _transport(
    tmp_path: Path, fake_git: Path, *, timeout: float = 30.0
) -> GitClusterTransport:
    """Build a transport on the fake git with the dummy remote."""
    return GitClusterTransport(
        ClusterConfig(remote=_REMOTE, branch="main"),
        tmp_path / "checkout",
        git=str(fake_git),
        timeout=timeout,
    )


# ---------------------------------------------------------------------------
# The transport contract: argument lists, never a shell
# ---------------------------------------------------------------------------


def test_every_git_call_uses_subprocess_exec_with_an_argument_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The source launches git only via create_subprocess_exec — never a shell."""
    source = inspect.getsource(git_cluster)
    assert "asyncio.create_subprocess_exec(" in source
    for forbidden in (
        "shell=True",
        "shell = True",
        "os.system(",
        "os.popen(",
        "subprocess.run(",
        "subprocess.Popen(",
        "subprocess.call(",
        "check_output(",
    ):
        assert forbidden not in source
    # Behaviourally: the fake recorded real argv lists for every verb.
    fake = _write_fake_git(tmp_path)
    log = _arm(tmp_path, monkeypatch, {"default": {"rc": 0, "stdout": ""}})
    transport = _transport(tmp_path, fake)
    asyncio.run(transport.open())
    asyncio.run(transport.fetch_fast_forward())
    asyncio.run(transport.changed_paths("abc123"))
    asyncio.run(transport.push())
    calls = _invocations(log)
    assert _subcommands(calls) == ["clone", "fetch", "merge", "diff", "push"]
    # No credential material ever rides along in an argv.
    for argv in calls:
        for token in argv:
            lowered = token.lower()
            for word in ("credential", "password", "token", "askpass"):
                assert word not in lowered


def test_transport_carries_no_credential_handling() -> None:
    """Credentials are left entirely to git: no env, no askpass, no os import."""
    source = inspect.getsource(git_cluster)
    assert "import os" not in source
    assert "import subprocess" not in source
    assert "env=" not in inspect.getsource(GitClusterTransport._spawn)


def test_adapter_satisfies_the_cluster_transport_protocol(tmp_path: Path) -> None:
    """GitClusterTransport is a ClusterTransport at runtime."""
    transport = GitClusterTransport(
        ClusterConfig(remote=_REMOTE), tmp_path / "checkout"
    )
    assert isinstance(transport, ClusterTransport)


# ---------------------------------------------------------------------------
# Typed failures: missing git, failing command, timeout
# ---------------------------------------------------------------------------


def test_missing_git_raises_typed_error(tmp_path: Path) -> None:
    """A git executable that cannot launch raises GitMissingError."""
    transport = GitClusterTransport(
        ClusterConfig(remote=_REMOTE),
        tmp_path / "checkout",
        git=str(tmp_path / "no-such-git-binary"),
    )
    with pytest.raises(GitMissingError) as excinfo:
        asyncio.run(transport.open())
    assert "no-such-git-binary" in str(excinfo.value)


def test_failing_command_raises_typed_error_with_stderr_tail_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A non-zero exit raises GitCommandError carrying only the stderr tail."""
    fake = _write_fake_git(tmp_path)
    filler = "\n".join(f"noise-line-{i:04d}" for i in range(500))
    stderr = f"HEAD-OF-STDERR\n{filler}\nTAIL-OF-STDERR\n"
    assert len(stderr) > _STDERR_TAIL_CHARS  # the fixture really overflows
    _arm(tmp_path, monkeypatch, {"clone": {"rc": 128, "stderr": stderr}})
    transport = _transport(tmp_path, fake)
    with pytest.raises(GitCommandError) as excinfo:
        asyncio.run(transport.open())
    message = str(excinfo.value)
    assert "exit 128" in message
    assert "TAIL-OF-STDERR" in message
    assert "HEAD-OF-STDERR" not in message
    assert len(message) < len(stderr)


def test_stderr_tail_redacts_url_userinfo() -> None:
    """Review fix: git failure messages echo the remote URL; a
    token-bearing remote must not leak into the logs (the loop logs
    every cluster failure's message)."""
    stderr = (
        "fatal: unable to access "
        "'https://alice:sekret-token@host.example/cluster.git/': "
        "The requested URL returned error: 403"
    )
    tail = _stderr_tail(stderr)
    assert "sekret-token" not in tail
    assert "alice" not in tail
    assert "https://[redacted]@host.example/cluster.git/" in tail
    assert "returned error: 403" in tail  # the useful part survives


def test_stderr_tail_redaction_survives_truncation() -> None:
    """The userinfo is redacted BEFORE truncation: a tail cut that
    drops the ``://`` prefix can never expose the token."""
    token = "T" * 1500
    stderr = "filler " * 1200 + f"fatal: 'https://u:{token}@h/p.git': boom"
    tail = _stderr_tail(stderr)
    assert token not in tail
    assert "[redacted]@h/p.git" in tail


def test_timeout_raises_typed_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A command running past the timeout is killed and raises GitTimeoutError."""
    fake = _write_fake_git(tmp_path)
    _arm(tmp_path, monkeypatch, {"clone": {"rc": 0, "sleep": 5}})
    transport = _transport(tmp_path, fake, timeout=0.3)
    with pytest.raises(GitTimeoutError) as excinfo:
        asyncio.run(transport.open())
    assert "timed out" in str(excinfo.value)


# ---------------------------------------------------------------------------
# open: clone when absent, no-op when present
# ---------------------------------------------------------------------------


def test_open_clones_when_checkout_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no checkout the transport clones the remote into it."""
    fake = _write_fake_git(tmp_path)
    log = _arm(tmp_path, monkeypatch, {"clone": {"rc": 0}})
    transport = _transport(tmp_path, fake)
    asyncio.run(transport.open())
    assert _invocations(log) == [["clone", _REMOTE, str(tmp_path / "checkout")]]


def test_open_is_a_noop_when_checkout_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An existing ``.git`` directory means the checkout is already open."""
    fake = _write_fake_git(tmp_path)
    log = _arm(tmp_path, monkeypatch, {"default": {"rc": 0}})
    (tmp_path / "checkout" / ".git").mkdir(parents=True)
    transport = _transport(tmp_path, fake)
    asyncio.run(transport.open())
    assert _invocations(log) == []


def test_open_removes_half_cloned_debris_before_cloning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review fix: a clone killed mid-way leaves a ``.git``-less,
    non-empty checkout that makes every later clone fail forever;
    ``open()`` treats it as failed-clone debris (the location is
    sync-owned) and clones into a clean directory."""
    fake = _write_fake_git(tmp_path)
    log = _arm(tmp_path, monkeypatch, {"clone": {"rc": 0}})
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "objects").write_text("half-downloaded")
    transport = _transport(tmp_path, fake)
    asyncio.run(transport.open())
    assert _invocations(log) == [["clone", _REMOTE, str(checkout)]]
    assert not (checkout / "objects").exists()  # the debris is gone


# ---------------------------------------------------------------------------
# fetch_fast_forward: explicit refspec, then the atomic ff-only merge
# ---------------------------------------------------------------------------


def test_fetch_fast_forward_fetches_then_ff_merges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fetch mirrors the remote branch, then one merge --ff-only lands it."""
    fake = _write_fake_git(tmp_path)
    log = _arm(tmp_path, monkeypatch, {"default": {"rc": 0}})
    transport = _transport(tmp_path, fake)
    asyncio.run(transport.fetch_fast_forward())
    checkout = str(tmp_path / "checkout")
    assert _invocations(log) == [
        [
            "-C",
            checkout,
            "fetch",
            "--no-tags",
            "origin",
            "+refs/heads/main:refs/remotes/origin/main",
        ],
        ["-C", checkout, "merge", "--ff-only", "refs/remotes/origin/main"],
    ]


def test_fetch_fast_forward_honours_a_non_default_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cluster configured with a non-default branch fetches and merges that branch."""
    fake = _write_fake_git(tmp_path)
    log = _arm(tmp_path, monkeypatch, {"default": {"rc": 0}})
    transport = GitClusterTransport(
        ClusterConfig(remote=_REMOTE, branch="dev"),
        tmp_path / "checkout",
        git=str(fake),
    )
    asyncio.run(transport.fetch_fast_forward())
    calls = _invocations(log)
    assert calls[0][-1] == "+refs/heads/dev:refs/remotes/origin/dev"
    assert calls[1] == [
        "-C",
        str(tmp_path / "checkout"),
        "merge",
        "--ff-only",
        "refs/remotes/origin/dev",
    ]


def test_fetch_fast_forward_failure_raises_typed_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing fetch (e.g. a missing remote ref) raises with the stderr tail."""
    fake = _write_fake_git(tmp_path)
    _arm(
        tmp_path,
        monkeypatch,
        {
            "fetch": {
                "rc": 128,
                "stderr": "fatal: couldn't find remote ref refs/heads/main\n",
            }
        },
    )
    transport = _transport(tmp_path, fake)
    with pytest.raises(GitCommandError) as excinfo:
        asyncio.run(transport.fetch_fast_forward())
    assert "couldn't find remote ref" in str(excinfo.value)


def test_diverged_merge_raises_typed_diverged_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A non-zero ``merge --ff-only`` on a diverged checkout raises the
    typed :class:`DivergedError` (the engine's recovery trigger), never
    merges."""
    fake = _write_fake_git(tmp_path)
    _arm(
        tmp_path,
        monkeypatch,
        {
            "default": {"rc": 0},
            "merge": {
                "rc": 128,
                "stderr": "fatal: Not possible to fast-forward, aborting.\n",
            },
        },
    )
    transport = _transport(tmp_path, fake)
    with pytest.raises(DivergedError) as excinfo:
        asyncio.run(transport.fetch_fast_forward())
    assert "diverged" in str(excinfo.value)


def test_other_merge_failure_stays_a_command_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A merge failure without a divergence marker (a dirty worktree)
    stays a :class:`GitCommandError` — only divergence is recoverable
    by taking the remote tree."""
    fake = _write_fake_git(tmp_path)
    _arm(
        tmp_path,
        monkeypatch,
        {
            "default": {"rc": 0},
            "merge": {
                "rc": 1,
                "stderr": "error: Your local changes would be overwritten by merge.\n",
            },
        },
    )
    transport = _transport(tmp_path, fake)
    with pytest.raises(GitCommandError) as excinfo:
        asyncio.run(transport.fetch_fast_forward())
    assert "git merge failed" in str(excinfo.value)


# ---------------------------------------------------------------------------
# changed_paths: status and path, first sync vs incremental
# ---------------------------------------------------------------------------


def test_changed_paths_first_sync_reports_every_tracked_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A first sync (``since=None``) reports every tracked file as added."""
    fake = _write_fake_git(tmp_path)
    log = _arm(tmp_path, monkeypatch, {"ls-files": {"rc": 0, "stdout": "a.md\0b.md\0"}})
    transport = _transport(tmp_path, fake)
    assert asyncio.run(transport.changed_paths(None)) == [
        ("A", "a.md"),
        ("A", "b.md"),
    ]
    assert _invocations(log) == [["-C", str(tmp_path / "checkout"), "ls-files", "-z"]]


def test_changed_paths_since_returns_status_and_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Incremental diffs give verbatim statuses; the diff runs --no-renames."""
    fake = _write_fake_git(tmp_path)
    log = _arm(
        tmp_path,
        monkeypatch,
        {"diff": {"rc": 0, "stdout": "A\0one.md\0M\0two.md\0D\0three.md\0"}},
    )
    transport = _transport(tmp_path, fake)
    result = asyncio.run(transport.changed_paths("abc123"))
    assert result == [("A", "one.md"), ("M", "two.md"), ("D", "three.md")]
    assert _invocations(log) == [
        [
            "-C",
            str(tmp_path / "checkout"),
            "diff",
            "--no-renames",
            "--name-status",
            "-z",
            "abc123",
            "HEAD",
        ]
    ]


def test_changed_paths_since_empty_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty diff (nothing new since *since*) yields no entries."""
    fake = _write_fake_git(tmp_path)
    _arm(tmp_path, monkeypatch, {"diff": {"rc": 0, "stdout": ""}})
    transport = _transport(tmp_path, fake)
    assert asyncio.run(transport.changed_paths("abc123")) == []


# ---------------------------------------------------------------------------
# push: acceptance true, rejection false, hard failure raises
# ---------------------------------------------------------------------------


def test_push_acceptance_returns_true(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An accepted push returns True and pushes HEAD onto the cluster branch."""
    fake = _write_fake_git(tmp_path)
    log = _arm(
        tmp_path,
        monkeypatch,
        {"push": {"rc": 0, "stderr": f"To {_REMOTE}\n"}},
    )
    transport = _transport(tmp_path, fake)
    assert asyncio.run(transport.push()) is True
    assert _invocations(log) == [
        [
            "-C",
            str(tmp_path / "checkout"),
            "push",
            "origin",
            "HEAD:refs/heads/main",
        ]
    ]


def test_push_up_to_date_returns_true(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """git's "Everything up-to-date" (exit 0) is an acceptance."""
    fake = _write_fake_git(tmp_path)
    _arm(
        tmp_path,
        monkeypatch,
        {"push": {"rc": 0, "stderr": "Everything up-to-date\n"}},
    )
    transport = _transport(tmp_path, fake)
    assert asyncio.run(transport.push()) is True


@pytest.mark.parametrize(
    "stderr",
    [
        "! [rejected]        HEAD -> main (fetch first)\n"
        "error: failed to push some refs\n",
        "! [rejected]        HEAD -> main (non-fast-forward)\n"
        "error: failed to push some refs\n",
        "error: failed to push some refs\n"
        "Updates were rejected because the remote contains work that you do not have\n",
    ],
)
def test_push_rejection_returns_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stderr: str
) -> None:
    """A non-fast-forward rejection is a false return, not an exception."""
    fake = _write_fake_git(tmp_path)
    _arm(tmp_path, monkeypatch, {"push": {"rc": 1, "stderr": stderr}})
    transport = _transport(tmp_path, fake)
    assert asyncio.run(transport.push()) is False


def test_push_hard_failure_raises_typed_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A push failing for a non-rejection reason raises with the stderr tail."""
    fake = _write_fake_git(tmp_path)
    _arm(
        tmp_path,
        monkeypatch,
        {"push": {"rc": 1, "stderr": "fatal: authentication failed\n"}},
    )
    transport = _transport(tmp_path, fake)
    with pytest.raises(GitCommandError) as excinfo:
        asyncio.run(transport.push())
    assert "authentication failed" in str(excinfo.value)


# ---------------------------------------------------------------------------
# Real-git integration tests (skip with a reason when git is absent)
# ---------------------------------------------------------------------------

_HAS_GIT = shutil.which("git") is not None

_NEEDS_GIT = pytest.mark.skipif(
    not _HAS_GIT, reason="git executable not found; real-git test needs git"
)


def _git(*args: str, cwd: Path | None = None) -> str:
    """Run a real git command synchronously for fixture setup.

    Test-only fixture code may drive git directly; the adapter under
    test is the only thing held to create_subprocess_exec.
    """
    result = subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def _init_bare_remote(tmp_path: Path) -> Path:
    """Create a bare remote whose HEAD names the cluster branch."""
    remote = tmp_path / "remote.git"
    _git("init", "--bare", "-b", "main", str(remote))
    return remote


def _clone_seed(tmp_path: Path, remote: Path, name: str) -> Path:
    """Clone the remote into a seed working copy with a git identity."""
    seed = tmp_path / name
    _git("clone", "-q", str(remote), str(seed))
    _git("-C", str(seed), "config", "user.email", "t@example.invalid")
    _git("-C", str(seed), "config", "user.name", "t")
    return seed


def _commit_and_push(seed: Path, file_name: str) -> str:
    """Write, commit and push one file from the seed; return the commit id."""
    (seed / file_name).write_text(f"{file_name} content\n", encoding="utf-8")
    _git("-C", str(seed), "add", file_name)
    _git("-C", str(seed), "commit", "-m", f"add {file_name}")
    _git("-C", str(seed), "push", "-q", "origin", "HEAD:refs/heads/main")
    return _git("-C", str(seed), "rev-parse", "HEAD")


@_NEEDS_GIT
def test_real_git_clone_fetch_changed_paths_and_push(tmp_path: Path) -> None:
    """Full cycle against real git: empty clone, push, clone, fetch, ff, diffs."""
    remote = _init_bare_remote(tmp_path)
    cluster = ClusterConfig(remote=str(remote), branch="main")

    # First transport: clones the empty remote, commits, pushes.
    checkout1 = tmp_path / "checkout1"
    t1 = GitClusterTransport(cluster, checkout1)
    asyncio.run(t1.open())
    assert (checkout1 / ".git").exists()
    _git("-C", str(checkout1), "config", "user.email", "t@example.invalid")
    _git("-C", str(checkout1), "config", "user.name", "t")
    (checkout1 / "a.md").write_text("a\n", encoding="utf-8")
    _git("-C", str(checkout1), "add", "a.md")
    _git("-C", str(checkout1), "commit", "-m", "first")
    assert asyncio.run(t1.push()) is True
    sha1 = _git("-C", str(checkout1), "rev-parse", "HEAD")

    # Second transport: clones the populated remote; fetch is current.
    checkout2 = tmp_path / "checkout2"
    t2 = GitClusterTransport(cluster, checkout2)
    asyncio.run(t2.open())
    assert (checkout2 / ".git").exists()
    asyncio.run(t2.fetch_fast_forward())
    assert asyncio.run(t2.changed_paths(None)) == [("A", "a.md")]

    # The remote moves; t2 fast-forwards and sees exactly the increment.
    seed = _clone_seed(tmp_path, remote, "seed")
    sha2 = _commit_and_push(seed, "b.md")
    asyncio.run(t2.fetch_fast_forward())
    assert asyncio.run(t2.changed_paths(sha1)) == [("A", "b.md")]
    assert asyncio.run(t2.changed_paths(sha2)) == []
    assert _git("-C", str(remote), "rev-parse", "main") == sha2


@_NEEDS_GIT
def test_real_git_no_renames_reports_move_as_delete_and_add(tmp_path: Path) -> None:
    """With --no-renames a move reports both paths; a deletion reports one D."""
    remote = _init_bare_remote(tmp_path)
    cluster = ClusterConfig(remote=str(remote), branch="main")

    # Seed the remote with two files, then move one and delete the other.
    seed = _clone_seed(tmp_path, remote, "seed")
    (seed / "old.md").write_text("moved content\n", encoding="utf-8")
    (seed / "gone.md").write_text("deleted content\n", encoding="utf-8")
    _git("-C", str(seed), "add", "old.md", "gone.md")
    _git("-C", str(seed), "commit", "-m", "seed two files")
    _git("-C", str(seed), "push", "-q", "origin", "HEAD:refs/heads/main")
    sha1 = _git("-C", str(seed), "rev-parse", "HEAD")

    _git("-C", str(seed), "mv", "old.md", "new.md")
    _git("-C", str(seed), "rm", "-q", "gone.md")
    _git("-C", str(seed), "commit", "-m", "move one, delete one")
    _git("-C", str(seed), "push", "-q", "origin", "HEAD:refs/heads/main")

    # The transport's checkout fast-forwards and sees the increment: the
    # move is D + A (never R100) and the deletion is a single D.
    checkout = tmp_path / "checkout"
    transport = GitClusterTransport(cluster, checkout)
    asyncio.run(transport.open())
    asyncio.run(transport.fetch_fast_forward())
    result = asyncio.run(transport.changed_paths(sha1))
    assert set(result) == {("D", "old.md"), ("A", "new.md"), ("D", "gone.md")}


@_NEEDS_GIT
def test_real_git_push_rejection_returns_false(tmp_path: Path) -> None:
    """A real non-fast-forward rejection is a false return, not an exception."""
    remote = _init_bare_remote(tmp_path)
    cluster = ClusterConfig(remote=str(remote), branch="main")

    # Seed the remote with one commit.
    seed = _clone_seed(tmp_path, remote, "seed")
    sha1 = _commit_and_push(seed, "a.md")

    # t2 clones at sha1; the remote then moves ahead.
    checkout2 = tmp_path / "checkout2"
    t2 = GitClusterTransport(cluster, checkout2)
    asyncio.run(t2.open())
    _commit_and_push(seed, "b.md")

    # t2 now holds a local commit on top of a stale base: diverged.
    _git("-C", str(checkout2), "config", "user.email", "t@example.invalid")
    _git("-C", str(checkout2), "config", "user.name", "t")
    (checkout2 / "c.md").write_text("c\n", encoding="utf-8")
    _git("-C", str(checkout2), "add", "c.md")
    _git("-C", str(checkout2), "commit", "-m", "c")
    assert asyncio.run(t2.push()) is False

    # The rejected push left the remote untouched.
    assert _git("-C", str(remote), "rev-parse", "main") == _git(
        "-C", str(seed), "rev-parse", "HEAD"
    )
    assert sha1 != _git("-C", str(remote), "rev-parse", "main")

    # And the ff-only fetch refuses the diverged tree instead of merging
    # — the typed DivergedError the engine recovers from.
    with pytest.raises(DivergedError):
        asyncio.run(t2.fetch_fast_forward())
