"""Tests for mem_core.sync.engine and mem_core.sync.loop (segment 3.10).

Segment 3.10 verify clauses carried here:

* one cycle runs pull, judge (a no-op while Stage J is off) and push
  and returns a count-only report — the ordering test drives a full
  cycle against a recording transport and a judge spy sharing one call
  log;
* ``--dry-run`` writes nothing — the dry-run cycle builds the plan and
  leaves store, outbox, state and the embedding provider untouched;
* the loop runs when the pending count reaches the threshold or the
  interval elapses, stops on interrupt, and backs off after an error —
  the loop fakes (sleep/clock/outbox/runner) drive each trigger;
* two stores sharing one remote through a fake transport end with the
  same memory in both — the shared-remote fake moves real cluster files
  between two checkouts (the engine's own git plumbing still needs a
  real local repo in each checkout, as in production);
* the cycle's push plan reads the store's strands (a spy store records
  the bulk read, and one strand file lands in the checkout), and no
  report counts tombstones (segment 8, plan v3 §2);
* no call to the embedding provider happens on a pull with nothing
  new — the empty-cycle test asserts ``_embed_calls == 0``.

Fixtures follow the 3.8/3.9 precedents: ``FakeEmbedder`` (no model
download), real in-memory stores, real outbox files, fixed ``now``
stamp, and the ``_NEEDS_GIT`` skipif for the cycle shapes whose push
step commits through real git.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from mem_core.config import ClusterConfig
from mem_core.embedding.fake_provider import FakeEmbedder
from mem_core.storage.outbox_sqlite import SQLiteOutbox
from mem_core.storage.relational_store import RelationalStore
from mem_core.sync.cluster import ClusterFiles
from mem_core.sync.engine import CycleReport, run_cycle
from mem_core.sync.errors import ClusterError
from mem_core.sync.git_cluster import GitClusterTransport, GitCommandError
from mem_core.sync.loop import parse_interval, run_loop
from mem_core.sync.pull import PullReport
from mem_core.sync.push import PushReport
from mem_core.sync.state import state_path
from mem_core.types import Memory

_NOW = "2026-12-18T00:00:00+00:00"


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


def _hash(content: str) -> str:
    """sha256(content) — the content-derived-id recipe (Storer invariant)."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _memory(
    content: str, project: str, *, topic_id: str, memory_id: str | None = None
) -> Memory:
    """A store memory with the fixture embedding shape (test_push precedent)."""
    mid = memory_id if memory_id is not None else _hash(content)
    return Memory(
        memory_id=mid,
        project=project,
        topic_id=topic_id,
        content=content,
        embedding=[0.1, 0.2, 0.3],
        idempotency_key=mid,
        embedding_model_id="fake-model",
    )


def _store_with(memories: list[Memory]) -> RelationalStore:
    """A store holding *memories*; every memory's topic upserted first
    (the schema enforces the topic foreign key)."""
    store = RelationalStore(":memory:")
    seen: set[str] = set()
    for mem in memories:
        if mem.topic_id not in seen:
            seen.add(mem.topic_id)
            asyncio.run(store.upsert_topic(mem.topic_id, mem.project, mem.topic_id))
    for mem in memories:
        asyncio.run(store.append(mem))
    return store


class _StrandSpyStore(RelationalStore):
    """A :class:`RelationalStore` recording ``list_strands`` calls —
    the segment 8 spy store proving the cycle's push plan reads the
    store's strands (``build_push_plan`` fetches them itself)."""

    def __init__(self) -> None:
        super().__init__(":memory:")
        self.strand_reads = 0

    async def list_strands(self) -> list[tuple[str, str, str, float]]:
        self.strand_reads += 1
        return await super().list_strands()


class _RecordingIndex:
    """Minimal vector-index stand-in recording indexed ids (test_pull
    precedent)."""

    def __init__(self) -> None:
        self.indexed: list[str] = []

    async def index_memory(self, memory_id: str, embedding: list[float]) -> None:
        self.indexed.append(memory_id)

    async def search(self, query_embedding: list[float], **kw: Any) -> list[Any]:
        return []


class _JudgeSpy:
    """JudgePass stand-in: records into the shared call log, optionally
    raises."""

    def __init__(
        self, calls: list[str] | None = None, error: Exception | None = None
    ) -> None:
        self.calls = calls
        self._error = error
        self.judge_calls = 0

    async def judge(self) -> Any:
        self.judge_calls += 1
        if self.calls is not None:
            self.calls.append("judge")
        if self._error is not None:
            raise self._error
        return None


class _FakeTransport:
    """Scripted ClusterTransport appending every call name to a shared
    log.

    ``push_results`` is popped per ``push()`` call; an empty list makes
    any push call an error, so a test that expects NO push proves it by
    the transport never being asked (the test_push precedent).
    """

    def __init__(
        self,
        calls: list[str] | None = None,
        changes: list[tuple[str, str]] | None = None,
        push_results: list[bool] | None = None,
    ) -> None:
        self.calls = calls if calls is not None else []
        self._changes = changes if changes is not None else []
        self._push_results = push_results if push_results is not None else []
        self.push_calls = 0

    async def open(self) -> None:
        self.calls.append("open")

    async def fetch_fast_forward(self) -> None:
        self.calls.append("fetch")

    async def changed_paths(self, since: str | None) -> list[tuple[str, str]]:
        self.calls.append("changed")
        return list(self._changes)

    async def push(self) -> bool:
        self.calls.append("push")
        self.push_calls += 1
        if not self._push_results:
            raise AssertionError("unexpected push call")
        return self._push_results.pop(0)


class _SharedRemote:
    """One in-memory remote: ``tree`` (rel path -> bytes) + ``head``."""

    def __init__(self) -> None:
        self.tree: dict[str, bytes] = {}
        self.head: str | None = None
        self.push_count = 0


class _SharedRemoteTransport:
    """ClusterTransport fake over one shared in-memory remote.

    ``open`` is a no-op (the checkout exists); ``fetch_fast_forward``
    copies the remote tree into the checkout working directory;
    ``changed_paths`` reports every remote file unless ``since``
    already names the remote head; ``push`` copies the checkout working
    tree (minus ``.git``) into the remote and always accepts.  The
    engine's own git plumbing still needs a real local repo in the
    checkout — exactly as in production, where the transport is the
    only git-facing piece and the checkout is a real clone.
    """

    def __init__(self, remote: _SharedRemote, checkout: Path) -> None:
        self._remote = remote
        self._checkout = checkout

    async def open(self) -> None:
        return None

    async def fetch_fast_forward(self) -> None:
        for rel, data in self._remote.tree.items():
            target = self._checkout / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

    async def changed_paths(self, since: str | None) -> list[tuple[str, str]]:
        if since is not None and since == self._remote.head:
            return []
        return [("A", rel) for rel in sorted(self._remote.tree)]

    async def push(self) -> bool:
        for path in sorted(self._checkout.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(self._checkout).as_posix()
            if rel.split("/", 1)[0] == ".git":
                continue
            self._remote.tree[rel] = path.read_bytes()
        self._remote.push_count += 1
        self._remote.head = f"fake-head-{self._remote.push_count}"
        return True


_HAS_GIT = shutil.which("git") is not None

_NEEDS_GIT = pytest.mark.skipif(
    not _HAS_GIT, reason="git executable not found; cycle tests need real git"
)


def _git_checkout(tmp_path: Path, name: str) -> Path:
    """An empty git repo (no commits — unborn branch) with a test
    identity (the test_pull precedent)."""
    checkout = tmp_path / name
    checkout.mkdir()
    subprocess.run(
        ["git", "init", "-q", "-b", "main", str(checkout)],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(checkout), "config", "user.email", "t@example.invalid"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(checkout), "config", "user.name", "t"],
        check=True,
        capture_output=True,
    )
    return checkout


def _cluster(projects: list[str], local: str = "local") -> ClusterConfig:
    return ClusterConfig(
        remote="shared", branch="main", projects=projects, local_project=local
    )


def _git_fixture(*args: str, cwd: Path | None = None) -> str:
    """Run a real git command synchronously for fixture setup (the
    test_git_cluster precedent — test-only code may drive git directly)."""
    result = subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def _init_bare_remote(tmp_path: Path) -> Path:
    """A bare remote whose HEAD names the cluster branch."""
    remote = tmp_path / "remote.git"
    _git_fixture("init", "--bare", "-b", "main", str(remote))
    return remote


def _clone_with_identity(tmp_path: Path, remote: Path, name: str) -> Path:
    """Clone *remote* into a working copy carrying a test git identity."""
    checkout = tmp_path / name
    _git_fixture("clone", "-q", str(remote), str(checkout))
    _git_fixture("-C", str(checkout), "config", "user.email", "t@example.invalid")
    _git_fixture("-C", str(checkout), "config", "user.name", "t")
    return checkout


def _commit_file(clone: Path, file_name: str, content: str) -> None:
    """Write, stage and commit one file in *clone*."""
    (clone / file_name).write_text(content, encoding="utf-8")
    _git_fixture("-C", str(clone), "add", file_name)
    _git_fixture("-C", str(clone), "commit", "-m", f"add {file_name}")


class _PushFailureTransport:
    """Wraps a real transport; ``push()`` raises while ``failing``.

    Stands in for the network-error case the review's wedge scenario
    needs — a push that fails before landing, leaving an unpushed local
    commit behind.
    """

    def __init__(self, inner: GitClusterTransport) -> None:
        self._inner = inner
        self.failing = False

    async def open(self) -> None:
        await self._inner.open()

    async def fetch_fast_forward(self) -> None:
        await self._inner.fetch_fast_forward()

    async def changed_paths(self, since: str | None) -> list[tuple[str, str]]:
        return await self._inner.changed_paths(since)

    async def push(self) -> bool:
        if self.failing:
            raise GitCommandError("git push failed (exit 128): the network is down")
        return await self._inner.push()


def _cycle(
    store: RelationalStore,
    outbox: SQLiteOutbox,
    transport: Any,
    checkout: Path,
    cluster: ClusterConfig,
    *,
    cluster_name: str = "pal",
    provider: FakeEmbedder | None = None,
    dry_run: bool = False,
    allow_holdbacks: bool = False,
    judge: Any = None,
) -> CycleReport:
    """Drive run_cycle with the test defaults."""
    return asyncio.run(
        run_cycle(
            store,
            outbox,
            transport,
            ClusterFiles(checkout),
            cluster,
            cluster_name=cluster_name,
            checkout=checkout,
            provider=provider if provider is not None else FakeEmbedder(dim=8),
            vector_index=_RecordingIndex(),
            source_paths=False,
            dry_run=dry_run,
            allow_holdbacks=allow_holdbacks,
            judge=judge,
            now=_NOW,
        )
    )


# ---------------------------------------------------------------------------
# The cycle — order, judge seam, report shape
# ---------------------------------------------------------------------------


@_NEEDS_GIT
def test_cycle_runs_pull_judge_push_in_order(tmp_path: Path) -> None:
    """One cycle: open, pull (fetch + changed paths), judge, push — in
    that order — and a count-only report composing the pull and push
    reports (the judge spy shares the transport's call log)."""
    calls: list[str] = []
    checkout = _git_checkout(tmp_path, "checkout")
    m1 = _memory("cycle one", "p1", topic_id="t-p1")
    store = _store_with([m1])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(m1.memory_id, "p1", "upsert"))
    transport = _FakeTransport(calls, push_results=[True])
    judge = _JudgeSpy(calls)

    report = _cycle(store, outbox, transport, checkout, _cluster(["p1"]), judge=judge)

    assert calls == ["open", "fetch", "changed", "judge", "push"]
    assert judge.judge_calls == 1
    assert report.dry_run is False
    assert report.judge_status == "ok"
    assert report.pull is not None
    assert report.pull.read == 0
    assert report.push is not None
    assert report.push.pushed is True
    assert report.push.committed is True
    assert report.push.written == 1
    assert report.push.acknowledged == 1
    assert report.push.state_saved is True
    assert asyncio.run(outbox.pending_count()) == 0


def test_judge_is_a_noop_while_stage_j_is_off(tmp_path: Path) -> None:
    """No judge configured (the default — Stage J off): the seam is a
    no-op, the report says ``off``, and an empty plan makes no push
    call at all."""
    calls: list[str] = []
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    transport = _FakeTransport(calls)  # empty push_results: any push errors
    report = _cycle(
        RelationalStore(":memory:"),
        SQLiteOutbox(tmp_path / "outbox.db"),
        transport,
        checkout,
        _cluster(["p1"]),
    )
    assert calls == ["open", "fetch", "changed"]
    assert report.judge_status == "off"
    assert report.pull is not None
    assert report.pull.read == 0
    assert report.push is not None
    assert report.push.noop is True


def test_judge_failure_does_not_fail_the_cycle(tmp_path: Path) -> None:
    """A judge that raises never fails the cycle (3.19's hook rule):
    the cycle completes and the judge is reported as failed."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    transport = _FakeTransport()
    judge = _JudgeSpy(error=RuntimeError("judge boom"))
    report = _cycle(
        RelationalStore(":memory:"),
        SQLiteOutbox(tmp_path / "outbox.db"),
        transport,
        checkout,
        _cluster(["p1"]),
        judge=judge,
    )
    assert judge.judge_calls == 1
    assert report.judge_status == "failed"
    assert report.push is not None
    assert report.push.noop is True


@_NEEDS_GIT
def test_cycle_override_pushes_a_guard_held_memory(tmp_path: Path) -> None:
    """run_cycle threads ``allow_holdbacks`` through to the push (the
    3.21 plumbing): with the override the guard-held memory is pushed
    and acknowledged like any other."""
    calls: list[str] = []
    checkout = _git_checkout(tmp_path, "checkout")
    secret = _memory("AKIAABCDEFGHIJKLMNOP cycle secret", "p1", topic_id="t-p1")
    store = _store_with([secret])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(secret.memory_id, "p1", "upsert"))
    transport = _FakeTransport(calls, push_results=[True])

    report = _cycle(
        store,
        outbox,
        transport,
        checkout,
        _cluster(["p1"]),
        allow_holdbacks=True,
    )

    assert report.push is not None
    assert report.push.pushed is True
    assert report.push.held_ids == ()
    assert report.push.written == 1
    assert asyncio.run(outbox.pending_count()) == 0


@_NEEDS_GIT
def test_cycle_push_plan_reads_strands_from_the_store(tmp_path: Path) -> None:
    """Segment 8: the cycle's push plan reads the store's strands —
    the spy store records the bulk read, and one strand file lands in
    the checkout for a strand whose two endpoints the plan covers
    (the row's memory plus the backfill)."""
    checkout = _git_checkout(tmp_path, "checkout")
    m1 = _memory("strand cycle one", "p1", topic_id="t-p1")
    m2 = _memory("strand cycle two", "p1", topic_id="t-p1")
    store = _StrandSpyStore()
    asyncio.run(store.upsert_topic("t-p1", "p1", "t-p1"))
    asyncio.run(store.append(m1))
    asyncio.run(store.append(m2))
    # The strand file id — the exchange derivation (sha256 of source,
    # target and link type), spelled out so the test checks the
    # derivation, not just echo it.
    strand_id = hashlib.sha256(
        f"{m1.memory_id}:{m2.memory_id}:near".encode()
    ).hexdigest()
    asyncio.run(
        store.add_strand(
            strand_id=strand_id,
            source_id=m1.memory_id,
            target_id=m2.memory_id,
            link_type="near",
            weight=0.75,
        )
    )
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(m1.memory_id, "p1", "upsert"))
    transport = _FakeTransport([], push_results=[True])

    report = _cycle(store, outbox, transport, checkout, _cluster(["p1"]))

    # The push plan read the store's strands through the cycle.
    assert store.strand_reads >= 1
    # Both endpoints are covered (the row's memory plus the
    # backfill), so the strand file is written next to them.
    assert (checkout / "strands" / f"{strand_id}.json").is_file()
    assert report.push is not None
    assert report.push.pushed is True
    assert report.push.written == 3  # two memory files + one strand file
    assert asyncio.run(outbox.pending_count()) == 0


def test_no_report_counts_tombstones() -> None:
    """Plan v3 §2: deletion is final and the reports count no
    tombstones (segment 8 dropped the counts entirely) — the guard:
    no field of the cycle, pull or push report names one."""
    for report_class in (CycleReport, PullReport, PushReport):
        names = [field.name for field in dataclasses.fields(report_class)]
        assert names, f"{report_class.__name__} has no fields"
        assert not any("tombstone" in name for name in names), (
            f"{report_class.__name__} counts tombstones again"
        )


# ---------------------------------------------------------------------------
# Dry-run — the plan, and nothing written
# ---------------------------------------------------------------------------


def test_dry_run_writes_nothing(tmp_path: Path) -> None:
    """``dry_run=True`` builds the push plan and stops: the pending row
    stays pending, no state file appears, no embed call happens, and
    the report carries plan counts with pull/push ``None``."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / ".git").mkdir()  # the checkout exists (a dry-run never clones)
    m1 = _memory("dry run one", "p1", topic_id="t-p1")
    store = _store_with([m1])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(m1.memory_id, "p1", "upsert"))
    calls: list[str] = []
    transport = _FakeTransport(calls)
    provider = FakeEmbedder(dim=8)

    report = _cycle(
        store,
        outbox,
        transport,
        checkout,
        _cluster(["p1"]),
        provider=provider,
        dry_run=True,
    )

    assert report.dry_run is True
    assert report.pull is None
    assert report.push is None
    assert report.judge_status == "off"
    assert report.planned_changes == 1
    assert report.planned_ack_rows == 1
    assert report.planned_stray_rows == 0
    # The remote refresh happened; no changed-paths read, no push.
    assert calls == ["open", "fetch"]
    # Nothing written: the row is still pending, no state file, no
    # embed, the store still holds exactly the one memory.
    assert asyncio.run(outbox.pending_count()) == 1
    assert not state_path(checkout).exists()
    assert provider._embed_calls == 0
    found = asyncio.run(store.find_memory(m1.memory_id))
    assert found is not None
    assert found.content == "dry run one"


def test_dry_run_honours_the_allow_holdbacks_override(tmp_path: Path) -> None:
    """The dry-run leg threads the override too (3.21 plumbing): the
    guard-held memory is not planned by default and counts once the
    override is set."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / ".git").mkdir()  # the checkout exists (a dry-run never clones)
    secret = _memory("AKIAABCDEFGHIJKLMNOP in a dry run", "p1", topic_id="t-p1")
    store = _store_with([secret])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(secret.memory_id, "p1", "upsert"))
    transport = _FakeTransport([])

    held = _cycle(store, outbox, transport, checkout, _cluster(["p1"]), dry_run=True)
    assert held.dry_run is True
    assert held.planned_changes == 0
    assert held.planned_ack_rows == 0

    pushed = _cycle(
        store,
        outbox,
        transport,
        checkout,
        _cluster(["p1"]),
        dry_run=True,
        allow_holdbacks=True,
    )
    assert pushed.planned_changes == 1
    assert pushed.planned_ack_rows == 1
    # The dry-run wrote nothing: the row is still pending.
    assert asyncio.run(outbox.pending_count()) == 1


def test_dry_run_with_an_absent_checkout_errors_instead_of_cloning(
    tmp_path: Path,
) -> None:
    """Review fix: ``--dry-run`` never clones — an absent checkout is a
    precondition error, and the transport is never opened (no clone,
    no write)."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()  # the CLI's convention pre-creates the directory
    m1 = _memory("dry run one", "p1", topic_id="t-p1")
    store = _store_with([m1])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(m1.memory_id, "p1", "upsert"))
    calls: list[str] = []
    transport = _FakeTransport(calls)

    with pytest.raises(ClusterError, match="existing checkout"):
        _cycle(store, outbox, transport, checkout, _cluster(["p1"]), dry_run=True)

    # Nothing was materialised and the transport never ran.
    assert not (checkout / ".git").exists()
    assert calls == []
    assert asyncio.run(outbox.pending_count()) == 1


def test_no_embed_call_on_a_pull_with_nothing_new(tmp_path: Path) -> None:
    """A cycle whose pull has nothing new makes ZERO provider calls —
    the engine composes ``run_pull``'s guard, it does not embed
    anything itself."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    provider = FakeEmbedder(dim=8)
    report = _cycle(
        RelationalStore(":memory:"),
        SQLiteOutbox(tmp_path / "outbox.db"),
        _FakeTransport(),
        checkout,
        _cluster(["p1"]),
        provider=provider,
    )
    assert provider._embed_calls == 0
    assert report.pull is not None
    assert report.pull.read == 0
    assert report.pull.embedded == 0
    assert report.push is not None
    assert report.push.noop is True


# ---------------------------------------------------------------------------
# Two stores sharing one remote (fake transport, real local repos)
# ---------------------------------------------------------------------------


@_NEEDS_GIT
def test_two_stores_sharing_one_remote_converge(tmp_path: Path) -> None:
    """Two stores sync through ONE fake remote: each pushes its own
    wing and pulls the other's memory, and both stores end holding both
    memories (each pulled copy landing in ``local_project``, §3.5)."""
    remote = _SharedRemote()
    checkout_a = _git_checkout(tmp_path, "checkout-a")
    checkout_b = _git_checkout(tmp_path, "checkout-b")
    cluster = _cluster(["wing-a", "wing-b"])

    m1 = _memory("memory one", "wing-a", topic_id="t-a")
    m2 = _memory("memory two", "wing-b", topic_id="t-b")
    store_a = _store_with([m1])
    store_b = _store_with([m2])
    outbox_a = SQLiteOutbox(tmp_path / "outbox-a.db")
    outbox_b = SQLiteOutbox(tmp_path / "outbox-b.db")
    asyncio.run(outbox_a.record(m1.memory_id, "wing-a", "upsert"))
    asyncio.run(outbox_b.record(m2.memory_id, "wing-b", "upsert"))

    # Cycle A: pulls nothing (empty remote), pushes wing-a.
    report_a1 = _cycle(
        store_a,
        outbox_a,
        _SharedRemoteTransport(remote, checkout_a),
        checkout_a,
        cluster,
    )
    assert report_a1.push is not None
    assert report_a1.push.pushed is True
    assert set(remote.tree) != set()

    # Cycle B: pulls m1 into local scope, pushes wing-b.
    report_b = _cycle(
        store_b,
        outbox_b,
        _SharedRemoteTransport(remote, checkout_b),
        checkout_b,
        cluster,
    )
    assert report_b.pull is not None
    assert report_b.pull.imported == 1
    assert report_b.push is not None
    assert report_b.push.pushed is True

    # Cycle A again: pulls m2; the push is a noop (m2 landed in
    # local_project — pulls never propagate onward).
    report_a2 = _cycle(
        store_a,
        outbox_a,
        _SharedRemoteTransport(remote, checkout_a),
        checkout_a,
        cluster,
    )
    assert report_a2.pull is not None
    assert report_a2.pull.imported == 1
    assert report_a2.push is not None
    assert report_a2.push.noop is True

    # Both stores hold both memories.
    for store in (store_a, store_b):
        for mem in (m1, m2):
            found = asyncio.run(store.find_memory(mem.memory_id))
            assert found is not None
            assert found.content == mem.content
    # Both outboxes drained; the remote holds both topic folders — plus
    # the bootstrap root files each first push committed (audit gap 3).
    assert asyncio.run(outbox_a.pending_count()) == 0
    assert asyncio.run(outbox_b.pending_count()) == 0
    assert {rel.split("/", 1)[0] for rel in remote.tree} == {
        "t-a",
        "t-b",
        "cluster.json",
        ".gitattributes",
    }


@_NEEDS_GIT
def test_diverged_checkout_recovers_instead_of_wedging(tmp_path: Path) -> None:
    """The wedge fix (review blocker): a push network error leaves the
    checkout holding an unpushed local commit; when the remote moves
    ahead in the meantime, the next cycle's fetch refuses the merge and
    raises ``DivergedError``.  The engine must recover — reset onto the
    remote tree and retry the pull — so the memory lands instead of the
    sync wedging permanently.

    Real git throughout: a bare remote, a seed clone advancing the
    remote, and one checkout cycling (the test_git_cluster precedent).
    """
    remote = _init_bare_remote(tmp_path)
    seed = _clone_with_identity(tmp_path, remote, "seed")
    _commit_file(seed, "b.md", "b\n")
    _git_fixture("-C", str(seed), "push", "-q", "origin", "HEAD:refs/heads/main")

    cluster_cfg = ClusterConfig(
        remote=str(remote), branch="main", projects=["p1"], local_project="local"
    )
    checkout = _clone_with_identity(tmp_path, remote, "checkout")
    transport = _PushFailureTransport(GitClusterTransport(cluster_cfg, checkout))
    store = _store_with([_memory("wedge content", "p1", topic_id="t-p1")])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")

    # Cycle 1: the push fails with a network error — the memory file was
    # committed locally but never landed; the error propagates.
    transport.failing = True
    with pytest.raises(GitCommandError):
        _cycle(store, outbox, transport, checkout, cluster_cfg)
    assert _git_fixture("-C", str(checkout), "rev-list", "--count", "HEAD") == "2"
    assert _git_fixture("-C", str(remote), "rev-list", "--count", "HEAD") == "1"

    # The remote moves ahead (another member pushed).
    _commit_file(seed, "b2.md", "b2\n")
    _git_fixture("-C", str(seed), "push", "-q", "origin", "HEAD:refs/heads/main")

    # Cycle 2: the fetch refuses the merge (diverged) — the engine takes
    # the remote tree and the replayed push lands.
    transport.failing = False
    report = _cycle(store, outbox, transport, checkout, cluster_cfg)
    assert report.push is not None
    assert report.push.pushed is True
    remote_files = _git_fixture(
        "-C", str(remote), "ls-tree", "-r", "--name-only", "main"
    ).splitlines()
    assert "b2.md" in remote_files
    assert any(rel.startswith("t-p1/") for rel in remote_files)

    # Cycle 3: converged — an empty plan makes no commit and no push.
    report3 = _cycle(store, outbox, transport, checkout, cluster_cfg)
    assert report3.push is not None
    assert report3.push.noop is True
    assert report3.push.pushed is False


# ---------------------------------------------------------------------------
# The trigger loop
# ---------------------------------------------------------------------------


class _Clock:
    """Injectable monotonic clock; the fake sleep advances it."""

    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _FakeSleep:
    """Injectable sleep: records durations, advances the clock, and
    raises the scripted interrupt on the ``raises_after``-th call."""

    def __init__(
        self,
        clock: _Clock,
        raises_after: int | None = None,
        exception: BaseException | None = None,
    ) -> None:
        self.durations: list[float] = []
        self._clock = clock
        self._raises_after = raises_after
        self._exception = exception if exception is not None else KeyboardInterrupt()

    async def __call__(self, seconds: float) -> None:
        self.durations.append(seconds)
        self._clock.advance(seconds)
        if self._raises_after is not None and len(self.durations) >= self._raises_after:
            raise self._exception


class _CountOutbox:
    """Outbox stand-in returning a settable global pending count."""

    def __init__(self, count: int = 0) -> None:
        self.count = count

    async def pending_count(self) -> int:
        return self.count


class _SequenceOutbox:
    """Outbox stand-in whose ``pending_count`` walks a scripted list
    (repeating the last value) — the arrival sequence of a real queue."""

    def __init__(self, counts: list[int]) -> None:
        self._counts = list(counts)
        self.calls = 0

    async def pending_count(self) -> int:
        self.calls += 1
        return self._counts[min(self.calls - 1, len(self._counts) - 1)]


class _RaisingOutbox:
    """Outbox stand-in whose ``pending_count`` always raises."""

    async def pending_count(self) -> int:
        raise RuntimeError("outbox boom")


class _Runner:
    """Recording ClusterRunner."""

    def __init__(self) -> None:
        self.calls = 0

    async def __call__(self) -> None:
        self.calls += 1


class _BoomRunner(_Runner):
    """ClusterRunner that always raises."""

    async def __call__(self) -> None:
        self.calls += 1
        raise RuntimeError("cluster boom")


class _FlakyRunner(_Runner):
    """ClusterRunner that fails its first call, succeeds after."""

    async def __call__(self) -> None:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("flaky boom")


def _run(
    runners: dict[str, Any],
    outbox: Any,
    *,
    threshold: int,
    interval: float,
    clock: _Clock,
    sleep: _FakeSleep,
    tick: float = 5.0,
    backoff_base: float = 10.0,
    max_backoff: float = 100.0,
) -> None:
    """Drive run_loop with the loop fakes."""
    asyncio.run(
        run_loop(
            runners,
            outbox,
            threshold=threshold,
            interval=interval,
            tick=tick,
            sleep=sleep,
            monotonic=clock,
            backoff_base=backoff_base,
            max_backoff=max_backoff,
        )
    )


def test_loop_runs_when_threshold_reached() -> None:
    """Pending count at/above the threshold runs the cycle — the loop
    does not wait for the interval."""
    clock = _Clock()
    sleep = _FakeSleep(clock, raises_after=1)
    runner = _Runner()
    _run(
        {"pal": runner},
        _CountOutbox(count=5),
        threshold=2,
        interval=1_000_000.0,
        clock=clock,
        sleep=sleep,
    )
    assert runner.calls == 1


def test_loop_threshold_does_not_thrash_on_a_count_that_never_drains() -> None:
    """The held-row thrash (review fix on push.py L518): a held memory's
    row stays pending forever, so the count sits above the threshold
    for the loop's whole life.  The threshold must fire once (the
    initial arrivals) and then stay quiet — a full cycle every tick
    would fetch, pull and plan forever, with a hold WARNING each time.
    Only new arrivals (or the interval) fire it again."""
    clock = _Clock()
    sleep = _FakeSleep(clock, raises_after=5)
    runner = _Runner()
    _run(
        {"pal": runner},
        _CountOutbox(count=5),  # never drains: the held row stands
        threshold=2,
        interval=1_000_000.0,
        clock=clock,
        sleep=sleep,
    )
    # Five wake-ups (four quiet ticks, then the interrupt): one round,
    # not five — every wait a plain tick, no backoff (the round was
    # clean, just idle).
    assert runner.calls == 1
    assert sleep.durations == [5.0, 5.0, 5.0, 5.0, 5.0]


def test_loop_fires_again_when_new_rows_arrive_above_the_threshold() -> None:
    """The quiet after the held-row fix is not silence: a new arrival
    above the threshold grows the count, and the threshold fires the
    next wake — the trigger counts arrivals, not the raw count."""
    clock = _Clock()
    sleep = _FakeSleep(clock, raises_after=4)
    runner = _Runner()
    _run(
        {"pal": runner},
        # Wake 1: 5 rows (5 > 0, above threshold) — fires.  Wakes 2-3:
        # still 5 — quiet.  Wake 4: 6 rows (6 > 5) — fires again.
        _SequenceOutbox([5, 5, 6]),
        threshold=2,
        interval=1_000_000.0,
        clock=clock,
        sleep=sleep,
    )
    assert runner.calls == 2
    assert sleep.durations == [5.0, 5.0, 5.0, 5.0]


def test_loop_runs_when_interval_elapses() -> None:
    """Below the threshold, the interval trigger alone runs the cycle
    — once per elapsed interval (tick 5s, interval 15s: the first run
    lands on the 4th wake-up)."""
    clock = _Clock()
    sleep = _FakeSleep(clock, raises_after=5)
    runner = _Runner()
    _run(
        {"pal": runner},
        _CountOutbox(count=0),
        threshold=200,
        interval=15.0,
        clock=clock,
        sleep=sleep,
    )
    assert runner.calls == 1
    # Every wait was a plain tick — no backoff on a clean loop.
    assert sleep.durations == [5.0, 5.0, 5.0, 5.0, 5.0]


def test_loop_stops_on_keyboard_interrupt() -> None:
    """A KeyboardInterrupt from the sleep ends the loop cleanly — the
    coroutine returns instead of propagating."""
    clock = _Clock()
    sleep = _FakeSleep(clock, raises_after=1)
    runner = _Runner()
    _run(
        {"pal": runner},
        _CountOutbox(count=0),
        threshold=200,
        interval=1_000_000.0,
        clock=clock,
        sleep=sleep,
    )
    assert runner.calls == 0


def test_loop_stops_on_cancellation() -> None:
    """Ctrl-C under asyncio.run cancels the loop's task: the
    CancelledError is caught and the loop returns cleanly."""
    clock = _Clock()
    sleep = _FakeSleep(clock, raises_after=1, exception=asyncio.CancelledError())
    _run(
        {"pal": _Runner()},
        _CountOutbox(count=0),
        threshold=200,
        interval=1_000_000.0,
        clock=clock,
        sleep=sleep,
    )


def test_loop_backs_off_after_an_error_and_resets() -> None:
    """A failed round backs off (base 10s); the next clean round waits
    the plain tick again and resets the failure counter."""
    clock = _Clock()
    sleep = _FakeSleep(clock, raises_after=2)
    runner = _FlakyRunner()
    _run(
        {"pal": runner},
        _CountOutbox(count=1),
        threshold=1,
        interval=1_000_000.0,
        clock=clock,
        sleep=sleep,
    )
    assert runner.calls == 2
    assert sleep.durations == [10.0, 5.0]


def test_loop_backoff_is_capped_and_grows() -> None:
    """Consecutive failed rounds grow the wait exponentially, capped at
    max_backoff."""
    clock = _Clock()
    sleep = _FakeSleep(clock, raises_after=4)
    _run(
        {"pal": _BoomRunner()},
        _CountOutbox(count=1),
        threshold=1,
        interval=1_000_000.0,
        clock=clock,
        sleep=sleep,
        backoff_base=10.0,
        max_backoff=25.0,
    )
    assert sleep.durations == [10.0, 20.0, 25.0, 25.0]


def test_loop_isolates_cluster_errors() -> None:
    """One cluster raising does not stop the others' run in the same
    round — the good runner is still called."""
    clock = _Clock()
    sleep = _FakeSleep(clock, raises_after=1)
    bad = _BoomRunner()
    good = _Runner()
    _run(
        {"bad": bad, "good": good},
        _CountOutbox(count=1),
        threshold=1,
        interval=1_000_000.0,
        clock=clock,
        sleep=sleep,
    )
    assert bad.calls == 1
    assert good.calls == 1
    assert sleep.durations == [10.0]


def test_loop_survives_a_failing_outbox() -> None:
    """The tick itself failing (the outbox) backs off like a cluster
    error instead of killing the loop."""
    clock = _Clock()
    sleep = _FakeSleep(clock, raises_after=1)
    _run(
        {"pal": _Runner()},
        _RaisingOutbox(),
        threshold=1,
        interval=1_000_000.0,
        clock=clock,
        sleep=sleep,
    )
    assert sleep.durations == [10.0]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("15m", 900.0),
        ("30s", 30.0),
        ("2h", 7200.0),
        ("900", 900.0),
        ("1.5m", 90.0),
        ("15M", 900.0),
        (" 45s ", 45.0),
    ],
)
def test_parse_interval_accepts_the_cli_form(text: str, expected: float) -> None:
    assert parse_interval(text) == expected


@pytest.mark.parametrize("text", ["", "abc", "-5", "m", "15x", "1 2"])
def test_parse_interval_rejects_garbage(text: str) -> None:
    with pytest.raises(ValueError):
        parse_interval(text)
