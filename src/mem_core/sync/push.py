"""Push plan — building the plan the push cycle carries out (segment 3.8).

The push step of one sync cycle (plan §3.4:3) builds its plan from two
sources and nothing else:

* the **pending outbox rows** for the push set, resolved against the
  store — an ``upsert`` row whose memory exists becomes a file change;
  everything else (an ``upsert`` whose memory is gone, a ``delete``
  row, whatever the memory's state) is a **stray** and is dropped:
  acknowledged without any palace write, leaving no file behind.
  Tombstone application is the later Delete stage (3.16), not this
  segment, so a ``delete`` row never touches the palace here
  (coordinator ruling on scout Gotcha 10).
* the **backfill** — any memory of a push-set project that is missing
  from the palace (which is all of them on a first sync, and all of
  them for a project added to a palace afterwards).

The push set is ``palace.projects`` minus ``palace.local_project``
(§3.5:291 — local_project is excluded, pulls never propagate onward);
a project outside it is never exported.  A memory already present in
the palace is updated **where it lies**: the plan reuses the path the
palace scan indexed it at and never writes a second copy (§3.2:158).
A memory's file path for a new file comes from
:func:`~mem_core.sync.layout.memory_path`; the record comes from
:func:`~mem_core.exchange.build_memory_record` (never the bulk
``exchange.export``, which is a different format), and **no record
ever carries an embedding** — the palace stores no vectors (§3.3).
Provenance follows ``sync.source_paths``: ``False`` minimises
``provenance.source_uri`` to its basename (home-directory paths of
other people do not belong in a shared repo), ``True`` shares it
verbatim.

Scope of this module: the whole push side of one sync cycle — building
the plan (:func:`build_plan` / :func:`build_push_plan`) and running it
(:func:`run_push`): apply, stage and commit when the worktree differs
from HEAD, push through the transport, the bounded replay on rejection
(§3.4:4), the acknowledge-after-success, and the sync-state write.  The
pull side and the trigger loop are later segments.

Cycle decisions, recorded for the review:

* **Commit message** — the fixed count-only form in
  :data:`_COMMIT_MESSAGE` (coordinator ruling on scout Gotcha 9):
  never memory content, never even a memory id.
* **Commit condition** — the worktree, not the plan's shape: a
  non-empty ``git status --porcelain`` means something to commit (the
  apply's writes and removals, plus any untracked leftover a crashed
  run left behind); a clean tree makes no commit (§3.4: "a sync that
  changes nothing makes no commit and no push").  Staging is scoped to
  the plan's wing roots — ``git add -A -- <roots>`` — so a foreign
  untracked file in the checkout is never swept into the palace commit;
  a scoped re-check then skips the commit when the palace namespace
  itself is unchanged (the tree is dirty only from foreign files).
* **Replay** — on a rejection the engine fetches and resets onto the
  remote tree with **its own** git plumbing, then re-applies the *same*
  plan object: every local write is an idempotent upsert the pure plan
  re-derives from the store, so no three-way merge is needed (§3.4:4).
  ``transport.fetch_fast_forward`` is deliberately not used there — it
  refuses a diverged checkout, and divergence is exactly what a
  rejected push leaves behind.  Bounded to
  :data:`MAX_REPLAY_RETRIES`, then stop and report.
* **Acknowledge** — only after ``push()`` returns True; stray rows are
  acknowledged at once (they write nothing and need no push).
* **State** — written only after a successful push: ``last_run`` is
  stamped here, the one clock read in the sync package.
* **Observer** — not wired into the commit: commits carry the
  checkout's own git identity.  The observer handle belongs to the
  occurrence-shard export (a later stage), out of this segment's scope.
* **Known window** — an empty plan never pushes, so a backfill commit
  orphaned by a crash between commit and push with zero pending rows
  is flushed only by the next run that has changes.  Accepted per §3.4;
  flagged for the 3.10 loop review.

Occurrence shards are out of this segment's scope (coordinator ruling
on scout Gotcha 7) — ``OccurrenceShardChange`` is left unused here.

The engine's own git calls run through ``asyncio.create_subprocess_exec``
with an argument list — never a shell (invariant 6) — and share the
transport's typed error family.  Logging carries ids, paths and counts
only, never memory content (AGENT.md security rules).
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from mem_core.config import PalaceConfig
from mem_core.exchange import build_memory_record
from mem_core.ports import Outbox, PalaceTransport
from mem_core.sync import layout
from mem_core.sync.git_palace import (
    GitCommandError,
    GitMissingError,
    GitTimeoutError,
    _stderr_tail,
)
from mem_core.sync.palace import MemoryFileChange, PalaceAction, PalaceFiles
from mem_core.sync.state import SyncState, load, save
from mem_core.types import Memory, OutboxRow

_LOG = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# The store side of the plan builder
# ---------------------------------------------------------------------------


class PushStore(Protocol):
    """Narrow structural protocol for stores the push plan reads.

    Follows the ``ExchangeStore`` precedent (exchange.py): the
    protocol is intentionally narrow — only the method the push plan
    needs is declared — and ``RelationalStore`` satisfies it
    structurally.

    Required methods:
        list_memories: Return all memories.
    """

    async def list_memories(self) -> list[Memory]:
        """Return all memories in the store.

        Returns:
            List of :class:`~mem_core.types.Memory` records.
        """
        ...


# ---------------------------------------------------------------------------
# The plan value object
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PushPlan:
    """What one push run intends to do — a plain value object.

    The push cycle consumes this: it applies :attr:`changes` to the
    checkout, commits and pushes, and on a successful push acknowledges
    :attr:`ack_ids` and records :attr:`fully_exported_projects` in the
    sync state.  Ids and counts only — never memory content.

    Attributes:
        changes: The memory-file changes to apply, in plan order: the
            outbox rows first (in their ``enqueued_at`` order), then
            the backfill changes sorted by memory id.  At most one
            change per memory id.  Only ``MemoryFileChange`` —
            occurrence shards are out of this segment's scope.
        ack_ids: Outbox row ids this plan carries real work for, to
            acknowledge **after** a successful push (at-least-once: a
            crash before the acknowledge repeats the same plan as
            no-ops).
        stray_ids: Outbox row ids dropped without any palace write —
            safe to acknowledge at once, with or without a push.
        fully_exported_projects: The push-set projects for which the
            palace holds (once this plan is applied) every memory of
            the project — the projects already exported in full, to
            record in the sync state after a successful push.
    """

    changes: tuple[MemoryFileChange, ...] = ()
    ack_ids: tuple[str, ...] = ()
    stray_ids: tuple[str, ...] = ()
    fully_exported_projects: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# The push set and the record helpers
# ---------------------------------------------------------------------------


def _push_set(palace: PalaceConfig) -> list[str]:
    """The projects a palace pushes: ``projects`` minus ``local_project``.

    ``local_project`` is excluded (§3.5:291 — one local scope on pull,
    pulls never propagate onward).  Duplicates are dropped, config
    order preserved, so the plan and the outbox query stay
    deterministic.
    """
    seen: set[str] = set()
    result: list[str] = []
    for project in palace.projects:
        if project == palace.local_project or project in seen:
            continue
        seen.add(project)
        result.append(project)
    return result


_FRAGMENT_SEPARATORS = ("?", "#")
"""URI delimiters whose own segment and everything after it is dropped
before the basename is taken."""


def _basename(source_uri: str) -> str | None:
    """Minimise a ``source_uri`` to its basename (or ``None``).

    Query and fragment are dropped first, then the last segment after
    either path separator is taken — ``file:///home/alice/notes.md``
    becomes ``notes.md``, ``C:\\Users\\alice\\notes.md`` becomes
    ``notes.md``.  A URI whose basename is empty (a bare directory
    path, say) yields ``None``, and the codec omits the field.

    Args:
        source_uri: The stored provenance URI.

    Returns:
        The basename, or ``None`` when there is none.
    """
    text = source_uri
    for sep in _FRAGMENT_SEPARATORS:
        text = text.split(sep, 1)[0]
    name = re.split(r"[\\/]", text)[-1]
    return name or None


def _minimise_source(record: dict[str, Any]) -> dict[str, Any]:
    """Return *record* with ``provenance.source_uri`` reduced to a basename.

    The record is copied, never mutated in place; a record without a
    usable ``source_uri`` comes back unchanged.
    """
    provenance = record.get("provenance")
    if not isinstance(provenance, dict):
        return record
    uri = provenance.get("source_uri")
    if not isinstance(uri, str) or not uri:
        return record
    base = _basename(uri)
    if base == uri:
        return record
    record = dict(record)
    record["provenance"] = {**provenance, "source_uri": base}
    return record


def _change_for(
    mem: Memory, palace_index: Mapping[str, str], *, source_paths: bool
) -> MemoryFileChange:
    """Build the one file change for one memory.

    A memory the palace already holds is updated **where it lies**: the
    indexed path is reused with a ``REPLACE`` action, so a second copy
    is never written (§3.2:158).  A missing memory gets a ``WRITE`` at
    the path :func:`~mem_core.sync.layout.memory_path` computes.  The
    record comes from :func:`~mem_core.exchange.build_memory_record`
    with vectors off — the palace stores no vectors, and the codec
    refuses a record that carries one (double guard).
    """
    existing = palace_index.get(mem.memory_id)
    if existing is not None:
        action = PalaceAction.REPLACE
        path = existing
    else:
        action = PalaceAction.WRITE
        path = layout.memory_path(
            project=mem.project,
            category=mem.category,
            subcategory=mem.subcategory,
            topic=mem.topic_id,
            text=mem.content,
            memory_id=mem.memory_id,
        )
    record = build_memory_record(mem)  # with_vectors defaults to False
    if not source_paths:
        record = _minimise_source(record)
    return MemoryFileChange(
        action=action,
        path=path,
        record=record,
        category=mem.category,
        subcategory=mem.subcategory,
    )


# ---------------------------------------------------------------------------
# The pure plan builder
# ---------------------------------------------------------------------------


def build_plan(
    rows: Sequence[OutboxRow],
    memories: Sequence[Memory],
    palace_index: Mapping[str, str],
    *,
    push_projects: Sequence[str],
    source_paths: bool,
) -> PushPlan:
    """Build the push plan from fetched inputs — pure, no I/O.

    Args:
        rows: The pending outbox rows for the push set, in the
            ``enqueued_at`` order :meth:`~mem_core.ports.Outbox.pending`
            returns them.
        memories: Every memory of the store (filtered here by project).
        palace_index: The id → path index of the current checkout
            (:attr:`~mem_core.sync.palace.PalaceIndex.by_id`).
        push_projects: The push set — ``palace.projects`` minus
            ``local_project``, in config order.
        source_paths: Share ``provenance.source_uri`` verbatim
            (``True``) or minimised to its basename (``False``).

    Returns:
        The :class:`PushPlan`.  A row becomes a file change only when
        it is an ``upsert`` whose memory exists **and** whose memory's
        project is in the push set; every other row is a stray, dropped
        without a palace write (coordinator ruling on scout Gotcha 10 —
        the delete-row tombstones are stage 3.16, never written here).
        The backfill then adds one change per memory of a push-set
        project the palace does not hold, deduplicated against the row
        changes, so a memory id appears in at most one change.  A
        duplicate row for one memory (which the coalescing outbox never
        produces) is resolved by its first occurrence.  Note a memory
        referenced by a stray ``delete`` row still gets its backfill
        change when it is missing from the palace: the store is the
        source of truth and the memory is in it — the row itself is
        dropped, and honouring its removal intent is the tombstone
        stage's job (3.16), not this builder's.
    """
    push_set = set(push_projects)
    mem_by_id = {mem.memory_id: mem for mem in memories}

    changes: list[MemoryFileChange] = []
    planned: set[str] = set()
    ack_ids: list[str] = []
    stray_ids: list[str] = []
    resolved_rows: set[str] = set()

    for row in rows:
        if row.memory_id in resolved_rows:
            # The outbox coalesces by memory id, so duplicates never
            # occur in practice; if one ever did, the first occurrence
            # resolves the row and the rest are ignored.
            continue
        resolved_rows.add(row.memory_id)
        mem = mem_by_id.get(row.memory_id)
        if row.op == "upsert" and mem is not None and mem.project in push_set:
            changes.append(_change_for(mem, palace_index, source_paths=source_paths))
            planned.add(mem.memory_id)
            ack_ids.append(row.memory_id)
        else:
            # Stray: dropped, acknowledged without any palace write.
            # Covers upsert+absent, delete+present and delete+absent;
            # a memory whose project left the push set is never
            # exported either, so its row is dropped rather than left
            # to spin forever.
            stray_ids.append(row.memory_id)
            _LOG.debug(
                "stray outbox row dropped: memory %s op %s", row.memory_id, row.op
            )

    for mem in sorted(memories, key=lambda m: m.memory_id):
        if mem.project not in push_set:
            continue
        if mem.memory_id in palace_index or mem.memory_id in planned:
            continue
        changes.append(_change_for(mem, palace_index, source_paths=source_paths))
        planned.add(mem.memory_id)

    ids_by_project: dict[str, list[str]] = {}
    for mem in memories:
        ids_by_project.setdefault(mem.project, []).append(mem.memory_id)
    covered = set(palace_index) | planned
    fully_exported = tuple(
        sorted(
            project
            for project in push_projects
            if all(mid in covered for mid in ids_by_project.get(project, ()))
        )
    )

    return PushPlan(
        changes=tuple(changes),
        ack_ids=tuple(ack_ids),
        stray_ids=tuple(stray_ids),
        fully_exported_projects=fully_exported,
    )


# ---------------------------------------------------------------------------
# The async builder — fetch the inputs, then build
# ---------------------------------------------------------------------------


async def build_push_plan(
    store: PushStore,
    outbox: Outbox,
    files: PalaceFiles,
    palace: PalaceConfig,
    *,
    source_paths: bool,
) -> PushPlan:
    """Fetch the plan inputs and build the push plan (plan §3.4:3).

    Reads the pending rows for the push set from the outbox, every
    memory from the store, and the palace index from the checkout (the
    sync-class :class:`~mem_core.sync.palace.PalaceFiles` call runs via
    :func:`asyncio.to_thread`, palace.py:320), then delegates to
    :func:`build_plan`.  Read-only: nothing is applied, committed,
    pushed or acknowledged here — that is the cycle's job.

    Args:
        store: The local memory store.
        outbox: The sync outbox.
        files: The palace checkout's file layer.
        palace: The palace configuration (projects and scopes).
        source_paths: Share provenance URIs verbatim or minimised.

    Returns:
        The :class:`PushPlan` for one push run.
    """
    push_projects = _push_set(palace)
    rows = await outbox.pending(push_projects)
    memories = await store.list_memories()
    index = await asyncio.to_thread(files.scan)
    plan = build_plan(
        rows,
        memories,
        index.by_id,
        push_projects=push_projects,
        source_paths=source_paths,
    )
    _LOG.debug(
        "push plan built: %d changes, %d rows to ack, %d strays",
        len(plan.changes),
        len(plan.ack_ids),
        len(plan.stray_ids),
    )
    return plan


# ---------------------------------------------------------------------------
# The push cycle — apply, commit, push, acknowledge, state
# ---------------------------------------------------------------------------

MAX_REPLAY_RETRIES = 2
"""Bounded replay budget for a rejected push (plan §3.4:4 "bounded
retries"; coordinator ruling — mirrors the review-round bound)."""

_COMMIT_MESSAGE = "palace: push {count} memories"
"""The fixed commit-message form (coordinator ruling on scout Gotcha 9).

A count only — never memory content, never even a memory id: the
message must not leak what the palace gained.  Worker-picked; fixed
for good.
"""

_GIT_TIMEOUT = 120.0
"""Per-command timeout in seconds for the engine's own git calls;
mirrors ``git_palace``'s default."""


@dataclass(frozen=True, slots=True)
class PushReport:
    """What one push run did — counts and ids only, never content.

    Attributes:
        noop: The plan was empty — no changes, no strays.  Nothing was
            applied, committed, pushed or acknowledged (§3.4: a sync
            that changes nothing makes no commit and no push).
        written: Files whose bytes were (re)placed by the last apply.
        skipped: Changes that were no-ops — the file already held the
            planned bytes (an idempotent replay), or a remove found
            nothing to delete.
        removed: Files deleted by the last apply.
        committed: A commit was created by this run.
        head: The commit id the push landed on (``git rev-parse HEAD``
            after a successful push), or ``None`` when nothing was
            pushed.
        pushed: ``transport.push()`` returned True.
        retries: Replay attempts made after a rejection (0 when the
            first push succeeded or nothing was pushed).
        acknowledged: Outbox rows dropped — strays at once, ``ack_ids``
            after a successful push.
        state_saved: The sync state file was written (only after a
            successful push).
    """

    noop: bool = False
    written: int = 0
    skipped: int = 0
    removed: int = 0
    committed: bool = False
    head: str | None = None
    pushed: bool = False
    retries: int = 0
    acknowledged: int = 0
    state_saved: bool = False


def _utc_now() -> str:
    """The current UTC time as ISO-8601 — the sync package's only clock."""
    return datetime.now(UTC).isoformat()


class _CheckoutGit:
    """The push engine's own git plumbing against one checkout.

    The transport owns the remote side (clone, ff-fetch, push); staging,
    committing, the worktree status check and the HEAD read are the
    engine's job (§3.6 module docstring).  Every call runs through
    ``asyncio.create_subprocess_exec`` with an argument list — never a
    shell (invariant 6) — and reuses the transport's typed error
    family, including its stderr-tail-only messages.  ``git`` is
    injectable so tests can point it at a fake executable.
    """

    def __init__(
        self, checkout: Path, *, git: str = "git", timeout: float = _GIT_TIMEOUT
    ) -> None:
        self._argv_prefix = ["-C", str(checkout)]
        self._git = git
        self._timeout = timeout

    async def raw(self, name: str, args: Sequence[str]) -> tuple[int, str, str]:
        """Run git with *args*; return ``(returncode, stdout, stderr)``.

        A missing git executable raises :class:`GitMissingError`; a
        command that runs past the timeout is killed and raises
        :class:`GitTimeoutError`.
        """
        try:
            proc = await asyncio.create_subprocess_exec(
                self._git,
                *self._argv_prefix,
                *args,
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

    async def run(self, name: str, args: Sequence[str]) -> str:
        """Run git with *args*, raising a typed error on any failure.

        Returns stdout (decoded, replacement characters for invalid
        bytes); a non-zero exit raises :class:`GitCommandError` carrying
        the stderr tail only.
        """
        returncode, stdout, stderr = await self.raw(name, args)
        if returncode != 0:
            raise GitCommandError(
                f"git {name} failed (exit {returncode}): {_stderr_tail(stderr)}"
            )
        return stdout


async def _commit_if_dirty(git: _CheckoutGit, roots: Sequence[str], count: int) -> bool:
    """Stage the palace namespace and commit when it differs from HEAD.

    The commit condition is the worktree state, not the plan's shape: a
    non-empty ``git status --porcelain`` means the palace may have
    something to commit — the apply's writes and removals, plus any
    untracked leftover a crashed run left behind.  Staging is scoped to
    *roots* (the plan's wing roots), so a foreign untracked file in the
    checkout is never swept into the palace commit:
    ``git add -A -- <roots>`` stages every change under those
    directories only, and the scoped re-check skips the commit when the
    namespace itself is unchanged — the tree is dirty only from foreign
    files.  The message is the fixed count-only form — never content.

    Returns:
        True when a commit was created, False otherwise.
    """
    status = await git.run("status", ["status", "--porcelain"])
    if not status.strip():
        return False
    if not roots:
        # No palace namespace in the plan — whatever is dirty is foreign.
        return False
    await git.run("add", ["add", "-A", "--", *roots])
    scoped = await git.run("status", ["status", "--porcelain", "--", *roots])
    if not scoped.strip():
        return False
    await git.run("commit", ["commit", "-m", _COMMIT_MESSAGE.format(count=count)])
    return True


async def _take_remote_tree(git: _CheckoutGit, branch: str) -> None:
    """Fetch the palace branch and reset the checkout onto it (§3.4:4).

    The replay's fetch is the engine's own — not
    :meth:`~mem_core.sync.git_palace.GitPalaceTransport.fetch_fast_forward`
    — because that refuses a diverged checkout, and a diverged checkout
    is exactly what a rejected push leaves behind.  ``fetch`` records
    the remote tip in ``FETCH_HEAD``; ``reset --hard`` takes it,
    discarding the local divergence — safe because every local write is
    an idempotent upsert the pure plan re-derives from the store, so
    nothing beyond the plan's own files can be lost.
    """
    await git.run("fetch", ["fetch", "--no-tags", "origin", f"refs/heads/{branch}"])
    await git.run("reset", ["reset", "--hard", "FETCH_HEAD"])


async def run_push(
    store: PushStore,
    outbox: Outbox,
    files: PalaceFiles,
    transport: PalaceTransport,
    palace: PalaceConfig,
    *,
    checkout: Path,
    source_paths: bool,
    now: str | None = None,
    git: str = "git",
    timeout: float = _GIT_TIMEOUT,
) -> PushReport:
    """Run one push cycle (plan §3.4:3-4) and return its report.

    The cycle: build the plan (:func:`build_push_plan`), apply it to
    the checkout (:class:`~mem_core.sync.palace.PalaceFiles` is a sync
    class — every call goes through :func:`asyncio.to_thread`), stage
    and commit when the worktree differs from HEAD, push through the
    transport, and on a rejection replay the *same* plan object on the
    remote tree with bounded retries (:data:`MAX_REPLAY_RETRIES`, then
    stop and report).  Only after ``push()`` returns True:
    acknowledge the rows, read HEAD via ``git rev-parse``, and write
    the sync state — ``last_synced_commit`` the pushed HEAD,
    ``exported_projects`` unioned with the plan's completed full
    exports, ``last_run`` stamped here (the sync package's only clock
    read; :func:`now` injects a fixed one for tests).

    Stray rows are acknowledged at once — they write nothing to the
    palace and need no push.  An empty plan (no changes, no strays)
    makes no commit, no push and no state write (§3.4).  The caller
    must have opened the checkout (:meth:`PalaceTransport.open`) — the
    cycle assumes ``.git`` is present and never clones itself.

    Args:
        store: The local memory store.
        outbox: The sync outbox.
        files: The palace checkout's file layer.
        transport: The palace git transport (the push).
        palace: The palace configuration (branch, projects, scopes).
        checkout: The palace checkout directory; the sync state file
            lives beside it (``<checkout>.sync.json``).
        source_paths: Share provenance URIs verbatim or minimised.
        now: ISO-8601 timestamp for ``last_run``; defaults to the
            current UTC time.
        git: Git executable for the engine's own calls — ``"git"`` by
            default; tests may point it at a fake executable.
        timeout: Per-command timeout, in seconds.

    Returns:
        The :class:`PushReport` — counts and ids only.
    """
    plan = await build_push_plan(
        store, outbox, files, palace, source_paths=source_paths
    )
    if not plan.changes and not plan.stray_ids:
        _LOG.debug("push: empty plan — no commit, no push")
        return PushReport(noop=True)

    engine_git = _CheckoutGit(checkout, git=git, timeout=timeout)
    acknowledged = 0
    if plan.stray_ids:
        await outbox.acknowledge(list(plan.stray_ids))
        acknowledged += len(plan.stray_ids)
        _LOG.debug("push: dropped %d stray rows", len(plan.stray_ids))
    if not plan.changes:
        # Strays only: nothing to write, commit or push.
        return PushReport(acknowledged=acknowledged)

    applied = await asyncio.to_thread(files.apply_plan, plan.changes)
    # Stage only the palace namespace — the wings the plan writes.
    roots = sorted({change.path.split("/", 1)[0] for change in plan.changes})
    committed = await _commit_if_dirty(engine_git, roots, len(plan.changes))

    retries = 0
    pushed = await transport.push()
    while not pushed and retries < MAX_REPLAY_RETRIES:
        retries += 1
        _LOG.debug("push: rejected — replay %d of %d", retries, MAX_REPLAY_RETRIES)
        await _take_remote_tree(engine_git, palace.branch)
        applied = await asyncio.to_thread(files.apply_plan, plan.changes)
        committed = (
            await _commit_if_dirty(engine_git, roots, len(plan.changes)) or committed
        )
        pushed = await transport.push()

    if not pushed:
        _LOG.warning(
            "push: still rejected after %d replays — stopping; rows stay pending",
            retries,
        )
        return PushReport(
            written=len(applied.written),
            skipped=len(applied.skipped),
            removed=len(applied.removed),
            committed=committed,
            pushed=False,
            retries=retries,
            acknowledged=acknowledged,
        )

    head = (await engine_git.run("rev-parse", ["rev-parse", "HEAD"])).strip()
    await outbox.acknowledge(list(plan.ack_ids))
    acknowledged += len(plan.ack_ids)

    stamp = now if now is not None else _utc_now()
    previous = load(checkout)
    save(
        checkout,
        SyncState(
            last_synced_commit=head,
            last_run=stamp,
            exported_projects=tuple(
                sorted(
                    set(previous.exported_projects) | set(plan.fully_exported_projects)
                )
            ),
        ),
    )
    _LOG.debug("push: landed %s — %d rows acknowledged", head, acknowledged)
    return PushReport(
        written=len(applied.written),
        skipped=len(applied.skipped),
        removed=len(applied.removed),
        committed=committed,
        head=head,
        pushed=True,
        retries=retries,
        acknowledged=acknowledged,
        state_saved=True,
    )
