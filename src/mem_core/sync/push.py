"""Push plan — building the plan the push cycle carries out (segment 3.8).

The push step of one sync cycle (plan §3.4:3) builds its plan from two
sources and nothing else:

* the **pending outbox rows** for the push set, resolved against the
  store — an ``upsert`` row whose memory exists becomes a file change
  and plans the id's tombstone removal alongside it (a missing
  tombstone is a no-op, but one left standing at HEAD would make a
  fresh member's first-pull tombstone pass exclude the re-saved file);
  a ``delete`` row (segment 3.16) becomes a **tombstone**: the indexed
  memory file is removed when the cluster holds one — regardless of
  whether the store still knows the memory, because a real forget
  leaves the store without it — and ``tombstones/<memory_id>.json``
  is written: the id and the delete time (the row's ``updated_at``),
  never content.  A delete row whose memory was stored again after the
  delete event (``created_at`` newer than the row's ``updated_at``) is
  a fresh occurrence: it takes the upsert path and clears the
  tombstone residue instead.  Everything else (an ``upsert`` whose
  memory is gone, a row whose project left the push set) is a
  **stray** and is dropped: acknowledged without any cluster write,
  leaving no file behind.
* the **backfill** — any memory of a push-set project that is missing
  from the cluster (which is all of them on a first sync, and all of
  them for a project added to a cluster afterwards).

The push set is ``cluster.projects`` minus ``cluster.local_project``
(§3.5:291 — local_project is excluded, pulls never propagate onward);
a project outside it is never exported.  A memory already present in
the cluster is updated **where it lies**: the plan reuses the path the
cluster scan indexed it at and never writes a second copy (§3.2:158).
A memory's file path for a new file comes from
:func:`~mem_core.sync.layout.memory_path`; the record comes from
:func:`~mem_core.exchange.build_memory_record` (never the bulk
``exchange.export``, which is a different format), and **no record
ever carries an embedding** — the cluster stores no vectors (§3.3).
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
  never memory content, never even a memory id.  The count includes
  the tombstone entries — one per :class:`TombstoneWrite` — on top of
  the memory-file changes.
* **Commit condition** — the worktree, not the plan's shape: a
  non-empty ``git status --porcelain`` means something to commit (the
  apply's writes and removals, plus any untracked leftover a crashed
  run left behind); a clean tree makes no commit (§3.4: "a sync that
  changes nothing makes no commit and no push").  Staging is scoped to
  the plan's wing roots — ``git add -A -- <roots>`` — so a foreign
  untracked file in the checkout is never swept into the cluster commit;
  a scoped re-check then skips the commit when the cluster namespace
  itself is unchanged (the tree is dirty only from foreign files).
* **Replay** — on a rejection the engine fetches and resets onto the
  remote tree with **its own** git plumbing, then rebuilds the plan
  against the post-reset tree and re-applies it: every local write is
  an idempotent upsert the pure plan re-derives from the store, so no
  three-way merge is needed (§3.4:4).  A stale plan — built against the
  pre-fetch index — would duplicate a file the remote relocated, so
  the rebuild is part of the replay, not an optimisation.
  ``reset --hard`` wipes the tombstone files the first apply committed
  (they are not on the remote tip), so the replay re-applies the
  tombstone writes from the rebuilt plan too — the plan carries the
  encoded bytes, so the re-write is byte-identical.
  ``transport.fetch_fast_forward`` is deliberately not used there — it
  refuses a diverged checkout, and divergence is exactly what a
  rejected push leaves behind.  Bounded to
  :data:`MAX_REPLAY_RETRIES`, then stop and report.
* **Tombstones** — ``tombstones/<memory_id>.json``, encoded with
  :func:`~mem_core.sync.codec.encode_tombstone` (id + time, never
  content; ``deleted_at`` is the delete row's ``updated_at`` — a
deterministic value, so a replay re-writes identical bytes and the
  engine never reads a clock for them).  The file layer's plan jail
  accepts only memory-file and occurrence paths, so the engine writes
  and unlinks tombstone files itself with the same atomic convention
  (the ``.cluster-tmp-`` prefix — the next apply's sweep catches crash
  leftovers).  ``scan`` indexes only ``*.md``, so tombstones stay
  invisible to :class:`~mem_core.sync.cluster.ClusterIndex`; the pull
  side (3.16) is what applies them.  A memory never synced still
  tombstones — the delete intent propagates harmlessly.
* **Dry-run** — the engine's dry-run counts are approximate for
  deletes this segment: a delete row's tombstone work is not a
  memory-file change, so the dry-run change count under-reports what a
  delete run writes (engine.py is out of this segment's scope).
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
import contextlib
import json
import logging
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from mem_core.config import ClusterConfig
from mem_core.exchange import build_memory_record
from mem_core.ports import ClusterTransport, Outbox
from mem_core.sync import codec, guard, layout
from mem_core.sync.cluster import (
    GITATTRIBUTES_NAME,
    MANIFEST_NAME,
    ClusterAction,
    ClusterFiles,
    MemoryFileChange,
)
from mem_core.sync.errors import ClusterFormatError
from mem_core.sync.git_cluster import (
    GitCommandError,
    GitMissingError,
    GitTimeoutError,
    _stderr_tail,
)
from mem_core.sync.judge.verdicts import JUDGMENTS_ROOT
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
        forget: Permanently delete one memory and record its delete row.
    """

    async def list_memories(self) -> list[Memory]:
        """Return all memories in the store.

        Returns:
            List of :class:`~mem_core.types.Memory` records.
        """
        ...

    async def forget(self, memory_id: str) -> None:
        """Permanently delete one memory (plan §3.8 ordering).

        The push engine calls it for tombstone-superseded ids (review
        fix): the local copy is stale and the remote delete stands —
        the forget removes the memory and records its delete row,
        which coalesces with the dropped upsert row and re-propagates
        the intent aligned, without churn.  ``RelationalStore``
        satisfies it structurally.
        """
        ...


# ---------------------------------------------------------------------------
# The plan value object
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TombstoneWrite:
    """One planned tombstone file — id and delete time, never content.

    The push engine writes these directly (the file layer's plan jail
    accepts only memory-file and occurrence paths, and cluster.py is
    out of segment 3.16's scope), and the replay re-applies them from
    the plan rebuilt on the post-reset tree after a ``reset --hard``
    wiped them.

    Attributes:
        memory_id: The id the tombstone records.
        path: Cluster-relative POSIX path —
            ``tombstones/<memory_id>.json`` (:func:`tombstone_path`).
        data: The encoded file bytes from
            :func:`~mem_core.sync.codec.encode_tombstone` — byte-
            deterministic for replay (``deleted_at`` comes from the
            delete row, never a clock).
    """

    memory_id: str
    path: str
    data: bytes


@dataclass(frozen=True, slots=True)
class PushPlan:
    """What one push run intends to do — a plain value object.

    The push cycle consumes this: it applies :attr:`changes` to the
    checkout, commits and pushes, and on a successful push acknowledges
    :attr:`ack_ids` and records :attr:`fully_exported_projects` in the
    sync state.  Ids, counts and tombstone id/time payloads — never
    memory content.

    Attributes:
        changes: The memory-file changes to apply, in plan order: the
            outbox rows first (in their ``enqueued_at`` order), then
            the backfill changes sorted by memory id.  At most one
            change per memory id.  Only ``MemoryFileChange`` —
            occurrence shards are out of this segment's scope.
        tombstones: The tombstone files to write, in plan order — one
            per delete row whose delete intent stands (the memory is
            absent, or stale against the delete event).  Id and time
            only, never content.
        tombstone_removals: Cluster-relative tombstone paths to unlink
            when a delete row turned out to be a fresh re-save after
            the forget — the resurrection clears the residue.
            Idempotent: a missing tombstone is a no-op.
        ack_ids: Outbox row ids this plan carries real work for, to
            acknowledge **after** a successful push (at-least-once: a
            crash before the acknowledge repeats the same plan as
            no-ops).
        stray_ids: Outbox row ids dropped without any cluster write —
            safe to acknowledge at once, with or without a push.
        held_ids: Memory ids the export guard held back from this plan
            (segment 3.21) — their text matches a common credential
            pattern, so no change, tombstone removal or acknowledge is
            planned for them and their outbox rows stay pending.  Ids
            only, never content; the ``allow_holdbacks`` override lets
            the user push them deliberately.
        stale_ids: Upsert ids dropped because a tombstone at HEAD
            supersedes the local copy (review fix — the resurrection
            hole): no change is planned and no tombstone removal is
            scheduled, and the push engine forgets them locally — the
            forget's delete row (coalescing with the dropped upsert
            row) re-propagates the delete intent aligned, without
            churn.  Ids only, never content.
        fully_exported_projects: The push-set projects for which the
            cluster holds (once this plan is applied) every memory of
            the project — the projects already exported in full, to
            record in the sync state after a successful push.
    """

    changes: tuple[MemoryFileChange, ...] = ()
    tombstones: tuple[TombstoneWrite, ...] = ()
    tombstone_removals: tuple[str, ...] = ()
    ack_ids: tuple[str, ...] = ()
    stray_ids: tuple[str, ...] = ()
    held_ids: tuple[str, ...] = ()
    stale_ids: tuple[str, ...] = ()
    fully_exported_projects: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# The push set and the record helpers
# ---------------------------------------------------------------------------


def _push_set(cluster: ClusterConfig) -> list[str]:
    """The projects a cluster pushes: ``projects`` minus ``local_project``.

    ``local_project`` is excluded (§3.5:291 — one local scope on pull,
    pulls never propagate onward).  Duplicates are dropped, config
    order preserved, so the plan and the outbox query stay
    deterministic.
    """
    seen: set[str] = set()
    result: list[str] = []
    for project in cluster.projects:
        if project == cluster.local_project or project in seen:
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
    mem: Memory, cluster_index: Mapping[str, str], *, source_paths: bool
) -> MemoryFileChange:
    """Build the one file change for one memory.

    A memory the cluster already holds is updated **where it lies**: the
    indexed path is reused with a ``REPLACE`` action, so a second copy
    is never written (§3.2:158).  A missing memory gets a ``WRITE`` at
    the path :func:`~mem_core.sync.layout.memory_path` computes.  The
    record comes from :func:`~mem_core.exchange.build_memory_record`
    with vectors off — the cluster stores no vectors, and the codec
    refuses a record that carries one (double guard).
    """
    existing = cluster_index.get(mem.memory_id)
    if existing is not None:
        action = ClusterAction.REPLACE
        path = existing
    else:
        action = ClusterAction.WRITE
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


def _holds_secret(mem: Memory, *, source_paths: bool) -> bool:
    """Whether the export guard holds *mem* back from a push (3.21).

    Scans the memory's verbatim content and the record as it leaves —
    the serialized :func:`~mem_core.exchange.build_memory_record`
    output, minimised exactly the way the file layer will write it —
    plus the derived file path: the record's fields beyond content
    (topic, category, provenance observer) and the file name (a slug
    of the opening words) reach the cluster unscanned otherwise, and a
    ``scheme://user:password@`` ``source_uri`` would leak unscanned
    when provenance is shared verbatim (``source_paths=True``); when
    it is minimised to its basename the URI never leaves, so the
    minimised record is what gets scanned.  Returns a boolean only:
    the guard's pattern names never reach the plan, the report or the
    logs — holds are reported by memory id alone (design.md §13.6,
    AGENT.md security rules).
    """
    if guard.scan(mem.content):
        return True
    record = build_memory_record(mem)
    if not source_paths:
        record = _minimise_source(record)
    if guard.scan(json.dumps(record, ensure_ascii=False)):
        return True
    return bool(
        guard.scan(
            layout.memory_path(
                project=mem.project,
                category=mem.category,
                subcategory=mem.subcategory,
                topic=mem.topic_id,
                text=mem.content,
                memory_id=mem.memory_id,
            )
        )
    )


def _hold(held_ids: list[str], held_set: set[str], memory_id: str) -> None:
    """Record a held memory id — deduplicated, first-seen order."""
    if memory_id not in held_set:
        held_set.add(memory_id)
        held_ids.append(memory_id)


def _mark_stale(stale_ids: list[str], stale_set: set[str], memory_id: str) -> None:
    """Record a tombstone-superseded id — deduplicated, first-seen order.

    The row branch and the backfill can both reach one id (a stale
    memory that also sits in the backfill); the set keeps ``stale_ids``
    duplicate-free so the cycle forgets each id exactly once.
    """
    if memory_id not in stale_set:
        stale_set.add(memory_id)
        stale_ids.append(memory_id)


TOMBSTONES_ROOT = "tombstones"
"""The cluster namespace root for tombstone files (segment 3.16).

Also the staging root the push engine adds when the plan carries
tombstone work; the pull side imports :func:`tombstone_path` to
recognise tombstones among the changed paths.
"""


def tombstone_path(memory_id: str) -> str:
    """The cluster-relative path of one memory's tombstone file.

    ``tombstones/<memory_id>.json`` — a plain two-segment path the
    file layer's namespace jail deliberately does **not** accept (it
    only jails memory-file and occurrence shapes), which is why the
    push engine writes tombstones itself.

    Args:
        memory_id: The memory the tombstone records.

    Returns:
        The cluster-relative POSIX path.

    Raises:
        ClusterFormatError: When the id is not a plain path segment —
            the tombstone path is built without the file layer's jail,
            so the segment check happens here (AGENT.md invariant 7:
            the jail applies before any write).
    """
    if (
        not memory_id
        or memory_id in (".", "..")
        or "/" in memory_id
        or "\\" in memory_id
        or ":" in memory_id
    ):
        raise ClusterFormatError(
            f"memory id is not a plain path segment: {memory_id!r}"
        )
    return f"{TOMBSTONES_ROOT}/{memory_id}.json"


def _judgment_files_exist(checkout: Path) -> bool:
    """Whether the checkout's ``judgments/`` root holds at least one
    file — the condition for the root joining the staging list.

    ``git add -A`` refuses a pathspec that matches nothing (exit 128),
    so a MISSING root must never join the staging list; an existing
    EMPTY directory exits 0 but stages nothing either way, so the root
    joins only when files exist.  The tombstone root's ``is_dir()``
    check is looser because this module writes into that directory
    itself; judgment files are written by the judge pass, outside the
    file layer's jail (segment 3.19), so the check lives here.
    """
    root = checkout / JUDGMENTS_ROOT
    return root.is_dir() and any(root.iterdir())


def _staging_roots(plan: PushPlan, checkout: Path) -> list[str]:
    """The staging roots of *plan* — the wings it writes, plus the
    tombstones root when the plan writes tombstones or the checkout
    holds one to clean, the judgments root when the checkout holds
    judgment files, and the bootstrap root-level files when the
    checkout holds them.

    A plain upsert plans its tombstone removal unconditionally
    (idempotent), but the root joins the staging list only when a
    tombstone directory exists — ``git add`` refuses a pathspec that
    matches nothing, and the removal no-ops without one.

    ``cluster.json`` and ``.gitattributes`` live at the checkout root,
    outside every wing (:func:`run_push` bootstraps them before the
    plan build, so the first push commits them).  They join the list
    on existence, not on "written this run": a noop push can leave a
    bootstrap leftover untracked, and the existence check sweeps it
    into the next commit.  ``git add -A`` on a tracked, unchanged
    file is a no-op, so there is no churn.

    The judgments root (``judgments/<id>.json`` — the layout owned by
    :data:`~mem_core.sync.judge.verdicts.JUDGMENTS_ROOT`, imported so
    the two sides can never drift, the ``tombstone_path`` precedent)
    joins the same way whenever the directory holds files: the judge
    pass writes judgment files outside the file layer's write jail, so
    they need the same scoped staging the tombstones got.  Carrying
    them is what makes one member's judgment reach the cluster and
    every member reuse it instead of re-judging (plan §3.7 judged-
    once, cross-member — outcome-audit gap 2).  Judgments are NOT
    plan changes: the commit-message count stays the memory-only form
    (see :func:`_commit_if_dirty`).
    """
    roots = sorted(
        {change.path.split("/", 1)[0] for change in plan.changes}
        | (
            {TOMBSTONES_ROOT}
            if plan.tombstones or (checkout / TOMBSTONES_ROOT).is_dir()
            else set()
        )
        | ({JUDGMENTS_ROOT} if _judgment_files_exist(checkout) else set())
    )
    for name in (MANIFEST_NAME, GITATTRIBUTES_NAME):
        if (checkout / name).is_file():
            roots.append(name)
    return roots


def _align_tombstones(checkout: Path, plan: PushPlan) -> PushPlan:
    """Keep the checkout tree's ``deleted_at`` for tombstones it holds.

    A pull-side forget of a remote tombstone records a delete row whose
    ``updated_at`` is newer than the tombstone's original ``deleted_at``
    — re-pushing it under the new timestamp would rewrite the tombstone
    bytes, churn a commit and echo the delete across every member
    (review fix).  When the checkout already holds a decodable
    tombstone for the id, the plan carries its ``deleted_at`` instead:
    the write is then byte-identical, the apply skips it, and the delete
    intent — already on the remote — is not re-propagated.  A corrupt
    or missing tombstone keeps the plan's own bytes (the write repairs
    it).
    """
    if not plan.tombstones:
        return plan
    aligned: list[TombstoneWrite] = []
    for tombstone in plan.tombstones:
        data = tombstone.data
        try:
            existing = codec.decode_tombstone((checkout / tombstone.path).read_bytes())
        except OSError, ClusterFormatError:
            pass
        else:
            if existing["memory_id"] == tombstone.memory_id:
                data = codec.encode_tombstone(
                    tombstone.memory_id, existing["deleted_at"]
                )
        aligned.append(
            tombstone if data == tombstone.data else replace(tombstone, data=data)
        )
    return replace(plan, tombstones=tuple(aligned))


def _read_tombstones(checkout: Path) -> dict[str, str]:
    """Read the checkout's tombstones: memory id → ``deleted_at``.

    Review fix (the resurrection hole — push L1095): the plan must
    know the remote delete state to tell a genuine re-save from a
    stale local copy.  One ``tombstones/`` directory scan covers every
    upsert id about to be planned (and the backfill).  A file that
    does not decode — or decodes with a mismatched ``memory_id`` —
    maps to the empty string: its timestamp is incomparable, and an
    incomparable tombstone stands (never resurrect on doubt — the
    review rule).  IO happens here; the pure builder applies the rule.

    Returns:
        Id → ``deleted_at`` for every tombstone file at the checkout;
        the empty string marks an undecodable or mismatched file.
    """
    root = checkout / TOMBSTONES_ROOT
    if not root.is_dir():
        return {}
    result: dict[str, str] = {}
    for path in sorted(root.glob("*.json")):
        memory_id = path.stem
        try:
            decoded = codec.decode_tombstone(path.read_bytes())
        except OSError, ClusterFormatError:
            result[memory_id] = ""
            continue
        result[memory_id] = (
            decoded["deleted_at"] if decoded["memory_id"] == memory_id else ""
        )
    return result


def _memory_postdates_delete(mem: Memory, row: OutboxRow) -> bool:
    """True when the stored memory was saved after the delete event.

    The stale check of the delete-row branch (coordinator ruling,
    segment 3.16): ``created_at <= updated_at`` means the row's delete
    intent stands (stale — tombstone push as usual); a strictly newer
    ``created_at`` is a fresh re-save after the forget, which
    resurrects the memory through the upsert path instead.  Both sides
    are parsed with :meth:`datetime.fromisoformat` — the store and the
    outbox write UTC ISO-8601 — never string-compared (offsets would
    lie).

    A malformed timestamp on either side cannot be compared: the delete
    intent is treated as standing (the tombstone propagates — the
    re-save re-plans through its own upsert row) and the id is logged
    (review fix: :meth:`datetime.fromisoformat` used to raise and fail
    the whole plan build).
    """
    try:
        created = datetime.fromisoformat(mem.created_at)
        deleted_at = datetime.fromisoformat(row.updated_at)
    except ValueError:
        _LOG.warning(
            "push: malformed timestamp for memory %s — delete intent stands",
            row.memory_id,
        )
        return False
    return created > deleted_at


def _superseded_by_tombstone(mem: Memory, tombstones: Mapping[str, str]) -> bool:
    """True when a tombstone at HEAD wins over the local memory copy.

    The upsert-side mirror of :func:`_memory_postdates_delete` (review
    fix — the resurrection hole): the checkout holds a tombstone for
    the id and the local ``created_at`` neither postdates its
    ``deleted_at`` nor is comparable with it (malformed timestamps on
    either side, including the undecodable-file sentinel ``""``) —
    the local copy predates the remote delete, and pushing it would
    resurrect a deleted memory (the file written beside — or after —
    the tombstone's removal).  A strictly newer ``created_at`` is a
    genuine re-save: the upsert stands and the tombstone removal
    planned alongside it clears the residue (§3.8 recovery).
    """
    deleted_at = tombstones.get(mem.memory_id)
    if deleted_at is None:
        return False
    try:
        created = datetime.fromisoformat(mem.created_at)
        deleted = datetime.fromisoformat(deleted_at)
    except ValueError:
        _LOG.warning(
            "push: malformed timestamp for memory %s — remote tombstone stands",
            mem.memory_id,
        )
        return True
    return created <= deleted


# ---------------------------------------------------------------------------
# The pure plan builder
# ---------------------------------------------------------------------------


def build_plan(
    rows: Sequence[OutboxRow],
    memories: Sequence[Memory],
    cluster_index: Mapping[str, str],
    *,
    push_projects: Sequence[str],
    source_paths: bool,
    allow_holdbacks: bool = False,
    tombstones_at_head: Mapping[str, str] | None = None,
) -> PushPlan:
    """Build the push plan from fetched inputs — pure, no I/O.

    Args:
        rows: The pending outbox rows for the push set, in the
            ``enqueued_at`` order :meth:`~mem_core.ports.Outbox.pending`
            returns them.
        memories: Every memory of the store (filtered here by project).
        cluster_index: The id → path index of the current checkout
            (:attr:`~mem_core.sync.cluster.ClusterIndex.by_id`).
        push_projects: The push set — ``cluster.projects`` minus
            ``local_project``, in config order.
        source_paths: Share ``provenance.source_uri`` verbatim
            (``True``) or minimised to its basename (``False``).
        allow_holdbacks: Override — when ``True`` the export guard is
            skipped and every memory is planned (segment 3.21).
        tombstones_at_head: The checkout's tombstone state (id →
            ``deleted_at``, :func:`_read_tombstones`) — ``None`` or
            empty means no tombstone knowledge, and the staleness rule
            cannot fire (review fix: the IO wrapper reads it; this
            builder stays pure).

    Returns:
        The :class:`PushPlan`.  An ``upsert`` row becomes a file change
        only when its memory exists **and** its project is in the push
        set — and it plans the id's tombstone removal alongside the
        change (idempotent: a missing tombstone is a no-op), so a
        re-save after a pushed forget re-propagates instead of being
        excluded by a fresh member's first-pull tombstone pass.  An
        upsert whose id carries a tombstone at HEAD that the local
        ``created_at`` neither postdates nor can be compared with is
        **dropped** instead (review fix — the resurrection hole): its
        id lands in :attr:`PushPlan.stale_ids` for the cycle to forget
        locally, and the tombstone stays in place.  A
        ``delete`` row whose project is in the push set carries the
        deletion intent (segment 3.16): the indexed file (when the
        cluster holds one) is planned REMOVE **regardless of whether
        the store still knows the memory** — a real forget leaves the
        store without it — and the row writes a :class:`TombstoneWrite`
        whose ``deleted_at`` is the row's ``updated_at``, unless the
        memory was stored again after the delete event (a fresh
        re-save), which takes the upsert path and plans the
        tombstone-removal instead.  A delete row for a memory the
        cluster does not hold tombstones harmlessly — the delete intent
        still propagates.  Tombstoned ids are planned, so the backfill
        never re-exports them.  Every other row is a stray, dropped without a
        cluster write.  The backfill then adds one change per remaining
        memory of a push-set project the cluster does not hold,
        deduplicated against the row changes, so a memory id appears in
        at most one change.  A duplicate row for one memory (which the
        coalescing outbox never produces) is resolved by its first
        occurrence.  A memory whose text matches a common credential
        pattern is **held** (segment 3.21): no change, tombstone
        removal or acknowledge is planned for it, its outbox row stays
        pending, and its id lands in :attr:`PushPlan.held_ids` —
        unless ``allow_holdbacks`` is set, the deliberate override.
    """
    push_set = set(push_projects)
    mem_by_id = {mem.memory_id: mem for mem in memories}
    ts_by_id = tombstones_at_head or {}

    changes: list[MemoryFileChange] = []
    tombstones: list[TombstoneWrite] = []
    tombstone_removals: list[str] = []
    planned: set[str] = set()
    ack_ids: list[str] = []
    stray_ids: list[str] = []
    resolved_rows: set[str] = set()
    held_ids: list[str] = []
    held_set: set[str] = set()
    stale_ids: list[str] = []
    stale_set: set[str] = set()

    for row in rows:
        if row.memory_id in resolved_rows:
            # The outbox coalesces by memory id, so duplicates never
            # occur in practice; if one ever did, the first occurrence
            # resolves the row and the rest are ignored.
            continue
        resolved_rows.add(row.memory_id)
        mem = mem_by_id.get(row.memory_id)
        project = mem.project if mem is not None else row.project
        if row.op == "upsert" and mem is not None and project in push_set:
            if _superseded_by_tombstone(mem, ts_by_id):
                # Review fix (the resurrection hole): a tombstone at
                # HEAD supersedes the local copy — created_at neither
                # postdates its deleted_at nor is comparable with it.
                # The remote delete stands: drop the upsert (no change,
                # no tombstone removal, no ack), leave the tombstone in
                # place, and let the push engine forget the stale local
                # copy — its delete row coalesces with this one and
                # re-propagates the intent aligned, without churn.
                _mark_stale(stale_ids, stale_set, mem.memory_id)
                _LOG.debug(
                    "push: memory %s superseded by a remote tombstone — "
                    "upsert dropped, local forget scheduled",
                    mem.memory_id,
                )
            elif not allow_holdbacks and _holds_secret(mem, source_paths=source_paths):
                # Held (3.21): no change, no tombstone removal, no ack
                # — the row stays pending so a later override or a
                # cleaned store re-plans it.  Absent from ``planned``:
                # the backfill skips it, ``covered`` excludes it and the
                # project is never marked fully-exported while it stands.
                _hold(held_ids, held_set, row.memory_id)
                _LOG.debug(
                    "push: memory %s held back by export guard — row stays pending",
                    row.memory_id,
                )
            else:
                changes.append(
                    _change_for(mem, cluster_index, source_paths=source_paths)
                )
                planned.add(mem.memory_id)
                # A tombstone for this id may stand at HEAD (a forget was
                # pushed before the re-save): plan its removal alongside
                # the upsert so the re-saved file re-propagates — a fresh
                # member's first pull collects tombstone ids before
                # importing and would otherwise exclude the file.  The
                # removal is idempotent: a missing tombstone is a no-op.
                # (The staleness check above keeps this off the table
                # for a copy the remote delete supersedes — a deleted
                # memory must not resurrect.)
                tombstone_removals.append(tombstone_path(mem.memory_id))
                ack_ids.append(row.memory_id)
        elif row.op == "delete" and project in push_set:
            if mem is not None and _memory_postdates_delete(mem, row):
                # A fresh re-save after the forget: the memory exists
                # again and postdates the delete event — resurrect it
                # through the upsert path and clear the tombstone
                # residue (idempotent: a missing tombstone is a no-op).
                if not allow_holdbacks and _holds_secret(
                    mem, source_paths=source_paths
                ):
                    # Held (3.21): the resurrection stays pending too —
                    # a secret must not leave through the upsert path.
                    _hold(held_ids, held_set, row.memory_id)
                    _LOG.debug(
                        "push: memory %s held back by export guard — "
                        "resurrection stays pending",
                        row.memory_id,
                    )
                else:
                    changes.append(
                        _change_for(mem, cluster_index, source_paths=source_paths)
                    )
                    planned.add(mem.memory_id)
                    tombstone_removals.append(tombstone_path(mem.memory_id))
                    ack_ids.append(row.memory_id)
            else:
                # The delete intent stands: stale against the delete
                # event, or the memory is already forgotten — a real
                # forget leaves the store WITHOUT it, and the delete
                # row must still remove the indexed file.  The indexed
                # file — present or not in the store — is planned
                # REMOVE, and the tombstone is harmless either way.
                indexed = cluster_index.get(row.memory_id)
                if indexed is not None:
                    changes.append(
                        MemoryFileChange(action=ClusterAction.REMOVE, path=indexed)
                    )
                mid = row.memory_id
                tombstones.append(
                    TombstoneWrite(
                        memory_id=mid,
                        path=tombstone_path(mid),
                        data=codec.encode_tombstone(mid, row.updated_at),
                    )
                )
                planned.add(mid)
                ack_ids.append(mid)
        else:
            # Stray: dropped, acknowledged without any cluster write.
            # Covers upsert+absent and any row whose memory's project
            # left the push set — a memory outside the push set is never
            # exported, so its row is dropped rather than left to spin
            # forever.
            stray_ids.append(row.memory_id)
            _LOG.debug(
                "stray outbox row dropped: memory %s op %s", row.memory_id, row.op
            )

    for mem in sorted(memories, key=lambda m: m.memory_id):
        if mem.project not in push_set:
            continue
        if (
            mem.memory_id in cluster_index
            or mem.memory_id in planned
            or mem.memory_id in stale_set
        ):
            continue
        if _superseded_by_tombstone(mem, ts_by_id):
            # Review fix: the remote tombstone supersedes a backfill
            # candidate too (the row branch above covers row-driven
            # ids; this is the backfill-only variant — e.g. a memory
            # whose row was acked before the remote delete landed):
            # drop it and schedule the local forget.
            _mark_stale(stale_ids, stale_set, mem.memory_id)
            _LOG.debug(
                "push: memory %s superseded by a remote tombstone — "
                "backfill dropped, local forget scheduled",
                mem.memory_id,
            )
            continue
        if not allow_holdbacks and _holds_secret(mem, source_paths=source_paths):
            # Held (3.21): the backfill skips it — absent from
            # ``planned``, so ``covered`` excludes it and the project is
            # not marked fully-exported while the hold stands.
            _hold(held_ids, held_set, mem.memory_id)
            _LOG.debug(
                "push: memory %s held back by export guard — backfill skipped",
                mem.memory_id,
            )
            continue
        changes.append(_change_for(mem, cluster_index, source_paths=source_paths))
        planned.add(mem.memory_id)

    ids_by_project: dict[str, list[str]] = {}
    for mem in memories:
        ids_by_project.setdefault(mem.project, []).append(mem.memory_id)
    covered = set(cluster_index) | planned
    fully_exported = tuple(
        sorted(
            project
            for project in push_projects
            if all(mid in covered for mid in ids_by_project.get(project, ()))
        )
    )

    return PushPlan(
        changes=tuple(changes),
        tombstones=tuple(tombstones),
        tombstone_removals=tuple(tombstone_removals),
        ack_ids=tuple(ack_ids),
        stray_ids=tuple(stray_ids),
        held_ids=tuple(held_ids),
        stale_ids=tuple(stale_ids),
        fully_exported_projects=fully_exported,
    )


# ---------------------------------------------------------------------------
# The async builder — fetch the inputs, then build
# ---------------------------------------------------------------------------


async def build_push_plan(
    store: PushStore,
    outbox: Outbox,
    files: ClusterFiles,
    cluster: ClusterConfig,
    *,
    source_paths: bool,
    allow_holdbacks: bool = False,
    checkout: Path | None = None,
) -> PushPlan:
    """Fetch the plan inputs and build the push plan (plan §3.4:3).

    Reads the pending rows for the push set from the outbox, every
    memory from the store, and the cluster index from the checkout (the
    sync-class :class:`~mem_core.sync.cluster.ClusterFiles` call runs via
    :func:`asyncio.to_thread`, cluster.py:320), then delegates to
    :func:`build_plan`.  When *checkout* is given, its ``tombstones/``
    state is read too (review fix — the resurrection hole), so
    :func:`build_plan` can drop tombstone-superseded upserts.  Read-only:
    nothing is applied, committed, pushed, acknowledged or forgotten
    here — that is the cycle's job.

    Args:
        store: The local memory store.
        outbox: The sync outbox.
        files: The cluster checkout's file layer.
        cluster: The cluster configuration (projects and scopes).
        source_paths: Share provenance URIs verbatim or minimised.
        allow_holdbacks: Override — skip the export guard (3.21).
        checkout: The cluster checkout directory; when given, its
            ``tombstones/`` state is read (the IO happens here — the
            pure builder applies the staleness rule).  ``None`` skips
            the read, and the plan then cannot know the remote delete
            state.

    Returns:
        The :class:`PushPlan` for one push run.
    """
    push_projects = _push_set(cluster)
    rows = await outbox.pending(push_projects)
    memories = await store.list_memories()
    index = await asyncio.to_thread(files.scan)
    tombstones_at_head: Mapping[str, str] = {}
    if checkout is not None:
        # Review fix: the remote delete state is a plan input — the
        # read happens here (IO); the pure builder applies the rule.
        tombstones_at_head = await asyncio.to_thread(_read_tombstones, checkout)
    plan = build_plan(
        rows,
        memories,
        index.by_id,
        push_projects=push_projects,
        source_paths=source_paths,
        allow_holdbacks=allow_holdbacks,
        tombstones_at_head=tombstones_at_head,
    )
    _LOG.debug(
        "push plan built: %d changes, %d tombstones, %d rows to ack, "
        "%d strays, %d held, %d stale",
        len(plan.changes),
        len(plan.tombstones),
        len(plan.ack_ids),
        len(plan.stray_ids),
        len(plan.held_ids),
        len(plan.stale_ids),
    )
    return plan


# ---------------------------------------------------------------------------
# The push cycle — apply, commit, push, acknowledge, state
# ---------------------------------------------------------------------------

MAX_REPLAY_RETRIES = 2
"""Bounded replay budget for a rejected push (plan §3.4:4 "bounded
retries"; coordinator ruling — mirrors the review-round bound)."""

_COMMIT_MESSAGE = "cluster: push {count} memories"
"""The fixed commit-message form (coordinator ruling on scout Gotcha 9).

A count only — never memory content, never even a memory id: the
message must not leak what the cluster gained.  Worker-picked; fixed
for good.
"""

_GIT_TIMEOUT = 120.0
"""Per-command timeout in seconds for the engine's own git calls;
mirrors ``git_cluster``'s default."""


@dataclass(frozen=True, slots=True)
class PushReport:
    """What one push run did — counts and ids only, never content.

    Attributes:
        noop: The plan was empty — no changes, no tombstone work, no
            strays.  Nothing was applied, committed, pushed or
            acknowledged (§3.4: a sync that changes nothing makes no
            commit and no push).
        held_ids: Memory ids the export guard held back from this run
            (segment 3.21) — reported by id only, never content.  A
            held-only plan still reports ``noop=True`` (nothing was
            pushed) with the holds visible here instead of silently.
        forgotten_ids: Memory ids the cycle forgot locally because a
            tombstone at HEAD superseded them (review fix — the
            resurrection hole): their upserts were dropped from the
            plan and the forget's delete rows propagate the intent.
            Ids only, never content.
        written: Files whose bytes were (re)placed by the last apply.
        skipped: Changes that were no-ops — the file already held the
            planned bytes (an idempotent replay), or a remove found
            nothing to delete.
        removed: Files deleted by the last apply.
        tombstones_written: Tombstone files written by the last apply.
        tombstones_skipped: Tombstone files the last apply left
            untouched — they already held the planned bytes (an
            idempotent replay).
        tombstones_removed: Tombstone files unlinked by the last apply
            (a resurrected memory clearing its residue).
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
    held_ids: tuple[str, ...] = ()
    forgotten_ids: tuple[str, ...] = ()
    written: int = 0
    skipped: int = 0
    removed: int = 0
    tombstones_written: int = 0
    tombstones_skipped: int = 0
    tombstones_removed: int = 0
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
    """Stage the cluster namespace and commit when it differs from HEAD.

    The commit condition is the worktree state, not the plan's shape: a
    non-empty ``git status --porcelain`` means the cluster may have
    something to commit — the apply's writes and removals, plus any
    untracked leftover a crashed run left behind.  Staging is scoped to
    *roots* (the plan's wing roots, the conditional tombstones root and
    the conditional judgments root from :func:`_staging_roots`), so a
    foreign untracked file in the checkout is never swept into the
    cluster commit: ``git add -A -- <roots>`` stages every change under
    those directories only, and the scoped re-check skips the commit
    when the namespace itself is unchanged — the tree is dirty only
    from foreign files.  Judgment files may ride along in such a commit
    (the judge pass's output, staged by the root), but *count* never
    includes them — judgments are not plan changes, and the message is
    the fixed count-only form over memory-file changes and tombstones —
    never content, never a judgment.

    Returns:
        True when a commit was created, False otherwise.
    """
    status = await git.run("status", ["status", "--porcelain"])
    if not status.strip():
        return False
    if not roots:
        # No cluster namespace in the plan — whatever is dirty is foreign.
        return False
    await git.run("add", ["add", "-A", "--", *roots])
    scoped = await git.run("status", ["status", "--porcelain", "--", *roots])
    if not scoped.strip():
        return False
    await git.run("commit", ["commit", "-m", _COMMIT_MESSAGE.format(count=count)])
    return True


async def _take_remote_tree(git: _CheckoutGit, branch: str) -> None:
    """Fetch the cluster branch and reset the checkout onto it (§3.4:4).

    The replay's fetch is the engine's own — not
    :meth:`~mem_core.sync.git_cluster.GitClusterTransport.fetch_fast_forward`
    — because that refuses a diverged checkout, and a diverged checkout
    is exactly what a rejected push leaves behind.  ``fetch`` records
    the remote tip in ``FETCH_HEAD``; ``reset --hard`` takes it,
    discarding the local divergence — safe because every local write is
    an idempotent upsert the pure plan re-derives from the store, so
    nothing beyond the plan's own files can be lost.
    """
    await git.run("fetch", ["fetch", "--no-tags", "origin", f"refs/heads/{branch}"])
    await git.run("reset", ["reset", "--hard", "FETCH_HEAD"])


_TEMP_FILE_PREFIX = ".cluster-tmp-"
"""Prefix of the atomic writer's temporary files — deliberately the
same value as ``cluster._TEMP_FILE_PREFIX`` (private there, duplicated
here): a crash leftover from either writer is swept by the next
:meth:`~mem_core.sync.cluster.ClusterFiles.apply_plan`, which walks the
whole checkout.
"""


def _atomic_write(path: Path, data: bytes) -> None:
    """Replace ``path`` with ``data`` atomically.

    The bytes go to a temporary file in the target's own directory, are
    flushed and fsynced, then moved into place with ``os.replace`` —
    atomic within a filesystem, and it also works on Windows where
    ``os.rename`` fails if the destination exists (AGENT.md invariant
    6).  A crash between the temporary write and the replace can leave
    a ``.cluster-tmp-`` file behind; the next plan apply sweeps it.

    Mirrors ``ClusterFiles._atomic_write`` — the tombstone writer cannot
    reuse it because the method is private to cluster.py and the file
    layer is out of this segment's scope.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=_TEMP_FILE_PREFIX)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def _apply_tombstones(checkout: Path, plan: PushPlan) -> tuple[int, int, int]:
    """Apply the plan's tombstone work straight to the checkout.

    The file layer's plan jail accepts only memory-file and occurrence
    paths, so tombstones never travel as
    :class:`~mem_core.sync.cluster.MemoryFileChange` — the engine writes
    and unlinks them itself, with the same atomic convention and
    idempotence as the file layer: a file already holding the planned
    bytes is skipped (an idempotent replay), and a replay after
    ``reset --hard`` re-writes what the reset wiped.  Removals are
    idempotent too: a missing tombstone is a no-op.

    Returns:
        ``(written, skipped, removed)`` counts — ids and counts only,
        never memory content (the bytes are the codec's id+time
        tombstone).
    """
    written = 0
    skipped = 0
    removed = 0
    for tombstone in plan.tombstones:
        target = checkout / tombstone.path
        try:
            if target.read_bytes() == tombstone.data:
                skipped += 1
                continue
        except FileNotFoundError:
            pass
        _atomic_write(target, tombstone.data)
        written += 1
        _LOG.debug("wrote tombstone for memory %s", tombstone.memory_id)
    for rel in plan.tombstone_removals:
        target = checkout / rel
        try:
            target.unlink()
        except FileNotFoundError:
            continue
        removed += 1
        _LOG.debug("removed tombstone residue %s", rel)
    return (written, skipped, removed)


async def _forget_superseded(store: PushStore, plan: PushPlan) -> tuple[str, ...]:
    """Forget the memories *plan* dropped as tombstone-superseded.

    Review fix (the resurrection hole): a stale local copy must not
    linger — :meth:`PushStore.forget` removes it and records its
    delete row, coalescing with the dropped upsert row, so the next
    push propagates the delete intent with the tombstone aligned to
    the remote's (no churn).  The forget runs regardless of the push
    outcome: the local copy is stale either way, and leaving it would
    re-plan the dropped upsert forever.  Ids are logged, never content.

    Returns:
        The forgotten ids, in plan order.
    """
    forgotten: list[str] = []
    for stale_id in plan.stale_ids:
        await store.forget(stale_id)
        forgotten.append(stale_id)
    if forgotten:
        _LOG.warning(
            "push: forgot %d memories superseded by remote tombstones — %s",
            len(forgotten),
            ", ".join(forgotten),
        )
    return tuple(forgotten)


async def run_push(
    store: PushStore,
    outbox: Outbox,
    files: ClusterFiles,
    transport: ClusterTransport,
    cluster: ClusterConfig,
    *,
    checkout: Path,
    source_paths: bool,
    allow_holdbacks: bool = False,
    now: str | None = None,
    git: str = "git",
    timeout: float = _GIT_TIMEOUT,
) -> PushReport:
    """Run one push cycle (plan §3.4:3-4) and return its report.

    The cycle: bootstrap the root files (:meth:`ClusterFiles.bootstrap`
    — idempotent by design: an existing manifest is validated and
    identical bytes are not rewritten, so the call is a no-op once the
    cluster holds them), build the plan (:func:`build_push_plan`), apply
    it to the checkout — memory-file changes through
    :class:`~mem_core.sync.cluster.ClusterFiles` (a sync class: every
    call goes through :func:`asyncio.to_thread`), tombstone work
    written and unlinked directly (:func:`_apply_tombstones` — the
    file layer's plan jail does not accept ``tombstones/`` paths) —
    stage and commit when the worktree differs from HEAD, push through
    the transport, and on a rejection rebuild the plan against the
    remote tree and re-apply it with bounded retries
    (:data:`MAX_REPLAY_RETRIES`, then stop and report); the replay
    re-applies the tombstone writes from the rebuilt plan after
    ``reset --hard`` wiped them.  Only after
    ``push()`` returns True: acknowledge the rows, read HEAD via
    ``git rev-parse``, and write the sync state —
    ``last_synced_commit`` the pushed HEAD, ``exported_projects``
    unioned with the plan's completed full exports, ``last_run``
    stamped here (the sync package's only clock read; :func:`now`
    injects a fixed one for tests.  A crash between the acknowledge
    and the state write leaves ``last_synced_commit`` stale — harmless:
    the next pull re-reads the already-synced tree (nothing new to
    import) and the push plan is idempotent.

    Stray rows are acknowledged at once — they write nothing to the
    cluster and need no push.  An empty plan (no changes, no strays)
    makes no commit, no push and no state write (§3.4).  Upserts a
    tombstone at HEAD supersedes (review fix — the resurrection hole)
    are dropped from the plan by :func:`build_push_plan`, and this
    cycle forgets those local copies (:func:`_forget_superseded`) —
    before any noop return and on every replay rebuild, regardless of
    the push outcome: the local copy is stale either way, and the
    forget's delete rows re-propagate the intent aligned.  The caller
    must have opened the checkout (:meth:`ClusterTransport.open`) — the
    cycle assumes ``.git`` is present and never clones itself.

    Args:
        store: The local memory store.
        outbox: The sync outbox.
        files: The cluster checkout's file layer.
        transport: The cluster git transport (the push).
        cluster: The cluster configuration (branch, projects, scopes).
        checkout: The cluster checkout directory; the sync state file
            lives beside it (``<checkout>.sync.json``).
        source_paths: Share provenance URIs verbatim or minimised.
        allow_holdbacks: Override — push memories the export guard
            would hold back (segment 3.21).
        now: ISO-8601 timestamp for ``last_run``; defaults to the
            current UTC time.
        git: Git executable for the engine's own calls — ``"git"`` by
            default; tests may point it at a fake executable.
        timeout: Per-command timeout, in seconds.

    Returns:
        The :class:`PushReport` — counts and ids only.
    """
    # Bootstrap (outcome audit gap 3): a first push into an empty
    # cluster must leave the manifest and the gitattributes behind.
    # ``bootstrap`` is idempotent by design — an existing manifest is
    # validated (an unknown layout version raises), identical bytes
    # are not rewritten — so it runs unconditionally here, before the
    # plan build; the root-level files it writes join the commit via
    # :func:`_staging_roots`.  A noop plan leaves them untracked
    # until the next push commits them (the existence check there
    # sweeps the leftover).
    await asyncio.to_thread(files.bootstrap)

    plan = await build_push_plan(
        store,
        outbox,
        files,
        cluster,
        source_paths=source_paths,
        allow_holdbacks=allow_holdbacks,
        checkout=checkout,
    )
    # A tombstone the remote already holds keeps its original
    # ``deleted_at`` — the delete intent is propagated, not re-churned
    # under this row's newer timestamp (see :func:`_align_tombstones`).
    plan = _align_tombstones(checkout, plan)
    forgotten = await _forget_superseded(store, plan)
    if plan.held_ids:
        # Ids only — never content (design.md §13.6, AGENT.md).
        _LOG.warning(
            "push: export guard held %d memories — %s",
            len(plan.held_ids),
            ", ".join(plan.held_ids),
        )
    has_tombstone_work = bool(plan.tombstones or plan.tombstone_removals)
    if not plan.changes and not has_tombstone_work and not plan.stray_ids:
        # A held-only plan is a noop for the cluster (nothing to write,
        # commit or push) — but the holds are reported, not silent.
        _LOG.debug("push: empty plan — no commit, no push")
        return PushReport(noop=True, held_ids=plan.held_ids, forgotten_ids=forgotten)

    engine_git = _CheckoutGit(checkout, git=git, timeout=timeout)
    acknowledged = 0
    if plan.stray_ids:
        await outbox.acknowledge(list(plan.stray_ids))
        acknowledged += len(plan.stray_ids)
        _LOG.debug("push: dropped %d stray rows", len(plan.stray_ids))
    if not plan.changes and not has_tombstone_work:
        # Strays only: nothing to write, commit or push.
        return PushReport(acknowledged=acknowledged, held_ids=plan.held_ids)

    applied = await asyncio.to_thread(files.apply_plan, plan.changes)
    ts_written, ts_skipped, ts_removed = await asyncio.to_thread(
        _apply_tombstones, checkout, plan
    )
    # Stage only the cluster namespace — the wings the plan writes, the
    # tombstones root when the plan writes tombstones or the checkout
    # holds one to clean, and the judgments root when the checkout holds
    # judgment files (the judge pass's output — staged so a member's
    # judgments reach the cluster and every member reuses them; they are
    # not plan changes, so the commit-message count below excludes
    # them).  A plain upsert plans its tombstone removal
    # unconditionally (idempotent), but the tombstone root joins the
    # staging list only when a tombstone directory exists — ``git add``
    # refuses a pathspec that matches nothing, and the removal
    # no-ops without one.
    roots = _staging_roots(plan, checkout)
    # The commit-message count includes the tombstone entries (the
    # coordinator's ruling): one per tombstone write, on top of the
    # memory-file changes.
    count = len(plan.changes) + len(plan.tombstones)
    committed = await _commit_if_dirty(engine_git, roots, count)

    retries = 0
    pushed = await transport.push()
    while not pushed and retries < MAX_REPLAY_RETRIES:
        retries += 1
        _LOG.debug("push: rejected — replay %d of %d", retries, MAX_REPLAY_RETRIES)
        await _take_remote_tree(engine_git, cluster.branch)
        # Rebuild the plan against the post-reset tree (review fix):
        # the first plan was built against the pre-fetch cluster index,
        # and the reset may have moved, added or removed files — a stale
        # plan would write a second copy of a file the remote relocated.
        # The rebuild is pure over (rows, memories, index), so it
        # re-derives the same work at the paths the remote actually
        # holds; the rows are un-acked until the push lands, so the
        # rebuild sees exactly the same inputs apart from the index.
        plan = await build_push_plan(
            store,
            outbox,
            files,
            cluster,
            source_paths=source_paths,
            allow_holdbacks=allow_holdbacks,
            checkout=checkout,
        )
        plan = _align_tombstones(checkout, plan)
        # The reset may have brought tombstones the first plan never
        # saw — superseded upserts are forgotten there too.
        forgotten += await _forget_superseded(store, plan)
        applied = await asyncio.to_thread(files.apply_plan, plan.changes)
        # ``reset --hard`` wiped the committed tombstone files — the
        # rebuilt plan re-writes them, byte-identically.
        ts_written, ts_skipped, ts_removed = await asyncio.to_thread(
            _apply_tombstones, checkout, plan
        )
        roots = _staging_roots(plan, checkout)
        count = len(plan.changes) + len(plan.tombstones)
        committed = await _commit_if_dirty(engine_git, roots, count) or committed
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
            tombstones_written=ts_written,
            tombstones_skipped=ts_skipped,
            tombstones_removed=ts_removed,
            committed=committed,
            pushed=False,
            retries=retries,
            acknowledged=acknowledged,
            held_ids=plan.held_ids,
            forgotten_ids=forgotten,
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
        tombstones_written=ts_written,
        tombstones_skipped=ts_skipped,
        tombstones_removed=ts_removed,
        committed=committed,
        head=head,
        pushed=True,
        retries=retries,
        acknowledged=acknowledged,
        state_saved=True,
        held_ids=plan.held_ids,
        forgotten_ids=forgotten,
    )
