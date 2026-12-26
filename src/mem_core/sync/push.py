"""Push plan — building the plan the push cycle carries out (segment 3.8).

The push step of one sync cycle (plan §3.4:3) builds its plan from two
sources and nothing else:

* the **pending outbox rows** for the push set, resolved against the
  store — an ``upsert`` row whose memory exists becomes a file
  change; a ``delete`` row removes the indexed memory file when the
  cluster holds one — regardless of whether the store still knows
  the memory, because a real forget leaves the store without it —
  and is acknowledged without a write otherwise (plan v3 §2:
  deletion is final; a memory file absent from the cluster is the
  delete order, and git history records it).  A ``delete`` row beside
  a memory the store STILL holds is an interrupted forget (the row
  was recorded, then the vector removal raised or a crash struck):
  the cycle completes it locally before applying anything
  (:func:`_complete_forgets`), so the backfill never resurrects the
  memory.  Everything else (an
  ``upsert`` whose memory is gone, a row whose project left the push
  set) is a **stray** and is dropped: acknowledged without any
  cluster write, leaving no file behind.
* the **backfill** — any memory of a push-set project that is missing
  from the cluster (which is all of them on a first sync, and all of
  them for a project added to a cluster afterwards).
* the **strands** (segment 5c) — one strand file per store strand whose
  two endpoint memories are covered: already in the cluster index or
  written by this plan.  A ``delete`` row also removes the strand
  files that name the deleted memory (either endpoint).  A strand file
  carries only the four row fields under its derived id — never
  content.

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
  never memory content, never even a memory id.  The count is the
  memory-file changes the plan carries.
* **Commit condition** — the worktree, not the plan's shape: a
  non-empty ``git status --porcelain`` means something to commit (the
  apply's writes and removals, plus any untracked leftover a crashed
  run left behind); a clean tree makes no commit (§3.4: "a sync that
  changes nothing makes no commit and no push").  Staging is by
  **exact path** — ``git add -A --pathspec-from-file`` over the
  plan's own paths, plus the bootstrap root files and the
  ``judgments/`` root — so a foreign folder that happens to carry a
  topic's name is never swept into the cluster commit; a scoped
  re-check then skips the commit when the staged namespace itself is
  unchanged (the tree is dirty only from foreign files).
* **Replay** — on a rejection the engine fetches and resets onto the
  remote tree with **its own** git plumbing, then rebuilds the plan
  against the post-reset tree and re-applies it: every local write is
  an idempotent upsert the pure plan re-derives from the store, so no
  three-way merge is needed (§3.4:4).  A stale plan — built against the
  pre-fetch index — would duplicate a file the remote relocated, so
  the rebuild is part of the replay, not an optimisation.
  ``transport.fetch_fast_forward`` is deliberately not used there — it
  refuses a diverged checkout, and divergence is exactly what a
  rejected push leaves behind.  Bounded to
  :data:`MAX_REPLAY_RETRIES`, then stop and report.
* **Dry-run** — the engine's dry-run counts are the plan's counts:
  every change the plan carries is a memory-file change.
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

Occurrence shards are routed in ``_change_path``; wiki page changes
(wiki-layer plan §2.4) join the plan union at W4 and raise there until
the push page branch (W5) routes them.

The engine's own git calls run through ``asyncio.create_subprocess_exec``
with an argument list — never a shell (invariant 6) — and share the
transport's typed error family.  Logging carries ids, paths and counts
only, never memory content (AGENT.md security rules).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
    OccurrenceShardChange,
    PlanChange,
    StrandFileChange,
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
        list_strands: Return all strands as
            ``(source_id, target_id, link_type, weight)`` tuples.
        forget: Permanently delete one memory and record its delete row.
    """

    async def list_memories(self) -> list[Memory]:
        """Return all memories in the store.

        Returns:
            List of :class:`~mem_core.types.Memory` records.
        """
        ...

    async def forget(self, memory_id: str) -> None:
        """Permanently delete one memory and record its delete row.

        The push cycle calls it to complete an interrupted forget
        (:func:`_complete_forgets`): a ``delete`` row beside a memory
        the store still holds means the forget stopped after recording
        its row, and the local copy must go too, or the backfill of a
        later push would export the memory again.  ``RelationalStore``
        satisfies it structurally; an unknown id is a no-op.
        """
        ...

    async def list_strands(self) -> list[tuple[str, str, str, float]]:
        """Return all strands in the store.

        Each strand is a ``(source_id, target_id, link_type, weight)``
        tuple — the bulk-reader shape the store already exposes (the
        exchange export's), carrying no strand id: the id is derived
        from the three identity fields (:func:`_strand_id`), exactly as
        every store write path derives it.

        Returns:
            List of strand tuples.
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
    sync state.  Ids and counts — never memory content.

    Attributes:
        changes: The file changes to apply, in plan order: the outbox
            rows first (in their ``enqueued_at`` order), then the
            backfill changes sorted by memory id, then the strand
            changes sorted by strand id.  At most one change per memory
            id.  ``MemoryFileChange`` and ``StrandFileChange`` —
            occurrence shards are out of this segment's scope.
        ack_ids: Outbox row ids this plan carries real work for, to
            acknowledge **after** a successful push (at-least-once: a
            crash before the acknowledge repeats the same plan as
            no-ops) — a delete row for a memory the cluster does not
            hold is acknowledged without a write.
        stray_ids: Outbox row ids dropped without any cluster write —
            safe to acknowledge at once, with or without a push.
        held_ids: Memory ids the export guard held back from this plan
            (segment 3.21) — their text matches a common credential
            pattern, so no change or acknowledge is
            planned for them and their outbox rows stay pending.  Ids
            only, never content; the ``allow_holdbacks`` override lets
            the user push them deliberately.
        fully_exported_projects: The push-set projects for which the
            cluster holds (once this plan is applied) every memory of
            the project — the projects already exported in full, to
            record in the sync state after a successful push.
        forget_ids: Memory ids the cycle forgets locally before
            anything is applied: an interrupted ``forget`` — the row
            was recorded, then the vector removal raised or a crash
            struck before the store row was deleted — leaves a
            ``delete`` row beside a memory the store still holds.  The
            plan honours the row as the delete intent (the cluster
            file is planned REMOVE), and the local copy must go too,
            or the backfill of a later push would export the memory
            again.  Always a subset of ``ack_ids``.  Ids only, never
            content.
    """

    changes: tuple[PlanChange, ...] = ()
    ack_ids: tuple[str, ...] = ()
    stray_ids: tuple[str, ...] = ()
    held_ids: tuple[str, ...] = ()
    fully_exported_projects: tuple[str, ...] = ()
    forget_ids: tuple[str, ...] = ()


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


def _level(value: str | None) -> str | None:
    """Store-side normalisation of one hierarchy level for the path.

    The codec pins the boundary at ``None``: an empty-string category or
    sub-category decodes to ``None`` and means "the level is absent", so
    the same value arriving from the store must be normalised before it
    reaches :func:`~mem_core.sync.layout.memory_path` — otherwise the
    layout's empty-slug fallback would plant a stand-in ``memory/``
    level for what is really an unset one.  Only the derived path sees
    the normalised value; the header keeps the store's value verbatim
    (and the codec omits an empty one — the same "no value").
    """
    return value or None


def _memory_file_path(mem: Memory) -> str:
    """The layout v2 path of a new memory file for *mem* (four-arg form).

    Derived from the header fields alone — the topic's slug, then the
    category level only when set, then the sub-category level only when
    set, then ``<memory_id>.md`` (plan v3 §2).  An existing memory is
    never re-derived: it is replaced where the scan indexed it.
    """
    return layout.memory_path(
        topic=mem.topic_id,
        category=_level(mem.category),
        subcategory=_level(mem.subcategory),
        memory_id=mem.memory_id,
    )


_STRANDS_ROOT = "strands"
"""The strand-records root — ``strands/<strand_id>.json`` (plan v3 §2).

The same root :class:`~mem_core.sync.cluster.StrandFileChange` derives
its path from; restated here so the staging list can name the exact
path without importing the file layer's private constant."""


def _strand_id(source_id: str, target_id: str, link_type: str) -> str:
    """The strand's file id — the deterministic exchange derivation.

    ``sha256(f"{source}:{target}:{link_type}")`` — exactly what
    :attr:`mem_core.exchange.StrandData.strand_id` derives and what
    every store write path already uses, so the file the plan names is
    the file the row names.  The rule is spelled once in
    :func:`~mem_core.sync.codec.strand_id_for`, which the pull applies
    again when it reads the file back.  The store's ``list_strands``
    carries no id (the exchange record never stored one), so the push
    re-derives it from the three identity fields.
    """
    return codec.strand_id_for(source_id, target_id, link_type)


def _change_for(
    mem: Memory, cluster_index: Mapping[str, str], *, source_paths: bool
) -> MemoryFileChange:
    """Build the one file change for one memory.

    A memory the cluster already holds is updated **where it lies**: the
    indexed path is reused with a ``REPLACE`` action, never rebuilt, so a
    second copy is never written (§3.2:158).  A missing memory gets a
    ``WRITE`` at the layout v2 path :func:`_memory_file_path` derives
    from its header fields (topic, category, sub-category, memory id).
    The record comes from
    :func:`~mem_core.exchange.build_memory_record` with vectors off — the
    cluster stores no vectors, and the codec refuses a record that
    carries one (double guard).
    """
    existing = cluster_index.get(mem.memory_id)
    if existing is not None:
        action = ClusterAction.REPLACE
        path = existing
    else:
        action = ClusterAction.WRITE
        path = _memory_file_path(mem)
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
    (topic, category, provenance observer) and the path's folder and
    file-name segments (a slug of the topic, category and sub-category
    plus the id) reach the cluster unscanned otherwise, and a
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
    return bool(guard.scan(_memory_file_path(mem)))


def _hold(held_ids: list[str], held_set: set[str], memory_id: str) -> None:
    """Record a held memory id — deduplicated, first-seen order."""
    if memory_id not in held_set:
        held_set.add(memory_id)
        held_ids.append(memory_id)


def _judgment_files_exist(checkout: Path) -> bool:
    """Whether the checkout's ``judgments/`` root holds at least one
    file — the condition for the root joining the staging list.

    ``git add -A`` refuses a pathspec that matches nothing (exit 128),
    so a MISSING root must never join the staging list; an existing
    EMPTY directory exits 0 but stages nothing either way, so the root
    joins only when files exist.  Judgment files are written by the
    judge pass, outside the file layer's jail (segment 3.19), so the
    check lives here.
    """
    root = checkout / JUDGMENTS_ROOT
    return root.is_dir() and any(root.iterdir())


def _change_path(change: PlanChange) -> str:
    """The cluster-relative path one plan change writes or removes.

    Memory changes carry their path; strand and occurrence changes
    derive it the same way the file layer does
    (:meth:`ClusterFiles.apply_plan`'s ``_prepare``): the fixed root
    plus the record's id-named file.  A change type not routed here
    raises — the routing is exhaustive by type, and the wiki page
    branch (W5) replaces the raise.
    """
    if isinstance(change, MemoryFileChange):
        return change.path
    if isinstance(change, StrandFileChange):
        return f"{_STRANDS_ROOT}/{change.strand_id}.json"
    if isinstance(change, OccurrenceShardChange):
        return (
            f"occurrences/{change.observer}/"
            f"{codec.occurrence_shard_name(change.memory_id)}"
        )
    # Wiki page changes (wiki-layer plan §2.4) join the plan union at W4;
    # naming their staging path is the push page branch's job (W5).  The
    # raise is unreachable until W5 builds page changes into push plans —
    # that is when this guard becomes the page branch.
    raise ClusterFormatError(
        f"plan change type not routed to _change_path: {type(change).__name__}"
    )


def _staging_paths(plan: PushPlan, checkout: Path) -> list[str]:
    """The exact staging paths of *plan* — every path its changes write
    or remove, plus the judgments root when the checkout holds judgment
    files, and the bootstrap root-level files when the checkout holds
    them.

    Staging is by exact path (plan v3 §2): the plan's own paths only,
    never their directories, so a foreign folder that happens to carry
    a topic's name is never staged — only the file the plan names is.
    Strand changes name their file through the same derivation the
    file layer applies (:func:`_change_path`).

    ``cluster.json`` and ``.gitattributes`` live at the checkout root,
    outside every topic folder (:func:`run_push` bootstraps them
    before the plan build, so the first push commits them).  They join
    the list on existence, not on "written this run": a noop push can
    leave a bootstrap leftover untracked, and the existence check
    sweeps it into the next commit.  ``git add -A`` on a tracked,
    unchanged file is a no-op, so there is no churn.

    The judgments root (``judgments/<id>.json`` — the layout owned by
    :data:`~mem_core.sync.judge.verdicts.JUDGMENTS_ROOT`, imported so
    the two sides can never drift) joins the same way whenever the
    directory holds files: the judge pass writes judgment files outside
    the file layer's write jail, so they need the same scoped staging
    the plan's exact paths get.  Carrying them is what makes one
    member's judgment reach the cluster and every member reuse it
    instead of re-judging (plan §3.7 judged-once, cross-member —
    outcome-audit gap 2).  Judgments are NOT plan changes: the
    commit-message count stays the memory-only form (see
    :func:`_commit_if_dirty`).
    """
    paths = sorted({_change_path(change) for change in plan.changes})
    if _judgment_files_exist(checkout):
        paths.append(JUDGMENTS_ROOT)
    for name in (MANIFEST_NAME, GITATTRIBUTES_NAME):
        if (checkout / name).is_file():
            paths.append(name)
    return paths


def _pathspec_bytes(paths: Sequence[str]) -> bytes:
    """Encode exact paths as a git pathspec file: one path per line, LF.

    The paths are the plan's own validated POSIX paths plus fixed root
    names, so no escaping is needed; the fixed shape keeps the encoding
    trivially deterministic.
    """
    return "".join(f"{path}\n" for path in paths).encode("utf-8")


# ---------------------------------------------------------------------------
# The pure plan builder
# ---------------------------------------------------------------------------


def build_plan(
    rows: Sequence[OutboxRow],
    memories: Sequence[Memory],
    strands: Sequence[tuple[str, str, str, float]],
    cluster_index: Mapping[str, str],
    *,
    push_projects: Sequence[str],
    source_paths: bool,
    allow_holdbacks: bool = False,
) -> PushPlan:
    """Build the push plan from fetched inputs — pure, no I/O.

    Args:
        rows: The pending outbox rows for the push set, in the
            ``enqueued_at`` order :meth:`~mem_core.ports.Outbox.pending`
            returns them.
        memories: Every memory of the store (filtered here by project).
        strands: Every strand of the store, as
            ``(source_id, target_id, link_type, weight)`` tuples — the
            shape :meth:`PushStore.list_strands` returns.
        cluster_index: The id → path index of the current checkout
            (:attr:`~mem_core.sync.cluster.ClusterIndex.by_id`).
        push_projects: The push set — ``cluster.projects`` minus
            ``local_project``, in config order.
        source_paths: Share ``provenance.source_uri`` verbatim
            (``True``) or minimised to its basename (``False``).
        allow_holdbacks: Override — when ``True`` the export guard is
            skipped and every memory is planned (segment 3.21).

    Returns:
        The :class:`PushPlan`.  An ``upsert`` row becomes a file change
        only when its memory exists **and** its project is in the push
        set.  A ``delete`` row whose project is in the push set carries
        the deletion intent (plan v3 §2 — deletion is final): the
        indexed file (when the cluster holds one) is planned REMOVE
        **regardless of whether the store still knows the memory** —
        a real forget leaves the store without it — and the row is
        acknowledged; a memory the cluster does not hold is
        acknowledged without a write (no file anywhere).  A memory the
        store STILL holds marks an interrupted forget: its id also
        lands in :attr:`PushPlan.forget_ids`, for the cycle to forget
        the local copy (the cluster file alone must not go while the
        backfill of a later push can still export the memory).  The removed
        id is planned, so the backfill never re-exports it.  Every
        other row is a stray, dropped without a cluster write.  The
        backfill then adds one change per remaining memory of a
        push-set project the cluster does not hold, deduplicated
        against the row changes, so a memory id appears in at most one
        change.  A duplicate row for one memory (which the coalescing
        outbox never produces) is resolved by its first occurrence.  A
        held memory is **held** (segment 3.21): no change or acknowledge is
        planned for it, its outbox row stays pending, and its id lands in
        :attr:`PushPlan.held_ids` — unless ``allow_holdbacks`` is set,
        the deliberate override.

        Strands (segment 5c, plan v3 §2) close the plan: one strand file
        per strand whose two endpoints are covered — in the index or
        written by this plan — plus a delete row's removals for the
        strand files that name the deleted memory (either endpoint).
        A strand whose endpoint is missing on both sides stays out:
        pull imports a strand only after its memories, so writing it
        now would leave a dangling file.  A strand naming a deleted
        memory is removed, never written, even when the deletion's
        file change is absent (the apply skips a missing file).
    """
    push_set = set(push_projects)
    mem_by_id = {mem.memory_id: mem for mem in memories}

    changes: list[PlanChange] = []
    planned: set[str] = set()
    deleted_ids: set[str] = set()
    ack_ids: list[str] = []
    stray_ids: list[str] = []
    resolved_rows: set[str] = set()
    held_ids: list[str] = []
    held_set: set[str] = set()
    forget_ids: list[str] = []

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
            if not allow_holdbacks and _holds_secret(mem, source_paths=source_paths):
                # Held (3.21): no change, no ack — the row stays
                # pending so a later override or a cleaned store
                # re-plans it.  Absent from ``planned``: the backfill
                # skips it, ``covered`` excludes it and the project is
                # never marked fully-exported while it stands.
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
                ack_ids.append(row.memory_id)
        elif row.op == "delete" and project in push_set:
            # The delete intent stands (plan v3 §2 — deletion is
            # final): the indexed file is planned REMOVE regardless of
            # whether the store still knows the memory — a real forget
            # leaves the store WITHOUT it, and the delete row must
            # still remove the indexed file.  A memory the cluster does
            # not hold is acknowledged without a write: there is no
            # file to remove, and git history already records deletes.
            # The id is planned either way, so the backfill never
            # re-exports a memory its delete row just removed.
            #
            # A memory the store STILL holds is an interrupted forget
            # (the row was recorded, then the vector removal raised or
            # a crash struck before the store row was deleted): the
            # plan honours the row as the delete intent, and the cycle
            # forgets the local copy too (:attr:`PushPlan.forget_ids`,
            # :func:`_complete_forgets`) — otherwise the backfill of a
            # later push, which sees a stored memory the cluster no
            # longer holds, would export it again.
            if mem is not None:
                forget_ids.append(row.memory_id)
            indexed = cluster_index.get(row.memory_id)
            if indexed is not None:
                changes.append(
                    MemoryFileChange(action=ClusterAction.REMOVE, path=indexed)
                )
            planned.add(row.memory_id)
            deleted_ids.add(row.memory_id)
            ack_ids.append(row.memory_id)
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
        if mem.memory_id in cluster_index or mem.memory_id in planned:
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

    # Strands (segment 5c): one file per store strand whose two
    # endpoints are covered — already in the cluster index or written
    # by this plan — plus a delete row's removals for the strand files
    # that name the deleted memory (either endpoint).  Sorted by the
    # derived strand id, so the plan is deterministic.  A strand
    # naming a deleted memory is removed, never written: the deletion
    # takes the memory file out, and the strand file would dangle.
    strand_covered = set(cluster_index) | (planned - deleted_ids)
    for source_id, target_id, link_type, weight in sorted(
        strands, key=lambda strand: _strand_id(strand[0], strand[1], strand[2])
    ):
        strand_id = _strand_id(source_id, target_id, link_type)
        if source_id in deleted_ids or target_id in deleted_ids:
            changes.append(
                StrandFileChange(action=ClusterAction.REMOVE, strand_id=strand_id)
            )
            continue
        if source_id in strand_covered and target_id in strand_covered:
            changes.append(
                StrandFileChange(
                    action=ClusterAction.WRITE,
                    strand_id=strand_id,
                    source_id=source_id,
                    target_id=target_id,
                    link_type=link_type,
                    weight=weight,
                )
            )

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
        ack_ids=tuple(ack_ids),
        stray_ids=tuple(stray_ids),
        held_ids=tuple(held_ids),
        fully_exported_projects=fully_exported,
        forget_ids=tuple(forget_ids),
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
) -> PushPlan:
    """Fetch the plan inputs and build the push plan (plan §3.4:3).

    Reads the pending rows for the push set from the outbox, every
    memory and every strand from the store, and the cluster index
    through the checkout's file layer (the sync-class
    :class:`~mem_core.sync.cluster.ClusterFiles` scan runs via
    :func:`asyncio.to_thread`), then delegates to :func:`build_plan`.
    Read-only: nothing is applied, committed, pushed or acknowledged
    here — that is the cycle's job.

    Args:
        store: The local memory store.
        outbox: The sync outbox.
        files: The cluster checkout's file layer.
        cluster: The cluster configuration (projects and scopes).
        source_paths: Share provenance URIs verbatim or minimised.
        allow_holdbacks: Override — skip the export guard (3.21).

    Returns:
        The :class:`PushPlan` for one push run.
    """
    push_projects = _push_set(cluster)
    rows = await outbox.pending(push_projects)
    memories = await store.list_memories()
    strands = await store.list_strands()
    index = await asyncio.to_thread(files.scan)
    plan = build_plan(
        rows,
        memories,
        strands,
        index.by_id,
        push_projects=push_projects,
        source_paths=source_paths,
        allow_holdbacks=allow_holdbacks,
    )
    _LOG.debug(
        "push plan built: %d changes, %d rows to ack, %d strays, %d held",
        len(plan.changes),
        len(plan.ack_ids),
        len(plan.stray_ids),
        len(plan.held_ids),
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


def _memory_change_count(plan: PushPlan) -> int:
    """The memory-file changes a plan carries — the commit-message
    count.

    Strand files ride the same plan and the same commit, but the fixed
    message counts memories only (the count-only ruling: never
    content, never even an id).
    """
    return sum(isinstance(change, MemoryFileChange) for change in plan.changes)


@dataclass(frozen=True, slots=True)
class PushReport:
    """What one push run did — counts and ids only, never content.

    Attributes:
        noop: The plan was empty — no changes, no rows to
            acknowledge.  Nothing was applied, committed, pushed or
            acknowledged (§3.4: a sync that changes nothing makes no
            commit and no push).
        held_ids: Memory ids the export guard held back from this run
            (segment 3.21) — reported by id only, never content.  A
            held-only plan still reports ``noop=True`` (nothing was
            pushed) with the holds visible here instead of silently.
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
        acknowledged: Outbox rows dropped — strays and
            write-less delete rows at once, the rest after a
            successful push.
        forgotten_ids: Memory ids the cycle forgot locally to complete
            an interrupted forget (:func:`_complete_forgets`) — ids
            only, never content.
        state_saved: The sync state file was written (only after a
            successful push).
    """

    noop: bool = False
    held_ids: tuple[str, ...] = ()
    written: int = 0
    skipped: int = 0
    removed: int = 0
    committed: bool = False
    head: str | None = None
    pushed: bool = False
    retries: int = 0
    acknowledged: int = 0
    forgotten_ids: tuple[str, ...] = ()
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
        self._root = Path(checkout)
        self._argv_prefix = ["-C", str(checkout)]
        self._git = git
        self._timeout = timeout

    @property
    def root(self) -> Path:
        """The checkout directory this plumbing runs against."""
        return self._root

    async def raw(
        self, name: str, args: Sequence[str], *, stdin: bytes | None = None
    ) -> tuple[int, str, str]:
        """Run git with *args*; return ``(returncode, stdout, stderr)``.

        *stdin* (optional) is piped to the command — the pathspec file
        for ``git add --pathspec-from-file=-``.  A missing git
        executable raises :class:`GitMissingError`; a command that runs
        past the timeout is killed and raises :class:`GitTimeoutError`.
        """
        try:
            proc = await asyncio.create_subprocess_exec(
                self._git,
                *self._argv_prefix,
                *args,
                stdin=asyncio.subprocess.PIPE if stdin is not None else None,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            raise GitMissingError(f"git executable not found: {self._git!r}") from exc
        try:
            out, err = await asyncio.wait_for(proc.communicate(stdin), self._timeout)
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

    async def run(
        self, name: str, args: Sequence[str], *, stdin: bytes | None = None
    ) -> str:
        """Run git with *args*, raising a typed error on any failure.

        Returns stdout (decoded, replacement characters for invalid
        bytes); a non-zero exit raises :class:`GitCommandError` carrying
        the stderr tail only.  *stdin* is piped through when given.
        """
        returncode, stdout, stderr = await self.raw(name, args, stdin=stdin)
        if returncode != 0:
            raise GitCommandError(
                f"git {name} failed (exit {returncode}): {_stderr_tail(stderr)}"
            )
        return stdout


async def _commit_if_dirty(git: _CheckoutGit, paths: Sequence[str], count: int) -> bool:
    """Stage the plan's exact paths and commit when they differ from HEAD.

    The commit condition is the worktree state, not the plan's shape: a
    non-empty ``git status --porcelain`` means the cluster may have
    something to commit — the apply's writes and removals, plus any
    untracked leftover a crashed run left behind.  Staging is by exact
    path (plan v3 §2): ``git add -A --pathspec-from-file=-`` over
    *paths* — every path the plan writes or removes, plus the
    bootstrap root files and the conditional judgments root from
    :func:`_staging_paths` — so a foreign folder that happens to carry
    a topic's name is never swept into the cluster commit: only the
    file the plan names is staged, never its directory.  A path that
    matches nothing — on neither the disk nor the index, the shape a
    REMOVE of an untracked file leaves behind — is dropped from the
    list, because ``git add -A`` aborts on such an entry.  The scoped
    re-check skips the commit when the staged paths themselves are
    unchanged — the tree is dirty only from foreign files.  Judgment
    files may ride along in such a commit (the judge pass's output,
    staged by the root), but *count* never includes them — judgments
    are not plan changes, and the message is the fixed count-only form
    over memory-file changes — never content, never a judgment.

    Returns:
        True when a commit was created, False otherwise.
    """
    status = await git.run("status", ["status", "--porcelain"])
    if not status.strip():
        return False
    if not paths:
        # No cluster path in the plan — whatever is dirty is foreign.
        return False
    # ``git add -A`` refuses a pathspec entry that matches nothing
    # (exit 128): a REMOVE of a file git never tracked (a hand-created
    # memory file the scan indexed) leaves a path on neither the disk
    # nor the index, and staging it would abort the whole commit.  The
    # staging list keeps only paths that exist or that git knows.
    tracked = set((await git.run("ls-files", ["ls-files", "--", *paths])).splitlines())
    stageable = [
        path for path in paths if (git.root / path).exists() or path in tracked
    ]
    if not stageable:
        return False
    pathspec = _pathspec_bytes(stageable)
    await git.run("add", ["add", "-A", "--pathspec-from-file=-"], stdin=pathspec)
    scoped = await git.run("status", ["status", "--porcelain", "--", *stageable])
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


async def _complete_forgets(store: PushStore, plan: PushPlan) -> tuple[str, ...]:
    """Complete, locally, the interrupted forgets *plan* found.

    A ``delete`` row beside a memory the store still holds is a
    ``forget`` that stopped after recording its row — the vector
    adapter raised, or a crash struck, before the store row was
    deleted.  The plan honours the row as the delete intent (the
    cluster file is planned REMOVE), so the local copy must go too:
    :meth:`PushStore.forget` removes it and refreshes the pending
    row (the outbox coalesces by memory id), and the backfill of this
    or a later push never exports the memory again — the layout-1
    precedent, without a tombstone.  The forget runs before anything
    is applied and whatever the push outcome: the copy is the leftover
    of a delete the user already asked for, and a failing forget (the
    adapter still broken) propagates with the row left pending.
    Ids are logged, never content.

    Args:
        store: The local memory store.
        plan: The plan the cycle is about to apply.

    Returns:
        The forgotten ids, in plan order.
    """
    forgotten = plan.forget_ids
    for memory_id in forgotten:
        await store.forget(memory_id)
    if forgotten:
        _LOG.warning(
            "push: completed %d interrupted forget(s) — %s",
            len(forgotten),
            ", ".join(forgotten),
        )
    return forgotten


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
    call goes through :func:`asyncio.to_thread`) —
    stage and commit when the worktree differs from HEAD, push through
    the transport, and on a rejection rebuild the plan against the
    remote tree and re-apply it with bounded retries
    (:data:`MAX_REPLAY_RETRIES`, then stop and report).  Only after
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
    cluster and need no push — and so is a delete row the plan
    carries no file change for (a memory the cluster never held:
    acknowledged without a write).  An empty plan (no changes, no
    rows to acknowledge)
    makes no commit, no push and no state write (§3.4).  The caller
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
    )
    # Interrupted forgets complete before anything else: the plan
    # honours their delete rows, and the still-stored copies go
    # locally here, so no later backfill can export them.
    forgotten = await _complete_forgets(store, plan)
    if plan.held_ids:
        # Ids only — never content (design.md §13.6, AGENT.md).
        _LOG.warning(
            "push: export guard held %d memories — %s",
            len(plan.held_ids),
            ", ".join(plan.held_ids),
        )
    has_cluster_work = bool(plan.changes)
    if not has_cluster_work and not plan.ack_ids and not plan.stray_ids:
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
    if not has_cluster_work:
        # No file changes: strays and write-less delete rows — nothing
        # to write, commit or push; the delete rows are acknowledged
        # without a write (deletion is final, git history records it).
        if plan.ack_ids:
            await outbox.acknowledge(list(plan.ack_ids))
            acknowledged += len(plan.ack_ids)
        return PushReport(
            acknowledged=acknowledged,
            held_ids=plan.held_ids,
            forgotten_ids=forgotten,
        )

    applied = await asyncio.to_thread(files.apply_plan, plan.changes)
    # Stage exactly what the plan writes or removes — its own paths
    # (memory and strand files alike), and the judgments root when the
    # checkout holds judgment files (the judge pass's output — staged
    # so a member's judgments reach the cluster and every member
    # reuses them; they are not plan changes, so the commit-message
    # count below excludes them).
    paths = _staging_paths(plan, checkout)
    count = _memory_change_count(plan)
    committed = await _commit_if_dirty(engine_git, paths, count)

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
        # A forget completed above stays completed; the rebuilt plan
        # is checked again so whatever it names is completed before
        # its own changes are applied (the inputs are re-read).
        plan = await build_push_plan(
            store,
            outbox,
            files,
            cluster,
            source_paths=source_paths,
            allow_holdbacks=allow_holdbacks,
        )
        forgotten += await _complete_forgets(store, plan)
        applied = await asyncio.to_thread(files.apply_plan, plan.changes)
        paths = _staging_paths(plan, checkout)
        count = _memory_change_count(plan)
        committed = await _commit_if_dirty(engine_git, paths, count) or committed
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
            forgotten_ids=forgotten,
            held_ids=plan.held_ids,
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
        forgotten_ids=forgotten,
        state_saved=True,
        held_ids=plan.held_ids,
    )
