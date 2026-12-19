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

Scope of this module: building the plan and fetching its inputs.
Applying the plan, committing, pushing, the bounded replay on
rejection and the sync-state mutation are the push cycle's job, which
consumes the :class:`PushPlan` value object this module exports.
Occurrence shards are out of this segment's scope (coordinator ruling
on scout Gotcha 7) — ``OccurrenceShardChange`` is left unused here.

Logging carries ids, paths and counts only, never memory content
(AGENT.md security rules).
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from mem_core.config import PalaceConfig
from mem_core.exchange import build_memory_record
from mem_core.ports import Outbox
from mem_core.sync import layout
from mem_core.sync.palace import MemoryFileChange, PalaceAction, PalaceFiles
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
