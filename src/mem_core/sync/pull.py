"""Pull — importing cluster changes into the local store (segment 3.9).

The pull step of one sync cycle (plan §3.4:3, §3.9) is the mirror of
the push step: it reads the cluster checkout the transport has
fast-forwarded and imports what moved into the local store, so a
pulled memory is searchable on every leg without a re-embed run.

The cycle (:func:`run_pull`), shaped after :func:`mem_core.sync.push.run_push`:

* **Fetch** — ``transport.fetch_fast_forward()``; a diverged checkout
  fails here and that failure is the push replay's problem (§3.4), not
  pull's.
* **Changed paths** — ``transport.changed_paths(since)`` where *since*
  is the sync state's ``last_synced_commit``: ``None`` on a first sync
  reports every tracked file, otherwise the incremental
  ``<since>..HEAD`` diff (run with ``--no-renames`` — segment 6 — so
  a move is always a ``D`` of the old path and an ``A`` of the new).
  A rename/copy reports its destination only; the working tree at
  that path is the source of truth.
* **Deletions** (segment 7) — a ``D`` path whose file name is
  ``<64 hex>.md`` names its memory (plan v3 §2: the file name IS the
  id, so a bare deletion in git is the delete order — tombstones are
  gone, deletion is final and git history is the record).  The ids
  of every added and modified memory file in the batch are
  collected first; a ``D`` whose id is in that set is a move and is
  skipped, and every other ``D`` calls ``store.forget(id)`` — a no-op
  for an unknown id, counted in ``PullReport.forgotten``.  Any other
  ``D`` (a judgment, a strand file, a foreign-named file) is ignored.
  Deletion work never touches the worktree: pull stays read-only.
  A memory is deleted when it is absent from the **cluster**, not
  merely from the batch: a ``D`` whose id the checkout still indexes
  after the fetch (a hand-removed duplicate copy, while the memory's
  own file is unchanged and so outside the batch) is not a departure
  and is skipped too — the index is the header-recognising
  :meth:`~mem_core.sync.cluster.ClusterFiles.scan` the push uses, read
  once per pull and only when the batch holds a deletion candidate.
* **Strands** (segment 7b) — changed paths under ``strands/`` shaped
  ``strands/<64 hex>.json`` are read AFTER the memories import: the
  record decodes through
  :func:`mem_core.sync.codec.decode_strand_record`, its ``strand_id``
  must be the id :func:`~mem_core.sync.codec.strand_id_for` derives
  from its two endpoints and link type — the same rule the push names
  the file by — and must equal the file name's id; a mismatch is a
  malformed record.  Both endpoint memories must exist in the store
  (a missing endpoint skips and counts the strand, logged by path), and
  the row lands through ``store.add_strand`` — idempotent, so a
  re-pull is a no-op.
* **Read + decode** — each changed path is read from the checkout and
  recognised by header (:func:`mem_core.sync.codec.is_memory_file`),
  never by name: a README or notes file is left alone and never
  counted.  A recognised memory file that fails to decode
  (:func:`mem_core.sync.codec.decode_memory_file`, any
  :class:`~mem_core.sync.errors.ClusterError`) is skipped, counted and
  logged (path and error only, never content) — one bad file never
  aborts the batch, "the rest still import" (mirroring
  :meth:`mem_core.sync.cluster.ClusterFiles.scan`).
* **Rewrite + import** — each decoded file becomes an exchange record
  (:func:`mem_core.sync.codec.memory_record_from_decoded`) with its
  ``project`` rewritten to ``cluster.local_project`` (§3.5: one cluster is
  one local scope on pull — otherwise rows carry the exporter's wing
  project, which is in the push set) and its ``topic`` rewritten to the
  namespaced ``<cluster>:<topic_id>`` (§3.5:305).  The cluster stores no
  topic records, so pull synthesizes one topic record per unique
  namespaced topic — ``name`` is the namespaced id (the taxonomy
  precedent: ``taxonomy.ensure_topic`` stores the topic id as the name)
  — before the memory records, satisfying the ``memories.topic_id``
  foreign key.  The NDJSON goes through
  :func:`mem_core.exchange.import_` — a SYNC function, so async callers
  offload it with :func:`asyncio.to_thread` (a live event loop raises
  :class:`~mem_core.exchange.ExchangeLoopError`).  The import header is
  built from the local embedding preset (:func:`mem_core.config.get_settings`'s
  ``active``) and ``require_matching_model`` stays True — the preset
  check is the guard, not an obstacle.
* **Embed + index** — single-copy embeddings (plan 2026-12-19 §10):
  vectors live only in the vector index's derived table, so pull embeds
  every valid decoded text in ONE
  :meth:`~mem_core.ports.EmbeddingProvider.embed` call (the provider
  batches internally; the batch covers all texts, including ids the
  import skipped as duplicates — the ``index_memory`` write is
  idempotent and heals missing vectors left by a crashed earlier pull),
  records each memory's embedding model id with
  :meth:`RelationalStore.update_embedding_model` inside ``store.tx()``
  (the re-embed precedent, reembed.py §10.4), then calls
  ``index_memory`` AFTER the commit — a separate connection, so no
  SQLite lock contention.  ``index_memory`` stays off the
  :class:`~mem_core.ports.VectorIndex` port and is called duck-typed
  the way :class:`mem_core.storer.Storer` calls it; widening the port
  is parked.  Without this step the vector leg stays blind
  (``vector_leg_blind: 1``) until a re-embed run.
* **Acknowledge** — the store's write sites record an outbox row per
  fed memory (``append`` records even on the duplicate/conflict branch,
  and every ``update_embedding_model`` records one), so every fed id
  gets a
  row during the run.  Once the embed and index work is durable, all
  fed ids are acknowledged at once: rows in ``local_project`` are never
  in the push set anyway, and acking clears them regardless — pulled
  memories are never pushed onward.
* **State** — after a successful run the checkout's HEAD (``git rev-parse
  HEAD`` after the fetch) is recorded as ``last_synced_commit``,
  ``exported_projects`` carried over unchanged (pull never exports),
  and ``last_run`` stamped from the injectable ``now`` — the sync
  package's only clock read.  An **unborn branch** (empty remote, first
  clone — no commits yet) makes ``rev-parse`` fail; pull leaves
  ``last_synced_commit`` unset rather than crashing, and the next run
  simply reads all files again.

Pull is **read-only on the checkout**: it writes no worktree file,
commits nothing and never pushes.  It assumes the caller opened the
checkout (:meth:`~mem_core.ports.ClusterTransport.open`) — the same
precondition ``run_push`` states — and never clones itself.  The cluster
name is NOT part of :class:`~mem_core.config.ClusterConfig`; the engine
(3.10) iterates ``settings.sync.clusters`` and passes the dict key
explicitly as ``cluster_name`` (it defaults to ``local_project`` but can
differ — never conflate the two).

Logging carries ids, paths and counts only, never memory content
(AGENT.md security rules).  Git calls run through
:class:`mem_core.sync.push._CheckoutGit`'s ``create_subprocess_exec``
plumbing — never a shell (invariant 6) — sharing the transport's typed
error family.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from mem_core import config as _config
from mem_core.config import ClusterConfig
from mem_core.exchange import ExchangeStore, build_topic_record, import_
from mem_core.ports import ClusterTransport, EmbeddingProvider, Outbox, VectorIndex
from mem_core.sync import codec
from mem_core.sync.cluster import ClusterFiles
from mem_core.sync.errors import ClusterError
from mem_core.sync.git_cluster import _stderr_tail
from mem_core.sync.push import (
    _GIT_TIMEOUT,
    _CheckoutGit,
    _utc_now,
)
from mem_core.sync.state import SyncState, load, save
from mem_core.types import Memory

_LOG = logging.getLogger(__name__)

_FORMAT_MARKER = "mem-core-export/1"
"""The only exchange format ``import_`` accepts (exchange.py header gate)."""


class PullStore(ExchangeStore, Protocol):
    """Narrow structural protocol for the store the pull cycle writes.

    Extends :class:`mem_core.exchange.ExchangeStore` — the protocol
    ``import_`` writes through — with the members the cycle needs
    beyond import: ``update_embedding_model`` records the embedding
    model id (single-copy embeddings, plan 2026-12-19 §10 — the store
    holds no vectors; the vector write goes to the index), ``tx`` groups
    those updates in one transaction (the re-embed precedent),
    ``find_memory`` checks a strand's endpoints before the row lands
    (segment 7b), and ``forget`` applies the deletion rule (segment 7).
    A
    :class:`~mem_core.storage.relational_store.RelationalStore`
    satisfies it structurally; nothing imports the concrete store.
    """

    async def find_memory(self, memory_id: str) -> Memory | None:
        """Look up one memory row by id.

        The strand pass (segment 7b) verifies a strand's two endpoint
        memories exist before the row lands — the strands table's
        foreign keys would refuse a dangling strand.

        Args:
            memory_id: The memory to look up.

        Returns:
            The memory row, or ``None`` when absent.
        """
        ...

    async def update_embedding_model(
        self, memory_id: str, embedding_model_id: str
    ) -> None:
        """Record a memory's embedding model identifier (metadata only).

        Single-copy embeddings (plan 2026-12-19 §10): the store holds
        no vectors — the vector itself goes to the vector index via
        ``index_memory`` (the re-embed precedent, reembed.py §10.4).

        Args:
            memory_id: The memory whose model id changes.
            embedding_model_id: Which model produced the embedding.
        """
        ...

    def tx(self) -> contextlib.AbstractContextManager[PullStore]:
        """Transaction context manager grouping the embed writes.

        Returns:
            A context manager committing on success, rolling back on
            exception.
        """
        ...

    async def forget(self, memory_id: str) -> None:
        """Delete a memory the cluster deleted (segment 7, plan v3 §3).

        Unknown ids are a silent no-op — absence is the goal state.
        The store's own convention applies (outbox delete row first,
        then vector, then store row), so a deletion for an id whose
        project sits in a push set also queues the id for the next
        push cycle to honour downstream.

        Args:
            memory_id: The deleted memory to remove.
        """
        ...


@dataclass(frozen=True, slots=True)
class PullReport:
    """What one pull run did — counts and ids only, never content.

    Attributes:
        read: Changed paths recognized as memory files and decoded
            successfully.
        skipped_invalid: Recognized memory files that failed decode —
            skipped, counted and logged (path and error only, never
            content); the rest of the batch still imports.
        unreadable: Changed paths that could not be read at all.
        forgotten: Deleted memory files applied through the deletion
            rule (segment 7) — ``store.forget`` calls for ``D`` paths
            named ``<64 hex>.md`` whose id is neither among the batch's
            added/modified ids nor still indexed by the checkout (a
            move, or the removal of a duplicate copy, is skipped and
            never counted).
        imported: New memories inserted by ``import_`` (the counts diff,
            not ids — pull tracks the ids it fed in).
        skipped_dupes: Memories the import skipped as duplicates
            (already present under the same content-derived id).
        embedded: Memories with vectors written via ``index_memory``
            (model ids via ``update_embedding_model``) — one per unique
            fed id, including duplicate-skipped ones (an idempotent
            update that heals missing vectors from a crashed earlier
            pull).
        indexed: ``index_memory`` calls after the store commit.
        acknowledged: Outbox rows dropped after the work was durable —
            every fed id, so pulled memories are never pushed onward.
        strands_imported: Strand records imported through
            ``store.add_strand`` (segment 7b) — after the memories, both
            endpoints verified in the store.
        strands_skipped: Strand files skipped — malformed (including a
            ``strand_id`` that is not the one its endpoints and link
            type derive, or that differs from the file name), or an
            endpoint memory missing; counted and logged (path only,
            never content), like ``skipped_invalid``.
        head: The checkout's HEAD after the fetch (``git rev-parse
            HEAD``), or ``None`` on an unborn branch.
        state_saved: The sync state file was written.
    """

    read: int = 0
    skipped_invalid: int = 0
    unreadable: int = 0
    forgotten: int = 0
    imported: int = 0
    skipped_dupes: int = 0
    embedded: int = 0
    indexed: int = 0
    acknowledged: int = 0
    strands_imported: int = 0
    strands_skipped: int = 0
    head: str | None = None
    state_saved: bool = False


def _encode_ndjson(
    topic_records: list[dict[str, Any]], memory_records: list[dict[str, Any]]
) -> bytes:
    """Encode the pull's import NDJSON: preset header line, then records.

    The header carries the **local** embedding preset from
    :func:`mem_core.config.get_settings`'s ``active`` — note the header
    key is ``window`` while the preset field is ``window_tokens``; a
    mismatch throws ``ExchangeModelMismatchError`` inside ``import_``,
    and with ``require_matching_model=True`` (the default, kept) that
    check is the guard that the local preset is what it claims.

    Records keep the caller's order — topics first (the foreign-key
    prerequisite for the memory appends), each group sorted for
    determinism — and use the exchange NDJSON form: one compact JSON
    object per line
    (``ensure_ascii=False``, ``separators=(",", ":")``), LF-joined,
    trailing newline.

    Args:
        topic_records: Synthesized topic records (already namespaced).
        memory_records: Rewritten memory records (project → local,
            topic → namespaced).

    Returns:
        The NDJSON bytes for :func:`mem_core.exchange.import_`.
    """
    preset = _config.get_settings().active
    header = {
        "format": _FORMAT_MARKER,
        "embedding": {
            "model_id": preset.model_id,
            "dim": preset.dim,
            "window": preset.window_tokens,
        },
    }
    parts: list[str] = [json.dumps(header, ensure_ascii=False, separators=(",", ":"))]
    for record in [*topic_records, *memory_records]:
        parts.append(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
    return ("\n".join(parts) + "\n").encode("utf-8")


async def _read_head(git: _CheckoutGit) -> str | None:
    """Return the checkout's HEAD, or ``None`` when there is no commit.

    ``git rev-parse HEAD`` fails on an unborn branch — an empty remote
    or a first clone with no commits — and pull leaves
    ``last_synced_commit`` unset rather than crashing: the next run
    simply reads all files again (``changed_paths(None)``).  Any other
    failure is logged with its stderr tail and reported as ``None``
    too — the safe fallback, since the next run re-reads everything.
    """
    returncode, stdout, stderr = await git.raw("rev-parse", ["rev-parse", "HEAD"])
    if returncode != 0:
        _LOG.warning(
            "pull: cannot read HEAD (%s) — recording no synced commit",
            _stderr_tail(stderr),
        )
        return None
    return stdout.strip()


_MEMORY_FILE_NAME = re.compile(r"[0-9a-f]{64}\.md")
"""The memory-file name rule: ``<64 lowercase hex>.md`` — the file
name is the memory id (plan v3 §2), so a bare deletion in git names
its memory without reading the old blob."""

_STRANDS_ROOT = "strands"
"""The strand-records root — ``strands/<strand_id>.json`` (plan v3 §2)."""

_STRAND_FILE_NAME = re.compile(r"[0-9a-f]{64}\.json")
"""The strand-file name rule: ``<64 lowercase hex>.json`` directly
under the ``strands/`` root — recognised by shape, never by name
alone (a topic folder may carry the same name as the root)."""


def _deleted_memory_id(path: str) -> str | None:
    """The memory id a deleted path names, or ``None``.

    Plan v3 §3: the file name is the id, so a ``D`` path whose file
    name is ``<64 hex>.md`` names its memory — the deletion rule
    (segment 7) applies to that id and nothing else.  Any other deleted
    path (a judgment, a strand file, a foreign-named file) is ``None``
    and is never a deletion order.
    """
    name = path.rsplit("/", 1)[-1]
    if _MEMORY_FILE_NAME.fullmatch(name) is None:
        return None
    return name.removesuffix(".md")


def _is_strand_file(path: str) -> bool:
    """Whether a changed path is a strand record: ``strands/<64 hex>.json``.

    Fixed roots are recognised by shape, not by name (plan v3 §2): a
    ``<64 hex>.json`` file directly under the ``strands/`` root is a
    strand record, and a ``*.md`` file anywhere — including under a
    topic folder named ``strands`` — is a memory file.  A path under
    the root with any other name is left to the memory-file pass,
    which leaves non-memory files alone and never counts them.
    """
    segments = path.split("/")
    if len(segments) != 2 or segments[0] != _STRANDS_ROOT:
        return False
    return _STRAND_FILE_NAME.fullmatch(segments[1]) is not None


def _strand_file_id(path: str) -> str:
    """The strand id a strand-record path names.

    ``strands/<strand_id>.json`` — the file name is the strand id, the
    rule the push writes by; only a strand path (see
    :func:`_is_strand_file`) reaches here.
    """
    return path.split("/", 1)[1].removesuffix(".json")


async def run_pull(
    store: PullStore,
    outbox: Outbox,
    transport: ClusterTransport,
    cluster: ClusterConfig,
    *,
    cluster_name: str,
    checkout: Path,
    provider: EmbeddingProvider,
    vector_index: VectorIndex,
    now: str | None = None,
    git: str = "git",
    timeout: float = _GIT_TIMEOUT,
) -> PullReport:
    """Run one pull cycle (plan §3.4:3, §3.9) and return its report.

    The cycle: fast-forward the checkout, list the changed paths since
    the recorded sync state (a first sync reads all), collect the ids
    of every added and modified memory file and apply the deletion
    rule (a ``D`` that names an id the batch keeps, or that the
    checkout still indexes, is a move or a removed copy and is
    skipped; every other ``D`` names its memory through the file name
    and forgets it), read and decode the memory files
    (invalid ones skipped and counted, the rest still import), rewrite
    each record into the local scope (project →
    ``cluster.local_project``, topic → ``<cluster_name>:<topic_id>``),
    synthesize a topic record per namespaced topic, import through
    :func:`mem_core.exchange.import_` (offloaded with
    :func:`asyncio.to_thread` — it is sync), embed every valid text in
    ONE provider call, write the vectors inside ``store.tx()`` and
    index them after the commit, acknowledge every fed id, import the
    strand files after the memories (a malformed record — including an
    id that is not the one its endpoints derive — or a strand whose
    endpoint memory is missing is skipped and counted), and record
    the checkout's HEAD as synced.  See the module docstring for the
    full cycle and its decisions.

    Pull writes nothing to the worktree, commits nothing and never
    pushes.  The caller must have opened the checkout
    (:meth:`~mem_core.ports.ClusterTransport.open`) — the cycle assumes
    ``.git`` is present and never clones itself, the same precondition
    ``run_push`` states.

    Args:
        store: The local memory store (import target, embed writer and
            deletion-rule applier).
        outbox: The sync outbox — acknowledge the rows the import and
            embed steps recorded.
        transport: The cluster git transport (fetch + changed paths).
        cluster: The cluster configuration; ``local_project`` is the
            scope pulled memories land in.  The cluster NAME is not a
            config field — it comes from ``cluster_name``.
        cluster_name: The cluster's dict key in ``settings.sync.clusters``
            (the engine iterates the mapping); it namespaces the
            imported topic ids as ``<cluster_name>:<topic_id>``.
        checkout: The cluster checkout directory; the sync state file
            lives beside it (``<checkout>.sync.json``).
        provider: The local embedding provider — one ``embed`` call
            covers every valid text in the run.
        vector_index: The vector index to ``index_memory`` into, so
            pulled memories are searchable without a re-embed run.
            ``index_memory`` is called duck-typed, the way ``Storer``
            calls it — it stays off the port (parked).
        now: ISO-8601 timestamp for ``last_run``; defaults to the
            current UTC time (the sync package's only clock read).
        git: Git executable for the engine's own HEAD read — ``"git"``
            by default; tests may point it at a fake executable.
        timeout: Per-command timeout, in seconds.

    Returns:
        The :class:`PullReport` — counts and ids only.
    """
    await transport.fetch_fast_forward()
    previous = load(checkout)
    changes = await transport.changed_paths(previous.last_synced_commit)
    engine_git = _CheckoutGit(checkout, git=git, timeout=timeout)
    head = await _read_head(engine_git)

    local_project = cluster.local_project
    memory_records: list[dict[str, Any]] = []
    topic_ids: set[str] = set()
    # memory_id -> text, deduplicated keeping the latter (the cluster
    # scan's duplicate rule); the embed batch and the ack cover each
    # unique id exactly once.
    by_id: dict[str, str] = {}
    read = 0
    skipped_invalid = 0
    unreadable = 0
    forgotten = 0

    # The deletion rule needs the ids of every added and modified
    # memory file BEFORE any forget runs, so a move (a ``D`` of the
    # old path and an ``A`` of the new path for one id, always two
    # paths under ``--no-renames``) is never mistaken for a delete:
    # the ``D`` candidates are collected here and applied after the
    # loop, once ``by_id`` holds every id the batch keeps.
    deletions: list[tuple[str, str]] = []
    # Strand files import after the memories (segment 7b) — a
    # strand's endpoints must be in the store before its row lands.
    strand_paths: list[str] = []

    for status, path in changes:
        if status.startswith("D"):
            memory_id = _deleted_memory_id(path)
            if memory_id is None:
                # Not a memory-file name — a judgment, a strand file,
                # a foreign file: never a deletion order.
                _LOG.debug("pull: ignoring deleted path %s", path)
                continue
            deletions.append((memory_id, path))
            continue
        if _is_strand_file(path):
            strand_paths.append(path)
            continue
        try:
            data = await asyncio.to_thread((checkout / path).read_bytes)
        except OSError as exc:
            _LOG.warning("pull: cannot read changed path %s: %s", path, exc)
            unreadable += 1
            continue
        if not codec.is_memory_file(data):
            # Not a memory file at all (README, notes, binary) — left
            # alone, never counted invalid.
            _LOG.debug("pull: %s is not a memory file — left alone", path)
            continue
        try:
            decoded = codec.decode_memory_file(data)
        except ClusterError as exc:
            # One bad file must not abort the batch: skip, count, log
            # path + error only, never content.
            _LOG.warning("pull: skipping malformed memory file %s: %s", path, exc)
            skipped_invalid += 1
            continue
        read += 1
        namespaced_topic = f"{cluster_name}:{decoded.topic}"
        record = codec.memory_record_from_decoded(decoded)
        # §3.5: one cluster is one local scope on pull, and topics are
        # namespaced per cluster — rewrite BOTH fields so the topic row
        # and the memory reference agree under the foreign key.
        record["project"] = local_project
        record["topic"] = namespaced_topic
        memory_records.append(record)
        topic_ids.add(namespaced_topic)
        duplicate = by_id.get(decoded.memory_id)
        if duplicate is not None:
            _LOG.warning(
                "pull: duplicate memory id %s among changed paths; keeping the latter",
                decoded.memory_id,
            )
        by_id[decoded.memory_id] = decoded.text

    # Deletion rule (plan v3 §3): a ``D`` whose id is among the
    # batch's added/modified ids is a move — skipped; every other
    # ``D`` forgets its memory.  ``store.forget`` is a no-op for an
    # unknown id — absence is the goal state — and never touches the
    # worktree.
    #
    # Checkout-index guard (wave review, finding 5): a memory is
    # deleted when it is absent from the CLUSTER at the end of the
    # pull, not merely from this batch.  A ``D`` whose id the
    # checkout still indexes — a hand-removed duplicate copy, while
    # the memory's own file is unchanged and so not in the batch —
    # is not a departure: its forget would queue a delete row that
    # the next push turns into the removal of the memory's real,
    # still-indexed file.  The index is the header-recognising scan
    # the push uses (``ClusterFiles.scan``), taken once per pull and
    # only when the batch holds a deletion candidate.
    checkout_ids: frozenset[str] = frozenset()
    if deletions:
        checkout_ids = frozenset(
            (await asyncio.to_thread(ClusterFiles(checkout).scan)).by_id
        )
    for memory_id, path in deletions:
        if memory_id in by_id:
            _LOG.debug("pull: move of %s — %s is not a deletion", memory_id, path)
            continue
        if memory_id in checkout_ids:
            _LOG.debug(
                "pull: %s is not a deletion — %s is still in the cluster",
                path,
                memory_id,
            )
            continue
        await store.forget(memory_id)
        forgotten += 1
        _LOG.debug("pull: deleted memory file %s — forgot %s", path, memory_id)

    imported = 0
    skipped_dupes = 0
    if memory_records:
        # Determinism: topics first (the FK prerequisite), each group
        # sorted; import_ processes topics before memories regardless.
        memory_records.sort(key=lambda rec: str(rec["key"]))
        topic_records = [
            # The cluster stores no topic records: pull creates one per
            # imported memory's topic id, under the namespaced id, in
            # local_project.  ``name`` is the topic id — the taxonomy
            # precedent (ensure_topic stores the topic id as the name).
            build_topic_record(namespaced, namespaced, local_project, None, None)
            for namespaced in sorted(topic_ids)
        ]
        data = _encode_ndjson(topic_records, memory_records)
        # import_ is sync — a live event loop raises ExchangeLoopError,
        # so it is offloaded to a thread.
        counts = await asyncio.to_thread(import_, data, store)
        imported = counts["memories"]
        skipped_dupes = counts["memories_skipped"]

    embedded = 0
    indexed = 0
    acknowledged = 0
    if by_id:
        ids = sorted(by_id)
        texts = [by_id[memory_id] for memory_id in ids]
        # ONE embed call for the whole run — the provider batches
        # internally; hand-chunking is not this engine's job.
        embeddings = await provider.embed(texts)
        if len(embeddings) != len(ids):
            # A provider returning fewer (or more) vectors than texts
            # would silently truncate the zip below: the tail memories
            # would keep zero vectors while ``outbox.acknowledge`` dropped
            # their rows — never re-embedded.  Fail the cycle before any
            # write (counts only — never content).
            raise ValueError(
                f"embedding provider returned {len(embeddings)} vectors "
                f"for {len(ids)} texts"
            )
        model_id = await provider.model_id()
        # Model-id updates inside one transaction (the re-embed
        # precedent: a crash mid-batch rolls back cleanly).  The
        # vectors themselves live only in the vector index under
        # single-copy embeddings (plan 2026-12-19 §10) — they are fed
        # to ``index_memory`` after the commit below.
        with store.tx():
            for memory_id in ids:
                await store.update_embedding_model(memory_id, model_id)
                embedded += 1
        # Vector indexing AFTER the commit — index_memory uses its own
        # DB connection; nesting it inside tx() causes SQLite lock
        # contention.  index_memory stays off the VectorIndex port; the
        # duck-typed call mirrors storer.Storer.
        for memory_id, embedding in zip(ids, embeddings):
            await vector_index.index_memory(memory_id, embedding)  # type: ignore[attr-defined]
            indexed += 1
        # The import and embed steps each recorded an outbox row per
        # fed id (append records on the duplicate branch too, and every
        # update_embedding_model records one) — acknowledge them all now
        # the work is durable, so pulled memories are never pushed
        # onward.
        await outbox.acknowledge(ids)
        acknowledged = len(ids)

    # Strands (segment 7b) — after the memories, so a strand whose
    # endpoints arrived in this same batch finds them in the store.
    # A strand whose endpoint memory is missing is skipped, counted
    # and logged (path only); a malformed file is handled the same
    # way as a malformed memory file.  The record's ``strand_id`` must
    # be the id its endpoints and link type derive — the rule the push
    # names the file by (``codec.strand_id_for``, one definition for
    # both sides) — and must equal its file name's id: a record whose
    # id disagrees with either is malformed and is skipped, so the
    # row that lands is the row the file names.  ``add_strand`` is
    # idempotent (INSERT OR IGNORE), so a re-pull is a no-op.
    strands_imported = 0
    strands_skipped = 0
    for path in strand_paths:
        try:
            data = await asyncio.to_thread((checkout / path).read_bytes)
        except OSError as exc:
            _LOG.warning("pull: cannot read strand file %s: %s", path, exc)
            unreadable += 1
            continue
        try:
            strand = codec.decode_strand_record(data)
        except ClusterError as exc:
            _LOG.warning("pull: skipping malformed strand file %s: %s", path, exc)
            strands_skipped += 1
            continue
        derived = codec.strand_id_for(
            strand["source_id"], strand["target_id"], strand["link_type"]
        )
        if strand["strand_id"] != derived or _strand_file_id(path) != derived:
            _LOG.warning(
                "pull: skipping strand file %s — its id does not match its "
                "endpoints and link type",
                path,
            )
            strands_skipped += 1
            continue
        source = await store.find_memory(strand["source_id"])
        target = await store.find_memory(strand["target_id"])
        if source is None or target is None:
            _LOG.warning(
                "pull: skipping strand %s — an endpoint memory is missing", path
            )
            strands_skipped += 1
            continue
        await store.add_strand(
            strand_id=strand["strand_id"],
            source_id=strand["source_id"],
            target_id=strand["target_id"],
            link_type=strand["link_type"],
            weight=strand["weight"],
        )
        strands_imported += 1
        _LOG.debug("pull: imported strand %s", strand["strand_id"])

    stamp = now if now is not None else _utc_now()
    save(
        checkout,
        SyncState(
            last_synced_commit=head,
            last_run=stamp,
            exported_projects=previous.exported_projects,
        ),
    )
    _LOG.debug(
        "pull: synced %s — read %d, imported %d, embedded %d, "
        "forgotten %d, strands %d, acked %d",
        head,
        read,
        imported,
        embedded,
        forgotten,
        strands_imported,
        acknowledged,
    )
    return PullReport(
        read=read,
        skipped_invalid=skipped_invalid,
        unreadable=unreadable,
        forgotten=forgotten,
        imported=imported,
        skipped_dupes=skipped_dupes,
        embedded=embedded,
        indexed=indexed,
        acknowledged=acknowledged,
        strands_imported=strands_imported,
        strands_skipped=strands_skipped,
        head=head,
        state_saved=True,
    )
