"""Pull — importing palace changes into the local store (segment 3.9).

The pull step of one sync cycle (plan §3.4:3, §3.9) is the mirror of
the push step: it reads the palace checkout the transport has
fast-forwarded and imports what moved into the local store, so a
pulled memory is searchable on every leg without a re-embed run.

The cycle (:func:`run_pull`), shaped after :func:`mem_core.sync.push.run_push`:

* **Fetch** — ``transport.fetch_fast_forward()``; a diverged checkout
  fails here and that failure is the push replay's problem (§3.4), not
  pull's.
* **Changed paths** — ``transport.changed_paths(since)`` where *since*
  is the sync state's ``last_synced_commit``: ``None`` on a first sync
  reports every tracked file (all read), otherwise the incremental
  ``<since>..HEAD`` diff.  A ``D`` status (file deleted in the palace)
  is skipped — tombstone application is the Delete stage (3.16), not
  this segment.  A rename/copy reports its destination only; the
  working tree at that path is the source of truth.
* **Read + decode** — each changed path is read from the checkout and
  recognised by header (:func:`mem_core.sync.codec.is_memory_file`),
  never by name: a README or notes file is left alone and never
  counted.  A recognised memory file that fails to decode
  (:func:`mem_core.sync.codec.decode_memory_file`, any
  :class:`~mem_core.sync.errors.PalaceError`) is skipped, counted and
  logged (path and error only, never content) — one bad file never
  aborts the batch, "the rest still import" (mirroring
  :meth:`mem_core.sync.palace.PalaceFiles.scan`).
* **Rewrite + import** — each decoded file becomes an exchange record
  (:func:`mem_core.sync.codec.memory_record_from_decoded`) with its
  ``project`` rewritten to ``palace.local_project`` (§3.5: one palace is
  one local scope on pull — otherwise rows carry the exporter's wing
  project, which is in the push set) and its ``topic`` rewritten to the
  namespaced ``<palace>:<topic_id>`` (§3.5:305).  The palace stores no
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
* **Embed + index** — import stores zero-vector placeholders for
  records without an embedding, so pull embeds every valid decoded text
  in ONE :meth:`~mem_core.ports.EmbeddingProvider.embed` call (the
  provider batches internally; the batch covers all texts, including
  ids the import skipped as duplicates — the ``update_embedding``
  writes are idempotent and heal zero vectors left by a crashed
  earlier pull), writes each vector with
  :meth:`RelationalStore.update_embedding` inside ``store.tx()``, then
  calls ``index_memory`` AFTER the commit — a separate connection, so
  no SQLite lock contention (the re-embed precedent).  ``index_memory``
  stays off the :class:`~mem_core.ports.VectorIndex` port and is called
  duck-typed the way :class:`mem_core.storer.Storer` calls it; widening
  the port is parked.  Without this step the vector leg stays blind
  (``vector_leg_blind: 1``) until a re-embed run.
* **Acknowledge** — the store's write sites record an outbox row per
  fed memory (``append`` records even on the duplicate/conflict branch,
  and every ``update_embedding`` records one), so every fed id gets a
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
checkout (:meth:`~mem_core.ports.PalaceTransport.open`) — the same
precondition ``run_push`` states — and never clones itself.  The palace
name is NOT part of :class:`~mem_core.config.PalaceConfig`; the engine
(3.10) iterates ``settings.sync.palaces`` and passes the dict key
explicitly as ``palace_name`` (it defaults to ``local_project`` but can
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from mem_core import config as _config
from mem_core.config import PalaceConfig
from mem_core.exchange import ExchangeStore, build_topic_record, import_
from mem_core.ports import EmbeddingProvider, Outbox, PalaceTransport, VectorIndex
from mem_core.sync import codec
from mem_core.sync.errors import PalaceError
from mem_core.sync.git_palace import _stderr_tail
from mem_core.sync.push import _GIT_TIMEOUT, _CheckoutGit, _utc_now
from mem_core.sync.state import SyncState, load, save

_LOG = logging.getLogger(__name__)

_FORMAT_MARKER = "mem-core-export/1"
"""The only exchange format ``import_`` accepts (exchange.py header gate)."""


class PullStore(ExchangeStore, Protocol):
    """Narrow structural protocol for the store the pull cycle writes.

    Extends :class:`mem_core.exchange.ExchangeStore` — the protocol
    ``import_`` writes through — with the two members the embed step
    needs: ``update_embedding`` replaces the zero-vector placeholder,
    and ``tx`` groups those updates in one transaction (the re-embed
    precedent).  :class:`~mem_core.storage.relational_store.RelationalStore`
    satisfies it structurally; nothing imports the concrete store.
    """

    async def update_embedding(
        self, memory_id: str, embedding: list[float], embedding_model_id: str
    ) -> None:
        """Replace a memory's embedding vector and model identifier.

        Args:
            memory_id: The memory whose vector changes.
            embedding: The new dense vector.
            embedding_model_id: Which model produced it.
        """
        ...

    def tx(self) -> contextlib.AbstractContextManager[PullStore]:
        """Transaction context manager grouping the embed writes.

        Returns:
            A context manager committing on success, rolling back on
            exception.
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
        imported: New memories inserted by ``import_`` (the counts diff,
            not ids — pull tracks the ids it fed in).
        skipped_dupes: Memories the import skipped as duplicates
            (already present under the same content-derived id).
        embedded: Vectors written via ``update_embedding`` — one per
            unique fed id, including duplicate-skipped ones (an
            idempotent update that heals zero vectors from a crashed
            earlier pull).
        indexed: ``index_memory`` calls after the store commit.
        acknowledged: Outbox rows dropped after the work was durable —
            every fed id, so pulled memories are never pushed onward.
        head: The checkout's HEAD after the fetch (``git rev-parse
            HEAD``), or ``None`` on an unborn branch.
        state_saved: The sync state file was written.
    """

    read: int = 0
    skipped_invalid: int = 0
    unreadable: int = 0
    imported: int = 0
    skipped_dupes: int = 0
    embedded: int = 0
    indexed: int = 0
    acknowledged: int = 0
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


async def run_pull(
    store: PullStore,
    outbox: Outbox,
    transport: PalaceTransport,
    palace: PalaceConfig,
    *,
    palace_name: str,
    checkout: Path,
    provider: EmbeddingProvider,
    vector_index: VectorIndex,
    now: str | None = None,
    git: str = "git",
    timeout: float = _GIT_TIMEOUT,
) -> PullReport:
    """Run one pull cycle (plan §3.4:3, §3.9) and return its report.

    The cycle: fast-forward the checkout, list the changed paths since
    the recorded sync state (a first sync reads all), read and decode
    the memory files (invalid ones skipped and counted, the rest still
    import), rewrite each record into the local scope (project →
    ``palace.local_project``, topic → ``<palace_name>:<topic_id>``),
    synthesize a topic record per namespaced topic, import through
    :func:`mem_core.exchange.import_` (offloaded with
    :func:`asyncio.to_thread` — it is sync), embed every valid text in
    ONE provider call, write the vectors inside ``store.tx()`` and
    index them after the commit, acknowledge every fed id, and record
    the checkout's HEAD as synced.  See the module docstring for the
    full cycle and its decisions.

    Pull writes nothing to the worktree, commits nothing and never
    pushes.  The caller must have opened the checkout
    (:meth:`~mem_core.ports.PalaceTransport.open`) — the cycle assumes
    ``.git`` is present and never clones itself, the same precondition
    ``run_push`` states.

    Args:
        store: The local memory store (import target and embed writer).
        outbox: The sync outbox — acknowledge the rows the import and
            embed steps recorded.
        transport: The palace git transport (fetch + changed paths).
        palace: The palace configuration; ``local_project`` is the
            scope pulled memories land in.  The palace NAME is not a
            config field — it comes from ``palace_name``.
        palace_name: The palace's dict key in ``settings.sync.palaces``
            (the engine iterates the mapping); it namespaces the
            imported topic ids as ``<palace_name>:<topic_id>``.
        checkout: The palace checkout directory; the sync state file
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

    local_project = palace.local_project
    memory_records: list[dict[str, Any]] = []
    topic_ids: set[str] = set()
    # memory_id -> text, deduplicated keeping the latter (the palace
    # scan's duplicate rule); the embed batch and the ack cover each
    # unique id exactly once.
    by_id: dict[str, str] = {}
    read = 0
    skipped_invalid = 0
    unreadable = 0

    for status, path in changes:
        if status.startswith("D"):
            # Deleted in the palace — tombstone application is the
            # Delete stage (3.16), not pull.
            _LOG.debug("pull: skipping deleted path %s (tombstones are 3.16)", path)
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
        except PalaceError as exc:
            # One bad file must not abort the batch: skip, count, log
            # path + error only, never content.
            _LOG.warning("pull: skipping malformed memory file %s: %s", path, exc)
            skipped_invalid += 1
            continue
        read += 1
        namespaced_topic = f"{palace_name}:{decoded.topic}"
        record = codec.memory_record_from_decoded(decoded)
        # §3.5: one palace is one local scope on pull, and topics are
        # namespaced per palace — rewrite BOTH fields so the topic row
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

    imported = 0
    skipped_dupes = 0
    if memory_records:
        # Determinism: topics first (the FK prerequisite), each group
        # sorted; import_ processes topics before memories regardless.
        memory_records.sort(key=lambda rec: str(rec["key"]))
        topic_records = [
            # The palace stores no topic records: pull creates one per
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
        model_id = await provider.model_id()
        # Store updates inside one transaction (the re-embed precedent:
        # a crash mid-batch rolls back cleanly, no dim-mixed state).
        with store.tx():
            for memory_id, embedding in zip(ids, embeddings):
                await store.update_embedding(memory_id, embedding, model_id)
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
        # update_embedding records one) — acknowledge them all now that
        # the work is durable, so pulled memories are never pushed
        # onward.
        await outbox.acknowledge(ids)
        acknowledged = len(ids)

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
        "pull: synced %s — read %d, imported %d, embedded %d, acked %d",
        head,
        read,
        imported,
        embedded,
        acknowledged,
    )
    return PullReport(
        read=read,
        skipped_invalid=skipped_invalid,
        unreadable=unreadable,
        imported=imported,
        skipped_dupes=skipped_dupes,
        embedded=embedded,
        indexed=indexed,
        acknowledged=acknowledged,
        head=head,
        state_saved=True,
    )
