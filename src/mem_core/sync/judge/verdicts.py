"""Verdict handling for the duplicate judge (segment 3.19).

Owns everything that happens to a verdict after the judge produced it
(plan §3.7):

* **Judged once** — a memory's verdicts live in the cluster as
  ``judgments/<memory_id>.json``, encoded by
  :func:`~mem_core.sync.codec.encode_judgment`.  The file's existence
  is the judged-once marker: when it is present the memory is not
  re-judged and the existing record is reused.  The codec record holds
  ONE pair (a single ``candidate_id``), so one record is written per
  memory; when the judge returned several verdicts the ``same`` one is
  recorded when there is one, otherwise the first verdict.  The
  records are cluster-shared (outcome-audit gap 2): the push engine
  stages and commits ``judgments/`` whenever the checkout holds files
  (``push._staging_roots``), a pull checks out whatever the remote
  gained — the files are not memory files, so pull leaves them in the
  worktree untouched — and every member's pass reads them through
  :func:`read_judgment`, so judged-once holds across members: a pair
  judged by one member is never re-judged by another.
* **A verdict only links** — a ``same`` verdict writes the judgment
  record and, when the opt-in local strand is enabled, a ``near``
  strand.  Neither ever modifies either memory's text (invariants 1
  and 2): the pass reads memories and writes link artifacts only.
* **Trust boundary** (invariant 7) — candidate content reached the
  judge untrusted; what comes back is parsed against the fixed schema
  (the adapters discard anything else) and is used to record a link
  and nothing more.

The write path mirrors the tombstone precedent set in segment 3.16
(that namespace is gone; the pattern stays): the
file layer's plan jail accepts only memory-file and occurrence shapes
and rejects judgments paths, so judgment files are written directly
into the checkout, atomically (tmp + fsync + ``os.replace``), and
byte-deterministically via the codec — a replay writes identical bytes
and is a no-op.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from mem_core.config import ClusterConfig
from mem_core.ports import (
    DuplicateJudge,
    EmbeddingProvider,
    JudgeVerdict,
    Outbox,
    VectorIndex,
)
from mem_core.sync.codec import decode_judgment, encode_judgment
from mem_core.sync.errors import ClusterFormatError
from mem_core.sync.judge.candidates import CandidateSource, build_candidates

_LOG = logging.getLogger(__name__)

JUDGMENTS_ROOT = "judgments"
"""The cluster namespace root for judgment files (segment 3.19).

A cluster namespace
outside the file layer's write jail, written directly — the precedent
segment 3.16 set for the since-removed tombstone root.  The push engine
stages this root whenever the checkout holds judgment files
(``push._staging_paths`` names this constant — the two sides can
never drift on the layout), and a pull leaves the files in the checkout
(they are not memory files, so ``run_pull`` leaves them alone and the
fast-forward has already checked them out) — a member's judgments reach
the cluster and every member's :func:`read_judgment` reuse sees them
(outcome-audit gap 2; the commit-message count excludes them —
judgments are not plan changes).
"""

NEAR_STRANDS_ENABLED = False
"""Whether a ``same`` verdict turns into a local ``near`` strand.

Off by default (plan §3.7: "Turning a ``same`` verdict into a local
``near`` strand is opt-in").  No settings field exists within this
segment's file list (``config.py`` is out of scope), so the knob is a
module constant — the 3.12-documented-park pattern.  When on, every
``same`` verdict adds a ``near`` strand through the store's idempotent
``add_strand`` with the deterministic exchange strand id, so replays
are no-ops and the strand survives export/import.  The strand is a
link only — never a text change.
"""

MAX_JUDGE_ROWS_PER_PASS = 20
"""How many pending upsert rows one judge pass judges (review fix).

The pass makes ONE judge call per row (each call individually
time-bounded), so an uncapped backlog is an unbounded sequential tail
in the first pass — a large store's first sync would judge every
pending memory back to back.  Rows past the cap are deferred to the
next pass; deferral is free: judging never acks the outbox row (the
push pass acks it), so the next cycle picks up exactly where this one
stopped.  The cap bounds one pass's worst case, not the backlog's
fate.
"""

_TEMP_FILE_PREFIX = ".cluster-tmp-"


def judgment_path(memory_id: str) -> str:
    """The cluster-relative path of one memory's judgment file.

    ``judgments/<memory_id>.json`` — a plain two-segment path the file
    layer's namespace jail deliberately does **not** accept (it only
    jails memory-file and occurrence shapes), which is why the judge
    pass writes judgments itself (the segment-3.16 precedent).

    Args:
        memory_id: The memory the judgment is filed under.

    Returns:
        The cluster-relative POSIX path.

    Raises:
        ClusterFormatError: When the id is not a plain path segment —
            the path is built without the file layer's jail, so the
            segment check happens here (invariant 7).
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
    return f"{JUDGMENTS_ROOT}/{memory_id}.json"


def _atomic_write(path: Path, data: bytes) -> None:
    """Replace ``path`` with ``data`` atomically (cluster.py pattern).

    Tmp file in the target's own directory, flush, fsync, ``os.replace``
    — atomic within a filesystem and Windows-safe (invariant 6).  A
    crash between the tmp write and the replace can leave a
    ``.cluster-tmp-`` file behind; nothing indexes such a leftover and
    the next judgment write for the same id replaces the real file.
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


def read_judgment(checkout: Path, memory_id: str) -> dict[str, Any] | None:
    """The memory's existing judgment record, or ``None`` when absent.

    The judged-once lookup: the judgment file's existence in the
    checkout is the marker.  A present but corrupt file (hand-edited,
    truncated, otherwise undecodable) is treated as ABSENT (review
    fix): the id is re-judged this pass and the corrupt record
    atomically replaced.  The old behaviour — raising — marked the
    judge failed every cycle, so one bad file wedged judgment for
    every memory until a human deleted the file.  The id is logged,
    never the content.

    Args:
        checkout: The cluster checkout directory.
        memory_id: The memory to look up.

    Returns:
        The decoded record (``memory_id``, ``candidate_id``,
        ``verdict``, ``confidence``), or ``None`` when no judgment
        file exists (or the file is corrupt — see above).
    """
    path = checkout / judgment_path(memory_id)
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    try:
        return decode_judgment(data)
    except ClusterFormatError:
        _LOG.warning(
            "judge: judgment file for %s is corrupt — re-judging and replacing it",
            memory_id,
        )
        return None


def write_judgment(
    checkout: Path,
    memory_id: str,
    candidate_id: str,
    verdict: str,
    confidence: float,
) -> bool:
    """Write one judgment record into the checkout, atomically.

    Skipped (returns ``False``) when the file already holds exactly
    these bytes — the codec encoding is byte-deterministic, so replays
    are no-ops.

    Args:
        checkout: The cluster checkout directory.
        memory_id: The memory the record is filed under.
        candidate_id: The candidate the record is about.
        verdict: ``same``, ``related`` or ``distinct``.
        confidence: The judge's confidence in ``[0.0, 1.0]``.

    Returns:
        Whether the file was written.

    Raises:
        ClusterFormatError: For an invalid id, verdict or confidence —
            the codec validates before anything touches the disk.
    """
    data = encode_judgment(memory_id, candidate_id, verdict, confidence)
    path = checkout / judgment_path(memory_id)
    try:
        if path.read_bytes() == data:
            return False
    except FileNotFoundError:
        pass
    _atomic_write(path, data)
    return True


def _near_strand_id(source_id: str, target_id: str) -> str:
    """Deterministic strand id — the exchange ``from:to:type`` recipe.

    ``sha256(f"{source}:{target}:near")`` — the same rule
    :class:`~mem_core.exchange.StrandData` derives, so a strand the
    judge pass adds round-trips through export/import unchanged and a
    replay is an idempotent no-op.
    """
    return hashlib.sha256(f"{source_id}:{target_id}:near".encode()).hexdigest()


class JudgeStore(CandidateSource, Protocol):
    """The store slice the judge pass needs.

    Extends :class:`~mem_core.sync.judge.candidates.CandidateSource`
    (id to memory) with the strand write for the opt-in ``near``
    strand.  Narrow on purpose (the ``PushStore`` precedent): the pass
    reads memories and adds strands — it never writes memory text, so
    nothing wider belongs here.
    """

    async def add_strand(
        self,
        strand_id: str,
        source_id: str,
        target_id: str,
        link_type: str,
        weight: float = 1.0,
    ) -> None:
        """Insert a strand with the store's idempotent guard.

        Args:
            strand_id: Deterministic strand id (see
                :func:`_near_strand_id`).
            source_id: The judged memory's id.
            target_id: The candidate memory's id.
            link_type: ``"near"`` for judge-pass strands.
            weight: Edge weight (default 1.0).
        """
        ...


@dataclass(frozen=True, slots=True)
class JudgePassResult:
    """What one judge pass did — counts only, never content.

    Attributes:
        judged: Memories judged this pass (judge called for them).
        reused: Memories skipped because a judgment file already
            exists — the judged-once reuse.
        skipped: Memories with nothing to judge — no stored memory, no
            embedding, or no candidates above the floor.
        records_written: Judgment files written (or already byte-
            identical).
        strands_added: ``near`` strands added (only possible while
            :data:`NEAR_STRANDS_ENABLED`).
        deferred: Pending upsert rows past
            :data:`MAX_JUDGE_ROWS_PER_PASS` — not judged this pass,
            they resume at the next one (judging never acks rows).
    """

    judged: int = 0
    reused: int = 0
    skipped: int = 0
    records_written: int = 0
    strands_added: int = 0
    deferred: int = 0


class DuplicateJudgePass:
    """The engine's parameterless ``JudgePass`` seam, wired to a judge.

    :class:`~mem_core.ports.DuplicateJudge` is the comparison port
    (memory vs candidates → verdicts), not the sync cycle's seam; this
    adapter captures the pass dependencies at construction and
    implements :class:`~mem_core.sync.engine.JudgePass`'s one method.
    The cycle's failure containment wraps the ``judge()`` **call** —
    construction happens in the caller (segment 3.19 ruling): a judge
    that raises at construction raises to the caller, never silently
    off.

    Per pass, for each pending ``upsert`` outbox row in the cluster's
    projects (up to :data:`MAX_JUDGE_ROWS_PER_PASS` — the rest defer
    to the next pass, review fix):

    1. a judgment file already present → reuse, never re-judge (a
       corrupt file reads as absent and is replaced — review fix);
    2. the memory's stored text comes from the store (a row for a
       memory the store no longer knows is skipped); the query vector
       is the memory's embedding when the store carries one, else the
       content re-embedded through the provider (single-copy
       embeddings, plan 2026-12-19 §10);
    3. bounded candidates via
       :func:`~mem_core.sync.judge.candidates.build_candidates`;
       none → no judge call, nothing recorded (re-checked next pass);
    4. ``judge_duplicates`` runs; the record for the memory is the
       first ``same`` verdict when there is one, else the first
       verdict (the codec holds one pair per memory);
    5. with :data:`NEAR_STRANDS_ENABLED`, every ``same`` verdict adds
       the opt-in local ``near`` strand.  A link, never an edit.

    Logging carries ids and counts only, never memory content (AGENT.md
    security rules).
    """

    def __init__(
        self,
        judge: DuplicateJudge,
        store: JudgeStore,
        outbox: Outbox,
        vector_index: VectorIndex,
        cluster: ClusterConfig,
        checkout: Path,
        provider: EmbeddingProvider,
    ) -> None:
        """Capture the pass dependencies — nothing runs here.

        Args:
            judge: The duplicate judge adapter (fake in tests, the
                OpenAI adapter in production — the caller selects it).
            store: Reads memories, adds the opt-in ``near`` strands.
            outbox: The pending rows to judge — ``upsert`` rows only.
            vector_index: The local vector index for candidates.
            cluster: The cluster config; ``projects`` is the candidate
                scope (coordinator ruling, segment 3.19).
            checkout: The cluster checkout directory; judgment files
                live under ``checkout/judgments/``.
            provider: The embedding provider — single-copy embeddings
                (plan 2026-12-19 §10): the store carries no vectors, so
                the pass re-embeds the memory's content for the
                candidate search (the deterministic re-embed precedent,
                reembed.py).
        """
        self._judge = judge
        self._store = store
        self._outbox = outbox
        self._vector_index = vector_index
        self._cluster = cluster
        self._checkout = checkout
        self._provider = provider

    async def judge(self) -> JudgePassResult:
        """Run the judge pass over the pending outbound memories.

        Returns:
            The :class:`JudgePassResult` counts — the cycle does not
            interpret them (the seam only needs the pass to run without
            raising); any judge error propagates to the cycle's
            containment, which reports the judge as skipped.
        """
        rows = await self._outbox.pending(list(self._cluster.projects))
        # Review fix: cap the pass.  One judge call per row (each
        # individually time-bounded) — an uncapped backlog is an
        # unbounded sequential tail.  Rows past the cap defer to the
        # next pass for free: judging never acks the row (the push
        # pass does), so the next cycle resumes exactly here.
        upserts = [row for row in rows if row.op == "upsert"]
        # (delete rows delete the memory file — the pull-side deletion
        # rule applies them; they are never judged)
        deferred = max(len(upserts) - MAX_JUDGE_ROWS_PER_PASS, 0)
        rows = upserts[:MAX_JUDGE_ROWS_PER_PASS]
        judged = reused = skipped = records_written = strands_added = 0
        for row in rows:
            if read_judgment(self._checkout, row.memory_id) is not None:
                reused += 1  # judged once — the record is reused
                continue
            memory = await self._store.find_memory(row.memory_id)
            if memory is None:
                skipped += 1
                continue
            # Single-copy embeddings (plan §10): the store holds no
            # vectors, so the query vector is re-derived from the
            # verbatim content — the same deterministic embed the write
            # path produced, so the self-hit the exclusion below
            # expects still arrives at score 1.0.
            embedding = (
                memory.embedding or (await self._provider.embed([memory.content]))[0]
            )
            candidates = await build_candidates(
                row.memory_id,
                embedding,
                self._cluster.projects,
                self._vector_index,
                self._store,
            )
            if not candidates:
                skipped += 1
                continue
            verdicts: list[JudgeVerdict] = await self._judge.judge_duplicates(
                row.memory_id, memory.content, candidates
            )
            judged += 1
            record = next(
                (v for v in verdicts if v.label == "same"),
                verdicts[0] if verdicts else None,
            )
            if record is not None:
                write_judgment(
                    self._checkout,
                    row.memory_id,
                    record.candidate_id,
                    record.label,
                    record.confidence,
                )
                records_written += 1
            if NEAR_STRANDS_ENABLED:
                for verdict in verdicts:
                    if verdict.label != "same":
                        continue
                    await self._store.add_strand(
                        _near_strand_id(row.memory_id, verdict.candidate_id),
                        row.memory_id,
                        verdict.candidate_id,
                        "near",
                    )
                    strands_added += 1
        result = JudgePassResult(
            judged=judged,
            reused=reused,
            skipped=skipped,
            records_written=records_written,
            strands_added=strands_added,
            deferred=deferred,
        )
        _LOG.debug(
            "judge pass: judged %d reused %d skipped %d records %d strands %d "
            "deferred %d",
            result.judged,
            result.reused,
            result.skipped,
            result.records_written,
            result.strands_added,
            result.deferred,
        )
        return result
