"""The sync cycle — the single core entry (plan §3.4, segment 3.10).

One cycle composes the three steps the plan names, in order
(§3.4:3): **pull** (:func:`mem_core.sync.pull.run_pull`), the
**judge** pass (Stage J — a no-op while it is off) and **push**
(:func:`mem_core.sync.push.run_push`).  :func:`run_cycle` is the core
function the CLI (3.11) and any future MCP tool call invoke (AGENT.md
invariants 4 and 5): it holds no transport of its own, imports no UI
package, and every write it causes goes through the pull/push core
paths.

Cycle decisions, recorded for the review:

* **Order** — pull before push.  Pull imports what the remote gained
  and acknowledges the rows it records, so pulled memories never
  propagate onward (§3.5); push then builds its plan from what
  remains.  A diverged checkout — ``run_pull``'s fast-forward raising
  :class:`~mem_core.sync.git_cluster.DivergedError` — is recovered here,
  before the push step: the engine takes the remote tree (the same
  fetch + ``reset --hard`` recovery the push replay uses, safe because
  every local write is an idempotent upsert the pure plan re-derives
  from the store) and retries the pull once (§3.4:4).  Without this,
  the fetch refusal would wedge the cycle permanently — the push
  replay's reset would never run.  A rejected *push* stays the replay's
  concern inside ``run_push``.
* **State** — ``run_pull`` and ``run_push`` each write the checkout's
  sync state themselves; the engine adds no third state write.
* **Strands** — the push plan reads the store's strands
  (:meth:`~mem_core.sync.push.PushStore.list_strands`) and writes one
  strand file per covered strand (segment 5b); pull reads changed
  ``strands/`` files back after the memories and counts them in its
  report (``strands_imported`` / ``strands_skipped``, segment 7b).
  The reports count no tombstones — deletion is final (plan v3 §2):
  a memory file that leaves the cluster is a delete order the pull
  applies through ``store.forget``.
* **Judge seam** — the judge is injected; ``judge=None`` (the default)
  is Stage J off: the seam is a no-op and the report says so.  Segment
  3.19 plugs the duplicate judge in here — :func:`build_judge_pass`
  below builds the pass from a :class:`~mem_core.ports.DuplicateJudge`
  and its dependencies (the CLI wires it in a later segment; ``run_cycle``
  itself keeps its no-settings rule).  A judge that raises never
  fails the cycle: the error is logged (message only — the error
  family carries ids and counts, never content) and the cycle
  completes with the judge reported as ``"failed"`` (3.19's
  requirement).  The seam sits between pull and push (§3.4:2).
* **Dry-run** — ``dry_run=True`` builds the push plan and stops
  (§3.6 "prints the plan and stops"): the checkout is opened and
  refreshed from the remote (a read-side refresh — the plan must
  reflect the remote), then
  :func:`mem_core.sync.push.build_push_plan` runs read-only.  An
  absent checkout is a precondition error, never a clone (review
  fix): a dry-run writes nothing, and a clone is a write.  Nothing
  is imported, acknowledged, committed, pushed or state-written, and
  the judge does not run.  The report carries plan counts only.
* **Bootstrap** — ``ClusterFiles.bootstrap()`` runs inside
  :func:`~mem_core.sync.push.run_push` (outcome audit gap 3): a first
  push into an empty cluster leaves ``cluster.json`` and
  ``.gitattributes`` behind, and the push engine stages them through
  its root-level staging entries.  The engine itself still never
  calls it — the dry-run path builds the plan read-only, and a
  dry-run writes nothing.
* **Errors** — transport and record errors propagate to the caller:
  the loop (``mem_core.sync.loop``) isolates them per cluster and backs
  off; the CLI surfaces them.  The engine retries nothing beyond the
  divergence recovery above and the push replay already inside
  ``run_push``.

Logging carries ids, counts and paths only, never memory content
(AGENT.md security rules).  No git or subprocess calls of its own live
here (invariant 6) — the transport and the push engine own those.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from mem_core.config import ClusterConfig
from mem_core.ports import (
    ClusterTransport,
    DuplicateJudge,
    EmbeddingProvider,
    Outbox,
    VectorIndex,
)
from mem_core.sync.cluster import ClusterFiles
from mem_core.sync.errors import ClusterError
from mem_core.sync.git_cluster import DivergedError
from mem_core.sync.judge.verdicts import DuplicateJudgePass, JudgeStore
from mem_core.sync.pull import PullReport, PullStore, run_pull
from mem_core.sync.push import (
    _GIT_TIMEOUT,
    PushReport,
    PushStore,
    _CheckoutGit,
    _take_remote_tree,
    build_push_plan,
    run_push,
)

_LOG = logging.getLogger(__name__)


class CycleStore(PullStore, PushStore, Protocol):
    """Structural union of the pull and push store protocols.

    The cycle writes through the pull side (import, embed, ``tx``) and
    reads through the push side (``list_memories``, ``list_strands``);
    one store satisfies both —
    :class:`~mem_core.storage.relational_store.RelationalStore` does
    so structurally, and nothing here imports the concrete store.
    """


class JudgePass(Protocol):
    """The judge seam — Stage J's pass (segments 3.17 and 3.19).

    One async method, called between pull and push (§3.4:2).  The
    return value is not interpreted here — 3.19 defines what the judge
    produces; the cycle only needs to know it ran and did not raise.
    """

    async def judge(self) -> Any:
        """Run the judge pass.

        Returns:
            Whatever the judge produces — ignored by the cycle.
        """
        ...


def build_judge_pass(
    *,
    judge: DuplicateJudge,
    store: JudgeStore,
    outbox: Outbox,
    vector_index: VectorIndex,
    cluster: ClusterConfig,
    checkout: Path,
    provider: EmbeddingProvider,
) -> JudgePass:
    """Build the Stage J judge pass for one cluster (segment 3.19's hook).

    The mechanical hook segment 3.19 owes the engine: the first
    legitimate import of the judge package from outside it (the source
    scan in ``test_judge.py`` allows exactly this line).  The builder
    is thin on purpose — it takes the judge adapter and the pass's
    dependencies as arguments and reads no settings (the 3.10 rule
    stands); the CLI wiring that selects the adapter from
    ``sync.judge`` config is a later segment.

    Construction happens here, in the caller's context: a judge that
    fails at construction (e.g. an unconfigured preset raising in its
    adapter) raises to the caller and is NOT contained by
    :func:`_run_judge` — only ``judge()`` call-time failures are,
    reported as ``judge_status == "failed"``.

    Args:
        judge: The duplicate judge adapter — the caller selects it.
        store: Reads memories and adds the opt-in ``near`` strands.
        outbox: The pending rows to judge.
        vector_index: The local vector index for candidates.
        cluster: The cluster config; ``projects`` is the candidate scope.
        checkout: The cluster checkout directory; judgment files live
            under ``checkout/judgments/``.

    Returns:
        The judge pass for :func:`run_cycle`'s ``judge`` parameter.
    """
    return DuplicateJudgePass(
        judge, store, outbox, vector_index, cluster, checkout, provider
    )


@dataclass(frozen=True, slots=True)
class CycleReport:
    """What one sync cycle did — counts only, never content.

    Attributes:
        dry_run: The cycle was a dry-run — the push plan was built and
            nothing was written (no pull, no judge, no push).
        pull: The pull report, or ``None`` on a dry-run.
        push: The push report, or ``None`` on a dry-run.
        judge_status: ``"off"`` — no judge configured (Stage J off,
            the default); ``"ok"`` — the judge ran; ``"failed"`` — the
            judge raised and the cycle completed anyway (3.19: the
            judge is then reported as not having run).
        planned_changes: Dry-run only — memory-file changes the push
            plan holds.
        planned_ack_rows: Dry-run only — outbox rows the plan would
            acknowledge after a successful push.
        planned_stray_rows: Dry-run only — outbox rows the plan drops
            as strays.
    """

    dry_run: bool = False
    pull: PullReport | None = None
    push: PushReport | None = None
    judge_status: Literal["off", "ok", "failed"] = "off"
    planned_changes: int = 0
    planned_ack_rows: int = 0
    planned_stray_rows: int = 0


async def _run_judge(judge: JudgePass | None) -> Literal["off", "ok", "failed"]:
    """Run the judge seam, isolating any failure (3.19's hook rule).

    Args:
        judge: The injected judge pass, or ``None`` when Stage J is
            off — the seam is then a no-op.

    Returns:
        ``"off"`` when no judge is configured, ``"ok"`` when the judge
        ran, ``"failed"`` when it raised.  A judge exception is logged
        (message only) and never propagates: the cycle completes.
    """
    if judge is None:
        _LOG.debug("cycle: no judge configured — Stage J off, seam is a no-op")
        return "off"
    try:
        await judge.judge()
    except Exception as exc:
        _LOG.warning(
            "cycle: judge failed — cycle continues, judge reported as skipped: %s",
            exc,
        )
        return "failed"
    return "ok"


async def run_cycle(
    store: CycleStore,
    outbox: Outbox,
    transport: ClusterTransport,
    files: ClusterFiles,
    cluster: ClusterConfig,
    *,
    cluster_name: str,
    checkout: Path,
    provider: EmbeddingProvider,
    vector_index: VectorIndex,
    source_paths: bool,
    dry_run: bool = False,
    allow_holdbacks: bool = False,
    judge: JudgePass | None = None,
    now: str | None = None,
    git: str = "git",
    timeout: float = _GIT_TIMEOUT,
) -> CycleReport:
    """Run one sync cycle for one cluster (plan §3.4, §3.6, segment 3.10).

    The cycle: open the checkout (:meth:`~mem_core.ports.ClusterTransport.open`
    clones when absent), **pull** (:func:`~mem_core.sync.pull.run_pull`),
    run the **judge** seam (:class:`JudgePass`, a no-op while Stage J is
    off; a judge error never fails the cycle — 3.19's hook), then
    **push** (:func:`~mem_core.sync.push.run_push`).  Pull runs before
    push so pulled rows are acknowledged before the push plan is built
    (§3.5: pulls never propagate onward).  Both callees write the
    checkout's sync state themselves — the engine adds no third write.

    ``dry_run=True`` takes the §3.6 path instead: open, refresh the
    checkout from the remote, build the push plan read-only
    (:func:`~mem_core.sync.push.build_push_plan`) and return its
    counts.  An absent checkout raises :class:`ClusterError` instead
    of being cloned (review fix — a dry-run writes nothing, and a
    clone is a write).  Nothing is imported, acknowledged, committed,
    pushed or state-written, and the judge does not run — the report
    is ``dry_run=True`` with the plan counts and ``pull``/``push``
    ``None``.

    This is the single core entry the CLI and any future MCP tool call
    invoke (invariants 4 and 5): it takes everything it needs as
    arguments — no settings read, no wiring, no UI imports.  The cluster
    name is the ``settings.sync.clusters`` dict key, passed explicitly
    as ``cluster_name`` (never conflated with ``local_project``); the
    checkout location is the caller's convention (3.11 owns it,
    invariant 6 — platformdirs).

    Args:
        store: The local memory store (import target, embed writer and
            the push plan's memory and strand source).
        outbox: The sync outbox — pull acknowledges imported rows,
            push acknowledges pushed rows.
        transport: The cluster git transport for this cluster's remote.
        files: The cluster checkout's file layer (:class:`ClusterFiles`).
        cluster: The cluster configuration (branch, projects, scopes).
        cluster_name: The cluster's dict key in ``settings.sync.clusters``;
            namespaces pulled topic ids as ``<cluster_name>:<topic_id>``.
        checkout: The cluster checkout directory; the sync state file
            lives beside it (``<checkout>.sync.json``).
        provider: The local embedding provider — pull's one embed call.
        vector_index: The vector index pull's ``index_memory`` targets
            (duck-typed, the ``Storer`` precedent).
        source_paths: Share provenance URIs verbatim or minimised
            (``settings.sync.source_paths``).
        dry_run: Build the push plan and write nothing (§3.6).
        allow_holdbacks: Override — push memories the export guard
            would hold back (segment 3.21).
        judge: The judge seam (Stage J); ``None`` keeps it a no-op.
            Segment 3.19 plugs the duplicate judge in here.
        now: ISO-8601 timestamp for ``last_run``; defaults to the
            current UTC time (the sync package's only clock read).
        git: Git executable for the callees' own git plumbing.
        timeout: Per-command timeout, in seconds.

    Returns:
        The :class:`CycleReport` — counts only.

    Raises:
        Exception: Whatever the transport or the callees raise (typed
            git errors, :class:`~mem_core.sync.errors.ClusterError`) —
            the caller isolates per cluster (the loop backs off; the CLI
            surfaces the error).  A diverged checkout is recovered here
            (remote-tree reset + one pull retry); only a second failure
            propagates.  The judge is the one step whose failures are
            contained here.
    """
    if dry_run and not (checkout / ".git").exists():
        # Review fix: a dry-run never CLONES.  ``transport.open()``
        # materialises an absent checkout (a full cluster copy on
        # disk), which is exactly what §3.6's "nothing is written"
        # forbids — an absent checkout is a precondition error.
        raise ClusterError(
            f"dry-run requires an existing checkout at {checkout} — "
            "run a real sync first (it clones the remote)"
        )

    await transport.open()

    if dry_run:
        # §3.6: print the plan and stop.  The remote refresh is a
        # read-side update of the checkout so the plan reflects it;
        # build_push_plan is read-only (no apply, no ack, no state) —
        # the delete rows it plans (file removals) are counted here,
        # never executed (removal is the push cycle's job).
        await transport.fetch_fast_forward()
        plan = await build_push_plan(
            store,
            outbox,
            files,
            cluster,
            source_paths=source_paths,
            allow_holdbacks=allow_holdbacks,
        )
        _LOG.debug(
            "cycle dry-run: %d changes, %d ack rows, %d stray rows planned",
            len(plan.changes),
            len(plan.ack_ids),
            len(plan.stray_ids),
        )
        return CycleReport(
            dry_run=True,
            planned_changes=len(plan.changes),
            planned_ack_rows=len(plan.ack_ids),
            planned_stray_rows=len(plan.stray_ids),
        )

    async def _pull() -> PullReport:
        return await run_pull(
            store,
            outbox,
            transport,
            cluster,
            cluster_name=cluster_name,
            checkout=checkout,
            provider=provider,
            vector_index=vector_index,
            now=now,
            git=git,
            timeout=timeout,
        )

    try:
        pull_report = await _pull()
    except DivergedError:
        # §3.4:4 recovery, lifted from the push replay (review fix):
        # a diverged checkout used to wedge the cycle permanently —
        # the fetch refusal raised here before run_push's reset ever
        # ran.  Take the remote tree (fetch + ``reset --hard``, the
        # replay's own recovery — safe because every local write is an
        # idempotent upsert the pure plan re-derives from the store)
        # and retry the pull once; a second failure propagates and the
        # loop backs off.
        _LOG.warning(
            "cycle: cluster %s — checkout diverged from origin/%s; "
            "resetting onto the remote tree and retrying the pull",
            cluster_name,
            cluster.branch,
        )
        engine_git = _CheckoutGit(checkout, git=git, timeout=timeout)
        await _take_remote_tree(engine_git, cluster.branch)
        pull_report = await _pull()
    judge_status = await _run_judge(judge)
    push_report = await run_push(
        store,
        outbox,
        files,
        transport,
        cluster,
        checkout=checkout,
        source_paths=source_paths,
        allow_holdbacks=allow_holdbacks,
        now=now,
        git=git,
        timeout=timeout,
    )
    _LOG.debug(
        "cycle: cluster %s — pull read %d imported %d; push noop=%s pushed=%s "
        "acked=%d; judge %s",
        cluster_name,
        pull_report.read,
        pull_report.imported,
        push_report.noop,
        push_report.pushed,
        push_report.acknowledged,
        judge_status,
    )
    return CycleReport(pull=pull_report, push=push_report, judge_status=judge_status)
