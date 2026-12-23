"""mem_cli — thin typer CLI for the mem-core memory system.

No business logic. Every command constructs core adapters from
the same wiring function and calls ``mem_core`` functions.

Commands: ingest, recall, status, forget, sync, sync-status, re-embed,
export, import, version.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import platformdirs
import typer

from mem_core import __version__ as __version__
from mem_core.config import ClusterConfig, get_settings
from mem_core.embedding.factory import build_embedding_provider
from mem_core.embedding.fake_provider import FakeEmbedder
from mem_core.fusion.rrf_fusion import RRFFusionPolicy
from mem_core.ports import EmbeddingProvider
from mem_core.reembed import ReEmbedResult
from mem_core.reembed import run as reembed_run
from mem_core.search import LocalSearch
from mem_core.source.source_pi import PiSessionSource
from mem_core.storage.outbox_sqlite import SQLiteOutbox
from mem_core.storage.relational_store import RelationalStore
from mem_core.storer import Storer
from mem_core.sync.cluster import ClusterFiles
from mem_core.sync.engine import CycleReport, build_judge_pass, run_cycle
from mem_core.sync.git_cluster import GitClusterTransport
from mem_core.sync.loop import parse_interval, run_loop
from mem_core.sync.state import load as load_sync_state
from mem_core.types import Scope
from mem_core.vector.factory import build_vector_index
from mem_core.wiring import build_provider as _build_provider
from mem_core.wiring import build_store as _build_store

app = typer.Typer(
    name="mem-core",
    help="Local-first AI memory system",
    add_completion=False,
)


# ---------------------------------------------------------------------------
# Exception wrapper (preserves original function name via functools.wraps)
# ---------------------------------------------------------------------------


def _cli_exception_handler(func: Callable[..., Any]) -> Callable[..., Any]:
    """Catch core exceptions and translate to user-facing messages.

    Catches FileNotFoundError, ValueError, RuntimeError,
    NotImplementedError → prints ``error: {msg}`` and exits 1.
    Unexpected exceptions also print error + exit 1 (no traceback leak —
    this is deliberate: typer CLI, business-logic-free).

    Uses ``functools.wraps`` to preserve the original function name
    so typer registers the correct command name.
    """

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except (
            FileNotFoundError,
            ValueError,
            RuntimeError,
            NotImplementedError,
        ) as exc:
            typer.echo(f"error: {exc}", err=True)
            sys.exit(1)
        except Exception as exc:
            typer.echo(f"error: {exc}", err=True)
            sys.exit(1)

    return wrapper


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


@app.command()
@_cli_exception_handler
def version() -> None:
    """Print the mem-core version and exit."""
    typer.echo(f"mem-core {__version__}")


@app.command()
@_cli_exception_handler
def ingest(
    path: Path = typer.Argument(
        ..., help="Path to a JSONL/JSON transcript file to ingest"
    ),
    db: Path = typer.Option(
        Path("mem-core.db"),
        "--db",
        help="Path to the SQLite database file (default: mem-core.db)",
    ),
    provider: str = typer.Option(
        "config",
        "--provider",
        help="Embedding provider: 'config' (real ST) or 'fake' (offline deterministic)",
    ),
    project: str = typer.Option(
        "default",
        "--project",
        "-p",
        help="Project scope for topics and memories",
    ),
) -> None:
    """Ingest a transcript file into the mem-core memory store.

    Reads verbatim records from a JSONL or JSON file, chunks them,
    embeds, and appends each chunk as a memory record.
    """
    if provider not in ("config", "fake"):
        raise ValueError(f"Unknown provider: '{provider}'. Use 'config' or 'fake'.")
    source = PiSessionSource(path)
    embedder = _build_provider(provider)
    dim = asyncio.run(embedder.dim())
    store, vec_idx, lex_idx = _build_store(db, dim)
    try:
        records = asyncio.run(source.records())
        storer = Storer(records, store, embedder, project=project, vector_index=vec_idx)
        ids = asyncio.run(storer.ingest())
        typer.echo(f"ingested {len(ids)} memories into {db}")
    finally:
        if vec_idx is not None:
            vec_idx.close()
        if lex_idx is not None:
            lex_idx.close()
        store.close()


@app.command()
@_cli_exception_handler
def recall(
    query: str = typer.Argument(..., help="Search query text"),
    db: Path = typer.Option(
        Path("mem-core.db"),
        "--db",
        help="Path to the SQLite database file (default: mem-core.db)",
    ),
    provider: str = typer.Option(
        "config",
        "--provider",
        help="Embedding provider: 'config' (real ST) or 'fake' (offline deterministic)",
    ),
    k: int | None = typer.Option(
        None,
        "-k",
        help="Number of results to return (default: from config)",
    ),
    project: str | None = typer.Option(
        None,
        "--project",
        "-p",
        help="Project scope for search filtering",
    ),
    explain: bool = typer.Option(
        False,
        "--explain",
        "-e",
        help="Print retrieval explanation (fusion order, leg ranks)",
    ),
    as_of: str | None = typer.Option(
        None,
        "--as-of",
        help="Event-time filter: keep memories whose event window contains "
        "this ISO-8601 timestamp",
    ),
    as_known_at: str | None = typer.Option(
        None,
        "--as-known-at",
        help="Transaction-time filter: keep memories known at this ISO-8601 timestamp",
    ),
) -> None:
    """Search the mem-core memory store for relevant memories.

    Hybrid retrieval: vector + lexical (BM25) → RRF fusion → top-k hits.
    """
    if provider not in ("config", "fake"):
        raise ValueError(f"Unknown provider: '{provider}'. Use 'config' or 'fake'.")
    provider_instance = _build_provider(provider)
    dim = asyncio.run(provider_instance.dim())
    store, vec_idx, lex_idx = _build_store(db, dim)
    try:
        fusion = RRFFusionPolicy()
        scope = Scope(project=project) if project else None
        search = LocalSearch(
            provider=provider_instance,
            store=store,
            fusion=fusion,
            embedder_id=asyncio.run(provider_instance.model_id()),
            scope=scope,
        )
        hits, explanation = asyncio.run(
            search.search(query, k=k, scope=scope, as_of=as_of, as_known_at=as_known_at)
        )

        for i, hit in enumerate(hits, start=1):
            typer.echo(f"{i}. {hit.memory_id} score={hit.score:.4f}")

        if explain:
            typer.echo(f"embedder: {explanation.embedder_id}")
            typer.echo(f"fused_order: {explanation.fused_order}")
            typer.echo(f"vector_ranks: {explanation.vector_ranks}")
            typer.echo(f"lexical_ranks: {explanation.lexical_ranks}")
            if explanation.event_time_predicate:
                typer.echo(f"event_time_predicate: {explanation.event_time_predicate}")
            if explanation.transaction_time_predicate:
                pred = explanation.transaction_time_predicate
                typer.echo(f"transaction_time_predicate: {pred}")
    finally:
        if vec_idx is not None:
            vec_idx.close()
        if lex_idx is not None:
            lex_idx.close()
        store.close()


@app.command()
@_cli_exception_handler
def status(
    db: Path = typer.Option(
        Path("mem-core.db"),
        "--db",
        help="Path to the SQLite database file (default: mem-core.db)",
    ),
) -> None:
    """Show memory store statistics.

    Prints row counts for memories/topics/strands, the database path,
    and the store header line.
    """
    store = RelationalStore(str(db))
    try:
        counts = store.counts()
        typer.echo(f"memories: {counts['memories']}")
        typer.echo(f"topics: {counts['topics']}")
        typer.echo(f"strands: {counts['strands']}")
        typer.echo(f"db: {db}")
        typer.echo("store: RelationalStore")
    finally:
        store.close()


@app.command()
@_cli_exception_handler
def forget(
    memory_id: str = typer.Argument(
        ..., help="Memory id to forget (an unknown id is a silent no-op)"
    ),
    db: Path = typer.Option(
        Path("mem-core.db"),
        "--db",
        help="Path to the SQLite database file (default: mem-core.db)",
    ),
    provider: str = typer.Option(
        "config",
        "--provider",
        help="Embedding provider: 'config' (real ST) or 'fake' (offline deterministic)",
    ),
) -> None:
    """Permanently delete a memory and everything derived from it.

    Wires the store through the same ``build_store`` path the sync
    commands use and calls the core forget method: outbox delete row
    first (so the deletion propagates through push), then the vector
    entry, then the store row — the same store call the cluster
    pull's deletion rule runs when a memory file leaves the cluster.
    An unknown id is a silent no-op with exit 0: absence is
    the goal state.  No cluster is involved.  Echoes the id only —
    never content.
    """
    if provider not in ("config", "fake"):
        raise ValueError(f"Unknown provider: '{provider}'. Use 'config' or 'fake'.")
    embedder = _build_provider(provider)
    dim = asyncio.run(embedder.dim())
    store, vec_idx, lex_idx = _build_store(db, dim)
    try:
        asyncio.run(store.forget(memory_id))
        typer.echo(f"forget: {memory_id}")
    finally:
        if vec_idx is not None:
            vec_idx.close()
        if lex_idx is not None:
            lex_idx.close()
        store.close()


# ---------------------------------------------------------------------------
# Cluster sync helpers (3.11 — checkout convention and report echoing)
# ---------------------------------------------------------------------------


def _cluster_config(cluster_name: str) -> ClusterConfig:
    """Look up one cluster in ``settings.sync.clusters``.

    Args:
        cluster_name: The cluster name — the ``settings.sync.clusters``
            dict key, exactly as typed on the command line.

    Returns:
        The cluster's configuration.

    Raises:
        ValueError: No cluster carries that name — the error style the
            CLI translates to ``error: ...`` and exit 1 (never a bare
            ``KeyError``).
    """
    clusters = get_settings().sync.clusters
    cluster = clusters.get(cluster_name)
    if cluster is None:
        known = ", ".join(sorted(clusters)) or "none"
        raise ValueError(f"unknown cluster: '{cluster_name}' (configured: {known})")
    return cluster


def _cluster_checkout(cluster_name: str) -> Path:
    """Resolve the local checkout directory for a cluster.

    The 3.11 convention: ``<platformdirs user_data_dir>/mem-core/
    clusters/<cluster_name>`` — platformdirs keeps it off Unix-only paths
    (invariant 6).  The sync state file lands beside it as
    ``<checkout>.sync.json`` (segment 3.8), so it is never committed.

    Args:
        cluster_name: The cluster name — the ``settings.sync.clusters``
            dict key.

    Returns:
        The checkout path (its parent directory is created by the
        caller before the transport clones).
    """
    return Path(platformdirs.user_data_dir("mem-core")) / "clusters" / cluster_name


def _echo_cycle_report(report: CycleReport) -> None:
    """Echo one cycle's report — counts and ids only, never content.

    Args:
        report: The cycle report from
            :func:`mem_core.sync.engine.run_cycle`.
    """
    if report.dry_run:
        typer.echo(
            f"dry-run: planned_changes={report.planned_changes} "
            f"planned_ack_rows={report.planned_ack_rows} "
            f"planned_stray_rows={report.planned_stray_rows}"
        )
        return
    pull = report.pull
    if pull is not None:
        typer.echo(
            f"pull: read={pull.read} skipped_invalid={pull.skipped_invalid} "
            f"unreadable={pull.unreadable} imported={pull.imported} "
            f"skipped_dupes={pull.skipped_dupes} embedded={pull.embedded} "
            f"indexed={pull.indexed} acknowledged={pull.acknowledged} "
            f"head={pull.head or '-'}"
        )
    push = report.push
    if push is not None:
        typer.echo(
            f"push: noop={push.noop} written={push.written} "
            f"skipped={push.skipped} removed={push.removed} "
            f"committed={push.committed} pushed={push.pushed} "
            f"retries={push.retries} acknowledged={push.acknowledged} "
            f"head={push.head or '-'}"
        )
    typer.echo(f"judge: {report.judge_status}")


@app.command()
@_cli_exception_handler
def sync(
    cluster: str = typer.Argument(..., help="Cluster name from settings sync.clusters"),
    db: Path = typer.Option(
        Path("mem-core.db"),
        "--db",
        help="Path to the SQLite database file (default: mem-core.db)",
    ),
    provider: str = typer.Option(
        "config",
        "--provider",
        help="Embedding provider: 'config' (real ST) or 'fake' (offline deterministic)",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Print the push-plan counts and stop; write nothing",
    ),
    allow_holdbacks: bool = typer.Option(
        False,
        "--allow-holdbacks",
        help="Deliberately push memories the export guard would hold back "
        "(common credential patterns — segment 3.21)",
    ),
    loop: bool = typer.Option(
        False,
        "--loop",
        help="Run the trigger loop until interrupted (Ctrl-C stops it cleanly)",
    ),
    interval: str | None = typer.Option(
        None,
        "--interval",
        help="Loop interval: seconds or an s/m/h value (default: 15m)",
    ),
    threshold: int | None = typer.Option(
        None,
        "--threshold",
        help="Loop threshold on the global pending outbox count "
        "(default: settings sync.outbox_threshold)",
    ),
) -> None:
    """Sync a cluster: one cycle of pull, judge and push.

    With ``--dry-run`` the cycle builds the push plan read-only, prints
    its counts and stops.  With ``--loop`` the trigger loop runs instead
    (a cycle when the pending outbox count reaches ``--threshold`` or
    ``--interval`` elapses, until interrupted).  Reports are counts
    only — never memory content.
    """
    # Review fix: make failure visibility explicit — ``run_loop`` logs
    # failed cluster rounds at WARNING; this guarantees they reach the
    # operator's stderr at the default level (``logging.basicConfig``
    # is a no-op when a handler already exists).
    logging.basicConfig(level=logging.WARNING)
    if provider not in ("config", "fake"):
        raise ValueError(f"Unknown provider: '{provider}'. Use 'config' or 'fake'.")
    if dry_run and loop:
        raise ValueError("--dry-run cannot be combined with --loop")
    cluster_config = _cluster_config(cluster)
    settings = get_settings()

    embedder = _build_provider(provider)
    dim = asyncio.run(embedder.dim())
    store, vec_idx, lex_idx = _build_store(db, dim)
    # The outbox handle the cycle and the loop ack through (wiring's own
    # handle is private to the store; the CLI builds its own beside it).
    outbox = SQLiteOutbox(f"{db}.outbox.db")
    try:
        checkout = _cluster_checkout(cluster)
        # ``git clone`` creates only the final directory — the parent
        # must exist before the transport opens (plan §3.8).
        checkout.mkdir(parents=True, exist_ok=True)
        transport = GitClusterTransport(cluster_config, checkout)
        files = ClusterFiles(checkout)

        # Stage J wiring (outcome audit gap 1): the judge is opt-in via
        # ``settings.sync.judge``.  While disabled no judge object is
        # built on any path — the engine seam is a no-op with
        # ``judge=None`` — and the judge package is imported only inside
        # the enabled branch, so a disabled sync never even loads it.
        # ``active_preset`` empty means enabled-but-unconfigured: warn
        # and run judge-free, never crash.  Construction errors (an
        # empty preset base_url) surface to the caller as the CLI error
        # exit; the engine itself still reads no settings — the CLI
        # hands it the constructed pass.
        judge_pass = None
        judge_config = settings.sync.judge
        if judge_config.enabled:
            preset_name = judge_config.active_preset
            if not preset_name:
                logging.warning(
                    "sync: judge enabled but no active preset — "
                    "running the cycle judge-free"
                )
            else:
                from mem_core.sync.judge.openai_judge import OpenAIJudge

                preset = settings.judge_presets.get(preset_name)
                if preset is None:
                    known = ", ".join(sorted(settings.judge_presets)) or "none"
                    raise ValueError(
                        f"unknown judge preset: '{preset_name}' (configured: {known})"
                    )
                judge_pass = build_judge_pass(
                    judge=OpenAIJudge(preset),
                    store=store,
                    outbox=outbox,
                    vector_index=vec_idx,
                    cluster=cluster_config,
                    checkout=checkout,
                    provider=embedder,
                )

        if loop:
            interval_seconds = parse_interval(
                interval if interval is not None else "15m"
            )
            loop_threshold = (
                threshold if threshold is not None else settings.sync.outbox_threshold
            )

            async def _run_cluster_cycle() -> None:
                report = await run_cycle(
                    store,
                    outbox,
                    transport,
                    files,
                    cluster_config,
                    cluster_name=cluster,
                    checkout=checkout,
                    provider=embedder,
                    vector_index=vec_idx,
                    source_paths=settings.sync.source_paths,
                    allow_holdbacks=allow_holdbacks,
                    judge=judge_pass,
                )
                _echo_cycle_report(report)

            typer.echo(
                f"sync: looping cluster '{cluster}' "
                f"(interval={interval_seconds:g}s threshold={loop_threshold})"
            )
            asyncio.run(
                run_loop(
                    {cluster: _run_cluster_cycle},
                    outbox,
                    threshold=loop_threshold,
                    interval=interval_seconds,
                )
            )
        else:
            report = asyncio.run(
                run_cycle(
                    store,
                    outbox,
                    transport,
                    files,
                    cluster_config,
                    cluster_name=cluster,
                    checkout=checkout,
                    provider=embedder,
                    vector_index=vec_idx,
                    source_paths=settings.sync.source_paths,
                    dry_run=dry_run,
                    allow_holdbacks=allow_holdbacks,
                    judge=judge_pass,
                )
            )
            _echo_cycle_report(report)
            # Review fix: scripts/CI must be able to detect a failed
            # sync — exit 2 when the push was rejected after replays
            # (the plan carried content and the remote refused it:
            # ``retries > 0`` is exactly that shape), when the judge
            # pass failed, or when cluster files were quarantined as
            # invalid.  A converged cycle (empty plan, ``noop=True``)
            # and a stray-only drop are successes.  ``SystemExit``
            # rather than ``typer.Exit``: the exception handler above
            # would rewrite the latter to exit 1.  The ``finally``
            # below still closes every handle.
            push = report.push
            rejected = push is not None and not push.pushed and push.retries > 0
            if (
                rejected
                or report.judge_status == "failed"
                or (report.pull is not None and report.pull.skipped_invalid > 0)
            ):
                raise SystemExit(2)
    finally:
        outbox.close()
        if vec_idx is not None:
            vec_idx.close()
        if lex_idx is not None:
            lex_idx.close()
        store.close()


@app.command("sync-status")
@_cli_exception_handler
def sync_status(
    cluster: str = typer.Argument(..., help="Cluster name from settings sync.clusters"),
) -> None:
    """Show the sync state of a cluster checkout.

    Reads the state file beside the checkout (``<checkout>.sync.json``)
    through the core state loader — a missing file is a first run.  The
    loader lives in ``mem_core`` (invariant 4); this command translates
    only.  Prints ids and timestamps only — never memory content.
    """
    _cluster_config(cluster)
    checkout = _cluster_checkout(cluster)
    state = load_sync_state(checkout)
    typer.echo(f"cluster: {cluster}")
    typer.echo(f"checkout: {checkout}")
    typer.echo(f"last_synced_commit: {state.last_synced_commit or '-'}")
    typer.echo(f"last_run: {state.last_run or '-'}")
    typer.echo(f"exported_projects: {', '.join(state.exported_projects) or '-'}")


@app.command("re-embed")
@_cli_exception_handler
def re_embed(
    db: Path = typer.Option(
        Path("mem-core.db"),
        "--db",
        help="Path to the SQLite database file (default: mem-core.db)",
    ),
    provider: str = typer.Option(
        "config",
        "--provider",
        help="Embedding provider: 'config' (real ST) or 'fake' (offline deterministic)",
    ),
    dim: int = typer.Option(
        384,
        "--dim",
        help="Embedding dimension (used with --provider fake)",
    ),
    batch_size: int | None = typer.Option(
        None,
        "--batch-size",
        help="Number of texts per embed call (None = all in one call)",
    ),
) -> None:
    """Re-embed existing memories with a new model.

    Loads all memories from the store, embeds them with a new provider,
    rewrites vectors, and updates ``embedding_model_id``.  Content,
    hashes, and provenance are untouched.

    Batches are governed by ``--batch-size`` (default: all texts in one
    call, provider-internal batching applies).  The provider is resolved
    via ``--provider``: ``'config'`` uses the active preset from the
    config object; ``'fake'`` uses the deterministic FakeEmbedder.

    Model switch on a fixture store rewrites vectors and touches nothing
    else.  Config swap + re-embed is the documented rollback path.
    """
    if provider not in ("config", "fake"):
        raise ValueError(f"Unknown provider: '{provider}'. Use 'config' or 'fake'.")

    if provider == "fake":
        new_provider: EmbeddingProvider = FakeEmbedder(dim=dim)
    else:
        settings = get_settings()
        new_provider = build_embedding_provider(settings.active)

    store = RelationalStore(str(db))
    try:
        vec_idx = build_vector_index(
            db, dim=asyncio.run(new_provider.dim()), synchronize=False
        )
    except Exception:
        store.close()
        raise
    store._vector_index = vec_idx

    try:

        def _progress(batch_idx: int, total: int) -> None:
            typer.echo(f"re-embed: batch {batch_idx}/{total}")

        result: ReEmbedResult = asyncio.run(
            reembed_run(
                store,
                vec_idx,
                new_provider,
                batch_size=batch_size,
                on_progress=_progress,
            )
        )
        typer.echo(
            f"re-embed complete: {result.reembedded} memories, "
            f"{result.old_model_id} → {result.new_model_id}, "
            f"dim_change={result.dim_changed}"
        )
    finally:
        if vec_idx is not None:
            vec_idx.close()
        store.close()


@app.command()
def export(
    db: Path = typer.Option(
        Path("mem-core.db"),
        "--db",
        help="Path to the SQLite database file (default: mem-core.db)",
    ),
) -> None:
    """Export memories to mem-core-exchange format.

    Pending core segment implementation.
    """
    typer.echo("error: export core feature not yet available (pending core segment)")
    sys.exit(2)


@app.command("import")
def import_cmd(
    db: Path = typer.Option(
        Path("mem-core.db"),
        "--db",
        help="Path to the SQLite database file (default: mem-core.db)",
    ),
    data: Path = typer.Argument(..., help="Path to the data file to import"),
) -> None:
    """Import memories from a mem-core-exchange file.

    Pending core segment implementation.
    """
    typer.echo("error: import core feature not yet available (pending core segment)")
    sys.exit(2)
