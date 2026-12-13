"""mem_cli — thin typer CLI for the mem-core memory system.

No business logic. Every command constructs core adapters from
the same wiring function and calls ``mem_core`` functions.

Commands: ingest, recall, status, re-embed, export, import, version.
"""

from __future__ import annotations

import asyncio
import functools
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import typer

from mem_core import __version__ as __version__
from mem_core.config import get_settings
from mem_core.embedding.factory import build_embedding_provider
from mem_core.embedding.fake_provider import FakeEmbedder
from mem_core.fusion.rrf_fusion import RRFFusionPolicy
from mem_core.ports import EmbeddingProvider
from mem_core.reembed import ReEmbedResult
from mem_core.reembed import run as reembed_run
from mem_core.search import LocalSearch
from mem_core.source.source_pi import PiSessionSource
from mem_core.storage.relational_store import RelationalStore
from mem_core.storer import Storer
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
