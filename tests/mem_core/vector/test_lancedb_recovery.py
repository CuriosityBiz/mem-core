"""Failure-path and canonical-state safety tests for optional LanceDB."""

from __future__ import annotations

import asyncio
import builtins
import importlib.util
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from mem_core import config
from mem_core.config import VectorIndexConfig
from mem_core.storage.relational_store import RelationalStore
from mem_core.types import Memory
from mem_core.vector.errors import (
    VectorBackendUnavailableError,
    VectorIndexError,
)
from mem_core.vector.factory import build_vector_index
from mem_core.vector.lancedb_index import LanceDBIndex


@pytest.fixture()
def canonical(tmp_path: Path) -> Iterator[tuple[Path, RelationalStore]]:
    """Create a file-backed canonical store without optional dependencies."""
    path = tmp_path / "canonical.db"
    store = RelationalStore(path)
    asyncio.run(store.upsert_topic("topic", "project", "Topic"))
    try:
        yield path, store
    finally:
        store.close()


@pytest.fixture()
def lance_installed() -> None:
    """Optional local skip becomes a required-extra failure in Lance CI."""
    if importlib.util.find_spec("lancedb") is None:
        if os.environ.get("MEM_CORE_REQUIRE_LANCEDB") == "1":
            pytest.fail("LanceDB is required by this test job")
        pytest.skip("Install the lancedb extra to exercise the real engine")


def _append(store: RelationalStore, vector: list[float]) -> None:
    """Write one deterministic canonical record."""
    asyncio.run(
        store.append(
            Memory(
                memory_id="memory",
                project="project",
                topic_id="topic",
                content="verbatim canonical content",
                embedding=vector,
                idempotency_key="memory",
                embedding_model_id="fake",
            )
        )
    )


def test_selected_missing_extra_fails_without_fallback(
    canonical: tuple[Path, RelationalStore], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit Lance choice reports the install remedy instead of fallback."""
    path, _ = canonical
    original_import = builtins.__import__

    def blocked(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "lancedb":
            raise ImportError("missing optional dependency")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(VectorBackendUnavailableError, match=r"mem-core\[lancedb\]"):
        build_vector_index(path, dim=2, config=VectorIndexConfig(backend="lancedb"))
    assert not Path(f"{path}.lancedb").exists()


def test_default_missing_extra_fails_without_fallback(
    canonical: tuple[Path, RelationalStore], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shipped default (Lance, not overridden) also reports the remedy.

    plan §5 L5: LanceDB is the default for both legs, so a fresh install
    without the extra must fail with the explicit mem-core[lancedb] error
    on the DEFAULT path — no silent fallback to sqlite-vec.  Same contract
    as :func:`test_selected_missing_extra_fails_without_fallback` (precedent),
    but with no ``config=`` override: the bundled default supplies Lance.
    """
    path, _ = canonical
    # Ensure the bundled default (not an override) is what build_vector_index reads.
    for name in list(os.environ):
        if name.startswith(("DYNACONF_VECTOR_INDEX", "DYNACONF_LEXICAL_INDEX")):
            monkeypatch.delenv(name)
    monkeypatch.setattr(config, "_settings", None)  # force bundled-default reload
    assert config.get_settings().vector_index.backend == "lancedb"
    original_import = builtins.__import__

    def blocked(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "lancedb":
            raise ImportError("missing optional dependency")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(VectorBackendUnavailableError, match=r"mem-core\[lancedb\]"):
        build_vector_index(path, dim=2)  # no config override -> default lancedb
    assert not Path(f"{path}.lancedb").exists()


@pytest.mark.usefixtures("lance_installed")
def test_table_cannot_be_shared_by_unrelated_canonical_databases(
    canonical: tuple[Path, RelationalStore], tmp_path: Path
) -> None:
    """An explicit directory/table cannot clobber another database's vectors."""
    path, store = canonical
    _append(store, [1.0, 0.0])
    index_path = tmp_path / "shared"
    index = LanceDBIndex(path, dim=2, lancedb_path=index_path)
    other = RelationalStore(tmp_path / "other.db")
    try:
        with pytest.raises(VectorIndexError, match="not owned"):
            LanceDBIndex(tmp_path / "other.db", dim=2, lancedb_path=index_path)
        assert asyncio.run(index.search([1.0, 0.0]))[0].memory_id == "memory"
    finally:
        index.close()
        other.close()


@pytest.mark.usefixtures("lance_installed")
def test_invalid_canonical_dimension_fails_without_publishing_partial_results(
    canonical: tuple[Path, RelationalStore],
) -> None:
    """A partial dimension transition must never become successful recall."""
    path, store = canonical
    _append(store, [1.0, 0.0])
    index = LanceDBIndex(path, dim=2)
    try:
        asyncio.run(store.update_embedding("memory", [1.0, 0.0, 0.0], "new"))
        with pytest.raises(VectorIndexError, match="dimensions differ"):
            asyncio.run(index.search([1.0, 0.0]))
    finally:
        index.close()


@pytest.mark.usefixtures("lance_installed")
def test_missing_canonical_memory_and_nonfinite_queries_rejected(
    canonical: tuple[Path, RelationalStore],
) -> None:
    """Index writes cannot introduce memories absent from the source of truth."""
    path, _ = canonical
    index = LanceDBIndex(path, dim=2)
    try:
        with pytest.raises(VectorIndexError, match="canonical memory"):
            asyncio.run(index.index_memory("missing", [1.0, 0.0]))
        with pytest.raises(ValueError, match="finite"):
            asyncio.run(index.search([float("nan"), 0.0]))
        with pytest.raises(ValueError, match="dimensions"):
            asyncio.run(index.search([1.0]))
        assert asyncio.run(index.search([1.0, 0.0], k=0)) == []
        assert asyncio.run(index.indexed()) == 0
    finally:
        # close() is idempotent — _closed guard prevents double-close.
        index.close()
    with pytest.raises(VectorIndexError, match="closed"):
        asyncio.run(index.search([1.0, 0.0]))


def test_lancedb_rejects_remote_and_ephemeral_paths(
    canonical: tuple[Path, RelationalStore],
) -> None:
    """Selecting this local engine never connects to a remote database."""
    path, _ = canonical
    with pytest.raises(VectorIndexError, match="file-backed"):
        LanceDBIndex(":memory:", dim=2)
    with pytest.raises(VectorIndexError, match="local directories"):
        LanceDBIndex(path, dim=2, lancedb_path="s3://unconfigured-bucket")


def test_empty_sqlite_index_dimension_is_reconciled(
    canonical: tuple[Path, RelationalStore],
) -> None:
    """Rolling back an empty store also replaces an old-dimension vec0 schema."""
    path, store = canonical
    old = build_vector_index(path, dim=3, config=VectorIndexConfig())
    old.close()
    index = build_vector_index(path, dim=2, config=VectorIndexConfig())
    try:
        _append(store, [1.0, 0.0])
        asyncio.run(index.index_memory("memory", [1.0, 0.0]))
        assert asyncio.run(index.search([1.0, 0.0]))[0].memory_id == "memory"
    finally:
        index.close()


@pytest.mark.usefixtures("lance_installed")
def test_corrupt_data_file_raises_on_search_and_rebuild_heals(tmp_path: Path) -> None:
    """After truncating one LanceDB data file, reopen raises RuntimeError
    and the only recovery is manual — delete the corrupt .lancedb dir,
    then reopen (which rebuilds the index from SQLite).

    Contract: corruption is unrecoverable by design.  The derived store
    rebuilds from the canonical SQLite source; there is no silent self-heal.

    LanceDB 0.42.1 uses ``*.lance`` data files (no ``*.arrow`` files);
    truncating one raises a raw ``RuntimeError`` at search time.
    Truncating a manifest file raises at construct/open time.
    In both cases, the path to recovery is: remove the .lancedb directory,
    reopen the index — ``_synchronize`` rebuilds the table from SQLite.
    """
    db_path = tmp_path / "corrupt.db"
    store = RelationalStore(db_path)
    try:
        asyncio.run(store.upsert_topic("topic", "project", "Topic"))
        asyncio.run(
            store.append(
                Memory(
                    memory_id="recovery-target",
                    project="project",
                    topic_id="topic",
                    content="recoverable content",
                    embedding=[1.0, 0.0],
                    idempotency_key="recovery-target",
                    embedding_model_id="fake",
                )
            )
        )
    finally:
        store.close()

    index = LanceDBIndex(db_path, dim=2)
    try:
        assert asyncio.run(index.indexed()) == 1
        hits = asyncio.run(index.search([1.0, 0.0]))
        assert len(hits) == 1
        assert hits[0].memory_id == "recovery-target"
    finally:
        index.close()

    # Corrupt one .lance data file inside <db>.lancedb (truncate, not delete).
    lancedb_dir = Path(f"{db_path}.lancedb")
    lance_data_files = [f for f in lancedb_dir.rglob("*.lance") if f.is_file()]
    assert len(lance_data_files) > 0, "Expected at least one .lance data file"
    victim = lance_data_files[0]
    victim.write_bytes(b"\x00" * min(100, victim.stat().st_size))

    # Reopen — construction may succeed (manifest intact), but search
    # must raise because the data file is truncated.
    reopened = LanceDBIndex(db_path, dim=2)
    try:
        with pytest.raises((RuntimeError,)):
            asyncio.run(reopened.search([1.0, 0.0]))
    finally:
        reopened.close()

    # Manual recovery: delete the corrupt .lancedb directory and reopen.
    # The new index will have an empty table, but _synchronize on first
    # search will rebuild it from SQLite.
    import shutil

    shutil.rmtree(lancedb_dir)
    rebuilt = LanceDBIndex(db_path, dim=2)
    try:
        assert asyncio.run(rebuilt.indexed()) == 1
        hits = asyncio.run(rebuilt.search([1.0, 0.0]))
        assert len(hits) == 1
        assert hits[0].memory_id == "recovery-target"
    finally:
        rebuilt.close()


@pytest.mark.usefixtures("lance_installed")
def test_ingest_divergence_survives_in_sqlite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When index_memory raises at write time (after SQLite append),
    the error propagates, the memory stays in SQLite, and a fresh
    index pre-search _synchronize recalls it.

    This drives the REAL Storer contract (storer.py): _process_chunk
    appends to SQLite FIRST, then calls index_memory.  If index_memory
    raises, the memory is in SQLite but NOT in the vector index.
    A fresh index instance's search triggers _synchronize which
    backfills the gap.

    The critical ordering: index built BEFORE write, failure at
    index-write time, not before SQLite append.
    """
    db_path = tmp_path / "diverge.db"
    store = RelationalStore(db_path)
    asyncio.run(store.upsert_topic("topic", "project", "Topic"))

    # Build index FIRST on empty store (production ordering).
    index = LanceDBIndex(db_path, dim=2)
    assert asyncio.run(index.indexed()) == 0

    # Monkeypatch THIS index instance's index_memory to raise.
    async def fail_index(*args: Any, **kwargs: Any) -> None:
        raise VectorIndexError("simulated index-write failure")

    monkeypatch.setattr(index, "index_memory", fail_index)

    # Build a Storer that uses this monkeypatched index.
    # NOTE: store must be open for Storer to write.
    from mem_core.embedding.fake_provider import FakeEmbedder
    from mem_core.storer import Storer
    from mem_core.types import Provenance, VerbatimRecord

    record = VerbatimRecord(
        id="r0",
        content="diverged content goes here",
        provenance=Provenance("fixture://source", "0-0", None),
        role="user",
    )
    provider = FakeEmbedder(dim=2)
    storer = Storer(
        [record],
        store,
        provider,
        project="project",
        vector_index=index,
    )

    # Ingest — index_memory will raise, but SQLite append already happened.
    with pytest.raises(VectorIndexError, match="simulated"):
        asyncio.run(storer.ingest())

    # Memory IS in SQLite — the content-derived memory_id is not "diverged",
    # so list_memories is the right check.
    memories = asyncio.run(store.list_memories())
    assert len(memories) == 1
    assert "diverged content" in memories[0].content

    # Memory is NOT in the LanceDB table yet (check table count,
    # not indexed() which triggers _synchronize and backfills).
    lance_count = index._table.count_rows()
    assert lance_count == 0

    store.close()
    index.close()

    # Reopen with a fresh index — _synchronize detects the gap and
    # backfills from SQLite.
    reopened = LanceDBIndex(db_path, dim=2)
    try:
        assert asyncio.run(reopened.indexed()) == 1
        hits = asyncio.run(reopened.search([1.0, 0.0]))
        assert len(hits) == 1
    finally:
        reopened.close()
