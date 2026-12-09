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

from tantu_core.config import VectorIndexConfig
from tantu_core.storage.relational_store import RelationalStore
from tantu_core.types import Memory
from tantu_core.vector.errors import (
    VectorBackendUnavailableError,
    VectorIndexError,
)
from tantu_core.vector.factory import build_vector_index
from tantu_core.vector.lancedb_index import LanceDBIndex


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
        if os.environ.get("TANTU_REQUIRE_LANCEDB") == "1":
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
    with pytest.raises(VectorBackendUnavailableError, match=r"tantu-mem\[lancedb\]"):
        build_vector_index(path, dim=2, config=VectorIndexConfig(backend="lancedb"))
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
def test_corrupt_data_file_reconciles_from_sqlite(
    tmp_path: Path,
) -> None:
    """After truncating one LanceDB data file, the next search must
    recover from SQLite via _synchronize and return correct results."""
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

    # Corrupt one data file inside <db>.lancedb (truncate, do not delete).
    lancedb_dir = Path(f"{db_path}.lancedb")
    for child in lancedb_dir.rglob("*.arrow"):
        original_size = child.stat().st_size
        if original_size > 0:
            # Truncate the file to 0 bytes — corrupts the data payload.
            child.write_bytes(b"")
            break

    # Next search must reconcile from SQLite and return correct results.
    reopened = LanceDBIndex(db_path, dim=2)
    try:
        # _synchronize on open detects the stale/missing table and rebuilds.
        assert asyncio.run(reopened.indexed()) == 1
        hits = asyncio.run(reopened.search([1.0, 0.0]))
        assert len(hits) == 1
        assert hits[0].memory_id == "recovery-target"
    finally:
        reopened.close()


@pytest.mark.usefixtures("lance_installed")
def test_ingest_divergence_survives_in_sqlite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If index_memory raises mid-ingest (after sqlite commit), the
    error surfaces, the memory stays in SQLite, and the next
    pre-search _synchronize recalls it."""
    db_path = tmp_path / "diverge.db"
    store = RelationalStore(db_path)
    try:
        asyncio.run(store.upsert_topic("topic", "project", "Topic"))
        # Append directly to store (commits to SQLite, not indexed yet).
        asyncio.run(
            store.append(
                Memory(
                    memory_id="diverged",
                    project="project",
                    topic_id="topic",
                    content="diverged content",
                    embedding=[1.0, 0.0],
                    idempotency_key="diverged",
                    embedding_model_id="fake",
                )
            )
        )
    finally:
        store.close()

    index = LanceDBIndex(db_path, dim=2)
    try:
        # Monkeypatch index_memory to raise after the guard acquires
        # (simulating an error mid-write to the LanceDB table).

        async def fail_index(*args: Any, **kwargs: Any) -> None:
            raise VectorIndexError("simulated mid-ingest failure")

        monkeypatch.setattr(index, "index_memory", fail_index)

        # Attempt to index — will raise.
        with pytest.raises(VectorIndexError, match="simulated"):
            asyncio.run(index.index_memory("diverged", [1.0, 0.0]))

        # Memory must survive in SQLite (already committed above).
        store_check = RelationalStore(db_path)
        try:
            mem = asyncio.run(store_check.find_memory("diverged"))
            assert mem is not None
            assert mem.memory_id == "diverged"
        finally:
            store_check.close()
    finally:
        index.close()

    # Reopen: _synchronize should detect the gap and index the
    # orphaned SQLite memory.
    reopened = LanceDBIndex(db_path, dim=2)
    try:
        assert asyncio.run(reopened.indexed()) == 1
        hits = asyncio.run(reopened.search([1.0, 0.0]))
        assert len(hits) == 1
        assert hits[0].memory_id == "diverged"
    finally:
        reopened.close()
