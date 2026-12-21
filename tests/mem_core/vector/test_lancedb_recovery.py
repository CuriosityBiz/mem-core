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
        build_vector_index(
            path, dim=2, config=VectorIndexConfig(store="lance", backend="lancedb")
        )
    assert not Path(f"{path}.lancedb").exists()


def test_default_missing_extra_runs_all_sqlite(
    canonical: tuple[Path, RelationalStore], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shipped default (all-sqlite, store=sqlite) needs NO extra.

    Plan 2026-12-21 §M2 — the acceptance contract of the matrix: with
    the ``lancedb`` import blocked, the bundled default (store=sqlite +
    sqlite_vec/fts5) builds cleanly; the vec0 table IS the store of
    record and no Lance side is composed.  This is the INVERSE of the
    pre-matrix contract (the default engine derived its vec0 mirror from
    the Lance table, so the default path failed without the extra):
    the typed-error contract now lives on the explicit ``store="lance"``
    selections (plan §3.5 — ``test_lancedb_recovery.py`` stays for
    ``store=lance`` and gains this inverse).
    """
    path, _ = canonical
    # Ensure the bundled default (not an override) is what build_vector_index reads.
    for name in list(os.environ):
        if name.startswith(("DYNACONF_VECTOR_INDEX", "DYNACONF_LEXICAL_INDEX")):
            monkeypatch.delenv(name)
    monkeypatch.setattr(config, "_settings", None)  # force bundled-default reload
    assert config.get_settings().vector_index.store == "sqlite"
    original_import = builtins.__import__

    def blocked(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "lancedb":
            raise ImportError("missing optional dependency")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    index = build_vector_index(path, dim=2)  # no config override -> all-sqlite
    try:
        assert asyncio.run(index.indexed()) == 0
    finally:
        index.close()
    # No Lance side is composed under store=sqlite.
    assert not Path(f"{path}.lancedb").exists()


def test_rollback_without_extra_requires_lancedb_too(
    canonical: tuple[Path, RelationalStore], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The store="lance" + sqlite_vec engines need the extra — typed error.

    PR #21 review flagged the untested composed path: sqlite_vec+fts5
    selected while the lance extra is ABSENT.  Under ``store="lance"``
    (single-copy embeddings, plan 2026-12-19 §10.3, L5b) the engines do
    NOT degrade gracefully — their vec0 mirror DERIVES from the shared
    Lance table, so a file-backed SqliteVecIndex builds the Lance side,
    which raises VectorBackendUnavailableError when the extra is missing.
    This test pins that the typed error names the install that fixes it
    (``mem-core[lancedb]`` / ``uv sync --extra lancedb``) instead of
    leaking a raw ImportError or silently dropping the vector leg.

    The all-sqlite default (store="sqlite") is the INVERSE — it needs no
    extra (plan 2026-12-21 §M2, pinned in
    :func:`test_default_missing_extra_runs_all_sqlite`).
    """
    path, _ = canonical
    original_import = builtins.__import__

    def blocked(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "lancedb":
            raise ImportError("missing optional dependency")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    rollback = VectorIndexConfig(store="lance", backend="sqlite_vec")
    with pytest.raises(
        VectorBackendUnavailableError, match=r"mem-core\[lancedb\]"
    ) as excinfo:
        build_vector_index(path, dim=2, config=rollback)
    # The remedy must also state the uv extra form (the documented install).
    assert "uv sync --extra lancedb" in str(excinfo.value)
    # Same contract constructing the default-engine adapter directly.
    with pytest.raises(VectorBackendUnavailableError, match=r"mem-core\[lancedb\]"):
        from mem_core.vector.sqlite_vec_index import SqliteVecIndex

        SqliteVecIndex(str(path), dim=2)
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
        # Single-copy embeddings (plan §10): the vector write is the
        # index_memory call — the table then carries the stored vector.
        asyncio.run(index.index_memory("memory", [1.0, 0.0]))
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
    """A partial dimension transition must never become successful recall.

    Single-copy embeddings (plan §10): the table schema IS the
    stored-dim record — opening a non-empty table with a different
    provider width refuses at open/sync (the successor of the old
    blob-dim check), instead of publishing a mixed-width table.
    """
    path, store = canonical
    _append(store, [1.0, 0.0])
    index = LanceDBIndex(path, dim=2)
    try:
        asyncio.run(index.index_memory("memory", [1.0, 0.0]))
        assert asyncio.run(index.indexed()) == 1
    finally:
        index.close()

    # A different-width provider must not open the stored vectors.
    with pytest.raises(VectorIndexError, match="dimensions differ"):
        LanceDBIndex(path, dim=3)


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
def test_corrupt_data_file_raises_on_reopen_and_rebuild_heals(tmp_path: Path) -> None:
    """After truncating the LanceDB data files, reopen raises RuntimeError
    and the only recovery is manual — delete the corrupt .lancedb dir,
    then reopen (which republishes the canonical snapshot).

    Contract: corruption is unrecoverable by design.  There is no silent
    self-heal; the path to recovery is: remove the .lancedb directory,
    reopen the index.

    Single-copy embeddings (plan §10.2): the Lance table WAS the only
    copy of the stored vectors — deleting it loses the vectors
    honestly.  The republish carries canonical content and metadata,
    but a memory whose vector is missing is not vector-visible until an
    explicit ``mem-core re-embed`` regenerates it (SQLite holds no blob
    to rebuild FROM).

    LanceDB 0.42.1 uses ``*.lance`` data files (no ``*.arrow`` files);
    truncating a data file the current version references raises a raw
    ``RuntimeError`` when the table data is read — under single-copy
    embeddings the open/sync snapshot reads the stored vectors, so the
    failure surfaces at REOPEN (construction) time rather than at search
    time.  Truncating a manifest file raises at construct/open time as
    well.

    EVERY data file on disk is truncated, not just one: the write
    sequence above leaves two versions behind (the content-only
    republish, then the ``merge_insert`` row), and Lance keeps
    superseded versions' data files until an explicit cleanup — the
    current manifest references only the ``merge_insert`` fragment, the
    older file is an orphan no read ever opens.  ``rglob``/``scandir``
    returns entries in readdir order, which is filesystem-dependent
    (and Lance file names are random UUID hex, so hash-ordered
    filesystems — ext4/overlayfs — vary the order between runs), so a
    single ``[0]`` victim corrupts the orphan about half the time: the
    corrupt file is never read, the reopen succeeds, and the raises
    assertion below fails with "DID NOT RAISE" (the CI flake this
    replaces; probe against lancedb 0.42.1 — orphan-only truncation
    raises nothing, while truncating ANY referenced file always raises,
    because Lance range-reads the file size recorded in the fragment
    metadata).  Truncating all data files removes the order dependence:
    whichever file the current version references is truncated, and the
    reopen read path (the ``_synchronize`` snapshot's ``to_arrow()``)
    trips on the size mismatch deterministically.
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
        # The vector write (single-copy: index_memory IS the store).
        asyncio.run(index.index_memory("recovery-target", [1.0, 0.0]))
        assert asyncio.run(index.indexed()) == 1
        hits = asyncio.run(index.search([1.0, 0.0]))
        assert len(hits) == 1
        assert hits[0].memory_id == "recovery-target"
    finally:
        index.close()

    # Corrupt EVERY .lance data file inside <db>.lancedb (truncate, not
    # delete) — a single victim would be filesystem-order-dependent and
    # may land on an orphaned superseded-version file that no read opens
    # (see the docstring: that is exactly the CI flake this replaces).
    lancedb_dir = Path(f"{db_path}.lancedb")
    lance_data_files = [f for f in lancedb_dir.rglob("*.lance") if f.is_file()]
    assert len(lance_data_files) > 0, "Expected at least one .lance data file"
    for victim in lance_data_files:
        victim.write_bytes(b"\x00" * min(100, victim.stat().st_size))

    # Reopen — the single-copy snapshot reads the stored vectors at
    # open/sync, so the truncated data files raise there (the failure
    # moved from search time to open time; the constructor closes
    # itself and re-raises on any failure).  Verified 2026-12-21
    # (post-review): the RAW ``RuntimeError`` from Lance/Arrow surfaces
    # unchanged — nothing on the reopen path wraps it into
    # ``VectorIndexError`` — so the assertion stays on ``RuntimeError``;
    # that also covers any future typed wrap, since VectorIndexError
    # derives from RuntimeError.
    with pytest.raises(RuntimeError):
        LanceDBIndex(db_path, dim=2)

    # Manual recovery: delete the corrupt .lancedb directory and reopen.
    # The vectors are lost with it (single-copy — plan §10.2); the
    # republish carries canonical content, and the memory stays
    # vector-invisible until an explicit re-embed regenerates it.
    import shutil

    shutil.rmtree(lancedb_dir)
    rebuilt = LanceDBIndex(db_path, dim=2)
    try:
        # Vectors are honestly lost (single-copy — plan §10.2): the row is
        # republished content-only (NULL vector) for the lexical leg, but
        # nothing is vector-visible until an explicit ``mem-core re-embed``
        # regenerates it.
        assert asyncio.run(rebuilt.indexed()) == 0
        assert asyncio.run(rebuilt.vector_ids()) == set()
        assert asyncio.run(rebuilt.search([1.0, 0.0])) == []
    finally:
        rebuilt.close()

    # Canonical content survived the loss (SQLite is still canonical).
    survivor = RelationalStore(db_path)
    try:
        found = asyncio.run(survivor.find_memory("recovery-target"))
        assert found is not None
        assert found.content == "recoverable content"
    finally:
        survivor.close()


@pytest.mark.usefixtures("lance_installed")
def test_ingest_divergence_survives_in_sqlite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When index_memory raises at write time (after SQLite append),
    the error propagates, the memory stays in SQLite, and a fresh
    index reports the gap honestly — it does NOT silently backfill.

    This drives the REAL Storer contract (storer.py): _process_chunk
    appends to SQLite FIRST, then calls index_memory.  If index_memory
    raises, the memory is in SQLite but NOT in the vector index.

    Single-copy embeddings (plan §10.2): the gap is never silently
    backfilled — SQLite carries no vector to backfill FROM.  A fresh
    index republishes canonical content, counts the missing vector, and
    the memory stays vector-invisible until an explicit
    ``mem-core re-embed`` regenerates it.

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
    # not indexed() which triggers _synchronize).
    lance_count = index._table.count_rows()
    assert lance_count == 0

    store.close()
    index.close()

    # Reopen with a fresh index — _synchronize republishes canonical
    # content but the missing vector is reported, never invented:
    # the memory stays vector-invisible until an explicit re-embed
    # regenerates it (plan §10.2).
    reopened = LanceDBIndex(db_path, dim=2)
    try:
        # Content is republished for the lexical leg, but the diverged
        # memory's vector is never invented — it stays vector-invisible
        # until an explicit re-embed regenerates it (plan §10.2).
        assert asyncio.run(reopened.indexed()) == 0
        assert asyncio.run(reopened.vector_ids()) == set()
        assert asyncio.run(reopened.search([1.0, 0.0])) == []
    finally:
        reopened.close()
