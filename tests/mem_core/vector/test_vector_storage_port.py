"""The :class:`~mem_core.ports.VectorStorage` port (plan 2026-12-22).

``FakeStorage`` is a dict-backed THIRD storage: it implements the port
and nothing else.  It proves the port is open — a store that is neither
vec0 nor Lance is a ``VectorStorage`` as far as ``isinstance`` and the
adapters are concerned.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import sqlite3
import typing
from collections.abc import Iterable

import pytest

from mem_core.ports import VectorRow, VectorStorage
from mem_core.storage.relational_store import RelationalStore
from mem_core.types import Memory
from mem_core.vector.errors import VectorIndexError
from mem_core.vector.lance_storage import LanceStorage
from mem_core.vector.vec0_storage import Vec0Storage

DIM = 4


def _row(mid: str, vector: list[float] | None = None) -> VectorRow:
    return (mid, "proj-x", "t1", vector if vector is not None else [0.1] * DIM)


class FakeStorage:
    """In-memory VectorStorage: id -> vector, scope kept as given."""

    def __init__(self, rows: Iterable[VectorRow] = ()) -> None:
        self.rows: dict[str, VectorRow] = {row[0]: row for row in rows}
        self.dim: int = DIM
        self.write_calls: list[tuple[int, bool]] = []

    async def has_vectors(self) -> bool:
        return bool(self.rows)

    async def declared_dim(self) -> int | None:
        return self.dim

    async def read_vectors(self) -> tuple[int, list[VectorRow]]:
        return self.dim, list(self.rows.values())

    async def write_vectors(
        self,
        rows: Iterable[VectorRow],
        *,
        replace_all: bool = False,
    ) -> int:
        written = 0
        self.write_calls.append((len(list(rows)), replace_all))
        if replace_all:
            self.rows = {}
        for row in rows:
            if replace_all or row[0] not in self.rows:
                self.rows[row[0]] = row
                written += 1
        return written

    async def vector_ids(self) -> set[str]:
        return set(self.rows)

    async def recreate_for_dim(self, dim: int) -> None:
        self.rows = {}
        self.dim = dim

    async def has_scope_columns(self) -> bool:
        return True


def test_fake_storage_is_a_vector_storage() -> None:
    """A third storage satisfies the runtime-checkable port."""
    assert isinstance(FakeStorage(), VectorStorage)


def test_fake_storage_is_open_for_any_storage() -> None:
    """``FakeStorage`` is a plain class: no adapter base, no engine import."""
    assert isinstance(FakeStorage([_row("m1")]).rows, dict)


def test_port_row_shape() -> None:
    """``VectorRow`` is the 4-tuple both shipped readers return."""
    row: VectorRow = ("m1", "proj-x", "t1", [0.1] * DIM)
    assert typing.get_origin(VectorRow) is tuple
    assert row[0] == "m1" and len(row[3]) == DIM


# ---------------------------------------------------------------------------
# Vec0Storage — the shipped SQLite adapter
# ---------------------------------------------------------------------------


class TestVec0Storage:
    """The port contract on a real vec0 table (``store="sqlite"``)."""

    def test_read_after_write_round_trips(self, tmp_path: typing.Any) -> None:
        store = Vec0Storage(tmp_path / "db.sqlite", dim=DIM)
        try:
            assert asyncio.run(store.has_vectors()) is False
            assert asyncio.run(store.read_vectors()) == (DIM, [])
            assert asyncio.run(store.write_vectors([_row("m1"), _row("m2")])) == 2
            dim, rows = asyncio.run(store.read_vectors())
            assert dim == DIM
            assert [(r[0], r[1], r[2], len(r[3])) for r in rows] == [
                ("m1", "proj-x", "t1", DIM),
                ("m2", "proj-x", "t1", DIM),
            ]
            assert asyncio.run(store.has_vectors()) is True
            assert asyncio.run(store.vector_ids()) == {"m1", "m2"}
        finally:
            store.close()

    def test_insert_missing_never_overwrites(self, tmp_path: typing.Any) -> None:
        """An id the store already carries keeps ITS vector."""
        conn = sqlite3.connect(":memory:")
        store = Vec0Storage(dim=DIM, conn=conn)
        asyncio.run(store.write_vectors([("m1", "p", "t", [0.5] * DIM)]))
        written = asyncio.run(store.write_vectors([("m1", "p", "t", [0.9] * DIM)]))
        assert written == 0
        _dim, rows = asyncio.run(store.read_vectors())
        assert rows[0][3] == pytest.approx([0.5] * DIM)

    def test_width_mismatch_refuses_typed(self, tmp_path: typing.Any) -> None:
        conn = sqlite3.connect(":memory:")
        store = Vec0Storage(dim=DIM, conn=conn)
        asyncio.run(store.write_vectors([_row("m1")]))
        with pytest.raises(VectorIndexError, match="re-embed"):
            asyncio.run(store.write_vectors([("m2", "p", "t", [0.1] * (DIM + 8))]))
        # Nothing was written and the store is intact.
        assert asyncio.run(store.vector_ids()) == {"m1"}

    def test_stale_source_whose_ids_are_present_writes_nothing(
        self, tmp_path: typing.Any
    ) -> None:
        """A mismatched-width source with only known ids raises nothing."""
        conn = sqlite3.connect(":memory:")
        store = Vec0Storage(dim=DIM, conn=conn)
        asyncio.run(store.write_vectors([_row("m1")]))
        assert (
            asyncio.run(store.write_vectors([("m1", "p", "t", [0.1] * (DIM + 8))])) == 0
        )

    def test_replace_all_rollback_keeps_previous_rows(
        self, tmp_path: typing.Any
    ) -> None:
        """A failure inside replace_all rolls the DROP back."""
        conn = sqlite3.connect(":memory:")
        store = Vec0Storage(dim=DIM, conn=conn)
        asyncio.run(store.write_vectors([_row("m1")]))
        broken = ("m2", "p", "t", "not-a-vector")  # type: ignore[list-item]
        with pytest.raises(Exception):
            asyncio.run(store.write_vectors([broken], replace_all=True))  # type: ignore[arg-type]
        assert asyncio.run(store.vector_ids()) == {"m1"}

    def test_replace_all_follows_rows_exactly(self) -> None:
        conn = sqlite3.connect(":memory:")
        store = Vec0Storage(dim=DIM, conn=conn)
        asyncio.run(store.write_vectors([_row("m1"), _row("m2")]))
        assert asyncio.run(store.write_vectors([_row("m2")], replace_all=True)) == 1
        assert asyncio.run(store.vector_ids()) == {"m2"}

    def test_has_vectors_missing_file_and_missing_table(
        self, tmp_path: typing.Any
    ) -> None:
        assert (
            asyncio.run(
                Vec0Storage(tmp_path / "none.sqlite", create=False).has_vectors()
            )
            is False
        )
        db = tmp_path / "plain.sqlite"
        sqlite3.connect(db).close()
        feed = Vec0Storage(db, dim=DIM, create=False)
        try:
            assert asyncio.run(feed.has_vectors()) is False
            assert asyncio.run(feed.read_vectors()) == (0, [])
            assert asyncio.run(feed.declared_dim()) is None
            # create=False left no table behind.
            probe = sqlite3.connect(db)
            assert (
                probe.execute(
                    "SELECT 1 FROM sqlite_master WHERE name='memories_vec'"
                ).fetchone()
                is None
            )
            probe.close()
        finally:
            feed.close()

    def test_recreate_for_dim_and_scope_flag(self) -> None:
        conn = sqlite3.connect(":memory:")
        store = Vec0Storage(dim=DIM, conn=conn)
        asyncio.run(store.write_vectors([_row("m1")]))
        asyncio.run(store.recreate_for_dim(DIM + 2))
        assert asyncio.run(store.declared_dim()) == DIM + 2
        assert asyncio.run(store.has_vectors()) is False
        assert asyncio.run(store.has_scope_columns()) is True
        assert isinstance(store, VectorStorage)


# ---------------------------------------------------------------------------
# LanceStorage — the shipped Lance adapter
# ---------------------------------------------------------------------------


def _require_lance() -> None:
    """Skip optional tests locally, but fail a required-Lance CI environment."""
    if importlib.util.find_spec("lancedb") is None:
        if os.environ.get("MEM_CORE_REQUIRE_LANCEDB") == "1":
            pytest.fail("LanceDB tests require the installed lancedb extra")
        pytest.skip("Install the lancedb extra to run the Lance-store cells")


def _canonical_db(path: typing.Any, ids: list[str]) -> None:
    """A canonical SQLite db carrying the given memory ids (no vectors)."""
    store = RelationalStore(str(path))
    for mid in ids:
        asyncio.run(store.upsert_topic("t1", "proj-x", "Project x"))
        asyncio.run(
            store.append(
                Memory(
                    memory_id=mid,
                    project="proj-x",
                    topic_id="t1",
                    content=f"text {mid}",
                    embedding=None,
                    idempotency_key=f"idem-{mid}",
                    embedding_model_id="fake-0",
                )
            )
        )
    store.close()


def _lance(tmp_path: typing.Any, ids: list[str]) -> LanceStorage:
    db = tmp_path / "lance.sqlite"
    _canonical_db(db, ids)
    storage = LanceStorage(db, dim=DIM)
    # The engine owns the table schema; for a storage-only test the
    # empty table is published through the real engine hook.
    from mem_core.vector.lancedb_index import LanceDBIndex

    engine = LanceDBIndex(db, dim=DIM, synchronize=False)
    engine.close()
    return storage


class TestLanceStorage:
    """The port contract on a real Lance table (``store="lance"``)."""

    @pytest.fixture(autouse=True)
    def _lance_extra(self) -> None:
        _require_lance()

    def test_read_after_write_round_trips(self, tmp_path: typing.Any) -> None:
        storage = _lance(tmp_path, ["m1", "m2"])
        try:
            assert asyncio.run(storage.has_vectors()) is False
            assert asyncio.run(storage.declared_dim()) == DIM
            assert asyncio.run(storage.write_vectors([_row("m1"), _row("m2")])) == 2
            dim, rows = asyncio.run(storage.read_vectors())
            assert dim == DIM
            assert sorted(r[0] for r in rows) == ["m1", "m2"]
            # Canonical scope wins over the row's scope values.
            assert {r[1] for r in rows} == {"proj-x"}
            assert asyncio.run(storage.has_vectors()) is True
            assert asyncio.run(storage.vector_ids()) == {"m1", "m2"}
        finally:
            storage.close()

    def test_insert_missing_never_overwrites(self, tmp_path: typing.Any) -> None:
        storage = _lance(tmp_path, ["m1"])
        try:
            asyncio.run(storage.write_vectors([("m1", "p", "t", [0.5] * DIM)]))
            assert (
                asyncio.run(storage.write_vectors([("m1", "p", "t", [0.9] * DIM)])) == 0
            )
            rows = asyncio.run(storage.read_vectors())[1]
            assert rows[0][3] == pytest.approx([0.5] * DIM, abs=1e-6)
        finally:
            storage.close()

    def test_width_mismatch_refuses_typed(self, tmp_path: typing.Any) -> None:
        storage = _lance(tmp_path, ["m1"])
        try:
            asyncio.run(storage.write_vectors([_row("m1")]))
            with pytest.raises(VectorIndexError, match="re-embed"):
                asyncio.run(
                    storage.write_vectors([("m2", "p", "t", [0.1] * (DIM + 8))])
                )
            assert asyncio.run(storage.vector_ids()) == {"m1"}
        finally:
            storage.close()

    def test_null_row_receives_its_vector(self, tmp_path: typing.Any) -> None:
        """A content-only (NULL vector) row is filled, not skipped."""
        db = tmp_path / "null.sqlite"
        _canonical_db(db, ["m1"])
        from mem_core.vector.lancedb_index import LanceDBIndex

        engine = LanceDBIndex(db, dim=DIM)  # publishes m1 content-only
        try:
            assert asyncio.run(engine.vector_ids()) == set()
            storage = engine._lance_store
            assert asyncio.run(storage.write_vectors([_row("m1")])) == 1
            assert asyncio.run(storage.vector_ids()) == {"m1"}
        finally:
            engine.close()

    def test_replace_all_refuses(self, tmp_path: typing.Any) -> None:
        storage = _lance(tmp_path, ["m1"])
        try:
            with pytest.raises(VectorIndexError, match="replace_all"):
                asyncio.run(storage.write_vectors([_row("m1")], replace_all=True))
        finally:
            storage.close()

    def test_orphan_id_is_skipped(self, tmp_path: typing.Any) -> None:
        """A row with no canonical memory is never published."""
        storage = _lance(tmp_path, ["m1"])
        try:
            assert asyncio.run(storage.write_vectors([_row("ghost")])) == 0
            assert asyncio.run(storage.vector_ids()) == set()
        finally:
            storage.close()

    def test_isinstance_and_missing_table_reads_empty(
        self, tmp_path: typing.Any
    ) -> None:
        db = tmp_path / "plain.sqlite"
        _canonical_db(db, [])
        storage = LanceStorage(db, dim=DIM)
        try:
            assert isinstance(storage, VectorStorage)
            assert asyncio.run(storage.read_vectors()) == (0, [])
            assert asyncio.run(storage.has_vectors()) is False
            assert (
                asyncio.run(storage.write_vectors([_row("m1")])) == 0
            )  # no hook: no table
        finally:
            storage.close()


# ---------------------------------------------------------------------------
# The port is OPEN: a third storage feeds both engines (plan 2026-12-22 §4)
# ---------------------------------------------------------------------------


def test_third_storage_feeds_the_lance_engine(tmp_path: typing.Any) -> None:
    """``FakeStorage`` publishes into a Lance table through the port."""
    _require_lance()
    from mem_core.vector.lancedb_index import LanceDBIndex

    db = tmp_path / "third-lance.sqlite"
    _canonical_db(db, ["m1", "m2"])
    feed = FakeStorage([_row("m1"), _row("m2")])
    engine = LanceDBIndex(db, dim=DIM, synchronize=False, feed=feed)
    try:
        engine._synchronize()
        assert asyncio.run(engine.vector_ids()) == {"m1", "m2"}
        hits = asyncio.run(engine.search([0.1] * DIM, k=2))
        assert {hit.memory_id for hit in hits} == {"m1", "m2"}
        # The engine read the feed through the port (one read).
        assert len(feed.write_calls) == 0  # a feed is only read
    finally:
        engine.close()


def test_third_storage_feeds_the_vec0_engine(tmp_path: typing.Any) -> None:
    """``FakeStorage`` copies home into vec0 through the port."""
    from mem_core.vector.sqlite_vec_index import SqliteVecIndex

    db = tmp_path / "third-vec0.sqlite"
    _canonical_db(db, ["m1"])
    source = FakeStorage([_row("m1")])
    index = SqliteVecIndex(str(db), dim=DIM, store="sqlite", lance_source=source)
    try:
        index.synchronize()
        assert asyncio.run(index.vector_ids()) == {"m1"}
        hits = asyncio.run(index.search([0.1] * DIM, k=1))
        assert [hit.memory_id for hit in hits] == ["m1"]
    finally:
        index.close()


def test_home_copy_refuses_a_width_mismatch_typed(tmp_path: typing.Any) -> None:
    """The Lance -> vec0 home copy refuses mismatched widths at the port."""
    from mem_core.vector.sqlite_vec_index import SqliteVecIndex

    db = tmp_path / "home-width.sqlite"
    _canonical_db(db, ["m1"])
    source = FakeStorage([("m1", "p", "t", [0.1] * (DIM + 8))])
    index = SqliteVecIndex(str(db), dim=DIM, store="sqlite", lance_source=source)
    try:
        with pytest.raises(VectorIndexError, match="re-embed"):
            index.synchronize()
        assert asyncio.run(index.vector_ids()) == set()
    finally:
        index.close()


# ---------------------------------------------------------------------------
# vec0_has_rows propagation: factory -> feed -> published (plan §4 follow-up)
# ---------------------------------------------------------------------------

from mem_core.config import VectorIndexConfig  # noqa: E402
from mem_core.vector.factory import build_vector_index  # noqa: E402


def _lance_engine_config() -> VectorIndexConfig:
    return VectorIndexConfig(store="lance", backend="lancedb")


def test_factory_feed_publishes_vec0_rows(tmp_path: typing.Any) -> None:
    """vec0 rows present: the Lance engine gets a feed and publishes them."""
    _require_lance()
    db = tmp_path / "feed.db"
    _canonical_db(db, ["m1"])
    vec0 = Vec0Storage(db, dim=DIM)
    vec0.write_vectors_sync([_row("m1")])
    vec0.close()
    engine = build_vector_index(db, dim=DIM, config=_lance_engine_config())
    try:
        assert engine._feed is not None
        assert asyncio.run(engine.vector_ids()) == {"m1"}
        assert asyncio.run(engine._lance_store.has_vectors()) is True
    finally:
        engine.close()


def test_factory_without_vec0_rows_has_no_feed(tmp_path: typing.Any) -> None:
    """No vec0 table: standalone Lance, the feed stays None."""
    _require_lance()
    db = tmp_path / "nofeed.db"
    _canonical_db(db, ["m1"])
    engine = build_vector_index(db, dim=DIM, config=_lance_engine_config())
    try:
        assert engine._feed is None
        assert asyncio.run(engine.vector_ids()) == set()
        probe = sqlite3.connect(str(db))
        try:
            assert (
                probe.execute(
                    "SELECT 1 FROM sqlite_master WHERE name='memories_vec'"
                ).fetchone()
                is None
            )
        finally:
            probe.close()
    finally:
        engine.close()


def test_factory_feed_probe_failure_is_not_swallowed(
    tmp_path: typing.Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A broken vec0 extension raises instead of reporting 'no rows'."""
    _require_lance()
    import mem_core.vector.vec0_storage as vec0_module

    db = tmp_path / "broken.db"
    _canonical_db(db, ["m1"])

    def _boom(_conn: sqlite3.Connection) -> None:
        raise sqlite3.OperationalError("no such module: vec0")

    monkeypatch.setattr(vec0_module, "load_vec0", _boom)
    with pytest.raises(sqlite3.OperationalError, match="no such module"):
        build_vector_index(db, dim=DIM, config=_lance_engine_config())


# ---------------------------------------------------------------------------
# Layering: storage adapters never import the engines (plan §5 import cycle)
# ---------------------------------------------------------------------------

import ast  # noqa: E402
from pathlib import Path as _Path  # noqa: E402


def test_storage_adapters_import_no_engine_or_lance_module() -> None:
    """Storage modules import neither engine adapter nor Lance at import."""
    import mem_core.vector.vec0_storage as vec0_module

    vector_dir = _Path(vec0_module.__file__).parent
    offenders: list[str] = []
    for name in ("vec0_storage.py", "lance_storage.py"):
        tree = ast.parse((vector_dir / name).read_text())
        for node in tree.body:
            targets: list[str] = []
            if isinstance(node, ast.Import):
                targets += [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                targets.append(node.module)
            offenders += [
                t
                for t in targets
                if "lancedb" in t or t.endswith(("sqlite_vec_index", "lancedb_index"))
            ]
    assert not offenders, offenders


# ---------------------------------------------------------------------------
# Referee checks added to the plan (cycle guard, :memory:, no-op switch)
# ---------------------------------------------------------------------------


def test_ports_module_imports_no_engine_module() -> None:
    """Cycle guard: ports.py imports nothing from vector/ or storage/."""
    import mem_core.ports as ports_module

    tree = ast.parse(_Path(ports_module.__file__).read_text())
    modules: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            modules += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
    offenders = [
        m for m in modules if m.startswith(("mem_core.vector", "mem_core.storage"))
    ]
    assert not offenders, offenders


def test_in_memory_store_reads_its_own_connection() -> None:
    """A :memory: Vec0Storage has_vectors never resolves a path."""
    conn = sqlite3.connect(":memory:")
    store = Vec0Storage(dim=DIM, conn=conn)
    assert store.db_path is None
    assert asyncio.run(store.has_vectors()) is False
    asyncio.run(store.write_vectors([_row("m1")]))
    assert asyncio.run(store.has_vectors()) is True
    assert asyncio.run(store.read_vectors())[0] == DIM


def test_in_memory_engine_answers_after_index() -> None:
    """``:memory:`` build, index, search in one process still works."""
    from mem_core.vector.sqlite_vec_index import SqliteVecIndex

    index = SqliteVecIndex(":memory:", dim=DIM)
    try:
        asyncio.run(index.index_memory("mem-1", [0.1] * DIM))
        hits = asyncio.run(index.search([0.1] * DIM, k=10))
        assert [hit.memory_id for hit in hits] == ["mem-1"]
    finally:
        index.close()


def test_same_store_switch_writes_nothing(tmp_path: typing.Any) -> None:
    """A restart under the same stores copies nothing (no-op switch).

    First startup publishes the feed's rows; the next startup finds
    every id already carried and ``write_vectors`` returns 0 — the
    copy-first path is not a per-startup rewrite.
    """
    _require_lance()
    from mem_core.vector.lancedb_index import LanceDBIndex

    db = tmp_path / "noop.db"
    _canonical_db(db, ["m1", "m2"])
    vec0 = Vec0Storage(db, dim=DIM)
    vec0.write_vectors_sync([_row("m1"), _row("m2")])
    vec0.close()
    engine = LanceDBIndex(db, dim=DIM, synchronize=False, vec0_db_path=db)
    try:
        engine._synchronize()
        assert asyncio.run(engine.vector_ids()) == {"m1", "m2"}
        assert engine._write_feed() == 0
        # And the store of record was not rewritten: same vectors.
        _dim, rows = engine._lance_store.read_vectors_sync()
        assert {r[0] for r in rows} == {"m1", "m2"}
    finally:
        engine.close()


def test_factory_feed_is_released_on_close(tmp_path: typing.Any) -> None:
    """The factory-composed vec0 feed closes with the engine.

    The feed is a private connection the engine did not open itself;
    ``close()`` must release it (a leaked connection keeps the WAL
    files pinned on Windows) — the engine raises on a closed handle
    the same way ``LanceDBIndex._guard`` does after ``close()``.
    """
    _require_lance()
    db = tmp_path / "feed-close.db"
    _canonical_db(db, ["m1"])
    vec0 = Vec0Storage(db, dim=DIM)
    vec0.write_vectors_sync([_row("m1")])
    vec0.close()
    engine = build_vector_index(db, dim=DIM, config=_lance_engine_config())
    feed = engine._feed
    assert feed is not None
    engine.close()
    assert engine._feed is None
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        feed.conn.execute("SELECT 1")  # type: ignore[union-attr]
