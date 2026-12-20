"""Tests for FTS5 LexicalIndex adapter.

Port conformance, fts5_escape (verbatim), search correctness, scope,
empty store, trigger-sync (RELATIONALSTORE APPEND → IMMEDIATELY
SEARCHABLE), UPDATE/DELETE triggers, injection safety, indexed(), rank.
"""

from __future__ import annotations

import asyncio
import math
import pathlib
import random
import sqlite3
import typing

import pytest

from mem_core.lexical.fts5_index import FTS5Index, fts5_escape
from mem_core.ports import LexicalIndex
from mem_core.storage.migrations import apply_migrations
from mem_core.storage.relational_store import RelationalStore
from mem_core.types import Memory, Scope

if typing.TYPE_CHECKING:
    pass

# ---------------------------------------------------------------------------
# Fixtures (ported from test_vector_index.py shared suite)
# ---------------------------------------------------------------------------

_DIM_DEFAULT = 10


def _fake_embedding(seed: int, dim: int = _DIM_DEFAULT) -> list[float]:
    rng = random.Random(seed)
    vec = [rng.gauss(0, 1) for _ in range(dim)]
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm else [0.0] * dim


def _make_memory(
    memory_id: str = "mem-1",
    project: str = "proj",
    topic_id: str = "topic-1",
    content: str = "test content",
    embedding: list[float] | None = None,
    idempotency_key: str = "idem-1",
) -> Memory:
    from datetime import UTC, datetime

    return Memory(
        memory_id=memory_id,
        project=project,
        topic_id=topic_id,
        content=content,
        embedding=embedding or [0.1] * _DIM_DEFAULT,
        idempotency_key=idempotency_key,
        embedding_model_id="fake-0",
        event_from=datetime.now(UTC).isoformat(),
        created_at=datetime.now(UTC).isoformat(),
    )


def _create_schema(db_path: str) -> None:
    conn = sqlite3.connect(db_path)
    apply_migrations(conn)
    conn.commit()
    conn.close()


def _populate_scoped_store(db_path: str) -> list[Memory]:
    store = RelationalStore(db_path)
    try:
        asyncio.run(
            store.upsert_topic("t1", "proj-x", "Topic X", category="c", subcategory="s")
        )
        asyncio.run(
            store.upsert_topic("t2", "proj-y", "Topic Y", category="c", subcategory="s")
        )
        mems: list[Memory] = []
        configs = [
            (
                "mx-1",
                "proj-x",
                "t1",
                "authentication tokens are stored in env",
                1,
            ),
            (
                "mx-2",
                "proj-x",
                "t1",
                "how to authenticate with oauth2",
                2,
            ),
            (
                "my-1",
                "proj-y",
                "t2",
                "api key management best practices",
                3,
            ),
            (
                "my-2",
                "proj-y",
                "t2",
                "rotate your api keys regularly",
                4,
            ),
        ]
        for mid, proj, tid, content, seed in configs:
            emb = _fake_embedding(seed, _DIM_DEFAULT)
            mem = _make_memory(
                memory_id=mid,
                project=proj,
                topic_id=tid,
                content=content,
                embedding=emb,
                idempotency_key=f"idem-{mid}",
            )
            asyncio.run(store.append(mem))
            mems.append(mem)
    finally:
        store.close()
    return mems


# ---------------------------------------------------------------------------
# Port conformance
# ---------------------------------------------------------------------------


class TestPortConformance:
    def test_isinstance_lexicalindex(self, tmp_path: pathlib.Path) -> None:
        db_path = str(tmp_path / "port.db")
        _create_schema(db_path)
        idx = FTS5Index(db_path)
        try:
            assert isinstance(idx, LexicalIndex)
        finally:
            idx.close()

    def test_all_port_methods_present(self, tmp_path: pathlib.Path) -> None:
        db_path = str(tmp_path / "port.db")
        _create_schema(db_path)
        idx = FTS5Index(db_path)
        try:
            assert hasattr(idx, "search")
            assert hasattr(idx, "index_memory")
            assert hasattr(idx, "indexed")
        finally:
            idx.close()


# ---------------------------------------------------------------------------
# fts5_escape — verbatim port from eval
# ---------------------------------------------------------------------------


class TestFts5Escape:
    def test_basic_question(self) -> None:
        assert fts5_escape("What is the API key?") == (
            '"What" OR "is" OR "the" OR "API" OR "key"'
        )

    def test_no_word_tokens(self) -> None:
        assert fts5_escape("??? — — ???") == ""

    def test_quotes_and_parens(self) -> None:
        assert fts5_escape('say "hi" (now)') == '"say" OR "hi" OR "now"'

    def test_alphanumeric_mixed(self) -> None:
        result = fts5_escape("user_123@example.com")
        assert result == '"user_123" OR "example" OR "com"'

    def test_empty_string(self) -> None:
        assert fts5_escape("") == ""


# ---------------------------------------------------------------------------
# Empty store / empty query
# ---------------------------------------------------------------------------


class TestEmptyStore:
    def test_empty_search(self, tmp_path: pathlib.Path) -> None:
        db_path = str(tmp_path / "empty.db")
        _create_schema(db_path)
        idx = FTS5Index(db_path)
        try:
            assert asyncio.run(idx.search("authentication")) == []
        finally:
            idx.close()

    def test_empty_indexed_count(self, tmp_path: pathlib.Path) -> None:
        db_path = str(tmp_path / "empty.db")
        _create_schema(db_path)
        idx = FTS5Index(db_path)
        try:
            assert asyncio.run(idx.indexed()) == 0
        finally:
            idx.close()


class TestSeedOnCreate:
    """Seed semantics: FTS5 rows backfill only when the table is created.

    Wave-B finding 3: _ensure_fts5_schema used to run the seed INSERT
    unconditionally on every construction — a write transaction on a
    read path.  Now: seed only when the FTS5 table was just created,
    and attachment to an existing DB is write-free.
    """

    def test_rows_before_index_found(self, tmp_path: pathlib.Path) -> None:
        """Memory rows that pre-date the FTS5 table are recallable.

        This is the property the seed exists to guarantee: populate a
        store WITHOUT any FTS5 index, then attach — the rows must be
        searchable immediately (seed-on-create backfills the fresh
        table).
        """
        db_path = str(tmp_path / "pre_rows.db")
        _create_schema(db_path)
        store = RelationalStore(db_path)
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Topic"))
            mem = _make_memory(
                memory_id="mem-first",
                topic_id="t1",
                content="pre-existing searchable token quixotic",
                idempotency_key="idem-first",
            )
            asyncio.run(store.append(mem))
        finally:
            store.close()

        # No FTS5 table exists yet — first attach creates it and seeds.
        idx = FTS5Index(db_path)
        try:
            hits = asyncio.run(idx.search("quixotic", k=10))
            assert len(hits) == 1
            assert hits[0].memory_id == "mem-first"
            assert asyncio.run(idx.indexed()) == 1
        finally:
            idx.close()

    def test_reopen_write_neutral(
        self,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Reattach to an existing FTS5 DB performs no write transaction.

        Proven two ways: construction succeeds while another connection
        holds the write lock (BEGIN IMMEDIATE — readers proceed under
        WAL), and a read-only connection can recall.  Both would fail
        with the old always-seed behavior with 'database is locked' /
        'attempt to write a readonly database'.
        """
        db_path = str(tmp_path / "reopen.db")
        _create_schema(db_path)
        store = RelationalStore(db_path)
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Topic"))
            mem = _make_memory(
                memory_id="mem-locked",
                topic_id="t1",
                content="locked token zenzizenzic",
                idempotency_key="idem-locked",
            )
            asyncio.run(store.append(mem))
        finally:
            store.close()

        # First attach: table created + seeded.
        idx = FTS5Index(db_path)
        idx.close()

        writer_conn = sqlite3.connect(db_path)
        try:
            writer_conn.execute("BEGIN IMMEDIATE")  # hold the write lock
            # Single-copy embeddings (plan §10, L5b): the memories table
            # has no embedding column — migration 005 dropped it.
            writer_conn.execute(
                "INSERT INTO memories ("
                "memory_id, project, topic_id, content, "
                "idempotency_key, embedding_model_id, "
                "source_uri, span, observed_at, importance, "
                "event_from, event_to, created_at, "
                "category, sub_category, room_id, expired_at) "
                "VALUES ('m2', 'proj', 't1', 'background insert', "
                "'ik2', 'fake', NULL, NULL, "
                "NULL, 1.0, NULL, '2025-01-01T00:00:00+00:00', "
                "'now', NULL, NULL, '', NULL)"
            )
            idx2 = FTS5Index(db_path)
            try:
                hits = asyncio.run(idx2.search("zenzizenzic", k=10))
                assert len(hits) == 1
                assert hits[0].memory_id == "mem-locked"
            finally:
                idx2.close()
        finally:
            writer_conn.rollback()
            writer_conn.close()

        # Read-only attach: recall must work with the schema already in
        # place — executescript is a DDL no-op when every object exists,
        # and seed-on-create never attempts the previously unconditional
        # seed INSERT ('attempt to write a readonly database').
        import mem_core.lexical.fts5_index as fts5_module

        real_connect = sqlite3.connect

        def _ro_connect(path: object, *args: object, **kwargs: object) -> object:
            if str(path) == db_path:
                return real_connect(
                    f"file:{db_path}?mode=ro", uri=True, check_same_thread=False
                )
            return real_connect(path, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(fts5_module.sqlite3, "connect", _ro_connect)
        try:
            idx_ro = FTS5Index(db_path)
            try:
                hits_ro = asyncio.run(idx_ro.search("zenzizenzic", k=10))
                assert len(hits_ro) == 1
                assert hits_ro[0].memory_id == "mem-locked"
                assert asyncio.run(idx_ro.indexed()) >= 1
            finally:
                idx_ro.close()
        finally:
            monkeypatch.undo()


# ---------------------------------------------------------------------------
# Trigger-sync parity (THE gate test)
# ---------------------------------------------------------------------------


class TestTriggerSyncParity:
    def test_append_via_relational_store_searchable(
        self, tmp_path: pathlib.Path
    ) -> None:
        db_path = str(tmp_path / "trigger_sync.db")
        _create_schema(db_path)
        store = RelationalStore(db_path)
        try:
            asyncio.run(
                store.upsert_topic("t-auth", "proj-x", "Authentication", "c", "s")
            )
            mem = _make_memory(
                memory_id="mem-trigger",
                project="proj-x",
                topic_id="t-auth",
                content="how to authenticate with oauth2 tokens",
                idempotency_key="idem-trigger",
            )
            asyncio.run(store.append(mem))
        finally:
            store.close()
        idx = FTS5Index(db_path)
        try:
            hits = asyncio.run(idx.search("oauth2 tokens", k=10))
            assert len(hits) == 1
            assert hits[0].memory_id == "mem-trigger"
            assert asyncio.run(idx.indexed()) == 1
        finally:
            idx.close()

    def test_multiple_append_searchable(self, tmp_path: pathlib.Path) -> None:
        db_path = str(tmp_path / "trigger_multi.db")
        _create_schema(db_path)
        store = RelationalStore(db_path)
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Topic", "c", "s"))
            for i in range(3):
                mem = _make_memory(
                    memory_id=f"mem-sync-{i}",
                    project="proj",
                    topic_id="t1",
                    content=f"searchable content number {i}",
                    idempotency_key=f"idem-sync-{i}",
                )
                asyncio.run(store.append(mem))
        finally:
            store.close()
        idx = FTS5Index(db_path)
        try:
            hits = asyncio.run(idx.search("searchable content", k=10))
            assert len(hits) == 3
            assert asyncio.run(idx.indexed()) == 3
        finally:
            idx.close()


# ---------------------------------------------------------------------------
# UPDATE trigger
# ---------------------------------------------------------------------------


class TestUpdateTrigger:
    def test_update_content_synced(self, tmp_path: pathlib.Path) -> None:
        db_path = str(tmp_path / "update_trigger.db")
        _create_schema(db_path)
        store = RelationalStore(db_path)
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Topic", "c", "s"))
            mem = _make_memory(
                memory_id="mem-update",
                project="proj",
                topic_id="t1",
                content="original content about auth",
                idempotency_key="idem-update",
            )
            asyncio.run(store.append(mem))
        finally:
            store.close()
        idx = FTS5Index(db_path)
        try:
            hits = asyncio.run(idx.search("original", k=10))
            assert len(hits) == 1
            # Update via direct SQL.
            conn = sqlite3.connect(db_path)
            conn.execute(
                "UPDATE memories SET content = ? WHERE memory_id = ?",
                ("updated content about oauth2", "mem-update"),
            )
            conn.commit()
            conn.close()
            hits = asyncio.run(idx.search("updated", k=10))
            assert len(hits) == 1
            assert hits[0].memory_id == "mem-update"
            # Old content no longer matches.
            assert len(asyncio.run(idx.search("original", k=10))) == 0
        finally:
            idx.close()


# ---------------------------------------------------------------------------
# DELETE trigger
# ---------------------------------------------------------------------------


class TestDeleteTrigger:
    def test_delete_removes_from_fts5(self, tmp_path: pathlib.Path) -> None:
        db_path = str(tmp_path / "delete_trigger.db")
        _create_schema(db_path)
        store = RelationalStore(db_path)
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Topic", "c", "s"))
            for i in range(3):
                mem = _make_memory(
                    memory_id=f"mem-del-{i}",
                    project="proj",
                    topic_id="t1",
                    content=f"content number {i}",
                    idempotency_key=f"idem-del-{i}",
                )
                asyncio.run(store.append(mem))
        finally:
            store.close()
        idx = FTS5Index(db_path)
        try:
            assert len(asyncio.run(idx.search("content", k=10))) == 3
            conn = sqlite3.connect(db_path)
            conn.execute("DELETE FROM memories WHERE memory_id = ?", ("mem-del-1",))
            conn.commit()
            conn.close()
            hits = asyncio.run(idx.search("content", k=10))
            assert len(hits) == 2
            ids = {h.memory_id for h in hits}
            assert "mem-del-1" not in ids
        finally:
            idx.close()

    def test_delete_persists_across_reopen(self, tmp_path: pathlib.Path) -> None:
        """Deleted memory stays unsearchable after close → reopen.

        Verifies the _ad trigger's 'delete' command form and the
        seeding guard (only seed when FTS5 table is empty) work
        together: a deleted rowid should never reappear in search
        results when a fresh adapter opens the same DB file.
        """
        db_path = str(tmp_path / "delete_reopen.db")
        _create_schema(db_path)
        store = RelationalStore(db_path)
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Topic", "c", "s"))
            mem = _make_memory(
                memory_id="mem-del-reopen",
                project="proj",
                topic_id="t1",
                content="unique deletion token xyzzy_delete_me",
                idempotency_key="idem-del-reopen",
            )
            asyncio.run(store.append(mem))
        finally:
            store.close()

        # Verify searchable, then delete.
        idx = FTS5Index(db_path)
        try:
            hits = asyncio.run(idx.search("xyzzy_delete_me", k=10))
            assert len(hits) == 1
            assert hits[0].memory_id == "mem-del-reopen"
        finally:
            idx.close()

        conn = sqlite3.connect(db_path)
        conn.execute("DELETE FROM memories WHERE memory_id = ?", ("mem-del-reopen",))
        conn.commit()
        conn.close()

        # Reopen adapter: seeded only on fresh (empty) FTS5 table.
        idx2 = FTS5Index(db_path)
        try:
            # Deleted memory's terms must not be searchable.
            hits = asyncio.run(idx2.search("xyzzy_delete_me", k=10))
            assert len(hits) == 0, (
                f"Deleted memory 'mem-del-reopen' terms still searchable "
                f"after reopen: {hits}"
            )
            assert asyncio.run(idx2.indexed()) == 0
        finally:
            idx2.close()


# ---------------------------------------------------------------------------
# Search correctness
# ---------------------------------------------------------------------------


class TestSearchCorrectness:
    def test_bm25_ranking(self, tmp_path: pathlib.Path) -> None:
        _populate_scoped_store(str(tmp_path / "search.db"))
        idx = FTS5Index(str(tmp_path / "search.db"))
        try:
            hits = asyncio.run(idx.search("api key", k=10))
            assert len(hits) == 2
            assert hits[0].memory_id == "my-1"
            assert hits[1].memory_id == "my-2"
        finally:
            idx.close()

    def test_exact_token_matching(self, tmp_path: pathlib.Path) -> None:
        """FTS5 quoted tokens are exact — 'authenticate' ≠ 'authentication'."""
        _populate_scoped_store(str(tmp_path / "search.db"))
        idx = FTS5Index(str(tmp_path / "search.db"))
        try:
            hits = asyncio.run(idx.search("authenticate", k=10))
            # mx-2 has token "authenticate"; mx-1 has "authentication" (diff).
            assert len(hits) == 1
            assert hits[0].memory_id == "mx-2"
        finally:
            idx.close()

    def test_no_match_returns_empty(self, tmp_path: pathlib.Path) -> None:
        _populate_scoped_store(str(tmp_path / "search.db"))
        idx = FTS5Index(str(tmp_path / "search.db"))
        try:
            assert asyncio.run(idx.search("xyzzy plugh")) == []
        finally:
            idx.close()


# ---------------------------------------------------------------------------
# Scope pushdown
# ---------------------------------------------------------------------------


class TestScopePushdown:
    def test_no_scope_returns_all(self, tmp_path: pathlib.Path) -> None:
        _populate_scoped_store(str(tmp_path / "scope.db"))
        idx = FTS5Index(str(tmp_path / "scope.db"))
        try:
            assert len(asyncio.run(idx.search("api key", k=10))) == 2
        finally:
            idx.close()

    def test_project_scope(self, tmp_path: pathlib.Path) -> None:
        _populate_scoped_store(str(tmp_path / "scope.db"))
        idx = FTS5Index(str(tmp_path / "scope.db"))
        try:
            hits = asyncio.run(
                idx.search("api key", k=10, scope=Scope(project="proj-x"))
            )
            assert len(hits) == 0
        finally:
            idx.close()

    def test_topic_scope(self, tmp_path: pathlib.Path) -> None:
        _populate_scoped_store(str(tmp_path / "scope.db"))
        idx = FTS5Index(str(tmp_path / "scope.db"))
        try:
            hits = asyncio.run(
                idx.search("authenticate", k=10, scope=Scope(topic="t1"))
            )
            assert len(hits) == 1
            assert hits[0].memory_id == "mx-2"
        finally:
            idx.close()

    def test_project_and_topic_scope(self, tmp_path: pathlib.Path) -> None:
        _populate_scoped_store(str(tmp_path / "scope.db"))
        idx = FTS5Index(str(tmp_path / "scope.db"))
        try:
            hits = asyncio.run(
                idx.search(
                    "authenticate",
                    k=10,
                    scope=Scope(project="proj-x", topic="t1"),
                )
            )
            assert len(hits) == 1
            assert hits[0].memory_id == "mx-2"
        finally:
            idx.close()


class TestFts5Injection:
    def test_question_mark(self, tmp_path: pathlib.Path) -> None:
        db_path = str(tmp_path / "inj.db")
        store = RelationalStore(db_path)
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Topic", "c", "s"))
            mem = _make_memory(
                memory_id="mem-inj",
                project="proj",
                topic_id="t1",
                content="how to authenticate",
                idempotency_key="idem-inj",
            )
            asyncio.run(store.append(mem))
        finally:
            store.close()
        idx = FTS5Index(db_path)
        try:
            hits = asyncio.run(idx.search("How do I authenticate?", k=10))
            assert len(hits) == 1
        finally:
            idx.close()

    def test_hyphen_no_error(self, tmp_path: pathlib.Path) -> None:
        db_path = str(tmp_path / "inj.db")
        _create_schema(db_path)
        store = RelationalStore(db_path)
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Topic", "c", "s"))
            mem = _make_memory(
                memory_id="mem-hyphen",
                project="proj",
                topic_id="t1",
                content="pre-authenticated session",
                idempotency_key="idem-hyphen",
            )
            asyncio.run(store.append(mem))
        finally:
            store.close()
        idx = FTS5Index(db_path)
        try:
            hits = asyncio.run(idx.search("pre-authenticated session", k=10))
            assert len(hits) == 1
        finally:
            idx.close()

    def test_quotes_no_error(self, tmp_path: pathlib.Path) -> None:
        db_path = str(tmp_path / "inj.db")
        _create_schema(db_path)
        store = RelationalStore(db_path)
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Topic", "c", "s"))
            mem = _make_memory(
                memory_id="mem-quote",
                project="proj",
                topic_id="t1",
                content='search for "exact phrase"',
                idempotency_key="idem-quote",
            )
            asyncio.run(store.append(mem))
        finally:
            store.close()
        idx = FTS5Index(db_path)
        try:
            hits = asyncio.run(
                idx.search('What does the config say about "exact"?', k=10)
            )
            assert len(hits) == 1
        finally:
            idx.close()

    def test_parens_no_error(self, tmp_path: pathlib.Path) -> None:
        db_path = str(tmp_path / "inj.db")
        _create_schema(db_path)
        store = RelationalStore(db_path)
        try:
            asyncio.run(store.upsert_topic("t1", "proj", "Topic", "c", "s"))
            mem = _make_memory(
                memory_id="mem-paren",
                project="proj",
                topic_id="t1",
                content="enable (OAuth2) authentication",
                idempotency_key="idem-paren",
            )
            asyncio.run(store.append(mem))
        finally:
            store.close()
        idx = FTS5Index(db_path)
        try:
            hits = asyncio.run(idx.search("is (OAuth2) enabled for login?", k=10))
            assert len(hits) == 1
        finally:
            idx.close()


# ---------------------------------------------------------------------------
# indexed() count
# ---------------------------------------------------------------------------


class TestIndexedCount:
    def test_count_matches_memories(self, tmp_path: pathlib.Path) -> None:
        _populate_scoped_store(str(tmp_path / "count.db"))
        idx = FTS5Index(str(tmp_path / "count.db"))
        try:
            assert asyncio.run(idx.indexed()) == 4
        finally:
            idx.close()

    def test_count_after_delete(self, tmp_path: pathlib.Path) -> None:
        _populate_scoped_store(str(tmp_path / "count.db"))
        idx = FTS5Index(str(tmp_path / "count.db"))
        try:
            assert asyncio.run(idx.indexed()) == 4
            conn = sqlite3.connect(str(tmp_path / "count.db"))
            conn.execute("DELETE FROM memories WHERE memory_id = ?", ("my-1",))
            conn.commit()
            conn.close()
            assert asyncio.run(idx.indexed()) == 3
        finally:
            idx.close()


# ---------------------------------------------------------------------------
# Rank ordering
# ---------------------------------------------------------------------------


class TestRankOrdering:
    def test_rank_is_sequential(self, tmp_path: pathlib.Path) -> None:
        _populate_scoped_store(str(tmp_path / "rank.db"))
        idx = FTS5Index(str(tmp_path / "rank.db"))
        try:
            hits = asyncio.run(idx.search("content", k=10))
            for i, hit in enumerate(hits):
                assert hit.rank == i + 1
        finally:
            idx.close()

    def test_score_positive(self, tmp_path: pathlib.Path) -> None:
        _populate_scoped_store(str(tmp_path / "rank.db"))
        idx = FTS5Index(str(tmp_path / "rank.db"))
        try:
            hits = asyncio.run(idx.search("content", k=10))
            assert all(h.score > 0.0 for h in hits)
        finally:
            idx.close()

    def test_higher_score_ranks_first(self, tmp_path: pathlib.Path) -> None:
        _populate_scoped_store(str(tmp_path / "rank.db"))
        idx = FTS5Index(str(tmp_path / "rank.db"))
        try:
            hits = asyncio.run(idx.search("api", k=10))
            assert len(hits) == 2
            assert hits[0].score >= hits[1].score
        finally:
            idx.close()
