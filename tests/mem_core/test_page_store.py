"""Tests for :class:`PageStore` — the wiki pages store (wiki plan §2.2, §12.3).

Gates verified here (design §10 segment W1 + addendum §12.9):

1. **Round trip** — upsert/get/list/delete; replace semantics (§2.5: a
   compile replaces the row, the ``page_key`` identity is stable);
   column defaults and JSON-array round trips.
2. **Page-key rules** — §2.2/§12.5: non-empty, at most 30 characters,
   never ``"index"``, ``layout.slugify`` shape; NOT NULL columns stay
   enforced by SQLite.
3. **Outbox** — ``record_outbox`` writes ``memory_id = "page:<key>"``
   rows readable by the EXISTING ``pending(projects)`` (no SQLiteOutbox
   change); coalescing, project scoping, and the error cases.
4. **Migration 006** — the runner applies it on a fresh database AND on
   a copy of a 005 database (copy an existing store file and run the
   migration): the 14-column ``pages`` table, the
   ``idx_memories_project_created`` index on ``memories(project,
   created_at)``, NO foreign key to ``memories``, data intact.
5. **Reverse chip lookup** — ``citing_pages`` returns a page for a
   cited atom, NOTHING for a routed-but-uncited atom or an unknown
   atom; after ``forget`` of another atom the answers for the remaining
   atoms are unchanged (§12.4).
6. **Staleness** — ``page_status`` marks stale for (a) a newer atom in
   a routed project and (b) a missing cited atom; advancing
   ``routed_at`` clears the first, not the second (§12.3); the strict
   ``>`` comparison and the routed-project scoping.
7. **Performance** — the 6-id citing lookup at 50 pages x 60 atoms
   (3000 edges) runs under 5 ms (measured and printed; the reference
   measurement was 0.29 ms).

Deterministic fixtures only (fixed timestamps, no model).  Every test
uses a temporary database — never the canonical store, never a live MCP
store.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import math
import shutil
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest

from mem_core.storage import migrations
from mem_core.storage.migrations import apply_migrations
from mem_core.storage.outbox_sqlite import SQLiteOutbox
from mem_core.storage.page_store import (
    PageCitation,
    PageRecord,
    PageStatus,
    PageStore,
    PageStoreError,
)
from mem_core.storage.relational_store import RelationalStore
from mem_core.types import OutboxRow

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Fixed timestamps in the memories.created_at format — ISO-8601 with
# 'T' separator and UTC offset (fix round 2 format contract): routed_at
# is written in the same format and the §12.3 comparison reads both
# sides as PARSED datetimes, never raw text.
_EPOCH = "2026-12-01T00:00:00+00:00"
_ROUTED_AT = "2026-12-26T00:00:00+00:00"


def _seed_topic(
    conn: sqlite3.Connection, topic_id: str = "t1", project: str = "proj"
) -> None:
    """Insert one topics row (memories carry a FK to it)."""
    conn.execute(
        "INSERT OR REPLACE INTO topics (topic_id, project, name) VALUES (?, ?, ?)",
        (topic_id, project, "Test Topic"),
    )


def _seed_memory(
    conn: sqlite3.Connection,
    memory_id: str,
    project: str = "proj",
    topic_id: str = "t1",
    created_at: str = _EPOCH,
) -> None:
    """Insert one memories row with a controlled created_at."""
    conn.execute(
        "INSERT INTO memories "
        "(memory_id, project, topic_id, content, idempotency_key, "
        " embedding_model_id, created_at) "
        "VALUES (?, ?, ?, ?, ?, 'fake', ?)",
        (
            memory_id,
            project,
            topic_id,
            f"content {memory_id}",
            f"idem-{memory_id}",
            created_at,
        ),
    )


@contextlib.contextmanager
def _open_store(
    db_path: Path,
    outbox: SQLiteOutbox | None = None,
) -> Iterator[PageStore]:
    """Open a PageStore on a temp file; close on exit."""
    store = PageStore(db_path, outbox=outbox)
    try:
        yield store
    finally:
        store.close()


def _make_page(**overrides: object) -> PageRecord:
    """A deterministic PageRecord with sensible test defaults."""
    page = PageRecord(
        page_key="deck",
        project="proj",
        title="Deck",
        summary="one line",
        body="# deck\n- fact [a1]",
        atom_ids=["a1"],
        atoms_hash="hash",
        scope_terms=["deck"],
        compiler="wiki-compile/1+fake",
        compiled_at="2026-12-26T05:10:00+00:00",
        imported=False,
        routed_ids=["a1"],
        routed_projects=["proj"],
        routed_at=_ROUTED_AT,
    )
    if overrides:
        return dataclasses.replace(page, **overrides)  # type: ignore[arg-type]
    return page


# ---------------------------------------------------------------------------
# 1. Round trip
# ---------------------------------------------------------------------------


def test_upsert_get_list_delete_roundtrip(tmp_path: Path) -> None:
    """upsert -> get returns the full record; delete removes it."""
    db_path = tmp_path / "store.db"
    with _open_store(db_path) as store:
        page = _make_page(
            atom_ids=["a1", "a2"],
            routed_ids=["a1", "a2", "a3"],
            routed_projects=["proj", "other"],
            imported=True,
        )
        asyncio.run(store.upsert_page(page))
        assert asyncio.run(store.get_page("deck")) == page

        # Replace semantics (§2.5): the compile replaces the row; the
        # page_key identity is stable across edits.
        replaced = _make_page(title="Deck v2", body="# v2", atom_ids=["a1"])
        asyncio.run(store.upsert_page(replaced))
        assert asyncio.run(store.get_page("deck")) == replaced

        assert asyncio.run(store.get_page("nope")) is None

        # list_pages: every row, ordered by page_key.
        asyncio.run(store.upsert_page(_make_page(page_key="aaa", title="A")))
        assert [p.page_key for p in asyncio.run(store.list_pages())] == ["aaa", "deck"]

        assert asyncio.run(store.delete_page("deck")) is True
        assert asyncio.run(store.get_page("deck")) is None
        assert asyncio.run(store.delete_page("deck")) is False
        assert [p.page_key for p in asyncio.run(store.list_pages())] == ["aaa"]


def test_page_record_defaults_roundtrip(tmp_path: Path) -> None:
    """A minimal page round-trips with every column default intact."""
    db_path = tmp_path / "store.db"
    with _open_store(db_path) as store:
        minimal = PageRecord(page_key="min", project="p", title="T")
        asyncio.run(store.upsert_page(minimal))
        got = asyncio.run(store.get_page("min"))
        assert got == minimal
        assert got == PageRecord(
            page_key="min",
            project="p",
            title="T",
            summary="",
            body=None,
            atom_ids=[],
            atoms_hash="",
            scope_terms=[],
            compiler="",
            compiled_at=None,
            imported=False,
            routed_ids=[],
            routed_projects=[],
            routed_at=None,
        )


# ---------------------------------------------------------------------------
# 2. Page-key rules (§2.2 schema comment + §12.5 chip budget)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_key",
    [
        "",  # empty
        "index",  # reserved for the generated catalog (§2.2)
        "a" * 31,  # over the 30-character §12.5 cap
        "Bad",  # uppercase is not a slugify slug
        "bad_key",  # slugify maps _ to -, never keeps it
        "-lead",  # no leading hyphen
        "trail-",  # no trailing hyphen
        "double--dash",  # no empty hyphen run
        "spaced out",  # no spaces
        "tab\tkey",  # no control characters
    ],
)
def test_upsert_rejects_invalid_page_key(tmp_path: Path, bad_key: str) -> None:
    """upsert_page enforces the §2.2 / §12.5 key rules."""
    db_path = tmp_path / "store.db"
    with _open_store(db_path) as store:
        with pytest.raises(PageStoreError):
            asyncio.run(store.upsert_page(_make_page(page_key=bad_key)))
        # The store is untouched and still usable.
        assert asyncio.run(store.list_pages()) == []


def test_upsert_accepts_key_at_the_cap(tmp_path: Path) -> None:
    """A 30-character key (the §12.5 cap) is accepted."""
    db_path = tmp_path / "store.db"
    key = "a" * 30
    with _open_store(db_path) as store:
        asyncio.run(store.upsert_page(_make_page(page_key=key)))
        assert asyncio.run(store.get_page(key)) is not None


def test_upsert_enforces_not_null_columns(tmp_path: Path) -> None:
    """project and title stay NOT NULL at the SQL level (NULL rejected;
    SQLite has no empty-string check, so the store persists as given and
    lint owns the emptiness rules)."""
    db_path = tmp_path / "store.db"
    with _open_store(db_path) as store:
        with pytest.raises(sqlite3.IntegrityError):
            asyncio.run(store.upsert_page(_make_page(project=None)))  # type: ignore[arg-type]
        with pytest.raises(sqlite3.IntegrityError):
            asyncio.run(store.upsert_page(_make_page(title=None)))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 3. Outbox rows (§2.2) — existing pending(projects), unchanged adapter
# ---------------------------------------------------------------------------


def test_record_outbox_page_rows_readable_by_pending(tmp_path: Path) -> None:
    """record_outbox writes page:<key> rows the existing outbox reads."""
    db_path = tmp_path / "store.db"
    outbox = SQLiteOutbox(tmp_path / "store.db.outbox.db")
    with _open_store(db_path, outbox=outbox) as store:
        try:
            asyncio.run(store.record_outbox("deck", "proj", "page-upsert"))
            rows = asyncio.run(outbox.pending(["proj"]))
            assert [(r.memory_id, r.project, r.op) for r in rows] == [
                ("page:deck", "proj", "page-upsert"),
            ]
            assert all(isinstance(r, OutboxRow) and r.enqueued_at for r in rows)

            # Coalescing (existing outbox behavior): latest event wins,
            # one row per memory_id, enqueued_at stays first-insert.
            first_enqueued = rows[0].enqueued_at
            asyncio.run(store.record_outbox("deck", "proj", "page-delete"))
            rows = asyncio.run(outbox.pending(["proj"]))
            assert len(rows) == 1
            assert rows[0].memory_id == "page:deck"
            assert rows[0].op == "page-delete"
            assert rows[0].enqueued_at == first_enqueued

            # Project scoping: a row for another project is not returned
            # for this project, and an empty project list matches none.
            asyncio.run(store.record_outbox("other", "elsewhere", "page-upsert"))
            assert all(
                r.memory_id != "page:other"
                for r in asyncio.run(outbox.pending(["proj"]))
            )
            assert [
                r.memory_id for r in asyncio.run(outbox.pending(["elsewhere"]))
            ] == [
                "page:other",
            ]
            assert asyncio.run(outbox.pending([])) == []
        finally:
            outbox.close()


def test_record_outbox_error_cases(tmp_path: Path) -> None:
    """No outbox injected, a memory op, or an empty key all raise."""
    db_path = tmp_path / "store.db"
    with _open_store(db_path) as store:  # no outbox
        with pytest.raises(PageStoreError, match="outbox"):
            asyncio.run(store.record_outbox("deck", "proj", "page-upsert"))

    outbox = SQLiteOutbox(tmp_path / "store.outbox.db")
    try:
        with _open_store(tmp_path / "store2.db", outbox=outbox) as store:
            with pytest.raises(PageStoreError, match="not a page operation"):
                # A memory op against a page: id would poison the push.
                asyncio.run(store.record_outbox("deck", "proj", "upsert"))  # type: ignore[arg-type]
            with pytest.raises(PageStoreError, match="must not be empty"):
                asyncio.run(store.record_outbox("", "proj", "page-upsert"))
            assert asyncio.run(outbox.pending_count()) == 0
    finally:
        outbox.close()


# ---------------------------------------------------------------------------
# 4. Migration 006 — fresh database AND a copy of a 005 database
# ---------------------------------------------------------------------------

_ALL_MIGRATIONS = [
    "001_init.sql",
    "002_temporal.sql",
    "003_occurrences.sql",
    "004_strand_lookup.sql",
    "005_drop_embedding.sql",
    "006_pages.sql",
]

_PAGES_COLUMNS = [
    "page_key",
    "project",
    "title",
    "summary",
    "body",
    "atom_ids",
    "atoms_hash",
    "scope_terms",
    "compiler",
    "compiled_at",
    "imported",
    "routed_ids",
    "routed_projects",
    "routed_at",
]


def _assert_pages_schema(conn: sqlite3.Connection) -> None:
    """Assert the committed 006 shape: 14 columns, the index, no FK."""
    names = [row[1] for row in conn.execute("PRAGMA table_info(pages)")]
    assert names == _PAGES_COLUMNS
    # The staleness index of §12.3, on memories(project, created_at).
    indexes = {row[1] for row in conn.execute("PRAGMA index_list(memories)")}
    assert "idx_memories_project_created" in indexes
    index_cols = [
        row[2]
        for row in conn.execute("PRAGMA index_info(idx_memories_project_created)")
    ]
    assert index_cols == ["project", "created_at"]
    # §2.2: NO foreign key from pages to memories — an atom can be
    # forgotten while cited; lint reports the dangling citation.
    assert conn.execute("PRAGMA foreign_key_list(pages)").fetchall() == []


def test_runner_applies_006_on_fresh_database(tmp_path: Path) -> None:
    """A fresh database runs 001-006 and ends with the pages schema."""
    db_path = str(tmp_path / "fresh.db")
    conn = sqlite3.connect(db_path)
    try:
        executed = apply_migrations(conn)
        assert executed == _ALL_MIGRATIONS
        _assert_pages_schema(conn)
    finally:
        conn.close()


def test_runner_applies_006_on_copy_of_005_database(tmp_path: Path) -> None:
    """A 005-era store file, copied, migrates to 006 with data intact.

    Simulates the upgrade path: apply only 001-005 (the runner's
    discovery patched to stop before 006), seed a memory, checkpoint and
    close — then COPY the store file and run the real runner on the
    copy, exactly as an installed store upgrades in place.
    """
    old_path = tmp_path / "old005.db"
    conn = sqlite3.connect(str(old_path))
    try:
        orig_discover = migrations._discover_migrations
        with patch.object(
            migrations,
            "_discover_migrations",
            lambda: [name for name in orig_discover() if name < "006"],
        ):
            applied = apply_migrations(conn)
        assert applied == _ALL_MIGRATIONS[:-1]
        # The 005-era schema: no pages table yet.
        tables = {
            row[1]
            for row in conn.execute(
                "SELECT type, name FROM sqlite_master WHERE type='table'"
            )
        }
        assert "pages" not in tables
        _seed_topic(conn)
        _seed_memory(conn, "old-1", created_at=_EPOCH)
        conn.commit()
        # Fold the WAL into the main file so the copy is self-contained.
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()

    copy_path = tmp_path / "copy005.db"
    shutil.copy(old_path, copy_path)

    conn = sqlite3.connect(str(copy_path))
    try:
        executed = apply_migrations(conn)
        assert executed == ["006_pages.sql"], (
            f"expected only 006 to run, got {executed}"
        )
        _assert_pages_schema(conn)
        # The pre-existing row survives.
        row = conn.execute(
            "SELECT content FROM memories WHERE memory_id = 'old-1'"
        ).fetchone()
        assert row == ("content old-1",)
    finally:
        conn.close()

    # The store opens the migrated copy and works — no model call.
    with closing(RelationalStore(str(copy_path))) as store:
        found = asyncio.run(store.find_memory("old-1"))
        assert found is not None
        assert found.content == "content old-1"


# ---------------------------------------------------------------------------
# 5. Reverse chip lookup (§12.4 option A)
# ---------------------------------------------------------------------------


def _seed_citing_fixture(db_path: Path) -> None:
    """Atoms a1/a2/a9 stored; pages deck (cites a1,a2), deck2 (cites a1),
    proposed (cites a9, no body); a3 routed to deck but NOT cited."""
    conn = sqlite3.connect(str(db_path))
    try:
        apply_migrations(conn)
        _seed_topic(conn)
        for mid in ("a1", "a2", "a9"):
            _seed_memory(conn, mid)
        conn.commit()
    finally:
        conn.close()

    with _open_store(db_path) as store:
        asyncio.run(
            store.upsert_page(
                _make_page(
                    page_key="deck",
                    atom_ids=["a1", "a2"],
                    routed_ids=["a1", "a2", "a3"],
                )
            )
        )
        asyncio.run(
            store.upsert_page(
                _make_page(page_key="deck2", atom_ids=["a1"], routed_ids=["a1"])
            )
        )
        asyncio.run(
            store.upsert_page(
                _make_page(
                    page_key="proposed",
                    body=None,
                    compiled_at=None,
                    atom_ids=["a9"],
                    routed_ids=[],
                    routed_projects=[],
                    routed_at=None,
                )
            )
        )


def test_citing_pages_cited_routed_uncited_unknown(tmp_path: Path) -> None:
    """A cited atom finds its pages; routed-but-uncited and unknown find nothing."""
    db_path = tmp_path / "store.db"
    _seed_citing_fixture(db_path)
    with _open_store(db_path) as store:
        # Cited by deck AND deck2, ordered by page_key.
        rows = asyncio.run(store.citing_pages(["a1"]))
        assert [(r.atom_id, r.page_key, r.title) for r in rows] == [
            ("a1", "deck", "Deck"),
            ("a1", "deck2", "Deck"),
        ]
        assert all(r.has_body and not r.stale for r in rows)
        assert all(r.new_since_routing == 0 and r.missing_citations == 0 for r in rows)

        # Routed but NOT cited (§12.5: the page does not state it).
        assert asyncio.run(store.citing_pages(["a3"])) == []
        # Unknown atom.
        assert asyncio.run(store.citing_pages(["nope"])) == []
        # Empty query: no SQL, no rows.
        assert asyncio.run(store.citing_pages([])) == []

        # Body state: the proposed page (body NULL) is returned with
        # has_body False — the chip filter is the caller's (§12.5).
        rows = asyncio.run(store.citing_pages(["a9"]))
        assert [(r.page_key, r.has_body) for r in rows] == [("proposed", False)]

        # Multi-atom query: ordered by atom id, then page key.
        rows = asyncio.run(store.citing_pages(["a2", "a1"]))
        assert [(r.atom_id, r.page_key) for r in rows] == [
            ("a1", "deck"),
            ("a1", "deck2"),
            ("a2", "deck"),
        ]


def test_citing_pages_after_forget(tmp_path: Path) -> None:
    """Forget one cited atom: the remaining atoms' answers are unchanged.

    §12.4: forgetting an atom leaves its id in the page's ``atom_ids``
    — harmless for chips (recall never returns a missing atom), and it
    is what marks the page stale (§12.3 test 2).
    """
    db_path = tmp_path / "store.db"
    conn = sqlite3.connect(str(db_path))
    try:
        apply_migrations(conn)
        _seed_topic(conn)
        for mid in ("a1", "a2", "a3"):
            _seed_memory(conn, mid)
        conn.commit()
    finally:
        conn.close()

    store = RelationalStore(str(db_path))
    with _open_store(db_path) as pages:
        try:
            asyncio.run(
                pages.upsert_page(
                    _make_page(page_key="deck", atom_ids=["a1", "a2", "a3"])
                )
            )
            before = asyncio.run(pages.citing_pages(["a1", "a2", "a3"]))
            assert [(r.atom_id, r.page_key) for r in before] == [
                ("a1", "deck"),
                ("a2", "deck"),
                ("a3", "deck"),
            ]
            assert all(not r.stale for r in before)

            # Forget one of the three cited atoms (real store path).
            asyncio.run(store.forget("a2"))

            # The answers for the REMAINING atoms are unchanged: the
            # page still cites a1 and a3.
            after = asyncio.run(pages.citing_pages(["a1", "a3"]))
            assert [(r.atom_id, r.page_key, r.title) for r in after] == [
                ("a1", "deck", "Deck"),
                ("a3", "deck", "Deck"),
            ]
            # And the page is now marked stale: one cited atom missing
            # (§12.3 test 2), zero newer atoms (§12.3 test 1).
            assert all(r.stale for r in after)
            assert all(
                r.missing_citations == 1 and r.new_since_routing == 0 for r in after
            )

            status = asyncio.run(pages.page_status(["deck"]))
            assert status == [
                PageStatus(
                    page_key="deck",
                    stale=True,
                    new_since_routing=0,
                    missing_citations=1,
                )
            ]
        finally:
            store.close()


# ---------------------------------------------------------------------------
# 6. Staleness (§12.3) — the two tests, both one SQL EXISTS each
# ---------------------------------------------------------------------------


def test_page_status_newer_atom_in_routed_project(tmp_path: Path) -> None:
    """Test 1: an atom newer than routed_at in a routed project.

    Strict ``>`` (an atom exactly AT routed_at does not count), scoped
    to the routed projects, counted; advancing routed_at clears the mark
    (§12.3).
    """
    db_path = tmp_path / "store.db"
    conn = sqlite3.connect(str(db_path))
    try:
        apply_migrations(conn)
        _seed_topic(conn, "t1", "p1")
        _seed_topic(conn, "t2", "p2")
        _seed_topic(conn, "t3", "p3")
        _seed_memory(conn, "a1", project="p1", topic_id="t1", created_at=_EPOCH)
        _seed_memory(
            conn,
            "a-new-1",
            project="p1",
            topic_id="t1",
            created_at="2026-12-26T01:00:00+00:00",
        )
        _seed_memory(
            conn,
            "a-new-2",
            project="p2",
            topic_id="t2",
            created_at="2026-12-26T02:00:00+00:00",
        )
        # In neither routed project: never counted.
        _seed_memory(
            conn,
            "a-other",
            project="p3",
            topic_id="t3",
            created_at="2026-12-27T00:00:00+00:00",
        )
        # Exactly AT routed_at: not later, not counted (strict >).
        _seed_memory(
            conn, "a-equal", project="p1", topic_id="t1", created_at=_ROUTED_AT
        )
        conn.commit()
    finally:
        conn.close()

    with _open_store(db_path) as store:
        asyncio.run(
            store.upsert_page(
                _make_page(
                    page_key="pg",
                    project="p1",
                    atom_ids=["a1"],
                    routed_ids=["a1"],
                    routed_projects=["p1", "p2"],
                    routed_at=_ROUTED_AT,
                )
            )
        )
        # A never-routed page (no routed projects): test 1 cannot fire.
        asyncio.run(
            store.upsert_page(
                _make_page(
                    page_key="never-routed",
                    project="p1",
                    atom_ids=["a1"],
                    routed_ids=[],
                    routed_projects=[],
                    routed_at=None,
                )
            )
        )

        status = asyncio.run(store.page_status(["pg", "never-routed"]))
        assert status == [
            PageStatus(
                page_key="never-routed",
                stale=False,
                new_since_routing=0,
                missing_citations=0,
            ),
            PageStatus(
                page_key="pg", stale=True, new_since_routing=2, missing_citations=0
            ),
        ]

        # Advancing routed_at past every newer atom clears test 1 (§12.3:
        # the compile run clears the mark by writing routed_at).
        advanced = _make_page(
            page_key="pg",
            project="p1",
            atom_ids=["a1"],
            routed_ids=["a1"],
            routed_projects=["p1", "p2"],
            routed_at="2026-12-28T00:00:00+00:00",
        )
        asyncio.run(store.upsert_page(advanced))
        status = asyncio.run(store.page_status(["pg"]))
        assert status == [
            PageStatus(
                page_key="pg", stale=False, new_since_routing=0, missing_citations=0
            )
        ]


def test_page_status_missing_cited_atom(tmp_path: Path) -> None:
    """Test 2: a cited atom no longer in the store.

    Advancing routed_at clears test 1, NEVER test 2 (§12.3): the page
    stays stale until the next compile drops the citation.
    """
    db_path = tmp_path / "store.db"
    conn = sqlite3.connect(str(db_path))
    try:
        apply_migrations(conn)
        _seed_topic(conn)
        _seed_memory(conn, "m1")
        # m2 is cited but never stored — the dangling citation.
        conn.commit()
    finally:
        conn.close()

    store = RelationalStore(str(db_path))
    with _open_store(db_path) as pages:
        try:
            asyncio.run(
                pages.upsert_page(
                    _make_page(page_key="pg", atom_ids=["m1", "m2"], routed_ids=["m1"])
                )
            )
            # No newer atom (routed_at is the latest stamp) — only the
            # missing-citation test fires.
            status = asyncio.run(pages.page_status(["pg"]))
            assert status == [
                PageStatus(
                    page_key="pg", stale=True, new_since_routing=0, missing_citations=1
                )
            ]

            # Advance routed_at: test 1 clears, test 2 does NOT (§12.3).
            asyncio.run(
                pages.upsert_page(
                    _make_page(
                        page_key="pg",
                        atom_ids=["m1", "m2"],
                        routed_ids=["m1"],
                        routed_at="2027-01-01T00:00:00+00:00",
                    )
                )
            )
            status = asyncio.run(pages.page_status(["pg"]))
            assert status == [
                PageStatus(
                    page_key="pg", stale=True, new_since_routing=0, missing_citations=1
                )
            ]

            # Forget the remaining cited atom: two dangling citations.
            asyncio.run(store.forget("m1"))
            status = asyncio.run(pages.page_status(["pg"]))
            assert status == [
                PageStatus(
                    page_key="pg", stale=True, new_since_routing=0, missing_citations=2
                )
            ]
        finally:
            store.close()


def test_page_status_unknown_and_empty(tmp_path: Path) -> None:
    """Unknown keys are absent from the result; empty input, empty SQL."""
    db_path = tmp_path / "store.db"
    with _open_store(db_path) as store:
        asyncio.run(
            store.upsert_page(_make_page(page_key="deck", atom_ids=[], routed_ids=[]))
        )
        assert asyncio.run(store.page_status(["deck", "ghost"])) == [
            PageStatus(
                page_key="deck", stale=False, new_since_routing=0, missing_citations=0
            )
        ]
        assert asyncio.run(store.page_status([])) == []


# ---------------------------------------------------------------------------
# 7. Performance (§12.4 measurement gate): 6 ids, 50 pages x 60 atoms
# ---------------------------------------------------------------------------


def test_citing_pages_lookup_under_5ms(tmp_path: Path) -> None:
    """The 6-id citing lookup at 50 pages x 60 atoms runs under 5 ms.

    3000 page-to-atom edges, 3000 stored atoms; the reference
    measurement on the live store was 0.29 ms.
    """
    db_path = tmp_path / "perf.db"
    conn = sqlite3.connect(str(db_path))
    try:
        apply_migrations(conn)
        _seed_topic(conn)
        conn.executemany(
            "INSERT INTO memories "
            "(memory_id, project, topic_id, content, idempotency_key, "
            " embedding_model_id, created_at) "
            "VALUES (?, 'proj', 't1', ?, ?, 'fake', ?)",
            [
                (f"a{i:04d}", f"content a{i:04d}", f"idem-a{i:04d}", _EPOCH)
                for i in range(3000)
            ],
        )
        conn.commit()
    finally:
        conn.close()

    with _open_store(db_path) as store:
        pages = [
            _make_page(
                page_key=f"perf-page-{i:02d}",
                title=f"Perf page {i}",
                atom_ids=[f"a{i * 60 + j:04d}" for j in range(60)],
                routed_ids=[f"a{i * 60 + j:04d}" for j in range(60)],
            )
            for i in range(50)
        ]

        async def _seed_pages() -> None:
            for page in pages:
                await store.upsert_page(page)

        asyncio.run(_seed_pages())

        query_ids = [f"a{j:04d}" for j in range(6)]

        async def _measure() -> tuple[list[PageCitation], list[PageCitation], float]:
            warm = await store.citing_pages(query_ids)
            best_ms = math.inf
            result: list[PageCitation] = []
            for _ in range(3):
                start = time.perf_counter()
                result = await store.citing_pages(query_ids)
                best_ms = min(best_ms, (time.perf_counter() - start) * 1000.0)
            return warm, result, best_ms

        warm, result, best_ms = asyncio.run(_measure())
        # Sanity: the measured query is correct — 6 atoms, one page each,
        # all fresh (every cited atom stored, none newer than routed_at).
        assert result == warm
        assert len(result) == 6
        assert {r.page_key for r in result} == {"perf-page-00"}
        assert all(not r.stale for r in result)
        print(
            f"citing_pages: 6 ids over 50 pages x 60 atoms (3000 edges): "
            f"{best_ms:.3f} ms (gate < 5.0 ms)"
        )
        assert best_ms < 5.0, f"citing_pages lookup took {best_ms:.3f} ms (gate: 5 ms)"


# ---------------------------------------------------------------------------
# 8. tx() — the compile pass groups routed-column writes in ONE
#    transaction (fix round 1 non-blocking (b); house pattern mirrors
#    RelationalStore.tx: single owner, commit on success, rollback on
#    exception, re-entry raises RuntimeError).
# ---------------------------------------------------------------------------


def test_tx_groups_writes_commits_and_rolls_back(tmp_path: Path) -> None:
    with _open_store(tmp_path / "store.db") as store:
        # Success path: the whole group persists.
        with store.tx():
            asyncio.run(store.upsert_page(_make_page(page_key="p-one")))
            asyncio.run(store.upsert_page(_make_page(page_key="p-two")))
        assert asyncio.run(store.get_page("p-one")) is not None
        assert asyncio.run(store.get_page("p-two")) is not None

        # Failure path: nothing in the group persists.
        with contextlib.suppress(RuntimeError):
            with store.tx():
                asyncio.run(store.upsert_page(_make_page(page_key="p-three")))
                raise RuntimeError("boom")
        assert asyncio.run(store.get_page("p-three")) is None

        # Deletes join the same boundary.
        asyncio.run(store.upsert_page(_make_page(page_key="p-four")))
        with contextlib.suppress(RuntimeError):
            with store.tx():
                asyncio.run(store.delete_page("p-four"))
                raise RuntimeError("boom")
        assert asyncio.run(store.get_page("p-four")) is not None

        # Re-entry: single-owner rule (RelationalStore pattern).
        with pytest.raises(RuntimeError):
            with store.tx():
                with store.tx():
                    pass


# ---------------------------------------------------------------------------
# 8. Fix round 2: timestamp format contract regressions
# ---------------------------------------------------------------------------


def test_page_status_one_microsecond_after_routed_at_is_stale(
    tmp_path: Path,
) -> None:
    """Fix round 2 regression: the §12.3 comparison is EXACT — an atom
    created one microsecond after routed_at is newer (parsed datetime
    comparison; SQLite's datetime() would truncate the microseconds)."""

    db_path = tmp_path / "store.db"
    conn = sqlite3.connect(str(db_path))
    try:
        apply_migrations(conn)
        _seed_topic(conn, "t1", "p1")
        _seed_memory(
            conn,
            "a1",
            project="p1",
            topic_id="t1",
            created_at="2026-12-26T00:00:00.000001+00:00",
        )
        conn.commit()
    finally:
        conn.close()

    with _open_store(db_path) as store:
        asyncio.run(
            store.upsert_page(
                _make_page(
                    page_key="pg",
                    project="p1",
                    atom_ids=["a1"],
                    routed_ids=["a1"],
                    routed_projects=["p1"],
                    routed_at=_ROUTED_AT,
                )
            )
        )
        status = asyncio.run(store.page_status(["pg"]))
        assert status == [
            PageStatus(
                page_key="pg", stale=True, new_since_routing=1, missing_citations=0
            )
        ]


def test_page_status_future_created_at_is_stale(tmp_path: Path) -> None:
    """Fix round 2 regression: a future-dated atom (clock skew) is
    newer than routed_at — parsed comparison keeps the strict ordering
    no matter how far ahead the timestamp is."""

    db_path = tmp_path / "store.db"
    conn = sqlite3.connect(str(db_path))
    try:
        apply_migrations(conn)
        _seed_topic(conn, "t1", "p1")
        _seed_memory(
            conn,
            "a1",
            project="p1",
            topic_id="t1",
            created_at="2030-01-01T00:00:00+00:00",
        )
        conn.commit()
    finally:
        conn.close()

    with _open_store(db_path) as store:
        asyncio.run(
            store.upsert_page(
                _make_page(
                    page_key="pg",
                    project="p1",
                    atom_ids=["a1"],
                    routed_ids=["a1"],
                    routed_projects=["p1"],
                    routed_at=_ROUTED_AT,
                )
            )
        )
        status = asyncio.run(store.page_status(["pg"]))
        assert status == [
            PageStatus(
                page_key="pg", stale=True, new_since_routing=1, missing_citations=0
            )
        ]


def test_page_status_legacy_space_routed_at_parses(tmp_path: Path) -> None:
    """Fix round 2 blocker regression: a LEGACY space-separated
    routed_at (what the pre-fix build wrote) is PARSED, not text-
    compared.  An atom created earlier the same day is NOT newer —
    raw text sorting put 'T' above ' ' and misjudged it — while an
    atom created later IS."""

    db_path = tmp_path / "store.db"
    conn = sqlite3.connect(str(db_path))
    try:
        apply_migrations(conn)
        _seed_topic(conn, "t1", "p1")
        _seed_memory(
            conn,
            "a-early",
            project="p1",
            topic_id="t1",
            created_at="2026-12-26T09:00:00+00:00",
        )
        _seed_memory(
            conn,
            "a-late",
            project="p1",
            topic_id="t1",
            created_at="2026-12-26T13:00:00+00:00",
        )
        conn.commit()
    finally:
        conn.close()

    with _open_store(db_path) as store:
        asyncio.run(
            store.upsert_page(
                _make_page(
                    page_key="pg",
                    project="p1",
                    atom_ids=["a-early", "a-late"],
                    routed_ids=["a-early", "a-late"],
                    routed_projects=["p1"],
                    routed_at="2026-12-26 12:00:00",  # legacy format
                )
            )
        )
        status = asyncio.run(store.page_status(["pg"]))
        assert status == [
            PageStatus(
                page_key="pg", stale=True, new_since_routing=1, missing_citations=0
            )
        ]  # only a-late counts


def test_page_status_unparseable_routed_at_is_stale(tmp_path: Path) -> None:
    """Fix round 2: an unparseable routed_at is treated as the epoch —
    every atom in the routed projects counts as newer, the page is
    stale (conservative)."""

    db_path = tmp_path / "store.db"
    conn = sqlite3.connect(str(db_path))
    try:
        apply_migrations(conn)
        _seed_topic(conn, "t1", "p1")
        _seed_memory(conn, "a1", project="p1", topic_id="t1", created_at=_EPOCH)
        conn.commit()
    finally:
        conn.close()

    with _open_store(db_path) as store:
        asyncio.run(
            store.upsert_page(
                _make_page(
                    page_key="pg",
                    project="p1",
                    atom_ids=["a1"],
                    routed_ids=["a1"],
                    routed_projects=["p1"],
                    routed_at="not-a-date",
                )
            )
        )
        status = asyncio.run(store.page_status(["pg"]))
        assert status == [
            PageStatus(
                page_key="pg", stale=True, new_since_routing=1, missing_citations=0
            )
        ]
