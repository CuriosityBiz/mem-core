"""SQLite-backed page store for the wiki-compiled layer (mem_core).

Implements the ``pages`` record kind of the wiki-layer plan (2026-12-26,
§2.2 with the addendum corrections of §12.3): one :class:`PageStore`
class opened on the SAME database file as :class:`RelationalStore`, so a
page row lives beside the atoms it cites in the store's own file.

Design constraints carried from the plan:

* **No foreign key to ``memories``** (§2.2): an atom can be forgotten
  while a page still cites it.  The dangling citation is a lint finding
  (§5.3 check 2) and the second staleness test of §12.3 — the store
  never cascades and never blocks a forget.
* **The reverse chip lookup is a reverse read** over ``pages.atom_ids``
  (§12.4 option A): :meth:`PageStore.citing_pages` is one SQLite query
  over ``json_each`` plus the two staleness tests of §12.3.  No second
  index is kept fresh; forgetting an atom leaves its id in the page's
  ``atom_ids``, which is harmless for chips (recall never returns a
  missing atom) and is what makes the page stale.
* **Staleness at read time** (§12.3): a page is stale when EITHER an
  atom exists with ``created_at`` later than ``routed_at`` in one of the
  ``routed_projects``, OR a cited atom is no longer in the store.  The
  first test compares PARSED datetimes in Python (fix round 2: raw text
  sorting of mixed ISO/space formats misjudges same-date atoms, and
  SQLite's ``datetime()`` would truncate microseconds), the second is
  one SQL ``EXISTS``; :meth:`PageStore.page_status` and
  :meth:`PageStore.citing_pages` return the flags with their counts.
  Advancing ``routed_at`` clears the first test, never the second.
* **Outbox rows for pages** (§2.2): a page's pending sync state is a
  ``sync_outbox`` row with ``memory_id = "page:<page_key>"`` and
  ``op`` ``"page-upsert"`` or ``"page-delete"`` (both are members of
  :data:`mem_core.types.OutboxOp`).  :meth:`PageStore.record_outbox`
  writes them through the injected :class:`~mem_core.ports.Outbox`
  port unchanged — the outbox's id column is TEXT and treats a page row
  like any other.

The JSON array columns (``atom_ids``, ``scope_terms``, ``routed_ids``,
``routed_projects``) are ``list[str]`` on :class:`PageRecord` and are
serialised with :mod:`json`; JSON1 ships with SQLite 3.51.2.  The
timestamp format contract (fix round 2): ``routed_at`` and
``memories.created_at`` are BOTH written as
``datetime.now(UTC).isoformat()`` — ``'T'`` separator with a UTC
offset — and are compared as PARSED datetimes (via
:func:`_parse_stored_dt`), never as raw text.  Legacy space-separated
rows (``%Y-%m-%d %H:%M:%S``, written by pre-fix-round-2 builds) parse
too; an unparseable ``routed_at`` is treated as the epoch (stale,
conservative).

Usage:
    >>> from mem_core.storage.page_store import PageStore, PageRecord
    >>> store = PageStore("/tmp/mem-core.db")  # doctest: +SKIP
    >>> try:
    ...     page = PageRecord(
    ...         page_key="mem-core-deck",
    ...         project="curiosity-site",
    ...         title="mem-core pitch deck",
    ...     )
    ...     await store.upsert_page(page)
    ...     await store.record_outbox(page.page_key, page.project, "page-upsert")
    ... finally:
    ...     store.close()
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import sqlite3
from collections.abc import Generator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal, cast

from mem_core.ports import Outbox
from mem_core.storage.migrations import apply_migrations
from mem_core.storage.relational_store import _open_store_connection

_LOG = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Page key rules (plan §2.2 schema comment + §12.5 chip budget)
# ---------------------------------------------------------------------------

# §2.2: the page_key is a layout.slugify slug — lowercase alphanumerics
# in single-hyphen runs.  §12.5: a page key is at most 30 characters
# (enforced by wiki propose and by PageStore.upsert_page; the layout's
# 60-character segment cap is the ceiling).  §2.2: never "index" — the
# generated catalog owns that key.
PAGE_KEY_MAX_LEN: Final[int] = 30
PAGE_KEY_RESERVED: Final[str] = "index"
_PAGE_KEY_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

# The two outbox operations a page row uses (§2.2).  Both are members of
# OutboxOp; the narrow alias keeps callers from writing a memory op
# against a ``page:`` id.
PageOutboxOp = Literal["page-upsert", "page-delete"]
_PAGE_OUTBOX_OPS: Final[frozenset[str]] = frozenset({"page-upsert", "page-delete"})

# Outbox memory_id prefix for page rows (§2.2): "page:<page_key>".
PAGE_OUTBOX_ID_PREFIX: Final[str] = "page:"


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class PageStoreError(Exception):
    """Base error for :class:`PageStore` failures.

    Raising typed errors (not bare ``RuntimeError``) lets the CLI and
    the compile pass translate store failures into user-facing messages
    without inspecting exception strings, per the mem_core
    error-hierarchy convention (AGENT.md: exception hierarchies live in
    mem_core).
    """


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PageRecord:
    """One ``pages`` row — the full state of a wiki page.

    Attributes:
        page_key: Slug identity of the page (``layout.slugify`` shape,
            at most :data:`PAGE_KEY_MAX_LEN` characters, never
            ``"index"``).  Stable across edits — a compile replaces the
            row, it does not mint a new key.
        project: Home project: the project of most cited atoms (§2.2).
        title: Page title.
        summary: One line, at most 240 characters (the compile pass
            and lint enforce the cap, §5.3; the store persists as given).
        body: Markdown without the Sources section; ``None`` until the
            first compiled version (§2.2).
        atom_ids: JSON array of FULL memory ids the page cites, sorted
            and unique (the compile pass owns the sort; the store
            persists verbatim).  Cited ids stay in the array when an
            atom is forgotten (§12.4) — that is the dangling citation
            lint reports and the second staleness test reads.
        atoms_hash: sha256 of the newline-joined sorted cited atom ids
            (§2.2).  Fingerprint of the CITED atoms — distinct from the
            routed set whenever a page cites a subset (§12.3).
        scope_terms: JSON array of the routing nouns for this page
            (§2.2).
        compiler: ``"wiki-compile/1"`` plus the model id (§2.2).
        compiled_at: ISO-8601 time of the last compiled version;
            ``None`` until the first compiled version.
        imported: ``True`` when the row was read back from a cluster
            (§8).
        routed_ids: JSON array of the atoms routed to the page at the
            last routing pass (addendum §12.3).
        routed_projects: JSON array of the distinct projects of the
            routed atoms (addendum §12.3).
        routed_at: Time of the last routing (addendum §12.3), written
            as ``datetime.now(UTC).isoformat()`` — the
            ``memories.created_at`` format (``'T'`` separator, UTC
            offset; fix round 2 format contract).  Compared as PARSED
            datetimes, never as raw text; an unparseable value is
            treated as the epoch (stale, conservative).  Advancing it
            clears the first staleness test.
    """

    page_key: str
    project: str
    title: str
    summary: str = ""
    body: str | None = None
    atom_ids: list[str] = field(default_factory=list)
    atoms_hash: str = ""
    scope_terms: list[str] = field(default_factory=list)
    compiler: str = ""
    compiled_at: str | None = None
    imported: bool = False
    routed_ids: list[str] = field(default_factory=list)
    routed_projects: list[str] = field(default_factory=list)
    routed_at: str | None = None


@dataclass(frozen=True, slots=True)
class PageCitation:
    """One (atom, page) pair returned by :meth:`PageStore.citing_pages`.

    One row per atom of the query that a page cites, so a caller chips
    every recall hit by grouping on ``atom_id``.  The chip itself is
    shown only for a page with a compiled body (§12.5) — ``has_body``
    carries that state; routing the chip is the caller's call.

    Attributes:
        atom_id: The cited atom's full memory id (``j.value``).
        page_key: The citing page's slug.
        project: The page's home project.
        title: The page's title.
        summary: The page's one-line summary.
        has_body: ``True`` when the page has a compiled body
            (``body IS NOT NULL``) — the chip-eligibility state (§12.5).
        stale: ``True`` when either §12.3 staleness test marks the page
            (a newer atom in a routed project, or a missing cited atom).
        new_since_routing: Count of atoms with ``created_at`` later than
            ``routed_at`` in the page's routed projects (§12.3 test 1,
            parsed datetime comparison — fix round 2).
        missing_citations: Count of cited atoms no longer in the store
            (§12.3 test 2).
    """

    atom_id: str
    page_key: str
    project: str
    title: str
    summary: str
    has_body: bool
    stale: bool
    new_since_routing: int
    missing_citations: int


@dataclass(frozen=True, slots=True)
class PageStatus:
    """Per-page staleness returned by :meth:`PageStore.page_status`.

    Attributes:
        page_key: The page's slug.
        stale: ``True`` when either §12.3 staleness test marks the page.
        new_since_routing: Count of atoms with ``created_at`` later than
            ``routed_at`` in the page's routed projects (§12.3 test 1,
            parsed datetime comparison — fix round 2).
        missing_citations: Count of cited atoms no longer in the store
            (§12.3 test 2).
    """

    page_key: str
    stale: bool
    new_since_routing: int
    missing_citations: int


# ---------------------------------------------------------------------------
# SQL
# ---------------------------------------------------------------------------

_UPSERT_SQL = """\
INSERT INTO pages (
    page_key, project, title, summary, body, atom_ids, atoms_hash,
    scope_terms, compiler, compiled_at, imported,
    routed_ids, routed_projects, routed_at
)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(page_key) DO UPDATE SET
    project = excluded.project,
    title = excluded.title,
    summary = excluded.summary,
    body = excluded.body,
    atom_ids = excluded.atom_ids,
    atoms_hash = excluded.atoms_hash,
    scope_terms = excluded.scope_terms,
    compiler = excluded.compiler,
    compiled_at = excluded.compiled_at,
    imported = excluded.imported,
    routed_ids = excluded.routed_ids,
    routed_projects = excluded.routed_projects,
    routed_at = excluded.routed_at
"""

_SELECT_COLUMNS = (
    "page_key, project, title, summary, body, atom_ids, atoms_hash, "
    "scope_terms, compiler, compiled_at, imported, "
    "routed_ids, routed_projects, routed_at"
)

# §12.3 staleness tests:
#   test 1 — an atom exists with created_at later than routed_at in one
#            of the routed_projects.  Compared as PARSED datetimes in
#            Python (fix round 2: raw text sorting of mixed ISO/space
#            formats puts 'T' above ' ' and misjudges same-date atoms;
#            SQLite's datetime() would truncate microseconds), fed by
#            _NEWER_ATOMS_SQL below.
#   test 2 — a cited atom is no longer in the store (correlated on the
#            page row ``p``; the COUNT variant shares the WHERE so the
#            status line can report counts (§12.5) from the same scan).
_NEWER_ATOMS_SQL = """\
SELECT m.project, m.created_at FROM memories m
WHERE m.project IN ({placeholders})"""

_STALE_MISSING_EXISTS = """\
EXISTS (
    SELECT 1 FROM json_each(p.atom_ids) j2
    WHERE NOT EXISTS (
        SELECT 1 FROM memories m2 WHERE m2.memory_id = j2.value
    )
)"""

_STALE_MISSING_COUNT = """\
(SELECT COUNT(*) FROM json_each(p.atom_ids) j2
 WHERE NOT EXISTS (
     SELECT 1 FROM memories m2 WHERE m2.memory_id = j2.value
 ))"""


def _citing_sql(placeholders: str) -> str:
    """Build the §12.4-A reverse-read SQL for one atom-id placeholder set.

    Args:
        placeholders: Comma-separated ``?`` placeholders, one per queried
            atom id.

    Returns:
        The full SELECT, ordered by atom id then page key (deterministic).
    """
    return (
        "SELECT "
        "j.value AS atom_id, "
        "p.page_key, p.project, p.title, p.summary, "
        "(p.body IS NOT NULL) AS has_body, "
        "p.routed_projects, p.routed_at, "
        f"{_STALE_MISSING_EXISTS} AS has_missing, "
        f"{_STALE_MISSING_COUNT} AS missing_count "
        "FROM pages p, json_each(p.atom_ids) j "
        f"WHERE j.value IN ({placeholders}) "
        "ORDER BY j.value, p.page_key"
    )


def _page_status_sql(placeholders: str) -> str:
    """Build the per-page staleness SQL for one key placeholder set.

    Args:
        placeholders: Comma-separated ``?`` placeholders, one per queried
            page key.  Keys with no row are simply absent from the result.

    Returns:
        The full SELECT, ordered by page key (deterministic).
    """
    return (
        "SELECT "
        "p.page_key, p.routed_projects, p.routed_at, "
        f"{_STALE_MISSING_EXISTS} AS has_missing, "
        f"{_STALE_MISSING_COUNT} AS missing_count "
        "FROM pages p "
        f"WHERE p.page_key IN ({placeholders}) "
        "ORDER BY p.page_key"
    )


# ---------------------------------------------------------------------------
# §12.3 timestamp handling (fix round 2: one format contract)
# ---------------------------------------------------------------------------

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
"""Unparseable ``routed_at`` values are treated as the epoch: every atom
counts as newer, the page is stale (conservative)."""


def _parse_stored_dt(value: str | None) -> datetime | None:
    """Parse a stored timestamp defensively; ``None`` when unparseable.

    The store writes ``datetime.now(UTC).isoformat()`` — ``'T'``
    separator with a UTC offset (``memories.created_at``,
    :func:`mem_core.types._utc_now_iso`).  Legacy rows may carry the
    space-separated ``%Y-%m-%d %H:%M:%S`` format written by
    pre-fix-round-2 builds; :meth:`datetime.fromisoformat` accepts both
    on Python 3.11+ (and any offset-carrying form).  Naive values are
    read as UTC.  Timestamps are compared as PARSED datetimes, never as
    raw text: text sorting of mixed formats puts ``'T'`` above ``' '``,
    misjudging same-date atoms (fix round 2 blocker).
    """

    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


def _page_routed_dt(routed_at: str | None) -> datetime:
    """The page's routing cut-off: stored ``routed_at`` parsed, epoch
    when absent or unparseable (stale, conservative)."""

    return _parse_stored_dt(routed_at) or _EPOCH


def _count_newer_atoms(
    atom_rows: Sequence[tuple[str, str]],
    routed_projects: set[str],
    routed_dt: datetime,
    created_cache: dict[str, datetime | None],
) -> int:
    """Count (project, created_at) rows newer than ``routed_dt`` within
    the page's routed projects (§12.3 test 1, parsed comparison).

    ``created_cache`` memoises the per-call parse of ``created_at``
    strings — stores reuse the same values heavily, and the parse is
    the only per-row cost.
    """

    count = 0
    for project, created_at in atom_rows:
        if project not in routed_projects:
            continue
        if created_at not in created_cache:
            created_cache[created_at] = _parse_stored_dt(created_at)
        parsed = created_cache[created_at]
        if parsed is not None and parsed > routed_dt:
            count += 1
    return count


# ---------------------------------------------------------------------------
# PageStore
# ---------------------------------------------------------------------------


class PageStore:
    """SQLite-backed store for the ``pages`` table (wiki plan §2.2).

    Opens the SAME database file as :class:`RelationalStore` and applies
    the numbered migrations on open (idempotent — the runner records
    every applied file, so opening an already-migrated store is a
    no-op).  Migration 006 creates the ``pages`` table, the addendum
    §12.3 routing columns and the ``idx_memories_project_created``
    index the staleness tests read.

    The outbox is optional and injected as the
    :class:`~mem_core.ports.Outbox` port (conventionally a
    :class:`~mem_core.storage.outbox_sqlite.SQLiteOutbox` on
    ``<store>.outbox.db``): :meth:`record_outbox` writes page rows
    through it unchanged.  With no outbox injected, the read and write
    methods work and :meth:`record_outbox` raises
    :class:`PageStoreError`.

    Concurrency: WAL mode + 5-second busy_timeout, as for the store
    (the shared connection pragmas).  Public methods delegate to sync
    sqlite3 via :func:`asyncio.to_thread`.

    Args:
        db_path: Path of the store database file — the same file
            :class:`RelationalStore` is opened on.  The migrations run
            on open, so a fresh file gets the full schema and a 005-era
            file gains 006.
        outbox: Optional outbox port for :meth:`record_outbox`.
    """

    _conn: sqlite3.Connection
    _outbox: Outbox | None
    _in_tx: bool

    def __init__(
        self,
        db_path: str | Path,
        *,
        outbox: Outbox | None = None,
    ) -> None:
        self._conn = _open_store_connection(str(db_path))
        self._conn.row_factory = sqlite3.Row
        apply_migrations(self._conn)
        self._outbox = outbox
        self._in_tx = False

    @contextlib.contextmanager
    def tx(self) -> Generator[PageStore]:
        """Transaction context manager (single-owner, house pattern).

        Groups statements in a single explicit transaction — commits on
        success, rolls back on exception.  While active, the write
        methods (``upsert_page``, ``delete_page``) skip their own
        commits so the outer transaction controls the boundary; the
        transaction owner commits via the context manager itself.
        The wiki compile pass uses this to advance every page's routed
        columns in ONE transaction (addendum §12.9 W7).

        Transactions are single-owner: entering ``tx()`` while one is
        already open on this instance raises :class:`RuntimeError`
        rather than silently folding the second caller's statements
        into the first owner's boundary.

        Yields:
            The store instance (for chaining).

        Note:
            The outbox is a SEPARATE database file with its own
            connection; ``tx()`` cannot span it (the atom store's
            best-effort outbox pattern applies — a failing outbox row
            never blocks a page write).
        """
        if self._in_tx:
            raise RuntimeError(
                "PageStore.tx() re-entry detected: this store already has "
                "an open transaction, and transactions are single-owner.  "
                "The pending transaction must commit or roll back before "
                "this caller may open its own."
            )
        self._in_tx = True
        self._conn.execute("BEGIN")
        try:
            yield self
            self._conn.commit()
        except Exception:
            try:
                self._conn.rollback()
            except sqlite3.ProgrammingError:
                pass  # no active transaction
            raise
        finally:
            self._in_tx = False

    def close(self) -> None:
        """Close the underlying SQLite connection.

        Attempts a WAL checkpoint first; a failing checkpoint is logged
        at DEBUG and swallowed only when it is a
        :class:`sqlite3.OperationalError` (locked/corrupt DB — harmless
        before close).  Any other exception propagates.
        """
        if self._conn:
            try:
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.OperationalError as exc:
                _LOG.debug("wal_checkpoint(TRUNCATE) failed on close: %s", exc)
            self._conn.close()

    # -- validation ---------------------------------------------------------

    @staticmethod
    def _validate_page_key(page_key: str) -> None:
        """Enforce the §2.2 / §12.5 page-key rules; raise on violation.

        Rules: non-empty, at most :data:`PAGE_KEY_MAX_LEN` characters
        (§12.5 chip budget), never ``"index"`` (§2.2 — the generated
        catalog owns that key), and a ``layout.slugify``-shaped slug:
        lowercase alphanumerics in single-hyphen runs.

        Args:
            page_key: The key to validate.

        Raises:
            PageStoreError: On the first violated rule.
        """
        if not page_key:
            raise PageStoreError("page_key must not be empty")
        if len(page_key) > PAGE_KEY_MAX_LEN:
            raise PageStoreError(
                f"page_key exceeds the {PAGE_KEY_MAX_LEN}-character cap "
                f"(§12.5 chip budget): {page_key!r}"
            )
        if page_key == PAGE_KEY_RESERVED:
            raise PageStoreError(
                f"page_key {PAGE_KEY_RESERVED!r} is reserved for the "
                "generated catalog (§2.2)"
            )
        if not _PAGE_KEY_RE.fullmatch(page_key):
            raise PageStoreError(
                f"page_key must be a layout.slugify slug "
                f"(lowercase alphanumerics in single-hyphen runs): {page_key!r}"
            )

    # -- row <-> record -----------------------------------------------------

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> PageRecord:
        """Build a :class:`PageRecord` from a ``pages`` row."""
        return PageRecord(
            page_key=row["page_key"],
            project=row["project"],
            title=row["title"],
            summary=row["summary"],
            body=row["body"],
            atom_ids=cast("list[str]", json.loads(row["atom_ids"])),
            atoms_hash=row["atoms_hash"],
            scope_terms=cast("list[str]", json.loads(row["scope_terms"])),
            compiler=row["compiler"],
            compiled_at=row["compiled_at"],
            imported=bool(row["imported"]),
            routed_ids=cast("list[str]", json.loads(row["routed_ids"])),
            routed_projects=cast("list[str]", json.loads(row["routed_projects"])),
            routed_at=row["routed_at"],
        )

    @staticmethod
    def _record_params(page: PageRecord) -> tuple[object, ...]:
        """Serialize a :class:`PageRecord` to upsert statement params."""
        return (
            page.page_key,
            page.project,
            page.title,
            page.summary,
            page.body,
            json.dumps(page.atom_ids),
            page.atoms_hash,
            json.dumps(page.scope_terms),
            page.compiler,
            page.compiled_at,
            int(page.imported),
            json.dumps(page.routed_ids),
            json.dumps(page.routed_projects),
            page.routed_at,
        )

    # -- Port-shaped CRUD (§2.2) --------------------------------------------

    async def upsert_page(self, page: PageRecord) -> None:
        """Insert or replace a page row (one committed upsert).

        ``ON CONFLICT(page_key) DO UPDATE`` replaces every column — a
        compile replaces the row's body and records the new state
        (§2.5); the identity is the ``page_key``, stable across edits.

        Args:
            page: The full page state.  The JSON-array fields are
                persisted verbatim: ``atom_ids`` must arrive sorted and
                unique and ``atoms_hash`` must match it — both are the
                compile pass's contract (§2.2, §3.4), not re-derived
                here.

        Raises:
            PageStoreError: When the ``page_key`` violates the §2.2 /
                §12.5 rules (see :meth:`_validate_page_key`).
            sqlite3.Error: On a constraint violation (e.g. an empty
                ``project`` or ``title`` against the NOT NULL columns).
        """
        self._validate_page_key(page.page_key)
        await asyncio.to_thread(self._upsert_page, page)

    def _upsert_page(self, page: PageRecord) -> None:
        """Sync upsert implementation."""
        self._conn.execute(_UPSERT_SQL, self._record_params(page))
        if not self._in_tx:
            self._conn.commit()

    async def get_page(self, page_key: str) -> PageRecord | None:
        """Return one page's record, or ``None`` when no such page.

        Args:
            page_key: The page's slug.

        Returns:
            The :class:`PageRecord`, or ``None``.
        """
        return await asyncio.to_thread(self._get_page, page_key)

    def _get_page(self, page_key: str) -> PageRecord | None:
        """Sync get implementation."""
        row = self._conn.execute(
            f"SELECT {_SELECT_COLUMNS} FROM pages WHERE page_key = ?",
            (page_key,),
        ).fetchone()
        return self._row_to_record(row) if row is not None else None

    async def list_pages(self) -> list[PageRecord]:
        """Return every page row, ordered by ``page_key``.

        Returns:
            All :class:`PageRecord` rows, deterministic order.  A caller
            that needs per-page staleness combines this with
            :meth:`page_status` (the loci ``loci_pages`` tool does).
        """
        return await asyncio.to_thread(self._list_pages)

    def _list_pages(self) -> list[PageRecord]:
        """Sync list implementation."""
        rows = self._conn.execute(
            f"SELECT {_SELECT_COLUMNS} FROM pages ORDER BY page_key"
        ).fetchall()
        return [self._row_to_record(row) for row in rows]

    async def delete_page(self, page_key: str) -> bool:
        """Delete one page row — the ``wiki drop`` forget order (§2.4).

        Only the row goes: cited atoms are untouched (there is no
        foreign key, §2.2), and the caller records the ``"page-delete"``
        outbox row separately (:meth:`record_outbox`) so the push can
        remove the cluster file.

        Args:
            page_key: The page's slug.

        Returns:
            ``True`` when a row was deleted, ``False`` when the key was
            unknown (absence is the goal state — no error).
        """
        return await asyncio.to_thread(self._delete_page, page_key)

    def _delete_page(self, page_key: str) -> bool:
        """Sync delete implementation."""
        cursor = self._conn.execute("DELETE FROM pages WHERE page_key = ?", (page_key,))
        if not self._in_tx:
            self._conn.commit()
        return cursor.rowcount > 0

    # -- Outbox (§2.2) -------------------------------------------------------

    async def record_outbox(
        self,
        page_key: str,
        project: str,
        op: PageOutboxOp,
    ) -> None:
        """Record a page's pending sync state in the outbox.

        Writes a ``sync_outbox`` row with ``memory_id =
        "page:<page_key>"`` and the given project through the injected
        outbox port's ``record`` — unchanged, since the outbox's id
        column is TEXT and ``op`` is a member of :data:`OutboxOp`
        (§2.2).  Rows coalesce by ``memory_id`` in the outbox itself: a
        later ``"page-delete"`` refreshes the ``"page-upsert"`` row in
        place, latest event wins.

        Args:
            page_key: The page's slug (non-empty).
            project: The page's home project (``page.project``).
            op: ``"page-upsert"`` (page written) or ``"page-delete"``
                (page dropped).

        Raises:
            PageStoreError: When no outbox was injected, when
                ``page_key`` is empty, or when ``op`` is not a page
                operation (a memory op against a ``page:`` id would
                poison the push's row handling, §2.4).
        """
        if self._outbox is None:
            raise PageStoreError(
                "record_outbox needs an outbox: open the PageStore with "
                "outbox=... (e.g. SQLiteOutbox on <store>.outbox.db)"
            )
        if not page_key:
            raise PageStoreError("record_outbox: page_key must not be empty")
        if op not in _PAGE_OUTBOX_OPS:
            raise PageStoreError(
                f"record_outbox: {op!r} is not a page operation "
                "(expected 'page-upsert' or 'page-delete')"
            )
        memory_id = f"{PAGE_OUTBOX_ID_PREFIX}{page_key}"
        await self._outbox.record(memory_id, project, op)

    # -- Reverse chip lookup (§12.4 option A) --------------------------------

    async def citing_pages(self, memory_ids: list[str]) -> list[PageCitation]:
        """Return the pages that CITE the given atoms, with staleness.

        The reverse chip lookup of §12.4 option A: one SQLite query over
        ``pages`` and ``json_each(p.atom_ids)`` filtered by the queried
        ids, then the two §12.3 staleness tests per cited page.  Only
        CITATIONS count — an atom merely routed to a page (present in
        ``routed_ids`` but not ``atom_ids``) yields nothing: the page
        does not state it (§12.5).  An unknown atom yields nothing.

        Result order: by atom id, then page key (deterministic).  A page
        citing several queried atoms appears once per atom, so the
        caller chips every hit by grouping on ``atom_id``; the chip
        itself is shown only for rows with ``has_body`` (§12.5).

        Args:
            memory_ids: Full memory ids to look up.  An empty list
                returns ``[]`` without querying.

        Returns:
            One :class:`PageCitation` per (atom, citing page) pair.
        """
        if not memory_ids:
            return []
        return await asyncio.to_thread(self._citing_pages, memory_ids)

    def _citing_pages(self, memory_ids: list[str]) -> list[PageCitation]:
        """Sync reverse-read implementation."""
        placeholders = ",".join("?" for _ in memory_ids)
        rows = self._conn.execute(
            _citing_sql(placeholders),
            tuple(memory_ids),
        ).fetchall()
        # §12.3 test 1 in Python (fix round 2): parsed datetime
        # comparison, never raw text.  One scan of the cited pages'
        # routed projects feeds every distinct page.
        newer = self._newer_counts(
            {
                (row["page_key"], row["routed_projects"], row["routed_at"])
                for row in rows
            }
        )
        return [
            PageCitation(
                atom_id=row["atom_id"],
                page_key=row["page_key"],
                project=row["project"],
                title=row["title"],
                summary=row["summary"],
                has_body=bool(row["has_body"]),
                stale=bool(newer[row["page_key"]][0]) or bool(row["has_missing"]),
                new_since_routing=newer[row["page_key"]][1],
                missing_citations=int(row["missing_count"]),
            )
            for row in rows
        ]

    def _newer_counts(
        self, pages: set[tuple[str, str, str | None]]
    ) -> dict[str, tuple[bool, int]]:
        """§12.3 test 1 per distinct page: ``(has_newer, new_count)``.

        ``pages`` holds ``(page_key, routed_projects_json, routed_at)``
        triples.  One scan of the memories in the union of the routed
        projects feeds every page; comparisons are parsed datetimes
        (fix round 2), never raw text.  An unparseable ``routed_at`` is
        the epoch (everything counts, stale); an unparseable
        ``created_at`` cannot be placed in time and does not count.
        """

        if not pages:
            return {}
        routed: dict[str, tuple[set[str], datetime]] = {}
        projects: set[str] = set()
        for page_key, routed_projects_json, routed_at in pages:
            page_projects = set(cast("list[str]", json.loads(routed_projects_json)))
            routed[page_key] = (page_projects, _page_routed_dt(routed_at))
            projects |= page_projects
        if not projects:
            return {page_key: (False, 0) for page_key in routed}
        placeholders = ",".join("?" for _ in projects)
        atom_rows = self._conn.execute(
            _NEWER_ATOMS_SQL.format(placeholders=placeholders),
            tuple(sorted(projects)),
        ).fetchall()
        rows = [(row["project"], row["created_at"]) for row in atom_rows]
        created_cache: dict[str, datetime | None] = {}
        result: dict[str, tuple[bool, int]] = {}
        for page_key, (page_projects, routed_dt) in routed.items():
            new_count = _count_newer_atoms(
                rows, page_projects, routed_dt, created_cache
            )
            result[page_key] = (new_count > 0, new_count)
        return result

    # -- Staleness (§12.3) ---------------------------------------------------

    async def page_status(self, page_keys: list[str]) -> list[PageStatus]:
        """Return per-page staleness for the given keys.

        Both §12.3 staleness tests: (1) an atom exists with
        ``created_at`` later than ``routed_at`` in one of the
        ``routed_projects`` — compared as PARSED datetimes in Python
        (fix round 2: raw text sorting misjudges mixed ISO/space
        formats); (2) a cited atom is no longer in the store (one SQL
        ``EXISTS``).  Advancing ``routed_at`` clears test 1, never test
        2 (§12.3): a page whose cited atom was forgotten stays stale
        until the next compile drops the citation.  An unparseable
        ``routed_at`` is treated as the epoch (stale, conservative).

        Keys with no page row are absent from the result (the caller
        distinguishes "unknown page" itself).  An empty list returns
        ``[]`` without querying.

        Args:
            page_keys: Page slugs to check.

        Returns:
            One :class:`PageStatus` per existing page, ordered by
            ``page_key``.
        """
        if not page_keys:
            return []
        return await asyncio.to_thread(self._page_status, page_keys)

    def _page_status(self, page_keys: list[str]) -> list[PageStatus]:
        """Sync staleness implementation."""
        placeholders = ",".join("?" for _ in page_keys)
        rows = self._conn.execute(
            _page_status_sql(placeholders),
            tuple(page_keys),
        ).fetchall()
        # §12.3 test 1 in Python (fix round 2): parsed datetime
        # comparison, never raw text.
        newer = self._newer_counts(
            {
                (row["page_key"], row["routed_projects"], row["routed_at"])
                for row in rows
            }
        )
        return [
            PageStatus(
                page_key=row["page_key"],
                stale=bool(newer[row["page_key"]][0]) or bool(row["has_missing"]),
                new_since_routing=newer[row["page_key"]][1],
                missing_citations=int(row["missing_count"]),
            )
            for row in rows
        ]
