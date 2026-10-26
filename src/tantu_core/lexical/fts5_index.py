"""FTS5 LexicalIndex adapter for tantu_core.

Implements the :class:`~tantu_core.ports.LexicalIndex` port using
SQLite's FTS5 full-text search engine.

The FTS5 virtual table uses **external content** mode
(`content='memories'`) so it stores no content itself — it points
back to the ``memories.content`` column via the rowid mirror.  This
avoids double storage while keeping lexical search available.

Three AFTER triggers (`_ai`, `_au`, `_ad`) on the ``memories`` table
keep the index in sync **transactionally**, so any ``INSERT``/``UPDATE`
/``DELETE`` that RelationalStore performs is immediately reflected in
FTS5 search results — no explicit ``index_memory()`` call is needed.

Score convention: FTS5 ``rank`` is a negative BM25 score (lower =
worse), so we negate it for the "higher is better" convention used
by the rest of tantu_core.

Scope pushdown: ``WHERE memories.project = ?`` and optionally
``AND memories.topic_id = ?`` are pushed into the search query via
the join to ``memories``.

Usage
-----
>>> import asyncio
>>> from tantu_core.lexical.fts5_index import FTS5Index
>>> index = FTS5Index(":memory:")
>>> try:
...     hits = await index.search("how do I authenticate?", k=10)
... finally:
...     index.close()
"""

from __future__ import annotations

import asyncio
import re
import sqlite3
import typing

from tantu_core.ports import LexicalIndex
from tantu_core.types import Hit, Scope

if typing.TYPE_CHECKING:
    pass


# ---------------------------------------------------------------------------
# Public utility
# ---------------------------------------------------------------------------


def fts5_escape(query: str) -> str:
    """Rewrite free-text into a safe FTS5 ``MATCH`` expression.

    Natural-language questions routinely contain characters that FTS5's
    query grammar treats as syntax: ``?`` is an illegal bare token,
    hyphens start column filters or prefix markers, quotes and
    parentheses break the expression.  Feeding raw question text to
    ``MATCH`` therefore raises ``fts5 syntax error`` or ``no such
    column``.

    The fix is lossless for the default ``unicode61`` tokenizer and
    preserves BM25 semantics: extract the word tokens and wrap each
    one in double quotes (quoted string matching), joined by ``OR``
    (disjunction).  Any character the tokenizer would discard
    (punctuation) is dropped, so a quoted token can never
    re-introduce query syntax.

    ``OR`` is chosen over the default implicit ``AND`` because these
    queries are natural-language *questions* ("Where is the API key
    stored?"): function words like "where"/"is" would otherwise make
    almost any question match nothing.  With ``OR``, BM25's idf
    weighting naturally downweights ubiquitous tokens and ranks
    documents containing many distinctive query tokens first.

    Args:
        query: Arbitrary user text.

    Returns:
        A safe ``MATCH`` string, e.g.
        ``"where" OR "is" OR "the" OR "api" OR "key"``.
        Empty string when *query* contains no word tokens (callers
        should short-circuit and return no hits).
    """
    tokens = re.findall(r"\w+", query)
    return " OR ".join(f'"{token}"' for token in tokens)


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

_FTS5_SCHEMA: str = """\
-- FTS5 contentless: external content = memories.content.
-- Triggers (below) keep this in sync within the same transaction.
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts
    USING fts5(
        content,
        content='memories',
        content_rowid='rowid'
    );

-- Trigger: INSERT — sync FTS5 on new memory.
-- ON CONFLICT DO NOTHING ensures idempotency when multiple
-- connections fire triggers on the same memory.
CREATE TRIGGER IF NOT EXISTS memories_fts_ai
    AFTER INSERT ON memories
BEGIN
    INSERT OR IGNORE INTO memories_fts(rowid, content)
    VALUES (new.rowid, new.content);
END;

-- Trigger: UPDATE — sync FTS5 when memory content changes.
-- 'delete' command + INSERT: FTS5 must rebuild its inverted index
-- on content changes; the 'delete' command form clears the old entry
-- before re-indexing the new content.
CREATE TRIGGER IF NOT EXISTS memories_fts_au
    AFTER UPDATE ON memories
BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content)
        VALUES('delete', old.rowid, old.content);
    INSERT INTO memories_fts(rowid, content)
        VALUES (new.rowid, new.content);
END;

-- Trigger: DELETE — remove from FTS5 when memory is deleted.
CREATE TRIGGER IF NOT EXISTS memories_fts_ad
    AFTER DELETE ON memories
BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content)
        VALUES('delete', old.rowid, old.content);
END;
"""


def _ensure_fts5_schema(conn: sqlite3.Connection) -> None:
    """Create the FTS5 table + triggers if they don't exist; seed only on create.

    Uses ``IF NOT EXISTS`` so repeated calls are harmless (idempotent).

    The FTS5 table uses **external content** mode
    (``content='memories'``, ``content_rowid='rowid'``) so it stores no
    content itself — it points back to the ``memories.content`` column.
    Three triggers keep it synchronized transactionally with the
    ``memories`` table on the same connection (and any other connection
    sharing the same DB file).

    **Seed-on-create:** whether the FTS5 table existed is detected
    BEFORE the ``CREATE``.  Only when the table was just created is it
    seeded with all existing rows from ``memories`` — this preserves the
    property "an FTS5 index finds rows inserted before the index
    existed" while making attach-to-existing-DB construction write-free
    (no write transaction on a read path): a read-only database can
    still serve recall, and construction no longer races a concurrent
    writer batch for the write lock.

    Args:
        conn: SQLite connection (WAL mode recommended).
    """
    table_pre_existed = (
        conn.execute(
            """\
            SELECT 1 FROM sqlite_master
            WHERE type = 'table' AND name = 'memories_fts'
            """
        ).fetchone()
        is not None
    )
    conn.executescript(_FTS5_SCHEMA)
    if not table_pre_existed:
        # First construction on this DB: seed the freshly created table
        # with all rows that pre-date the index.  Deleted rowids don't
        # re-appear because the SELECT only returns existing memories
        # rows.
        conn.execute(
            """\
            INSERT OR IGNORE INTO memories_fts(rowid, content)
                SELECT rowid, content FROM memories
            """
        )
        conn.commit()


# ---------------------------------------------------------------------------
# Concrete adapter
# ---------------------------------------------------------------------------


class FTS5Index(LexicalIndex):
    """FTS5 lexical search adapter.

    Uses FTS5 in **external content** mode
    (``content='memories'``, ``content_rowid='rowid'``) — no double
    storage.  The virtual table points back to the ``memories.content``
    column.

    Three triggers on the ``memories`` table keep the index in sync
    **transactionally** — ``append()`` via
    :class:`~tantu_core.storage.relational_store.RelationalStore`
    automatically populates the index without any explicit
    ``index_memory()`` call.

    The constructor opens its own connection (not shared with
    :class:`~tantu_core.storage.relational_store.RelationalStore`);
    it points to the same database file and shares the FTS5 virtual
    table + triggers with whatever wrote the ``memories`` table.

    Score convention: negated BM25 rank (positive, higher = better).

    Args:
        db_path: Database file path. ``None`` or ``":memory:"`` for
            ephemeral in-memory databases.

    Usage:
        >>> idx = FTS5Index("tantu.db")
        >>> hits = await idx.search("authentication", k=10)
        >>> idx.close()
    """

    _conn: sqlite3.Connection

    def __init__(self, db_path: str | None = None) -> None:
        """Create an FTS5 index backed by *db_path*.

        Opens a fresh SQLite connection with WAL mode, busy timeout,
        FK enforcement, and the FTS5 schema.

        Args:
            db_path: Database file path, or ``None`` for in-memory.
        """
        path_str: str | None = str(db_path) if db_path is not None else None
        self._conn = sqlite3.connect(path_str or ":memory:", check_same_thread=False)
        self._conn.execute("PRAGMA busy_timeout = 5000")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA foreign_keys = ON")
        _ensure_fts5_schema(self._conn)

    # -- Port: search -----------------------------------------------------

    async def search(
        self,
        query: str,
        *,
        k: int = 10,
        scope: Scope | None = None,
    ) -> list[Hit]:
        """BM25 lexical search via FTS5 MATCH (runs off the event loop).

        The sync FTS5 query fetch is executed via
        :func:`asyncio.to_thread` (same pattern as
        :class:`~tantu_core.storage.relational_store.RelationalStore`),
        so recall never blocks the event loop.

        Joins ``memories_fts`` → ``memories`` on ``rowid`` to access
        the ``project`` and ``topic_id`` columns for scope pushdown.
        Raw queries are first escaped through
        :func:`fts5_escape` to prevent FTS5 syntax errors.
        Empty/blank queries return immediately with no results.

        Args:
            query: Free-text query for FTS5.
            k: Maximum number of results.
            scope: Optional project/topic scoping.

        Returns:
            Ranked hits (highest BM25 score first, 1-indexed).
        """
        match_query = fts5_escape(query)
        if not match_query:
            return []

        scope_project = scope.project if scope else None
        scope_topic = scope.topic if scope else None
        return await asyncio.to_thread(
            self._search, match_query, scope_project, scope_topic, k
        )

    def _search(
        self,
        match_query: str,
        scope_project: str | None,
        scope_topic: str | None,
        k: int,
    ) -> list[Hit]:
        """Sync BM25 search implementation (called via ``to_thread``)."""

        if scope_project is not None and scope_topic is not None:
            rows = self._conn.execute(
                """\
                SELECT m.memory_id, -fts.rank AS score
                FROM memories_fts fts
                JOIN memories m ON m.rowid = fts.rowid
                WHERE memories_fts MATCH ?
                  AND m.project = ?
                  AND m.topic_id = ?
                ORDER BY fts.rank ASC
                LIMIT ?
                """,
                (match_query, scope_project, scope_topic, k),
            ).fetchall()
        elif scope_project is not None:
            rows = self._conn.execute(
                """\
                SELECT m.memory_id, -fts.rank AS score
                FROM memories_fts fts
                JOIN memories m ON m.rowid = fts.rowid
                WHERE memories_fts MATCH ?
                  AND m.project = ?
                ORDER BY fts.rank ASC
                LIMIT ?
                """,
                (match_query, scope_project, k),
            ).fetchall()
        elif scope_topic is not None:
            rows = self._conn.execute(
                """\
                SELECT m.memory_id, -fts.rank AS score
                FROM memories_fts fts
                JOIN memories m ON m.rowid = fts.rowid
                WHERE memories_fts MATCH ?
                  AND m.topic_id = ?
                ORDER BY fts.rank ASC
                LIMIT ?
                """,
                (match_query, scope_topic, k),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """\
                SELECT m.memory_id, -fts.rank AS score
                FROM memories_fts fts
                JOIN memories m ON m.rowid = fts.rowid
                WHERE memories_fts MATCH ?
                ORDER BY fts.rank ASC
                LIMIT ?
                """,
                (match_query, k),
            ).fetchall()

        return [
            Hit(memory_id=str(row[0]), score=float(row[1]), rank=i + 1)
            for i, row in enumerate(rows)
        ]

    # -- Concrete: index_memory ------------------------------------------

    async def index_memory(
        self,
        memory_id: str,
        content: str,
    ) -> None:
        """No-op: triggers on the ``memories`` table handle sync.

        The FTS5 table is synchronized transactionally with the
        ``memories`` table via the ``_ai``/``_au``/``_ad`` triggers.
        Any ``INSERT``/``UPDATE``/``DELETE`` on ``memories`` (via
        :class:`~tantu_core.storage.relational_store.RelationalStore`
        or any other connection sharing the same DB file) is
        immediately reflected in FTS5 search results.

        This method is NOT part of the :class:`~tantu_core.ports.
        LexicalIndex` Protocol — the Protocol declares only ``search``.
        It exists for symmetry with the vector adapters' concrete
        ``index_memory`` (adapters implement the broader adapter
        pattern used by vector adapters); FTS5 sync itself is handled
        by triggers, so no tantu_core caller invokes this.

        Args:
            memory_id: Ignored.
            content: Ignored.
        """
        return None

    async def indexed(self) -> int:
        """Return the number of rows in the FTS5 virtual table.

        This is the number of memories that have been indexed (all
        memories since the index was initialized, thanks to triggers).
        The sync COUNT runs via :func:`asyncio.to_thread` (same
        sync-private pattern as ``_search_sync``) so it never blocks
        the event loop.

        Returns:
            Number of indexed memory records.
        """
        return await asyncio.to_thread(self._indexed)

    def _indexed(self) -> int:
        """Sync COUNT implementation (called via ``to_thread``)."""
        count = self._conn.execute("SELECT COUNT(*) FROM memories_fts").fetchone()
        return int(count[0]) if count else 0

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()
