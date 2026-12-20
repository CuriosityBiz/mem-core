"""LanceDB native FTS lexical adapter for mem_core (plan 2026-12-19, L2).

Implements the :class:`~mem_core.ports.LexicalIndex` port on top of
LanceDB's native full-text index, so the lexical leg can read the SAME
Lance table that carries the vector leg (plan §1.1: one table holds
both legs).  SQLite stays canonical; the Lance table — including the
``content`` text column fed by
:class:`~mem_core.vector.lancedb_index.LanceDBIndex` — is a derived,
rebuildable store.

The index is configured toward FTS5 parity (plan §3.2, reviewer-corrected
2026-12-19): ``base_tokenizer="simple"``, ``stem=False``,
``remove_stop_words=False``, ``ascii_folding=True``, ``lower_case=True`` —
the closest native equivalent of FTS5's ``unicode61`` defaults.  The
correction: unicode61 folds diacritics by default (``remove_diacritics=1``),
so the Lance adapter folds too (no stemming, no stop-word removal, ASCII
folding ON — measured mean top-k Jaccard@5 vs FTS5: 0.9583 folding ON vs
0.8750 OFF on the fixture corpus).  Kwarg names/spelling verified against
the installed lancedb 0.42.1 source: ``table.py:2365``
(``base_tokenizer``), ``:2368`` (``lower_case``), ``:2369`` (``stem``),
``:2370`` (``remove_stop_words``), ``:2372`` (``ascii_folding``).

Query normalization reuses :func:`~mem_core.lexical.fts5_index.fts5_escape`
untouched as the single token normalizer: word tokens (``\\w+``) joined
with OR semantics, empty token list → no hits.  The escaped output is
adapted to Lance's grammar as a :class:`~lancedb.query.BooleanQuery` of
``SHOULD`` clauses — NOT as the raw quoted string, because Lance treats
double-quoted strings as phrase queries and would require an index built
with positions (probe, lancedb 0.42.1).

Score convention: Lance ``_score`` is already higher-is-better (probe),
so the adapter passes it through WITHOUT negation — matching the port's
"highest score first" convention that FTS5 reaches by negating its rank
(``fts5_index.py``).  Ties are broken by engine order, which the port
does not pin (neither does FTS5); rank-based RRF fusion is the layer
that pins tie-breaks.

Index upkeep (plan §3.4): a LanceDB ``mode="overwrite"`` table drops
every index (probe).  :class:`~mem_core.vector.lancedb_index.LanceDBIndex`
exposes ``add_overwrite_hook``; register :meth:`on_table_overwritten`
there so the FTS index is recreated on every republish.  As a safety
net, :meth:`search` ensures the index exists before querying, which
also covers the table-creation race: if the vector adapter created the
table first and no FTS index exists yet at the first lexical search,
the index is AUTO-CREATED on demand (decision, tested).  If the Lance
table itself does not exist, a typed
:class:`~mem_core.lexical.errors.LexicalIndexError` is raised instead —
the lexical adapter never creates the shared table; the vector adapter
owns its lifecycle (both legs share one table, plan §1.1).

Usage
-----
>>> import asyncio
>>> # vector_idx owns the shared Lance table:
>>> #   vector_idx = LanceDBIndex("mem.db", dim=384)
>>> #   vector_idx.add_overwrite_hook(lex_idx.on_table_overwritten)
>>> lex_idx = LanceLexicalIndex("mem.db.lancedb")
>>> try:
...     hits = asyncio.run(lex_idx.search("how do I authenticate?", k=10))
... finally:
...     lex_idx.close()
"""

from __future__ import annotations

import asyncio
import re
import threading
from datetime import timedelta
from pathlib import Path
from typing import Any

from mem_core.lexical.errors import (
    LexicalBackendUnavailableError,
    LexicalIndexError,
)
from mem_core.lexical.fts5_index import fts5_escape
from mem_core.ports import LexicalIndex
from mem_core.types import Hit, Scope

_CONTENT_COLUMN = "content"
_FTS_INDEX_TYPE = "FTS"

# fts5_escape output is `"tok" OR "tok" OR ...`; each token is \w+ and
# can never contain a quote, so this recovers exactly the helper's tokens.
_QUOTED_TOKEN_RE = re.compile(r'"([^"]*)"')


class LanceLexicalIndex(LexicalIndex):
    """Native-FTS lexical adapter over the shared Lance memories table.

    Args:
        lancedb_path: Local LanceDB index directory written by
            :class:`~mem_core.vector.lancedb_index.LanceDBIndex`
            (default derivation: ``<canonical db>.lancedb``).
        table_name: Shared table name; the vector adapter's default is
            ``"memories"``.

    The adapter opens its own LanceDB connection (read consistency
    interval 0) and re-opens the table on every operation, so it always
    sees the latest published version — including versions republished
    by an overwrite from the vector adapter.

    Notes:
        There is deliberately no ``index_memory`` method: the text
        column is written by the vector adapter's feed paths
        (``_replace`` / ``index_memory`` / reconcile), never by the
        lexical adapter.  A memory becomes lexical-visible exactly when
        it becomes vector-visible (plan §4 sync paragraph).
    """

    def __init__(
        self,
        lancedb_path: str | Path,
        *,
        table_name: str = "memories",
    ) -> None:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table_name):
            raise ValueError("LanceDB table name must be a simple identifier")
        path = str(Path(lancedb_path).expanduser().resolve())
        if "://" in path:
            raise LexicalIndexError("LanceDB index paths must be local directories")
        try:
            import lancedb  # type: ignore[import-not-found]
        except ImportError as exc:
            raise LexicalBackendUnavailableError(
                "LanceDB lexical search was selected but its optional "
                "dependencies are unavailable. Install mem-core[lancedb] "
                "(or uv sync --extra lancedb)."
            ) from exc

        self._lock = threading.RLock()
        self._table_name = table_name
        self._closed = False
        self._db: Any = lancedb.connect(path, read_consistency_interval=timedelta(0))

    def close(self) -> None:
        """Release the underlying engine handles."""
        with self._lock:
            if not self._closed:
                try:
                    self._db.close()
                finally:
                    self._db = None
                    self._closed = True

    # -- Port: search -----------------------------------------------------

    async def search(
        self,
        query: str,
        *,
        k: int = 10,
        scope: Scope | None = None,
    ) -> list[Hit]:
        """BM25 lexical search via the Lance native FTS index.

        The synchronous engine work runs via :func:`asyncio.to_thread`,
        same pattern as the other adapters.

        Args:
            query: Free-text query, normalized through ``fts5_escape``.
            k: Maximum number of results.
            scope: Optional project/topic scoping, pushed into the query
                via ``.where`` like the vector side.

        Returns:
            Ranked hits (Lance ``_score``, higher = better, 1-indexed).

        Raises:
            LexicalIndexError: If the shared Lance table does not exist
                (build the vector index first) or lacks the ``content``
                column (republish the vector index).
        """
        return await asyncio.to_thread(self._search, query, k, scope)

    def _search(self, query: str, k: int, scope: Scope | None) -> list[Hit]:
        """Sync search implementation (called via ``to_thread``)."""
        from lancedb.query import (
            BooleanQuery,
            FullTextQuery,
            MatchQuery,
            Occur,
        )

        # fts5_escape is the single token normalizer (plan §3.2):
        # \w+ tokens with OR semantics; no word tokens → no hits.
        match_query = fts5_escape(query)
        if not match_query:
            return []
        tokens = _QUOTED_TOKEN_RE.findall(match_query)
        if not tokens or k < 1:
            return []

        with self._lock:
            table = self._open_table()
            self._ensure_fts_index(table)
            # MatchQuery defaults are the wanted behaviour (exact match,
            # operator OR); mypy without the pydantic plugin treats the
            # pydantic kw_only defaults as required arguments.
            queries: list[tuple[Occur, FullTextQuery]] = [
                (Occur.SHOULD, MatchQuery(token))  # type: ignore[call-arg]
                for token in tokens
            ]
            search = table.search(BooleanQuery(queries=queries))
            if scope is not None:
                filters: list[str] = []
                for column, value in (
                    ("project", scope.project),
                    ("topic_id", scope.topic),
                ):
                    if value is not None:
                        literal = value.replace("'", "''")
                        filters.append(f"{column} = '{literal}'")
                if filters:
                    search = search.where(" AND ".join(filters), prefilter=True)
            rows = search.limit(k).to_list()

        # Lance `_score` is higher-is-better (probe): pass it through
        # without negation — the port convention FTS5 reaches by
        # negating its rank.  Rows are unique per memory_id (the merge
        # key), so no dedupe is needed.
        return [
            Hit(
                memory_id=str(row["memory_id"]),
                score=float(row["_score"]),
                rank=rank,
            )
            for rank, row in enumerate(rows, 1)
        ]

    # -- Index upkeep ------------------------------------------------------

    def on_table_overwritten(self, table: Any) -> None:
        """Recreate the FTS index on a freshly overwritten table.

        Register with
        :meth:`~mem_core.vector.lancedb_index.LanceDBIndex.add_overwrite_hook`.
        A ``mode="overwrite"`` republish drops every index (plan §3.4,
        §2 probe), so every republish must rebuild the FTS index; the
        rebuild is fast on a small corpus.  Runs inside the vector
        adapter's canonical write guard.

        Raises:
            LexicalIndexError: If the table lacks the ``content`` column
                — a table the current vector module cannot produce;
                failing loudly here beats silent lexical darkness.
        """
        with self._lock:
            self._ensure_fts_index(table)

    def _open_table(self) -> Any:
        """Open the latest table version, or raise a typed error.

        The lexical adapter never creates the shared table (the vector
        adapter owns its lifecycle, plan §1.1); a missing table is a
        typed error, while a missing FTS *index* is auto-created on
        demand (decision, tested — see module docstring).
        """
        if self._closed or self._db is None:
            raise LexicalIndexError("Lance lexical index is closed")
        if self._table_name not in self._db.table_names():
            raise LexicalIndexError(
                f"Lance table {self._table_name!r} does not exist. Build the "
                "Lance vector index first — both retrieval legs share one "
                "table (plan 2026-12-19 §1.1)."
            )
        table = self._db.open_table(self._table_name)
        if _CONTENT_COLUMN not in table.schema.names:
            raise LexicalIndexError(
                f"Lance table {self._table_name!r} has no {_CONTENT_COLUMN!r} "
                "column; republish it with the current LanceDBIndex (the "
                "lexical leg needs the canonical text copy)."
            )
        return table

    def _ensure_fts_index(self, table: Any) -> None:
        """Create the §3.2 FTS index on ``content`` if it is missing.

        Idempotent: an existing FTS index on the column is detected via
        the index listing and kept; ``exist_ok=True`` covers the
        check-then-create race.  Index loss is rebuilt from the current
        table data — SQLite stays canonical, so a lost index is a
        rebuild, never a data loss (plan §3.4).
        """
        if _CONTENT_COLUMN not in table.schema.names:
            raise LexicalIndexError(
                f"Lance table has no {_CONTENT_COLUMN!r} column; the FTS "
                "index cannot be created (republish the vector index)."
            )
        for config in table.list_indices():
            if config.index_type == _FTS_INDEX_TYPE and list(config.columns) == [
                _CONTENT_COLUMN
            ]:
                return
        # Config per plan §3.2 (reviewer-corrected 2026-12-19): closest
        # native equivalent of FTS5's unicode61 defaults — no stemming, no
        # stop-word removal, case-insensitive tokens, and ASCII folding ON
        # because unicode61 folds diacritics by default
        # (remove_diacritics=1).  Measured on the fixture corpus: folding
        # ON = 0.9583 mean top-k Jaccard@5 vs FTS5, folding OFF = 0.8750.
        table.create_fts_index(
            _CONTENT_COLUMN,
            base_tokenizer="simple",
            stem=False,
            remove_stop_words=False,
            ascii_folding=True,
            lower_case=True,
            exist_ok=True,
        )

    # -- Concrete helpers ---------------------------------------------------

    async def indexed(self) -> int:
        """Return the number of rows in the shared Lance table.

        Every table row carries a ``content`` copy, so the row count is
        the number of lexical-visible memories.  Runs via
        :func:`asyncio.to_thread`.

        Raises:
            LexicalIndexError: If the shared table does not exist.
        """
        return await asyncio.to_thread(self._indexed)

    def _indexed(self) -> int:
        """Sync COUNT implementation (called via ``to_thread``)."""
        with self._lock:
            return int(self._open_table().count_rows())
