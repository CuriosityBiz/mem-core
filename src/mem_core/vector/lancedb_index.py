"""Optional local LanceDB vector index — the vector store of record.

Single-copy embeddings (plan 2026-12-19 §10, segment L5b): stored
vectors live ONLY in this Lance table.  The canonical SQLite ``memories``
table keeps no embedding BLOB (migration 005 dropped it); it stays
canonical for verbatim ``content`` and scope metadata, and a complete
canonical snapshot is published atomically whenever derived state is
stale — but the vectors in a republish are copied from the existing
Lance table, never from SQLite.  A canonical memory whose vector is
missing from the table (crash between append and ``index_memory``, or a
lost table) is NOT vector-visible: reconciliation skips it and logs the
count, and an explicit ``mem-core re-embed`` regenerates the vectors
from content (§10.2 — regenerated, never copied).

The table also carries the lexical leg's ``content`` column (plan §1.1:
one table holds both legs).  The default implementation uses exact L2
search (``ann="none"``) and makes no ANN or performance claim: Lance
flat ≡ sqlite-vec (derived from this table) is a bit-identity gate (plan
§3.3).  An ANN index (``ann="ivf_pq"``) is a quality-gated opt-in; with
one present, equivalence is reported as measured recall vs flat, never
as bit-identity.  LanceDB's squared L2 distance is converted to the
existing sqlite-vec score, ``1 - sqrt(distance)``, in both modes.

Fragment upkeep (L5b): every ``merge_insert`` fast-path write becomes
its own Lance fragment; past a small threshold (``compact_fragments``,
default 100 — the engine's own "100 small fragments" warning point)
``table.optimize()`` compacts them.  ``optimize()`` preserves the native
FTS and ANN indices (probe, 0.42.1) and concurrent readers are safe:
readers re-open per search (read consistency interval 0) and a probe of
continuous reads during ``optimize()`` showed zero errors; within this
adapter the existing guard serializes compaction against searches.
``to_lance()``/pylance is deliberately NOT used — fragment counts come
from ``table.stats()``.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import math
import re
import sqlite3
import struct
import threading
from collections.abc import Callable, Generator
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mem_core.ports import VectorIndex
from mem_core.storage.relational_store import normalize_embedding
from mem_core.types import Hit, Scope
from mem_core.vector.errors import (
    VectorBackendUnavailableError,
    VectorIndexError,
)

if TYPE_CHECKING:
    import pyarrow as pa  # type: ignore

_LOG = logging.getLogger(__name__)

_SOURCE_KEY = b"mem-core.canonical_source"
_FINGERPRINT_KEY = b"mem-core.vector_fingerprint"
_DIM_KEY = b"mem-core.embedding_dim"

# Fragment-compaction threshold (plan 2026-12-19 §10 / L4 reviewer finding,
# settings.yaml): after a merge_insert fast-path write, compact when the
# table holds MORE than this many fragments.  100 matches the engine's own
# "100 small fragments" warning point; the reviewer probe measured 121
# fragments → 71.5 ms flat search at 2k rows vs 2.6 ms after optimize(),
# and optimize() itself costs ~8-30 ms at personal scale — so firing at
# 100 keeps compaction rare (once per ~100 single-row writes) and cheap.
# Tunable via ``vector_index.lancedb_compact_fragments``.
DEFAULT_COMPACT_FRAGMENTS = 100


class LanceDBIndex(VectorIndex):
    """Exact local vector search — the vector store of record (single-copy).

    Under single-copy embeddings (plan 2026-12-19 §10, L5b) this table is
    the ONLY copy of the stored vectors: SQLite keeps no embedding BLOBs,
    and the default sqlite_vec engine derives its vec0 mirror from here.

    Args:
        db_path: Existing canonical SQLite database; must be file-backed.
        dim: Embedding dimension used by the active provider.
        lancedb_path: Local index directory, defaulting to ``db_path + '.lancedb'``.
        table_name: Derived table name, bound to this canonical database.
        ann: Vector index build mode — ``"none"`` (default) keeps exact
            flat search with no vector index; ``"ivf_pq"`` builds a LanceDB
            IVF_PQ index on the vector column (plan 2026-12-19 §3.3).  Any
            ANN setting is quality-gated: equivalence is measured recall,
            not bit-identity.
        nprobes: IVF probe count passed to queries only when an ANN index
            exists; ``None`` uses the engine default.  Ignored for ``"none"``.
        synchronize: Recover the complete index at startup. Only re-embed
            maintenance should disable this during a dimension transition.
        compact_fragments: Fragment-compaction threshold for the merge_insert
            fast path (L5b): after a fast-path write, ``table.optimize()``
            runs when the table holds MORE than this many fragments.  Default
            100 — the engine's own warning point; see
            :data:`DEFAULT_COMPACT_FRAGMENTS`.  Wired from
            ``vector_index.lancedb_compact_fragments`` by the factory.

    Every public async operation runs synchronous engine work in a thread.
    A per-instance lock and SQLite ``BEGIN IMMEDIATE`` serialize index
    mutations against canonical writers across processes. Reads hold the
    same guard through reconciliation and the Lance query. Lance table
    versions are checked on every operation, including across processes.

    Index upkeep with ``ann="ivf_pq"``: every overwrite republish (``_replace``,
    including ``recreate_for_dim``) recreates the index, because a LanceDB
    ``mode="overwrite"`` table drops all indices.  ``merge_insert`` keeps the
    index and covers new rows with a flat fallback scan, so no republish is
    needed per write; a lost index is detected at open/sync by index listing
    and rebuilt over the table data.  Under single-copy embeddings (plan §10)
    the table IS the vector store: a lost table loses the vectors, and an
    explicit ``mem-core re-embed`` regenerates them from content (§10.2).

    The same overwrite-drops-indices fact applies to any FTS index on the
    table: register a recreate step with :meth:`add_overwrite_hook` (the
    Lance lexical adapter does exactly this, plan 2026-12-19 §3.4).  The
    ``content`` column written on every feed path is the text the FTS
    index covers; ``merge_insert`` deltas are visible to FTS without a
    rebuild (probe, §2).  ``optimize()`` (fragment compaction) preserves
    both index kinds (probe, L5b).
    """

    def __init__(
        self,
        db_path: str | Path,
        *,
        dim: int = 384,
        lancedb_path: str | Path | None = None,
        table_name: str = "memories",
        vec0_db_path: str | Path | None = None,
        ann: str = "none",
        nprobes: int | None = None,
        synchronize: bool = True,
        compact_fragments: int = DEFAULT_COMPACT_FRAGMENTS,
    ) -> None:
        if dim < 1:
            raise ValueError("Embedding dimension must be positive")
        if ann not in ("none", "ivf_pq"):
            raise ValueError("Vector index ANN mode must be 'none' or 'ivf_pq'")
        if nprobes is not None and nprobes < 1:
            raise ValueError("ANN nprobes must be a positive integer")
        if compact_fragments < 1:
            raise ValueError("Fragment-compaction threshold must be a positive integer")
        if str(db_path) in ("", ":memory:"):
            raise VectorIndexError("LanceDB requires a file-backed canonical SQLite DB")
        source = Path(db_path).expanduser().resolve()
        if not source.is_file():
            raise VectorIndexError("Create the canonical SQLite memory store first")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table_name):
            raise ValueError("LanceDB table name must be a simple identifier")
        index_path = str(lancedb_path) if lancedb_path else f"{source}.lancedb"
        if "://" in index_path:
            raise VectorIndexError("LanceDB index paths must be local directories")
        ann_config_cls: Any = None
        try:
            import lancedb  # type: ignore
            import pyarrow as pa

            if ann != "none":
                from lancedb.index import IvfPq

                ann_config_cls = IvfPq
        except ImportError as exc:
            raise VectorBackendUnavailableError(
                "LanceDB was selected but its optional dependencies are unavailable. "
                "Install mem-core[lancedb] (or uv sync --extra lancedb)."
            ) from exc

        self._dim = dim
        self._table_name = table_name
        self._index_path = index_path
        self._ann = ann
        self._nprobes = nprobes
        self._compact_fragments = compact_fragments
        self._ann_config_cls = ann_config_cls
        self._source_id = (
            hashlib.sha256(str(source).encode("utf-8")).hexdigest().encode()
        )
        self._pa = pa
        self._lock = threading.RLock()
        self._closed = False
        self._db: Any = lancedb.connect(
            str(Path(index_path).expanduser().resolve()),
            read_consistency_interval=timedelta(0),
        )
        self._table: Any = None
        # The vec0 publish source for the store-switch rule (plan
        # 2026-12-21 §3.3/§3.4): rows the Lance table does not carry yet
        # are published from vec0 on switch — a config switch never
        # deletes a vector.  None for standalone Lance deployments (no
        # vec0 side exists).
        self._vec0_db_path: str | Path | None = vec0_db_path
        self._overwrite_hooks: list[Callable[[Any], None]] = []
        self._last_fingerprint: bytes = b""
        self._last_data_version: int = 0
        self._in_guard: bool = False  # track recursive guard entry
        self._conn = sqlite3.connect(str(source), check_same_thread=False)
        self._conn.execute("PRAGMA busy_timeout = 5000")
        self._conn.execute("PRAGMA journal_mode = WAL")
        try:
            with self._guard():
                self._open_existing()
                if synchronize:
                    self._synchronize()
                elif self._table is None:
                    self._replace([], fingerprint=b"")
        except Exception:
            self.close()
            raise

    @property
    def index_path(self) -> str:
        """Local directory of the shared LanceDB index (configured or derived).

        Exposed so the Lance lexical adapter can open the SAME index
        directory the vector leg writes (plan 2026-12-19 §1.1: one table
        holds both legs); wiring passes it to
        :class:`~mem_core.lexical.lancedb_lexical.LanceLexicalIndex`.
        """
        return self._index_path

    @property
    def table_name(self) -> str:
        """Name of the shared LanceDB table bound to this canonical database."""
        return self._table_name

    def add_overwrite_hook(self, hook: Callable[[Any], None]) -> None:
        """Register a callback run after every overwrite republish.

        A LanceDB ``mode="overwrite"`` table drops every index (plan
        2026-12-19 §3.4, §2 probe), so maintenance backends that need an
        index on this table — e.g. the Lance FTS lexical adapter —
        register their recreate step here.  The hook receives the freshly
        published table and runs inside the canonical write guard, after
        the ANN index rebuild.  A hook that raises fails the republish;
        hooks must only be registered on tables this module produced.
        """
        with self._lock:
            self._overwrite_hooks.append(hook)

    def close(self) -> None:
        """Release the canonical SQLite connection and derived-engine handles."""
        with self._lock:
            if not self._closed:
                self._table = None
                try:
                    self._db.close()
                finally:
                    self._db = None
                    self._conn.close()
                    self._closed = True

    @contextlib.contextmanager
    def _guard(self) -> Generator[None]:
        """Serialize against canonical writes and keep failures transactional."""
        with self._lock:
            if self._closed:
                raise VectorIndexError("LanceDB index is closed")
            self._in_guard = True
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                yield
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            finally:
                self._in_guard = False

    def _open_existing(self) -> None:
        """Open the latest table version and refuse cross-database reuse."""
        # Probe table existence structurally instead of string-matching
        # lancedb's error message, which can change upstream.
        if not self._db.table_exists([self._table_name]):
            self._table = None
            return
        self._table = self._db.open_table(self._table_name)
        metadata = self._table.schema.metadata or {}
        if metadata.get(_SOURCE_KEY) != self._source_id:
            raise VectorIndexError(
                "This LanceDB table is not owned by the selected canonical database. "
                "Choose a separate lancedb_path or lancedb_table."
            )

    def _schema(self, fingerprint: bytes) -> pa.Schema:
        """Build the fixed-width vector schema with canonical provenance.

        Carries the embedding dimension as table metadata
        (``mem-core.embedding_dim``, plan §10.1) beside the source and
        fingerprint keys — under single-copy embeddings the table IS the
        vector store, so its schema is the authoritative dim record.
        """
        return self._pa.schema(
            [
                self._pa.field("memory_id", self._pa.string(), nullable=False),
                self._pa.field("project", self._pa.string(), nullable=False),
                self._pa.field("topic_id", self._pa.string(), nullable=False),
                # Canonical text copy — the lexical leg's FTS column
                # (plan 2026-12-19 §1.1); SQLite remains canonical.
                self._pa.field("content", self._pa.string(), nullable=False),
                self._pa.field(
                    "vector",
                    self._pa.list_(self._pa.float32(), self._dim),
                    # Nullable under single-copy embeddings (plan §10): a
                    # canonical row whose vector is missing from the table
                    # (crash gap between append and index_memory, a lost
                    # table, a pre-L5b migration) is republished
                    # content-only — the lexical leg keeps a complete
                    # derived text copy, and Lance skips NULL vectors in
                    # both flat and ANN search (probe), so the row stays
                    # vector-invisible until 'mem-core re-embed'
                    # regenerates it (§10.2).
                    nullable=True,
                ),
            ],
            metadata={
                _SOURCE_KEY: self._source_id,
                _FINGERPRINT_KEY: fingerprint,
                _DIM_KEY: str(self._dim).encode("ascii"),
            },
        )

    def _snapshot(self) -> tuple[list[dict[str, Any]], bytes, int, bool]:
        """Read the canonical snapshot under the write guard, vectors preserved.

        Single-copy embeddings (plan §10): the canonical SQLite side carries
        NO vectors — this reads ``(memory_id, project, topic_id, content)``
        from ``memories`` and joins the vectors from the EXISTING Lance
        table (the vector store of record).  When a ``vec0_db_path``
        publish source is set, the rows the table does not carry yet are
        UNION-filled from the vec0 store (plan 2026-12-21 §3.3/§3.4): a
        config switch never deletes a vector — rows not yet known to the
        target store are published from the source on switch (the first
        startup after a ``sqlite`` → ``lance`` switch, an ingest taken
        while the database ran on the vec0 store, and lost-table
        recovery all carry the stored vectors — never NULLs), Lance rows
        are never overwritten, and a width mismatch on rows that must be
        published refuses with the re-embed contract.  Every
        canonical row is republished so the lexical leg keeps a COMPLETE
        derived text copy (plan §10.1).  A row whose vector is missing
        from BOTH sources (crash gap between append and ``index_memory``,
        a pre-L5b migration) is republished content-only — its vector is
        NULL — and counted; Lance skips NULL vectors in search, so the
        row is not vector-visible until ``mem-core re-embed`` regenerates
        it (§10.2).

        Returns:
            ``(rows, fingerprint, missing_count, union_added)`` where
            *rows* are the republish-ready records (canonical text +
            existing vector, or ``None``), *fingerprint* covers dim +
            the snapshot rows' identity/scope/text, and *union_added*
            records whether the vec0 union fill added a vector the table
            did not already carry (the caller must republish even when
            the fingerprint and row count are unchanged).
        """
        digest = hashlib.sha256()
        digest.update(str(self._dim).encode())
        # Whether the union fill below added a vector the table did not
        # already carry (the caller republishes on it — the fingerprint
        # does not cover vectors).
        union_added = False
        # Vectors come from the table itself (refreshed handle), keyed by
        # memory_id — never from SQLite.
        existing: dict[str, list[float]] = {}
        if self._table is not None and self._table.count_rows() > 0:
            for row in self._table.to_arrow().to_pylist():
                vector = row["vector"]
                if vector is not None:  # content-only rows carry NULL
                    existing[str(row["memory_id"])] = list(vector)
        if self._vec0_db_path is not None:
            # UNION fill (plan 2026-12-21 §3.4: a config switch never
            # deletes vectors): rows the table does not carry yet are
            # published from the vec0 store — the source of record under
            # a previous store='sqlite' cell.  Lance rows are NEVER
            # overwritten (setdefault): the table's own vectors stay
            # authoritative.  Read vec0 ALWAYS, not only when the table
            # is empty: an A→E→A switch with an ingest in the E phase
            # leaves the new vector in vec0 while the table still
            # carries the older rows — an empty-table-only guard lost it
            # from BOTH stores.  In a settled lance-store database vec0
            # mirrors the table, so the union adds nothing beyond the
            # lost-table case.  Lazy import: this module stays the
            # Lance-only side (the reader lives behind the sqlite-vec
            # adapter).
            from mem_core.vector.sqlite_vec_index import iter_vec0_vectors

            vec0_dim, vec0_rows = iter_vec0_vectors(self._vec0_db_path)
            if vec0_rows:
                # Mixed-width refusal — unchanged contract — but ONLY
                # when vec0 vectors actually must be published: a stale
                # vec0 whose ids the table already carries publishes
                # nothing and must not block the self-healing re-derive.
                if any(mid not in existing for (mid, *_rest) in vec0_rows):
                    if vec0_dim != self._dim:
                        raise VectorIndexError(
                            "vec0 store carries "
                            f"{vec0_dim}-dim vectors but the selected provider "
                            f"is {self._dim}-dim; the sqlite->lance store "
                            "switch cannot publish mismatched widths — "
                            "complete mem-core re-embed first "
                            "(plan 2026-12-21 §3.4)."
                        )
                for mid, _proj, _topic, vector in vec0_rows:
                    if mid not in existing:
                        existing[mid] = vector
                        union_added = True
        result: list[dict[str, Any]] = []
        missing = 0
        rows = self._conn.execute(
            "SELECT memory_id, content, project, topic_id "
            "FROM memories ORDER BY memory_id"
        )
        for memory_id, content, project, topic_id in rows:
            vector = existing.get(memory_id)
            if vector is None:
                # No vector anywhere: content-only row (NULL vector).  The
                # lexical leg still gets the complete text copy, but the
                # row is not vector-visible until 'mem-core re-embed'
                # regenerates it (plan §10.2).
                missing += 1
            elif not all(math.isfinite(value) for value in vector):
                # Dim/finiteness of table vectors is guaranteed by the
                # _synchronize_inner width guard; only the finiteness of
                # the stored values is worth re-checking on a republish.
                raise VectorIndexError("Stored embeddings contain non-finite values")
            scope = json.dumps(
                [memory_id, project, topic_id],
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
            digest.update(len(scope).to_bytes(8, "big"))
            digest.update(scope)
            # The text copy is derived state too: a content-only edit must
            # change the fingerprint so the slow path republishes it.
            content_bytes = content.encode("utf-8")
            digest.update(len(content_bytes).to_bytes(8, "big"))
            digest.update(content_bytes)
            result.append(
                {
                    "memory_id": memory_id,
                    "project": project,
                    "topic_id": topic_id,
                    "content": content,
                    "vector": vector,  # None = content-only (not vector-visible)
                }
            )
        return result, digest.hexdigest().encode(), missing, union_added

    def _replace(self, rows: list[dict[str, Any]], *, fingerprint: bytes) -> None:
        """Atomically publish a complete derived snapshot, including empty state."""
        schema = self._schema(fingerprint)
        data = self._pa.Table.from_pylist(rows, schema=schema)
        self._table = self._db.create_table(
            self._table_name,
            data=data,
            schema=schema,
            mode="overwrite",
            # Content-only rows carry a NULL vector (plan §10, single-copy);
            # Lance rejects them at create_table unless told to keep them
            # null.  Search skips NULL vectors natively (probe).
            on_bad_vectors="null",
        )
        # A LanceDB overwrite drops every index, so every republish must
        # recreate the configured ANN index (plan 2026-12-19 §3.4) and hand
        # the fresh table to registered maintenance backends (e.g. the
        # Lance FTS lexical adapter) so they can rebuild what the overwrite
        # removed.
        self._create_ann_index()
        for hook in list(self._overwrite_hooks):
            hook(self._table)

    def _create_ann_index(self) -> None:
        """Build the configured ANN index on the current table.

        No-op when ``ann == "none"`` — the flat default never creates an
        index.  IVF_PQ trains on the published rows; an empty table yields
        an empty but present index, which later writes extend.
        """
        if self._ann == "none":
            return
        self._table.create_index(
            "vector", config=self._ann_config_cls(distance_type="l2")
        )

    def _ensure_ann_index(self) -> None:
        """Rebuild a lost ANN index from the current canonical-derived table.

        Index loss does not change the stored fingerprint, so the staleness
        probe cannot see it; check the index listing directly.  The table
        data is the canonical SQLite snapshot, so rebuilding the index over
        it restores derived state without a republish.  If the data itself
        is stale or the table is gone, the existing fingerprint / table-
        existence recovery republishes from SQLite and ``_replace``
        recreates the index — a lost index is rebuilt, never a data loss.
        """
        if self._ann == "none" or self._table is None:
            return
        if any(
            list(config.columns) == ["vector"] for config in self._table.list_indices()
        ):
            return
        self._create_ann_index()

    def _update_fingerprint_meta(self) -> None:
        """Read the current stored fingerprint and propagate it to caches.

        This method does NOT update the table metadata (LanceDB does not
        support in-place schema-metadata updates on existing tables).
        It refreshes the in-memory cache so the next fast-path sync
        short-circuits.  The table's stored fingerprint is updated
        at the caller sites (_replace / _index_memory).
        """
        if self._table is None:
            return
        current_meta = self._table.schema.metadata or {}
        new_fp = current_meta.get(_FINGERPRINT_KEY, b"")
        self._last_fingerprint = new_fp
        self._last_data_version = int(
            self._conn.execute("PRAGMA data_version").fetchone()[0]
        )

    def _synchronize(self) -> None:
        """Recover missing, stale, or interrupted index writes from SQLite.

        Fast path: reads ``PRAGMA data_version`` and ``COUNT(*)`` on the
        canonical connection (no write tx needed).  If neither SQLite nor
        the derived table has changed since the last successful sync the
        stored fingerprint already matches, we return immediately — no
        snapshot, no write tx held.

        Slow path: a full fingerprint + row-count comparison inside
        ``BEGIN IMMEDIATE``; a full ``_replace`` if stale.
        """
        self._open_existing()

        # --- cheap staleness probe (no write tx) ---
        try:
            current_data_version = int(
                self._conn.execute("PRAGMA data_version").fetchone()[0]
            )
        except Exception:
            current_data_version = 0

        if current_data_version == self._last_data_version and self._table is not None:
            table_meta = self._table.schema.metadata or {}
            stored_fp = table_meta.get(_FINGERPRINT_KEY, b"")
            if stored_fp == self._last_fingerprint:
                # The index can be lost without changing data or fingerprint;
                # verify it is still present before short-circuiting.
                self._ensure_ann_index()
                return  # Fast path: nothing changed.

        # --- slow path: full snapshot + reconcile ---
        # If we're not already inside a guard, acquire one now.
        # When called from within an RLock-guard the re-entrant lock
        # is held but SQLite already has a transaction open, so we
        # must NOT issue another BEGIN IMMEDIATE.
        if not self._in_guard:
            with self._guard():
                self._synchronize_inner(current_data_version)
        else:
            self._synchronize_inner(current_data_version)

    def _synchronize_inner(self, current_data_version: int) -> None:
        """Slow-path reconcile executed under an active BEGIN IMMEDIATE."""
        self._open_existing()
        if self._table is not None and self._table.count_rows() > 0:
            # Single-copy dim guard (plan §10): the table schema IS the
            # stored-dim record now that SQLite holds no blobs.  A width
            # mismatch on a NON-EMPTY table means the store's vectors
            # belong to a different provider — the same typed refusal
            # the old blob-dim check gave.  An EMPTY table carries no
            # stored vectors, so a dim switch reconciles instead (the
            # republish republishes at the new width).
            width = self._table.schema.field("vector").type.list_size
            if width != self._dim:
                raise VectorIndexError(
                    "Stored embedding dimensions differ from the selected provider. "
                    "Select the original provider or complete mem-core re-embed first."
                )
        rows, fingerprint, missing, union_added = self._snapshot()
        self._last_data_version = current_data_version
        metadata = self._table.schema.metadata if self._table is not None else {}
        if (
            self._table is None
            or (metadata or {}).get(_FINGERPRINT_KEY) != fingerprint
            or self._table.count_rows() != len(rows)
            # The fingerprint covers identity/scope/text — NOT vectors.
            # A union fill that gives a previously NULL (or absent) id
            # its real vector changes no fingerprint and no row count,
            # yet the table MUST be republished: without this clause the
            # computed vector is dropped — Lance keeps the NULL row and
            # the vec0 re-derive then drops the id from BOTH stores
            # (round-3 reviewer yellow, plan 2026-12-21 §3.4: a config
            # switch never deletes a vector).
            or union_added
        ):
            self._replace(rows, fingerprint=fingerprint)
        self._last_fingerprint = fingerprint
        if missing:
            # Count only — never memory content in logs.  The rows keep
            # their canonical content; an explicit re-embed regenerates
            # their vectors (plan §10.2).
            _LOG.warning(
                "%d canonical memories have no vector in the Lance table; "
                "they are not vector-visible until 'mem-core re-embed' "
                "regenerates them (single-copy embeddings, plan §10.2)",
                missing,
            )
        # Covers the no-republish case (content unchanged but index lost).
        self._ensure_ann_index()

    async def search(
        self,
        query_embedding: list[float],
        *,
        k: int = 10,
        scope: Scope | None = None,
    ) -> list[Hit]:
        """Search the complete index, applying scope before the result limit."""
        return await asyncio.to_thread(self._search, query_embedding, k, scope)

    def _search(
        self, query_embedding: list[float], k: int, scope: Scope | None
    ) -> list[Hit]:
        """Perform L2 search against a guarded, current snapshot.

        Flat (``ann="none"``) is exhaustive and exact; with an ANN index the
        query uses the index (optionally bounded by ``nprobes``), so result
        quality is a measured-recall property, not a bit-identity one.
        """
        if len(query_embedding) != self._dim:
            raise ValueError(f"Expected {self._dim} query dimensions")
        if not all(math.isfinite(value) for value in query_embedding):
            raise ValueError("Query vector must contain only finite values")
        if k < 1:
            return []
        normalized = normalize_embedding(query_embedding)
        query = list(
            struct.unpack(f"<{self._dim}f", struct.pack(f"<{self._dim}f", *normalized))
        )
        with self._guard():
            self._synchronize()
            if self._table.count_rows() == 0:
                return []
            search = self._table.search(
                query, vector_column_name="vector"
            ).distance_type("l2")
            if self._ann == "none":
                # Flat default: exhaustive scan, bit-identity parity gate.
                search = search.bypass_vector_index()
            elif self._nprobes is not None:
                # ANN index present: probes bound the IVF search; recall is
                # measured against flat, not asserted bit-identical.
                search = search.nprobes(self._nprobes)
            filters: list[str] = []
            if scope is not None:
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
            return [
                Hit(
                    memory_id=str(row["memory_id"]),
                    score=1.0 - math.sqrt(max(0.0, float(row["_distance"]))),
                    rank=rank,
                )
                for rank, row in enumerate(rows, 1)
            ]

    async def index_memory(
        self,
        memory_id: str,
        embedding: list[float],
        *,
        project: str | None = None,
        topic_id: str | None = None,
    ) -> None:
        """Idempotently index an already-committed canonical memory.

        Scope arguments match the sqlite-vec adapter, but canonical scope and
        vectors are authoritative.  The canonical ``content`` text is fed
        here as well, so merge_insert rows are lexical-visible immediately
        — FTS sees deltas without an index rebuild (plan 2026-12-19 §2).
        """
        await asyncio.to_thread(self._index_memory, memory_id, embedding)

    def _index_memory(self, memory_id: str, embedding: list[float]) -> None:
        """Upsert one canonical row; later reconciliation seals the snapshot.

        Single-copy embeddings (plan §10): the caller's vector IS the stored
        vector — the old path re-read the canonical BLOB to validate dim and
        finiteness, which no longer exists.  The vector is validated, L2-
        normalized (the stored vectors are unit-length, matching the old
        blob convention), and written straight through; the canonical
        ``content``/scope come from ``memories``.  After the merge_insert the
        stored fingerprint is stale; the cache is refreshed so the next
        fast-path sync short-circuits (same contract as before — a stale
        stored fingerprint is healed by the next slow-path republish).

        Fragment policy (L5b): each merge_insert becomes its own Lance
        fragment; :meth:`_maybe_compact` runs ``table.optimize()`` past the
        configured threshold.  Readers are safe during compaction (module
        docstring; probe).
        """
        if len(embedding) != self._dim:
            raise ValueError(f"Expected {self._dim} embedding dimensions")
        if not all(math.isfinite(value) for value in embedding):
            raise ValueError("Embedding vector must contain only finite values")
        with self._guard():
            self._open_existing()
            row = self._conn.execute(
                "SELECT content, project, topic_id FROM memories WHERE memory_id = ?",
                (memory_id,),
            ).fetchone()
            if row is None:
                raise VectorIndexError("Append the canonical memory before indexing it")
            if self._table is None:
                self._replace([], fingerprint=b"")
            # Normalize, then round-trip through float32 so the stored vector
            # is exactly the float32 value the search path computes against.
            normalized = normalize_embedding(embedding)
            vector = list(
                struct.unpack(
                    f"<{self._dim}f", struct.pack(f"<{self._dim}f", *normalized)
                )
            )
            data = self._pa.Table.from_pylist(
                [
                    {
                        "memory_id": memory_id,
                        "project": row[1],
                        "topic_id": row[2],
                        "content": row[0],
                        "vector": vector,
                    }
                ],
                schema=self._table.schema,
            )
            (
                self._table.merge_insert("memory_id")
                .when_matched_update_all()
                .when_not_matched_insert_all()
                .execute(data)
            )
            # Fragment-compaction policy (L5b): merge_insert writes are
            # fragments; compact past the threshold.
            self._maybe_compact()
            # Refresh the fingerprint metadata so subsequent fast-path
            # syncs short-circuit.  If lancedb refuses to update the
            # table schema metadata the next full sync will detect the
            # mismatch and rebuild — a safe fallback.
            self._update_fingerprint_meta()

    def _maybe_compact(self) -> None:
        """Compact the table when fast-path writes accumulated fragments.

        L5b fragment policy (plan §10 / L4 reviewer finding): per-memory
        ``merge_insert`` writes each become their own Lance fragment; past
        ``compact_fragments`` fragments the flat scan degrades measurably
        (reviewer probe: 121 fragments → 71.5 ms at 2k rows vs 2.6 ms after
        optimize).  ``table.optimize()`` merges the small files and preserves
        the native FTS and ANN indices (probe, 0.42.1 — tested).  The slow
        path's overwrite republish is already compact, so no hook runs there.

        Concurrent readers are safe without extra serialization: readers
        re-open the table per search with read consistency interval 0, and
        a probe of continuous reads during ``optimize()`` showed zero errors;
        within this adapter the guard already serializes compaction against
        searches.  Fragment counts come from ``table.stats()`` — pylance /
        ``to_lance()`` is deliberately not used.
        """
        if self._table is None:
            return
        try:
            stats = self._table.stats()
            fragments = int(stats.get("fragment_stats", {}).get("num_fragments", 0))
        except Exception:
            _LOG.debug("fragment stats unavailable; skipping compaction check")
            return
        if fragments > self._compact_fragments:
            self._table.optimize()

    # -- Concrete: re-embed support (single-copy, plan §10.4) --------------

    async def stored_dim(self) -> int | None:
        """Return the vector width the stored table currently carries.

        The re-embed flow needs the OLD dimension to decide whether the
        transition is a dimension change; under single-copy embeddings the
        table schema is the authoritative record (SQLite holds no blobs).
        ``None`` when no table exists yet.
        """
        return await asyncio.to_thread(self._stored_dim)

    def _stored_dim(self) -> int | None:
        """Sync stored_dim implementation."""
        with self._guard():
            self._open_existing()
            if self._table is None:
                return None
            return int(self._table.schema.field("vector").type.list_size)

    async def vector_ids(self) -> set[str]:
        """Return the memory ids that currently carry a vector in the table.

        The re-embed heal pass (plan §10.4) re-embeds rows whose model id
        already advanced but whose vector is missing from the table (a crash
        between the two writes).
        """
        return await asyncio.to_thread(self._vector_ids)

    def _vector_ids(self) -> set[str]:
        """Sync vector_ids implementation.

        Content-only rows (NULL vector — plan §10) are NOT returned: the
        re-embed heal pass must see them as missing so it regenerates
        their vectors.
        """
        with self._guard():
            self._open_existing()
            if self._table is None or self._table.count_rows() == 0:
                return set()
            return {
                str(row["memory_id"])
                for row in self._table.to_arrow().to_pylist()
                if row["vector"] is not None
            }

    async def indexed(self) -> int:
        """Return the vector-visible memory count, off the event loop.

        Single-copy embeddings (plan §10): content-only rows (NULL
        vector — not vector-visible until ``mem-core re-embed``
        regenerates it) are NOT counted.  This matches the sqlite-vec
        backend, whose vec0 mirror holds only vector-bearing rows.
        Use :meth:`vector_ids` for the ids themselves.
        """
        return await asyncio.to_thread(self._indexed)

    def _indexed(self) -> int:
        """Count vector-visible rows after reconciliation under the guard.

        Content-only rows (NULL vector — plan §10) are not vector-visible
        and are not counted, keeping this consistent with the sqlite-vec
        backend's vec0 mirror (which derives from Lance and skips
        vectorless rows).

        Implementation: a filtered ``count_rows`` (lancedb 0.42.1 —
        ``Table.count_rows(filter: Optional[str])``, "a SQL where clause
        to filter the rows to count", site-packages ``lancedb/table.py``)
        instead of a full ``to_arrow()`` scan: the filter runs inside the
        engine and only the count crosses back, while the semantics stay
        the same — the number of vector-bearing rows.
        """
        with self._guard():
            self._synchronize()
            if self._table is None:
                return 0
            return int(self._table.count_rows("vector IS NOT NULL"))

    async def recreate_for_dim(self, dim: int) -> None:
        """Start a recoverable re-embed transition to a new vector dimension."""
        if dim < 1:
            raise ValueError("Embedding dimension must be positive")
        await asyncio.to_thread(self._recreate_for_dim, dim)

    def _recreate_for_dim(self, dim: int) -> None:
        """Replace the derived vector store for a new dimension.

        Single-copy embeddings (plan §10.4): the Lance table IS the vector
        store — recreating it empties it, and the re-embed run regenerates
        every vector from canonical content (the heal pass re-embeds rows
        whose vectors are missing).  Canonical content and metadata are
        untouched.
        """
        with self._guard():
            self._open_existing()
            self._dim = dim
            self._replace([], fingerprint=b"")


def iter_lance_vectors(
    db_path: str | Path,
    *,
    lancedb_path: str | Path | None = None,
    table_name: str = "memories",
) -> tuple[int, list[tuple[str, str, str, list[float]]]]:
    """Read ``(dim, rows)`` from the shared Lance table one canonical db owns.

    The single-copy read path (plan 2026-12-19 §10.3): the default
    sqlite_vec engine derives its vec0 mirror from the Lance table —
    never from SQLite (which holds no embedding BLOBs since L5b).
    Opens the SAME table
    :class:`LanceDBIndex` owns, checks the canonical source key so a table
    from another database is refused, and reads
    ``memory_id, project, topic_id, vector`` once.

    Args:
        db_path: Canonical SQLite database path (source-key binding).
        lancedb_path: LanceDB directory; default derives ``db_path + '.lancedb'``.
        table_name: Shared table name; default ``"memories"``.

    Returns:
        ``(dim, rows)`` — the table's vector width and one tuple per row:
        ``(memory_id, project, topic_id, vector)`` with the vector as a
        ``list[float]`` (unit-length — the stored convention).  A missing
        table yields ``(0, [])``; callers that need vectors treat that as
        "no vectors stored yet".

    Raises:
        VectorBackendUnavailableError: The ``lancedb`` extra is missing.
        VectorIndexError: The table exists but is owned by a DIFFERENT
            canonical database (cross-db reuse guard).
    """
    try:
        import lancedb  # type: ignore
    except ImportError as exc:
        raise VectorBackendUnavailableError(
            "LanceDB was selected but its optional dependencies are unavailable. "
            "Install mem-core[lancedb] (or uv sync --extra lancedb)."
        ) from exc
    source = Path(db_path).expanduser().resolve()
    source_id = hashlib.sha256(str(source).encode("utf-8")).hexdigest().encode()
    index_path = str(lancedb_path) if lancedb_path else f"{source}.lancedb"
    db = lancedb.connect(
        str(Path(index_path).expanduser().resolve()),
        read_consistency_interval=timedelta(0),
    )
    try:
        if not db.table_exists([table_name]):
            return 0, []
        table = db.open_table(table_name)
        metadata = table.schema.metadata or {}
        if metadata.get(_SOURCE_KEY) != source_id:
            raise VectorIndexError(
                "This LanceDB table is not owned by the selected canonical database. "
                "Choose a separate lancedb_path or lancedb_table."
            )
        dim = int(table.schema.field("vector").type.list_size)
        rows = [
            (
                str(r["memory_id"]),
                str(r["project"]),
                str(r["topic_id"]),
                list(r["vector"]),
            )
            for r in table.to_arrow().to_pylist()
            # Content-only rows carry a NULL vector (plan §10) and cannot
            # seed a vector index — skip them.
            if r["vector"] is not None
        ]
        return dim, rows
    finally:
        db.close()
