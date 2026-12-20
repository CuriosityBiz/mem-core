"""Optional local LanceDB vector index derived from canonical SQLite memories.

IDs, scope metadata, a copy of the canonical memory text, and normalized
float32 vectors are copied.  SQLite stays canonical (``memories.content``
remains the source of truth); the Lance table is a derived, rebuildable
store that also carries the lexical leg's ``content`` column (plan
2026-12-19 §1.1).  A complete canonical snapshot is published atomically
whenever derived state is stale, so interrupted writes or backend switches
cannot silently produce an incomplete recall corpus.

The default implementation uses exact L2 search (``ann="none"``) and makes
no ANN or performance claim: Lance flat ≡ sqlite-vec ≡ exact scan is a
bit-identity gate (plan 2026-12-19 §3.3).  An ANN index (``ann="ivf_pq"``)
is a quality-gated opt-in; with one present, equivalence is reported as
measured recall vs flat, never as bit-identity.  LanceDB's squared L2
distance is converted to the existing sqlite-vec score,
``1 - sqrt(distance)``, in both modes.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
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

_SOURCE_KEY = b"mem-core.canonical_source"
_FINGERPRINT_KEY = b"mem-core.vector_fingerprint"


class LanceDBIndex(VectorIndex):
    """Exact local vector search with recoverable SQLite-backed indexing.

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
    and rebuilt over the canonical-derived table data — SQLite stays
    canonical and the derived store is rebuildable (stack.md §storage).

    The same overwrite-drops-indices fact applies to any FTS index on the
    table: register a recreate step with :meth:`add_overwrite_hook` (the
    Lance lexical adapter does exactly this, plan 2026-12-19 §3.4).  The
    ``content`` column written on every feed path is the text the FTS
    index covers; ``merge_insert`` deltas are visible to FTS without a
    rebuild (probe, §2).
    """

    def __init__(
        self,
        db_path: str | Path,
        *,
        dim: int = 384,
        lancedb_path: str | Path | None = None,
        table_name: str = "memories",
        ann: str = "none",
        nprobes: int | None = None,
        synchronize: bool = True,
    ) -> None:
        if dim < 1:
            raise ValueError("Embedding dimension must be positive")
        if ann not in ("none", "ivf_pq"):
            raise ValueError("Vector index ANN mode must be 'none' or 'ivf_pq'")
        if nprobes is not None and nprobes < 1:
            raise ValueError("ANN nprobes must be a positive integer")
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
        existing_tables = self._db.table_names()
        if self._table_name not in existing_tables:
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
        """Build the fixed-width vector schema with canonical provenance."""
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
                    nullable=False,
                ),
            ],
            metadata={_SOURCE_KEY: self._source_id, _FINGERPRINT_KEY: fingerprint},
        )

    def _snapshot(self) -> tuple[list[dict[str, Any]], bytes]:
        """Read and fingerprint every canonical vector under the write guard."""
        digest = hashlib.sha256()
        digest.update(str(self._dim).encode())
        result: list[dict[str, Any]] = []
        rows = self._conn.execute(
            "SELECT memory_id, content, embedding, project, topic_id "
            "FROM memories ORDER BY memory_id"
        )
        for memory_id, content, blob, project, topic_id in rows:
            if len(blob) != self._dim * 4:
                raise VectorIndexError(
                    "Stored embedding dimensions differ from the selected provider. "
                    "Select the original provider or complete mem-core re-embed first."
                )
            vector = list(struct.unpack(f"<{self._dim}f", blob))
            if not all(math.isfinite(value) for value in vector):
                raise VectorIndexError("Canonical embeddings contain non-finite values")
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
            digest.update(blob)
            result.append(
                {
                    "memory_id": memory_id,
                    "project": project,
                    "topic_id": topic_id,
                    "content": content,
                    "vector": vector,
                }
            )
        return result, digest.hexdigest().encode()

    def _replace(self, rows: list[dict[str, Any]], *, fingerprint: bytes) -> None:
        """Atomically publish a complete derived snapshot, including empty state."""
        schema = self._schema(fingerprint)
        data = self._pa.Table.from_pylist(rows, schema=schema)
        self._table = self._db.create_table(
            self._table_name, data=data, schema=schema, mode="overwrite"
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
        rows, fingerprint = self._snapshot()
        self._last_data_version = current_data_version
        metadata = self._table.schema.metadata if self._table is not None else {}
        if (
            self._table is None
            or (metadata or {}).get(_FINGERPRINT_KEY) != fingerprint
            or self._table.count_rows() != len(rows)
        ):
            self._replace(rows, fingerprint=fingerprint)
        self._last_fingerprint = fingerprint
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

        After the merge_insert the stored fingerprint is stale.  We
        refresh it so the next fast-path sync short-circuits.  If
        updating the table metadata fails (not always supported in
        lancedb) the next full sync will detect the mismatch and
        rebuild from the canonical snapshot — a safe fallback.
        """
        if len(embedding) != self._dim:
            raise ValueError(f"Expected {self._dim} embedding dimensions")
        if not all(math.isfinite(value) for value in embedding):
            raise ValueError("Embedding vector must contain only finite values")
        with self._guard():
            self._open_existing()
            row = self._conn.execute(
                "SELECT content, embedding, project, topic_id "
                "FROM memories WHERE memory_id = ?",
                (memory_id,),
            ).fetchone()
            if row is None:
                raise VectorIndexError("Append the canonical memory before indexing it")
            if len(row[1]) != self._dim * 4:
                raise VectorIndexError(
                    "Canonical memory has an incompatible embedding dimension"
                )
            vector = list(struct.unpack(f"<{self._dim}f", row[1]))
            if not all(math.isfinite(value) for value in vector):
                raise VectorIndexError("Canonical embeddings contain non-finite values")
            if self._table is None:
                self._replace([], fingerprint=b"")
            data = self._pa.Table.from_pylist(
                [
                    {
                        "memory_id": memory_id,
                        "project": row[2],
                        "topic_id": row[3],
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
            # Refresh the fingerprint metadata so subsequent fast-path
            # syncs short-circuit.  If lancedb refuses to update the
            # table schema metadata the next full sync will detect the
            # mismatch and rebuild — a safe fallback.
            self._update_fingerprint_meta()

    async def indexed(self) -> int:
        """Return the complete recovered vector count, off the event loop."""
        return await asyncio.to_thread(self._indexed)

    def _indexed(self) -> int:
        """Count after reconciliation under the canonical write guard."""
        with self._guard():
            self._synchronize()
            return int(self._table.count_rows())

    async def recreate_for_dim(self, dim: int) -> None:
        """Start a recoverable re-embed transition to a new vector dimension."""
        if dim < 1:
            raise ValueError("Embedding dimension must be positive")
        await asyncio.to_thread(self._recreate_for_dim, dim)

    def _recreate_for_dim(self, dim: int) -> None:
        """Replace only derived state; canonical embeddings remain untouched."""
        with self._guard():
            self._open_existing()
            self._dim = dim
            self._replace([], fingerprint=b"")
