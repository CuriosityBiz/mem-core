"""Construct the configured vector engine and recover it from canonical SQLite.

The factory is a synchronous startup operation. Async transports should run
it with ``asyncio.to_thread``.

Single-copy embeddings (plan 2026-12-19 §10, L5b): stored vectors live only
in the Lance table; SQLite keeps content + metadata.  BOTH engines therefore
require the ``lancedb`` extra — the ``lancedb`` engine searches the table
directly, and the ``sqlite_vec`` default engine DERIVES its vec0 mirror
from the same table (plan §10.3; default restored 2026-12-20, plan §11).
Selecting either without the extra raises the explicit
:class:`~mem_core.vector.errors.VectorBackendUnavailableError`
(missing-dependency pattern, ``test_lancedb_recovery.py``).

The retired ``exact_scan`` backend (plan §10.3 decision): the exact-scan
cosine scorer read ``memories.embedding`` BLOBs, which no longer exist; its
"exact scan over the same vectors" guarantee only held against SQLite
copies.  It is retired — the derived vec0 mirror takes the exact-scan role,
and Lance flat search remains the bit-identity reference.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from mem_core.config import VectorIndexConfig, get_settings
from mem_core.vector.sqlite_vec_index import SqliteVecIndex

if TYPE_CHECKING:
    from mem_core.vector.lancedb_index import LanceDBIndex


def build_vector_index(
    db_path: str | Path,
    *,
    dim: int,
    config: VectorIndexConfig | None = None,
    synchronize: bool = True,
) -> SqliteVecIndex | LanceDBIndex:
    """Build a complete index from the selected startup configuration.

    ``synchronize=False`` is reserved for the re-embed maintenance path,
    which deliberately replaces stored embedding dimensions. Normal callers
    reconcile before use, including on the ``sqlite_vec`` default (whose
    vec0 mirror is then derived from the shared Lance table).
    Missing optional dependencies and recovery errors propagate explicitly
    — for BOTH engines, since single-copy embeddings put the vector data
    in Lance either way (plan §10.3).
    """
    selected = config if config is not None else get_settings().vector_index
    if selected.backend == "lancedb":
        # The optional engine and its heavy dependencies stay off the default
        # import path. Its module only imports LanceDB at construction time.
        from mem_core.vector.lancedb_index import LanceDBIndex

        return LanceDBIndex(
            db_path,
            dim=dim,
            lancedb_path=selected.lancedb_path or None,
            table_name=selected.lancedb_table,
            ann=selected.lancedb_ann,
            nprobes=selected.lancedb_nprobes,
            synchronize=synchronize,
            compact_fragments=selected.lancedb_compact_fragments,
        )

    # Default engine: the vec0 mirror derives from the shared Lance
    # table, so this path builds the Lance side too — and needs the extra
    # (plan §10.3).  SqliteVecIndex raises VectorBackendUnavailableError
    # from the composed LanceDBIndex when the extra is missing.
    index = SqliteVecIndex(
        str(db_path),
        dim=dim,
        lancedb_path=selected.lancedb_path or None,
        table_name=selected.lancedb_table,
        compact_fragments=selected.lancedb_compact_fragments,
    )
    try:
        if synchronize:
            index.synchronize()
    except Exception:
        index.close()
        raise
    return index
