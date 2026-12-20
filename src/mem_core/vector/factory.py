"""Construct the configured vector engine and recover it from canonical SQLite.

The factory is a synchronous startup operation. Async transports should run
it with ``asyncio.to_thread``. Both engines retain SQLite memories and FTS5;
choosing LanceDB changes only the derived vector-search adapter.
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
    reconcile before use, including when rolling back to ``sqlite_vec``.
    Missing optional dependencies and recovery errors propagate explicitly.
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
        )

    index = SqliteVecIndex(str(db_path), dim=dim)
    try:
        if synchronize:
            index.synchronize()
    except Exception:
        index.close()
        raise
    return index
