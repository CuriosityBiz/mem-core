"""File-based exchange adapter for mem-core-export/1.

Implements file I/O for the exchange port — export to file and
import from file.  Core serialization logic is in
``mem_core.exchange``; this module handles path resolution and
file I/O.

Usage
-----
>>> from mem_core.storage.exchange_file import ExchangeFile
>>> from mem_core.storage.relational_store import RelationalStore
>>> store = RelationalStore(":memory:")
>>> adapter = ExchangeFile(store)
>>> # export to file
>>> adapter.export(output_path="/tmp/store.ndjson")  # doctest: +SKIP
>>> # import from file
>>> result = adapter.import_(input_path="/tmp/store.ndjson")  # doctest: +SKIP
"""

from __future__ import annotations

from pathlib import Path

from mem_core.exchange import ExchangeStore
from mem_core.exchange import export as _core_export
from mem_core.exchange import import_ as _core_import


class ExchangeFile:
    """File-based exchange adapter for mem-core-export/1.

    Wraps the core :func:`~mem_core.exchange.export` and
    :func:`~mem_core.exchange.import_` functions with file I/O.

    Args:
        store: The memory store to export from / import into.

    Usage:
        >>> from mem_core.storage.exchange_file import ExchangeFile
        >>> from mem_core.storage.relational_store import RelationalStore
        >>> store = RelationalStore(":memory:")
        >>> adapter = ExchangeFile(store)
    """

    def __init__(self, store: ExchangeStore) -> None:
        """Create a file exchange adapter.

        Args:
            store: Memory store to operate on.
        """
        self.store = store

    def export(
        self,
        *,
        with_vectors: bool = False,
        output_path: str | Path | None = None,
    ) -> bytes | None:
        """Export store to NDJSON file.

        Serialises all store data to mem-core-export/1 format and writes
        to *output_path*.  If *output_path* is ``None``, returns bytes
        without writing to disk.

        Args:
            with_vectors: RETIRED under single-copy embeddings (plan
                §10 L5b) — ``True`` raises ExchangeError from the core
                export; kept in the signature for caller compatibility.
            output_path: File path to write. ``None`` → return bytes only.

        Returns:
            ``None`` when writing to file; export bytes when
            ``output_path`` is ``None``.
        """
        data = _core_export(self.store, with_vectors=with_vectors)
        if output_path is not None:
            Path(output_path).write_bytes(data)
            return None
        return data

    def import_(
        self,
        *,
        input_path: str | Path,
        require_matching_model: bool = True,
    ) -> dict[str, int]:
        """Import store from NDJSON file.

        Reads mem-core-export/1 NDJSON from *input_path* and merges into
        the store.

        Args:
            input_path: File path to read from.
            require_matching_model: If True, raise on model/dim mismatch.

        Returns:
            Dict with ``{"topics": N, "memories": N,
            "memories_skipped": N, "strands": N}``.

        Raises:
            FileNotFoundError: If the input file does not exist.
            mem_core.exchange.ExchangeFormatError: On malformed data.
            mem_core.exchange.ExchangeModelMismatchError: On model mismatch.
        """
        data = Path(input_path).read_bytes()
        return _core_import(
            data,
            self.store,
            require_matching_model=require_matching_model,
        )
