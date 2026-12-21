"""The no-extra acceptance test of the store x index matrix (plan §M2).

The acceptance test of the whole idea: with the ``lancedb`` extra
COMPLETELY ABSENT, the shipped default (``store=sqlite`` +
``sqlite_vec`` + ``fts5`` — the all-sqlite cell) completes a full
ingest + recall flow: the vec0 ``memories_vec`` table IS the store of
record, both retrieval legs answer, and NO ``lancedb`` import happens.

Harness (the ``test_lancedb_recovery.py`` precedent): the test blocks
``import lancedb`` (and any ``lancedb.*`` submodule) via
``monkeypatch.setattr(builtins, "__import__", blocked)`` for the
duration of the flow — so it passes on the no-extra CI leg (extra
genuinely absent) AND on the with-extra leg (absence simulated).  The
test asserts SUCCESS, not a skip (plan §3.5, cell E row).

Companion pins:

* the source-scan test proves ``sqlite_vec_index.py`` carries NO
  module-level Lance import (plan §3.5: "enforced by a source-scan
  test") — the Lance side is lazy, so importing the adapter never
  touches Lance;
* the config-level typed errors for the deferred cells live in
  ``tests/mem_core/test_wiring.py`` (matrix rows) and
  ``tests/mem_core/test_vector_config.py`` (factory guard).
"""

from __future__ import annotations

import ast
import asyncio
import builtins
import os
from pathlib import Path
from typing import Any

import pytest

from mem_core import config
from mem_core.embedding.fake_provider import FakeEmbedder
from mem_core.storer import Storer
from mem_core.types import Provenance, VerbatimRecord
from mem_core.wiring import build_store

DIM = 16

_CONTENT = "the amber vault keeps the quarterly clockwork secret"


def _records(text: str) -> list[VerbatimRecord]:
    """One deterministic verbatim record (test_backend_integration pattern)."""
    return [
        VerbatimRecord(
            "record", text, Provenance("fixture://source", "0-0", None), "user"
        )
    ]


def test_all_sqlite_default_completes_full_flow_with_lancedb_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ingest + recall on the shipped default with ``lancedb`` unimportable.

    Bundled default settings (store=sqlite — asserted before the flow),
    a real SQLite database, the Storer ingest path (append + index_memory
    through the wired vector index), and BOTH recall legs.  Any attempt
    to import the ``lancedb`` package raises ImportError inside the
    blocked scope, so a successful flow IS the proof that the all-sqlite
    cell never touches the extra.
    """
    # Bundled default, no inherited overrides.
    for name in list(os.environ):
        if name.startswith(("DYNACONF_VECTOR_INDEX", "DYNACONF_LEXICAL_INDEX")):
            monkeypatch.delenv(name)
    monkeypatch.setattr(config, "_settings", None)  # force bundled-default reload
    assert config.get_settings().vector_index.store == "sqlite"
    assert config.get_settings().vector_index.backend == "sqlite_vec"
    assert config.get_settings().lexical_index.backend == "fts5"

    original_import = builtins.__import__

    def blocked(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "lancedb" or name.startswith("lancedb."):
            raise ImportError("missing optional dependency")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)

    db = tmp_path / "acceptance.db"
    store, vec_idx, lex_idx = build_store(db, DIM)
    try:
        # The vec0 table is the store of record; no Lance side exists.
        assert vec_idx._store == "sqlite"
        assert vec_idx._lance is None
        assert not Path(f"{db}.lancedb").exists()

        # --- Ingest: the full Storer flow (append + index_memory). ---
        ingested = asyncio.run(
            Storer(
                _records(_CONTENT),
                store,
                FakeEmbedder(dim=DIM),
                vector_index=vec_idx,
            ).ingest()
        )
        assert len(ingested) == 1
        memory_id = ingested[0]
        assert asyncio.run(vec_idx.indexed()) == 1
        assert asyncio.run(vec_idx.vector_ids()) == {memory_id}

        # --- Recall: both legs answer through the wired store. ---
        memories = asyncio.run(store.list_memories())
        assert len(memories) == 1
        assert memories[0].content == _CONTENT
        # The store carries no embedding BLOBs (§10, migration 005) — the
        # query vector comes from the same deterministic fake provider the
        # Storer used.  With one row in the table the ranking is total.
        query_vec = asyncio.run(FakeEmbedder(dim=DIM).embed([_CONTENT]))[0]
        vec_hits = asyncio.run(store.search_vectors(query_vec, k=3))
        assert [h.memory_id for h in vec_hits][:1] == [memory_id]
        lex_hits = asyncio.run(store.search_lexical("amber vault", k=3))
        assert [h.memory_id for h in lex_hits][:1] == [memory_id]

        # The store of record really is vec0: the vector rows live there.
        assert asyncio.run(vec_idx.stored_dim()) == DIM
    finally:
        vec_idx.close()
        lex_idx.close()
        store.close()
    # Still no Lance directory after the whole flow.
    assert not Path(f"{db}.lancedb").exists()


@pytest.mark.parametrize(
    "module_path",
    [
        "mem_core/vector/sqlite_vec_index.py",
        "mem_core/vector/factory.py",
        # The storage adapters (plan 2026-12-22 step 6): Lance-free at
        # import time; lance_storage imports the engine inside methods.
        "mem_core/vector/vec0_storage.py",
        "mem_core/vector/lance_storage.py",
        "mem_core/vector/lancedb_index.py",
    ],
)
def test_no_module_level_lance_imports(module_path: str) -> None:
    """Source scan: the adapter and factory load without Lance (plan §3.5).

    ``grep -n lancedb`` would also match docstrings and lazy in-function
    imports; the AST scan pins the contract precisely — no module-level
    ``import``/``from`` statement names a Lance module.  Annotations
    behind ``if TYPE_CHECKING`` are not imports at runtime and are
    allowed (they never execute).
    """
    from mem_core.vector import sqlite_vec_index as svi

    source = Path(svi.__file__).parent.parent.parent / module_path
    tree = ast.parse(source.read_text())
    offenders: list[str] = []
    for node in tree.body:  # module level only — function bodies are lazy
        if isinstance(node, ast.Import):
            offenders += [alias.name for alias in node.names if "lancedb" in alias.name]
        elif isinstance(node, ast.ImportFrom):
            if node.module is not None and "lancedb" in node.module:
                offenders.append(node.module)
    assert not offenders, (
        f"{module_path} gained a module-level Lance import: {offenders}"
    )
