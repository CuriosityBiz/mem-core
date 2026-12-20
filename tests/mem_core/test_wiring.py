"""Wiring tests for the lexical backend choice (plan 2026-12-19, L3).

Covers ``build_store``'s adapter selection under ``lexical_index.backend``:
the shipped default stays FTS5 with zero construction drift, ``lancedb``
selects the native-FTS adapter over the SAME Lance table the vector
adapter indexes, the typed config validation (Lance lexical requires
Lance vector; unknown backend rejected; ``DYNACONF_`` override flips the
backend), and CLI parity of ``mem-core recall`` across both lexical
backends (plan §5 L3; the plan's "search" command is ``recall``,
``src/mem_cli/cli.py:141``).

Optional engine: every Lance test skips without the ``lancedb`` extra and
hard-fails under ``MEM_CORE_REQUIRE_LANCEDB=1`` (same contract as
tests/mem_core/vector and tests/mem_core/lexical).
"""

from __future__ import annotations

import asyncio
import importlib.util
import math
import os
import random
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from mem_cli import app
from mem_core import config
from mem_core.config import LexicalIndexConfig, load_settings
from mem_core.lexical.fts5_index import FTS5Index
from mem_core.types import Memory
from mem_core.wiring import build_store

DIM = 8

# ---------------------------------------------------------------------------
# Optional-engine gate (same contract as tests/mem_core/vector)
# ---------------------------------------------------------------------------


def _require_lance() -> None:
    """Optional local skip becomes a required-extra failure in Lance CI."""
    if importlib.util.find_spec("lancedb") is None:
        if os.environ.get("MEM_CORE_REQUIRE_LANCEDB") == "1":
            pytest.fail("LanceDB is required by this test job")
        pytest.skip("Install the lancedb extra to exercise the real engine")


@pytest.fixture()
def lance_installed() -> None:
    _require_lance()


# ---------------------------------------------------------------------------
# Helpers — instance settings (precedent: tests/mem_cli/test_backend_integration.py)
# ---------------------------------------------------------------------------

_SETTINGS_TEMPLATE = """\
presets:
  test:
    model_id: fake
    dim: 384
    window_tokens: 512
    query_prefix: ''
active_preset: test
batch_size: 32
cache_dir: '~/.cache/mem-core-test'
fusion:
  k: 61
retrieval:
  k: 3
  fetch_max_chars: 2048
window_policy: full
chunk_cap: 8192
source_topics: {{}}
default_topic: uncategorized
vector_index:
  backend: {vector_backend}
  lancedb_path: ''
  lancedb_table: memories
lexical_index:
  backend: {lexical_backend}
"""


def _write_settings(
    tmp_path: Path, *, vector_backend: str, lexical_backend: str
) -> Path:
    """Write a standalone instance YAML selecting both backends."""
    path = tmp_path / "settings.yaml"
    path.write_text(
        _SETTINGS_TEMPLATE.format(
            vector_backend=vector_backend, lexical_backend=lexical_backend
        ),
        encoding="utf-8",
    )
    return path


def _use_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    vector_backend: str,
    lexical_backend: str,
) -> None:
    """Make an instance YAML the active settings for this test only."""
    # Clear inherited selection so the YAML itself controls this instance.
    for name in list(os.environ):
        if name.startswith(("DYNACONF_VECTOR_INDEX", "DYNACONF_LEXICAL_INDEX")):
            monkeypatch.delenv(name)
    settings = load_settings(
        _write_settings(
            tmp_path,
            **{
                "vector_backend": vector_backend,
                "lexical_backend": lexical_backend,
            },
        )
    )
    monkeypatch.setattr(config, "_settings", settings)  # private, no public helper


def _memory(memory_id: str, content: str, seed: int) -> Memory:
    """Deterministic in-memory fixture memory (fake vectors, DIM-wide)."""
    rng = random.Random(seed)
    vec = [rng.gauss(0, 1) for _ in range(DIM)]
    norm = math.sqrt(sum(v * v for v in vec))
    embedding = [v / norm for v in vec] if norm else [0.0] * DIM
    now = datetime.now(UTC).isoformat()
    return Memory(
        memory_id=memory_id,
        project="proj-x",
        topic_id="t1",
        content=content,
        embedding=embedding,
        idempotency_key=f"idem-{memory_id}",
        embedding_model_id="fake-0",
        created_at=now,
    )


def _seed_store(store, memory: Memory) -> str:
    """Upsert the fixture topic, then append the memory (FK contract)."""
    asyncio.run(
        store.upsert_topic("t1", "proj-x", "Topic t1", category="c", subcategory="s")
    )
    return asyncio.run(store.append(memory))


# ---------------------------------------------------------------------------
# (a) Default build — FTS5 adapter, zero drift
# ---------------------------------------------------------------------------


def test_default_lexical_backend_is_fts5() -> None:
    """The shipped default stays fts5 without editing configuration."""
    settings = load_settings()
    assert settings.lexical_index == LexicalIndexConfig()
    assert settings.lexical_index.backend == "fts5"


def test_default_build_keeps_fts5_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default settings: build_store returns the FTS5 adapter, zero drift.

    Pre-L3, build_store always constructed ``FTS5Index(path_str)``; the
    default must be the same object type, attached to the store's
    delegation seam (relational_store.py search_lexical), with the
    lexical leg functional through FTS5 — and no Lance directory may be
    derived on the default path.
    """
    from mem_core.vector.sqlite_vec_index import SqliteVecIndex

    _use_settings(
        tmp_path, monkeypatch, vector_backend="sqlite_vec", lexical_backend="fts5"
    )
    db = tmp_path / "default.db"
    store, vec_idx, lex_idx = build_store(db, DIM)
    try:
        assert isinstance(vec_idx, SqliteVecIndex)
        assert isinstance(lex_idx, FTS5Index)
        assert store._lexical_index is lex_idx
        # Zero drift: the default path never touches the Lance engine.
        assert not Path(f"{db}.lancedb").exists()
        memory = _memory("m1", "the zebra quartz sleeps in the amber vault", 1)
        memory_id = _seed_store(store, memory)
        hits = asyncio.run(store.search_lexical("zebra", k=5))
        assert [h.memory_id for h in hits] == [memory_id]
    finally:
        vec_idx.close()
        lex_idx.close()
        store.close()


# ---------------------------------------------------------------------------
# (b) backend=lancedb — same table as the vector leg
# ---------------------------------------------------------------------------


def test_lancedb_lexical_shares_the_vector_table(
    lance_installed: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """backend=lancedb: search_lexical reads the SAME table index_memory writes.

    Both legs share one Lance table (plan §1.1): the lexical adapter is
    constructed from the vector adapter's resolved index path and table
    name, a memory written through the vector side (canonical append +
    ``index_memory``) is immediately lexical-visible, and the FTS-index
    recreate hook is registered for overwrite republishes (plan §3.4).
    """
    from mem_core.lexical.lancedb_lexical import LanceLexicalIndex
    from mem_core.vector.lancedb_index import LanceDBIndex

    _use_settings(
        tmp_path, monkeypatch, vector_backend="lancedb", lexical_backend="lancedb"
    )
    db = tmp_path / "lance.db"
    store, vec_idx, lex_idx = build_store(db, DIM)
    try:
        assert isinstance(vec_idx, LanceDBIndex)
        assert isinstance(lex_idx, LanceLexicalIndex)
        # Same table, both legs: wiring reuses the vector adapter's
        # resolved table name (seam accessor) and index directory.
        assert lex_idx._table_name == vec_idx.table_name
        # The FTS-index recreate hook rides the vector adapter's hooks.
        assert len(vec_idx._overwrite_hooks) == 1

        memory = _memory("m1", "api key stored in the environment vault", 1)
        memory_id = _seed_store(store, memory)
        asyncio.run(vec_idx.index_memory(memory_id, memory.embedding))
        hits = asyncio.run(store.search_lexical("api key vault", k=5))
        assert [h.memory_id for h in hits] == [memory_id]
    finally:
        vec_idx.close()
        lex_idx.close()
        store.close()


# ---------------------------------------------------------------------------
# (c) Config validation — typed errors + DYNACONF override
# ---------------------------------------------------------------------------


def test_lance_lexical_requires_lance_vector(tmp_path: Path) -> None:
    """Lance lexical over a non-Lance vector store is a typed config error.

    The two legs share one Lance table (plan §1.1), so
    ``lexical_index.backend: lancedb`` with ``vector_index.backend:
    sqlite_vec`` fails at config load — pydantic ValidationError, the
    same typed-error pattern as the vector backend Literal (which the
    CLI's ValueError handler turns into ``error: ...`` + exit 1).
    """
    settings_path = _write_settings(
        tmp_path, vector_backend="sqlite_vec", lexical_backend="lancedb"
    )
    with pytest.raises(
        ValidationError, match=r"lexical_index\.backend='lancedb' requires"
    ):
        load_settings(settings_path)


@pytest.mark.parametrize("value", ["fts", "lanced", "FTS5", "", "sqlite_vec"])
def test_unknown_lexical_backend_rejected(value: str) -> None:
    """Misspelled backend names cannot silently select a different engine."""
    with pytest.raises(ValidationError, match="backend"):
        LexicalIndexConfig.model_validate({"backend": value})


def test_dynconf_overrides_lexical_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DYNACONF_ env override flips the backend (config.py precedent)."""
    settings_path = _write_settings(
        tmp_path, vector_backend="lancedb", lexical_backend="fts5"
    )
    assert load_settings(settings_path).lexical_index.backend == "fts5"
    monkeypatch.setenv("DYNACONF_LEXICAL_INDEX__BACKEND", "lancedb")
    assert load_settings(settings_path).lexical_index.backend == "lancedb"
    monkeypatch.setenv("DYNACONF_LEXICAL_INDEX__BACKEND", "fts5")
    assert load_settings(settings_path).lexical_index.backend == "fts5"


# ---------------------------------------------------------------------------
# (d) CLI parity — recall output identical under both lexical backends
# ---------------------------------------------------------------------------


def test_cli_recall_identical_under_both_lexical_backends(
    lance_installed: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI parity (plan §5 L3): recall output identical under both backends.

    Same canonical content, same fake provider, SAME vector backend on
    both runs (isolating the lexical choice — Lance lexical requires
    Lance vector); only the lexical engine differs.  RRF fused scores
    are rank-derived, so the full recall transcript must match; per the
    plan, equality is required "up to lexical score values" at worst.
    Harness: typer.testing.CliRunner + instance YAML (precedent:
    tests/mem_cli/test_backend_integration.py).
    """
    runner = CliRunner()
    transcript = tmp_path / "conversation.jsonl"
    transcript.write_text(
        '{"session":{"id":"wiring-parity"},"role":"user",'
        '"timestamp":1700000000000,'
        '"content":"The zebra quartz sleeps in the amber vault."}\n'
        '{"session":{"id":"wiring-parity"},"role":"user",'
        '"timestamp":1700000001000,"content":"Quarterly clocks rotate and chime."}\n'
        '{"session":{"id":"wiring-parity"},"role":"user",'
        '"timestamp":1700000002000,"content":"The umbrella policy covers rain."}\n',
        encoding="utf-8",
    )
    outputs: dict[str, str] = {}
    for lexical_backend in ("fts5", "lancedb"):
        _use_settings(
            tmp_path,
            monkeypatch,
            vector_backend="lancedb",
            lexical_backend=lexical_backend,
        )
        db = tmp_path / f"recall-{lexical_backend}.db"
        ingest = runner.invoke(
            app, ["ingest", str(transcript), "--db", str(db), "--provider", "fake"]
        )
        assert ingest.exit_code == 0, ingest.output
        recall = runner.invoke(
            app,
            [
                "recall",
                "zebra vault",
                "--db",
                str(db),
                "--provider",
                "fake",
                "--explain",
            ],
        )
        assert recall.exit_code == 0, recall.output
        outputs[lexical_backend] = recall.output
    assert outputs["fts5"] == outputs["lancedb"]
