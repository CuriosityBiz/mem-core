"""Wiring tests for the retrieval backend choice (plan 2026-12-19, L3/L5;
default restored to sqlite engines 2026-12-20, plan §11).

Covers ``build_store``'s adapter selection under ``vector_index.backend`` /
``lexical_index.backend``: the shipped default builds the ``sqlite_vec`` +
``fts5`` legs (the original engines), the explicit ``lancedb``/``lancedb``
pair opts BOTH legs into the one Lance table, a ``--db`` created under the
L5 Lance default reconciles under the restored sqlite default without a
model call, the typed config validation (Lance lexical requires Lance
vector; unknown backend rejected; ``DYNACONF_`` override flips the
backend), and CLI parity of ``mem-core recall`` across both lexical
backends (plan §5 L3/L5; the plan's "search" command is ``recall``,
``src/mem_cli/cli.py:141``).

Optional engine: every Lance test skips without the ``lancedb`` extra and
hard-fails under ``MEM_CORE_REQUIRE_LANCEDB=1`` (same contract as
tests/mem_core/vector and tests/mem_core/lexical).  The DEFAULT-path tests
carry the same gate: single-copy embeddings (plan §10) make the shared
Lance table the vector store of record under BOTH engine choices, so even
the sqlite default needs the extra (plan §11).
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
from mem_core.config import LexicalIndexConfig, VectorIndexConfig, load_settings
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
  store: {store}
  backend: {vector_backend}
  lancedb_path: ''
  lancedb_table: memories
lexical_index:
  backend: {lexical_backend}
"""


def _write_settings(
    tmp_path: Path, *, store: str, vector_backend: str, lexical_backend: str
) -> Path:
    """Write a standalone instance YAML selecting store + both engines."""
    path = tmp_path / "settings.yaml"
    path.write_text(
        _SETTINGS_TEMPLATE.format(
            store=store,
            vector_backend=vector_backend,
            lexical_backend=lexical_backend,
        ),
        encoding="utf-8",
    )
    return path


def _use_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    store: str = "lance",
    vector_backend: str,
    lexical_backend: str,
) -> None:
    """Make an instance YAML the active settings for this test only.

    ``store`` defaults to ``"lance"`` — every pre-matrix selection this
    helper pinned lives on the Lance store (cells A/B/D, plan
    2026-12-21 §1.2); cell E tests pass ``store="sqlite"`` explicitly.
    """
    # Clear inherited selection so the YAML itself controls this instance.
    for name in list(os.environ):
        if name.startswith(("DYNACONF_VECTOR_INDEX", "DYNACONF_LEXICAL_INDEX")):
            monkeypatch.delenv(name)
    settings = load_settings(
        _write_settings(
            tmp_path,
            store=store,
            vector_backend=vector_backend,
            lexical_backend=lexical_backend,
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
# (a) Shipped default (plan §11) — sqlite_vec + fts5 engines
# ---------------------------------------------------------------------------


def _use_shipped_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the bundled settings.yaml (the sqlite default) the active config.

    Clears any inherited ``DYNACONF_`` backend override and resets the cached
    settings so ``build_store`` reads the shipped default — the "no settings
    needed" path (plan §11).
    """
    for name in list(os.environ):
        if name.startswith(("DYNACONF_VECTOR_INDEX", "DYNACONF_LEXICAL_INDEX")):
            monkeypatch.delenv(name)
    monkeypatch.setattr(config, "_settings", None)  # force bundled-default reload


def test_default_backends_are_sqlite(monkeypatch: pytest.MonkeyPatch) -> None:
    """The shipped default is the ALL-SQLITE cell (plan 2026-12-21).

    store=sqlite + sqlite_vec + fts5: the vec0 table is the store of
    record, the bundled settings.yaml and the pydantic field defaults
    AGREE on store and engines (the L7 lesson, owner decision
    2026-12-21), and the ``lancedb`` extra is not required.
    """
    for name in list(os.environ):
        if name.startswith(("DYNACONF_VECTOR_INDEX", "DYNACONF_LEXICAL_INDEX")):
            monkeypatch.delenv(name)
    settings = load_settings()
    assert settings.vector_index.store == "sqlite"
    assert settings.vector_index.backend == "sqlite_vec"
    assert settings.lexical_index.backend == "fts5"
    assert settings.vector_index == VectorIndexConfig(
        store="sqlite", backend="sqlite_vec"
    )
    assert settings.lexical_index == LexicalIndexConfig(backend="fts5")


def test_default_build_uses_sqlite_adapters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default settings: build_store returns the all-sqlite cell (plan §M2).

    With no user configuration the vector leg is a SqliteVecIndex whose
    store is ``"sqlite"`` — the vec0 ``memories_vec`` table IS the
    vector store of record — and the lexical leg is an FTS5Index.  The
    ``lancedb`` extra is NOT required on this path (the acceptance test
    of the matrix): no ``.lancedb`` directory is created, and both legs
    answer.  This test therefore runs on the no-extra CI leg too.
    """
    from mem_core.vector.sqlite_vec_index import SqliteVecIndex

    _use_shipped_default(monkeypatch)
    db = tmp_path / "default.db"
    store, vec_idx, lex_idx = build_store(db, DIM)
    try:
        assert isinstance(vec_idx, SqliteVecIndex)
        assert isinstance(lex_idx, FTS5Index)
        assert store._lexical_index is lex_idx
        assert vec_idx._store == "sqlite"
        assert vec_idx._lance is None
        # The all-sqlite cell keeps no Lance table: no .lancedb directory.
        assert not Path(f"{db}.lancedb").exists()
        memory = _memory("m1", "the zebra quartz sleeps in the amber vault", 1)
        memory_id = _seed_store(store, memory)
        asyncio.run(vec_idx.index_memory(memory_id, memory.embedding))
        hits = asyncio.run(store.search_lexical("zebra", k=5))
        assert [h.memory_id for h in hits] == [memory_id]
        vec_hits = asyncio.run(store.search_vectors(memory.embedding, k=5))
        assert [h.memory_id for h in vec_hits][:1] == [memory_id]
    finally:
        vec_idx.close()
        lex_idx.close()
        store.close()


# ---------------------------------------------------------------------------
# (a2) Explicit sqlite_vec + fts5 selection — the default pair, explicit
# ---------------------------------------------------------------------------


def test_explicit_sqlite_selection_builds_sqlite_adapters(
    lance_installed: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit sqlite_vec + fts5 + store="lance" builds cell A.

    The store="lance" selection with the default engines constructs the
    SqliteVecIndex + FTS5Index adapters and keeps the lexical leg
    functional through FTS5.  The vector leg is not Lance-free under
    store="lance": single-copy embeddings (§10) make the shared Lance
    table the vector store of record, and ``sqlite_vec`` is a vec0 mirror
    derived FROM it — so the extra is required and the ``.lancedb``
    directory is created at construction (hence the gate above).  The
    all-sqlite explicit selection (store="sqlite") is the shipped
    default, pinned ungated in test_default_build_uses_sqlite_adapters.
    """
    from mem_core.vector.sqlite_vec_index import SqliteVecIndex

    _use_settings(
        tmp_path,
        monkeypatch,
        store="lance",
        vector_backend="sqlite_vec",
        lexical_backend="fts5",
    )
    db = tmp_path / "explicit.db"
    store, vec_idx, lex_idx = build_store(db, DIM)
    try:
        assert isinstance(vec_idx, SqliteVecIndex)
        assert isinstance(lex_idx, FTS5Index)
        assert store._lexical_index is lex_idx
        # The default engine composes the shared Lance table (§10.3):
        # the vector store of record exists on this path too.
        assert Path(f"{db}.lancedb").exists()
        memory = _memory("m1", "the zebra quartz sleeps in the amber vault", 1)
        memory_id = _seed_store(store, memory)
        hits = asyncio.run(store.search_lexical("zebra", k=5))
        assert [h.memory_id for h in hits] == [memory_id]
    finally:
        vec_idx.close()
        lex_idx.close()
        store.close()


# ---------------------------------------------------------------------------
# (a3) Old-db compatibility — an L5 Lance db reconciles under the sqlite default
# ---------------------------------------------------------------------------


def test_old_default_db_reconciles_under_new_default(
    lance_installed: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Lance-store db created before the matrix reopens under the all-sqlite default.

    Phase 1 builds via cell A (store="lance" + sqlite_vec/fts5 — the
    pre-matrix default): under single-copy embeddings (§10) the vectors
    live in the shared Lance table AND the vec0 mirror is double-written
    in step with it.  Under the shipped all-sqlite default (store=
    "sqlite") the reopen finds vec0 complete from the previous mirror —
    "nothing to copy" (plan 2026-12-21 §3.4, the lance → sqlite switch
    rule): no model call (build_store takes no embedder), no content
    rewrite, and the canonical data untouched.
    """
    from mem_core.vector.sqlite_vec_index import SqliteVecIndex

    db = tmp_path / "old.db"
    # Phase 1 — create + seed under the Lance-store mirror cell (cell A).
    _use_settings(
        tmp_path,
        monkeypatch,
        store="lance",
        vector_backend="sqlite_vec",
        lexical_backend="fts5",
    )
    store, vec_idx, lex_idx = build_store(db, DIM)
    try:
        memory = _memory("m1", "the zebra quartz sleeps in the amber vault", 1)
        memory_id = _seed_store(store, memory)
        # Cell A double-write: Lance first (store of record), then vec0.
        asyncio.run(vec_idx.index_memory(memory_id, memory.embedding))
        mem_before = asyncio.run(store.find_memory(memory_id))
    finally:
        vec_idx.close()
        lex_idx.close()
        store.close()
    assert mem_before is not None
    # The Lance side exists — cell A kept the vec0 mirror in step with it.
    assert Path(f"{db}.lancedb").exists()

    # Phase 2 — reopen under the shipped DEFAULT (all-sqlite: store=sqlite
    # + sqlite_vec + fts5), no settings override.
    _use_shipped_default(monkeypatch)
    store2, vec2, lex2 = build_store(db, DIM)
    try:
        assert isinstance(vec2, SqliteVecIndex)
        assert isinstance(lex2, FTS5Index)
        assert vec2._store == "sqlite"
        # The Lance table is untouched (no longer written — §3.4); vec0
        # carries the store from here on.
        assert Path(f"{db}.lancedb").exists()
        # Both legs find the memory — no model call: vec0 was complete
        # from the cell-A mirror, FTS5 rides the memories triggers.
        hits = asyncio.run(store2.search_lexical("zebra", k=5))
        assert [h.memory_id for h in hits] == [memory_id]
        vec_hits = asyncio.run(store2.search_vectors(memory.embedding, k=5))
        assert [h.memory_id for h in vec_hits][:1] == [memory_id]
        # Canonical data untouched by the switch: the canonical record reads
        # back identical to phase 1 (no content rewrite, no embedding copy —
        # the store carries no vectors at all, §10).
        mem_after = asyncio.run(store2.find_memory(memory_id))
        assert mem_after == mem_before
    finally:
        vec2.close()
        lex2.close()
        store2.close()


# ---------------------------------------------------------------------------
# (b) backend=lancedb — the opt-in; same table as the vector leg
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
        tmp_path,
        monkeypatch,
        store="lance",
        vector_backend="lancedb",
        lexical_backend="lancedb",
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


def test_cell_c_lancedb_lexical_over_composed_side(
    lance_installed: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cell C (store='lance' + sqlite_vec + Lance lexical) — wired in M4.

    The Lance FTS leg reads the Lance side composed inside
    SqliteVecIndex — the same table the vector leg writes (plan
    2026-12-21 §M4): a memory written through the vector side is
    immediately lexical-visible, the vector leg answers too, and the
    FTS-index recreate hook rides the composed side's hooks.
    """
    from mem_core.lexical.lancedb_lexical import LanceLexicalIndex
    from mem_core.vector.sqlite_vec_index import SqliteVecIndex

    _use_settings(
        tmp_path,
        monkeypatch,
        store="lance",
        vector_backend="sqlite_vec",
        lexical_backend="lancedb",
    )
    db = tmp_path / "cell_c.db"
    store, vec_idx, lex_idx = build_store(db, DIM)
    try:
        assert isinstance(vec_idx, SqliteVecIndex)
        assert isinstance(lex_idx, LanceLexicalIndex)
        # Same table, both legs: the lexical adapter reads the composed
        # side's resolved table name (delegation surface, plan §M4).
        assert lex_idx._table_name == vec_idx.table_name
        # The FTS-index recreate hook rides the COMPOSED side's hooks.
        assert vec_idx._lance is not None
        assert len(vec_idx._lance._overwrite_hooks) == 1

        memory = _memory("m1", "api key stored in the environment vault", 1)
        memory_id = _seed_store(store, memory)
        asyncio.run(vec_idx.index_memory(memory_id, memory.embedding))
        # Both legs answer the one ingest (plan §M4 full-flow gate).
        hits = asyncio.run(store.search_lexical("api key vault", k=5))
        assert [h.memory_id for h in hits] == [memory_id]
        vec_hits = asyncio.run(store.search_vectors(memory.embedding, k=5))
        assert [h.memory_id for h in vec_hits] == [memory_id]
    finally:
        vec_idx.close()
        lex_idx.close()
        store.close()


# ---------------------------------------------------------------------------
# (c) Config validation — typed errors + DYNACONF override
# ---------------------------------------------------------------------------


def _write_matrix_settings(
    tmp_path: Path,
    name: str,
    *,
    store: str,
    vector_backend: str,
    lexical_backend: str,
) -> Path:
    """Write one instance YAML variant (unique per cell) and return it."""
    path = tmp_path / f"settings-{name}.yaml"
    path.write_text(
        _SETTINGS_TEMPLATE.format(
            store=store,
            vector_backend=vector_backend,
            lexical_backend=lexical_backend,
        ),
        encoding="utf-8",
    )
    return path


def test_store_engine_matrix_typed_errors(tmp_path: Path) -> None:
    """The store x engine matrix rejects invalid pairs with typed errors.

    Plan 2026-12-21 §2.2 — the coupling rule is "Lance lexical requires
    a Lance TABLE" (plan §1.3), not the old "Lance lexical requires the
    Lance engine":

    * ``store='sqlite'`` + ``lexical='lancedb'`` + the sqlite_vec engine
      (cell F) — a Lance table maintainer does not exist in this cell.
    * ``store='sqlite'`` + ``vector='lancedb'`` (cells G/H) — designed
      and DEFERRED (a one-time vec0 → Lance copy, plan §3.3).
    * ``store='lance'`` allows every engine pair (cells A-D): the Lance
      table maintainer exists whatever the engines.  Cell C (sqlite_vec
      + Lance lexical) is config-valid from M1 on; its wiring landed in
      M4 (plan §M4).
    """
    # Cell F: Lance lexical under the all-sqlite store.
    cell_f = _write_matrix_settings(
        tmp_path,
        "f",
        store="sqlite",
        vector_backend="sqlite_vec",
        lexical_backend="lancedb",
    )
    with pytest.raises(
        ValidationError,
        match=r"lexical_index\.backend='lancedb' needs a Lance table",
    ):
        load_settings(cell_f)
    # Cells G/H: the Lance vector engine under the sqlite store.
    for lexical in ("fts5", "lancedb"):
        gh_path = _write_matrix_settings(
            tmp_path,
            "gh",
            store="sqlite",
            vector_backend="lancedb",
            lexical_backend=lexical,
        )
        with pytest.raises(
            ValidationError,
            match=r"store='sqlite' with vector_index\.backend='lancedb'",
        ):
            load_settings(gh_path)
    # Cell C: config-valid under store='lance' (wiring landed: M4).
    cell_c = _write_matrix_settings(
        tmp_path,
        "c",
        store="lance",
        vector_backend="sqlite_vec",
        lexical_backend="lancedb",
    )
    loaded = load_settings(cell_c)
    assert loaded.vector_index.store == "lance"
    assert loaded.vector_index.backend == "sqlite_vec"
    assert loaded.lexical_index.backend == "lancedb"
    # Cell D: Lance vector + FTS5 lexical.
    cell_d = _write_matrix_settings(
        tmp_path,
        "d",
        store="lance",
        vector_backend="lancedb",
        lexical_backend="fts5",
    )
    assert load_settings(cell_d).lexical_index.backend == "fts5"


def test_partial_yaml_lance_vector_with_default_fts5_lexical_is_valid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A partial instance YAML with ONLY vector_index is valid (reviewer pin).

    Lance vector + FTS5 lexical is a legal pair — the coupling runs one way
    (Lance lexical requires Lance vector, not the reverse) — and with no
    ``lexical_index`` key the pydantic field default (``fts5``) applies.
    Since L7 both layers AGREE on the sqlite/fts5 default (plan §11): the
    bundled settings.yaml and the model field defaults name the same
    engines, so a partial configuration falls back onto the default, not
    onto a mismatch.
    """
    for name in list(os.environ):
        if name.startswith(("DYNACONF_VECTOR_INDEX", "DYNACONF_LEXICAL_INDEX")):
            monkeypatch.delenv(name)
    # The instance template minus its lexical_index section (the template
    # keeps lexical_index last) — a complete settings file with no lexical
    # key, so the pydantic default governs the lexical leg.
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(
        _SETTINGS_TEMPLATE.split("lexical_index:")[0].format(
            store="lance", vector_backend="lancedb"
        ),
        encoding="utf-8",
    )
    settings = load_settings(settings_path)
    assert settings.vector_index.backend == "lancedb"
    assert settings.lexical_index.backend == "fts5"  # pydantic fallback


def test_env_only_lexical_lance_raises_store_error_naming_the_fix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Env-only Lance LEXICAL opt-in on the all-sqlite default is rejected.

    The bundled default is the all-sqlite cell (store=sqlite +
    sqlite_vec/fts5, plan 2026-12-21); setting ONLY
    ``DYNACONF_LEXICAL_INDEX__BACKEND=lancedb`` leaves the store on
    sqlite, which keeps no Lance table — the typed error must name the
    fix (the reviewer precedent: the message points the right way): FTS5
    lexical, or the Lance store.
    """
    for name in list(os.environ):
        if name.startswith(("DYNACONF_VECTOR_INDEX", "DYNACONF_LEXICAL_INDEX")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("DYNACONF_LEXICAL_INDEX__BACKEND", "lancedb")
    with pytest.raises(
        ValidationError,
        match=(
            r"lexical_index\.backend='lancedb' needs a Lance table"
            r".*store='lance'"
        ),
    ):
        load_settings()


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
        tmp_path, store="lance", vector_backend="lancedb", lexical_backend="fts5"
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
            store="lance",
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
