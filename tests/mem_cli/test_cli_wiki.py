"""Tests for the wiki CLI surface (W10) — ``mem-core wiki …`` + ``sync --with-wiki``.

The CLI is a thin typer shell over :mod:`mem_core.wiki` and the page
store: no business logic.  These tests drive the commands through
:func:`typer.testing.CliRunner` against temporary databases and assert
the gates the wave set for this segment:

* every command's happy + error path,
* ``sync --loop --with-wiki`` is a typed refusal,
* ``wiki compile`` refuses when ``sync.wiki.enabled=false`` unless
  ``--force`` (loud, fixed message),
* ``sync --dry-run --with-wiki`` prints the stale pages and writes
  nothing,
* compile / lint / propose / list / sync output is counts-and-keys only
  — never page content (only ``wiki show`` reads a page),
* ``wiki lint`` exits 0 clean / 1 with findings,
* ``wiki drop`` refuses the reserved ``index`` key,
* ``wiki propose`` production wiring (W12): the unpatched factory
  builds the real adapter and the command exits 0 on a temp db — the
  endpoint answers through an ``httpx.MockTransport`` fake, so no test
  ever makes a real HTTP call,
* the compile and propose endpoints are fakes (W7 protocols) — no test
  ever makes a real HTTP call.

Deterministic fakes only (fixed clock, fake compiler / proposer, no RNG,
no network).  Every test uses a temporary database.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from typer.testing import CliRunner

from mem_cli import app
from mem_cli import cli as cli_module
from mem_core.config import ClusterConfig, WikiConfig, WikiPreset
from mem_core.storage.outbox_sqlite import SQLiteOutbox
from mem_core.storage.page_store import PageRecord, PageStore
from mem_core.storage.relational_store import RelationalStore
from mem_core.sync.engine import CycleReport
from mem_core.types import Hit, Scope
from mem_core.wiki.compile import (
    FakeSubjectProposer,
    FakeWikiCompiler,
    SubjectProposal,
)
from mem_core.wiki.propose import WIKI_PROPOSE_SYSTEM_PROMPT

runner = CliRunner()

_TS = "2020-01-01T00:00:00+00:00"


# ---------------------------------------------------------------------------
# Fakes + seeding helpers (mirror tests/mem_core/test_wiki_compile.py).
# ---------------------------------------------------------------------------


def _unit(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    if not norm:
        return [0.0] * len(vector)
    return [x / norm for x in vector]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


class _FakeVectorIndex:
    """VectorIndex-port fake with ADAPTER score semantics (1 - L2)."""

    def __init__(self) -> None:
        self.vectors: dict[str, list[float]] = {}

    def set(self, memory_id: str, vector: list[float]) -> None:
        self.vectors[memory_id] = vector

    async def search(
        self,
        query_embedding: list[float],
        *,
        k: int = 10,
        scope: Scope | None = None,
    ) -> list[Hit]:
        query = _unit(query_embedding)
        scored = [
            (
                memory_id,
                1.0 - math.sqrt(max(0.0, 2.0 - 2.0 * _dot(query, _unit(vector)))),
            )
            for memory_id, vector in self.vectors.items()
        ]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return [
            Hit(memory_id=memory_id, score=score, rank=rank)
            for rank, (memory_id, score) in enumerate(scored[:k], start=1)
        ]

    async def remove(self, memory_id: str) -> None:
        self.vectors.pop(memory_id, None)


class _FakeWikiEmbedder:
    """QueryEmbedder + ``dim()`` fake: a fixed vector per scope term."""

    def __init__(self, table: dict[str, list[float]]) -> None:
        self._table = table
        self.queries: list[str] = []

    async def dim(self) -> int:
        return 3

    async def embed_query(self, texts: list[str]) -> list[list[float]]:
        self.queries.extend(texts)
        return [self._table.get(text, [0.0, 0.0, 0.0]) for text in texts]


class _NoopStore:
    """Minimal atom-store stand-in for the sync dry-run (never called)."""

    def close(self) -> None:
        pass


class _CloseTracker:
    """Records whether ``close()`` was called (vector/lexical index fake)."""

    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


def _seed_memory(
    db_path: Path,
    memory_id: str,
    *,
    project: str = "proj",
    topic_id: str = "t1",
    content: str | None = None,
    created_at: str = _TS,
    category: str | None = None,
) -> None:
    """Insert one memories row (and its topic) with controlled fields."""

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO topics "
            "(topic_id, project, name, category, sub_category, created_at) "
            "VALUES (?, ?, ?, NULL, NULL, ?)",
            (topic_id, project, f"Topic {topic_id}", created_at),
        )
        conn.execute(
            "INSERT INTO memories "
            "(memory_id, project, topic_id, content, idempotency_key, "
            " embedding_model_id, created_at, category) "
            "VALUES (?, ?, ?, ?, ?, 'fake', ?, ?)",
            (
                memory_id,
                project,
                topic_id,
                content if content is not None else f"content {memory_id}",
                f"idem-{memory_id}",
                created_at,
                category,
            ),
        )
        conn.commit()


def _open_store_tables(db_path: Path) -> None:
    """Create the memories/topics + pages tables on *db_path* (empty)."""

    store = RelationalStore(db_path)
    store.close()
    page_store = PageStore(db_path)
    page_store.close()


def _seed_page(
    page_store: PageStore,
    page_key: str,
    *,
    scope_terms: list[str],
    body: str | None = None,
    atom_ids: list[str] | None = None,
    atoms_hash: str = "",
    title: str = "Title",
    routed_ids: list[str] | None = None,
    routed_projects: list[str] | None = None,
    routed_at: str | None = None,
) -> PageRecord:
    """Upsert a page row with the given routing/compile state."""

    page = PageRecord(
        page_key=page_key,
        project="proj",
        title=title,
        summary="" if body is None else "one line",
        body=body,
        atom_ids=atom_ids or [],
        atoms_hash=atoms_hash,
        scope_terms=scope_terms,
        compiler="",
        compiled_at=None,
        routed_ids=routed_ids or [],
        routed_projects=routed_projects or [],
        routed_at=routed_at,
    )
    asyncio.run(page_store.upsert_page(page))
    return page


def _wiki_settings(
    *, enabled: bool = True, active_preset: str = "test"
) -> SimpleNamespace:
    """A settings fake with a configured wiki block (for the wiki cmds)."""

    return SimpleNamespace(
        sync=SimpleNamespace(
            wiki=WikiConfig(enabled=enabled, active_preset=active_preset)
        ),
        wiki_presets={"test": WikiPreset(model_id="test-model")},
        active="fake",
    )


def _patch_wiki_factories(
    monkeypatch: pytest.MonkeyPatch,
    *,
    embedder: object,
    store: object,
    compiler: object,
) -> None:
    """Point the wiki command factories at fakes (no lancedb, no HTTP)."""

    monkeypatch.setattr("mem_cli.cli._build_wiki_embedder", lambda settings: embedder)
    monkeypatch.setattr("mem_cli.cli._build_store", lambda db, dim: (store, None, None))
    monkeypatch.setattr("mem_cli.cli._build_wiki_compiler", lambda preset: compiler)


# ---------------------------------------------------------------------------
# help surface
# ---------------------------------------------------------------------------


def test_wiki_help_lists_every_command() -> None:
    result = runner.invoke(app, ["wiki", "--help"])
    assert result.exit_code == 0
    plain = re.sub(r"\x1b\[[0-9;]*m", "", result.stdout)
    for command in ("propose", "compile", "lint", "list", "show", "drop"):
        assert command in plain


def test_wiki_compile_help_documents_the_shallow_merge_caveat() -> None:
    """compile --help carries the caveat + the one-line fix, verbatim."""

    result = runner.invoke(app, ["wiki", "compile", "--help"])
    assert result.exit_code == 0
    plain = re.sub(r"\x1b\[[0-9;]*m", "", result.stdout)
    assert "no active wiki compiler preset" in plain
    assert "sync.wiki.active_preset: lemonade-qwen4" in plain
    assert "~/.config/mem-core/settings.yaml" in plain


def test_sync_help_documents_with_wiki() -> None:
    result = runner.invoke(app, ["sync", "--help"])
    assert result.exit_code == 0
    plain = re.sub(r"\x1b\[[0-9;]*m", "", result.stdout)
    assert "--with-wiki" in plain


# ---------------------------------------------------------------------------
# wiki compile
# ---------------------------------------------------------------------------


def test_wiki_compile_refuses_when_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """enabled=false without --force: loud typed refusal, no traceback."""

    monkeypatch.setattr(
        "mem_cli.cli.get_settings", lambda: _wiki_settings(enabled=False)
    )
    result = runner.invoke(app, ["wiki", "compile", "--db", str(tmp_path / "t.db")])
    assert result.exit_code == 1
    assert "wiki compiler disabled (sync.wiki.enabled=false)" in result.stderr
    assert "Traceback" not in result.stderr
    assert "Traceback" not in result.stdout


def test_wiki_compile_counts_only_never_page_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The happy path compiles a page but prints counts, never the body."""

    db = tmp_path / "t.db"
    _open_store_tables(db)
    _seed_memory(db, "aa000001", content="deck slides notes decision")
    vec = _FakeVectorIndex()
    vec.set("aa000001", [1.0, 0.0, 0.0])
    page_store = PageStore(db)
    _seed_page(
        page_store,
        "deck",
        scope_terms=["deck"],
        body=None,
        routed_at=None,
    )
    page_store.close()

    embedder = _FakeWikiEmbedder({"deck": [1.0, 0.0, 0.0]})
    _patch_wiki_factories(
        monkeypatch,
        embedder=embedder,
        store=RelationalStore(db, vector_index=vec),
        compiler=FakeWikiCompiler(),
    )
    monkeypatch.setattr(
        "mem_cli.cli.get_settings", lambda: _wiki_settings(enabled=True)
    )

    result = runner.invoke(app, ["wiki", "compile", "--db", str(db), "--force"])
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "compiled=1" in result.stdout
    # Counts only: the compiled body must not leak into stdout.
    reader = PageStore(db)
    try:
        page = asyncio.run(reader.get_page("deck"))
    finally:
        reader.close()
    assert page is not None and page.body is not None
    assert page.body not in result.stdout
    assert "restated atom statement" not in result.stdout


def test_wiki_compile_force_bypasses_disabled_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--force proceeds past the disabled refusal (empty db -> zero counts)."""

    db = tmp_path / "t.db"
    _open_store_tables(db)
    vec = _FakeVectorIndex()
    _patch_wiki_factories(
        monkeypatch,
        embedder=_FakeWikiEmbedder({}),
        store=RelationalStore(db, vector_index=vec),
        compiler=FakeWikiCompiler(),
    )
    monkeypatch.setattr(
        "mem_cli.cli.get_settings", lambda: _wiki_settings(enabled=False)
    )

    result = runner.invoke(app, ["wiki", "compile", "--db", str(db), "--force"])
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "compiled=0" in result.stdout


def test_wiki_compile_no_preset_fails_loudly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Empty active_preset: the shallow-merge caveat error, typed."""

    db = tmp_path / "t.db"
    _open_store_tables(db)
    settings = _wiki_settings(enabled=True, active_preset="")
    monkeypatch.setattr("mem_cli.cli.get_settings", lambda: settings)
    result = runner.invoke(app, ["wiki", "compile", "--db", str(db), "--force"])
    assert result.exit_code == 1
    assert "no active wiki compiler preset" in result.stderr
    assert "sync.wiki.active_preset: lemonade-qwen4" in result.stderr
    assert "Traceback" not in result.stderr


# ---------------------------------------------------------------------------
# wiki lint
# ---------------------------------------------------------------------------


def test_wiki_lint_clean_exits_zero(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    _open_store_tables(db)
    result = runner.invoke(app, ["wiki", "lint", "--db", str(db)])
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "0 error" in result.stdout


def test_wiki_lint_finding_exits_one(tmp_path: Path) -> None:
    """A page citing a forgotten atom is an ERROR finding -> exit 1."""

    db = tmp_path / "t.db"
    _open_store_tables(db)
    page_store = PageStore(db)
    _seed_page(
        page_store,
        "deck",
        scope_terms=["deck", "slides", "notes"],
        body="body",
        atom_ids=["ghost001"],
        routed_projects=["proj"],
        routed_at=_TS,
    )
    page_store.close()
    result = runner.invoke(app, ["wiki", "lint", "--db", str(db)])
    assert result.exit_code == 1
    assert "deck" in result.stdout
    assert "Traceback" not in result.stdout + result.stderr


# ---------------------------------------------------------------------------
# wiki list / show
# ---------------------------------------------------------------------------


def test_wiki_list_renders_the_table(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    _open_store_tables(db)
    _seed_memory(db, "aa000001")
    page_store = PageStore(db)
    _seed_page(
        page_store,
        "deck",
        scope_terms=["deck", "slides", "notes"],
        body="compiled body",
        atom_ids=["aa000001"],
        title="Deck",
        routed_projects=["proj"],
        routed_at=_TS,
    )
    page_store.close()
    result = runner.invoke(app, ["wiki", "list", "--db", str(db)])
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "slug" in result.stdout and "stale" in result.stdout
    assert "deck" in result.stdout and "Deck" in result.stdout


def test_wiki_list_empty_prints_none(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    _open_store_tables(db)
    result = runner.invoke(app, ["wiki", "list", "--db", str(db)])
    assert result.exit_code == 0
    assert "(none)" in result.stdout


def test_wiki_show_prints_body_and_sources(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    _open_store_tables(db)
    page_store = PageStore(db)
    _seed_page(
        page_store,
        "deck",
        scope_terms=["deck", "slides", "notes"],
        body="# Deck\n\ncompiled body here",
        atom_ids=["aa000001bb"],
        title="Deck",
    )
    page_store.close()
    result = runner.invoke(app, ["wiki", "show", "deck", "--db", str(db)])
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "compiled body here" in result.stdout
    assert "aa000001" in result.stdout  # truncated id (first 8 chars)


def test_wiki_show_full_ids(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    _open_store_tables(db)
    page_store = PageStore(db)
    _seed_page(
        page_store,
        "deck",
        scope_terms=["deck", "slides", "notes"],
        body="body",
        atom_ids=["aa000001bb22334455"],
        title="Deck",
    )
    page_store.close()
    result = runner.invoke(app, ["wiki", "show", "deck", "--full-ids", "--db", str(db)])
    assert result.exit_code == 0
    assert "aa000001bb22334455" in result.stdout


def test_wiki_show_section(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    _open_store_tables(db)
    page_store = PageStore(db)
    _seed_page(
        page_store,
        "deck",
        scope_terms=["deck", "slides", "notes"],
        body="# Deck\n\n## Facts\n- fact one\n\n## Sources\n- src",
        atom_ids=["aa000001"],
        title="Deck",
    )
    page_store.close()
    result = runner.invoke(
        app, ["wiki", "show", "deck", "--section", "Facts", "--db", str(db)]
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "fact one" in result.stdout
    assert "src" not in result.stdout  # the Sources section is excluded


def test_wiki_show_missing_page_is_typed_error(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    _open_store_tables(db)
    result = runner.invoke(app, ["wiki", "show", "nope", "--db", str(db)])
    assert result.exit_code == 1
    assert "no such wiki page: nope" in result.stderr
    assert "Traceback" not in result.stderr


def test_wiki_show_null_body_subject_notes_uncompiled(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    _open_store_tables(db)
    page_store = PageStore(db)
    _seed_page(
        page_store,
        "deck",
        scope_terms=["deck", "slides", "notes"],
        body=None,
        atom_ids=["aa000001"],
        title="Deck",
    )
    page_store.close()
    result = runner.invoke(app, ["wiki", "show", "deck", "--db", str(db)])
    assert result.exit_code == 0
    assert "no compiled body" in result.stdout


# ---------------------------------------------------------------------------
# wiki drop
# ---------------------------------------------------------------------------


def test_wiki_drop_refuses_reserved_index(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    _open_store_tables(db)
    result = runner.invoke(app, ["wiki", "drop", "index", "--db", str(db)])
    assert result.exit_code == 1
    assert "reserved wiki index" in result.stderr
    assert "Traceback" not in result.stderr


def test_wiki_drop_deletes_row_and_records_outbox(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    _open_store_tables(db)
    page_store = PageStore(db)
    _seed_page(
        page_store,
        "deck",
        scope_terms=["deck", "slides", "notes"],
        body="body",
        atom_ids=["aa000001"],
        title="Deck",
    )
    page_store.close()

    result = runner.invoke(app, ["wiki", "drop", "deck", "--db", str(db)])
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "dropped: deck" in result.stdout

    # The row is gone ...
    reader = PageStore(db)
    try:
        assert asyncio.run(reader.get_page("deck")) is None
    finally:
        reader.close()
    # ... and a page-delete outbox op was recorded.
    outbox = SQLiteOutbox(f"{db}.outbox.db")
    try:
        rows = asyncio.run(outbox.pending(["proj"]))
    finally:
        outbox.close()
    assert any(row.op == "page-delete" for row in rows)


def test_wiki_drop_absent_key_is_not_an_error(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    _open_store_tables(db)
    result = runner.invoke(app, ["wiki", "drop", "ghost", "--db", str(db)])
    assert result.exit_code == 0
    assert "no such page: ghost" in result.stdout


# ---------------------------------------------------------------------------
# wiki propose
# ---------------------------------------------------------------------------


def test_wiki_propose_injected_proposer_writes_subjects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fake SubjectProposer (W7 port) writes NULL-body subject rows."""

    db = tmp_path / "t.db"
    _open_store_tables(db)
    _seed_memory(db, "aa000001", content="deck decision")
    _seed_memory(db, "aa000002", content="slides notes")

    proposal = SubjectProposal(
        slug="deck",
        title="Deck",
        scope_terms=("deck", "slides", "notes"),
        seed_atom_ids=("aa000001",),
    )
    proposer = FakeSubjectProposer([proposal])
    monkeypatch.setattr(
        "mem_cli.cli._build_wiki_proposer", lambda model_call, settings: proposer
    )
    _patch_wiki_factories(
        monkeypatch,
        embedder=_FakeWikiEmbedder({}),
        store=RelationalStore(db, vector_index=_FakeVectorIndex()),
        compiler=FakeWikiCompiler(),
    )
    monkeypatch.setattr(
        "mem_cli.cli.get_settings", lambda: _wiki_settings(enabled=True)
    )

    result = runner.invoke(app, ["wiki", "propose", "--db", str(db)])
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "written=1" in result.stdout
    assert "deck" in result.stdout and "Deck" in result.stdout
    # The subject is stored as a NULL-body row.
    reader = PageStore(db)
    try:
        page = asyncio.run(reader.get_page("deck"))
    finally:
        reader.close()
    assert page is not None and page.body is None


def test_wiki_propose_production_wires_adapter_and_exits_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unpatched ``_build_wiki_proposer``: the real W12 adapter is built,
    the endpoint answers through a fake transport (no network) and the
    command exits 0 on a temp db (the W12 wave-level gate)."""

    db = tmp_path / "t.db"
    _open_store_tables(db)
    _seed_memory(db, "aa000001", content="deck decision")
    _seed_memory(db, "aa000002", content="slides notes")

    content = json.dumps(
        [
            {
                "slug": "Deck",
                "title": "Deck",
                "scope_terms": ["deck", "slides", "notes"],
                "seed_ids": ["aa000001"],
            },
            {
                "slug": "slides",
                "title": "Slides",
                "scope_terms": ["slides", "notes", "deck"],
                "seed_ids": ["aa000002"],
            },
        ]
    )
    calls: list[httpx.Request] = []
    bodies: list[dict] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {
                    "prompt_tokens": 11,
                    "completion_tokens": 7,
                    "total_tokens": 18,
                },
            },
        )

    transport = httpx.MockTransport(_handler)
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        "mem_core.wiki.propose.httpx.AsyncClient",
        lambda **kwargs: real_client(transport=transport, **kwargs),
    )

    settings = _wiki_settings(enabled=True)
    settings.wiki_presets["test"] = WikiPreset(
        model_id="test-model", base_url="http://localhost:13305/v1"
    )
    monkeypatch.setattr("mem_cli.cli.get_settings", lambda: settings)
    _patch_wiki_factories(
        monkeypatch,
        embedder=_FakeWikiEmbedder({}),
        store=RelationalStore(db, vector_index=_FakeVectorIndex()),
        compiler=FakeWikiCompiler(),
    )

    result = runner.invoke(app, ["wiki", "propose", "--db", str(db)])
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "written=2" in result.stdout
    # Exactly one request, on the propose endpoint, carrying the
    # pinned wiki-propose/1 system prompt.
    assert len(calls) == 1
    assert calls[0].url.path == "/v1/chat/completions"
    assert bodies[0]["messages"][0]["content"] == WIKI_PROPOSE_SYSTEM_PROMPT
    # The two subjects are stored as NULL-body rows with resolved seeds.
    reader = PageStore(db)
    try:
        deck = asyncio.run(reader.get_page("deck"))
        slides = asyncio.run(reader.get_page("slides"))
    finally:
        reader.close()
    assert deck is not None and deck.body is None
    assert deck.atom_ids == ["aa000001"]
    assert slides is not None and slides.body is None


def test_wiki_propose_production_requires_active_preset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unpatched, no active preset: the shallow-merge caveat error, exit 1."""

    db = tmp_path / "t.db"
    _open_store_tables(db)
    settings = _wiki_settings(enabled=True, active_preset="")
    monkeypatch.setattr("mem_cli.cli.get_settings", lambda: settings)
    result = runner.invoke(app, ["wiki", "propose", "--db", str(db)])
    assert result.exit_code == 1
    assert "no active wiki compiler preset" in result.stderr
    assert "sync.wiki.active_preset: lemonade-qwen4" in result.stderr
    assert "Traceback" not in result.stderr


# ---------------------------------------------------------------------------
# sync --with-wiki
# ---------------------------------------------------------------------------


def _sync_settings(remote: Path) -> SimpleNamespace:
    return SimpleNamespace(
        sync=SimpleNamespace(
            clusters={
                "work": ClusterConfig(
                    remote=str(remote), branch="main", projects=["default"]
                )
            },
            outbox_threshold=200,
            source_paths=False,
            judge=SimpleNamespace(enabled=False, active_preset=""),
            wiki=WikiConfig(enabled=True, active_preset="test"),
        ),
        judge_presets={},
        wiki_presets={"test": WikiPreset(model_id="test-model")},
    )


def test_sync_loop_with_wiki_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--loop + --with-wiki is a typed refusal before any work runs."""

    monkeypatch.setattr(
        "mem_cli.cli.get_settings", lambda: _sync_settings(tmp_path / "r.git")
    )
    result = runner.invoke(
        app,
        [
            "sync",
            "work",
            "--loop",
            "--with-wiki",
            "--db",
            str(tmp_path / "t.db"),
            "--provider",
            "fake",
        ],
    )
    assert result.exit_code == 1
    assert "error: --loop cannot be combined with --with-wiki" in result.stderr
    assert "Traceback" not in result.stderr


def test_sync_with_wiki_dry_run_prints_stale_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--dry-run --with-wiki lists the stale pages and writes nothing."""

    db = tmp_path / "t.db"
    _open_store_tables(db)
    page_store = PageStore(db)
    # A page citing a forgotten atom -> stale (missing citation).
    _seed_page(
        page_store,
        "deck",
        scope_terms=["deck", "slides", "notes"],
        body=None,
        atom_ids=["ghost001"],
        routed_projects=["proj"],
        routed_at=_TS,
    )
    page_store.close()

    monkeypatch.setattr(
        "mem_cli.cli.get_settings", lambda: _sync_settings(tmp_path / "r.git")
    )
    monkeypatch.setattr(
        "mem_cli.cli._cluster_checkout", lambda name: tmp_path / "checkout"
    )
    monkeypatch.setattr(
        "mem_cli.cli._build_store", lambda db, dim: (_NoopStore(), None, None)
    )

    async def _fake_cycle(*args: object, **kwargs: object) -> CycleReport:
        return CycleReport(dry_run=True)

    monkeypatch.setattr("mem_cli.cli.run_cycle", _fake_cycle)

    result = runner.invoke(
        app,
        [
            "sync",
            "work",
            "--dry-run",
            "--with-wiki",
            "--db",
            str(db),
            "--provider",
            "fake",
        ],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "wiki (dry-run)" in result.stdout
    assert "deck" in result.stdout

    # Writes nothing: the page is untouched and no outbox row appeared.
    reader = PageStore(db)
    try:
        page = asyncio.run(reader.get_page("deck"))
    finally:
        reader.close()
    assert page is not None and page.body is None
    outbox = SQLiteOutbox(f"{db}.outbox.db")
    try:
        rows = asyncio.run(outbox.pending(["proj"]))
    finally:
        outbox.close()
    assert rows == []


# ---------------------------------------------------------------------------
# coverage: remaining branches + the factory seams
# ---------------------------------------------------------------------------


def test_wiki_compile_with_report_labeled_breakdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--with-report echoes a labeled counts breakdown (still no content)."""

    db = tmp_path / "t.db"
    _open_store_tables(db)
    _patch_wiki_factories(
        monkeypatch,
        embedder=_FakeWikiEmbedder({}),
        store=RelationalStore(db, vector_index=_FakeVectorIndex()),
        compiler=FakeWikiCompiler(),
    )
    monkeypatch.setattr(
        "mem_cli.cli.get_settings", lambda: _wiki_settings(enabled=True)
    )
    result = runner.invoke(
        app, ["wiki", "compile", "--db", str(db), "--force", "--with-report"]
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "wiki compile report" in result.stdout
    assert "pages_compiled:" in result.stdout


def test_wiki_compile_all_and_limit_flags_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--all / --limit map onto the run cap and the command runs."""

    db = tmp_path / "t.db"
    _open_store_tables(db)
    monkeypatch.setattr(
        "mem_cli.cli._build_wiki_embedder", lambda settings: _FakeWikiEmbedder({})
    )
    monkeypatch.setattr(
        "mem_cli.cli._build_store",
        lambda db, dim: (
            RelationalStore(db, vector_index=_FakeVectorIndex()),
            None,
            None,
        ),
    )
    monkeypatch.setattr(
        "mem_cli.cli._build_wiki_compiler", lambda preset: FakeWikiCompiler()
    )
    monkeypatch.setattr(
        "mem_cli.cli.get_settings", lambda: _wiki_settings(enabled=True)
    )
    for extra in (["--all"], ["--limit", "1"]):
        result = runner.invoke(
            app, ["wiki", "compile", "--db", str(db), "--force", *extra]
        )
        assert result.exit_code == 0, result.stdout + result.stderr
        assert "compiled=0" in result.stdout


def test_wiki_compile_closes_vector_and_lexical_indexes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pass teardown closes non-None vector + lexical indexes."""

    db = tmp_path / "t.db"
    _open_store_tables(db)
    vec = _CloseTracker()
    lex = _CloseTracker()
    monkeypatch.setattr(
        "mem_cli.cli._build_wiki_embedder", lambda settings: _FakeWikiEmbedder({})
    )
    monkeypatch.setattr(
        "mem_cli.cli._build_store", lambda db, dim: (RelationalStore(db), vec, lex)
    )
    monkeypatch.setattr(
        "mem_cli.cli._build_wiki_compiler", lambda preset: FakeWikiCompiler()
    )
    monkeypatch.setattr(
        "mem_cli.cli.get_settings", lambda: _wiki_settings(enabled=True)
    )
    result = runner.invoke(app, ["wiki", "compile", "--db", str(db), "--force"])
    assert result.exit_code == 0, result.stdout + result.stderr
    assert vec.closed and lex.closed


def test_wiki_lint_embed_check_builds_embedder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--embed-check builds the routing embedder and runs the reachability check."""

    db = tmp_path / "t.db"
    _open_store_tables(db)
    monkeypatch.setattr(
        "mem_cli.cli._build_wiki_embedder", lambda settings: _FakeWikiEmbedder({})
    )
    monkeypatch.setattr(
        "mem_cli.cli.get_settings", lambda: _wiki_settings(enabled=True)
    )
    result = runner.invoke(app, ["wiki", "lint", "--db", str(db), "--embed-check"])
    assert result.exit_code == 0, result.stdout + result.stderr


def test_wiki_show_section_not_found_is_typed_error(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    _open_store_tables(db)
    page_store = PageStore(db)
    _seed_page(
        page_store,
        "deck",
        scope_terms=["deck", "slides", "notes"],
        body="# Deck\n\n## Facts\n- fact one",
        atom_ids=["aa000001"],
        title="Deck",
    )
    page_store.close()
    result = runner.invoke(
        app, ["wiki", "show", "deck", "--section", "Nope", "--db", str(db)]
    )
    assert result.exit_code == 1
    assert "section not found: Nope" in result.stderr
    assert "Traceback" not in result.stderr


def test_wiki_show_section_on_null_body_is_typed_error(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    _open_store_tables(db)
    page_store = PageStore(db)
    _seed_page(
        page_store,
        "deck",
        scope_terms=["deck", "slides", "notes"],
        body=None,
        atom_ids=["aa000001"],
        title="Deck",
    )
    page_store.close()
    result = runner.invoke(
        app, ["wiki", "show", "deck", "--section", "Facts", "--db", str(db)]
    )
    assert result.exit_code == 1
    assert "no compiled body" in result.stderr
    assert "Traceback" not in result.stderr


def test_wiki_propose_rejected_subject_prints_no_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An invalid proposal is rejected; no NULL-body rows -> no table."""

    db = tmp_path / "t.db"
    _open_store_tables(db)
    _seed_memory(db, "aa000001")
    proposal = SubjectProposal(
        slug="BAD SLUG",
        title="Deck",
        scope_terms=("deck", "slides", "notes"),
        seed_atom_ids=("aa000001",),
    )
    proposer = FakeSubjectProposer([proposal])
    monkeypatch.setattr(
        "mem_cli.cli._build_wiki_proposer", lambda model_call, settings: proposer
    )
    _patch_wiki_factories(
        monkeypatch,
        embedder=_FakeWikiEmbedder({}),
        store=RelationalStore(db, vector_index=_FakeVectorIndex()),
        compiler=FakeWikiCompiler(),
    )
    monkeypatch.setattr(
        "mem_cli.cli.get_settings", lambda: _wiki_settings(enabled=True)
    )
    result = runner.invoke(app, ["wiki", "propose", "--db", str(db)])
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "rejected=1" in result.stdout
    assert "written=0" in result.stdout
    assert "slug" not in result.stdout  # no table when nothing was written


def test_sync_with_wiki_dry_run_no_stale_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--dry-run --with-wiki on a page-less db prints the no-stale line."""

    db = tmp_path / "t.db"
    _open_store_tables(db)
    monkeypatch.setattr(
        "mem_cli.cli.get_settings", lambda: _sync_settings(tmp_path / "r.git")
    )
    monkeypatch.setattr(
        "mem_cli.cli._cluster_checkout", lambda name: tmp_path / "checkout"
    )
    monkeypatch.setattr(
        "mem_cli.cli._build_store", lambda db, dim: (_NoopStore(), None, None)
    )

    async def _fake_cycle(*args: object, **kwargs: object) -> CycleReport:
        return CycleReport(dry_run=True)

    monkeypatch.setattr("mem_cli.cli.run_cycle", _fake_cycle)
    result = runner.invoke(
        app,
        [
            "sync",
            "work",
            "--dry-run",
            "--with-wiki",
            "--db",
            str(db),
            "--provider",
            "fake",
        ],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "no stale pages" in result.stdout


def test_sync_with_wiki_enabled_compiles_before_cycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enabled --with-wiki runs the compile pass, then the normal cycle."""

    db = tmp_path / "t.db"
    _open_store_tables(db)
    store = RelationalStore(db)
    monkeypatch.setattr(
        "mem_cli.cli.get_settings", lambda: _sync_settings(tmp_path / "r.git")
    )
    monkeypatch.setattr(
        "mem_cli.cli._cluster_checkout", lambda name: tmp_path / "checkout"
    )
    monkeypatch.setattr("mem_cli.cli._build_store", lambda db, dim: (store, None, None))
    monkeypatch.setattr(
        "mem_cli.cli._build_wiki_compiler", lambda preset: FakeWikiCompiler()
    )

    async def _fake_cycle(*args: object, **kwargs: object) -> CycleReport:
        return CycleReport(dry_run=True)

    monkeypatch.setattr("mem_cli.cli.run_cycle", _fake_cycle)
    result = runner.invoke(
        app,
        ["sync", "work", "--with-wiki", "--db", str(db), "--provider", "fake"],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "wiki compile:" in result.stdout  # the compile pass ran first
    assert "compiled=0" in result.stdout


def test_build_wiki_embedder_uses_the_active_preset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The routing embedder factory builds the active embedding preset."""

    calls: list[object] = []

    def fake_build(preset: object) -> object:
        calls.append(preset)
        return object()

    monkeypatch.setattr("mem_cli.cli.build_embedding_provider", fake_build)
    preset = object()
    embedder = cli_module._build_wiki_embedder(SimpleNamespace(active=preset))
    assert calls == [preset]  # settings.active is forwarded to the factory
    assert embedder is not None


def test_build_wiki_compiler_constructs_the_openai_adapter() -> None:
    """The compiler factory builds the W8 OpenAI adapter (lazy client)."""

    from mem_core.wiki.openai_compiler import WikiOpenAICompiler

    preset = WikiPreset(model_id="test-model", base_url="http://localhost:13305/v1")
    compiler = cli_module._build_wiki_compiler(preset)
    assert isinstance(compiler, WikiOpenAICompiler)


def test_wiki_compile_unknown_preset_lists_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A preset key absent from wiki_presets is a typed, listed error."""

    db = tmp_path / "t.db"
    _open_store_tables(db)
    settings = _wiki_settings(enabled=True, active_preset="nonexistent")
    monkeypatch.setattr("mem_cli.cli.get_settings", lambda: settings)
    result = runner.invoke(app, ["wiki", "compile", "--db", str(db), "--force"])
    assert result.exit_code == 1
    assert "unknown wiki preset: 'nonexistent'" in result.stderr
    assert "test" in result.stderr  # the configured keys are listed
    assert "Traceback" not in result.stderr


def test_sync_with_wiki_disabled_skips_quietly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enabled=false + --with-wiki warns and skips the pass (no crash)."""

    db = tmp_path / "t.db"
    _open_store_tables(db)
    settings = _sync_settings(tmp_path / "r.git")
    settings.sync.wiki = WikiConfig(enabled=False)
    monkeypatch.setattr("mem_cli.cli.get_settings", lambda: settings)
    monkeypatch.setattr(
        "mem_cli.cli._cluster_checkout", lambda name: tmp_path / "checkout"
    )
    monkeypatch.setattr(
        "mem_cli.cli._build_store", lambda db, dim: (_NoopStore(), None, None)
    )

    async def _fake_cycle(*args: object, **kwargs: object) -> CycleReport:
        return CycleReport(dry_run=True)

    monkeypatch.setattr("mem_cli.cli.run_cycle", _fake_cycle)
    result = runner.invoke(
        app,
        ["sync", "work", "--with-wiki", "--db", str(db), "--provider", "fake"],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "wiki compile:" not in result.stdout  # the pass was skipped
    assert "Traceback" not in result.stderr


def test_sync_with_wiki_bad_preset_skips_quietly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unresolvable preset under --with-wiki warns and skips (no crash)."""

    db = tmp_path / "t.db"
    _open_store_tables(db)
    settings = _sync_settings(tmp_path / "r.git")
    settings.sync.wiki = WikiConfig(enabled=True, active_preset="nonexistent")
    monkeypatch.setattr("mem_cli.cli.get_settings", lambda: settings)
    monkeypatch.setattr(
        "mem_cli.cli._cluster_checkout", lambda name: tmp_path / "checkout"
    )
    monkeypatch.setattr(
        "mem_cli.cli._build_store", lambda db, dim: (_NoopStore(), None, None)
    )

    async def _fake_cycle(*args: object, **kwargs: object) -> CycleReport:
        return CycleReport(dry_run=True)

    monkeypatch.setattr("mem_cli.cli.run_cycle", _fake_cycle)
    result = runner.invoke(
        app,
        ["sync", "work", "--with-wiki", "--db", str(db), "--provider", "fake"],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "wiki compile:" not in result.stdout  # the pass was skipped
    assert "Traceback" not in result.stderr
