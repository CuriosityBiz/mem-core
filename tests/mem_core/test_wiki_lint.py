"""Tests for :mod:`mem_core.wiki.lint` (wiki plan §5.3, segment W9).

Deterministic fixtures only (fixed clock, fake embedder, no RNG).
Every test uses a temporary database and a temporary checkout — never
the canonical store.  Each lint check carries one passing and one
failing fixture, plus the report-discipline gates: the embed-check
flag-off path makes zero embedding calls, and a pristine store with
zero pages returns zero findings without error.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import sqlite3
from collections.abc import Coroutine, Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from mem_core.storage.page_store import PageRecord, PageStore
from mem_core.storage.relational_store import RelationalStore
from mem_core.types import Hit, Memory, Scope
from mem_core.wiki.lint import (
    CHECK_BROKEN_LINK,
    CHECK_DANGLING_CITATION,
    CHECK_EMBED_SUMMARY,
    CHECK_MISSING_ATOM,
    CHECK_STALE_PAGE,
    CHECK_UNSUPPORTED_LITERAL,
    SEVERITY_ERROR,
    SEVERITY_WARN,
    LintReport,
    WikiLintError,
    _atom_file_index,
    _cited_tokens,
    _cosine,
    _resolve_bullet_citations,
    lint_wiki,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_EPOCH = "2026-12-01T00:00:00+00:00"
_LATER = "2026-12-02T00:00:00+00:00"
_FRESH = "2026-12-26T00:00:00+00:00"


def _mid(name: str) -> str:
    """A deterministic 64-hex memory id from a name."""

    return hashlib.sha256(name.encode("utf-8")).hexdigest()


class _UnusedVectorIndex:
    """VectorIndex-port stub — lint never searches vectors."""

    async def search(
        self,
        query_embedding: list[float],
        *,
        k: int = 10,
        scope: Scope | None = None,
    ) -> list[Hit]:
        raise AssertionError("lint must not search vectors")

    async def remove(self, memory_id: str) -> None:
        raise AssertionError("lint must not touch the vector index")


class _ExplodingEmbedder:
    """QueryEmbedder fake that fails the test if ANY call lands."""

    def __init__(self) -> None:
        self.calls = 0

    async def embed_query(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        raise AssertionError("embed_check off must make zero embedding calls")


class _TableEmbedder:
    """QueryEmbedder fake: a fixed vector per text; counts calls."""

    def __init__(self, table: dict[str, list[float]]) -> None:
        self._table = table
        self.calls = 0

    async def embed_query(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._table[text] for text in texts]


@dataclass
class _Env:
    db_path: Path
    page_store: PageStore
    atom_store: RelationalStore

    def close(self) -> None:
        self.page_store.close()
        self.atom_store.close()


@contextlib.contextmanager
def _env(tmp_path: Path) -> Iterator[_Env]:
    """Open PageStore + RelationalStore on ONE temp database file."""

    db_path = tmp_path / "store.db"
    page_store = PageStore(db_path)
    atom_store = RelationalStore(db_path, vector_index=_UnusedVectorIndex())
    try:
        yield _Env(db_path=db_path, page_store=page_store, atom_store=atom_store)
    finally:
        page_store.close()
        atom_store.close()


def _seed_memory(
    db_path: Path,
    memory_id: str,
    *,
    project: str = "proj",
    topic_id: str = "t1",
    content: str | None = None,
    created_at: str = _EPOCH,
    category: str | None = None,
) -> None:
    """Insert one memories row (and its topic) with controlled fields."""

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO topics "
            "(topic_id, project, name, category, sub_category, created_at) "
            "VALUES (?, ?, ?, NULL, NULL, ?)",
            (topic_id, project, f"Topic {topic_id}", _EPOCH),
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


def _seed_page(
    page_store: PageStore,
    page_key: str,
    *,
    body: str | None = None,
    atom_ids: list[str] | None = None,
    routed_ids: list[str] | None = None,
    routed_projects: list[str] | None = None,
    routed_at: str | None = None,
    summary: str = "one line",
    title: str = "Title",
) -> PageRecord:
    """Upsert a page row with the given compile/routing state."""

    page = PageRecord(
        page_key=page_key,
        project="proj",
        title=title,
        summary=summary,
        body=body,
        atom_ids=atom_ids or [],
        atoms_hash="",
        scope_terms=["term"],
        compiler="wiki-compile/1",
        compiled_at=_EPOCH if body is not None else None,
        routed_ids=routed_ids or [],
        routed_projects=routed_projects or [],
        routed_at=routed_at,
    )
    asyncio.run(page_store.upsert_page(page))
    return page


def _run[T](coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


# ---------------------------------------------------------------------------
# Check 1 — dangling citation
# ---------------------------------------------------------------------------


def test_dangling_citation_passing_fixture(tmp_path: Path) -> None:
    """A body citing a stored atom's prefix: zero dangling findings."""

    atom = _mid("atom-one")
    with _env(tmp_path) as env:
        _seed_memory(env.db_path, atom, content="states a fact")
        _seed_page(
            env.page_store,
            "good-page",
            body=f"# Title\nsummary\n## H\n- a fact [note] [{atom[:8]}]\n",
            atom_ids=[atom],
            routed_ids=[atom],
            routed_at=_FRESH,
        )
        report = _run(lint_wiki(env.page_store, env.atom_store))
    assert [f for f in report.findings if f.check == CHECK_DANGLING_CITATION] == []
    assert report.errors == 0


def test_dangling_citation_failing_fixture(tmp_path: Path) -> None:
    """A body citing an 8-hex prefix no atom file matches: one ERROR.

    The finding carries the page key and the missing prefix; the same
    prefix cited on two bullets is reported once per page.
    """

    atom = _mid("atom-one")
    with _env(tmp_path) as env:
        _seed_memory(env.db_path, atom, content="states a fact")
        _seed_page(
            env.page_store,
            "bad-page",
            body=(
                "# Title\nsummary\n## H\n"
                f"- first [{atom[:8]}] [deadbeef]\n"
                "- again [deadbeef]\n"
            ),
            atom_ids=[atom],
            routed_ids=[atom],
            routed_at=_FRESH,
        )
        report = _run(lint_wiki(env.page_store, env.atom_store))
    dangling = [f for f in report.findings if f.check == CHECK_DANGLING_CITATION]
    assert len(dangling) == 1
    assert dangling[0].severity == SEVERITY_ERROR
    assert dangling[0].page_key == "bad-page"
    assert "deadbeef" in dangling[0].detail


# ---------------------------------------------------------------------------
# Check 2 — missing atom
# ---------------------------------------------------------------------------


def test_missing_atom_passing_fixture(tmp_path: Path) -> None:
    """Every cited id stored: zero missing-atom findings."""

    atom = _mid("atom-one")
    with _env(tmp_path) as env:
        _seed_memory(env.db_path, atom)
        _seed_page(
            env.page_store,
            "page",
            body=None,
            atom_ids=[atom],
            routed_ids=[atom],
            routed_at=_FRESH,
        )
        report = _run(lint_wiki(env.page_store, env.atom_store))
    assert [f for f in report.findings if f.check == CHECK_MISSING_ATOM] == []


def test_missing_atom_failing_fixture(tmp_path: Path) -> None:
    """atom_ids holds an id the store no longer knows: one ERROR.

    A body-less (proposed) row still reports it — the citation exists
    in atom_ids either way.
    """

    stored = _mid("atom-one")
    gone = _mid("atom-gone")
    with _env(tmp_path) as env:
        _seed_memory(env.db_path, stored)
        _seed_page(
            env.page_store,
            "page",
            body=None,
            atom_ids=[stored, gone],
            routed_ids=[stored],
            routed_at=_FRESH,
        )
        report = _run(lint_wiki(env.page_store, env.atom_store))
    missing = [f for f in report.findings if f.check == CHECK_MISSING_ATOM]
    assert len(missing) == 1
    assert missing[0].severity == SEVERITY_ERROR
    assert missing[0].page_key == "page"
    assert gone in missing[0].detail


# ---------------------------------------------------------------------------
# Check 3 — stale pages (page_status, new-atom count)
# ---------------------------------------------------------------------------


def test_stale_page_warns_with_new_atom_count(tmp_path: Path) -> None:
    """An atom created after routed_at in a routed project: one WARN."""

    atom = _mid("atom-old")
    newer = _mid("atom-new")
    with _env(tmp_path) as env:
        _seed_memory(env.db_path, atom, created_at=_EPOCH)
        _seed_memory(env.db_path, newer, created_at=_LATER)
        _seed_page(
            env.page_store,
            "page",
            body=None,
            atom_ids=[atom],
            routed_ids=[atom],
            routed_projects=["proj"],
            routed_at=_EPOCH,
        )
        report = _run(lint_wiki(env.page_store, env.atom_store))
    stale = [f for f in report.findings if f.check == CHECK_STALE_PAGE]
    assert len(stale) == 1
    assert stale[0].severity == SEVERITY_WARN
    assert stale[0].page_key == "page"
    assert "1 atom(s) created since routing" in stale[0].detail


def test_fresh_page_no_stale_warning(tmp_path: Path) -> None:
    """routed_at at/after every atom in the routed projects: no WARN."""

    atom = _mid("atom-old")
    with _env(tmp_path) as env:
        _seed_memory(env.db_path, atom, created_at=_EPOCH)
        _seed_page(
            env.page_store,
            "page",
            body=None,
            atom_ids=[atom],
            routed_ids=[atom],
            routed_projects=["proj"],
            routed_at=_FRESH,
        )
        report = _run(lint_wiki(env.page_store, env.atom_store))
    assert [f for f in report.findings if f.check == CHECK_STALE_PAGE] == []


# ---------------------------------------------------------------------------
# Check 4 — broken relative links (checkout only)
# ---------------------------------------------------------------------------


def _checkout_with_page_file(tmp_path: Path) -> Path:
    checkout = tmp_path / "checkout"
    (checkout / "_wiki").mkdir(parents=True)
    (checkout / "_wiki" / "real-page.md").write_text("# real\n")
    return checkout


def test_broken_link_passing_fixture(tmp_path: Path) -> None:
    """A resolvable relative link — plus external/anchor/absolute skips."""

    atom = _mid("atom-one")
    checkout = _checkout_with_page_file(tmp_path)
    with _env(tmp_path) as env:
        _seed_memory(env.db_path, atom)
        _seed_page(
            env.page_store,
            "page",
            body=(
                "# Title\nsummary\n## H\n"
                f"- see [other](real-page.md) [web](https://example.com/x) "
                f"[top](#sec) [abs](/etc/passwd) [{atom[:8]}]\n"
            ),
            atom_ids=[atom],
            routed_ids=[atom],
            routed_at=_FRESH,
        )
        report = _run(lint_wiki(env.page_store, env.atom_store, checkout_root=checkout))
        # No checkout: the link check is skipped, the report stays clean.
        report2 = _run(lint_wiki(env.page_store, env.atom_store))
    assert [f for f in report.findings if f.check == CHECK_BROKEN_LINK] == []
    assert report2.findings == ()


def test_broken_link_failing_fixture(tmp_path: Path) -> None:
    """A relative link target missing from the checkout: one ERROR."""

    atom = _mid("atom-one")
    checkout = _checkout_with_page_file(tmp_path)
    with _env(tmp_path) as env:
        _seed_memory(env.db_path, atom)
        _seed_page(
            env.page_store,
            "page",
            body=(
                f"# Title\nsummary\n## H\n- see [gone](missing-page.md) [{atom[:8]}]\n"
            ),
            atom_ids=[atom],
            routed_ids=[atom],
            routed_at=_FRESH,
        )
        report = _run(lint_wiki(env.page_store, env.atom_store, checkout_root=checkout))
    links = [f for f in report.findings if f.check == CHECK_BROKEN_LINK]
    assert len(links) == 1
    assert links[0].severity == SEVERITY_ERROR
    assert links[0].page_key == "page"
    assert "line 4" in links[0].detail
    assert "missing-page.md" in links[0].detail


# ---------------------------------------------------------------------------
# Check 5 — unsupported literals (dates before numbers)
# ---------------------------------------------------------------------------


def test_literal_grounding_passing_fixture(tmp_path: Path) -> None:
    """Numbers and dates present in the cited atom: zero findings."""

    atom = _mid("atom-one")
    content = "measured 1280px and 390px on 2026-12-23 in the browser"
    with _env(tmp_path) as env:
        _seed_memory(env.db_path, atom, content=content)
        _seed_page(
            env.page_store,
            "page",
            body=(
                "# Title\nsummary\n## H\n"
                f"- renders at 1280px and 390px since 2026-12-23 [{atom[:8]}]\n"
            ),
            atom_ids=[atom],
            routed_ids=[atom],
            routed_at=_FRESH,
        )
        report = _run(lint_wiki(env.page_store, env.atom_store))
    assert [f for f in report.findings if f.check == CHECK_UNSUPPORTED_LITERAL] == []


def test_literal_grounding_failing_fixture(tmp_path: Path) -> None:
    """An ungrounded date and number: findings with line numbers, the
    date named before the numbers it contains."""

    atom = _mid("atom-one")
    content = "measured 1280px on 2026-12-23"
    with _env(tmp_path) as env:
        _seed_memory(env.db_path, atom, content=content)
        _seed_page(
            env.page_store,
            "page",
            body=(
                "# Title\nsummary\n## H\n"
                f"- renders at 9999px on 2026-12-24 [{atom[:8]}]\n"
            ),
            atom_ids=[atom],
            routed_ids=[atom],
            routed_at=_FRESH,
        )
        report = _run(lint_wiki(env.page_store, env.atom_store))
    literals = [f for f in report.findings if f.check == CHECK_UNSUPPORTED_LITERAL]
    assert literals, "expected ungrounded-literal findings"
    assert all(f.severity == SEVERITY_ERROR for f in literals)
    assert all("line 4" in f.detail for f in literals)
    # Dates before numbers: the date finding leads the bullet's findings.
    assert "date '2026-12-24'" in literals[0].detail
    assert any("number '9999'" in f.detail for f in literals)
    # The date's own digit runs (2026, 12) are grounded by the atom;
    # only the truly absent literals are reported.
    assert not any("'2026'" in f.detail for f in literals)


# ---------------------------------------------------------------------------
# Check 6 — embed-check flag (default off: zero embedding calls)
# ---------------------------------------------------------------------------


def test_embed_check_default_off_makes_zero_calls(tmp_path: Path) -> None:
    """Default flags: the embedder is never called, no embed findings."""

    atom = _mid("atom-one")
    embedder = _ExplodingEmbedder()
    with _env(tmp_path) as env:
        _seed_memory(env.db_path, atom)
        _seed_page(
            env.page_store,
            "page",
            body=f"# Title\nunrelated summary\n## H\n- fact [{atom[:8]}]\n",
            atom_ids=[atom],
            routed_ids=[atom],
            routed_at=_FRESH,
        )
        report = _run(lint_wiki(env.page_store, env.atom_store, embedder=embedder))
    assert embedder.calls == 0
    assert [f for f in report.findings if f.check == CHECK_EMBED_SUMMARY] == []
    # Flag on without an embedder: typed error, not a crash.
    with pytest.raises(WikiLintError):
        _run(lint_wiki(env.page_store, env.atom_store, embed_check=True))


def test_embed_check_flag_on_warns_and_passes(tmp_path: Path) -> None:
    """Flag on: cosine below the floor WARNs; at/above it stays clean.

    Also covers the zero-vector cosine branch: a zero summary vector
    cosines 0.0 and WARNs like any other sub-floor page.
    """

    atom_warn = _mid("atom-warn")
    atom_pass = _mid("atom-pass")
    atom_zero = _mid("atom-zero")
    with _env(tmp_path) as env:
        _seed_memory(env.db_path, atom_warn, content="gamma delta")
        _seed_memory(env.db_path, atom_pass, content="gamma summary")
        _seed_memory(env.db_path, atom_zero, content="gamma zero")
        _seed_page(
            env.page_store,
            "warn-page",
            body=f"# Title\nalpha summary\n## H\n- fact [{atom_warn[:8]}]\n",
            atom_ids=[atom_warn],
            routed_ids=[atom_warn],
            routed_at=_FRESH,
            summary="alpha summary",
        )
        _seed_page(
            env.page_store,
            "pass-page",
            body=f"# Title\ngamma summary\n## H\n- fact [{atom_pass[:8]}]\n",
            atom_ids=[atom_pass],
            routed_ids=[atom_pass],
            routed_at=_FRESH,
            summary="gamma summary",
        )
        _seed_page(
            env.page_store,
            "zero-page",
            body=f"# Title\nzero summary\n## H\n- fact [{atom_zero[:8]}]\n",
            atom_ids=[atom_zero],
            routed_ids=[atom_zero],
            routed_at=_FRESH,
            summary="zero summary",
        )
        embedder = _TableEmbedder(
            {
                "alpha summary": [1.0, 0.0],
                "gamma delta": [0.0, 1.0],
                "gamma summary": [1.0, 0.0],
                "zero summary": [0.0, 0.0],
                "gamma zero": [1.0, 0.0],
            }
        )
        report = _run(
            lint_wiki(
                env.page_store,
                env.atom_store,
                embed_check=True,
                embedder=embedder,
            )
        )
    # Two batch calls per run: summaries, then distinct cited atoms.
    assert embedder.calls == 2
    embed = {f.page_key: f for f in report.findings if f.check == CHECK_EMBED_SUMMARY}
    assert set(embed) == {"warn-page", "zero-page"}
    assert all(f.severity == SEVERITY_WARN for f in embed.values())


def test_embed_check_with_no_embeddable_page_makes_no_calls(tmp_path: Path) -> None:
    """A body-less row grounds nothing: flag on still makes zero calls."""

    atom = _mid("atom-one")
    embedder = _TableEmbedder({})
    with _env(tmp_path) as env:
        _seed_memory(env.db_path, atom)
        _seed_page(
            env.page_store,
            "page",
            body=None,
            atom_ids=[atom],
            routed_ids=[atom],
            routed_at=_FRESH,
        )
        report = _run(
            lint_wiki(
                env.page_store,
                env.atom_store,
                embed_check=True,
                embedder=embedder,
            )
        )
    assert embedder.calls == 0
    assert [f for f in report.findings if f.check == CHECK_EMBED_SUMMARY] == []


# ---------------------------------------------------------------------------
# Check 7 — unassigned atoms (routed_ids union)
# ---------------------------------------------------------------------------


def test_unassigned_atoms_passing_fixture(tmp_path: Path) -> None:
    """Every stored atom routed to some page: empty unassigned list."""

    atom_a = _mid("atom-a")
    atom_b = _mid("atom-b")
    with _env(tmp_path) as env:
        _seed_memory(env.db_path, atom_a)
        _seed_memory(env.db_path, atom_b)
        _seed_page(
            env.page_store,
            "page",
            body=None,
            routed_ids=[atom_a, atom_b],
            routed_at=_FRESH,
        )
        report = _run(lint_wiki(env.page_store, env.atom_store))
    assert report.unassigned_atom_ids == ()


def test_unassigned_atoms_failing_fixture(tmp_path: Path) -> None:
    """An atom in no page's routed_ids: listed, sorted."""

    atom_a = _mid("atom-a")
    atom_b = _mid("atom-b")
    with _env(tmp_path) as env:
        _seed_memory(env.db_path, atom_a)
        _seed_memory(env.db_path, atom_b)
        _seed_page(
            env.page_store,
            "page",
            body=None,
            routed_ids=[atom_a],
            routed_at=_FRESH,
        )
        report = _run(lint_wiki(env.page_store, env.atom_store))
    assert report.unassigned_atom_ids == (atom_b,)
    assert f"unassigned atoms: {atom_b[:8]}" in report.render()


# ---------------------------------------------------------------------------
# Check 8 — report discipline + pristine store
# ---------------------------------------------------------------------------


def test_report_never_contains_page_content(tmp_path: Path) -> None:
    """render() carries counts, page keys and findings — never body text."""

    atom = _mid("atom-one")
    secret = "TOP-SECRET-PHRASE-ZEBRAFISH"
    with _env(tmp_path) as env:
        _seed_memory(env.db_path, atom, content="plain")
        _seed_page(
            env.page_store,
            "leaky-page",
            body=f"# Title\nsummary\n## H\n- {secret} [deadbeef]\n",
            atom_ids=[atom],
            routed_ids=[atom],
            routed_at=_FRESH,
        )
        report = _run(lint_wiki(env.page_store, env.atom_store))
    rendered = report.render()
    assert secret not in rendered
    assert "leaky-page" in rendered
    assert "1 error(s)" in rendered


def test_pristine_store_zero_findings_without_error(tmp_path: Path) -> None:
    """No pages, no atoms: zero findings, zero counts, clean render."""

    with _env(tmp_path) as env:
        report = _run(lint_wiki(env.page_store, env.atom_store))
    assert isinstance(report, LintReport)
    assert report.pages_checked == 0
    assert report.findings == ()
    assert report.unassigned_atom_ids == ()
    assert report.errors == 0
    assert report.warnings == 0
    assert "0 page(s) checked, 0 error(s), 0 warning(s)" in report.render()


# ---------------------------------------------------------------------------
# Helper-level coverage (deterministic, no store)
# ---------------------------------------------------------------------------


def test_atom_file_index_skips_bad_ids_and_unknown_topics() -> None:
    """layout.memory_path drives the index; bad ids skip, unknown
    topics fall back to the topic id as the segment."""

    good = Memory(
        memory_id=_mid("atom-a"),
        project="proj",
        topic_id="t1",
        content="x",
        embedding=None,
        idempotency_key="idem-a",
        embedding_model_id="fake",
    )
    unknown_topic = Memory(
        memory_id=_mid("atom-b"),
        project="proj",
        topic_id="t-missing",
        content="y",
        embedding=None,
        idempotency_key="idem-b",
        embedding_model_id="fake",
    )
    bad_id = Memory(
        memory_id="not-a-hex-id",
        project="proj",
        topic_id="t1",
        content="z",
        embedding=None,
        idempotency_key="idem-c",
        embedding_model_id="fake",
    )
    index = _atom_file_index(
        [good, unknown_topic, bad_id],
        [("t1", "Topic One", "proj", None, None)],
    )
    assert index[good.memory_id] == f"topic-one/{good.memory_id}.md"
    assert index[unknown_topic.memory_id] == f"t-missing/{unknown_topic.memory_id}.md"
    assert bad_id.memory_id not in index


def test_cosine_and_token_helpers() -> None:
    """_cosine zero-vector rule; _cited_tokens dedupes; a prefix
    matching several atoms resolves to all of them, sorted."""

    assert _cosine([0.0, 0.0], [1.0, 0.0]) == 0.0
    assert _cosine([1.0, 0.0], [1.0, 0.0]) == 1.0

    body = "- one [aaaa1111] [bbbb2222]\n- two [aaaa1111] [zz]\n"
    assert _cited_tokens(body) == ["aaaa1111", "bbbb2222"]

    twin_a = Memory(
        memory_id="a" * 64,
        project="p",
        topic_id="t",
        content="ca",
        embedding=None,
        idempotency_key="i1",
        embedding_model_id="fake",
    )
    twin_b = Memory(
        memory_id="a" * 63 + "b",
        project="p",
        topic_id="t",
        content="cb",
        embedding=None,
        idempotency_key="i2",
        embedding_model_id="fake",
    )
    resolved = _resolve_bullet_citations(
        "- x [aaaaaaaa]", {twin_a.memory_id: twin_a, twin_b.memory_id: twin_b}
    )
    assert resolved == [twin_a.memory_id, twin_b.memory_id]
