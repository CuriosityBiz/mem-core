"""Tests for the cluster plan layer's wiki page changes — plan §2.4, segment W4.

Covers, per the segment brief:

- a page row becomes a PageFileChange WRITE at ``_wiki/<key>.md``, with
  the codec's exact bytes on disk
- a second compile REPLACEs at the same path
- a page-delete row becomes REMOVE (and removing an absent file is a
  skip)
- identical bytes produce no change (the ``apply_plan`` skip)
- a page path outside ``_wiki`` is refused before any write — including
  in a mixed plan, where nothing changes at all
- a memory-named path under ``_wiki`` is refused (the reserved root is
  page-only)
- the plan dispatch is type-disjoint: a page path never runs the memory
  shape check and back, and memory rows keep today's behaviour (the
  stray discipline for memory rows lives in the push plan build, W5)
- a mixed plan (memory + page + index) applies atomically
- ``scan`` still ignores page files (design §2.4: scan unchanged)
- a page row survives a temp-store round trip and plans from it

Every test runs on a temporary checkout and, where a store appears, a
temporary database; no live store or real cluster checkout is opened.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from mem_core.storage.page_store import PageRecord, PageStore
from mem_core.sync import codec, layout
from mem_core.sync.cluster import (
    ClusterAction,
    ClusterFiles,
    MemoryFileChange,
    PageFileChange,
)
from mem_core.sync.errors import ClusterFormatError

_COMPILE_AT = "2026-12-26T05:10:00+00:00"
_PAGE_PATH = "_wiki/mem-core-deck.md"
_INDEX_PATH = "_wiki/index.md"


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _atom_row(idx: int = 0) -> dict[str, str]:
    return {
        "memory_id": _sha256_hex(f"atom-{idx}"),
        "created_at": "2026-12-23 05:10:00",
        "project": "mem-core",
    }


def _page_row(**overrides: Any) -> dict[str, Any]:
    """A deterministic ``pages`` row (the plan §2.2 shape)."""
    row: dict[str, Any] = {
        "page_key": "mem-core-deck",
        "project": "mem-core",
        "title": "mem-core pitch deck",
        "summary": "How the deck is built.",
        "body": "# deck\n\nSome body text.\n",
        "compiler": "wiki-compile/1+test",
        "compiled_at": _COMPILE_AT,
    }
    row.update(overrides)
    return row


def _index_row(**overrides: Any) -> dict[str, Any]:
    """A deterministic index row — the ``pages`` row shape."""
    row: dict[str, Any] = {
        "page_key": "mem-core-deck",
        "project": "mem-core",
        "title": "mem-core pitch deck",
        "summary": "How the deck is built.",
        "atom_ids": json.dumps([_atom_row(0)["memory_id"]]),
        "compiled_at": _COMPILE_AT,
    }
    row.update(overrides)
    return row


def _page_write(path: str = _PAGE_PATH, **overrides: Any) -> PageFileChange:
    return PageFileChange(
        action=ClusterAction.WRITE,
        path=path,
        page=_page_row(**overrides),
        atom_rows=(_atom_row(0), _atom_row(1)),
    )


def _index_change(*rows: dict[str, Any] | None) -> PageFileChange:
    return PageFileChange(
        action=ClusterAction.REPLACE,
        path=_INDEX_PATH,
        generated=tuple(rows) if rows else (_index_row(),),
    )


def _memory_record(content: str = "a note") -> dict[str, Any]:
    return {
        "type": "memory",
        "key": _sha256_hex(content),
        "content": content,
        "provenance": {},
        "topic": "loci",
        "importance": 1.0,
        "project": "mem-core",
    }


def _memory_write(content: str = "a note") -> MemoryFileChange:
    record = _memory_record(content)
    rel = layout.memory_path(
        topic="loci", category=None, subcategory=None, memory_id=record["key"]
    )
    return MemoryFileChange(ClusterAction.WRITE, rel, record)


def _tree_snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != ".git"
    }


def _mtime_ns(root: Path, rel: str) -> int:
    return (root / rel).stat().st_mtime_ns


# ---------------------------------------------------------------------------
# 1. A page row becomes a WRITE at the canonical path
# ---------------------------------------------------------------------------


class TestPageApply:
    def test_page_row_becomes_write_at_wiki_path(self, tmp_path: Path) -> None:
        files = ClusterFiles(tmp_path)
        change = _page_write()
        result = files.apply_plan([change])
        assert result.written == (_PAGE_PATH,)
        assert result.removed == ()
        data = (tmp_path / _PAGE_PATH).read_bytes()
        assert data == codec.encode_page_file(change.page, change.atom_rows)
        decoded = codec.decode_page_file(data)
        assert decoded.page_key == "mem-core-deck"
        assert decoded.generated is None
        assert decoded.body == _page_row()["body"]

    def test_second_compile_replaces_at_the_same_path(self, tmp_path: Path) -> None:
        files = ClusterFiles(tmp_path)
        files.apply_plan([_page_write()])
        new_body = "# deck\n\nA rewritten body.\n"
        change = PageFileChange(
            action=ClusterAction.REPLACE,
            path=_PAGE_PATH,
            page=_page_row(body=new_body),
            atom_rows=(_atom_row(0), _atom_row(1)),
        )
        result = files.apply_plan([change])
        assert result.written == (_PAGE_PATH,)
        data = (tmp_path / _PAGE_PATH).read_bytes()
        assert data == codec.encode_page_file(change.page, change.atom_rows)
        assert codec.decode_page_file(data).body == new_body

    def test_page_delete_row_becomes_remove(self, tmp_path: Path) -> None:
        files = ClusterFiles(tmp_path)
        files.apply_plan([_page_write()])
        remove = PageFileChange(action=ClusterAction.REMOVE, path=_PAGE_PATH)
        result = files.apply_plan([remove])
        assert result.removed == (_PAGE_PATH,)
        assert not (tmp_path / _PAGE_PATH).exists()
        result = files.apply_plan([remove])
        assert result.removed == ()
        assert result.skipped == (_PAGE_PATH,)

    def test_identical_bytes_produce_no_change(self, tmp_path: Path) -> None:
        files = ClusterFiles(tmp_path)
        plan = [_page_write()]
        files.apply_plan(plan)
        before = _mtime_ns(tmp_path, _PAGE_PATH)
        result = files.apply_plan(plan)
        assert result.written == ()
        assert result.skipped == (_PAGE_PATH,)
        assert _mtime_ns(tmp_path, _PAGE_PATH) == before

    def test_index_change_writes_the_generated_catalog(self, tmp_path: Path) -> None:
        files = ClusterFiles(tmp_path)
        change = _index_change()
        result = files.apply_plan([change])
        assert result.written == (_INDEX_PATH,)
        data = (tmp_path / _INDEX_PATH).read_bytes()
        assert data == codec.encode_page_index_file(change.generated)
        decoded = codec.decode_page_file(data)
        assert decoded.page_key == "index"
        assert decoded.generated == codec.INDEX_GENERATED_MARKER


# ---------------------------------------------------------------------------
# 2. Path shape guards — refused before any write
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_path",
    [
        "_wiki/../topic/x.md",  # traversal
        "topic/x.md",  # missing _wiki root
        "_wiki/x",  # not .md
        "_wiki/sub/x.md",  # three segments
        "_wiki",  # one segment
        "_wiki/CAPITALS.md",  # not a plain slug
        "_wiki/x_y.md",  # underscore
        "_wiki/.md",  # empty slug
        "_wiki/index.md",  # reserved index is not a page
    ],
)
def test_page_path_outside_shape_is_refused_before_any_write(
    tmp_path: Path, bad_path: str
) -> None:
    """A bad page path fails the whole plan; nothing is written."""
    files = ClusterFiles(tmp_path)
    plan = [
        _memory_write(),
        PageFileChange(
            action=ClusterAction.WRITE,
            path=bad_path,
            page=_page_row(),
            atom_rows=(_atom_row(0),),
        ),
    ]
    with pytest.raises(ClusterFormatError):
        files.apply_plan(plan)
    assert _tree_snapshot(tmp_path) == {}


def test_memory_path_under_wiki_is_refused(tmp_path: Path) -> None:
    """The reserved root is page-only: a memory-named path never lands there."""
    files = ClusterFiles(tmp_path)
    record = _memory_record()
    memory_in_wiki = MemoryFileChange(
        ClusterAction.WRITE,
        f"_wiki/{record['key']}.md",
        record,
    )
    with pytest.raises(ClusterFormatError, match="plain slug"):
        files.apply_plan([_memory_write(), memory_in_wiki])
    assert _tree_snapshot(tmp_path) == {}


class TestGeneratedChangeGuards:
    def test_generated_change_must_own_the_index_path(self, tmp_path: Path) -> None:
        files = ClusterFiles(tmp_path)
        change = PageFileChange(
            action=ClusterAction.REPLACE,
            path="_wiki/other.md",
            generated=(_index_row(),),
        )
        with pytest.raises(ClusterFormatError, match="wiki index"):
            files.apply_plan([change])

    def test_generated_change_carries_no_page_or_atom_rows(
        self, tmp_path: Path
    ) -> None:
        files = ClusterFiles(tmp_path)
        with_page = PageFileChange(
            action=ClusterAction.WRITE,
            path=_INDEX_PATH,
            page=_page_row(),
            generated=(_index_row(),),
        )
        with pytest.raises(ClusterFormatError, match="no page row"):
            files.apply_plan([with_page])
        with_atoms = PageFileChange(
            action=ClusterAction.WRITE,
            path=_INDEX_PATH,
            generated=(_index_row(),),
            atom_rows=(_atom_row(0),),
        )
        with pytest.raises(ClusterFormatError, match="no page row"):
            files.apply_plan([with_atoms])

    def test_generated_index_is_never_removed(self, tmp_path: Path) -> None:
        files = ClusterFiles(tmp_path)
        remove = PageFileChange(
            action=ClusterAction.REMOVE,
            path=_INDEX_PATH,
            generated=(_index_row(),),
        )
        with pytest.raises(ClusterFormatError, match="never removed"):
            files.apply_plan([remove])

    def test_page_change_never_targets_the_reserved_index(self, tmp_path: Path) -> None:
        """A REMOVE page change at the index path is refused, not applied."""
        files = ClusterFiles(tmp_path)
        files.apply_plan([_index_change()])
        remove = PageFileChange(action=ClusterAction.REMOVE, path=_INDEX_PATH)
        with pytest.raises(ClusterFormatError, match="reserved"):
            files.apply_plan([remove])
        assert (tmp_path / _INDEX_PATH).exists()

    def test_write_without_page_row_is_refused(self, tmp_path: Path) -> None:
        files = ClusterFiles(tmp_path)
        change = PageFileChange(action=ClusterAction.WRITE, path=_PAGE_PATH)
        with pytest.raises(ClusterFormatError, match="carries no page row"):
            files.apply_plan([change])

    def test_uncompiled_page_has_no_file(self, tmp_path: Path) -> None:
        """A row with ``body=None`` (never compiled) cannot be encoded."""
        files = ClusterFiles(tmp_path)
        change = _page_write(body=None)
        with pytest.raises(ClusterFormatError):
            files.apply_plan([change])
        assert _tree_snapshot(tmp_path) == {}


# ---------------------------------------------------------------------------
# 3. Type-disjoint dispatch
# ---------------------------------------------------------------------------


def test_page_path_never_runs_the_memory_shape_check(tmp_path: Path) -> None:
    """The same path is a valid page change and a refused memory change.

    ``_wiki/mem-core-deck.md`` fails the memory shape check (the folder
    ``_wiki`` is not a plain slug, the file is not ``<64 hex>.md``), yet
    applies as a page change — the dispatch is by type, and the memory
    branch never sees a page path.
    """
    files = ClusterFiles(tmp_path)
    record = _memory_record()
    memory_in_wiki = MemoryFileChange(ClusterAction.WRITE, _PAGE_PATH, record)
    with pytest.raises(ClusterFormatError):
        files.apply_plan([memory_in_wiki])
    result = files.apply_plan([_page_write()])
    assert result.written == (_PAGE_PATH,)


def test_memory_rows_keep_today_behaviour(tmp_path: Path) -> None:
    """A memory change with a malformed path is still refused by the memory gate."""
    files = ClusterFiles(tmp_path)
    bad = MemoryFileChange(ClusterAction.WRITE, "loci/NOTHEX.md", _memory_record())
    with pytest.raises(ClusterFormatError, match="file name"):
        files.apply_plan([_memory_write(), bad])
    assert _tree_snapshot(tmp_path) == {}


# ---------------------------------------------------------------------------
# 4. Mixed plans apply atomically
# ---------------------------------------------------------------------------


def test_mixed_plan_applies_atomically(tmp_path: Path) -> None:
    files = ClusterFiles(tmp_path)
    memory = _memory_write()
    page = _page_write()
    index = _index_change()
    result = files.apply_plan([memory, page, index])
    assert set(result.written) == {
        memory.path,
        _PAGE_PATH,
        _INDEX_PATH,
    }
    assert result.removed == ()
    assert result.skipped == ()
    memory_data = (tmp_path / memory.path).read_bytes()
    assert codec.is_memory_file(memory_data)
    assert codec.decode_memory_file(memory_data).memory_id == _memory_record()["key"]
    page_data = (tmp_path / _PAGE_PATH).read_bytes()
    assert codec.is_page_file(page_data)
    assert codec.decode_page_file(page_data).page_key == "mem-core-deck"
    index_data = (tmp_path / _INDEX_PATH).read_bytes()
    assert codec.decode_page_file(index_data).page_key == "index"
    assert codec.decode_page_file(index_data).generated == codec.INDEX_GENERATED_MARKER
    wiki_files = sorted(p.name for p in (tmp_path / "_wiki").iterdir())
    assert wiki_files == ["index.md", "mem-core-deck.md"]


def test_mixed_plan_with_bad_page_changes_nothing(tmp_path: Path) -> None:
    """A single bad page path refuses the whole plan; nothing is written."""
    files = ClusterFiles(tmp_path)
    plan = [
        _memory_write(),
        _page_write(),
        _index_change(),
        PageFileChange(
            action=ClusterAction.WRITE,
            path="_wiki/../topic/x.md",
            page=_page_row(page_key="x"),
            atom_rows=(),
        ),
    ]
    with pytest.raises(ClusterFormatError):
        files.apply_plan(plan)
    assert _tree_snapshot(tmp_path) == {}


# ---------------------------------------------------------------------------
# 5. scan still ignores page files (design §2.4: scan unchanged)
# ---------------------------------------------------------------------------


def test_scan_ignores_page_files(tmp_path: Path) -> None:
    files = ClusterFiles(tmp_path)
    files.apply_plan([_page_write(), _index_change()])
    assert files.scan().by_id == {}
    assert files.scan().misplaced == ()
    assert files.scan().skipped == ()


# ---------------------------------------------------------------------------
# 6. A page row from a temp store round trip plans and applies
# ---------------------------------------------------------------------------


def test_page_row_from_temp_store_plans_and_applies(tmp_path: Path) -> None:
    db_path = tmp_path / "pages.db"
    store = PageStore(db_path)
    try:
        record = PageRecord(
            page_key="deck",
            project="proj",
            title="Deck",
            summary="one line",
            body="# deck\n- fact [a1]",
            atom_ids=["a1"],
            atoms_hash=_sha256_hex("a1"),
            scope_terms=["deck"],
            compiler="wiki-compile/1+fake",
            compiled_at=_COMPILE_AT,
        )
        asyncio.run(store.upsert_page(record))
        got = asyncio.run(store.get_page("deck"))
        assert got == record
        row = dataclasses.asdict(got)
    finally:
        store.close()
    change = PageFileChange(
        action=ClusterAction.WRITE,
        path="_wiki/deck.md",
        page=row,
        atom_rows=(_atom_row(0),),
    )
    files = ClusterFiles(tmp_path)
    result = files.apply_plan([change])
    assert result.written == ("_wiki/deck.md",)
    decoded = codec.decode_page_file((tmp_path / "_wiki" / "deck.md").read_bytes())
    assert decoded.page_key == "deck"
    assert decoded.body == record.body
