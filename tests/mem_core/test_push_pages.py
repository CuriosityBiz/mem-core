"""Tests for the wiki-page push wiring (W5 — wiki-layer design §2.4).

Page outbox rows (``page:<page_key>``, ops ``page-upsert`` /
``page-delete``) are consumed ahead of the memory lookup, planned as
:class:`~mem_core.sync.cluster.PageFileChange` at ``_wiki/<page_key>.md``
(WRITE, or REPLACE when the checkout already holds the path), gated by
push-set membership (every cited atom's project in the push set, none
guard-held) and the export guard (the page's own bytes and path),
staged and committed with the memory changes under the unchanged
count-only commit message, and acknowledged after a successful push.
A ``page-delete`` removes the page's path regardless of the stored row.
A held or malformed page row stays pending — never stray-acked — with
the rule name logged by key only, never content.

The generated wiki index (``_wiki/index.md``) is planned as a REPLACE
whenever the plan holds a page change or the catalog bytes differ; the
apply skips identical bytes.  Over the codec cap the catalog is planned
as per-project shards with a thin root in
:attr:`~mem_core.sync.push.PushPlan.index_shards` — the coordinator
decision on the W5 sharded index, with its four conditions: (1) the
same temp+fsync+replace discipline and ``.cluster-tmp-`` sweep, (2) the
export guard over every part's bytes and path, a secret holding the
whole index and reported by part name, (3) determinism — sharding a
pure, clock-free function of the rows, (4) a per-part cap check whose
failure leaves the whole index unplanned, logged by count.

The layout clauses (oversize refusal, page-key/slug round-trip) live
in ``tests/mem_core/test_layout_pages.py``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from mem_core.config import ClusterConfig
from mem_core.storage.outbox_sqlite import SQLiteOutbox
from mem_core.storage.page_store import PageRecord, PageStore
from mem_core.storage.relational_store import RelationalStore
from mem_core.sync import codec
from mem_core.sync import push as push_module
from mem_core.sync.cluster import ClusterAction, ClusterFiles, PageFileChange
from mem_core.sync.git_cluster import GitClusterTransport
from mem_core.sync.push import (
    IndexShard,
    PushPlan,
    _write_index_shards,
    build_plan,
    run_push,
)
from mem_core.types import Memory, OutboxRow

_NEEDS_GIT = pytest.mark.skipif(shutil.which("git") is None, reason="git not available")

_COMPILE_AT = "2026-12-26T05:10:00+00:00"
_TS = "2026-12-18T00:00:00+00:00"
_SECRET = "sk-" + "a1b2c3d4e5f6g7h8i9j0k2l4"


# ---------------------------------------------------------------------------
# Fixtures and helpers (mirroring tests/mem_core/sync/test_push.py)
# ---------------------------------------------------------------------------


def _hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _memory(
    content: str,
    project: str = "p1",
    *,
    memory_id: str | None = None,
    topic_id: str = "t1",
) -> Memory:
    """A store memory with the fixture embedding and provenance shape."""
    mid = memory_id if memory_id is not None else _hash(content)
    return Memory(
        memory_id=mid,
        project=project,
        topic_id=topic_id,
        content=content,
        embedding=[0.1, 0.2, 0.3],
        idempotency_key=mid,
        embedding_model_id="fake-model",
        source_uri="file:///home/alice/notes.md",
    )


def _row(memory_id: str, project: str = "p1", op: str = "upsert") -> OutboxRow:
    return OutboxRow(
        memory_id=memory_id,
        project=project,
        op=op,  # type: ignore[arg-type]
        enqueued_at=_TS,
        updated_at=_TS,
    )


def _page_row(
    key: str,
    project: str = "p1",
    *,
    title: str | None = None,
    summary: str = "",
    body: str | None = "# deck\n- a fact",
    atom_ids: list[str] | str | None = None,
    compiled_at: str | None = _COMPILE_AT,
) -> dict[str, Any]:
    """A page row in the §2.2 shape — what ``dataclasses.asdict`` gives."""
    return {
        "page_key": key,
        "project": project,
        "title": title if title is not None else f"Deck {key}",
        "summary": summary,
        "body": body,
        "compiler": "wiki-compile/1+fake",
        "compiled_at": compiled_at,
        "atom_ids": atom_ids if atom_ids is not None else [],
        "atoms_hash": "",
        "scope_terms": [],
        "imported": False,
        "routed_ids": [],
        "routed_projects": [],
        "routed_at": None,
    }


def _page_plan(
    rows: list[OutboxRow],
    memories: list[Memory],
    pages: list[dict[str, Any]] | None,
    *,
    push: tuple[str, ...] = ("p1", "p2"),
    source_paths: bool = False,
    allow_holdbacks: bool = False,
    existing_page_paths: frozenset[str] = frozenset(),
    current_index_bytes: bytes | None = None,
    existing_index_part_paths: frozenset[str] = frozenset(),
) -> PushPlan:
    return build_plan(
        rows,
        memories,
        [],
        {},
        push_projects=push,
        source_paths=source_paths,
        allow_holdbacks=allow_holdbacks,
        pages=pages,
        existing_page_paths=existing_page_paths,
        current_index_bytes=current_index_bytes,
        existing_index_part_paths=existing_index_part_paths,
    )


def _page_changes(plan: PushPlan) -> list[PageFileChange]:
    """The plan's wiki-page file changes (the generated catalog
    excluded), in plan order."""
    return [
        change
        for change in plan.changes
        if isinstance(change, PageFileChange) and change.generated is None
    ]


def _index_changes(plan: PushPlan) -> list[PageFileChange]:
    """The plan's generated wiki-index changes, in plan order."""
    return [
        change
        for change in plan.changes
        if isinstance(change, PageFileChange) and change.generated is not None
    ]


def _page_ack_ids(plan: PushPlan) -> list[str]:
    """The plan's acknowledged page row ids, in plan order."""
    return [row_id for row_id in plan.ack_ids if row_id.startswith("page:")]


def _store_with(memories: list[Memory]) -> RelationalStore:
    """A store holding *memories*, one topic per project upserted first
    (the schema enforces the topic foreign key)."""
    store = RelationalStore(":memory:")
    for project in sorted({mem.project for mem in memories}):
        asyncio.run(store.upsert_topic(f"t-{project}", project, project.title()))
    for mem in memories:
        asyncio.run(store.append(mem))
    return store


def _git(*args: str, cwd: Path | None = None) -> str:
    """Run a real git command synchronously for fixture setup.

    The output is stripped (ids and names carry no significant
    surrounding whitespace) — for byte-exact comparisons of file
    content use :func:`_git_bytes`.
    """
    result = subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def _git_bytes(*args: str, cwd: Path) -> bytes:
    """Run a real git command, returning its raw stdout bytes — the
    page files end in exactly one newline, and the stripped ``_git``
    output must not be compared byte-for-byte."""
    result = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)
    return result.stdout


def _init_bare_remote(tmp_path: Path) -> Path:
    remote = tmp_path / "remote.git"
    _git("init", "--bare", "-b", "main", str(remote))
    return remote


def _clone_checkout(tmp_path: Path, remote: Path, name: str) -> Path:
    """Clone the remote with a git identity; return the checkout path."""
    checkout = tmp_path / name
    _git("clone", "-q", str(remote), str(checkout))
    _git("-C", str(checkout), "config", "user.email", "t@example.invalid")
    _git("-C", str(checkout), "config", "user.name", "t")
    return checkout


def _commit_and_push(seed: Path, file_name: str) -> str:
    """Write, commit and push one file from the seed; return the commit id."""
    (seed / file_name).write_text(f"{file_name} content\n", encoding="utf-8")
    _git("-C", str(seed), "add", file_name)
    _git("-C", str(seed), "commit", "-m", f"add {file_name}")
    _git("-C", str(seed), "push", "-q", "origin", "HEAD:refs/heads/main")
    return _git("-C", str(seed), "rev-parse", "HEAD")


class _FakeTransport:
    """Scripted ClusterTransport — ``push()`` pops the next result."""

    def __init__(self, push_results: list[bool]) -> None:
        self._results = list(push_results)
        self.push_calls = 0

    async def open(self) -> None:
        return None

    async def fetch_fast_forward(self) -> None:
        return None

    async def changed_paths(self, since: str | None) -> list[tuple[str, str]]:
        return []

    async def push(self) -> bool:
        self.push_calls += 1
        if not self._results:
            raise AssertionError("unexpected push call")
        return self._results.pop(0)


def _cluster_cfg(remote: str, projects: list[str] | None = None) -> ClusterConfig:
    return ClusterConfig(
        remote=remote,
        branch="main",
        projects=projects if projects is not None else ["p1"],
        local_project="local",
    )


def _run_cycle(
    store: RelationalStore,
    outbox: SQLiteOutbox,
    checkout: Path,
    transport: object,
    cluster: ClusterConfig,
    *,
    page_store: PageStore | None = None,
    allow_holdbacks: bool = False,
) -> Any:
    return asyncio.run(
        run_push(
            store,
            outbox,
            ClusterFiles(checkout),
            transport,
            cluster,
            checkout=checkout,
            source_paths=False,
            allow_holdbacks=allow_holdbacks,
            page_store=page_store,
            now="2026-12-18T00:00:00+00:00",
        )
    )


def _page_store_with(
    tmp_path: Path, outbox: SQLiteOutbox, pages: list[PageRecord]
) -> PageStore:
    """A temp PageStore sharing *outbox*, holding *pages*."""
    store = PageStore(tmp_path / "pages.db", outbox=outbox)
    for page in pages:
        asyncio.run(store.upsert_page(page))
    return store


def _page_record(key: str, project: str = "p1", **kwargs: Any) -> PageRecord:
    row = _page_row(key, project, **kwargs)
    return PageRecord(**row)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Page-row planning (build_plan)
# ---------------------------------------------------------------------------


def test_page_row_plans_write_change_and_acks() -> None:
    """A pushable page row becomes a WRITE PageFileChange at the
    canonical path, carries the page row and the derived atom rows, and
    is acknowledged after a successful push."""
    atom = _memory("the atom")
    page = _page_row("deck", atom_ids=[atom.memory_id])
    plan = _page_plan([_row("page:deck", op="page-upsert")], [atom], [page])
    changes = _page_changes(plan)
    assert len(changes) == 1
    change = changes[0]
    assert change.action is ClusterAction.WRITE
    assert change.path == "_wiki/deck.md"
    assert change.page == page
    assert change.atom_rows == (
        {
            "memory_id": atom.memory_id,
            "created_at": atom.created_at,
            "project": atom.project,
        },
    )
    assert _page_ack_ids(plan) == ["page:deck"]
    assert plan.held_page_keys == ()


def test_page_row_at_existing_path_is_replace() -> None:
    """A page change at a path the checkout already holds is planned
    REPLACE (intent only — the apply is the same idempotent replace)."""
    atom = _memory("the atom")
    page = _page_row("deck", atom_ids=[atom.memory_id])
    plan = _page_plan(
        [_row("page:deck", op="page-upsert")],
        [atom],
        [page],
        existing_page_paths=frozenset({"_wiki/deck.md"}),
    )
    (change,) = _page_changes(plan)
    assert change.action is ClusterAction.REPLACE


def test_page_delete_row_removes_path_without_page_row() -> None:
    """Deletion is final: a page-delete row plans a REMOVE of the
    canonical path and acks, even when the page store holds no row."""
    plan = _page_plan([_row("page:deck", op="page-delete")], [], [])
    changes = _page_changes(plan)
    assert len(changes) == 1
    assert changes[0].action is ClusterAction.REMOVE
    assert changes[0].path == "_wiki/deck.md"
    assert changes[0].page is None
    assert _page_ack_ids(plan) == ["page:deck"]


def test_page_citing_atom_outside_push_set_stays_pending() -> None:
    """A page citing an atom whose project is outside the push set is
    held — the row stays pending, the key is reported, nothing is acked
    (design §2.4 — keeps other projects' derived text out)."""
    atom = _memory("foreign atom", project="p2")
    page = _page_row("deck", atom_ids=[atom.memory_id])
    plan = _page_plan(
        [_row("page:deck", op="page-upsert")], [atom], [page], push=("p1",)
    )
    assert _page_changes(plan) == []
    assert plan.held_page_keys == ("deck",)
    assert plan.ack_ids == ()
    assert plan.stray_ids == ()


def test_page_citing_dangling_atom_stays_pending() -> None:
    """A page citing an atom the store does not hold is held (a data
    error — the row stays pending, never stray-acked)."""
    page = _page_row("deck", atom_ids=["f" * 64])
    plan = _page_plan([_row("page:deck", op="page-upsert")], [], [page])
    assert _page_changes(plan) == []
    assert plan.held_page_keys == ("deck",)
    assert plan.ack_ids == ()
    assert plan.stray_ids == ()


def test_missing_page_row_stays_pending_never_stray_acked() -> None:
    """A page row the store cannot resolve is held by key; it never
    reaches the stray branch (a page id is never a memory id)."""
    plan = _page_plan([_row("page:deck", op="page-upsert")], [], [])
    assert _page_changes(plan) == []
    assert plan.held_page_keys == ("deck",)
    assert plan.ack_ids == ()
    assert plan.stray_ids == ()
    assert plan.held_ids == ()


def test_malformed_page_row_stays_pending() -> None:
    """A page id carrying a memory op — or a page op without the id
    prefix — is malformed: held, never stray-acked."""
    plan = _page_plan(
        [_row("page:deck", op="upsert"), _row("deck", op="page-upsert")], [], []
    )
    assert plan.held_page_keys == ("deck",)  # deduplicated, first-seen
    assert plan.ack_ids == ()
    assert plan.stray_ids == ()


def test_secret_in_page_body_holds_page_by_key_only() -> None:
    """A guard-matched page body holds the page: the key is reported,
    no page content travels in the plan, the row stays pending."""
    atom = _memory("the atom")
    page = _page_row("deck", body=f"# deck\n- {_SECRET}", atom_ids=[atom.memory_id])
    plan = _page_plan([_row("page:deck", op="page-upsert")], [atom], [page])
    assert _page_changes(plan) == []
    assert plan.held_page_keys == ("deck",)
    assert _SECRET not in repr(plan)
    assert plan.ack_ids == ()


def test_uncompiled_page_stays_pending() -> None:
    """A page without a body (not compiled) has no file to push: held."""
    atom = _memory("the atom")
    page = _page_row("deck", body=None, atom_ids=[atom.memory_id])
    plan = _page_plan([_row("page:deck", op="page-upsert")], [atom], [page])
    assert plan.held_page_keys == ("deck",)
    assert _page_changes(plan) == []


def test_allow_holdbacks_pushes_guard_held_page() -> None:
    """The override pushes the guard-held page (the user decides)."""
    atom = _memory("the atom")
    page = _page_row("deck", body=f"# deck\n- {_SECRET}", atom_ids=[atom.memory_id])
    plan = _page_plan(
        [_row("page:deck", op="page-upsert")], [atom], [page], allow_holdbacks=True
    )
    changes = _page_changes(plan)
    assert len(changes) == 1
    assert changes[0].path == "_wiki/deck.md"
    assert _page_ack_ids(plan) == ["page:deck"]
    assert plan.held_page_keys == ()


def test_page_body_over_cap_stays_pending() -> None:
    """An over-cap page body is a data error: held by key, row pending."""
    atom = _memory("the atom")
    page = _page_row(
        "deck", body="x" * (codec.MAX_TEXT_BYTES + 1), atom_ids=[atom.memory_id]
    )
    plan = _page_plan([_row("page:deck", op="page-upsert")], [atom], [page])
    assert plan.held_page_keys == ("deck",)
    assert _page_changes(plan) == []
    assert plan.ack_ids == ()


def test_page_atom_ids_json_string_is_cited() -> None:
    """A page whose atom_ids is a JSON string cites the same atoms as
    the list shape (the index encoder's own normalization)."""
    import json

    atom = _memory("the atom")
    page = _page_row("deck", atom_ids=json.dumps([atom.memory_id]))
    plan = _page_plan([_row("page:deck", op="page-upsert")], [atom], [page])
    (change,) = _page_changes(plan)
    assert change.atom_rows[0]["memory_id"] == atom.memory_id


def test_no_page_store_means_no_page_changes_and_no_index() -> None:
    """Without a page store the plan carries no page change and no
    wiki index; a page row then stays pending (unresolvable)."""
    plan = _page_plan([_row("page:deck", op="page-upsert")], [], None)
    assert _page_changes(plan) == []
    assert plan.held_page_keys == ("deck",)
    assert plan.index_shards == ()


def test_plan_without_page_fields_defaults_empty() -> None:
    """A plan built without page inputs carries empty page fields."""
    plan = build_plan([], [], [], {}, push_projects=("p1",), source_paths=False)
    assert plan.held_page_keys == ()
    assert plan.held_index_parts == ()
    assert plan.index_shards == ()


def test_plan_is_deterministic_for_same_inputs() -> None:
    """Two builds from the same inputs are equal — no clock, no order
    drift (the shard and index bytes must be byte-stable)."""
    atom = _memory("the atom")
    page = _page_row("deck", atom_ids=[atom.memory_id])
    rows = [
        _row("page:deck", op="page-upsert"),
        _row(_hash("m1")),
        _row(_hash("m2"), project="p2"),
    ]
    memories = [atom, _memory("m1", project="p1"), _memory("m2", project="p2")]
    first = _page_plan(rows, memories, [page])
    second = _page_plan(rows, memories, [page])
    assert first == second


# ---------------------------------------------------------------------------
# The generated index (build_plan)
# ---------------------------------------------------------------------------


def test_index_planned_replace_when_plan_holds_page_change() -> None:
    """The catalog is planned as REPLACE whenever the plan holds a page
    change — even when the checkout's bytes are identical (the apply
    skips identical bytes)."""
    atom = _memory("the atom")
    page = _page_row("deck", atom_ids=[atom.memory_id])
    current = codec.encode_page_index_file([page])
    plan = _page_plan(
        [_row("page:deck", op="page-upsert")],
        [atom],
        [page],
        current_index_bytes=current,
    )
    generated = _index_changes(plan)
    assert len(generated) == 1
    assert generated[0].action is ClusterAction.REPLACE
    assert generated[0].path == "_wiki/index.md"
    assert generated[0].page is None


def test_index_not_planned_when_bytes_identical_and_no_page_change() -> None:
    """No page change and identical catalog bytes: nothing planned."""
    atom = _memory("the atom")
    page = _page_row("deck", atom_ids=[atom.memory_id])
    current = codec.encode_page_index_file([page])
    plan = _page_plan(
        [_row(_hash("m1"))], [atom, _memory("m1")], [page], current_index_bytes=current
    )
    assert _page_changes(plan) == []
    assert plan.index_shards == ()


def test_index_planned_when_bytes_differ() -> None:
    """No page change but differing catalog bytes: REPLACE planned."""
    atom = _memory("the atom")
    page = _page_row("deck", atom_ids=[atom.memory_id])
    plan = _page_plan(
        [_row(_hash("m1"))], [atom, _memory("m1")], [page], current_index_bytes=b"stale"
    )
    generated = _index_changes(plan)
    assert len(generated) == 1
    assert generated[0].path == "_wiki/index.md"


def test_index_lists_only_pushable_pages() -> None:
    """The catalog carries the pushable rows only — a held page (its
    atom outside the push set) is not listed."""
    foreign = _memory("foreign atom", project="p2")
    own = _memory("own atom", project="p1")
    held = _page_row("held-deck", project="p2", atom_ids=[foreign.memory_id])
    pushable = _page_row("deck", project="p1", atom_ids=[own.memory_id])
    plan = _page_plan(
        [
            _row("page:deck", op="page-upsert"),
            _row("page:held-deck", project="p2", op="page-upsert"),
        ],
        [foreign, own],
        [held, pushable],
        push=("p1",),
    )
    generated = _index_changes(plan)
    (change,) = generated
    assert change.generated == (pushable,)
    assert plan.held_page_keys == ("held-deck",)


# ---------------------------------------------------------------------------
# The sharded index (build_plan + PushPlan.index_shards)
# ---------------------------------------------------------------------------


def _shard_pages() -> tuple[list[Memory], list[dict[str, Any]]]:
    """Two projects, each one page with a ~40 KiB summary: the full
    catalog exceeds the 64 KiB cap, each per-project part stays under
    it (the coordinator condition-4 boundary)."""
    summary = "s" * 40_000
    atom_a = _memory("atom a", project="p1")
    atom_b = _memory("atom b", project="p2")
    pages = [
        _page_row("deck-a", "p1", summary=summary, atom_ids=[atom_a.memory_id]),
        _page_row("deck-b", "p2", summary=summary, atom_ids=[atom_b.memory_id]),
    ]
    return [atom_a, atom_b], pages


def test_shards_at_cap_boundary_each_part_under_cap() -> None:
    """Over the cap the catalog becomes per-project shards with a thin
    root: every part under the cap, alphabetical order, root links the
    parts, all clock-free (coordinator conditions 2-4)."""
    memories, pages = _shard_pages()
    rows = [
        _row("page:deck-a", op="page-upsert"),
        _row("page:deck-b", project="p2", op="page-upsert"),
    ]
    plan = _page_plan(rows, memories, pages)
    shards = plan.index_shards
    paths = [shard.path for shard in shards]
    assert paths == ["_wiki/index.md", "_wiki/index/p1.md", "_wiki/index/p2.md"]
    for shard in shards:
        assert len(shard.data) <= codec.MAX_TEXT_BYTES
    root = shards[0].data.decode("utf-8")
    assert "2 pages, sharded by project:" in root
    assert "[p1](./index/p1.md)" in root
    assert "[p2](./index/p2.md)" in root
    # A part lives one level deeper than the single index, so its page
    # rows resolve UP and out (../<page_key>.md) back into _wiki/ — not
    # into the nonexistent _wiki/index/<page_key>.md (the W5 blocker).
    part_p1 = shards[1].data.decode("utf-8")
    part_p2 = shards[2].data.decode("utf-8")
    assert "](../deck-a.md)" in part_p1
    assert "](./deck-a.md)" not in part_p1
    assert "../deck-b.md)" in part_p2
    assert "](./deck-b.md)" not in part_p2
    # The page rows themselves are still planned.
    assert len(_page_changes(plan)) == 2


def test_shards_are_deterministic_and_clock_free() -> None:
    """Same rows → same shards → same bytes, across builds (the root
    is byte-stable; no clock value anywhere)."""
    memories, pages = _shard_pages()
    rows = [
        _row("page:deck-a", op="page-upsert"),
        _row("page:deck-b", project="p2", op="page-upsert"),
    ]
    first = _page_plan(rows, memories, pages)
    second = _page_plan(rows, memories, pages)
    assert first.index_shards == second.index_shards
    # The root's header carries no timestamp: the fields are format,
    # page, generated, count — nothing else.
    header = first.index_shards[0].data.decode().split("---\n")[1]
    field_names = [line.split(":", 1)[0] for line in header.strip().splitlines()]
    assert field_names == ["format", "page", "generated", "count"]


def test_single_project_over_cap_leaves_index_unplanned() -> None:
    """A single project's part over the cap is a compile-data error:
    the whole index stays unplanned — no change, no shards (the check
    exists even though sane summary lengths never reach it)."""
    summary = "s" * (codec.MAX_TEXT_BYTES + 1_000)
    atom = _memory("atom a")
    pages = [_page_row("deck-a", "p1", summary=summary, atom_ids=[atom.memory_id])]
    plan = _page_plan([_row("page:deck-a", op="page-upsert")], [atom], pages)
    assert plan.index_shards == ()
    assert _index_changes(plan) == []
    # The page itself is still pushable (its body is small).
    assert _page_changes(plan)[0].path == "_wiki/deck-a.md"


def _bypass_page_gate_for_titles(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let secret *titles* past the page-level gate.

    The page-level gate holds any secret that reaches a page file
    (title, summary, body and project all ride in it), so the
    index-side guard is defense-in-depth over catalog-derived bytes —
    a row that only the catalog could carry.  Exercising the index
    hold mechanism (coordinator condition 2: whole index, by part
    name) needs such a row, so the page gate is bypassed for titles
    here; the page-level hold has its own tests.
    """
    real = push_module._page_plan_inputs

    def fake(page: Any, **kwargs: Any) -> tuple[str | None, tuple[Any, ...]]:
        if _SECRET in str(page.get("title", "")):
            return None, ()
        return real(page, **kwargs)

    monkeypatch.setattr(push_module, "_page_plan_inputs", fake)


def test_guard_holds_single_index_by_part_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A secret in a catalog row holds the whole index, reported by
    part name — never a partially-scanned index."""
    _bypass_page_gate_for_titles(monkeypatch)
    atom = _memory("the atom")
    page = _page_row("deck", title=f"Deck {_SECRET}", atom_ids=[atom.memory_id])
    plan = _page_plan([_row("page:deck", op="page-upsert")], [atom], [page])
    assert plan.held_index_parts == ("_wiki/index.md",)
    assert plan.index_shards == ()
    assert _index_changes(plan) == []


def test_guard_holds_whole_sharded_index_by_part_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A secret in one shard part holds the whole index — no part and
    no root is planned — reported by the part name that matched."""
    _bypass_page_gate_for_titles(monkeypatch)
    memories, pages = _shard_pages()
    pages[1]["title"] = f"Deck-b {_SECRET}"
    rows = [
        _row("page:deck-a", op="page-upsert"),
        _row("page:deck-b", project="p2", op="page-upsert"),
    ]
    plan = _page_plan(rows, memories, pages)
    assert plan.index_shards == ()
    assert plan.held_index_parts == ("_wiki/index/p2.md",)


def test_unsafe_shard_project_name_leaves_index_unplanned() -> None:
    """A project name that is not a plain path segment cannot become a
    part path: the whole index stays unplanned (a config data error)."""
    summary = "s" * 40_000
    atom = _memory("atom a")
    pages = [
        _page_row("deck-a", "../evil", summary=summary, atom_ids=[atom.memory_id]),
        _page_row("deck-b", "p1", summary=summary, atom_ids=[atom.memory_id]),
    ]
    plan = _page_plan(
        [
            _row("page:deck-a", project="../evil", op="page-upsert"),
            _row("page:deck-b", op="page-upsert"),
        ],
        [atom],
        pages,
        push=("../evil", "p1"),
    )
    assert plan.index_shards == ()
    assert _index_changes(plan) == []


# ---------------------------------------------------------------------------
# Shard writing (_write_index_shards — coordinator condition 1)
# ---------------------------------------------------------------------------


def test_shard_write_is_idempotent(tmp_path: Path) -> None:
    """The shard writer replaces atomically and skips files that
    already hold the planned bytes — the apply's own discipline."""
    shards = (
        IndexShard(path="_wiki/index.md", data=b"root"),
        IndexShard(path="_wiki/index/p1.md", data=b"part"),
    )
    written, skipped = _write_index_shards(tmp_path, shards)
    assert (written, skipped) == (2, 0)
    assert (tmp_path / "_wiki" / "index.md").read_bytes() == b"root"
    assert (tmp_path / "_wiki" / "index" / "p1.md").read_bytes() == b"part"
    written, skipped = _write_index_shards(tmp_path, shards)
    assert (written, skipped) == (0, 2)
    # A changed part is rewritten; the identical one is skipped.
    changed = (
        IndexShard(path="_wiki/index.md", data=b"root"),
        IndexShard(path="_wiki/index/p1.md", data=b"part-v2"),
    )
    written, skipped = _write_index_shards(tmp_path, changed)
    assert (written, skipped) == (1, 1)
    assert (tmp_path / "_wiki" / "index" / "p1.md").read_bytes() == b"part-v2"


# ---------------------------------------------------------------------------
# The cycle — real git, bare remote
# ---------------------------------------------------------------------------


@_NEEDS_GIT
def test_page_row_lands_on_remote_via_push(tmp_path: Path) -> None:
    """A page row becomes a committed, pushed file on the bare remote
    at ``_wiki/<key>.md``, the catalog rides with it, the commit
    message stays count-only (pages uncounted, as judgments are), and
    both rows are acknowledged."""
    remote = _init_bare_remote(tmp_path)
    checkout = _clone_checkout(tmp_path, remote, "checkout")
    atom = _memory("cycle atom", project="p1", topic_id="t-p1")
    store = _store_with([atom])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(atom.memory_id, "p1", "upsert"))
    page = _page_record("deck", atom_ids=[atom.memory_id])
    page_store = _page_store_with(tmp_path, outbox, [page])
    asyncio.run(page_store.record_outbox("deck", "p1", "page-upsert"))
    cluster = _cluster_cfg(str(remote))
    transport = GitClusterTransport(cluster, checkout)

    report = _run_cycle(
        store, outbox, checkout, transport, cluster, page_store=page_store
    )

    assert report.pushed is True
    assert report.committed is True
    assert report.noop is False
    tree = _git("-C", str(remote), "ls-tree", "-r", "--name-only", "main").splitlines()
    assert "_wiki/deck.md" in tree
    assert "_wiki/index.md" in tree
    expected = codec.encode_page_file(
        dataclasses.asdict(page),
        (
            {
                "memory_id": atom.memory_id,
                "created_at": atom.created_at,
                "project": atom.project,
            },
        ),
    )
    landed = _git_bytes("show", "HEAD:_wiki/deck.md", cwd=checkout)
    assert landed == expected
    # Count-only commit message — the page rides uncounted.
    assert (
        _git("-C", str(checkout), "log", "-1", "--format=%s")
        == "cluster: push 1 memories"
    )
    assert asyncio.run(outbox.pending_count()) == 0
    page_store.close()


@_NEEDS_GIT
def test_page_delete_removes_file_on_remote(tmp_path: Path) -> None:
    """A pending page-delete row removes the page's file from the
    remote tree; deletion is final even when the store no longer holds
    the page row."""
    remote = _init_bare_remote(tmp_path)
    checkout = _clone_checkout(tmp_path, remote, "checkout")
    atom = _memory("cycle atom", project="p1", topic_id="t-p1")
    store = _store_with([atom])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    page = _page_record("deck", atom_ids=[atom.memory_id])
    page_store = _page_store_with(tmp_path, outbox, [page])
    asyncio.run(page_store.record_outbox("deck", "p1", "page-upsert"))
    cluster = _cluster_cfg(str(remote))

    first = _run_cycle(
        store,
        outbox,
        checkout,
        GitClusterTransport(cluster, checkout),
        cluster,
        page_store=page_store,
    )
    assert first.pushed is True
    tree = _git("-C", str(remote), "ls-tree", "-r", "--name-only", "main").splitlines()
    assert "_wiki/deck.md" in tree

    # The page is deleted and the delete row recorded; the second cycle
    # removes the file.
    asyncio.run(page_store.delete_page("deck"))
    asyncio.run(page_store.record_outbox("deck", "p1", "page-delete"))
    second = _run_cycle(
        store,
        outbox,
        checkout,
        GitClusterTransport(cluster, checkout),
        cluster,
        page_store=page_store,
    )
    assert second.pushed is True
    tree = _git("-C", str(remote), "ls-tree", "-r", "--name-only", "main").splitlines()
    assert "_wiki/deck.md" not in tree
    assert "_wiki/index.md" in tree
    assert asyncio.run(outbox.pending_count()) == 0
    page_store.close()


@_NEEDS_GIT
def test_rejected_push_replays_identical_page_bytes(tmp_path: Path) -> None:
    """After a simulated rejection the rebuilt plan re-derives the
    identical page bytes on the remote tree (the rows are un-acked
    until the push lands; the plan is pure over the store)."""
    remote = _init_bare_remote(tmp_path)
    seed = _clone_checkout(tmp_path, remote, "seed")
    _commit_and_push(seed, "a.md")
    checkout = _clone_checkout(tmp_path, remote, "checkout")
    _commit_and_push(seed, "b.md")  # the remote moves ahead
    remote_tip = _git("-C", str(remote), "rev-parse", "main")

    atom = _memory("replay atom", project="p1", topic_id="t-p1")
    store = _store_with([atom])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(atom.memory_id, "p1", "upsert"))
    page = _page_record("deck", atom_ids=[atom.memory_id])
    page_store = _page_store_with(tmp_path, outbox, [page])
    asyncio.run(page_store.record_outbox("deck", "p1", "page-upsert"))
    cluster = _cluster_cfg(str(remote))
    transport = _FakeTransport([False, True])

    report = _run_cycle(
        store, outbox, checkout, transport, cluster, page_store=page_store
    )

    assert report.pushed is True
    assert report.retries == 1
    assert transport.push_calls == 2
    # The replay commit sits directly on the remote tree.
    assert _git("-C", str(checkout), "rev-parse", "HEAD~1") == remote_tip
    expected = codec.encode_page_file(
        dataclasses.asdict(page),
        (
            {
                "memory_id": atom.memory_id,
                "created_at": atom.created_at,
                "project": atom.project,
            },
        ),
    )
    landed = _git_bytes("show", "HEAD:_wiki/deck.md", cwd=checkout)
    assert landed == expected
    assert asyncio.run(outbox.pending_count()) == 0
    page_store.close()


@_NEEDS_GIT
def test_held_page_cycle_reports_keys_and_stays_pending(tmp_path: Path) -> None:
    """A guard-held page reaches no remote file; the cycle reports the
    key only and the row stays pending (the catalog of pushable pages
    still rides — an honest, honest-empty one)."""
    remote = _init_bare_remote(tmp_path)
    checkout = _clone_checkout(tmp_path, remote, "checkout")
    atom = _memory("cycle atom", project="p1", topic_id="t-p1")
    store = _store_with([atom])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(atom.memory_id, "p1", "upsert"))
    page = _page_record("deck", body=f"# deck\n- {_SECRET}", atom_ids=[atom.memory_id])
    page_store = _page_store_with(tmp_path, outbox, [page])
    asyncio.run(page_store.record_outbox("deck", "p1", "page-upsert"))
    cluster = _cluster_cfg(str(remote))

    report = _run_cycle(
        store,
        outbox,
        checkout,
        GitClusterTransport(cluster, checkout),
        cluster,
        page_store=page_store,
    )

    assert report.held_page_keys == ("deck",)
    assert _SECRET not in repr(report)
    tree = _git("-C", str(remote), "ls-tree", "-r", "--name-only", "main").splitlines()
    assert "_wiki/deck.md" not in tree
    # The atom memory itself still pushed (the page's hold is scoped).
    assert report.pushed is True
    assert asyncio.run(outbox.pending_count()) == 1  # the page row
    page_store.close()


@_NEEDS_GIT
def test_shard_cycle_writes_parts_and_root_to_remote(tmp_path: Path) -> None:
    """The sharded index lands on the remote: the thin root plus one
    part per project, each under the cap, root linking the parts."""
    remote = _init_bare_remote(tmp_path)
    checkout = _clone_checkout(tmp_path, remote, "checkout")
    atom_a = _memory("atom a", project="p1", topic_id="t-p1")
    atom_b = _memory("atom b", project="p2", topic_id="t-p2")
    store = _store_with([atom_a, atom_b])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    summary = "s" * 40_000
    pages = [
        _page_record("deck-a", "p1", summary=summary, atom_ids=[atom_a.memory_id]),
        _page_record("deck-b", "p2", summary=summary, atom_ids=[atom_b.memory_id]),
    ]
    page_store = _page_store_with(tmp_path, outbox, pages)
    asyncio.run(page_store.record_outbox("deck-a", "p1", "page-upsert"))
    asyncio.run(page_store.record_outbox("deck-b", "p2", "page-upsert"))
    cluster = _cluster_cfg(str(remote), projects=["p1", "p2"])

    report = _run_cycle(
        store,
        outbox,
        checkout,
        GitClusterTransport(cluster, checkout),
        cluster,
        page_store=page_store,
    )

    assert report.pushed is True
    tree = _git("-C", str(remote), "ls-tree", "-r", "--name-only", "main").splitlines()
    assert "_wiki/index.md" in tree
    assert "_wiki/index/p1.md" in tree
    assert "_wiki/index/p2.md" in tree
    assert "_wiki/deck-a.md" in tree
    assert "_wiki/deck-b.md" in tree
    root = (checkout / "_wiki" / "index.md").read_text(encoding="utf-8")
    assert "[p1](./index/p1.md)" in root
    # Each part's page rows resolve UP and out (../<page_key>.md) to the
    # page files this same cycle wrote — the W5 dead-link blocker, closed
    # end to end (a part is one level deeper than the single index).
    for part, page_key in (("p1", "deck-a"), ("p2", "deck-b")):
        part_text = (checkout / "_wiki" / "index" / f"{part}.md").read_text(
            encoding="utf-8"
        )
        assert f"](../{page_key}.md)" in part_text
        assert f"](./{page_key}.md)" not in part_text
        assert f"_wiki/{page_key}.md" in tree
    for part in ("p1", "p2"):
        data = (checkout / "_wiki" / "index" / f"{part}.md").read_bytes()
        assert len(data) <= codec.MAX_TEXT_BYTES
    assert asyncio.run(outbox.pending_count()) == 0
    page_store.close()


@_NEEDS_GIT
def test_second_cycle_with_unchanged_page_is_idempotent(tmp_path: Path) -> None:
    """Re-recording an unchanged page row re-plans the same bytes: the
    apply skips them, the commit is a no-op, the row re-acks (the
    index is planned but byte-identical — skipped)."""
    remote = _init_bare_remote(tmp_path)
    checkout = _clone_checkout(tmp_path, remote, "checkout")
    atom = _memory("cycle atom", project="p1", topic_id="t-p1")
    store = _store_with([atom])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    page = _page_record("deck", atom_ids=[atom.memory_id])
    page_store = _page_store_with(tmp_path, outbox, [page])
    asyncio.run(page_store.record_outbox("deck", "p1", "page-upsert"))
    cluster = _cluster_cfg(str(remote))

    first = _run_cycle(
        store,
        outbox,
        checkout,
        GitClusterTransport(cluster, checkout),
        cluster,
        page_store=page_store,
    )
    assert first.pushed is True
    head_after_first = _git("-C", str(checkout), "rev-parse", "HEAD")
    assert asyncio.run(outbox.pending_count()) == 0

    # The page row is recorded again with unchanged bytes.
    asyncio.run(page_store.record_outbox("deck", "p1", "page-upsert"))
    second = _run_cycle(
        store,
        outbox,
        checkout,
        GitClusterTransport(cluster, checkout),
        cluster,
        page_store=page_store,
    )
    assert second.pushed is True
    # Nothing new on disk: the writes are skipped, not redone.
    assert second.written == 0
    assert second.skipped >= 1
    assert _git("-C", str(checkout), "rev-parse", "HEAD") == head_after_first
    assert asyncio.run(outbox.pending_count()) == 0
    page_store.close()


# ---------------------------------------------------------------------------
# Stale shard parts (W5 fix 2): a part the plan does not name is removed
# in the same run, so an emptied project or a flip back to the single
# index never leaves an orphan part on the remote.
# ---------------------------------------------------------------------------


def test_stale_parts_planned_when_shape_flips_to_single_index() -> None:
    """Two sharded projects; p1's only page is deleted.  The remaining
    catalog (p2 alone) fits the cap, so the shape flips back to the
    single index and EVERY part the checkout held is stale — the plan
    names none of them (the W5 stale-part fix, detection half)."""
    summary = "s" * 40_000
    atom_b = _memory("atom b", project="p2")
    # Post-delete store state: only p2's page remains.
    pages = [_page_row("deck-b", "p2", summary=summary, atom_ids=[atom_b.memory_id])]
    rows = [_row("page:deck-a", project="p1", op="page-delete")]
    plan = _page_plan(
        rows,
        [atom_b],
        pages,
        push=("p1", "p2"),
        existing_index_part_paths=frozenset({"_wiki/index/p1.md", "_wiki/index/p2.md"}),
    )
    # The shape is single-index: a generated catalog change, no shards.
    assert len(_index_changes(plan)) == 1
    assert plan.index_shards == ()
    # Every part the checkout held is stale — the plan names none.
    assert plan.stale_index_parts == ("_wiki/index/p1.md", "_wiki/index/p2.md")


def test_stale_part_planned_when_project_empties_and_shape_stays_sharded() -> None:
    """Three sharded projects; p1's only page is deleted.  p2 + p3 still
    exceed the cap, so the shape stays sharded — only p1's part is
    stale, the plan names p2 and p3 (the W5 stale-part fix)."""
    summary = "s" * 40_000
    atom_b = _memory("atom b", project="p2")
    atom_c = _memory("atom c", project="p3")
    # Post-delete store state: p1's page is gone; p2 and p3 remain.
    pages = [
        _page_row("deck-b", "p2", summary=summary, atom_ids=[atom_b.memory_id]),
        _page_row("deck-c", "p3", summary=summary, atom_ids=[atom_c.memory_id]),
    ]
    rows = [_row("page:deck-a", project="p1", op="page-delete")]
    plan = _page_plan(
        rows,
        [atom_b, atom_c],
        pages,
        push=("p1", "p2", "p3"),
        existing_index_part_paths=frozenset(
            {"_wiki/index/p1.md", "_wiki/index/p2.md", "_wiki/index/p3.md"}
        ),
    )
    # Still sharded (p2 + p3 over the cap): root + p2 + p3 parts.
    assert [shard.path for shard in plan.index_shards] == [
        "_wiki/index.md",
        "_wiki/index/p2.md",
        "_wiki/index/p3.md",
    ]
    # Only p1's part is stale; p2 and p3 are planned.
    assert plan.stale_index_parts == ("_wiki/index/p1.md",)


@_NEEDS_GIT
def test_stale_part_removed_from_remote_when_project_empties(tmp_path: Path) -> None:
    """End to end: three sharded projects push, then p1's only page is
    deleted.  The next run removes p1's stale part from the remote in
    the same commit — p2 and p3's parts survive, the shape stays
    sharded (the W5 stale-part fix, wiring half)."""
    remote = _init_bare_remote(tmp_path)
    checkout = _clone_checkout(tmp_path, remote, "checkout")
    atom_a = _memory("atom a", project="p1", topic_id="t-p1")
    atom_b = _memory("atom b", project="p2", topic_id="t-p2")
    atom_c = _memory("atom c", project="p3", topic_id="t-p3")
    store = _store_with([atom_a, atom_b, atom_c])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    summary = "s" * 40_000
    pages = [
        _page_record("deck-a", "p1", summary=summary, atom_ids=[atom_a.memory_id]),
        _page_record("deck-b", "p2", summary=summary, atom_ids=[atom_b.memory_id]),
        _page_record("deck-c", "p3", summary=summary, atom_ids=[atom_c.memory_id]),
    ]
    page_store = _page_store_with(tmp_path, outbox, pages)
    for key, project in (("deck-a", "p1"), ("deck-b", "p2"), ("deck-c", "p3")):
        asyncio.run(page_store.record_outbox(key, project, "page-upsert"))
    cluster = _cluster_cfg(str(remote), projects=["p1", "p2", "p3"])

    first = _run_cycle(
        store,
        outbox,
        checkout,
        GitClusterTransport(cluster, checkout),
        cluster,
        page_store=page_store,
    )
    assert first.pushed is True
    tree = _git("-C", str(remote), "ls-tree", "-r", "--name-only", "main").splitlines()
    assert {"_wiki/index/p1.md", "_wiki/index/p2.md", "_wiki/index/p3.md"} <= set(tree)

    # p1 loses its only page; p2 and p3 keep theirs.
    asyncio.run(page_store.delete_page("deck-a"))
    asyncio.run(page_store.record_outbox("deck-a", "p1", "page-delete"))
    second = _run_cycle(
        store,
        outbox,
        checkout,
        GitClusterTransport(cluster, checkout),
        cluster,
        page_store=page_store,
    )
    assert second.pushed is True
    tree = _git("-C", str(remote), "ls-tree", "-r", "--name-only", "main").splitlines()
    # p1's stale part is gone; p2 and p3's parts survive; still sharded.
    assert "_wiki/index/p1.md" not in tree
    assert "_wiki/index/p2.md" in tree
    assert "_wiki/index/p3.md" in tree
    assert "_wiki/deck-a.md" not in tree
    root = (checkout / "_wiki" / "index.md").read_text(encoding="utf-8")
    assert "sharded by project" in root
    assert "./index/p1.md" not in root
    assert "./index/p2.md" in root
    assert asyncio.run(outbox.pending_count()) == 0
    page_store.close()


@_NEEDS_GIT
def test_stale_parts_removed_when_shape_flips_to_single_index(tmp_path: Path) -> None:
    """End to end: two sharded projects push, then p1's only page is
    deleted.  The remaining catalog fits the cap, so the shape flips
    back to the single index — the run removes BOTH stale parts and the
    root becomes the single catalog again (the W5 stale-part fix)."""
    remote = _init_bare_remote(tmp_path)
    checkout = _clone_checkout(tmp_path, remote, "checkout")
    atom_a = _memory("atom a", project="p1", topic_id="t-p1")
    atom_b = _memory("atom b", project="p2", topic_id="t-p2")
    store = _store_with([atom_a, atom_b])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    summary = "s" * 40_000
    pages = [
        _page_record("deck-a", "p1", summary=summary, atom_ids=[atom_a.memory_id]),
        _page_record("deck-b", "p2", summary=summary, atom_ids=[atom_b.memory_id]),
    ]
    page_store = _page_store_with(tmp_path, outbox, pages)
    asyncio.run(page_store.record_outbox("deck-a", "p1", "page-upsert"))
    asyncio.run(page_store.record_outbox("deck-b", "p2", "page-upsert"))
    cluster = _cluster_cfg(str(remote), projects=["p1", "p2"])

    first = _run_cycle(
        store,
        outbox,
        checkout,
        GitClusterTransport(cluster, checkout),
        cluster,
        page_store=page_store,
    )
    assert first.pushed is True
    tree = _git("-C", str(remote), "ls-tree", "-r", "--name-only", "main").splitlines()
    assert "_wiki/index/p1.md" in tree
    assert "_wiki/index/p2.md" in tree

    # p1 loses its only page; the catalog (p2 alone) now fits the cap.
    asyncio.run(page_store.delete_page("deck-a"))
    asyncio.run(page_store.record_outbox("deck-a", "p1", "page-delete"))
    second = _run_cycle(
        store,
        outbox,
        checkout,
        GitClusterTransport(cluster, checkout),
        cluster,
        page_store=page_store,
    )
    assert second.pushed is True
    tree = _git("-C", str(remote), "ls-tree", "-r", "--name-only", "main").splitlines()
    # Both stale parts are gone; the root is the single catalog again.
    assert "_wiki/index/p1.md" not in tree
    assert "_wiki/index/p2.md" not in tree
    assert "_wiki/index.md" in tree
    root = (checkout / "_wiki" / "index.md").read_text(encoding="utf-8")
    assert "sharded by project" not in root
    # The single catalog links pages with the default ./ base — the
    # byte-identity the link_base param must preserve (no ../ leak).
    assert "](./deck-b.md)" in root
    assert "](../deck-b.md)" not in root
    assert asyncio.run(outbox.pending_count()) == 0
    page_store.close()
