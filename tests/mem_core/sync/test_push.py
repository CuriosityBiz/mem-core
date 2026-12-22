"""Tests for mem_core.sync.state and mem_core.sync.push (segment 3.8).

Segment 3.8 verify clauses carried here: the sync state (last synced
commit, last run, the projects already exported in full) is a small
file kept beside the checkout and never committed — the state path is
a sibling of the checkout, the write is atomic, a missing file is a
first run, and a corrupt file warns and falls back without raising.
The push-plan clauses — first sync exports every memory of the mapped
projects, pending rows resolved against the store, strays dropped,
indexed-path reuse, backfill, provenance per ``source_paths``, no
embeddings, projects outside the push set never exported — follow in
the plan-building section.  The push-cycle clauses — a rejected push
replays the same plan on the remote tree and succeeds (fake transport),
a crash between commit and acknowledge repeats the plan as no-ops, an
empty plan makes no commit and no push, a foreign untracked file stays
uncommitted and off the remote, the fixed commit-message form, the
bounded replay and the sync-state write — follow in the cycle section.

Segment 3.16 (tombstones) adds the delete-row clauses: a stale delete
pushes a REMOVE plus ``tombstones/<id>.json`` and acknowledges the row;
a never-synced delete tombstones harmlessly; a fresh re-save
resurrects the memory and clears the tombstone; and the bounded replay
re-writes the tombstone the ``reset --hard`` wiped.
The reviewer fix adds the real-store forget clauses: a delete row
removes the indexed file even when the store no longer knows the
memory (a real forget deletes the row), and an upsert plans the
tombstone removal alongside the change so a re-save re-propagates —
both proven end to end in the real-store section.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import shutil
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from mem_core.config import ClusterConfig
from mem_core.embedding.fake_provider import FakeEmbedder
from mem_core.storage.outbox_sqlite import SQLiteOutbox
from mem_core.storage.relational_store import RelationalStore
from mem_core.sync import codec, layout
from mem_core.sync import push as push_module
from mem_core.sync import state as state_module
from mem_core.sync.cluster import ClusterAction, ClusterFiles
from mem_core.sync.git_cluster import GitClusterTransport
from mem_core.sync.judge.verdicts import judgment_path, write_judgment
from mem_core.sync.pull import run_pull
from mem_core.sync.push import PushPlan, build_plan, build_push_plan, run_push
from mem_core.sync.state import SyncState, load, save, state_path
from mem_core.types import Memory, OutboxRow

# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


def _checkout(tmp_path: Path) -> Path:
    """A checkout directory that exists but is not a git repo."""
    checkout = tmp_path / "cluster"
    checkout.mkdir()
    return checkout


# ---------------------------------------------------------------------------
# state_path — beside the checkout, never inside it
# ---------------------------------------------------------------------------


def test_state_path_is_sibling_never_inside(tmp_path: Path) -> None:
    """The state file sits beside the checkout, never inside it."""
    checkout = _checkout(tmp_path)
    path = state_path(checkout)
    assert path.parent == checkout.parent
    assert path.name == "cluster.sync.json"
    assert not path.is_relative_to(checkout)


def test_state_path_trailing_slash_normalises(tmp_path: Path) -> None:
    """A trailing slash on the checkout never doubles the separator."""
    path = state_path(Path(str(tmp_path / "cluster") + "/"))
    assert path == tmp_path / "cluster.sync.json"


def test_saved_state_is_never_inside_the_checkout(tmp_path: Path) -> None:
    """After a save, no state file exists inside the checkout tree."""
    checkout = _checkout(tmp_path)
    save(checkout, SyncState(last_synced_commit="abc123"))
    inside = [p.name for p in checkout.rglob("*.sync.json")]
    assert inside == []
    assert state_path(checkout).is_file()


# ---------------------------------------------------------------------------
# load — first run, round-trip, corrupt files
# ---------------------------------------------------------------------------


def test_load_missing_file_is_fresh_state(tmp_path: Path) -> None:
    """A missing state file is a first run: fresh state, no complaint."""
    checkout = _checkout(tmp_path)
    state = load(checkout)
    assert state == SyncState()
    assert state.last_synced_commit is None
    assert state.last_run is None
    assert state.exported_projects == ()


def test_save_load_roundtrip(tmp_path: Path) -> None:
    """Every field survives a save/load round-trip."""
    checkout = _checkout(tmp_path)
    state = SyncState(
        last_synced_commit="0123456789abcdef",
        last_run="2026-12-18T12:00:00+00:00",
        exported_projects=("alpha", "beta"),
    )
    save(checkout, state)
    assert load(checkout) == state


def test_saved_file_holds_the_three_documented_fields(tmp_path: Path) -> None:
    """The file carries exactly last synced commit, last run, projects."""
    checkout = _checkout(tmp_path)
    save(
        checkout,
        SyncState(last_synced_commit="c1", last_run="r1", exported_projects=("p",)),
    )
    payload = json.loads(state_path(checkout).read_text(encoding="utf-8"))
    assert payload == {
        "last_synced_commit": "c1",
        "last_run": "r1",
        "exported_projects": ["p"],
    }


def test_exported_projects_sorted_on_save(tmp_path: Path) -> None:
    """The project list is written sorted, so saves are deterministic."""
    checkout = _checkout(tmp_path)
    save(checkout, SyncState(exported_projects=("zeta", "alpha", "mid")))
    payload = json.loads(state_path(checkout).read_text(encoding="utf-8"))
    assert payload["exported_projects"] == ["alpha", "mid", "zeta"]
    assert load(checkout).exported_projects == ("alpha", "mid", "zeta")


def test_save_is_deterministic_and_replaces(tmp_path: Path) -> None:
    """The same state saves identical bytes; a new state replaces."""
    checkout = _checkout(tmp_path)
    state = SyncState(last_synced_commit="c1", exported_projects=("p",))
    save(checkout, state)
    first = state_path(checkout).read_bytes()
    save(checkout, state)
    assert state_path(checkout).read_bytes() == first
    save(checkout, SyncState(last_synced_commit="c2"))
    assert load(checkout).last_synced_commit == "c2"


def test_save_leaves_no_temp_files(tmp_path: Path) -> None:
    """A completed save leaves no ``.sync-tmp-`` leftover behind."""
    checkout = _checkout(tmp_path)
    save(checkout, SyncState(last_run="r"))
    leftovers = list(state_path(checkout).parent.glob(".sync-tmp-*"))
    assert leftovers == []


def test_failed_save_removes_its_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing replace raises and leaves no temp file behind."""
    checkout = _checkout(tmp_path)

    def _boom(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(state_module.os, "replace", _boom)
    with pytest.raises(OSError, match="disk full"):
        save(checkout, SyncState(last_run="r"))
    assert list(state_path(checkout).parent.glob(".sync-tmp-*")) == []
    assert not state_path(checkout).exists()


def test_unreadable_state_file_warns_and_returns_fresh_state(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unreadable state file warns and falls back without raising."""
    checkout = _checkout(tmp_path)
    save(checkout, SyncState(last_synced_commit="c1"))

    def _boom(self: Path, *args: object, **kwargs: object) -> str:
        raise PermissionError("denied")

    monkeypatch.setattr(Path, "read_text", _boom)
    with caplog.at_level(logging.WARNING):
        state = load(checkout)
    assert state == SyncState()
    assert any("starting fresh" in record.message for record in caplog.records)


def test_corrupt_file_warns_and_returns_fresh_state(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A non-JSON state file warns and falls back to a fresh state."""
    checkout = _checkout(tmp_path)
    state_path(checkout).write_text("not json at all", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        state = load(checkout)
    assert state == SyncState()
    assert any("not valid JSON" in record.message for record in caplog.records)


def test_json_scalar_warns_and_returns_fresh_state(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A JSON file that is not an object warns and falls back."""
    checkout = _checkout(tmp_path)
    state_path(checkout).write_text("[1, 2, 3]", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        state = load(checkout)
    assert state == SyncState()
    assert any("not a JSON object" in record.message for record in caplog.records)


def test_wrong_field_types_warn_and_keep_valid_fields(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A wrong-typed field falls back; the valid fields survive."""
    checkout = _checkout(tmp_path)
    state_path(checkout).write_text(
        json.dumps(
            {
                "last_synced_commit": 5,
                "last_run": 7,
                "exported_projects": "alpha",
            }
        ),
        encoding="utf-8",
    )
    with caplog.at_level(logging.WARNING):
        state = load(checkout)
    assert state == SyncState()
    messages = " ".join(record.message for record in caplog.records)
    assert "last_synced_commit is not a string" in messages
    assert "last_run is not a string" in messages
    assert "exported_projects is not a string list" in messages


def test_partial_payload_fills_defaults(tmp_path: Path) -> None:
    """Absent fields take their defaults."""
    checkout = _checkout(tmp_path)
    state_path(checkout).write_text(
        json.dumps({"last_synced_commit": "c1"}), encoding="utf-8"
    )
    assert load(checkout) == SyncState(last_synced_commit="c1")


# ---------------------------------------------------------------------------
# Hypothesis — save/load round-trip over arbitrary state values
# ---------------------------------------------------------------------------

_PROJECTS = st.lists(
    st.text(
        alphabet=st.characters(blacklist_categories=("Cs",)), min_size=1, max_size=8
    ),
    max_size=5,
)

_OptionalText = st.none() | st.text(
    alphabet=st.characters(blacklist_categories=("Cs",)), max_size=16
)


@given(
    commit=_OptionalText,
    last_run=_OptionalText,
    projects=_PROJECTS,
)
def test_roundtrip_property(
    commit: str | None, last_run: str | None, projects: list[str]
) -> None:
    """Any state value survives save/load with the sorted-projects rule."""
    with tempfile.TemporaryDirectory() as work:
        checkout = Path(work) / "cluster"
        checkout.mkdir()
        state = SyncState(
            last_synced_commit=commit,
            last_run=last_run,
            exported_projects=tuple(projects),
        )
        save(checkout, state)
        loaded = load(checkout)
        assert loaded.last_synced_commit == state.last_synced_commit
        assert loaded.last_run == state.last_run
        assert loaded.exported_projects == tuple(sorted(set(state.exported_projects)))


# ---------------------------------------------------------------------------
# Push-plan fixtures and helpers
# ---------------------------------------------------------------------------

_TS = "2026-12-18T00:00:00+00:00"


def _hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _memory(
    content: str,
    project: str = "p1",
    *,
    memory_id: str | None = None,
    topic_id: str = "t1",
    category: str | None = None,
    subcategory: str | None = None,
    source_uri: str | None = "file:///home/alice/notes.md",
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
        source_uri=source_uri,
        category=category,
        subcategory=subcategory,
    )


def _row(memory_id: str, project: str = "p1", op: str = "upsert") -> OutboxRow:
    return OutboxRow(
        memory_id=memory_id,
        project=project,
        op=op,  # type: ignore[arg-type]
        enqueued_at=_TS,
        updated_at=_TS,
    )


def _plan(
    rows: list[OutboxRow],
    memories: list[Memory],
    index: dict[str, str] | None = None,
    *,
    push: tuple[str, ...] = ("p1", "p2"),
    source_paths: bool = False,
) -> PushPlan:
    return build_plan(
        rows, memories, index or {}, push_projects=push, source_paths=source_paths
    )


def _ids(plan: PushPlan) -> list[str]:
    """The memory ids of the plan's changes, in plan order."""
    return [change.record["key"] for change in plan.changes]  # type: ignore[index]


# ---------------------------------------------------------------------------
# First sync and pending rows
# ---------------------------------------------------------------------------


def test_first_sync_exports_every_memory_of_the_mapped_projects() -> None:
    """A first sync (empty index, no rows) plans one WRITE per memory."""
    memories = [_memory("one"), _memory("two"), _memory("three", project="p2")]
    plan = _plan([], memories)
    assert len(plan.changes) == 3
    by_key = {change.record["key"]: change for change in plan.changes}  # type: ignore[index]
    assert set(by_key) == {mem.memory_id for mem in memories}
    for mem in memories:
        change = by_key[mem.memory_id]
        assert change.action is ClusterAction.WRITE
        assert change.path == layout.memory_path(
            project=mem.project,
            category=mem.category,
            subcategory=mem.subcategory,
            topic=mem.topic_id,
            text=mem.content,
            memory_id=mem.memory_id,
        )
        assert change.category == mem.category
        assert change.subcategory == mem.subcategory
    assert plan.ack_ids == ()
    assert plan.stray_ids == ()
    assert plan.fully_exported_projects == ("p1", "p2")


def test_upsert_row_of_a_memory_missing_from_cluster_is_a_write() -> None:
    """An upsert row whose memory exists becomes a WRITE at its path."""
    mem = _memory("row write")
    plan = _plan([_row(mem.memory_id)], [mem])
    assert len(plan.changes) == 1
    change = plan.changes[0]
    assert change.action is ClusterAction.WRITE
    assert change.path == layout.memory_path(
        project=mem.project,
        category=None,
        subcategory=None,
        topic=mem.topic_id,
        text=mem.content,
        memory_id=mem.memory_id,
    )
    assert plan.ack_ids == (mem.memory_id,)
    assert plan.stray_ids == ()


def test_upsert_row_of_a_memory_in_cluster_updates_where_it_lies() -> None:
    """An indexed memory is REPLACED at its indexed path — never a second
    copy (§3.2:158)."""
    mem = _memory("row replace")
    lying = "p1/general/unsorted/t1/moved-by-an-editor.md"
    plan = _plan([_row(mem.memory_id)], [mem], {mem.memory_id: lying})
    assert len(plan.changes) == 1
    change = plan.changes[0]
    assert change.action is ClusterAction.REPLACE
    assert change.path == lying
    assert plan.ack_ids == (mem.memory_id,)


def test_backfill_of_a_missing_memory_is_a_write() -> None:
    """A memory of a push-set project the cluster lacks gets a WRITE."""
    mem = _memory("backfill me")
    plan = _plan([], [mem])
    assert len(plan.changes) == 1
    assert plan.changes[0].action is ClusterAction.WRITE
    assert plan.ack_ids == ()


def test_row_and_backfill_dedupe_to_one_change_per_memory() -> None:
    """A row whose memory is also missing from the cluster yields one change."""
    mem = _memory("dedupe")
    plan = _plan([_row(mem.memory_id)], [mem])
    assert _ids(plan) == [mem.memory_id]
    assert len(plan.changes) == 1


def test_upsert_row_also_plans_the_tombstone_removal() -> None:
    """An upsert plans the id's tombstone removal alongside the file
    change — a tombstone left standing at HEAD (a forget pushed before
    the re-save) would make a fresh member's first-pull tombstone pass
    exclude the re-saved file; the removal is idempotent when no
    tombstone exists."""
    mem = _memory("resaved upsert")
    plan = _plan([_row(mem.memory_id)], [mem])
    assert plan.tombstone_removals == (f"tombstones/{mem.memory_id}.json",)
    assert plan.tombstones == ()
    assert plan.ack_ids == (mem.memory_id,)
    assert _ids(plan) == [mem.memory_id]


# ---------------------------------------------------------------------------
# Stray rows — dropped, no cluster write
# ---------------------------------------------------------------------------


def test_upsert_row_of_an_absent_memory_is_stray() -> None:
    """An upsert row whose memory the store no longer knows is dropped."""
    gone = _hash("no such memory")
    plan = _plan([_row(gone)], [])
    assert plan.changes == ()
    assert plan.stray_ids == (gone,)
    assert plan.ack_ids == ()


# ---------------------------------------------------------------------------
# Tombstones (segment 3.16) — delete rows at plan level
# ---------------------------------------------------------------------------


def test_stale_delete_row_with_indexed_memory_removes_and_tombstones() -> None:
    """A delete row whose memory is stale against the delete event
    carries the deletion intent: the indexed file becomes a REMOVE and
    ``tombstones/<id>.json`` is planned — bytes exactly
    ``encode_tombstone(memory_id, row.updated_at)``, id and time only,
    never content.  The id is planned, so the backfill never re-exports
    the memory; the row is real work, acknowledged after the push."""
    mem = replace(_memory("delete present"), created_at="2026-12-17T00:00:00+00:00")
    lying = "p1/general/unsorted/t1/moved-by-an-editor.md"
    plan = _plan([_row(mem.memory_id, op="delete")], [mem], {mem.memory_id: lying})
    assert plan.stray_ids == ()
    assert plan.ack_ids == (mem.memory_id,)
    assert len(plan.changes) == 1
    change = plan.changes[0]
    assert change.action is ClusterAction.REMOVE
    assert change.path == lying
    assert change.record is None
    assert len(plan.tombstones) == 1
    tombstone = plan.tombstones[0]
    assert tombstone.memory_id == mem.memory_id
    assert tombstone.path == f"tombstones/{mem.memory_id}.json"
    assert tombstone.data == codec.encode_tombstone(mem.memory_id, _TS)


def test_stale_delete_row_without_indexed_memory_tombstones_only() -> None:
    """A delete row whose memory the cluster does not hold plans the
    tombstone alone — no REMOVE, no backfill re-export."""
    mem = replace(_memory("delete unindexed"), created_at="2026-12-17T00:00:00+00:00")
    plan = _plan([_row(mem.memory_id, op="delete")], [mem])
    assert plan.changes == ()
    assert plan.ack_ids == (mem.memory_id,)
    assert plan.tombstone_removals == ()
    assert len(plan.tombstones) == 1
    assert plan.tombstones[0].data == codec.encode_tombstone(mem.memory_id, _TS)


def test_delete_row_of_a_forgotten_memory_tombstones_harmlessly() -> None:
    """A delete row for a memory the store no longer knows (already
    forgotten, or never synced) still writes a tombstone — harmless,
    acknowledged, with no memory file anywhere."""
    gone = _hash("delete absent")
    plan = _plan([_row(gone, op="delete")], [])
    assert plan.changes == ()
    assert plan.stray_ids == ()
    assert plan.ack_ids == (gone,)
    assert len(plan.tombstones) == 1
    tombstone = plan.tombstones[0]
    assert tombstone.memory_id == gone
    assert tombstone.path == f"tombstones/{gone}.json"
    assert tombstone.data == codec.encode_tombstone(gone, _TS)


def test_forgotten_memory_with_an_indexed_file_removes_and_tombstones() -> None:
    """The real forget shape: ``store.forget`` leaves the store WITHOUT
    the memory while the cluster still holds its file — the delete row
    plans the REMOVE regardless (there is no ``mem is not None``
    guard) plus the tombstone, acknowledged."""
    gone = _hash("forgotten but indexed")
    kept = "p1/general/unsorted/t1/kept-by-an-editor.md"
    plan = _plan([_row(gone, op="delete")], [], {gone: kept})
    assert plan.stray_ids == ()
    assert plan.ack_ids == (gone,)
    assert len(plan.changes) == 1
    change = plan.changes[0]
    assert change.action is ClusterAction.REMOVE
    assert change.path == kept
    assert change.record is None
    assert len(plan.tombstones) == 1
    assert plan.tombstones[0].memory_id == gone
    assert plan.tombstones[0].data == codec.encode_tombstone(gone, _TS)


def test_delete_row_of_a_re_saved_memory_upserts_and_clears_the_tombstone() -> None:
    """A delete row whose memory postdates the delete event is a fresh
    re-save after the forget: the upsert path writes the file again and
    the tombstone residue is planned for removal — the tombstone is
    NOT written."""
    mem = replace(_memory("resurrect"), created_at="2026-12-18T00:00:01+00:00")
    plan = _plan([_row(mem.memory_id, op="delete")], [mem])
    assert plan.stray_ids == ()
    assert plan.ack_ids == (mem.memory_id,)
    assert len(plan.changes) == 1
    assert plan.changes[0].action is ClusterAction.WRITE
    assert plan.tombstones == ()
    assert plan.tombstone_removals == (f"tombstones/{mem.memory_id}.json",)


def test_delete_row_for_a_memory_outside_the_push_set_is_stray() -> None:
    """A delete row whose memory's project left the push set is never
    exported — no tombstone, the row is dropped."""
    mem = _memory("delete moved out", project="p1")
    plan = _plan([_row(mem.memory_id, op="delete", project="p1")], [mem], push=("p2",))
    assert plan.changes == ()
    assert plan.tombstones == ()
    assert plan.stray_ids == (mem.memory_id,)


def test_tombstone_path_rejects_escaping_ids() -> None:
    """The tombstone path is built without the file layer's jail, so a
    non-segment id is refused before any write (AGENT.md invariant 7)."""
    for bad in ("", ".", "..", "a/b", "a\\b", "a:b"):
        with pytest.raises(Exception, match="plain path segment"):
            push_module.tombstone_path(bad)


def test_row_whether_stray_or_real_is_resolved_exactly_once() -> None:
    """Every row id lands in ack_ids or stray_ids, never both; a
    duplicate row for one memory is resolved by its first occurrence."""
    real = _memory("once real")
    ghost = _hash("once ghost")
    plan = _plan(
        [_row(real.memory_id), _row(ghost), _row(real.memory_id, op="delete")],
        [real],
    )
    assert set(plan.ack_ids) == {real.memory_id}
    assert set(plan.stray_ids) == {ghost}
    assert not set(plan.ack_ids) & set(plan.stray_ids)


# ---------------------------------------------------------------------------
# Push set — projects outside it are never exported
# ---------------------------------------------------------------------------


def test_local_project_memories_are_never_exported() -> None:
    """local_project is excluded from the push set (§3.5:291)."""
    local = _memory("local only", project="local")
    remote = _memory("remote only", project="p2")
    plan = _plan([], [local, remote], push=("p2",))
    assert _ids(plan) == [remote.memory_id]


def test_row_for_a_memory_outside_the_push_set_is_stray() -> None:
    """A row whose memory's project left the push set is never exported."""
    mem = _memory("moved out", project="p1")
    plan = _plan([_row(mem.memory_id, project="p1")], [mem], push=("p2",))
    assert plan.changes == ()
    assert plan.stray_ids == (mem.memory_id,)


def test_project_added_later_is_backfilled_once() -> None:
    """A cluster already holding p1 backfills only the new project's
    memories — the full export of p2 happens once."""
    a = _memory("already there", project="p1")
    b = _memory("new project", project="p2")
    index = {a.memory_id: "p1/general/unsorted/t1/some-file.md"}
    plan = _plan([], [a, b], index, push=("p1", "p2"))
    assert _ids(plan) == [b.memory_id]
    assert plan.changes[0].action is ClusterAction.WRITE
    assert plan.fully_exported_projects == ("p1", "p2")


def test_empty_project_counts_as_exported_in_full() -> None:
    """A push-set project with no memories is vacuously fully exported."""
    mem = _memory("only one")
    plan = _plan([], [mem], push=("p1", "empty"))
    assert plan.fully_exported_projects == ("empty", "p1")


# ---------------------------------------------------------------------------
# Records — no embeddings, provenance per source_paths
# ---------------------------------------------------------------------------


def test_no_record_ever_carries_an_embedding() -> None:
    """The planned record drops the embedding and keeps the exchange
    record shape (§3.3 — the cluster stores no vectors)."""
    mem = _memory("no vectors")
    plan = _plan([], [mem])
    record = plan.changes[0].record
    assert record is not None
    assert "embedding" not in record
    assert set(record) == {
        "type",
        "key",
        "content",
        "provenance",
        "event_from",
        "event_to",
        "expired_at",
        "topic",
        "importance",
        "project",
    }
    assert record["key"] == mem.memory_id
    assert record["content"] == mem.content


def test_source_paths_false_minimises_the_uri_to_its_basename() -> None:
    """source_uri defaults to its basename (§3.3:176)."""
    mem = _memory("minimised")
    plan = _plan([], [mem], source_paths=False)
    record = plan.changes[0].record
    assert record is not None
    assert record["provenance"]["source_uri"] == "notes.md"


def test_source_paths_true_shares_the_uri_verbatim() -> None:
    """source_paths=True shares provenance.source_uri verbatim."""
    mem = _memory("verbatim")
    plan = _plan([], [mem], source_paths=True)
    record = plan.changes[0].record
    assert record is not None
    assert record["provenance"]["source_uri"] == "file:///home/alice/notes.md"


def test_missing_source_uri_stays_missing() -> None:
    """A memory without a source_uri keeps None under both settings."""
    mem = _memory("no uri", source_uri=None)
    for flag in (False, True):
        plan = _plan([], [mem], source_paths=flag)
        record = plan.changes[0].record
        assert record is not None
        assert record["provenance"]["source_uri"] is None


def test_plan_order_is_rows_then_backfill_sorted_by_id() -> None:
    """Row changes keep the outbox order; backfill follows, id-sorted."""
    a, b, c = _memory("aaa"), _memory("bbb"), _memory("ccc")
    rows = [_row(b.memory_id), _row(a.memory_id)]
    plan = _plan(rows, [c, b, a])
    assert _ids(plan) == [b.memory_id, a.memory_id, c.memory_id]


# ---------------------------------------------------------------------------
# Hypothesis — plan invariants over random rows, memories and index
# ---------------------------------------------------------------------------

_MEMORIES = st.lists(
    st.tuples(
        st.text(alphabet="abcdef0123456789", min_size=8, max_size=8),
        st.sampled_from(["p1", "p2", "local"]),
        st.text(min_size=1, max_size=24),
    ),
    min_size=0,
    max_size=6,
)


@given(
    specs=_MEMORIES,
    n_rows=st.integers(min_value=0, max_value=4),
)
def test_plan_invariants_property(
    specs: list[tuple[str, str, str]], n_rows: int
) -> None:
    """Every plan obeys: one change per id, strays/acks partition the
    rows, no embeddings, paths match the index or the layout."""
    # A created_at pinned after every fixture row's updated_at (_TS):
    # delete rows then deterministically take the resurrection branch
    # (upsert change + tombstone removal), so the plan shape is stable
    # regardless of the wall clock; the stale delete branch has its own
    # tests above.
    pinned = "2026-12-19T00:00:00+00:00"
    memories = [
        replace(
            _memory(content, project, memory_id=mid, topic_id="t1"),
            created_at=pinned,
        )
        for mid, project, content in specs
    ]
    unique = {mem.memory_id: mem for mem in memories}
    if len(unique) != len(memories):  # dedupe keeps ids unique for the plan
        memories = list(unique.values())
    push = ("p1", "p2")
    index = {
        mem.memory_id: "p1/general/unsorted/t1/f-" + mem.memory_id[:6] + ".md"
        for mem in memories[:1]
    }
    # The outbox coalesces by memory id — model that by resolving each
    # id once, with the op decided by the index.
    row_specs: dict[str, tuple[str | None, str]] = {}
    for i in range(n_rows):
        mem = memories[i % len(memories)] if memories else None
        mid = mem.memory_id if mem and i % 2 == 0 else _hash(f"ghost-{i}")
        row_specs[mid] = (
            mem.project if mem else "p1",
            "delete" if i % 3 == 0 else "upsert",
        )
    rows = [
        _row(mid, project=project, op=op) for mid, (project, op) in row_specs.items()
    ]
    plan = build_plan(rows, memories, index, push_projects=push, source_paths=False)

    ids = _ids(plan)
    assert len(ids) == len(set(ids))  # at most one change per memory
    assert set(ids) <= set(unique)  # every change is a real memory
    assert not set(plan.ack_ids) & set(plan.stray_ids)
    assert sorted(plan.ack_ids + plan.stray_ids) == sorted(row_specs)
    for change in plan.changes:
        record = change.record
        assert record is not None and "embedding" not in record
        mem = unique[record["key"]]
        if mem.memory_id in index:
            assert change.path == index[mem.memory_id]
            assert change.action is ClusterAction.REPLACE
        else:
            assert change.action is ClusterAction.WRITE
            assert change.path == layout.memory_path(
                project=mem.project,
                category=mem.category,
                subcategory=mem.subcategory,
                topic=mem.topic_id,
                text=mem.content,
                memory_id=mem.memory_id,
            )
    assert set(plan.fully_exported_projects) <= set(push)


# ---------------------------------------------------------------------------
# The async builder — real in-memory store, real outbox, real scan
# ---------------------------------------------------------------------------


def _store_with(memories: list[Memory]) -> RelationalStore:
    """A store holding *memories*, one topic per project upserted first
    (the schema enforces the topic foreign key)."""
    store = RelationalStore(":memory:")
    for project in sorted({mem.project for mem in memories}):
        asyncio.run(store.upsert_topic(f"t-{project}", project, project.title()))
    for mem in memories:
        asyncio.run(store.append(mem))
    return store


def test_wrapper_empty_everything_is_an_empty_plan(tmp_path: Path) -> None:
    """No rows, no memories, empty checkout: the plan is empty."""
    checkout = tmp_path / "cluster"
    checkout.mkdir()
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    plan = asyncio.run(
        build_push_plan(
            RelationalStore(":memory:"),
            outbox,
            ClusterFiles(checkout),
            ClusterConfig(remote="x", branch="main", projects=[], local_project="p"),
            source_paths=False,
        )
    )
    assert plan == PushPlan()


def test_wrapper_pending_row_plus_backfill(tmp_path: Path) -> None:
    """A pending row and a second missing memory both reach the plan;
    the row is acked, the backfill is not a row."""
    checkout = tmp_path / "cluster"
    checkout.mkdir()
    a = _memory("wrapper a", project="p1", topic_id="t-p1")
    b = _memory("wrapper b", project="p1", topic_id="t-p1")
    store = _store_with([a, b])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(a.memory_id, "p1", "upsert"))
    plan = asyncio.run(
        build_push_plan(
            store,
            outbox,
            ClusterFiles(checkout),
            ClusterConfig(
                remote="x", branch="main", projects=["p1"], local_project="local"
            ),
            source_paths=False,
        )
    )
    assert _ids(plan) == [a.memory_id, b.memory_id]  # row first, then backfill
    assert plan.ack_ids == (a.memory_id,)
    assert plan.stray_ids == ()


def test_wrapper_row_for_local_project_never_reaches_the_plan(tmp_path: Path) -> None:
    """The outbox query is scoped to the push set, so a local_project
    row is not returned — and its memory is never exported."""
    checkout = tmp_path / "cluster"
    checkout.mkdir()
    local = _memory("wrapper local", project="local", topic_id="t-local")
    store = _store_with([local])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(local.memory_id, "local", "upsert"))
    plan = asyncio.run(
        build_push_plan(
            store,
            outbox,
            ClusterFiles(checkout),
            ClusterConfig(
                remote="x", branch="main", projects=["p1"], local_project="local"
            ),
            source_paths=False,
        )
    )
    assert plan.changes == ()
    assert plan.ack_ids == ()
    assert plan.stray_ids == ()


def test_wrapper_stray_row_for_an_unknown_memory(tmp_path: Path) -> None:
    """A row for a memory no store knows comes back as a stray."""
    checkout = tmp_path / "cluster"
    checkout.mkdir()
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    ghost = _hash("wrapper ghost")
    asyncio.run(outbox.record(ghost, "p1", "upsert"))
    plan = asyncio.run(
        build_push_plan(
            RelationalStore(":memory:"),
            outbox,
            ClusterFiles(checkout),
            ClusterConfig(
                remote="x", branch="main", projects=["p1"], local_project="local"
            ),
            source_paths=False,
        )
    )
    assert plan.changes == ()
    assert plan.stray_ids == (ghost,)


# ---------------------------------------------------------------------------
# Push-cycle fixtures — real git (skipif), scripted fake transport
# ---------------------------------------------------------------------------

_HAS_GIT = shutil.which("git") is not None

_NEEDS_GIT = pytest.mark.skipif(
    not _HAS_GIT, reason="git executable not found; cycle tests need real git"
)


def _git(*args: str, cwd: Path | None = None) -> str:
    """Run a real git command synchronously for fixture setup.

    Test-only fixture code may drive git directly; the engine under
    test is the only thing held to create_subprocess_exec.
    """
    result = subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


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
    """Scripted ClusterTransport — ``push()`` pops the next result.

    An empty result list makes any push call an error, so a test that
    expects *no* push proves it by the transport never being asked.
    """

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


def _cluster_cfg(remote: str) -> ClusterConfig:
    return ClusterConfig(
        remote=remote, branch="main", projects=["p1"], local_project="local"
    )


def _run_cycle(
    store: RelationalStore,
    outbox: SQLiteOutbox,
    checkout: Path,
    transport: object,
    cluster: ClusterConfig,
) -> object:
    return asyncio.run(
        run_push(
            store,
            outbox,
            ClusterFiles(checkout),
            transport,
            cluster,
            checkout=checkout,
            source_paths=False,
            now="2026-12-18T00:00:00+00:00",
        )
    )


# ---------------------------------------------------------------------------
# The cycle — first sync, empty plan, strays
# ---------------------------------------------------------------------------


@_NEEDS_GIT
def test_first_sync_commits_pushes_acks_and_saves_state(tmp_path: Path) -> None:
    """The full happy path against real git: files land on the remote
    with the fixed count-only message, rows are acknowledged, and the
    state file records the pushed HEAD, the run stamp and the union of
    exported projects."""
    remote = _init_bare_remote(tmp_path)
    checkout = _clone_checkout(tmp_path, remote, "checkout")
    a = _memory("cycle a", project="p1", topic_id="t-p1")
    b = _memory("cycle b", project="p1", topic_id="t-p1")
    store = _store_with([a, b])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(a.memory_id, "p1", "upsert"))
    save(checkout, SyncState(exported_projects=("legacy",)))  # union source
    cluster = _cluster_cfg(str(remote))
    transport = GitClusterTransport(cluster, checkout)

    report = _run_cycle(store, outbox, checkout, transport, cluster)

    assert report.noop is False
    assert report.pushed is True
    assert report.committed is True
    assert report.written == 2
    # Only row `a` was recorded; `b` backfills with no row to ack.
    assert report.acknowledged == 1
    assert report.state_saved is True
    assert report.retries == 0
    head = _git("-C", str(checkout), "rev-parse", "HEAD")
    assert report.head == head
    # The fixed commit-message form — a count only, never content.
    assert _git("-C", str(checkout), "log", "-1", "--format=%s") == (
        "cluster: push 2 memories"
    )
    # Both memory files are on the remote — plus the bootstrap root
    # files the first push committed (audit gap 3).
    remote_paths = _git("-C", str(remote), "ls-tree", "-r", "--name-only", "main")
    assert set(remote_paths.splitlines()) == {
        layout.memory_path(
            project=m.project,
            category=None,
            subcategory=None,
            topic=m.topic_id,
            text=m.content,
            memory_id=m.memory_id,
        )
        for m in (a, b)
    } | {"cluster.json", ".gitattributes"}
    # Rows acknowledged; state recorded.
    assert asyncio.run(outbox.pending_count()) == 0
    state = load(checkout)
    assert state.last_synced_commit == head
    assert state.last_run == "2026-12-18T00:00:00+00:00"
    assert state.exported_projects == ("legacy", "p1")


def test_empty_plan_makes_no_commit_and_no_push(tmp_path: Path) -> None:
    """No changes and no strays: nothing is applied, committed, pushed
    or written — §3.4 "a sync that changes nothing makes no commit and
    no push".  The checkout is not even a git repo, so any git call
    would fail the test."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    transport = _FakeTransport([])
    report = _run_cycle(
        RelationalStore(":memory:"),
        SQLiteOutbox(tmp_path / "outbox.db"),
        checkout,
        transport,
        _cluster_cfg("unused"),
    )
    assert report.noop is True
    assert transport.push_calls == 0
    assert not state_path(checkout).exists()


def test_stray_only_acks_without_commit_or_push(tmp_path: Path) -> None:
    """A stray row is dropped and acknowledged at once — it writes
    nothing to the cluster, so there is no commit and no push."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    transport = _FakeTransport([])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    ghost = _hash("cycle ghost")
    asyncio.run(outbox.record(ghost, "p1", "upsert"))

    report = _run_cycle(
        RelationalStore(":memory:"), outbox, checkout, transport, _cluster_cfg("x")
    )

    assert report.noop is False
    assert report.acknowledged == 1
    assert report.committed is False
    assert report.pushed is False
    assert transport.push_calls == 0
    assert asyncio.run(outbox.pending_count()) == 0
    assert not state_path(checkout).exists()


@_NEEDS_GIT
def test_first_push_bootstraps_the_root_files(tmp_path: Path) -> None:
    """A first push into an empty cluster leaves the manifest and the
    gitattributes behind (outcome audit gap 3): the remote holds
    ``cluster.json`` and ``.gitattributes`` alongside the memory file,
    the manifest carries the codec's bytes, and a fresh clone of the
    remote sees both in its working tree — the first sync of a real
    cluster now produces the §3.2 root files instead of a bare tree."""
    remote = _init_bare_remote(tmp_path)
    checkout = _clone_checkout(tmp_path, remote, "checkout")
    a = _memory("bootstrap a", project="p1", topic_id="t-p1")
    store = _store_with([a])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(a.memory_id, "p1", "upsert"))
    cluster = _cluster_cfg(str(remote))
    transport = GitClusterTransport(cluster, checkout)

    report = _run_cycle(store, outbox, checkout, transport, cluster)

    assert report.pushed is True
    assert report.committed is True
    remote_files = _git("-C", str(remote), "ls-tree", "-r", "--name-only", "main")
    assert "cluster.json" in remote_files.splitlines()
    assert ".gitattributes" in remote_files.splitlines()
    # The manifest on the remote is the codec's bytes (whitespace aside
    # — the git plumbing strips the capture).
    assert _git("-C", str(remote), "show", "main:cluster.json") == (
        codec.encode_manifest().decode("utf-8").strip()
    )
    fresh = _clone_checkout(tmp_path, remote, "fresh")
    assert (fresh / "cluster.json").is_file()
    assert (fresh / ".gitattributes").is_file()
    store.close()


@_NEEDS_GIT
def test_second_push_bootstraps_idempotently_without_churn(tmp_path: Path) -> None:
    """The bootstrap is idempotent (audit gap 3): the second sync finds
    the root files in place — identical bytes are not rewritten (mtimes
    survive), the plan is empty, and the run is a noop with no new
    commit on the remote."""
    remote = _init_bare_remote(tmp_path)
    checkout = _clone_checkout(tmp_path, remote, "checkout")
    a = _memory("bootstrap b", project="p1", topic_id="t-p1")
    store = _store_with([a])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(a.memory_id, "p1", "upsert"))
    cluster = _cluster_cfg(str(remote))
    transport = GitClusterTransport(cluster, checkout)

    first = _run_cycle(store, outbox, checkout, transport, cluster)
    assert first.pushed is True
    head_before = _git("-C", str(remote), "rev-parse", "main")
    manifest_mtime = (checkout / "cluster.json").stat().st_mtime_ns
    gitattr_mtime = (checkout / ".gitattributes").stat().st_mtime_ns

    # Nothing pending and p1 fully exported: the plan is empty.
    second = _run_cycle(store, outbox, checkout, transport, cluster)
    assert second.noop is True
    assert second.pushed is False
    assert _git("-C", str(remote), "rev-parse", "main") == head_before
    assert (checkout / "cluster.json").stat().st_mtime_ns == manifest_mtime
    assert (checkout / ".gitattributes").stat().st_mtime_ns == gitattr_mtime
    store.close()


@_NEEDS_GIT
def test_pull_tolerates_a_manifest_less_cluster(tmp_path: Path) -> None:
    """The landed pull behaviour, documented (outcome audit gap 3):
    pull never reads ``cluster.json`` — a cluster without the manifest
    pulls fine, because the import is header-recognised memory files
    over changed paths and the manifest validation lives in
    ``ClusterFiles.bootstrap`` (the push side, which now calls it).  A
    real first sync therefore gets its manifest from the push-side
    bootstrap; this test pins that its absence never breaks a pull."""
    remote = _init_bare_remote(tmp_path)
    seed = _clone_checkout(tmp_path, remote, "seed")
    # A valid memory file on the remote — and deliberately no
    # cluster.json/.gitattributes (the seed never ran a push).
    content = "manifest-less memory"
    record = {
        "type": "memory",
        "key": _hash(content),
        "content": content,
        "provenance": {"source_uri": None, "span": None, "observed_at": None},
        "event_from": None,
        "event_to": None,
        "expired_at": None,
        "topic": "t-p1",
        "importance": 1.0,
        "project": "p1",
    }
    rel = layout.memory_path(
        project="p1",
        category=None,
        subcategory=None,
        topic="t-p1",
        text=content,
        memory_id=_hash(content),
    )
    (seed / rel).parent.mkdir(parents=True, exist_ok=True)
    (seed / rel).write_bytes(codec.encode_memory_file(record))
    _git("-C", str(seed), "add", rel)
    _git("-C", str(seed), "commit", "-m", "seed the memory")
    _git("-C", str(seed), "push", "-q", "origin", "HEAD:refs/heads/main")
    remote_files = _git("-C", str(remote), "ls-tree", "-r", "--name-only", "main")
    assert "cluster.json" not in remote_files.splitlines()

    cluster = _cluster_cfg(str(remote))
    fresh = _clone_checkout(tmp_path, remote, "fresh")
    store = RelationalStore(str(tmp_path / "fresh.db"))
    outbox = SQLiteOutbox(tmp_path / "fresh-outbox.db")
    report = asyncio.run(
        run_pull(
            store,
            outbox,
            GitClusterTransport(cluster, fresh),
            cluster,
            cluster_name="cluster",
            checkout=fresh,
            provider=FakeEmbedder(dim=8),
            vector_index=_RecordingIndex(),
            now="2026-12-19T00:00:00+00:00",
        )
    )
    assert report.imported == 1
    assert asyncio.run(store.find_memory(_hash(content))) is not None
    store.close()


@_NEEDS_GIT
def test_foreign_untracked_file_is_never_committed_or_pushed(tmp_path: Path) -> None:
    """A foreign untracked file in the checkout is never swept into the
    cluster commit — staging is scoped to the plan's wing roots, so the
    file stays untracked and absent from the remote after a successful
    push.  A later run whose plan is fully skipped (the tree dirty only
    from the foreign file) makes no commit either."""
    remote = _init_bare_remote(tmp_path)
    checkout = _clone_checkout(tmp_path, remote, "checkout")
    (checkout / "team-notes.txt").write_text("secret team notes\n", encoding="utf-8")
    a = _memory("foreign a", project="p1", topic_id="t-p1")
    store = _store_with([a])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(a.memory_id, "p1", "upsert"))
    cluster = _cluster_cfg(str(remote))
    transport = GitClusterTransport(cluster, checkout)

    first = _run_cycle(store, outbox, checkout, transport, cluster)
    assert first.pushed is True
    assert first.committed is True
    # The foreign file is still untracked; the memory landed, the notes
    # did not.
    assert _git("-C", str(checkout), "status", "--porcelain") == "?? team-notes.txt"
    memory_path = layout.memory_path(
        project=a.project,
        category=None,
        subcategory=None,
        topic=a.topic_id,
        text=a.content,
        memory_id=a.memory_id,
    )
    head_files = _git("-C", str(checkout), "ls-tree", "-r", "--name-only", "HEAD")
    assert memory_path in head_files.splitlines()
    assert "team-notes.txt" not in head_files.splitlines()
    remote_files = _git("-C", str(remote), "ls-tree", "-r", "--name-only", "main")
    assert "team-notes.txt" not in remote_files.splitlines()
    assert memory_path in remote_files.splitlines()

    # The crash replay: the row is pending again and the plan is fully
    # skipped — the tree is dirty only from the foreign file, so this
    # run commits nothing and pushes nothing new.
    asyncio.run(outbox.record(a.memory_id, "p1", "upsert"))
    second = _run_cycle(store, outbox, checkout, transport, cluster)
    assert second.pushed is True
    assert second.committed is False
    assert _git("-C", str(checkout), "status", "--porcelain") == "?? team-notes.txt"


@_NEEDS_GIT
def test_judgment_files_are_staged_committed_and_pushed(tmp_path: Path) -> None:
    """The judge pass's judgment files ride the cluster commit
    (outcome-audit gap 2): ``judgments/`` joins the staging roots when
    the checkout holds files, the files land on the remote, and the
    commit-message count stays the memory-only form — judgments are not
    plan changes.  ``scan()`` still ignores them (it walks ``*.md``)."""
    remote = _init_bare_remote(tmp_path)
    checkout = _clone_checkout(tmp_path, remote, "checkout")
    a = _memory("judgment a", project="p1", topic_id="t-p1")
    b = _memory("judgment b", project="p1", topic_id="t-p1")
    store = _store_with([a, b])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(a.memory_id, "p1", "upsert"))
    # The judge pass wrote the judgment before the push (cycle order:
    # pull → judge → push) — untracked in the checkout at push time.
    assert write_judgment(checkout, a.memory_id, b.memory_id, "same", 0.9) is True
    cluster = _cluster_cfg(str(remote))
    transport = GitClusterTransport(cluster, checkout)

    report = _run_cycle(store, outbox, checkout, transport, cluster)

    assert report.pushed is True
    assert report.committed is True
    assert report.written == 2
    # The fixed count-only message form — 2 memories; the judgment is
    # NOT counted (judgments are not plan changes).
    assert _git("-C", str(checkout), "log", "-1", "--format=%s") == (
        "cluster: push 2 memories"
    )
    judgment_rel = judgment_path(a.memory_id)
    remote_files = _git("-C", str(remote), "ls-tree", "-r", "--name-only", "main")
    assert judgment_rel in remote_files.splitlines()
    # Everything is committed — the judgment is not left untracked.
    assert _git("-C", str(checkout), "status", "--porcelain") == ""
    assert (checkout / judgment_rel).read_bytes() == codec.encode_judgment(
        a.memory_id, b.memory_id, "same", 0.9
    )
    # scan() still ignores judgment files (it walks *.md only).
    index = ClusterFiles(checkout).scan()
    assert judgment_rel not in index.by_id.values()
    assert judgment_rel not in index.skipped


@_NEEDS_GIT
def test_empty_judgments_dir_never_joins_the_staging_roots(tmp_path: Path) -> None:
    """An existing but EMPTY ``judgments/`` directory does not join the
    staging roots — the root joins only when files exist — and the push
    proceeds normally (``git add`` must never see a pathspec that
    matches nothing)."""
    remote = _init_bare_remote(tmp_path)
    checkout = _clone_checkout(tmp_path, remote, "checkout")
    (checkout / "judgments").mkdir()
    a = _memory("empty judgments a", project="p1", topic_id="t-p1")
    store = _store_with([a])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(a.memory_id, "p1", "upsert"))
    cluster = _cluster_cfg(str(remote))
    transport = GitClusterTransport(cluster, checkout)

    report = _run_cycle(store, outbox, checkout, transport, cluster)

    assert report.pushed is True
    assert report.committed is True
    memory_path = layout.memory_path(
        project=a.project,
        category=None,
        subcategory=None,
        topic=a.topic_id,
        text=a.content,
        memory_id=a.memory_id,
    )
    remote_files = _git("-C", str(remote), "ls-tree", "-r", "--name-only", "main")
    assert memory_path in remote_files.splitlines()
    assert not any(p.startswith("judgments") for p in remote_files.splitlines())


# ---------------------------------------------------------------------------
# The cycle — crash replay and rejection replay
# ---------------------------------------------------------------------------


@_NEEDS_GIT
def test_crash_between_commit_and_ack_replays_as_noop(tmp_path: Path) -> None:
    """A row still pending after a successful push (the acknowledge
    was lost to a crash) repeats the same plan as no-ops: the apply
    skips identical bytes, no commit is made, the push is up-to-date
    and the rows are acknowledged."""
    remote = _init_bare_remote(tmp_path)
    checkout = _clone_checkout(tmp_path, remote, "checkout")
    a = _memory("crash a", project="p1", topic_id="t-p1")
    store = _store_with([a])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(a.memory_id, "p1", "upsert"))
    cluster = _cluster_cfg(str(remote))
    transport = GitClusterTransport(cluster, checkout)

    first = _run_cycle(store, outbox, checkout, transport, cluster)
    assert first.pushed is True
    assert first.committed is True
    head = _git("-C", str(checkout), "rev-parse", "HEAD")
    count = _git("-C", str(checkout), "rev-list", "--count", "HEAD")

    # The crash: the push landed, the acknowledge did not.
    asyncio.run(outbox.record(a.memory_id, "p1", "upsert"))
    second = _run_cycle(store, outbox, checkout, transport, cluster)

    assert second.pushed is True
    assert second.committed is False
    assert second.written == 0
    assert second.skipped == 1
    assert second.head == head
    assert _git("-C", str(checkout), "rev-list", "--count", "HEAD") == count
    assert asyncio.run(outbox.pending_count()) == 0
    assert load(checkout).last_synced_commit == head


@_NEEDS_GIT
def test_replay_after_rejection_succeeds_fake_transport(tmp_path: Path) -> None:
    """A rejected push (fake transport, first push False) replays the
    same plan object on the remote tree: fetch + reset land the
    checkout on the remote tip, the plan is re-applied on top, and the
    second push succeeds — one retry, two push calls."""
    remote = _init_bare_remote(tmp_path)
    seed = _clone_checkout(tmp_path, remote, "seed")
    _commit_and_push(seed, "a.md")
    checkout = _clone_checkout(tmp_path, remote, "checkout")  # at a.md
    _commit_and_push(seed, "b.md")  # the remote moves ahead
    remote_tip = _git("-C", str(remote), "rev-parse", "main")

    a = _memory("replay a", project="p1", topic_id="t-p1")
    store = _store_with([a])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(a.memory_id, "p1", "upsert"))
    transport = _FakeTransport([False, True])

    report = _run_cycle(store, outbox, checkout, transport, _cluster_cfg(str(remote)))

    assert report.pushed is True
    assert report.retries == 1
    assert transport.push_calls == 2
    # The replay commit sits directly on the remote tree, and the
    # checkout holds the remote's files plus the re-applied plan.
    assert _git("-C", str(checkout), "rev-parse", "HEAD~1") == remote_tip
    tree = _git("-C", str(checkout), "ls-tree", "-r", "--name-only", "HEAD")
    assert set(tree.splitlines()) == {
        "a.md",
        "b.md",
        layout.memory_path(
            project=a.project,
            category=None,
            subcategory=None,
            topic=a.topic_id,
            text=a.content,
            memory_id=a.memory_id,
        ),
    }
    assert asyncio.run(outbox.pending_count()) == 0


@_NEEDS_GIT
def test_real_rejection_replays_same_plan_and_succeeds(tmp_path: Path) -> None:
    """The §3.8 clause against real git: a push rejected because the
    remote moved replays the same plan on the remote tree and lands —
    the remote ends up with both the other member's file and the
    memory."""
    remote = _init_bare_remote(tmp_path)
    seed = _clone_checkout(tmp_path, remote, "seed")
    _commit_and_push(seed, "a.md")
    checkout = _clone_checkout(tmp_path, remote, "checkout")  # at a.md
    _commit_and_push(seed, "b.md")  # the remote moves after the clone

    a = _memory("real replay a", project="p1", topic_id="t-p1")
    store = _store_with([a])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(a.memory_id, "p1", "upsert"))
    cluster = _cluster_cfg(str(remote))
    transport = GitClusterTransport(cluster, checkout)

    report = _run_cycle(store, outbox, checkout, transport, cluster)

    assert report.pushed is True
    assert report.retries == 1
    remote_paths = _git("-C", str(remote), "ls-tree", "-r", "--name-only", "main")
    memory_path = layout.memory_path(
        project=a.project,
        category=None,
        subcategory=None,
        topic=a.topic_id,
        text=a.content,
        memory_id=a.memory_id,
    )
    assert set(remote_paths.splitlines()) == {"a.md", "b.md", memory_path}
    assert asyncio.run(outbox.pending_count()) == 0


@_NEEDS_GIT
def test_replay_stops_after_two_retries_and_reports(tmp_path: Path) -> None:
    """A rejection that never resolves exhausts the bounded replay
    (two retries, three pushes), stops, and leaves the rows pending —
    no acknowledge, no state write."""
    remote = _init_bare_remote(tmp_path)
    seed = _clone_checkout(tmp_path, remote, "seed")
    _commit_and_push(seed, "a.md")
    checkout = _clone_checkout(tmp_path, remote, "checkout")
    _commit_and_push(seed, "b.md")  # every real push would be rejected too

    a = _memory("giveup a", project="p1", topic_id="t-p1")
    store = _store_with([a])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(a.memory_id, "p1", "upsert"))
    transport = _FakeTransport([False, False, False, False])

    report = _run_cycle(store, outbox, checkout, transport, _cluster_cfg(str(remote)))

    assert report.pushed is False
    assert report.retries == 2
    assert transport.push_calls == 3  # initial push + two replays
    assert asyncio.run(outbox.pending_count()) == 1  # rows stay pending
    assert not state_path(checkout).exists()


# ---------------------------------------------------------------------------
# The cycle — tombstones (segment 3.16)
# ---------------------------------------------------------------------------


@_NEEDS_GIT
def test_delete_cycle_removes_file_pushes_tombstone_and_acks(
    tmp_path: Path,
) -> None:
    """The full delete path against real git: the memory file is
    removed, the tombstone (id + delete time, never content) lands on
    the remote under ``tombstones/``, the commit message counts the
    tombstone entry, and the row is acknowledged."""
    remote = _init_bare_remote(tmp_path)
    checkout = _clone_checkout(tmp_path, remote, "checkout")
    a = _memory("delete cycle a", project="p1", topic_id="t-p1")
    store = _store_with([a])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(a.memory_id, "p1", "upsert"))
    cluster = _cluster_cfg(str(remote))
    transport = GitClusterTransport(cluster, checkout)

    first = _run_cycle(store, outbox, checkout, transport, cluster)
    assert first.pushed is True
    assert first.committed is True

    # The forget: the delete row is recorded, and the next cycle pushes
    # the deletion — the file out, the tombstone in.
    asyncio.run(outbox.record(a.memory_id, "p1", "delete"))
    deleted_at = asyncio.run(outbox.pending(["p1"]))[0].updated_at
    second = _run_cycle(store, outbox, checkout, transport, cluster)

    assert second.pushed is True
    assert second.committed is True
    assert second.removed == 1
    assert second.tombstones_written == 1
    memory_path = layout.memory_path(
        project=a.project,
        category=None,
        subcategory=None,
        topic=a.topic_id,
        text=a.content,
        memory_id=a.memory_id,
    )
    remote_files = _git("-C", str(remote), "ls-tree", "-r", "--name-only", "main")
    assert memory_path not in remote_files.splitlines()
    assert f"tombstones/{a.memory_id}.json" in remote_files.splitlines()
    # The tombstone carries id and delete time — and never content.
    tombstone_bytes = (checkout / "tombstones" / f"{a.memory_id}.json").read_bytes()
    assert codec.decode_tombstone(tombstone_bytes) == {
        "memory_id": a.memory_id,
        "deleted_at": deleted_at,
    }
    assert a.content.encode("utf-8") not in tombstone_bytes
    # The commit counts the tombstone entry: REMOVE + tombstone = 2.
    assert _git("-C", str(checkout), "log", "-1", "--format=%s") == (
        "cluster: push 2 memories"
    )
    assert asyncio.run(outbox.pending_count()) == 0


@_NEEDS_GIT
def test_never_synced_delete_pushes_a_harmless_tombstone(tmp_path: Path) -> None:
    """A delete row for a memory the store never held still tombstones
    — no memory file anywhere, the tombstone lands on the remote, the
    row is acknowledged, and the cycle is otherwise uneventful."""
    remote = _init_bare_remote(tmp_path)
    checkout = _clone_checkout(tmp_path, remote, "checkout")
    store = RelationalStore(":memory:")
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    gone = _hash("never synced")
    asyncio.run(outbox.record(gone, "p1", "delete"))
    cluster = _cluster_cfg(str(remote))
    transport = GitClusterTransport(cluster, checkout)

    report = _run_cycle(store, outbox, checkout, transport, cluster)

    assert report.pushed is True
    assert report.committed is True
    assert report.written == 0
    assert report.tombstones_written == 1
    remote_files = _git("-C", str(remote), "ls-tree", "-r", "--name-only", "main")
    # The bootstrap root files ride the first commit (audit gap 3).
    assert remote_files.splitlines() == [
        ".gitattributes",
        "cluster.json",
        f"tombstones/{gone}.json",
    ]
    assert asyncio.run(outbox.pending_count()) == 0


@_NEEDS_GIT
def test_resurrected_memory_rewrites_the_file_and_clears_the_tombstone(
    tmp_path: Path,
) -> None:
    """A memory re-saved after the forget (created_at newer than the
    pending delete row) resurrects through the upsert path: the file is
    written again and the tombstone from the earlier delete is removed
    from the checkout and the remote."""
    remote = _init_bare_remote(tmp_path)
    checkout = _clone_checkout(tmp_path, remote, "checkout")
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    cluster = _cluster_cfg(str(remote))

    # The first forget: a stale delete row tombstones the memory.
    old = replace(
        _memory("resurrect cycle", project="p1", topic_id="t-p1"),
        created_at="2000-01-01T00:00:00+00:00",
    )
    store1 = _store_with([old])
    asyncio.run(outbox.record(old.memory_id, "p1", "delete"))
    first = _run_cycle(
        store1, outbox, checkout, GitClusterTransport(cluster, checkout), cluster
    )
    assert first.pushed is True
    assert (checkout / "tombstones" / f"{old.memory_id}.json").is_file()

    # The re-save: the same id stored again, postdating the delete row.
    fresh = replace(old, created_at="2999-01-01T00:00:00+00:00")
    store2 = _store_with([fresh])
    asyncio.run(outbox.record(fresh.memory_id, "p1", "delete"))
    second = _run_cycle(
        store2, outbox, checkout, GitClusterTransport(cluster, checkout), cluster
    )

    assert second.pushed is True
    assert second.tombstones_removed == 1
    memory_path = layout.memory_path(
        project=fresh.project,
        category=None,
        subcategory=None,
        topic=fresh.topic_id,
        text=fresh.content,
        memory_id=fresh.memory_id,
    )
    head_files = _git("-C", str(checkout), "ls-tree", "-r", "--name-only", "HEAD")
    assert memory_path in head_files.splitlines()
    assert f"tombstones/{old.memory_id}.json" not in head_files.splitlines()
    remote_files = _git("-C", str(remote), "ls-tree", "-r", "--name-only", "main")
    assert f"tombstones/{old.memory_id}.json" not in remote_files.splitlines()
    assert memory_path in remote_files.splitlines()


@_NEEDS_GIT
def test_replay_after_reset_rewrites_the_tombstone(tmp_path: Path) -> None:
    """The replay's ``reset --hard`` wipes the committed tombstone
    file; the replay re-applies it from the same plan object, and the
    push lands with the tombstone on the remote tree."""
    remote = _init_bare_remote(tmp_path)
    seed = _clone_checkout(tmp_path, remote, "seed")
    _commit_and_push(seed, "a.md")
    checkout = _clone_checkout(tmp_path, remote, "checkout")  # at a.md
    _commit_and_push(seed, "b.md")  # the remote moves ahead
    remote_tip = _git("-C", str(remote), "rev-parse", "main")

    a = _memory("replay tombstone a", project="p1", topic_id="t-p1")
    store = _store_with([a])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(a.memory_id, "p1", "delete"))
    transport = _FakeTransport([False, True])

    report = _run_cycle(store, outbox, checkout, transport, _cluster_cfg(str(remote)))

    assert report.pushed is True
    assert report.retries == 1
    assert transport.push_calls == 2
    assert report.tombstones_written == 1
    # The replay commit sits directly on the remote tree and carries
    # the re-written tombstone.
    assert _git("-C", str(checkout), "rev-parse", "HEAD~1") == remote_tip
    tree = _git("-C", str(checkout), "ls-tree", "-r", "--name-only", "HEAD")
    assert set(tree.splitlines()) == {
        "a.md",
        "b.md",
        f"tombstones/{a.memory_id}.json",
    }
    assert asyncio.run(outbox.pending_count()) == 0


@_NEEDS_GIT
def test_replay_rebuilds_the_plan_against_the_reset_tree(tmp_path: Path) -> None:
    """The wedge the stale-index replay used to leave (review fix):
    the remote relocates the memory file between our pull and our
    push, the push is rejected, and the replay rebuilds the plan
    against the post-reset tree — the file lands where the remote
    actually holds it, not as a duplicate at the stale path."""
    remote = _init_bare_remote(tmp_path)
    seed = _clone_checkout(tmp_path, remote, "seed")
    checkout = _clone_checkout(tmp_path, remote, "checkout")
    cluster = _cluster_cfg(str(remote))
    transport = GitClusterTransport(cluster, checkout)

    a = _memory("rebuild replay a", project="p1", topic_id="t-p1")
    store = _store_with([a])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(a.memory_id, "p1", "upsert"))

    first = _run_cycle(store, outbox, checkout, transport, cluster)
    assert first.pushed is True
    stale_path = layout.memory_path(
        project=a.project,
        category=None,
        subcategory=None,
        topic=a.topic_id,
        text=a.content,
        memory_id=a.memory_id,
    )
    remote_files = _git("-C", str(remote), "ls-tree", "-r", "--name-only", "main")
    assert stale_path in remote_files.splitlines()

    # The remote relocates the file while our checkout sits at the
    # old tip — a rename inside the same wing (the cluster namespace
    # jail fixes the path shape, so the move stays in-directory).
    _git("-C", str(seed), "pull", "-q", "origin", "main")
    new_path = stale_path.rsplit("/", 1)[0] + "/relocated.md"
    _git("-C", str(seed), "mv", stale_path, new_path)
    _git("-C", str(seed), "commit", "-m", "relocate the memory file")
    _git("-C", str(seed), "push", "-q", "origin", "HEAD:refs/heads/main")

    # A fresh upsert row keeps the next push non-empty; the push is
    # rejected (the remote moved) and the replay rebuilds.
    asyncio.run(outbox.record(a.memory_id, "p1", "upsert"))
    second = _run_cycle(store, outbox, checkout, transport, cluster)

    assert second.pushed is True
    assert second.retries == 1
    remote_files = _git("-C", str(remote), "ls-tree", "-r", "--name-only", "main")
    # The file lands at its relocated path only — the stale plan's
    # path would have planted a second copy of the same memory id.
    # The bootstrap root files are on the remote from the first push.
    assert remote_files.splitlines() == [".gitattributes", "cluster.json", new_path]
    head_files = _git("-C", str(checkout), "ls-tree", "-r", "--name-only", "HEAD")
    assert head_files.splitlines() == [".gitattributes", "cluster.json", new_path]
    assert asyncio.run(outbox.pending_count()) == 0


@_NEEDS_GIT
def test_a_second_delete_of_a_tombstoned_memory_is_not_rechurned(
    tmp_path: Path,
) -> None:
    """The tombstone echo (review fix): a delete row recorded after
    the remote already holds the tombstone keeps the remote's
    ``deleted_at`` — the tombstone bytes stay identical, the apply
    skips the write, no new commit churns the cluster, and the row is
    acknowledged."""
    remote = _init_bare_remote(tmp_path)
    checkout = _clone_checkout(tmp_path, remote, "checkout")
    a = _memory("echo a", project="p1", topic_id="t-p1")
    store = _store_with([a])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    cluster = _cluster_cfg(str(remote))
    transport = GitClusterTransport(cluster, checkout)

    asyncio.run(outbox.record(a.memory_id, "p1", "upsert"))
    first = _run_cycle(store, outbox, checkout, transport, cluster)
    assert first.pushed is True

    # The forget: the tombstone lands on the remote under its first
    # delete time.
    asyncio.run(outbox.record(a.memory_id, "p1", "delete"))
    deleted_at = asyncio.run(outbox.pending(["p1"]))[0].updated_at
    second = _run_cycle(store, outbox, checkout, transport, cluster)
    assert second.pushed is True
    tombstone_file = checkout / "tombstones" / f"{a.memory_id}.json"
    original = tombstone_file.read_bytes()
    assert codec.decode_tombstone(original)["deleted_at"] == deleted_at

    # A second delete row — a pull-side forget echoes a newer row
    # timestamp; the remote tombstone must not be rewritten under it.
    asyncio.run(outbox.record(a.memory_id, "p1", "delete"))
    third = _run_cycle(store, outbox, checkout, transport, cluster)

    assert third.pushed is True
    assert third.committed is False  # byte-identical: nothing to commit
    assert third.tombstones_written == 0
    assert third.tombstones_skipped == 1
    assert tombstone_file.read_bytes() == original  # the remote's time survives
    assert asyncio.run(outbox.pending_count()) == 0


# ---------------------------------------------------------------------------
# The real-store forget flows (reviewer fix) — forget deletes the store
# row; the re-save lands an upsert row
# ---------------------------------------------------------------------------


class _RecordingIndex:
    """Minimal vector-index stand-in recording indexed ids (pull side)."""

    def __init__(self) -> None:
        self.indexed: list[str] = []

    async def index_memory(self, memory_id: str, embedding: list[float]) -> None:
        self.indexed.append(memory_id)


def _file_store(db_path: Path, outbox: SQLiteOutbox) -> RelationalStore:
    """A file-backed store wired to *outbox* the way production wires
    it — ``store.append``/``store.forget`` record their rows through
    the same outbox the cycle reads (the FK topic is upserted by the
    caller)."""
    return RelationalStore(str(db_path), outbox=outbox)


@_NEEDS_GIT
def test_forget_then_push_removes_the_file_despite_the_store_losing_it(
    tmp_path: Path,
) -> None:
    """The real forget flow: ``store.forget`` deletes the store row and
    records the delete row through the wired outbox — the cluster still
    indexes the file, so the next cycle plans the REMOVE regardless of
    the store no longer knowing the memory, and pushes the tombstone;
    the remote ends up holding the tombstone only."""
    remote = _init_bare_remote(tmp_path)
    checkout = _clone_checkout(tmp_path, remote, "checkout")
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    store = _file_store(tmp_path / "mem.db", outbox)
    asyncio.run(store.upsert_topic("t-p1", "p1", "P1"))
    mem = _memory("forget me", project="p1", topic_id="t-p1")
    asyncio.run(store.append(mem))  # records the upsert row
    cluster = _cluster_cfg(str(remote))
    transport = GitClusterTransport(cluster, checkout)

    first = _run_cycle(store, outbox, checkout, transport, cluster)
    assert first.pushed is True
    assert first.written == 1

    # The real forget: the store row is gone and the pending row is a
    # delete — no hand-recorded row, no memory left stored.
    asyncio.run(store.forget(mem.memory_id))
    assert asyncio.run(store.find_memory(mem.memory_id)) is None
    pending = asyncio.run(outbox.pending(["p1"]))
    assert [(r.memory_id, r.op) for r in pending] == [(mem.memory_id, "delete")]

    second = _run_cycle(store, outbox, checkout, transport, cluster)
    assert second.pushed is True
    assert second.removed == 1
    assert second.tombstones_written == 1
    memory_path = layout.memory_path(
        project=mem.project,
        category=None,
        subcategory=None,
        topic=mem.topic_id,
        text=mem.content,
        memory_id=mem.memory_id,
    )
    remote_files = _git("-C", str(remote), "ls-tree", "-r", "--name-only", "main")
    assert memory_path not in remote_files.splitlines()
    assert f"tombstones/{mem.memory_id}.json" in remote_files.splitlines()
    # REMOVE + tombstone — the count-only commit form.
    assert _git("-C", str(checkout), "log", "-1", "--format=%s") == (
        "cluster: push 2 memories"
    )
    assert asyncio.run(outbox.pending_count()) == 0
    store.close()


@_NEEDS_GIT
def test_forget_then_resave_then_push_repropagates_and_clears_the_tombstone(
    tmp_path: Path,
) -> None:
    """The re-propagation flow: a forget pushes the tombstone (file
    out), a re-save postdating the tombstone lands a single upsert
    row through the store, and the next cycle re-adds the file AND
    removes the tombstone from checkout and remote — so a fresh
    member's first pull imports the memory instead of its tombstone
    pass excluding it."""
    remote = _init_bare_remote(tmp_path)
    checkout = _clone_checkout(tmp_path, remote, "checkout")
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    store = _file_store(tmp_path / "mem.db", outbox)
    asyncio.run(store.upsert_topic("t-p1", "p1", "P1"))
    mem = _memory("resave me", project="p1", topic_id="t-p1")
    asyncio.run(store.append(mem))
    cluster = _cluster_cfg(str(remote))
    transport = GitClusterTransport(cluster, checkout)

    # Push 1: the file lands.
    assert _run_cycle(store, outbox, checkout, transport, cluster).pushed is True

    # Forget + push 2: file out, tombstone in (checkout and remote).
    asyncio.run(store.forget(mem.memory_id))
    second = _run_cycle(store, outbox, checkout, transport, cluster)
    assert second.removed == 1
    assert second.tombstones_written == 1
    tombstone_rel = f"tombstones/{mem.memory_id}.json"
    assert (checkout / tombstone_rel).exists()

    # The re-save: the store appends the memory again and the pending
    # row is a single upsert — the op the outbox records for a re-save.
    # The re-save must postdate the tombstone (review rule: a local
    # ``created_at`` that does not postdate the remote ``deleted_at``
    # is a stale copy, not a re-save — ``_superseded_by_tombstone``).
    resaved = replace(mem, created_at="2999-01-01T00:00:00+00:00")
    asyncio.run(store.append(resaved))
    pending = asyncio.run(outbox.pending(["p1"]))
    assert [(r.memory_id, r.op) for r in pending] == [(mem.memory_id, "upsert")]

    # Push 3: the file is back and the tombstone is gone — from the
    # checkout and from the remote.
    third = _run_cycle(store, outbox, checkout, transport, cluster)
    assert third.pushed is True
    assert third.written == 1
    assert third.tombstones_removed == 1
    assert not (checkout / tombstone_rel).exists()
    memory_path = layout.memory_path(
        project=mem.project,
        category=None,
        subcategory=None,
        topic=mem.topic_id,
        text=mem.content,
        memory_id=mem.memory_id,
    )
    remote_files = _git("-C", str(remote), "ls-tree", "-r", "--name-only", "main")
    assert memory_path in remote_files.splitlines()
    assert tombstone_rel not in remote_files.splitlines()
    assert asyncio.run(outbox.pending_count()) == 0

    # A fresh member's first pull imports the memory — the tombstone no
    # longer stands in the way of its file.
    fresh = _clone_checkout(tmp_path, remote, "fresh")
    fresh_store = RelationalStore(str(tmp_path / "fresh.db"))
    fresh_outbox = SQLiteOutbox(tmp_path / "fresh-outbox.db")
    fresh_report = asyncio.run(
        run_pull(
            fresh_store,
            fresh_outbox,
            GitClusterTransport(cluster, fresh),
            cluster,
            cluster_name="cluster",
            checkout=fresh,
            provider=FakeEmbedder(dim=8),
            vector_index=_RecordingIndex(),
            now="2026-12-19T00:00:00+00:00",
        )
    )
    assert fresh_report.imported == 1
    assert fresh_report.forgotten == 0
    assert asyncio.run(fresh_store.find_memory(mem.memory_id)) is not None
    fresh_store.close()
    store.close()


def test_tombstone_supersession_rule_in_the_pure_builder() -> None:
    """The review rule at the pure-builder level: an upsert and a
    backfill candidate whose ids carry a tombstone at HEAD that the
    local ``created_at`` neither postdates nor is comparable with are
    dropped into ``stale_ids`` (no change, no tombstone removal, no
    ack); a postdated ``created_at`` is a genuine re-save and keeps
    the upsert + removal; an undecodable tombstone (``""``) stands."""
    stale = replace(
        _memory("stale one", project="p1"), created_at="2020-01-01T00:00:00+00:00"
    )
    fresh = replace(
        _memory("fresh one", project="p1"), created_at="2026-06-02T00:00:00+00:00"
    )
    corrupt = replace(
        _memory("corrupt one", project="p1"), created_at="2020-01-01T00:00:00+00:00"
    )
    resave = replace(
        _memory("resave one", project="p1"), created_at="2026-06-02T00:00:00+00:00"
    )
    plan = build_plan(
        [_row(stale.memory_id), _row(resave.memory_id)],
        [stale, fresh, corrupt, resave],
        {},
        push_projects=["p1"],
        source_paths=False,
        tombstones_at_head={
            stale.memory_id: "2026-06-01T00:00:00+00:00",
            fresh.memory_id: "2026-06-01T00:00:00+00:00",
            corrupt.memory_id: "",  # undecodable-file sentinel
            resave.memory_id: "2026-06-01T00:00:00+00:00",
        },
    )
    # The stale copy and the undecodable-tombstone copy are dropped —
    # once each (the backfill must not double-count the row-driven id).
    assert plan.stale_ids == (stale.memory_id, corrupt.memory_id)
    # The genuine re-save keeps its upsert + tombstone removal + ack;
    # the postdated backfill candidate is planned; the stale ids get
    # no change, no removal and no ack.
    assert plan.ack_ids == (resave.memory_id,)
    assert plan.tombstone_removals == (f"tombstones/{resave.memory_id}.json",)
    change_paths = {change.path for change in plan.changes}
    assert (
        layout.memory_path(
            project=fresh.project,
            category=None,
            subcategory=None,
            topic=fresh.topic_id,
            text=fresh.content,
            memory_id=fresh.memory_id,
        )
        in change_paths
    )
    assert (
        layout.memory_path(
            project=resave.project,
            category=None,
            subcategory=None,
            topic=resave.topic_id,
            text=resave.content,
            memory_id=resave.memory_id,
        )
        in change_paths
    )
    assert (
        layout.memory_path(
            project=stale.project,
            category=None,
            subcategory=None,
            topic=stale.topic_id,
            text=stale.content,
            memory_id=stale.memory_id,
        )
        not in change_paths
    )


@_NEEDS_GIT
def test_tombstoned_upsert_never_resurrects_across_rejection(
    tmp_path: Path,
) -> None:
    """Review probe b2 — the resurrection hole: another member
    tombstones a memory between our pull and our push; the rejected
    push replays onto the remote tree, and the rebuild must not
    resurrect the deleted memory — the upsert is dropped, the
    tombstone stays, and the stale local copy is forgotten (its
    delete row re-propagates the intent, aligned, on the next cycle).
    """
    remote = _init_bare_remote(tmp_path)
    seed = _clone_checkout(tmp_path, remote, "seed")
    _commit_and_push(seed, "a.md")
    checkout = _clone_checkout(tmp_path, remote, "checkout")  # at a.md

    victim = replace(
        _memory("tombstoned mid-race", project="p1", topic_id="t-p1"),
        created_at="2020-01-01T00:00:00+00:00",
    )
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    store = _file_store(tmp_path / "mem.db", outbox)
    asyncio.run(store.upsert_topic("t-p1", "p1", "P1"))
    asyncio.run(store.append(victim))  # records the pending upsert row

    # Another member's delete lands between our pull and our push.
    (seed / "tombstones").mkdir()
    (seed / "tombstones" / f"{victim.memory_id}.json").write_bytes(
        codec.encode_tombstone(victim.memory_id, "2026-06-01T00:00:00+00:00")
    )
    _git("-C", str(seed), "add", "tombstones")
    _git("-C", str(seed), "commit", "-m", "tombstone")
    _git("-C", str(seed), "push", "-q", "origin", "HEAD:refs/heads/main")

    cluster = _cluster_cfg(str(remote))
    transport = GitClusterTransport(cluster, checkout)
    report = _run_cycle(store, outbox, checkout, transport, cluster)

    # One rejection, one replay — the rebuild saw the tombstone and
    # dropped the upsert instead of resurrecting the memory.
    assert report.pushed is True
    assert report.retries == 1
    assert report.forgotten_ids == (victim.memory_id,)
    # The tombstone stands in the checkout and on the remote; the
    # memory file exists nowhere.
    tombstone_rel = f"tombstones/{victim.memory_id}.json"
    assert (checkout / tombstone_rel).is_file()
    remote_files = _git("-C", str(remote), "ls-tree", "-r", "--name-only", "main")
    assert tombstone_rel in remote_files.splitlines()
    memory_path = layout.memory_path(
        project=victim.project,
        category=None,
        subcategory=None,
        topic=victim.topic_id,
        text=victim.content,
        memory_id=victim.memory_id,
    )
    assert memory_path not in remote_files.splitlines()
    # The local copy is forgotten; its row is now the delete intent.
    assert asyncio.run(store.find_memory(victim.memory_id)) is None
    pending = asyncio.run(outbox.pending(["p1"]))
    assert [(r.memory_id, r.op) for r in pending] == [(victim.memory_id, "delete")]

    # The next cycle converges: the delete intent propagates with the
    # tombstone aligned to the remote's (skipped, byte-identical) and
    # acks — no churn, no rewrite.
    again = _run_cycle(store, outbox, checkout, transport, cluster)
    assert again.pushed is True
    assert again.tombstones_written == 0
    assert again.tombstones_skipped == 1
    assert again.acknowledged == 1
    assert asyncio.run(outbox.pending_count()) == 0
    remote_tombstone = _git("-C", str(remote), "show", f"main:{tombstone_rel}")
    assert codec.decode_tombstone(remote_tombstone.encode())["deleted_at"] == (
        "2026-06-01T00:00:00+00:00"
    )
    store.close()


@_NEEDS_GIT
def test_first_sync_against_a_tombstoned_remote_never_resurrects(
    tmp_path: Path,
) -> None:
    """The first-sync variant of the resurrection hole (review probe):
    the remote already holds the tombstone when we sync for the first
    time — the stale upsert is dropped, the tombstone stands, and the
    local copy is forgotten instead of resurrecting the memory."""
    remote = _init_bare_remote(tmp_path)
    seed = _clone_checkout(tmp_path, remote, "seed")
    victim = replace(
        _memory("tombstoned before first sync", project="p1", topic_id="t-p1"),
        created_at="2020-01-01T00:00:00+00:00",
    )
    (seed / "tombstones").mkdir()
    (seed / "tombstones" / f"{victim.memory_id}.json").write_bytes(
        codec.encode_tombstone(victim.memory_id, "2026-06-01T00:00:00+00:00")
    )
    _git("-C", str(seed), "add", "tombstones")
    _git("-C", str(seed), "commit", "-m", "tombstone")
    _git("-C", str(seed), "push", "-q", "origin", "HEAD:refs/heads/main")

    checkout = _clone_checkout(tmp_path, remote, "checkout")  # holds it
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    store = _file_store(tmp_path / "mem.db", outbox)
    asyncio.run(store.upsert_topic("t-p1", "p1", "P1"))
    asyncio.run(store.append(victim))  # records the pending upsert row
    cluster = _cluster_cfg(str(remote))
    transport = GitClusterTransport(cluster, checkout)

    report = _run_cycle(store, outbox, checkout, transport, cluster)

    # The drop leaves an empty plan: nothing to push — but the stale
    # local copy is forgotten, not resurrected.
    assert report.noop is True
    assert report.pushed is False
    assert report.forgotten_ids == (victim.memory_id,)
    tombstone_rel = f"tombstones/{victim.memory_id}.json"
    assert (checkout / tombstone_rel).is_file()
    remote_files = _git("-C", str(remote), "ls-tree", "-r", "--name-only", "main")
    assert tombstone_rel in remote_files.splitlines()
    memory_path = layout.memory_path(
        project=victim.project,
        category=None,
        subcategory=None,
        topic=victim.topic_id,
        text=victim.content,
        memory_id=victim.memory_id,
    )
    assert memory_path not in remote_files.splitlines()
    assert asyncio.run(store.find_memory(victim.memory_id)) is None
    pending = asyncio.run(outbox.pending(["p1"]))
    assert [(r.memory_id, r.op) for r in pending] == [(victim.memory_id, "delete")]

    # Convergence (as in the race probe): the aligned tombstone is
    # skipped, the delete row acks, the remote timestamp is untouched.
    again = _run_cycle(store, outbox, checkout, transport, cluster)
    assert again.pushed is True
    assert again.tombstones_written == 0
    assert again.tombstones_skipped == 1
    assert again.acknowledged == 1
    assert asyncio.run(outbox.pending_count()) == 0
    store.close()


@_NEEDS_GIT
def test_genuine_resave_postdating_the_tombstone_still_resurrects(
    tmp_path: Path,
) -> None:
    """The over-correction guard (review rule): a local copy whose
    ``created_at`` postdates the remote tombstone's ``deleted_at`` is
    a genuine re-save — the upsert stands, the tombstone removal
    lands, and the memory resurrects (checkout and remote)."""
    remote = _init_bare_remote(tmp_path)
    seed = _clone_checkout(tmp_path, remote, "seed")
    resaved = replace(
        _memory("genuine resave", project="p1", topic_id="t-p1"),
        created_at="2026-06-02T00:00:00+00:00",  # postdates deleted_at
    )
    (seed / "tombstones").mkdir()
    (seed / "tombstones" / f"{resaved.memory_id}.json").write_bytes(
        codec.encode_tombstone(resaved.memory_id, "2026-06-01T00:00:00+00:00")
    )
    _git("-C", str(seed), "add", "tombstones")
    _git("-C", str(seed), "commit", "-m", "tombstone")
    _git("-C", str(seed), "push", "-q", "origin", "HEAD:refs/heads/main")

    checkout = _clone_checkout(tmp_path, remote, "checkout")  # holds it
    store = _store_with([resaved])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(resaved.memory_id, "p1", "upsert"))
    cluster = _cluster_cfg(str(remote))
    transport = GitClusterTransport(cluster, checkout)

    report = _run_cycle(store, outbox, checkout, transport, cluster)

    assert report.pushed is True
    assert report.forgotten_ids == ()
    assert report.written == 1
    assert report.tombstones_removed == 1
    tombstone_rel = f"tombstones/{resaved.memory_id}.json"
    assert not (checkout / tombstone_rel).exists()
    remote_files = _git("-C", str(remote), "ls-tree", "-r", "--name-only", "main")
    assert tombstone_rel not in remote_files.splitlines()
    memory_path = layout.memory_path(
        project=resaved.project,
        category=None,
        subcategory=None,
        topic=resaved.topic_id,
        text=resaved.content,
        memory_id=resaved.memory_id,
    )
    assert memory_path in remote_files.splitlines()
    assert asyncio.run(outbox.pending_count()) == 0


# ---------------------------------------------------------------------------
# The cycle — invariant 6: argv only, never a shell
# ---------------------------------------------------------------------------


def test_push_source_uses_subprocess_exec_with_argument_lists() -> None:
    """The engine launches git only via create_subprocess_exec — never
    a shell, never a subprocess shortcut (invariant 6)."""
    source = inspect.getsource(push_module)
    assert "asyncio.create_subprocess_exec(" in source
    for forbidden in (
        "shell=True",
        "shell = True",
        "os.system(",
        "os.popen(",
        "subprocess.run(",
        "subprocess.Popen(",
        "subprocess.call(",
        "check_output(",
    ):
        assert forbidden not in source


# ---------------------------------------------------------------------------
# The export guard (segment 3.21)
# ---------------------------------------------------------------------------

_SECRET = "deploy with AKIAABCDEFGHIJKLMNOP and nothing else"


def test_guard_holds_secret_memory_out_of_the_backfill() -> None:
    """A secret memory is held: no change is planned for it, its id is
    reported, and its project is never marked fully-exported while the
    hold stands (the held id stays out of ``covered``)."""
    secret = _memory(_SECRET)
    clean = _memory("a clean memory")
    plan = _plan([], [clean, secret])
    assert plan.held_ids == (secret.memory_id,)
    assert _ids(plan) == [clean.memory_id]
    assert plan.ack_ids == ()
    assert plan.stray_ids == ()
    # p1 is not fully exported (the hold is not covered); p2 holds no
    # memories and stays fully exported.
    assert plan.fully_exported_projects == ("p2",)


def test_held_upsert_row_stays_pending_and_is_never_acked() -> None:
    """A held row is not acknowledged — it stays pending so a later
    override or a cleaned store re-plans it.  The id appears once even
    though the backfill loop meets the memory again (deduplicated)."""
    secret = _memory(_SECRET)
    row = _row(secret.memory_id)
    plan = _plan([row], [secret])
    assert plan.held_ids == (secret.memory_id,)
    assert plan.changes == ()
    assert plan.ack_ids == ()
    assert plan.stray_ids == ()
    assert plan.tombstones == ()
    assert plan.tombstone_removals == ()


def test_override_plans_the_held_memory() -> None:
    """``allow_holdbacks=True`` is the deliberate override: the secret
    memory is planned and acknowledged like any other (3.21)."""
    secret = _memory(_SECRET)
    row = _row(secret.memory_id)
    plan = build_plan(
        [row],
        [secret],
        {},
        push_projects=["p1"],
        source_paths=False,
        allow_holdbacks=True,
    )
    assert plan.held_ids == ()
    assert _ids(plan) == [secret.memory_id]
    assert plan.ack_ids == (secret.memory_id,)


def test_clean_store_syncs_unchanged_with_the_guard_on() -> None:
    """Zero pattern matches: the guard changes nothing — the plan is
    identical to the override's (guard independence)."""
    memories = [_memory("one"), _memory("two", project="p2")]
    rows = [_row(mem.memory_id) for mem in memories]
    guarded = _plan(rows, memories)
    overridden = build_plan(
        rows,
        memories,
        {},
        push_projects=["p1", "p2"],
        source_paths=False,
        allow_holdbacks=True,
    )
    assert guarded == overridden
    assert guarded.held_ids == ()


def test_secret_in_source_uri_held_only_when_shared_verbatim() -> None:
    """The provenance leak path (scout Gotcha 3): with
    ``source_paths=True`` a ``user:password@`` URI is held too; with
    minimised provenance the URI never leaves, so it is not scanned."""
    mem_clean = _memory(
        "a clean memory",
        source_uri="postgres://admin:hunter2secret@db.internal:5432/m",
    )
    verbatim = _plan([], [mem_clean], source_paths=True)
    assert verbatim.held_ids == (mem_clean.memory_id,)
    minimised = _plan([], [mem_clean], source_paths=False)
    assert minimised.held_ids == ()
    assert len(minimised.changes) == 1


def test_secret_in_topic_id_is_held_via_the_record_scan() -> None:
    """The record travels to the cluster whole — a secret carried in a
    field beyond content (here ``topic_id``, which also names the
    drawer path) is held too, not just the content (review fix)."""
    sneaky = _memory("a clean memory", topic_id="api_key=abcdefghijklmnopqrst")
    plan = _plan([], [sneaky])
    assert plan.held_ids == (sneaky.memory_id,)
    assert plan.changes == ()
    assert plan.ack_ids == ()


def test_malformed_timestamp_keeps_the_delete_intent() -> None:
    """A delete row that cannot be compared — a malformed ``created_at``
    on the memory side or ``updated_at`` on the row side — keeps the
    delete intent standing (the tombstone is planned) instead of
    raising out of the plan build (review fix)."""
    mem = _memory("stale clock")
    bad_created = replace(mem, created_at="not-a-timestamp")
    plan = _plan([_row(bad_created.memory_id, op="delete")], [bad_created])
    assert len(plan.tombstones) == 1
    assert plan.tombstones[0].memory_id == bad_created.memory_id

    bad_updated = replace(_row(mem.memory_id, op="delete"), updated_at="garbage")
    plan = _plan([bad_updated], [mem])
    assert len(plan.tombstones) == 1
    assert plan.tombstones[0].memory_id == mem.memory_id


def test_resurrected_secret_memory_is_held_too() -> None:
    """A fresh re-save after a forget (the resurrection branch) is
    held through the same guard — a secret must not leave via the
    upsert path."""
    secret = _memory(_SECRET)
    resurrected = replace(secret, created_at="2026-12-18T00:00:01+00:00")
    row = _row(secret.memory_id, op="delete")
    plan = _plan([row], [resurrected])
    assert plan.held_ids == (secret.memory_id,)
    assert plan.changes == ()
    assert plan.tombstones == ()
    assert plan.ack_ids == ()


def test_held_only_plan_is_a_noop_that_reports_the_hold(tmp_path: Path) -> None:
    """A plan whose only work is a hold is a noop for the cluster (no
    commit, no push) — but the hold is reported by id, not silent
    (scout Gotcha 6)."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    transport = _FakeTransport([])  # any push call asserts
    secret = _memory(_SECRET, topic_id="t-p1")
    store = _store_with([secret])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(secret.memory_id, "p1", "upsert"))

    report = _run_cycle(store, outbox, checkout, transport, _cluster_cfg("unused"))

    assert report.noop is True
    assert report.held_ids == (secret.memory_id,)
    assert transport.push_calls == 0
    assert asyncio.run(outbox.pending_count()) == 1
    assert not state_path(checkout).exists()


def test_held_memory_content_never_reaches_the_logs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The hold is logged by id only — the secret's text never appears
    in any log record, even at DEBUG (design.md §13.6; AGENT.md:
    cluster content is never logged)."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    transport = _FakeTransport([])
    secret = _memory(_SECRET, topic_id="t-p1")
    store = _store_with([secret])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(secret.memory_id, "p1", "upsert"))

    with caplog.at_level(logging.DEBUG):
        report = _run_cycle(store, outbox, checkout, transport, _cluster_cfg("unused"))

    assert report.held_ids == (secret.memory_id,)
    assert caplog.records  # the hold is actually logged
    for record in caplog.records:
        message = record.getMessage()
        assert _SECRET not in message
        assert "AKIAABCDEFGHIJKLMNOP" not in message


@_NEEDS_GIT
def test_held_memory_never_reaches_the_remote_and_is_reported_by_id(
    tmp_path: Path,
) -> None:
    """The full cycle with a secret: the clean memory is pushed, the
    secret's file never reaches the remote or the checkout, its row
    stays pending, and the report carries the held id (ids only)."""
    remote = _init_bare_remote(tmp_path)
    checkout = _clone_checkout(tmp_path, remote, "checkout")
    clean = _memory("cycle clean", project="p1", topic_id="t-p1")
    secret = _memory(_SECRET, project="p1", topic_id="t-p1")
    store = _store_with([clean, secret])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(clean.memory_id, "p1", "upsert"))
    asyncio.run(outbox.record(secret.memory_id, "p1", "upsert"))
    cluster = _cluster_cfg(str(remote))
    transport = GitClusterTransport(cluster, checkout)

    report = _run_cycle(store, outbox, checkout, transport, cluster)

    assert report.pushed is True
    assert report.held_ids == (secret.memory_id,)
    # Only the clean file is on the remote — plus the bootstrap root
    # files (audit gap 3); the secret's file is nowhere.
    remote_paths = set(
        _git("-C", str(remote), "ls-tree", "-r", "--name-only", "main").splitlines()
    )
    assert remote_paths == {
        layout.memory_path(
            project=clean.project,
            category=None,
            subcategory=None,
            topic=clean.topic_id,
            text=clean.content,
            memory_id=clean.memory_id,
        ),
        "cluster.json",
        ".gitattributes",
    }
    # The secret's content is nowhere in the checkout's working tree.
    leaked = [
        path
        for path in checkout.rglob("*.md")
        if _SECRET in path.read_text(encoding="utf-8")
    ]
    assert leaked == []
    # The secret's row stays pending; the clean row is acknowledged.
    assert asyncio.run(outbox.pending_count()) == 1


@_NEEDS_GIT
def test_override_cycle_pushes_the_held_memory(tmp_path: Path) -> None:
    """With ``allow_holdbacks=True`` the same cycle pushes the secret
    too — the override is deliberate and complete."""
    remote = _init_bare_remote(tmp_path)
    checkout = _clone_checkout(tmp_path, remote, "checkout")
    secret = _memory(_SECRET, project="p1", topic_id="t-p1")
    store = _store_with([secret])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(secret.memory_id, "p1", "upsert"))
    cluster = _cluster_cfg(str(remote))
    transport = GitClusterTransport(cluster, checkout)

    report = asyncio.run(
        run_push(
            store,
            outbox,
            ClusterFiles(checkout),
            transport,
            cluster,
            checkout=checkout,
            source_paths=False,
            allow_holdbacks=True,
            now=_TS,
        )
    )

    assert report.pushed is True
    assert report.held_ids == ()
    remote_paths = set(
        _git("-C", str(remote), "ls-tree", "-r", "--name-only", "main").splitlines()
    )
    assert remote_paths == {
        layout.memory_path(
            project=secret.project,
            category=None,
            subcategory=None,
            topic=secret.topic_id,
            text=secret.content,
            memory_id=secret.memory_id,
        ),
        "cluster.json",
        ".gitattributes",
    }
    assert asyncio.run(outbox.pending_count()) == 0
