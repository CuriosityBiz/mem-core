"""Tests for mem_core.sync.pull (segment 3.9).

Segment 3.9 verify clauses carried here:

* changed paths are read incrementally and a first sync reads all —
  the transport's ``since`` argument comes from the sync state
  (``None`` on a first run, the recorded head afterwards).
* invalid files are skipped and counted, and the rest still import —
  a recognized memory file that fails decode is skipped, counted and
  logged (path and error only, never content); a non-memory file is
  left alone and never counted.
* new memories import through ``exchange.import_`` with an import
  header built from the local embedding preset — the header carries
  ``format`` and the preset's model_id/dim/window.
* every imported memory is embedded in one batch with the local model
  and indexed, so it is searchable on the vector leg without a
  re-embed run — ONE ``provider.embed`` call per run, vectors written
  under the provider's model id, and a real ``SqliteVecIndex`` search
  finds the pulled memory.
* rows that the import itself records are acknowledged at once, so
  pulled memories are not pushed onward — every fed id is acked after
  the work is durable.
* the cluster stores no topic record, so the engine creates a topic for
  each imported memory from its topic id, under a namespaced id in
  ``local_project``.
* the checkout's head is recorded as synced — including the unborn
  branch (no commits), which records ``None`` instead of crashing.

Segment 7 (the deletion rule, plan v3 §3) replaces tombstones: a
``D`` path named ``<64 hex>.md`` names its memory — the ids of every
added and modified memory file are collected from the batch first, so
a move (``D`` of the old path plus ``A`` of the new path for one id)
never deletes, and every other ``D`` runs ``store.forget`` (a no-op
for an unknown id), counted in ``PullReport.forgotten``; any other
``D`` — a judgment, a strand file, a foreign-named file — is ignored.

Segment 7b adds the strand pass: changed paths under ``strands/``
shaped ``strands/<64 hex>.json`` import after the memories; a strand
whose endpoint memory is missing is skipped, counted and logged by
path, and a malformed strand file is handled like a malformed memory
file.  The two-stores clause runs both rules end to end: a deletion
reaches the second store and a move does not delete.

Fixtures follow the 3.8 precedent: small deterministic cluster files
built with ``codec.encode_memory_file`` and
``codec.encode_strand_record``, ``FakeEmbedder`` (no model
download), real in-memory/temp stores, and a real-git two-checkout
shape for the transport-level clauses.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from mem_core import config as _config
from mem_core.config import ClusterConfig
from mem_core.embedding.fake_provider import FakeEmbedder
from mem_core.storage.outbox_sqlite import SQLiteOutbox
from mem_core.storage.relational_store import RelationalStore
from mem_core.sync import codec
from mem_core.sync import pull as pull_module
from mem_core.sync.git_cluster import GitClusterTransport
from mem_core.sync.pull import PullReport, run_pull
from mem_core.sync.state import SyncState, load, save
from mem_core.types import Memory
from mem_core.vector.sqlite_vec_index import SqliteVecIndex

# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------

# The import header is built from the ACTIVE CONFIG PRESET, and import_
# validates it against the same preset — fixtures use the real settings
# so the default require_matching_model=True path stays exercisable
# (the test_exchange.py _PRESET precedent).
_PRESET = _config.get_settings().active

_NOW = "2026-12-18T00:00:00+00:00"


def _hash(content: str) -> str:
    """sha256(content) — the content-derived-id recipe (Storer invariant)."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _exchange_record(
    content: str, *, topic: str = "t1", project: str = "wing-a"
) -> dict[str, Any]:
    """One exchange memory record for the cluster file fixture."""
    return {
        "type": "memory",
        "key": _hash(content),
        "content": content,
        "provenance": {"source_uri": None, "span": None, "observed_at": None},
        "event_from": None,
        "event_to": None,
        "expired_at": None,
        "topic": topic,
        "importance": 1.0,
        "project": project,
    }


def _memory_bytes(content: str, *, topic: str = "t1", project: str = "wing-a") -> bytes:
    """Valid cluster memory-file bytes for one content string."""
    return codec.encode_memory_file(
        _exchange_record(content, topic=topic, project=project)
    )


def _write_memory(checkout: Path, rel: str, content: str, **kw: Any) -> str:
    """Write one valid memory file into the checkout; return its memory id."""
    path = checkout / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_memory_bytes(content, **kw))
    return _hash(content)


def _sid(source: str, target: str, link_type: str) -> str:
    """The strand file id — the exchange derivation (sha256 of source,
    target and link type), spelled out here so the tests check the
    derivation, not just echo it (the test_push precedent)."""
    return hashlib.sha256(f"{source}:{target}:{link_type}".encode()).hexdigest()


def _write_strand(
    checkout: Path, source: str, target: str, link_type: str, weight: float
) -> str:
    """Write one valid strand record into the checkout; return its path."""
    strand_id = _sid(source, target, link_type)
    rel = f"strands/{strand_id}.json"
    path = checkout / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        codec.encode_strand_record(strand_id, source, target, link_type, weight)
    )
    return rel


class _FakeTransport:
    """Scripted ClusterTransport for pull — records what was asked.

    ``changes`` is the scripted ``changed_paths`` result and
    ``since_calls`` records the argument of every call.  ``push`` is an
    error: pull never pushes.
    """

    def __init__(self, changes: list[tuple[str, str]]) -> None:
        self._changes = changes
        self.since_calls: list[str | None] = []
        self.fetch_calls = 0

    async def open(self) -> None:
        return None

    async def fetch_fast_forward(self) -> None:
        self.fetch_calls += 1

    async def changed_paths(self, since: str | None) -> list[tuple[str, str]]:
        self.since_calls.append(since)
        return list(self._changes)

    async def push(self) -> bool:
        raise AssertionError("pull must never push")


class _RecordingIndex:
    """Minimal vector-index stand-in recording indexed ids.

    Carries the ``search`` member so it stands in for a
    ``VectorIndex``-shaped object; ``index_memory`` records the call.
    """

    def __init__(self) -> None:
        self.indexed: list[str] = []

    async def index_memory(self, memory_id: str, embedding: list[float]) -> None:
        self.indexed.append(memory_id)

    async def search(self, query_embedding: list[float], **kw: Any) -> list[Any]:
        return []


class _SpyOutbox(SQLiteOutbox):
    """SQLiteOutbox recording every acknowledge call's ids."""

    def __init__(self, db_path: str | Path) -> None:
        super().__init__(db_path)
        self.acked: list[list[str]] = []

    async def acknowledge(self, ids: list[str]) -> int:
        self.acked.append(list(ids))
        return await super().acknowledge(ids)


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


def _git_checkout(tmp_path: Path, name: str = "checkout") -> Path:
    """An empty git repo (no commits — unborn branch) with a test identity."""
    checkout = tmp_path / name
    checkout.mkdir()
    _git("init", "-q", "-b", "main", str(checkout))
    _git("-C", str(checkout), "config", "user.email", "t@example.invalid")
    _git("-C", str(checkout), "config", "user.name", "t")
    return checkout


def _cluster(local_project: str = "local") -> ClusterConfig:
    return ClusterConfig(
        remote="x", branch="main", projects=["wing-a"], local_project=local_project
    )


def _run(
    store: RelationalStore,
    outbox: SQLiteOutbox,
    transport: _FakeTransport,
    checkout: Path,
    *,
    cluster: ClusterConfig | None = None,
    cluster_name: str = "cluster",
    provider: FakeEmbedder | None = None,
    vector_index: Any | None = None,
) -> PullReport:
    """Drive run_pull with the fake transport and test defaults."""
    return asyncio.run(
        run_pull(
            store,
            outbox,
            transport,
            cluster if cluster is not None else _cluster(),
            cluster_name=cluster_name,
            checkout=checkout,
            provider=provider if provider is not None else FakeEmbedder(dim=8),
            vector_index=vector_index
            if vector_index is not None
            else _RecordingIndex(),
            now=_NOW,
        )
    )


def _topics(
    store: RelationalStore,
) -> list[tuple[str, str, str, str | None, str | None]]:
    """The store's topic rows as (topic_id, name, project, category, subcategory)."""
    return asyncio.run(store.list_topics())


def _memory(store: RelationalStore, memory_id: str) -> Any:
    """One memory row by id."""
    memory = asyncio.run(store.find_memory(memory_id))
    assert memory is not None
    return memory


# ---------------------------------------------------------------------------
# Changed paths — first sync reads all, later syncs incremental
# ---------------------------------------------------------------------------


def test_first_sync_reads_every_tracked_file(tmp_path: Path) -> None:
    """No state file: the transport is asked with since=None and all files import."""
    checkout = _git_checkout(tmp_path)
    rel = "wing-a/general/unsorted/t1/aaa.md"
    memory_id = _write_memory(checkout, rel, "first memory")
    transport = _FakeTransport([("A", rel)])
    store = RelationalStore(":memory:")

    report = _run(store, SQLiteOutbox(tmp_path / "o.db"), transport, checkout)

    assert transport.since_calls == [None]
    assert report.read == 1
    assert report.imported == 1
    assert report.head is None  # unborn checkout — no commit to record
    assert report.state_saved is True
    # The imported row carries the local scope and the namespaced topic.
    row = _memory(store, memory_id)
    assert row.project == "local"
    assert row.topic_id == "cluster:t1"


def test_incremental_pull_asks_since_the_recorded_head(tmp_path: Path) -> None:
    """With state, changed_paths is called with last_synced_commit — the diff only."""
    checkout = _git_checkout(tmp_path)
    rel = "wing-a/general/unsorted/t1/aaa.md"
    _write_memory(checkout, rel, "incremental memory")
    transport = _FakeTransport([("M", rel)])
    store = RelationalStore(":memory:")
    save(
        checkout,
        SyncState(last_synced_commit="deadbeef", exported_projects=("legacy",)),
    )

    report = _run(store, SQLiteOutbox(tmp_path / "o.db"), transport, checkout)

    assert transport.since_calls == ["deadbeef"]
    assert report.read == 1
    assert report.imported == 1
    state = load(checkout)
    assert state.exported_projects == ("legacy",)  # pull never exports


def test_deleted_foreign_named_file_is_ignored(tmp_path: Path) -> None:
    """A ``D`` whose file name is not ``<64 hex>.md`` is never a
    deletion order — a judgment, a strand file and a legacy-named
    memory file are all ignored: nothing read, nothing forgotten."""
    checkout = _git_checkout(tmp_path)
    mid = _hash("gone but legacy named")
    transport = _FakeTransport(
        [
            ("D", "wing-a/general/unsorted/t1/gone.md"),
            ("D", f"strands/{mid}.json"),
            ("D", f"judgments/{mid}.json"),
        ]
    )

    report = _run(
        RelationalStore(":memory:"),
        SQLiteOutbox(tmp_path / "o.db"),
        transport,
        checkout,
    )

    assert report.read == 0
    assert report.forgotten == 0
    assert report.skipped_invalid == 0
    assert report.imported == 0
    assert report.acknowledged == 0


# ---------------------------------------------------------------------------
# Deletion rule (segment 7, plan v3 §3) — a D named <64 hex>.md forgets
# ---------------------------------------------------------------------------


def test_deleted_memory_file_forgets_the_memory_it_names(tmp_path: Path) -> None:
    """The deletion rule: a ``D`` path named ``<64 hex>.md`` runs
    ``store.forget`` for its id — a previously pulled copy disappears,
    and so does the local leg's own source copy (forget is by id, not
    by project)."""
    checkout = _git_checkout(tmp_path)
    content = "deleted memory"
    mid = _hash(content)
    rel = f"t1/{mid}.md"
    _write_memory(checkout, rel, content)

    # A previously pulled copy: imported by the first run, forgotten
    # by the second when the cluster deletes the file.
    store = RelationalStore(":memory:")
    outbox = SQLiteOutbox(tmp_path / "o.db")
    _run(store, outbox, _FakeTransport([("A", rel)]), checkout)
    assert _memory(store, mid).project == "local"

    # The cluster deletes the file: a real fast-forward leaves the
    # checkout without it (the fake transport only reports the ``D``
    # — the checkout-index guard would otherwise still see the file).
    (checkout / rel).unlink()
    report = _run(store, outbox, _FakeTransport([("D", rel)]), checkout)
    assert report.forgotten == 1
    assert report.read == 0
    assert report.imported == 0
    assert asyncio.run(store.find_memory(mid)) is None

    # The local leg's own source copy: stored directly under its own
    # project, forgotten by the same rule.
    asyncio.run(store.upsert_topic("t-own", "wing-a", "Own"))
    own = Memory(
        memory_id=mid,
        project="wing-a",
        topic_id="t-own",
        content=content,
        embedding=[0.1, 0.2, 0.3],
        idempotency_key=mid,
        embedding_model_id="fake-model",
    )
    asyncio.run(store.append(own))
    report = _run(store, outbox, _FakeTransport([("D", rel)]), checkout)
    assert report.forgotten == 1
    assert asyncio.run(store.find_memory(mid)) is None


def test_deleted_unknown_memory_id_is_a_silent_no_op(tmp_path: Path) -> None:
    """A ``D`` naming a memory the store never held counts as
    forgotten and changes nothing — absence is the goal state."""
    checkout = _git_checkout(tmp_path)
    ghost = _hash("never stored anywhere")
    store = RelationalStore(":memory:")

    report = _run(
        store,
        SQLiteOutbox(tmp_path / "o.db"),
        _FakeTransport([("D", f"t1/{ghost}.md")]),
        checkout,
    )

    assert report.forgotten == 1
    assert asyncio.run(store.find_memory(ghost)) is None
    assert store.counts()["memories"] == 0


def test_a_move_is_a_deletion_plus_an_add_and_never_deletes(
    tmp_path: Path,
) -> None:
    """Under ``--no-renames`` a move is a ``D`` of the old path and an
    ``A`` of the new path for one id: the id is in the batch's kept
    set, so the ``D`` is skipped — the memory imports, nothing is
    forgotten, whatever order the batch lists the paths in (the ``D``
    comes first here; the ids are collected before any forget runs)."""
    checkout = _git_checkout(tmp_path)
    content = "moved memory"
    mid = _hash(content)
    old_rel = f"t1/{mid}.md"
    new_rel = f"t2/{mid}.md"
    _write_memory(checkout, new_rel, content)
    transport = _FakeTransport([("D", old_rel), ("A", new_rel)])

    report = _run(
        RelationalStore(":memory:"),
        SQLiteOutbox(tmp_path / "o.db"),
        transport,
        checkout,
    )

    assert report.forgotten == 0
    assert report.read == 1
    assert report.imported == 1
    assert report.acknowledged == 1


def test_two_stores_converge_through_a_deletion_and_a_move(
    tmp_path: Path,
) -> None:
    """Segment 7's convergence clause: two stores pulling the same
    batches end identical — the deletion reaches both stores, the move
    never deletes, and the moved memory survives everywhere."""
    checkout = _git_checkout(tmp_path)
    content_a = "converge alpha"
    content_b = "converge beta"
    a = _hash(content_a)
    b = _hash(content_b)
    rel_a = f"t1/{a}.md"
    rel_b = f"t2/{b}.md"
    rel_b_moved = f"t3/{b}.md"
    _write_memory(checkout, rel_a, content_a)
    _write_memory(checkout, rel_b, content_b)
    _write_memory(checkout, rel_b_moved, content_b)
    store_one = RelationalStore(":memory:")
    store_two = RelationalStore(":memory:")
    outbox_one = SQLiteOutbox(tmp_path / "o1.db")
    outbox_two = SQLiteOutbox(tmp_path / "o2.db")

    first = _FakeTransport([("A", rel_a), ("A", rel_b)])
    _run(store_one, outbox_one, first, checkout)
    _run(store_two, outbox_two, first, checkout)

    # Delete a, move b — the D of b's old path pairs with the A of its
    # new path in the same batch, so b is never forgotten.  Both old
    # paths leave the checkout first, as a real fast-forward would
    # leave it (the fake transport only reports the ``D``).
    (checkout / rel_a).unlink()
    (checkout / rel_b).unlink()
    second = _FakeTransport([("D", rel_a), ("D", rel_b), ("A", rel_b_moved)])
    report_one = _run(store_one, outbox_one, second, checkout)
    report_two = _run(store_two, outbox_two, second, checkout)

    for report in (report_one, report_two):
        assert report.forgotten == 1  # the deletion — the move never deletes
        assert report.read == 1  # the moved file re-reads
        assert report.skipped_dupes == 1  # b is already present
    for store in (store_one, store_two):
        assert asyncio.run(store.find_memory(a)) is None
        moved = asyncio.run(store.find_memory(b))
        assert moved is not None
        assert moved.project == "local"


def test_a_removed_duplicate_copy_does_not_forgo_its_memory(tmp_path: Path) -> None:
    """The checkout-index guard (wave review, finding 5): a hand-made
    duplicate copy of a memory file under another folder, once removed,
    reports a bare ``D`` whose id the batch does not keep — but the
    memory's own file is unchanged and so the checkout still indexes
    the id after the fetch.  That ``D`` is not a departure: it forges
    no forget, and the next push's delete-row rule never removes the
    memory's real, still-indexed file."""
    checkout = _git_checkout(tmp_path)
    content = "duplicated memory"
    mid = _hash(content)
    rel = f"t1/{mid}.md"
    dup_rel = f"notes/backup/{mid}.md"
    _write_memory(checkout, rel, content)
    _write_memory(checkout, dup_rel, content)  # the hand-made duplicate copy
    store = RelationalStore(":memory:")
    outbox = SQLiteOutbox(tmp_path / "o.db")
    _run(store, outbox, _FakeTransport([("A", rel)]), checkout)
    assert _memory(store, mid).project == "local"

    # The duplicate copy is removed while the memory's own file stays:
    # as a real fast-forward would leave it (the fake transport only
    # reports the ``D``).
    (checkout / dup_rel).unlink()
    report = _run(store, outbox, _FakeTransport([("D", dup_rel)]), checkout)
    assert report.forgotten == 0
    assert report.read == 0
    assert asyncio.run(store.find_memory(mid)) is not None

    # The real departure still deletes: without the file the guard
    # no longer sees the id, and the ``D`` forgets the memory.
    (checkout / rel).unlink()
    report = _run(store, outbox, _FakeTransport([("D", rel)]), checkout)
    assert report.forgotten == 1
    assert asyncio.run(store.find_memory(mid)) is None


def test_rename_reports_destination_and_reads_the_working_tree(tmp_path: Path) -> None:
    """An R100 rename reports the destination; the checked-out bytes are the source."""
    checkout = _git_checkout(tmp_path)
    rel = "wing-a/general/unsorted/t1/renamed.md"
    _write_memory(checkout, rel, "renamed destination content")
    transport = _FakeTransport([("R100", rel)])

    report = _run(
        RelationalStore(":memory:"),
        SQLiteOutbox(tmp_path / "o.db"),
        transport,
        checkout,
    )

    assert report.read == 1
    assert report.imported == 1


# ---------------------------------------------------------------------------
# Invalid files — skipped, counted, never aborting the batch
# ---------------------------------------------------------------------------


def test_invalid_files_are_skipped_and_counted_and_the_rest_import(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """One malformed file is skipped + counted; the valid ones still import;
    a non-memory file is left alone and never counted."""
    checkout = _git_checkout(tmp_path)
    good_a = "valid memory alpha"
    good_b = "valid memory beta"
    secret = "tampered content that must never reach the log"
    rel_a = "wing-a/general/unsorted/t1/aaa.md"
    rel_b = "wing-a/general/unsorted/t1/bbb.md"
    rel_bad = "wing-a/general/unsorted/t1/bad.md"
    rel_readme = "README.md"
    _write_memory(checkout, rel_a, good_a)
    _write_memory(checkout, rel_b, good_b, topic="t2")
    # A recognized memory file whose text no longer hashes to its id.
    bad = _memory_bytes("original content").replace(
        b"original content", secret.encode("utf-8")
    )
    (checkout / rel_bad).write_bytes(bad)
    # Not a memory file at all — recognition is by header, never name.
    (checkout / rel_readme).write_text("# readme\n", encoding="utf-8")
    transport = _FakeTransport(
        [("A", rel_a), ("A", rel_b), ("A", rel_bad), ("A", rel_readme)]
    )

    report = _run(
        RelationalStore(":memory:"),
        SQLiteOutbox(tmp_path / "o.db"),
        transport,
        checkout,
    )

    assert report.read == 2
    assert report.skipped_invalid == 1
    assert report.imported == 2
    assert report.unreadable == 0
    # The skip is logged with the path — and never the content.
    logged = caplog.text
    assert rel_bad in logged
    assert secret not in logged
    assert good_a not in logged


def test_unreadable_changed_path_is_counted_and_skipped(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A changed path that cannot be read is counted and skipped, not fatal."""
    checkout = _git_checkout(tmp_path)
    good = "still imports"
    rel_good = "wing-a/general/unsorted/t1/aaa.md"
    _write_memory(checkout, rel_good, good)
    # A directory stands in for an unreadable path (read_bytes raises OSError).
    (checkout / "wing-a" / "dir.md").mkdir(parents=True)
    transport = _FakeTransport([("A", rel_good), ("A", "wing-a/dir.md")])

    report = _run(
        RelationalStore(":memory:"),
        SQLiteOutbox(tmp_path / "o.db"),
        transport,
        checkout,
    )

    assert report.read == 1
    assert report.unreadable == 1
    assert report.imported == 1


def test_duplicate_memory_id_keeps_the_latter_and_imports_once(tmp_path: Path) -> None:
    """The same content at two paths: one import, one embed, one ack."""
    checkout = _git_checkout(tmp_path)
    content = "same content twice"
    rel_a = "wing-a/general/unsorted/t1/aaa.md"
    rel_b = "wing-a/general/unsorted/t2/bbb.md"
    _write_memory(checkout, rel_a, content)
    _write_memory(checkout, rel_b, content, topic="t2")
    transport = _FakeTransport([("A", rel_a), ("A", rel_b)])
    provider = FakeEmbedder(dim=8)
    index = _RecordingIndex()

    report = _run(
        RelationalStore(":memory:"),
        SQLiteOutbox(tmp_path / "o.db"),
        transport,
        checkout,
        provider=provider,
        vector_index=index,
    )

    assert report.read == 2
    assert report.imported == 1
    assert report.skipped_dupes == 1
    assert report.embedded == 1
    assert report.acknowledged == 1
    assert provider._embed_calls == 1
    assert index.indexed == [_hash(content)]


# ---------------------------------------------------------------------------
# Import — header from the local preset, records rewritten into local scope
# ---------------------------------------------------------------------------


def test_import_header_is_built_from_the_local_preset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The NDJSON header carries format + the active preset's model_id/dim/window."""
    checkout = _git_checkout(tmp_path)
    rel = "wing-a/general/unsorted/t1/aaa.md"
    _write_memory(checkout, rel, "header probe memory")
    transport = _FakeTransport([("A", rel)])

    captured: list[bytes] = []
    real_import = pull_module.import_

    def spy(data: bytes, store: Any, **kw: Any) -> dict[str, int]:
        captured.append(data)
        return real_import(data, store, **kw)

    monkeypatch.setattr(pull_module, "import_", spy)

    report = _run(
        RelationalStore(":memory:"),
        SQLiteOutbox(tmp_path / "o.db"),
        transport,
        checkout,
    )

    assert report.imported == 1
    assert len(captured) == 1
    header = json.loads(captured[0].split(b"\n", 1)[0])
    assert header["format"] == "mem-core-export/1"
    assert header["embedding"] == {
        "model_id": _PRESET.model_id,
        "dim": _PRESET.dim,
        "window": _PRESET.window_tokens,
    }
    # Records: project rewritten to local_project, topic namespaced.
    lines = captured[0].decode("utf-8").split("\n")
    records = [json.loads(line) for line in lines[1:] if line]
    memory_records = [r for r in records if r["type"] == "memory"]
    assert memory_records[0]["project"] == "local"
    assert memory_records[0]["topic"] == "cluster:t1"
    # The exporter's wing project never survives the rewrite.
    assert all(r.get("project") != "wing-a" for r in records)


def test_topic_records_are_created_namespaced_under_local_project(
    tmp_path: Path,
) -> None:
    """The cluster stores no topics: pull creates one per imported memory,
    namespaced id in local_project, and the memory rows reference it."""
    checkout = _git_checkout(tmp_path)
    rel1 = "wing-a/general/unsorted/t1/aaa.md"
    rel2 = "wing-a/general/unsorted/t1/bbb.md"
    _write_memory(checkout, rel1, "topic probe one")
    _write_memory(checkout, rel2, "topic probe two")
    transport = _FakeTransport([("A", rel1), ("A", rel2)])
    store = RelationalStore(":memory:")

    report = _run(store, SQLiteOutbox(tmp_path / "o.db"), transport, checkout)

    assert report.imported == 2
    topics = _topics(store)
    # One unique namespaced topic, name = the namespaced id (taxonomy precedent).
    assert topics == [("cluster:t1", "cluster:t1", "local", None, None)]
    row = _memory(store, _hash("topic probe one"))
    assert row.project == "local"
    assert row.topic_id == "cluster:t1"


def test_cluster_name_is_the_namespace_not_the_local_project(tmp_path: Path) -> None:
    """The topic namespace comes from the cluster NAME; project from local_project."""
    checkout = _git_checkout(tmp_path)
    rel = "wing-a/general/unsorted/t1/aaa.md"
    _write_memory(checkout, rel, "namespace probe")
    transport = _FakeTransport([("A", rel)])
    store = RelationalStore(":memory:")

    report = _run(
        store,
        SQLiteOutbox(tmp_path / "o.db"),
        transport,
        checkout,
        cluster_name="other-cluster",
        cluster=_cluster("my-local"),
    )

    assert report.imported == 1
    assert _topics(store) == [
        ("other-cluster:t1", "other-cluster:t1", "my-local", None, None)
    ]
    assert _memory(store, _hash("namespace probe")).topic_id == "other-cluster:t1"


# ---------------------------------------------------------------------------
# Embed + index — one batch, vector leg searchable without a re-embed run
# ---------------------------------------------------------------------------


def test_every_imported_memory_is_embedded_in_one_batch_and_indexed(
    tmp_path: Path,
) -> None:
    """ONE embed call for the whole run; model ids recorded under the
    provider's id (single-copy embeddings, plan §10 — vectors live in
    the index); index_memory called per fed id."""
    checkout = _git_checkout(tmp_path)
    contents = ["embed one", "embed two", "embed three"]
    rels = [f"wing-a/general/unsorted/t1/m{i}.md" for i in range(3)]
    for rel, content in zip(rels, contents, strict=True):
        _write_memory(checkout, rel, content)
    transport = _FakeTransport([("A", rel) for rel in rels])
    provider = FakeEmbedder(dim=8)
    index = _RecordingIndex()
    store = RelationalStore(":memory:")

    report = _run(
        store,
        SQLiteOutbox(tmp_path / "o.db"),
        transport,
        checkout,
        provider=provider,
        vector_index=index,
    )

    assert report.imported == 3
    assert provider._embed_calls == 1  # one batch — never hand-chunked
    assert sorted(provider._embed_texts[0]) == sorted(contents)
    assert report.embedded == 3
    assert report.indexed == 3
    assert sorted(index.indexed) == sorted(_hash(c) for c in contents)
    for content in contents:
        row = _memory(store, _hash(content))
        assert row.embedding_model_id == asyncio.run(provider.model_id())
        # Single-copy embeddings (plan 2026-12-19 §10): the store holds
        # no vectors — the pulled vector lives in the index (asserted
        # above via ``report.indexed`` and ``index.indexed``), and a
        # fresh store read returns embedding=None by design.
        assert row.embedding is None


def test_pulled_memories_are_searchable_on_the_vector_leg(tmp_path: Path) -> None:
    # Single-copy embeddings (plan §10 L5b): SqliteVecIndex derives from
    # the shared Lance table — the house gate, required extra.
    if importlib.util.find_spec("lancedb") is None:
        if os.environ.get("MEM_CORE_REQUIRE_LANCEDB") == "1":
            pytest.fail("LanceDB is required by this test job")
        pytest.skip("Install the lancedb extra to exercise the vector leg")
    """A real SqliteVecIndex search finds the pulled memory — no re-embed run
    needed (import_ alone leaves the vector leg blind)."""
    db_path = str(tmp_path / "pull-vec.db")
    store = RelationalStore(db_path)
    vec_index = SqliteVecIndex(db_path, dim=8)
    checkout = _git_checkout(tmp_path)
    content = "searchable pulled memory"
    rel = "wing-a/general/unsorted/t1/aaa.md"
    _write_memory(checkout, rel, content)
    transport = _FakeTransport([("A", rel)])
    provider = FakeEmbedder(dim=8)

    report = _run(
        store,
        SQLiteOutbox(tmp_path / "o.db"),
        transport,
        checkout,
        provider=provider,
        vector_index=vec_index,
    )

    assert report.imported == 1
    assert report.indexed == 1
    query = asyncio.run(provider.embed([content]))[0]
    hits = asyncio.run(vec_index.search(query, k=5))
    assert [hit.memory_id for hit in hits] == [_hash(content)]


def test_nothing_new_makes_no_embed_call(tmp_path: Path) -> None:
    """Zero changed paths: zero texts, zero embed calls (the 3.10 clause)."""
    checkout = _git_checkout(tmp_path)
    transport = _FakeTransport([])
    provider = FakeEmbedder(dim=8)

    report = _run(
        RelationalStore(":memory:"),
        SQLiteOutbox(tmp_path / "o.db"),
        transport,
        checkout,
        provider=provider,
    )

    assert provider._embed_calls == 0
    assert report.read == 0
    assert report.imported == 0
    assert report.embedded == 0
    assert report.acknowledged == 0
    assert report.state_saved is True


class _ShortEmbedder(FakeEmbedder):
    """A provider misbehaving per contract: fewer vectors than texts."""

    async def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = await super().embed(texts)
        return vectors[:-1]


def test_short_embed_result_fails_the_cycle_before_any_write(
    tmp_path: Path,
) -> None:
    """A provider returning fewer vectors than texts fails the cycle
    before any write: no embedding update, no index call, no ack — the
    memories keep their outbox rows and get re-embedded on the next
    pull (review fix: the silent ``zip`` truncation used to ack ALL
    ids, leaving the tail on zero vectors forever)."""
    checkout = _git_checkout(tmp_path)
    contents = ["short embed one", "short embed two"]
    rels = [f"wing-a/general/unsorted/t1/m{i}.md" for i in range(2)]
    for rel, content in zip(rels, contents, strict=True):
        _write_memory(checkout, rel, content)
    transport = _FakeTransport([("A", rel) for rel in rels])
    outbox = _SpyOutbox(tmp_path / "o.db")
    index = _RecordingIndex()
    store = RelationalStore(":memory:")

    with pytest.raises(ValueError, match="vectors"):
        _run(
            store,
            outbox,
            transport,
            checkout,
            provider=_ShortEmbedder(dim=8),
            vector_index=index,
        )

    assert index.indexed == []  # nothing indexed
    assert outbox.acked == []  # no rows dropped
    for content in contents:  # no embedding writes landed
        row = _memory(store, _hash(content))
        assert row.embedding is None or all(v == 0.0 for v in row.embedding)


# ---------------------------------------------------------------------------
# Acknowledge — import rows cleared, pulled memories never pushed onward
# ---------------------------------------------------------------------------


def test_rows_recorded_by_the_import_are_acknowledged_at_once(tmp_path: Path) -> None:
    """Every fed id is acked after the work is durable; a pre-existing row
    for the same content id is cleared too — pulled memories never push onward."""
    checkout = _git_checkout(tmp_path)
    rel = "wing-a/general/unsorted/t1/aaa.md"
    _write_memory(checkout, rel, "ack probe memory")
    memory_id = _hash("ack probe memory")
    transport = _FakeTransport([("A", rel)])
    outbox = _SpyOutbox(tmp_path / "o.db")
    # A pending row for the same content id — pull must clear it.
    asyncio.run(outbox.record(memory_id, "local", "upsert"))
    assert asyncio.run(outbox.pending_count()) == 1

    report = _run(RelationalStore(":memory:"), outbox, transport, checkout)

    assert report.acknowledged == 1
    assert outbox.acked == [[memory_id]]
    assert asyncio.run(outbox.pending_count()) == 0


def test_a_second_pull_of_the_same_paths_stays_clean(tmp_path: Path) -> None:
    """Re-pulling identical changes: duplicates are counted, rows recorded
    again are acked again, and the outbox ends empty."""
    checkout = _git_checkout(tmp_path)
    rel = "wing-a/general/unsorted/t1/aaa.md"
    _write_memory(checkout, rel, "twice pulled memory")
    outbox = _SpyOutbox(tmp_path / "o.db")
    store = RelationalStore(":memory:")

    first = _run(store, outbox, _FakeTransport([("A", rel)]), checkout)
    second = _run(store, outbox, _FakeTransport([("A", rel)]), checkout)

    assert first.imported == 1
    assert second.imported == 0
    assert second.skipped_dupes == 1
    assert second.embedded == 1  # idempotent update heals/rewrites the vector
    assert asyncio.run(outbox.pending_count()) == 0


# ---------------------------------------------------------------------------
# Strands (segment 7b) — after the memories, endpoints verified
# ---------------------------------------------------------------------------


def test_strand_arrives_with_its_memories(tmp_path: Path) -> None:
    """A strand file in the batch imports after its memories: the row
    lands in the store, counted once, and the memories import as usual."""
    checkout = _git_checkout(tmp_path)
    content_a = "strand endpoint alpha"
    content_b = "strand endpoint beta"
    a = _hash(content_a)
    b = _hash(content_b)
    rel_a = f"t1/{a}.md"
    rel_b = f"t1/{b}.md"
    _write_memory(checkout, rel_a, content_a)
    _write_memory(checkout, rel_b, content_b)
    strand_rel = _write_strand(checkout, a, b, "near", 0.5)
    store = RelationalStore(":memory:")

    report = _run(
        store,
        SQLiteOutbox(tmp_path / "o.db"),
        _FakeTransport([("A", rel_a), ("A", rel_b), ("A", strand_rel)]),
        checkout,
    )

    assert report.imported == 2
    assert report.strands_imported == 1
    assert report.strands_skipped == 0
    assert asyncio.run(store.list_strands()) == [(a, b, "near", 0.5)]


def test_strand_with_a_missing_endpoint_is_skipped_and_counted(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A strand whose endpoint memory is missing is skipped, counted
    and logged by path — and imports on a later pull that reports the
    file again (the fake transport replays it here; real git reports
    an unchanged strand file once, so on a real cluster the skip stands
    until the file changes or the sync state is reset)."""
    checkout = _git_checkout(tmp_path)
    content_a = "present endpoint"
    ghost_content = "ghost endpoint"
    a = _hash(content_a)
    ghost = _hash(ghost_content)
    rel_a = f"t1/{a}.md"
    _write_memory(checkout, rel_a, content_a)
    strand_rel = _write_strand(checkout, a, ghost, "caused", 1.0)
    store = RelationalStore(":memory:")
    outbox = SQLiteOutbox(tmp_path / "o.db")

    with caplog.at_level("WARNING"):
        report = _run(
            store,
            outbox,
            _FakeTransport([("A", rel_a), ("A", strand_rel)]),
            checkout,
        )

    assert report.strands_imported == 0
    assert report.strands_skipped == 1
    assert strand_rel in caplog.text
    assert asyncio.run(store.list_strands()) == []

    # The endpoint arrives on a later pull — the skipped strand imports.
    rel_ghost = f"t2/{ghost}.md"
    _write_memory(checkout, rel_ghost, ghost_content)
    second = _run(
        store,
        outbox,
        _FakeTransport([("A", rel_ghost), ("A", strand_rel)]),
        checkout,
    )

    assert second.strands_imported == 1
    assert second.strands_skipped == 0
    assert asyncio.run(store.list_strands()) == [(a, ghost, "caused", 1.0)]


def test_malformed_strand_file_is_skipped_and_counted(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A strand file that fails to decode is skipped, counted and
    logged path-only — and the memories in the same batch still import
    (one bad file never aborts the batch, like a malformed memory file)."""
    checkout = _git_checkout(tmp_path)
    content = "imports beside a bad strand"
    mid = _hash(content)
    rel = f"t1/{mid}.md"
    _write_memory(checkout, rel, content)
    bad_rel = f"strands/{_sid(mid, mid, 'near')}.json"
    (checkout / "strands").mkdir(exist_ok=True)
    (checkout / bad_rel).write_bytes(b"{not json at all")

    with caplog.at_level("WARNING"):
        report = _run(
            RelationalStore(":memory:"),
            SQLiteOutbox(tmp_path / "o.db"),
            _FakeTransport([("A", rel), ("A", bad_rel)]),
            checkout,
        )

    assert report.imported == 1
    assert report.strands_imported == 0
    assert report.strands_skipped == 1
    assert bad_rel in caplog.text


def test_strand_file_under_a_foreign_name_is_left_alone(tmp_path: Path) -> None:
    """A file under ``strands/`` that is not ``<64 hex>.json`` is not a
    strand record (fixed roots are recognised by shape) and not a
    memory file either — left alone, never counted."""
    checkout = _git_checkout(tmp_path)
    content = "beside a stray strand file"
    mid = _hash(content)
    rel = f"t1/{mid}.md"
    _write_memory(checkout, rel, content)
    stray_rel = "strands/notes.txt"
    (checkout / "strands").mkdir(exist_ok=True)
    (checkout / stray_rel).write_text("stray", encoding="utf-8")

    report = _run(
        RelationalStore(":memory:"),
        SQLiteOutbox(tmp_path / "o.db"),
        _FakeTransport([("A", rel), ("A", stray_rel)]),
        checkout,
    )

    assert report.read == 1
    assert report.imported == 1
    assert report.strands_imported == 0
    assert report.strands_skipped == 0
    assert report.unreadable == 0


def test_strand_file_whose_id_disagrees_with_its_endpoints_is_skipped(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """One id rule on both sides: a strand record whose ``strand_id``
    is not the one its endpoints and link type derive
    (``codec.strand_id_for`` — the rule the push names the file by),
    or whose id differs from its file name, is malformed — skipped and
    counted, never landed under an id the push would never write."""
    checkout = _git_checkout(tmp_path)
    content_a = "id rule endpoint alpha"
    content_b = "id rule endpoint beta"
    a = _hash(content_a)
    b = _hash(content_b)
    rel_a = f"t1/{a}.md"
    rel_b = f"t1/{b}.md"
    _write_memory(checkout, rel_a, content_a)
    _write_memory(checkout, rel_b, content_b)
    true_id = _sid(a, b, "near")
    forged_id = _sid(a, b, "caused")  # valid hex, wrong derivation
    # A record whose payload id disagrees with its endpoints (the file
    # itself is named by the derived id) ...
    misnamed_payload = f"strands/{true_id}.json"
    (checkout / "strands").mkdir(exist_ok=True)
    (checkout / misnamed_payload).write_bytes(
        codec.encode_strand_record(forged_id, a, b, "near", 1.0)
    )
    # ... and a valid record parked under another strand's file name.
    misnamed_file = f"strands/{forged_id}.json"
    (checkout / misnamed_file).write_bytes(
        codec.encode_strand_record(true_id, a, b, "near", 1.0)
    )
    store = RelationalStore(":memory:")

    with caplog.at_level("WARNING"):
        report = _run(
            store,
            SQLiteOutbox(tmp_path / "o.db"),
            _FakeTransport(
                [
                    ("A", rel_a),
                    ("A", rel_b),
                    ("A", misnamed_payload),
                    ("A", misnamed_file),
                ]
            ),
            checkout,
        )

    assert report.imported == 2
    assert report.strands_imported == 0
    assert report.strands_skipped == 2
    assert misnamed_payload in caplog.text
    assert misnamed_file in caplog.text
    assert asyncio.run(store.list_strands()) == []


# ---------------------------------------------------------------------------
# State + head — recorded as synced; unborn branch stays None
# ---------------------------------------------------------------------------


def test_head_is_recorded_as_synced(tmp_path: Path) -> None:
    """After a pull the state holds the checkout's HEAD, the run
    stamp, and exported_projects carried over unchanged."""
    checkout = _git_checkout(tmp_path)
    rel = "wing-a/general/unsorted/t1/aaa.md"
    _write_memory(checkout, rel, "head probe memory")
    _git("-C", str(checkout), "add", rel)
    _git("-C", str(checkout), "commit", "-m", "head probe")
    head_before = _git("-C", str(checkout), "rev-parse", "HEAD")
    save(checkout, SyncState(exported_projects=("legacy",)))

    report = _run(
        RelationalStore(":memory:"),
        SQLiteOutbox(tmp_path / "o.db"),
        _FakeTransport([("A", rel)]),
        checkout,
    )

    assert report.head == head_before
    state = load(checkout)
    assert state.last_synced_commit == head_before
    assert state.last_run == _NOW
    assert state.exported_projects == ("legacy",)
    assert report.state_saved is True


def test_unborn_branch_records_no_synced_commit_and_does_not_crash(
    tmp_path: Path,
) -> None:
    """A checkout with no commits: rev-parse HEAD fails — pull records None."""
    checkout = _git_checkout(tmp_path)
    transport = _FakeTransport([])

    report = _run(
        RelationalStore(":memory:"),
        SQLiteOutbox(tmp_path / "o.db"),
        transport,
        checkout,
    )

    assert report.head is None
    state = load(checkout)
    assert state.last_synced_commit is None
    assert state.last_run == _NOW
    assert report.state_saved is True


# ---------------------------------------------------------------------------
# Real git — two checkouts: seed pushes cluster files, pull imports them
# ---------------------------------------------------------------------------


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


def _commit_memory_file(seed: Path, remote: Path, rel: str, content: str) -> str:
    """Commit one cluster memory file on the seed and push; return the commit id."""
    path = seed / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_memory_bytes(content))
    _git("-C", str(seed), "add", rel)
    _git("-C", str(seed), "commit", "-m", f"add {rel}")
    _git("-C", str(seed), "push", "-q", "origin", "HEAD:refs/heads/main")
    return _git("-C", str(seed), "rev-parse", "HEAD")


@_NEEDS_GIT
def test_real_git_pull_imports_pushed_files_and_records_head(tmp_path: Path) -> None:
    """The full shape against real git: a seeded remote, a cloned pull
    checkout, run_pull imports the pushed memory, records the head, and
    leaves the worktree untouched."""
    remote = _init_bare_remote(tmp_path)
    seed = _clone_checkout(tmp_path, remote, "seed")
    content = "real git pulled memory"
    rel = "wing-a/general/unsorted/t1/aaa.md"
    _commit_memory_file(seed, remote, rel, content)

    pull_checkout = _clone_checkout(tmp_path, remote, "pull-checkout")
    save(pull_checkout, SyncState(exported_projects=("legacy",)))
    head_before = _git("-C", str(pull_checkout), "rev-parse", "HEAD")
    store = RelationalStore(":memory:")
    outbox = SQLiteOutbox(tmp_path / "o.db")
    cluster = ClusterConfig(
        remote=str(remote), branch="main", projects=["wing-a"], local_project="local"
    )
    transport = GitClusterTransport(cluster, pull_checkout)

    report = asyncio.run(
        run_pull(
            store,
            outbox,
            transport,
            cluster,
            cluster_name="cluster",
            checkout=pull_checkout,
            provider=FakeEmbedder(dim=8),
            vector_index=_RecordingIndex(),
            now=_NOW,
        )
    )

    assert report.read == 1
    assert report.imported == 1
    assert report.head == head_before
    state = load(pull_checkout)
    assert state.last_synced_commit == head_before
    assert state.exported_projects == ("legacy",)
    row = _memory(store, _hash(content))
    assert row.project == "local"
    assert row.topic_id == "cluster:t1"
    # Pull is read-only on the worktree: clean tree, no new commit.
    assert _git("-C", str(pull_checkout), "status", "--porcelain") == ""
    assert _git("-C", str(pull_checkout), "rev-parse", "HEAD") == head_before


@_NEEDS_GIT
def test_real_git_second_pull_is_incremental(tmp_path: Path) -> None:
    """After the first pull, a second run reads only the diff since the
    recorded head — one new file imports, the old one is not re-read."""
    remote = _init_bare_remote(tmp_path)
    seed = _clone_checkout(tmp_path, remote, "seed")
    rel1 = "wing-a/general/unsorted/t1/aaa.md"
    rel2 = "wing-a/general/unsorted/t1/bbb.md"
    _commit_memory_file(seed, remote, rel1, "incremental one")
    _commit_memory_file(seed, remote, rel2, "incremental two")

    pull_checkout = _clone_checkout(tmp_path, remote, "pull-checkout")
    store = RelationalStore(":memory:")
    outbox = SQLiteOutbox(tmp_path / "o.db")
    cluster = ClusterConfig(
        remote=str(remote), branch="main", projects=["wing-a"], local_project="local"
    )
    transport = GitClusterTransport(cluster, pull_checkout)

    def run() -> PullReport:
        return asyncio.run(
            run_pull(
                store,
                outbox,
                transport,
                cluster,
                cluster_name="cluster",
                checkout=pull_checkout,
                provider=FakeEmbedder(dim=8),
                vector_index=_RecordingIndex(),
                now=_NOW,
            )
        )

    first = run()
    assert first.imported == 2  # first sync: since=None reads all
    second = run()
    assert second.read == 0  # nothing moved since the recorded head
    assert second.imported == 0
    assert second.state_saved is True


@_NEEDS_GIT
def test_real_git_deletion_reaches_the_second_store(tmp_path: Path) -> None:
    """A deletion pushed to the remote reaches a member that pulled
    before the deletion: the incremental diff reports one ``D``, the
    second pull forgets the memory, and nothing else in the batch
    moves."""
    remote = _init_bare_remote(tmp_path)
    seed = _clone_checkout(tmp_path, remote, "seed")
    content = "real git deleted memory"
    mid = _hash(content)
    rel = f"t1/{mid}.md"
    _commit_memory_file(seed, remote, rel, content)

    pull_checkout = _clone_checkout(tmp_path, remote, "pull-checkout")
    store = RelationalStore(":memory:")
    outbox = SQLiteOutbox(tmp_path / "o.db")
    cluster = ClusterConfig(
        remote=str(remote), branch="main", projects=["wing-a"], local_project="local"
    )
    transport = GitClusterTransport(cluster, pull_checkout)

    def run() -> PullReport:
        return asyncio.run(
            run_pull(
                store,
                outbox,
                transport,
                cluster,
                cluster_name="cluster",
                checkout=pull_checkout,
                provider=FakeEmbedder(dim=8),
                vector_index=_RecordingIndex(),
                now=_NOW,
            )
        )

    first = run()
    assert first.imported == 1
    assert first.forgotten == 0

    # Delete the file on the seed and push — the member's next pull
    # reads the deletion from the incremental diff.
    _git("-C", str(seed), "rm", rel)
    _git("-C", str(seed), "commit", "-m", f"delete {rel}")
    _git("-C", str(seed), "push", "-q", "origin", "HEAD:refs/heads/main")

    second = run()

    assert second.forgotten == 1
    assert second.read == 0
    assert second.imported == 0
    assert asyncio.run(store.find_memory(mid)) is None
    # The run still records the head — deletion work is durable state.
    assert load(pull_checkout).last_synced_commit == _git(
        "-C", str(pull_checkout), "rev-parse", "HEAD"
    )


@_NEEDS_GIT
def test_real_git_pull_leaves_judgment_files_in_the_checkout(
    tmp_path: Path,
) -> None:
    """A judgment file on the remote is not a memory file (the codec
    recognises by header, and ``judgments/<id>.json`` is JSON): the
    pull leaves it in the worktree untouched — the fast-forward has
    already checked it out, and run_pull is read-only on the worktree —
    never counts it as read or imported, and nothing deletes it.  That
    is what lets every member's judged-once reuse
    (:func:`~mem_core.sync.judge.verdicts.read_judgment`) find it
    (outcome-audit gap 2)."""
    remote = _init_bare_remote(tmp_path)
    seed = _clone_checkout(tmp_path, remote, "seed")
    mid = _hash("the judged memory")
    judgment_bytes = codec.encode_judgment(mid, _hash("its candidate"), "same", 0.9)
    rel = f"judgments/{mid}.json"
    (seed / "judgments").mkdir()
    (seed / rel).write_bytes(judgment_bytes)
    _git("-C", str(seed), "add", rel)
    _git("-C", str(seed), "commit", "-m", "seed judgment")
    _git("-C", str(seed), "push", "-q", "origin", "HEAD:refs/heads/main")

    pull_checkout = _clone_checkout(tmp_path, remote, "pull-checkout")
    store = RelationalStore(":memory:")
    outbox = SQLiteOutbox(tmp_path / "o.db")
    cluster = ClusterConfig(
        remote=str(remote), branch="main", projects=["wing-a"], local_project="local"
    )
    transport = GitClusterTransport(cluster, pull_checkout)

    report = asyncio.run(
        run_pull(
            store,
            outbox,
            transport,
            cluster,
            cluster_name="cluster",
            checkout=pull_checkout,
            provider=FakeEmbedder(dim=8),
            vector_index=_RecordingIndex(),
            now=_NOW,
        )
    )

    # The judgment is never treated as a memory file — and a deleted
    # judgment path is never a deletion order either (its file name is
    # not ``<64 hex>.md``).
    assert report.read == 0
    assert report.imported == 0
    assert report.forgotten == 0
    assert report.unreadable == 0
    assert report.skipped_invalid == 0
    # The file is in the checkout, byte-identical — the fetch's checkout
    # is what landed it; the pull neither touched nor removed it.
    assert (pull_checkout / rel).read_bytes() == judgment_bytes
    # The run still records the head — the judgment is durable state.
    assert load(pull_checkout).last_synced_commit == _git(
        "-C", str(pull_checkout), "rev-parse", "HEAD"
    )
