"""Tests for mem_core.sync.judge.verdicts and the engine hook (3.19).

Carries the verdict half of the segment's Verify clauses:

* a ``same`` verdict writes a judgment record and never modifies
  either memory;
* a pair is judged once — an existing judgment file is reused and the
  memory is never re-judged (per-memory existence reuse, coordinator
  ruling); cross-member propagation lands with the push/pull staging
  (outcome-audit gap 2): the push engine commits ``judgments/`` and a
  pull leaves the files in the checkout, so the reuse holds across
  members — pinned by the real-git cross-member test below;
* the sync cycle completes when the judge fails, with the judge
  reported as skipped — construction-time failures raise to the caller
  and are NOT contained, call-time failures are (coordinator ruling);
* the optional local ``near`` strand is off by default.

House style (test_judge.py / test_engine.py): sync tests wrapping
``asyncio.run``, real in-memory stores, real outbox files, ``FakeJudge``
and scripted fakes — no network, no model.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import subprocess
from pathlib import Path
from typing import Any

import pytest

from mem_core.config import PalaceConfig
from mem_core.embedding.fake_provider import FakeEmbedder
from mem_core.ports import JudgeVerdict
from mem_core.storage.outbox_sqlite import SQLiteOutbox
from mem_core.storage.relational_store import RelationalStore
from mem_core.sync.codec import decode_judgment
from mem_core.sync.engine import build_judge_pass, run_cycle
from mem_core.sync.git_palace import GitPalaceTransport
from mem_core.sync.judge import verdicts as verdicts_module
from mem_core.sync.judge.fake import FakeJudge
from mem_core.sync.judge.verdicts import (
    NEAR_STRANDS_ENABLED,
    DuplicateJudgePass,
    judgment_path,
    read_judgment,
    write_judgment,
)
from mem_core.sync.palace import PalaceFiles
from mem_core.sync.pull import run_pull
from mem_core.sync.push import run_push
from mem_core.types import Hit, Memory, Scope

_NOW = "2026-12-18T00:00:00+00:00"
_EMBEDDING = [0.1, 0.2, 0.3]

_HAS_GIT = subprocess.run(["git", "--version"], capture_output=True).returncode == 0
_NEEDS_GIT = pytest.mark.skipif(not _HAS_GIT, reason="git executable not found")


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


def _memory(content: str, project: str = "p1", *, topic_id: str = "t-p1") -> Memory:
    return Memory(
        memory_id=hashlib.sha256(content.encode("utf-8")).hexdigest(),
        project=project,
        topic_id=topic_id,
        content=content,
        embedding=_EMBEDDING,
        idempotency_key=hashlib.sha256(content.encode("utf-8")).hexdigest(),
        embedding_model_id="fake-model",
    )


def _store_with(memories: list[Memory]) -> RelationalStore:
    """A store holding *memories*; every memory's topic upserted first
    (the schema enforces the topic foreign key)."""
    store = RelationalStore(":memory:")
    seen: set[str] = set()
    for mem in memories:
        if mem.topic_id not in seen:
            seen.add(mem.topic_id)
            asyncio.run(store.upsert_topic(mem.topic_id, mem.project, mem.topic_id))
    for mem in memories:
        asyncio.run(store.append(mem))
    return store


class _ScriptedIndex:
    """Vector index stand-in replaying scripted hits for every search
    (candidates exclude the judged id themselves)."""

    def __init__(self, hits: list[Hit]) -> None:
        self._hits = hits

    async def search(
        self, query_embedding: list[float], *, k: int = 10, scope: Scope | None = None
    ) -> list[Hit]:
        return list(self._hits)


class _ScriptedJudge:
    """DuplicateJudge stand-in returning scripted verdicts per memory."""

    def __init__(self, verdicts: dict[str, list[JudgeVerdict]]) -> None:
        self._verdicts = verdicts
        self.calls: list[tuple[str, list[str]]] = []

    async def judge_duplicates(
        self,
        memory_id: str,
        content: str,
        candidates: Any,
    ) -> list[JudgeVerdict]:
        self.calls.append((memory_id, [c.memory_id for c in candidates]))
        return list(self._verdicts.get(memory_id, []))


class _RaisingJudge:
    """DuplicateJudge stand-in whose every call fails (the 3.18 adapter
    raising on an endpoint error)."""

    async def judge_duplicates(self, *args: Any, **kw: Any) -> list[JudgeVerdict]:
        raise RuntimeError("judge endpoint down")


def _pass(
    judge: Any,
    store: RelationalStore,
    outbox: SQLiteOutbox,
    index: Any,
    checkout: Path,
    projects: list[str] | None = None,
) -> DuplicateJudgePass:
    """Build the pass through the engine hook — the production shape."""
    return build_judge_pass(
        judge=judge,
        store=store,
        outbox=outbox,
        vector_index=index,
        palace=PalaceConfig(
            remote="shared",
            branch="main",
            projects=projects if projects is not None else ["p1"],
        ),
        checkout=checkout,
    )


def _judgment_file(checkout: Path, memory_id: str) -> Path:
    return checkout / judgment_path(memory_id)


# ---------------------------------------------------------------------------
# Judged once — the existing judgment is reused
# ---------------------------------------------------------------------------


def test_existing_judgment_is_reused_and_never_rejudged(tmp_path: Path) -> None:
    """A judgment file already in the checkout means the memory was
    judged: the pass reuses it (counts it as reused), calls the judge
    zero times and leaves the record bytes untouched."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    m1 = _memory("one")
    m2 = _memory("two")
    store = _store_with([m1, m2])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(m1.memory_id, "p1", "upsert"))
    fake = FakeJudge(force_label="same")
    pass_ = _pass(
        fake, store, outbox, _ScriptedIndex([Hit(m2.memory_id, 0.99, 1)]), checkout
    )
    before = write_judgment(checkout, m1.memory_id, m2.memory_id, "same", 1.0)
    assert before is True

    result = asyncio.run(pass_.judge())

    assert fake._judge_calls == 0
    assert result.reused == 1
    assert result.judged == 0
    record = read_judgment(checkout, m1.memory_id)
    assert record is not None
    assert record["candidate_id"] == m2.memory_id
    assert record["verdict"] == "same"


def test_write_judgment_is_byte_deterministic_a_replay_is_a_noop(
    tmp_path: Path,
) -> None:
    """The codec encoding is byte-deterministic: rewriting the same
    record reports no write and keeps identical bytes."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    assert write_judgment(checkout, "m1", "m2", "same", 0.75) is True
    first = _judgment_file(checkout, "m1").read_bytes()
    assert write_judgment(checkout, "m1", "m2", "same", 0.75) is False
    assert _judgment_file(checkout, "m1").read_bytes() == first


# ---------------------------------------------------------------------------
# A same verdict writes a record and never modifies either memory
# ---------------------------------------------------------------------------


def test_same_verdict_writes_record_and_never_modifies_either_memory(
    tmp_path: Path,
) -> None:
    """The ``same`` verdict lands as one judgment record (the codec
    pair: judged id + candidate id); both memories keep their verbatim
    content — the verdict only links, never edits (invariants 1-2)."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    m1 = _memory("one")
    m2 = _memory("two")
    store = _store_with([m1, m2])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(m1.memory_id, "p1", "upsert"))
    fake = FakeJudge(force_label="same")
    pass_ = _pass(
        fake, store, outbox, _ScriptedIndex([Hit(m2.memory_id, 0.99, 1)]), checkout
    )

    result = asyncio.run(pass_.judge())

    assert fake._judge_calls == 1
    assert result.judged == 1
    assert result.records_written == 1
    record = decode_judgment(_judgment_file(checkout, m1.memory_id).read_bytes())
    assert record["memory_id"] == m1.memory_id
    assert record["candidate_id"] == m2.memory_id
    assert record["verdict"] == "same"
    assert record["confidence"] == 1.0
    # Neither memory changed — content is the source of truth.
    after_m1 = asyncio.run(store.find_memory(m1.memory_id))
    after_m2 = asyncio.run(store.find_memory(m2.memory_id))
    assert after_m1 is not None and after_m1.content == "one"
    assert after_m2 is not None and after_m2.content == "two"
    # The judgment file is the only new artifact in the checkout.
    written = sorted(
        p.relative_to(checkout).as_posix() for p in checkout.rglob("*") if p.is_file()
    )
    assert written == [judgment_path(m1.memory_id)]


def test_one_record_per_memory_prefers_the_same_verdict(tmp_path: Path) -> None:
    """The codec holds one pair per memory: when the judge returned
    several verdicts, the ``same`` one is the record."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    m1 = _memory("one")
    m2 = _memory("two")
    m3 = _memory("three")
    store = _store_with([m1, m2, m3])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(m1.memory_id, "p1", "upsert"))
    judge = _ScriptedJudge(
        {
            m1.memory_id: [
                JudgeVerdict(m2.memory_id, "distinct", 0.9),
                JudgeVerdict(m3.memory_id, "same", 0.8),
            ]
        }
    )
    pass_ = _pass(
        judge,
        store,
        outbox,
        _ScriptedIndex([Hit(m2.memory_id, 0.95, 1), Hit(m3.memory_id, 0.9, 2)]),
        checkout,
    )

    asyncio.run(pass_.judge())

    record = decode_judgment(_judgment_file(checkout, m1.memory_id).read_bytes())
    assert record["candidate_id"] == m3.memory_id
    assert record["verdict"] == "same"
    assert judge.calls == [(m1.memory_id, [m2.memory_id, m3.memory_id])]


def test_first_verdict_is_the_record_when_no_verdict_is_same(
    tmp_path: Path,
) -> None:
    """With no ``same`` verdict the first verdict is still recorded —
    the file's existence is what makes the memory judged-once."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    m1 = _memory("one")
    m2 = _memory("two")
    store = _store_with([m1, m2])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(m1.memory_id, "p1", "upsert"))
    judge = _ScriptedJudge(
        {
            m1.memory_id: [
                JudgeVerdict(m2.memory_id, "related", 0.6),
                JudgeVerdict(m2.memory_id, "distinct", 0.4),
            ]
        }
    )
    pass_ = _pass(
        judge, store, outbox, _ScriptedIndex([Hit(m2.memory_id, 0.9, 1)]), checkout
    )

    asyncio.run(pass_.judge())

    record = decode_judgment(_judgment_file(checkout, m1.memory_id).read_bytes())
    assert record["verdict"] == "related"


# ---------------------------------------------------------------------------
# The judge set — pending upsert rows, bounded candidates
# ---------------------------------------------------------------------------


def test_judge_is_called_once_per_memory_with_its_candidates(
    tmp_path: Path,
) -> None:
    """One ``judge_duplicates`` call per pending upsert row, with the
    bounded candidate list — the judged memory never among them."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    m1 = _memory("one")
    m2 = _memory("two")
    m3 = _memory("three")
    store = _store_with([m1, m2, m3])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(m1.memory_id, "p1", "upsert"))
    fake = FakeJudge()
    pass_ = _pass(
        fake,
        store,
        outbox,
        _ScriptedIndex(
            [
                Hit(m1.memory_id, 1.0, 1),
                Hit(m2.memory_id, 0.9, 2),
                Hit(m3.memory_id, 0.85, 3),
            ]
        ),
        checkout,
    )

    asyncio.run(pass_.judge())

    assert fake._judge_calls == 1
    assert fake._judged_pairs == [
        (m1.memory_id, m2.memory_id),
        (m1.memory_id, m3.memory_id),
    ]


def test_empty_candidates_make_zero_judge_calls(tmp_path: Path) -> None:
    """Nothing above the floor → no candidates → the judge is never
    called and nothing is recorded (re-checked next pass)."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    m1 = _memory("one")
    store = _store_with([m1])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(m1.memory_id, "p1", "upsert"))
    fake = FakeJudge()
    pass_ = _pass(fake, store, outbox, _ScriptedIndex([]), checkout)

    result = asyncio.run(pass_.judge())

    assert fake._judge_calls == 0
    assert result.skipped == 1
    assert not _judgment_file(checkout, m1.memory_id).exists()


def test_delete_rows_are_never_judged(tmp_path: Path) -> None:
    """A pending ``delete`` travels as a tombstone, never through the
    judge."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    m1 = _memory("one")
    store = _store_with([m1])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(m1.memory_id, "p1", "delete"))
    fake = FakeJudge()
    pass_ = _pass(
        fake, store, outbox, _ScriptedIndex([Hit("other", 0.99, 1)]), checkout
    )

    result = asyncio.run(pass_.judge())

    assert fake._judge_calls == 0
    assert result.judged == 0 and result.reused == 0 and result.skipped == 0
    assert not _judgment_file(checkout, m1.memory_id).exists()


# ---------------------------------------------------------------------------
# The optional near strand — off by default
# ---------------------------------------------------------------------------


def test_near_strand_is_off_by_default(tmp_path: Path) -> None:
    """The default ships opt-out: even a ``same`` verdict adds no
    strand — the flag is a module constant (no settings field in this
    segment's file list)."""
    assert NEAR_STRANDS_ENABLED is False
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    m1 = _memory("one")
    m2 = _memory("two")
    store = _store_with([m1, m2])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(m1.memory_id, "p1", "upsert"))
    pass_ = _pass(
        FakeJudge(force_label="same"),
        store,
        outbox,
        _ScriptedIndex([Hit(m2.memory_id, 0.99, 1)]),
        checkout,
    )

    result = asyncio.run(pass_.judge())

    assert result.strands_added == 0
    assert asyncio.run(store.find_strands_for(m1.memory_id, "near")) == []


def test_near_strand_on_adds_the_deterministic_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the flag on, every ``same`` verdict adds a ``near`` strand
    with the exchange strand id — a link only, idempotent, and the
    record still lands."""
    monkeypatch.setattr(verdicts_module, "NEAR_STRANDS_ENABLED", True)
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    m1 = _memory("one")
    m2 = _memory("two")
    store = _store_with([m1, m2])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(m1.memory_id, "p1", "upsert"))
    pass_ = _pass(
        FakeJudge(force_label="same"),
        store,
        outbox,
        _ScriptedIndex([Hit(m2.memory_id, 0.99, 1)]),
        checkout,
    )

    result = asyncio.run(pass_.judge())
    strands = asyncio.run(store.find_strands_for(m1.memory_id, "near"))

    assert result.strands_added == 1
    assert len(strands) == 1
    strand_id, source_id, target_id = strands[0]
    assert (
        strand_id
        == hashlib.sha256(f"{m1.memory_id}:{m2.memory_id}:near".encode()).hexdigest()
    )
    assert (source_id, target_id) == (m1.memory_id, m2.memory_id)
    # Replaying the pass reuses the record — no second strand.
    asyncio.run(pass_.judge())
    assert len(asyncio.run(store.find_strands_for(m1.memory_id, "near"))) == 1


# ---------------------------------------------------------------------------
# Failure shapes — construction-time vs call-time (coordinator ruling)
# ---------------------------------------------------------------------------


def test_construction_touches_neither_judge_nor_store(tmp_path: Path) -> None:
    """Building the pass constructs nothing and calls nothing — a judge
    that fails at construction fails in the caller, before any cycle."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    fake = FakeJudge()
    pass_ = build_judge_pass(
        judge=fake,
        store=RelationalStore(":memory:"),
        outbox=SQLiteOutbox(tmp_path / "outbox.db"),
        vector_index=_ScriptedIndex([]),
        palace=PalaceConfig(remote="shared", projects=["p1"]),
        checkout=checkout,
    )
    assert isinstance(pass_, DuplicateJudgePass)
    assert fake._judge_calls == 0
    assert list(checkout.iterdir()) == []


def test_corrupt_judgment_file_is_replaced_not_fatal(tmp_path: Path) -> None:
    """A present but undecodable judgment file reads as absent (review
    fix): the memory is re-judged and the corrupt record is atomically
    replaced — one bad file no longer fails the judge pass every cycle
    (the old raise wedged judgment for every memory until a human
    deleted the file)."""
    checkout = tmp_path / "checkout"
    (checkout / "judgments").mkdir(parents=True)
    m1 = _memory("one")
    m2 = _memory("two")
    _judgment_file(checkout, m1.memory_id).write_bytes(b"{not a judgment")
    store = _store_with([m1, m2])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(m1.memory_id, "p1", "upsert"))
    fake = FakeJudge()
    pass_ = _pass(
        fake, store, outbox, _ScriptedIndex([Hit(m2.memory_id, 0.99, 1)]), checkout
    )

    result = asyncio.run(pass_.judge())

    assert result.judged == 1
    assert fake._judge_calls == 1
    # The corrupt bytes are gone: the record is the fresh one.
    record = decode_judgment(_judgment_file(checkout, m1.memory_id).read_bytes())
    assert record["memory_id"] == m1.memory_id


def test_judge_pass_caps_rows_and_defers_the_rest(tmp_path: Path) -> None:
    """The per-pass row cap (review fix): one judge call per row, so a
    backlog larger than ``MAX_JUDGE_ROWS_PER_PASS`` judges only the cap
    this pass and counts the rest as deferred — the next pass resumes
    (judging never acks the outbox rows; the push pass does)."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    cap = verdicts_module.MAX_JUDGE_ROWS_PER_PASS
    memories = [_memory(f"memory {i}") for i in range(cap + 5)]
    store = _store_with(memories)
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    for mem in memories:
        asyncio.run(outbox.record(mem.memory_id, "p1", "upsert"))
    fake = FakeJudge()
    pass_ = _pass(
        fake,
        store,
        outbox,
        _ScriptedIndex([Hit(m.memory_id, 0.9, 1) for m in memories]),
        checkout,
    )

    result = asyncio.run(pass_.judge())

    assert result.judged == cap
    assert result.deferred == 5
    assert fake._judge_calls == cap
    assert result.records_written == cap


def test_call_time_judge_failure_propagates_from_the_pass(
    tmp_path: Path,
) -> None:
    """The pass does not swallow judge errors — containment belongs to
    the cycle's seam, reported as ``judge_status == "failed"``."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    m1 = _memory("one")
    m2 = _memory("two")
    store = _store_with([m1, m2])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(m1.memory_id, "p1", "upsert"))
    pass_ = _pass(
        _RaisingJudge(),
        store,
        outbox,
        _ScriptedIndex([Hit(m2.memory_id, 0.99, 1)]),
        checkout,
    )

    with pytest.raises(RuntimeError, match="judge endpoint down"):
        asyncio.run(pass_.judge())


# ---------------------------------------------------------------------------
# The cycle — judge failure is contained, the cycle completes
# ---------------------------------------------------------------------------


def _git_checkout(tmp_path: Path, name: str) -> Path:
    """An empty git repo (no commits — unborn branch) with a test
    identity (the test_engine precedent)."""
    checkout = tmp_path / name
    checkout.mkdir()
    subprocess.run(
        ["git", "init", "-q", "-b", "main", str(checkout)],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(checkout), "config", "user.email", "t@example.invalid"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(checkout), "config", "user.name", "t"],
        check=True,
        capture_output=True,
    )
    return checkout


class _QuietTransport:
    """PalaceTransport stand-in: nothing changed on the remote, every
    push accepted (the test_engine ``_FakeTransport`` shape)."""

    def __init__(self) -> None:
        self.push_calls = 0

    async def open(self) -> None:
        return None

    async def fetch_fast_forward(self) -> None:
        return None

    async def changed_paths(self, since: str | None) -> list[tuple[str, str]]:
        return []

    async def push(self) -> bool:
        self.push_calls += 1
        return True


@_NEEDS_GIT
def test_cycle_completes_when_the_judge_fails(tmp_path: Path) -> None:
    """The Verify clause end to end: the judge fails at call time, the
    cycle still completes and the report says the judge did not run
    (``judge_status == "failed"`` — reported as skipped)."""
    checkout = _git_checkout(tmp_path, "checkout")
    m1 = _memory("one")
    m2 = _memory("two")
    store = _store_with([m1, m2])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(m1.memory_id, "p1", "upsert"))
    transport = _QuietTransport()
    pass_ = build_judge_pass(
        judge=_RaisingJudge(),
        store=store,
        outbox=outbox,
        vector_index=_ScriptedIndex([Hit(m2.memory_id, 0.99, 1)]),
        palace=PalaceConfig(remote="shared", branch="main", projects=["p1"]),
        checkout=checkout,
    )

    report = asyncio.run(
        run_cycle(
            store,
            outbox,
            transport,
            PalaceFiles(checkout),
            PalaceConfig(remote="shared", branch="main", projects=["p1"]),
            palace_name="pal",
            checkout=checkout,
            provider=FakeEmbedder(dim=8),
            vector_index=_ScriptedIndex([Hit(m2.memory_id, 0.99, 1)]),
            source_paths=False,
            judge=pass_,
            now=_NOW,
        )
    )

    assert report.judge_status == "failed"
    assert report.dry_run is False
    assert report.pull is not None
    assert report.push is not None
    assert report.push.pushed is True
    assert transport.push_calls == 1
    # The failed memory left no judgment behind.
    assert not (checkout / judgment_path(m1.memory_id)).exists()


# ---------------------------------------------------------------------------
# Cross-member judged-once — real git two checkouts (audit gap 2)
# ---------------------------------------------------------------------------


def _init_bare_remote(tmp_path: Path) -> Path:
    """An empty bare remote with a ``main`` branch (test_push shape)."""
    remote = tmp_path / "remote.git"
    subprocess.run(
        ["git", "init", "--bare", "-b", "main", str(remote)],
        check=True,
        capture_output=True,
    )
    return remote


def _clone_checkout(tmp_path: Path, remote: Path, name: str) -> Path:
    """Clone the remote with a test identity; return the checkout path."""
    checkout = tmp_path / name
    subprocess.run(
        ["git", "clone", "-q", str(remote), str(checkout)],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(checkout), "config", "user.email", "t@example.invalid"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(checkout), "config", "user.name", "t"],
        check=True,
        capture_output=True,
    )
    return checkout


def _git(*args: str) -> str:
    """Run a real git command synchronously for fixture assertions."""
    result = subprocess.run(["git", *args], check=True, capture_output=True, text=True)
    return result.stdout.strip()


class _PullIndex:
    """Vector-index stand-in for the pull step — ``run_pull`` calls
    ``index_memory`` duck-typed (the Storer precedent)."""

    def __init__(self) -> None:
        self.indexed: list[str] = []

    async def index_memory(self, memory_id: str, embedding: list[float]) -> None:
        self.indexed.append(memory_id)

    async def search(self, query_embedding: list[float], **kw: Any) -> list[Any]:
        return []


@_NEEDS_GIT
def test_judgment_propagates_across_members_and_is_not_rejudged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Outcome-audit gap 2 — cross-member judged-once, real git
    two-checkouts (plan §3.7): member A judges a memory and pushes; the
    judgment file rides the palace commit (the commit-message count is
    memories only — judgments are not plan changes) even though the
    memory itself is guard-held and never reaches the remote.  Member B,
    holding the same memory with its own pending row, pulls: the
    judgment file lands in B's checkout untouched (it is not a memory
    file, so the pull leaves it alone), and B's judge pass REUSES it —
    zero judge calls for that memory.  The judgment record holds ids
    and labels only, and no log line at any level carries memory
    content."""
    secret_content = "deploy with AKIAABCDEFGHIJKLMNOP and nothing else"
    remote = _init_bare_remote(tmp_path)

    # -- Member A: the judge pass writes the judgment; the push commits
    # and pushes it.  The secret memory itself is held by the export
    # guard (its content matches a credential pattern), so only the
    # judgment travels — the shape that makes cross-member reuse load-
    # bearing: B's pending row survives the pull and meets the record.
    a_checkout = _clone_checkout(tmp_path, remote, "a-checkout")
    secret = _memory(secret_content)
    candidate = _memory("member a candidate two")
    clean = _memory("member a clean note")
    a_store = _store_with([secret, candidate, clean])
    a_outbox = SQLiteOutbox(tmp_path / "a-outbox.db")
    asyncio.run(a_outbox.record(secret.memory_id, "p1", "upsert"))
    asyncio.run(a_outbox.record(clean.memory_id, "p1", "upsert"))
    a_judge = _ScriptedJudge(
        {secret.memory_id: [JudgeVerdict(candidate.memory_id, "same", 0.9)]}
    )
    a_index = _ScriptedIndex([Hit(candidate.memory_id, 0.99, 1)])
    a_pass = _pass(a_judge, a_store, a_outbox, a_index, a_checkout)
    palace = PalaceConfig(
        remote=str(remote), branch="main", projects=["p1"], local_project="local"
    )
    transport_a = GitPalaceTransport(palace, a_checkout)

    with caplog.at_level(logging.DEBUG):
        result_a = asyncio.run(a_pass.judge())
        push_report = asyncio.run(
            run_push(
                a_store,
                a_outbox,
                PalaceFiles(a_checkout),
                transport_a,
                palace,
                checkout=a_checkout,
                source_paths=False,
                now=_NOW,
            )
        )

    assert result_a.records_written == 1
    assert push_report.pushed is True
    assert push_report.committed is True
    assert push_report.held_ids == (secret.memory_id,)
    judgment_rel = judgment_path(secret.memory_id)
    remote_files = _git(
        "-C", str(remote), "ls-tree", "-r", "--name-only", "main"
    ).splitlines()
    # The judgment is on the remote; the secret memory is not — the two
    # clean memories (the clean row + the candidate backfill), the
    # judgment, and the bootstrap root files (palace.json +
    # .gitattributes, committed by the outcome-audit bootstrap wiring)
    # are all the remote holds.
    assert judgment_rel in remote_files
    assert len(remote_files) == 5
    # The count-only message form — 2 memories; the judgment is NOT
    # counted (judgments are not plan changes).
    assert _git("-C", str(a_checkout), "log", "-1", "--format=%s") == (
        "palace: push 2 memories"
    )

    # -- Member B: the same memory locally, its own pending row; clone
    # the palace (the pull's fast-forward leg), run the pull, then the
    # judge pass.
    b_checkout = _clone_checkout(tmp_path, remote, "b-checkout")
    b_store = _store_with([secret, candidate])
    b_outbox = SQLiteOutbox(tmp_path / "b-outbox.db")
    asyncio.run(b_outbox.record(secret.memory_id, "p1", "upsert"))
    b_judge = _ScriptedJudge(
        {secret.memory_id: [JudgeVerdict(candidate.memory_id, "distinct", 0.4)]}
    )
    transport_b = GitPalaceTransport(palace, b_checkout)

    with caplog.at_level(logging.DEBUG):
        pull_report = asyncio.run(
            run_pull(
                b_store,
                b_outbox,
                transport_b,
                palace,
                palace_name="pal",
                checkout=b_checkout,
                provider=FakeEmbedder(dim=8),
                vector_index=_PullIndex(),
                now=_NOW,
            )
        )
        b_pass = _pass(
            b_judge,
            b_store,
            b_outbox,
            _ScriptedIndex([Hit(candidate.memory_id, 0.99, 1)]),
            b_checkout,
        )
        result_b = asyncio.run(b_pass.judge())

    # The pull treated the judgment as no memory file: the two clean
    # memory files are the whole read set (the judgment is never
    # counted, never imported), and the file is in B's checkout with
    # member A's exact bytes.
    assert pull_report.read == 2
    assert pull_report.imported == 1
    assert (b_checkout / judgment_rel).read_bytes() == (
        a_checkout / judgment_rel
    ).read_bytes()
    record = decode_judgment((b_checkout / judgment_rel).read_bytes())
    # Ids and labels only — never memory content.
    assert sorted(record) == ["candidate_id", "confidence", "memory_id", "verdict"]
    assert secret_content not in (b_checkout / judgment_rel).read_bytes().decode()
    # B's own pending row survives the pull (the memory was held — no
    # memory file arrived for it) and the judge pass REUSES A's record:
    # zero judge calls, the memory counted as reused, nothing written.
    assert result_b.reused == 1
    assert result_b.judged == 0
    assert result_b.records_written == 0
    assert b_judge.calls == []

    # No content in any log line — ids, counts and paths only.
    logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert secret_content not in logs
    assert "AKIAABCDEFGHIJKLMNOP" not in logs


def test_cycle_runs_the_judge_pass_built_with_the_fake(tmp_path: Path) -> None:
    """The success twin of the failure test above (outcome audit gap 1):
    a judge pass built through :func:`build_judge_pass` around a
    :class:`FakeJudge` runs inside a real cycle — the pass's
    ``judge()`` is called between pull and push, the one pending row is
    judged (one ``judge_duplicates`` call) and its judgment record is
    written, with the cycle reporting ``judge_status == "ok"``.

    This is the production shape the CLI wiring builds (minus the
    OpenAI adapter): the pass is constructed by the caller's hook and
    handed to :func:`run_cycle` — the engine reads no settings."""
    checkout = _git_checkout(tmp_path, "checkout")
    m1 = _memory("one")
    m2 = _memory("two")
    store = _store_with([m1, m2])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(m1.memory_id, "p1", "upsert"))
    transport = _QuietTransport()
    fake = FakeJudge()
    pass_ = build_judge_pass(
        judge=fake,
        store=store,
        outbox=outbox,
        vector_index=_ScriptedIndex([Hit(m2.memory_id, 0.99, 1)]),
        palace=PalaceConfig(remote="shared", branch="main", projects=["p1"]),
        checkout=checkout,
    )

    report = asyncio.run(
        run_cycle(
            store,
            outbox,
            transport,
            PalaceFiles(checkout),
            PalaceConfig(remote="shared", branch="main", projects=["p1"]),
            palace_name="pal",
            checkout=checkout,
            provider=FakeEmbedder(dim=8),
            vector_index=_ScriptedIndex([Hit(m2.memory_id, 0.99, 1)]),
            source_paths=False,
            judge=pass_,
            now=_NOW,
        )
    )

    assert report.judge_status == "ok"
    assert report.dry_run is False
    # The one pending upsert row was judged exactly once ...
    assert fake._judge_calls == 1
    # ... and its judgment record landed under the checkout's
    # judgments/ root (staging of judgments for the remote is a
    # separate, parked outcome — this test pins the pass itself).
    assert read_judgment(checkout, m1.memory_id) is not None
    assert (checkout / judgment_path(m1.memory_id)).exists()
    # The cycle still completed the push around the judge.
    assert report.push is not None
    assert report.push.pushed is True


def test_cycle_runs_the_judge_pass_built_with_the_fake(tmp_path: Path) -> None:
    """The success twin of the failure test above (outcome audit gap 1):
    a judge pass built through :func:`build_judge_pass` around a
    :class:`FakeJudge` runs inside a real cycle — the pass's
    ``judge()`` is called between pull and push, the one pending row is
    judged (one ``judge_duplicates`` call) and its judgment record is
    written, with the cycle reporting ``judge_status == "ok"``.

    This is the production shape the CLI wiring builds (minus the
    OpenAI adapter): the pass is constructed by the caller's hook and
    handed to :func:`run_cycle` — the engine reads no settings."""
    checkout = _git_checkout(tmp_path, "checkout")
    m1 = _memory("one")
    m2 = _memory("two")
    store = _store_with([m1, m2])
    outbox = SQLiteOutbox(tmp_path / "outbox.db")
    asyncio.run(outbox.record(m1.memory_id, "p1", "upsert"))
    transport = _QuietTransport()
    fake = FakeJudge()
    pass_ = build_judge_pass(
        judge=fake,
        store=store,
        outbox=outbox,
        vector_index=_ScriptedIndex([Hit(m2.memory_id, 0.99, 1)]),
        palace=PalaceConfig(remote="shared", branch="main", projects=["p1"]),
        checkout=checkout,
    )

    report = asyncio.run(
        run_cycle(
            store,
            outbox,
            transport,
            PalaceFiles(checkout),
            PalaceConfig(remote="shared", branch="main", projects=["p1"]),
            palace_name="pal",
            checkout=checkout,
            provider=FakeEmbedder(dim=8),
            vector_index=_ScriptedIndex([Hit(m2.memory_id, 0.99, 1)]),
            source_paths=False,
            judge=pass_,
            now=_NOW,
        )
    )

    assert report.judge_status == "ok"
    assert report.dry_run is False
    # The one pending upsert row was judged exactly once ...
    assert fake._judge_calls == 1
    # ... and its judgment record landed under the checkout's
    # judgments/ root (staging of judgments for the remote is a
    # separate, parked outcome — this test pins the pass itself).
    assert read_judgment(checkout, m1.memory_id) is not None
    assert (checkout / judgment_path(m1.memory_id)).exists()
    # The cycle still completed the push around the judge.
    assert report.push is not None
    assert report.push.pushed is True
