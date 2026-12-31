"""The bridge's other two arms and its gold-delivery tripwire.

**FILES** is the raw dataset, verbatim: the question's chat directory is copied
as-is (``chat.json`` and ``probing_questions.json``, no headers, no mining, no
derived file) into the run's ``history/`` workspace.  It is "the user kept the
raw export in a folder": the ON arm's memories are a rewrite of exactly these
bytes, so FILES is a **superset** of ON — it carries the gold exchange plus
every message the mining dropped, merged or truncated.  That asymmetry is the
arm's point, and it is also why the ON cell is only answerable when its brief
carries the gold exchange: the brief is 1.2k characters of excerpted memory,
not the history.

**ON** gets a copy of the mined store pruned to the question's own topic
(``chat-<nn>``) — the plan's §3.3 "one fresh index per history", delivered as
one store per chat built from one mining.  No distractor chats are staged: §9
scales the distractor question on the tier stores, and a bridge cell has to be
answerable from its own history before it can be asked to resist another.

**Gold delivery** is recorded per cell (:func:`on_gold_briefed`,
:func:`files_gold_delivered`) because a failed ON cell is only interpretable
next to it: an answer that never saw the gold exchange measured the brief, not
the model.  BEAM's ``source_chat_ids`` are not uniformly typed — some are
message ids inside the chat, some are session indices — so the ON test is the
message-id reading and the report states that caveat beside the rate.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import re
import shutil
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from eval.bridge import mining
from eval.scale import fetch as beam
from eval.usefulness import store_sandbox

#: Workspace directory the launcher stages the FILES arm into.
FILES_DIRNAME: Final = "history"

#: The two files of one chat that the FILES arm copies, on their repository
#: paths (the probing questions live one directory down in the pinned slice).
FILES_FILES: Final = ("chat.json", "probing_questions/probing_questions.json")

#: Schema tag of a FILES arm record.
FILES_SCHEMA: Final = "eval-bridge/files-arm/1"


class ArmsError(RuntimeError):
    """An arm cannot be staged: the store, the topic or the files are wrong."""


@dataclass(frozen=True, slots=True)
class FilesRecord:
    """What the FILES arm staged for one cell, with the parity facts."""

    chat: int
    directory: str
    files: Mapping[str, Mapping[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a JSON mapping (digests, never content)."""
        return {
            "schema": FILES_SCHEMA,
            "chat": self.chat,
            "directory": self.directory,
            "files": {name: dict(record) for name, record in self.files.items()},
            "parity": (
                "FILES carries the raw chat.json and probing_questions.json "
                "verbatim; the ON arm's memories are the mining's rewrite of "
                "those same bytes, so FILES is a superset of ON"
            ),
        }


def _sha256(path: Path) -> str:
    """Return the sha256 of a file, in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def stage_files_arm(
    chat: int,
    *,
    beam_dir: Path,
    staging_dir: Path,
) -> FilesRecord:
    """Copy one chat's raw files verbatim into a staging directory.

    Args:
        chat: BEAM chat number.
        beam_dir: The fetched BEAM root.
        staging_dir: Directory to write (created, must not already hold files).

    Returns:
        The :class:`FilesRecord` with each file's size and digest.

    Raises:
        ArmsError: A source file is missing, or the staging directory is not
            fresh.
    """
    root = Path(beam_dir) / "chats" / beam.BEAM_TIER / str(chat)
    target = Path(staging_dir)
    if target.exists() and any(target.iterdir()):
        raise ArmsError(f"files staging directory is not fresh: {target}")
    target.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, Any]] = {}
    for name in FILES_FILES:
        source = root / name
        if not source.is_file():
            raise ArmsError(
                f"chat {chat}: missing {source} (run python -m eval.scale.fetch)"
            )
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        files[name] = {
            "bytes": destination.stat().st_size,
            "sha256": _sha256(destination),
            "source_sha256": _sha256(source),
        }
    return FilesRecord(chat=chat, directory=str(target), files=files)


def files_gold_delivered(chat: int, *, beam_dir: Path, gold_ids: Sequence[int]) -> bool:
    """Return whether the raw chat file carries any gold id token.

    The FILES arm delivers the whole file, so the test is the file's own
    text: a gold id is delivered when its decimal token appears in
    ``chat.json``.  This is a lower bound (a file can carry the gold evidence
    without the id) and is recorded as such in the report.
    """
    if not gold_ids:
        return False
    path = Path(beam_dir) / "chats" / beam.BEAM_TIER / str(chat) / "chat.json"
    text = path.read_text(encoding="utf-8")
    return any(str(value) in text for value in gold_ids)


def on_gold_briefed(
    briefed_ids: Sequence[str],
    *,
    rows: Sequence[mining.MinedRow],
    gold_ids: Sequence[int],
) -> bool:
    """Return whether a briefed memory carries any gold id as a message id."""
    if not briefed_ids or not gold_ids:
        return False
    gold = set(int(value) for value in gold_ids)
    for row in rows:
        if row.memory_id in briefed_ids and gold.intersection(row.message_ids):
            return True
    return False


def _checkpoint(db_path: Path) -> None:
    """Fold the WAL into the store file (a copy's digest must mean something)."""
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.commit()
    finally:
        conn.close()


def _ids_outside_topic(db_path: Path, keep_topic: str) -> list[str]:
    """Return the ids of every memory whose topic is not ``keep_topic``."""
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=store_sandbox.BUSY_TIMEOUT_S)
    except sqlite3.OperationalError:
        conn = sqlite3.connect(str(db_path), timeout=store_sandbox.BUSY_TIMEOUT_S)
    with contextlib.closing(conn):
        try:
            rows = conn.execute(
                "SELECT memory_id FROM memories WHERE topic_id IS NULL"
                " OR topic_id != ? ORDER BY memory_id",
                (keep_topic,),
            ).fetchall()
        except sqlite3.OperationalError:
            raise ArmsError(f"{db_path}: not a mem-core store") from None
    return [str(row[0]) for row in rows]


def _prune_topics(db_path: Path, keep_topic: str) -> None:
    """Drop the topic rows of the pruned chats (memory rows are already gone)."""
    conn = sqlite3.connect(str(db_path), timeout=store_sandbox.BUSY_TIMEOUT_S)
    with contextlib.closing(conn):
        try:
            conn.execute("DELETE FROM topics WHERE topic_id != ?", (keep_topic,))
        except sqlite3.OperationalError:
            return
        conn.commit()


async def _forget_all(db_path: Path, memory_ids: Sequence[str]) -> None:
    """Delete memories through the store's own API (never a bare DELETE)."""
    if not memory_ids:
        return
    from mem_core.wiring import build_store

    dim = _store_dim(db_path)
    store, vector_index, lexical_index = build_store(db_path, dim)
    try:
        for memory_id in memory_ids:
            await store.forget(memory_id)
    finally:
        for index in (lexical_index, vector_index):
            close = getattr(index, "close", None)
            if close is None:
                continue
            result: Any = close()
            if asyncio.iscoroutine(result):
                await result


def _store_dim(db_path: Path) -> int:
    """Return the vector dimension recorded in the store's ``memories_vec``."""
    conn = sqlite3.connect(str(db_path), timeout=store_sandbox.BUSY_TIMEOUT_S)
    with contextlib.closing(conn):
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE name = 'memories_vec'"
        ).fetchone()
    if not row or not isinstance(row[0], str):
        raise ArmsError(f"{db_path}: store has no memories_vec table")
    match = re.search(r"float\[(\d+)\]", row[0])
    if match is None:
        raise ArmsError(f"{db_path}: cannot read the vector dimension")
    return int(match.group(1))


def chat_store(
    source_store: Path,
    *,
    chat: int,
    dest_dir: Path,
) -> dict[str, Any]:
    """Copy the mined store and prune it to one chat's topic (§3.3).

    Args:
        source_store: The mined store file (``<mine>/mem-core.db``).
        chat: The chat whose memories the run may read.
        dest_dir: Directory the copy is made in (must be fresh or missing).

    Returns:
        A record of the prune: the topic kept, row counts and the copy's path.

    Raises:
        ArmsError: The source is missing, the copy is not fresh, or the store
            does not hold the topic.
    """
    source = Path(source_store)
    if not source.is_file():
        raise ArmsError(f"mined store not found: {source}")
    topic = mining.topic_for(chat)
    target_db = store_sandbox.copy_live(source, dest_dir)
    before = _count(target_db)
    ids = _ids_outside_topic(target_db, topic)
    asyncio.run(_forget_all(target_db, ids))
    _prune_topics(target_db, topic)
    _checkpoint(target_db)
    with contextlib.suppress(FileNotFoundError):
        target_db.with_name(target_db.name + ".outbox.db").unlink()
    after = _count(target_db)
    if after == 0:
        raise ArmsError(f"store has no memories for topic {topic!r}")
    return {
        "chat": chat,
        "topic": topic,
        "store": str(target_db),
        "memories_before": before,
        "removed": len(ids),
        "memories_after": after,
        "sha256": _sha256(target_db),
    }


def _count(db_path: Path) -> int:
    """Return the number of ``memories`` rows in ``db_path``."""
    conn = sqlite3.connect(str(db_path), timeout=store_sandbox.BUSY_TIMEOUT_S)
    with contextlib.closing(conn):
        try:
            row = conn.execute("SELECT COUNT(*) FROM memories").fetchone()
        except sqlite3.OperationalError:
            return 0
    return int(row[0]) if row else 0


def mined_rows(manifest: Mapping[str, Any], chat: int) -> tuple[mining.MinedRow, ...]:
    """Return one chat's mined rows from a loaded mining manifest."""
    for block in manifest.get("chats", []):
        if int(block.get("chat", -1)) != chat:
            continue
        return tuple(
            mining.MinedRow(
                memory_id=str(row["memory_id"]),
                content_sha256=str(row["content_sha256"]),
                topic=str(row["topic"]),
                created_at=str(row["created_at"]),
                span=str(row["span"]),
                message_ids=tuple(int(value) for value in row.get("message_ids", [])),
            )
            for row in block.get("memory_rows", [])
        )
    raise ArmsError(f"chat {chat} is not in the mining manifest")


def load_manifest(path: Path) -> dict[str, Any]:
    """Read a mining manifest file."""
    payload: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    return payload
