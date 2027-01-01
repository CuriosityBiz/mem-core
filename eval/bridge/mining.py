"""The ON arm: mine each BEAM chat into a loci store through mem-core's path.

The bridge's ON arm must be the product's own write path, not a hand-built
database: the memories an agent reads are the memories ``mem_core`` would
save for the same conversation.  So every exchange goes through
:class:`mem_core.storer.Storer` — ``record -> chunk (src/mem_core/chunking.py)
-> topic -> embed -> append`` — with three bridge decisions recorded here and
in every manifest:

* **One memory per exchange.**  ``chunk_records`` groups a user record and its
  assistant replies into one exchange chunk; the miner feeds the store one
  exchange at a time, so the chunk cap cannot pack two exchanges together and
  a long exchange is split at record boundaries exactly as the product does.
  The exchange count is the row count a manifest reports.
* **One store per history (§3.3).**  All 20 chats are mined into ONE store
  with ``project="beam"`` and ``topic="chat-<nn>"`` — the loci brief path
  scopes recall by project and the run gets a store copy pruned to the
  question's own topic (:func:`eval.bridge.arms.chat_store`), so the cell
  reads exactly that chat's history.  The other 19 chats are not distractors
  in this bridge: the scaled tiers of plan §9 own the distractor question and
  a bridge cell must be answerable from its own history first.
* **The timeline is the corpus's.**  Each exchange's ``created_at`` comes from
  BEAM's own ``time_anchor`` (``"March-15-2024"``) carried forward from the
  last message that declares one; a chat with no anchor at all is refused,
  because a memory store whose clock is the import time would make every
  temporal question unsolvable for the wrong reason.

Category tags: the exchange's ``category``/``subcategory`` columns carry a
type derived from the exchange content (``project-state`` for a user's own
plans and state, ``ops-fact`` for facts about systems and processes) when the
content fits, and ``None`` when it does not — the content itself stays
verbatim, as the write path requires.

The manifest is the mining's contract: per chat, the row count, the memory ids
in store order, the digest of each memory's content, and the source file
digests; plus a panel-wide digest over ``(id, content digest, topic,
created_at)`` that a rebuild must reproduce byte for byte on the same slice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Final

from eval._compat import async_run
from eval.bridge import corpus as bridge_corpus
from eval.scale import fetch as beam
from mem_core.chunking import DEFAULT_CHUNK_CAP, chunk_records
from mem_core.config import Settings, get_settings
from mem_core.embedding.factory import build_embedding_provider
from mem_core.ports import EmbeddingProvider
from mem_core.storer import Storer
from mem_core.types import Provenance, VerbatimRecord
from mem_core.wiring import build_store

#: Project slug every bridge memory lives under (§3.3 one store, one project).
SLUG: Final = "beam"

#: Topic id of one chat inside the store; the run copy is pruned to it.
TOPIC_PREFIX: Final = "chat-"

#: Chunking: the §9 record size, one chunk = one exchange.
CHUNK_CAP: Final = DEFAULT_CHUNK_CAP

#: Embedding preset the store is mined with (the ON arm's pin, §8).
EMBED_PRESET: Final = "lemonade-embed"

#: Manifest contract.
MANIFEST_SCHEMA: Final = "eval-bridge/mining/1"
MANIFEST_NAME: Final = "manifest.json"

#: Category tags a mining exchange can carry (the product's creator columns).
CATEGORY_PROJECT_STATE: Final = "project-state"
CATEGORY_OPS_FACT: Final = "ops-fact"

#: Words that mark an exchange as the user's own plan or state.
_STATE_WORDS: Final = (
    "i'm working",
    "i am working",
    "i need",
    "i want",
    "i plan",
    "my plan",
    "i've decided",
    "i have decided",
    "deadline",
    "sprint",
    "schedule",
    "milestone",
)

#: Words that mark an exchange as a fact about a system or a process.
_OPS_WORDS: Final = (
    "api",
    "endpoint",
    "database",
    "deploy",
    "config",
    "server",
    "queue",
    "cache",
    "response time",
    "latency",
    "pipeline",
)

_REPO_ROOT: Final = Path(__file__).resolve().parents[2]
#: Mined stores live beside the fetched corpus (git-ignored).
DEFAULT_MINE_DIR: Final = _REPO_ROOT / "eval" / "data" / "bridge" / "mine"


class MiningError(RuntimeError):
    """A chat cannot be mined: no timeline, no messages, or no store."""


@dataclass(frozen=True, slots=True)
class MinedRow:
    """One mined memory: its id, content digest, topic and creation time."""

    memory_id: str
    content_sha256: str
    topic: str
    created_at: str
    span: str
    message_ids: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return the row as a JSON mapping (ids and digests, never text)."""
        return {
            "memory_id": self.memory_id,
            "content_sha256": self.content_sha256,
            "topic": self.topic,
            "created_at": self.created_at,
            "span": self.span,
            "message_ids": list(self.message_ids),
        }


@dataclass(frozen=True, slots=True)
class MinedChat:
    """What one chat's mining produced."""

    chat: int
    topic: str
    source_sha256: tuple[str, str]
    messages: int
    exchanges: int
    rows: tuple[MinedRow, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return the chat's manifest block."""
        return {
            "chat": self.chat,
            "topic": self.topic,
            "source_sha256": {
                "chat.json": self.source_sha256[0],
                "probing_questions.json": self.source_sha256[1],
            },
            "messages": self.messages,
            "rows": self.exchanges,
            "memory_ids": [row.memory_id for row in self.rows],
            "memory_rows": [row.to_dict() for row in self.rows],
            "created_at_range": (
                [
                    min(row.created_at for row in self.rows),
                    max(row.created_at for row in self.rows),
                ]
                if self.rows
                else []
            ),
        }


@dataclass(frozen=True, slots=True)
class MiningManifest:
    """The whole mining: one block per chat plus the store's digest."""

    chats: tuple[MinedChat, ...]
    preset: str
    dim: int
    chunk_cap: int
    store_sha256: str
    corpus_dir: str

    @property
    def rows(self) -> int:
        """Return the mined memory count over all chats."""
        return sum(chat.exchanges for chat in self.chats)

    @property
    def digest(self) -> str:
        """Return the deterministic digest of the mined content.

        The store file's own hash is not deterministic (page layout and the
        SQLite header's change counter move between builds), so the manifest
        digest is computed over the rows: id, content digest, topic, creation
        time and span, sorted by id.  A rebuild on the same slice reproduces
        it exactly; that is what the determinism gate asserts.
        """
        rows = sorted(
            (row for chat in self.chats for row in chat.rows),
            key=lambda row: row.memory_id,
        )
        payload = json.dumps(
            [row.to_dict() for row in rows],
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Return the manifest as a JSON mapping."""
        return {
            "schema": MANIFEST_SCHEMA,
            "beam_ref": beam.BEAM_REF,
            "beam_tier": beam.BEAM_TIER,
            "corpus_dir": self.corpus_dir,
            "project": SLUG,
            "preset": self.preset,
            "dim": self.dim,
            "chunk_cap": self.chunk_cap,
            "chats": [chat.to_dict() for chat in self.chats],
            "rows": self.rows,
            "digest": self.digest,
            "store_sha256": self.store_sha256,
        }


# ---------------------------------------------------------------------------
# Corpus reading
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AnchoredMessage:
    """One message with the timeline anchor that applies to it."""

    message_id: int
    role: str
    content: str
    anchor: str


def topic_for(chat: int) -> str:
    """Return the topic id of one chat inside the bridge store."""
    return f"{TOPIC_PREFIX}{chat:02d}"


def parse_anchor(value: object) -> str | None:
    """Return BEAM's ``"March-15-2024"`` anchor as an ISO-8601 UTC instant."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        moment = datetime.strptime(value.strip(), "%B-%d-%Y")
    except ValueError:
        return None
    return moment.strftime("%Y-%m-%dT00:00:00Z")


def read_anchored(chat_file: Path) -> list[AnchoredMessage]:
    """Read one chat file into messages carrying their timeline anchor.

    Args:
        chat_file: ``chats/100K/<n>/chat.json`` of the pinned slice.

    Returns:
        The messages in file order.

    Raises:
        MiningError: The file is not the pinned shape, or a message has no
            anchor of its own and none to inherit.
    """
    document = json.loads(chat_file.read_text(encoding="utf-8"))
    if not isinstance(document, list):
        raise MiningError(f"{chat_file}: top level is not a batch list")
    messages: list[AnchoredMessage] = []
    batch_anchor: str | None = None
    current: str | None = None
    for batch in document:
        if not isinstance(batch, dict):
            raise MiningError(f"{chat_file}: batch is not an object")
        declared = parse_anchor(batch.get("time_anchor"))
        if declared is not None:
            batch_anchor = declared
            current = declared
        turns = batch.get("turns")
        if not isinstance(turns, list):
            raise MiningError(f"{chat_file}: batch has no turns list")
        for turn in turns:
            if not isinstance(turn, list):
                raise MiningError(f"{chat_file}: turn is not a list")
            for raw in turn:
                if not isinstance(raw, dict):
                    raise MiningError(f"{chat_file}: message is not an object")
                own = parse_anchor(raw.get("time_anchor"))
                if own is not None:
                    current = own
                anchor = own or current or batch_anchor
                if anchor is None:
                    raise MiningError(
                        f"{chat_file}: message {raw.get('id')!r} has no time_anchor"
                        " (the store's created_at would be import time)"
                    )
                message_id = raw.get("id")
                if not isinstance(message_id, int) or isinstance(message_id, bool):
                    raise MiningError(f"{chat_file}: message id is not an integer")
                role = raw.get("role")
                content = raw.get("content")
                if not isinstance(role, str) or not role:
                    raise MiningError(f"{chat_file}: message {message_id} has no role")
                if not isinstance(content, str) or not content:
                    raise MiningError(
                        f"{chat_file}: message {message_id} has no content"
                    )
                messages.append(
                    AnchoredMessage(
                        message_id=message_id,
                        role=role,
                        content=content,
                        anchor=anchor,
                    )
                )
    if not messages:
        raise MiningError(f"{chat_file}: no message")
    return messages


def to_records(chat: int, messages: Sequence[AnchoredMessage]) -> list[VerbatimRecord]:
    """Return the chat's messages as verbatim records, in order.

    The message id travels in the source uri fragment and in the span, so a
    memory can always be traced back to BEAM's own message, and the anchor
    travels as ``observed_at``.
    """
    records: list[VerbatimRecord] = []
    for message in messages:
        records.append(
            VerbatimRecord(
                id=f"beam:{chat:02d}:{message.message_id}",
                content=message.content,
                provenance=Provenance(
                    source_uri=(
                        f"{beam.BEAM_REPO}@{beam.BEAM_REF}"
                        f"#{beam.BEAM_TIER}/{chat:02d}/message/{message.message_id}"
                    ),
                    span=f"message/{message.message_id}",
                    observed_at=message.anchor,
                ),
                role=message.role,
                category=category_for(message.content),
            )
        )
    return records


def category_for(text: str) -> str | None:
    """Return the creator category tag an exchange's text fits, or ``None``."""
    lowered = text.lower()
    if any(word in lowered for word in _STATE_WORDS):
        return CATEGORY_PROJECT_STATE
    if any(word in lowered for word in _OPS_WORDS):
        return CATEGORY_OPS_FACT
    return None


def exchange_spans(records: Sequence[VerbatimRecord]) -> Iterator[list[int]]:
    """Yield one record span per exchange chunk (``chunk_records`` order)."""
    for chunk in chunk_records(list(records), cap=CHUNK_CAP):
        yield list(chunk.spans)


# ---------------------------------------------------------------------------
# Mining
# ---------------------------------------------------------------------------


async def mine_chat(
    chat: int,
    *,
    chat_file: Path,
    probe_file: Path,
    store: Any,
    provider: EmbeddingProvider,
    vector_index: Any,
) -> MinedChat:
    """Mine one chat into an open store and return its manifest block."""
    messages = read_anchored(chat_file)
    records = to_records(chat, messages)
    topic = topic_for(chat)
    rows: list[MinedRow] = []
    for span in exchange_spans(records):
        subset = [records[index] for index in span]
        created_at = subset[0].provenance.observed_at or ""
        storer = Storer(
            subset,
            store,
            provider,
            project=SLUG,
            vector_index=vector_index,
            topic=topic,
            created_at=created_at,
        )
        ids = await storer.ingest()
        if len(ids) != 1:
            raise MiningError(
                f"chat {chat}: exchange {span[0]}-{span[-1]} produced "
                f"{len(ids)} memories, expected 1"
            )
        content = "\n\n".join(record.content for record in subset)
        rows.append(
            MinedRow(
                memory_id=ids[0],
                content_sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
                topic=topic,
                created_at=created_at,
                span=f"{span[0]}-{span[-1]}",
                message_ids=tuple(
                    int(record.provenance.span.rsplit("/", 1)[-1])
                    for record in subset
                    if record.provenance is not None
                    and record.provenance.span is not None
                ),
            )
        )
    return MinedChat(
        chat=chat,
        topic=topic,
        source_sha256=(
            hashlib.sha256(chat_file.read_bytes()).hexdigest(),
            hashlib.sha256(probe_file.read_bytes()).hexdigest(),
        ),
        messages=len(messages),
        exchanges=len(rows),
        rows=tuple(rows),
    )


def _file_sha256(path: Path) -> str:
    """Return the sha256 of a file, in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint(db_path: Path) -> None:
    """Fold the WAL into the store file so its digest means what it says."""
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.commit()
    finally:
        conn.close()


async def mine_corpus(
    store_dir: Path,
    *,
    beam_dir: Path = beam.DEFAULT_DATA_DIR,
    preset: str = EMBED_PRESET,
    chats: Sequence[int] | None = None,
    settings: Settings | None = None,
    provider: EmbeddingProvider | None = None,
    dim: int | None = None,
) -> MiningManifest:
    """Mine the panel's chats into one fresh store under ``store_dir``.

    Args:
        store_dir: Directory the store is created in (it must be empty or
            missing; a mining is never appended to).
        beam_dir: The fetched BEAM root.
        preset: Embedding preset name from ``settings.yaml``.
        chats: Chat numbers to mine (default: the panel's 20).
        settings: Settings object (default: the process settings).
        provider: An injected embedding provider (the tests' fake); ``None``
            builds the preset's own provider.
        dim: The injected provider's dimension (required with ``provider``).

    Returns:
        The :class:`MiningManifest` of what was written.

    Raises:
        MiningError: The directory is not fresh, the preset is unknown, or a
            chat cannot be mined.
    """
    root = Path(store_dir)
    if root.exists() and any(root.iterdir()):
        raise MiningError(f"mine directory is not fresh: {root}")
    root.mkdir(parents=True, exist_ok=True)
    if provider is not None and dim is None:
        raise MiningError("an injected provider needs its dim")
    if provider is None:
        active = settings or get_settings()
        try:
            embed_settings = active.presets[preset]
        except KeyError as error:
            raise MiningError(f"unknown embedding preset {preset!r}") from error
        provider = build_embedding_provider(embed_settings)
        resolved_dim = embed_settings.dim
    else:
        resolved_dim = int(dim or 0)
    db_path = root / "mem-core.db"
    store, vector_index, lexical_index = build_store(db_path, resolved_dim)
    selected = (
        tuple(chats)
        if chats is not None
        else tuple(int(chat) for chat in beam.BEAM_CHAT_IDS)
    )
    mined: list[MinedChat] = []
    try:
        for chat in selected:
            chat_file = (
                Path(beam_dir) / "chats" / beam.BEAM_TIER / str(chat) / "chat.json"
            )
            probe_file = (
                Path(beam_dir)
                / "chats"
                / beam.BEAM_TIER
                / str(chat)
                / beam.BEAM_CHAT_FILES[1]
            )
            if not chat_file.is_file() or not probe_file.is_file():
                raise MiningError(
                    f"chat {chat}: missing {chat_file} or {probe_file} "
                    "(run python -m eval.scale.fetch first)"
                )
            mined.append(
                await mine_chat(
                    chat,
                    chat_file=chat_file,
                    probe_file=probe_file,
                    store=store,
                    provider=provider,
                    vector_index=vector_index,
                )
            )
    finally:
        for index in (lexical_index, vector_index):
            close = getattr(index, "close", None)
            if close is not None:
                close()
    _checkpoint(db_path)
    manifest = MiningManifest(
        chats=tuple(mined),
        preset=preset,
        dim=resolved_dim,
        chunk_cap=CHUNK_CAP,
        store_sha256=_file_sha256(db_path),
        corpus_dir=str(Path(beam_dir)),
    )
    (root / MANIFEST_NAME).write_text(
        json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False) + "\n"
    )
    return manifest


def mine(
    store_dir: Path,
    *,
    beam_dir: Path = beam.DEFAULT_DATA_DIR,
    preset: str = EMBED_PRESET,
    chats: Sequence[int] | None = None,
) -> MiningManifest:
    """Blocking wrapper around :func:`mine_corpus` (the CLI's entry)."""
    result: MiningManifest = async_run(
        mine_corpus(store_dir, beam_dir=beam_dir, preset=preset, chats=chats)
    )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """Mine the panel's chats into a fresh store (opt-in live step)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_MINE_DIR / "store")
    parser.add_argument("--beam-dir", type=Path, default=beam.DEFAULT_DATA_DIR)
    parser.add_argument("--preset", default=EMBED_PRESET)
    parser.add_argument("--chats", type=int, nargs="*")
    args = parser.parse_args(argv)
    manifest = mine(
        args.out, beam_dir=args.beam_dir, preset=args.preset, chats=args.chats
    )
    print(json.dumps(manifest.to_dict(), indent=2)[:4000])
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())


def corpus_panel(
    beam_dir: Path = beam.DEFAULT_DATA_DIR,
) -> tuple[bridge_corpus.BridgeQuestion, ...]:
    """Return the panel questions this mining is meant to answer."""
    return bridge_corpus.build_panel(beam_dir)


def copy_corpus(source: Path, target: Path) -> None:
    """Copy a fetched slice to another root (the tests' synthetic-slice helper)."""
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target)
