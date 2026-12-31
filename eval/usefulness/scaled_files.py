"""Scaled FILES arm — one corpus at 465, 10k and 100k rows, store and disk (R5).

Design: ``docs/plan/2026-12-31-eval-testing-strategy-review.md`` §2 ("ON/FILES
comparability at scale").  The pilot's FILES arm (``files_arm.py``) rendered
*loci's own selection* — at most four briefed memories — so ON-FILES isolated
presentation, not selection, and the scale tiers above 236 rows had no agent
cell at all.  This module builds the arm §2 asks for:

1. **One corpus family.**  The real content is the public 236-row cut of the
   batch store (the pilot's ``keep_projects`` cut of the ``3ed6caf1…``
   snapshot; private rows never enter, §8 rule 2).  Every tier pads that cut to
   ``S ∈ {465, 10_000, 100_000}`` with **hard negatives**: a copy of a real
   row with the same project, topic and ``created_at`` and exactly one entity
   or value changed.  The S2 template stream
   (:func:`eval.scale.tiers.distractor_record`) is rejected for this purpose —
   its text (``note {i} — {topic} came up again…``) shares no vocabulary with
   the questions, which is why the review measured grep and vector search at
   ceiling; the rejection is recorded in every manifest, and the hard-negative
   generator is the recorded one for all three tiers.
2. **The same rows feed both arms.**  One row list drives the store (ON) and
   the files (FILES): same ids, same header keys
   (``memory_id, project, topic, created_at``), byte-identical bodies.
   :func:`parity` asserts it per tier, against the store *and* against the
   files, and the live build refuses to launch on a mismatch.
3. **A layout that does not turn ``ls`` into a context bomb.**  Flat
   ``history/`` at 465; ``history/<id[:2]>/<id>.txt`` at 10k and 100k — a
   deterministic two-hex shard with no semantic leak.  A file's name is the
   memory id, never a slug or a topic.  The brief's ``excerpt:`` line is not
   rendered above 465, because it is a briefing artifact no file carries.
4. **A canonical order that nests.**  The corpus sequence is the real rows
   (sorted by ``created_at`` then id, so the cut itself is fixed) followed by
   the hard negatives in stream order, and a hard negative is a pure function
   of ``(seed, index)``.  The 10k sequence is therefore a strict prefix of the
   100k sequence, and a rebuilt tier is byte-identical (the manifest carries
   the digest of the whole tree).
5. **The caps, recorded per tier** (§2): 20 completions / 10 min at 465, 30 /
   15 min at 10k, 40 / 20 min at 100k.

The live steps are opt-in: :func:`build_corpus` writes the store and the tree,
:func:`make_scaled_arm` is the suite's ``files_arm`` callable, and the CLI is
``python -m eval.usefulness.scaled_files {build,check}``.  Nothing here calls a
model at import time, and the tests drive every function on a fixture corpus
with the fake embedder, so no test touches the network.

CLI::

    python -m eval.usefulness.scaled_files build \\
        --source-db <pilot store/mem-core.db> --out <batch>/scaled-files/tier-10000 \\
        --tier 10000
    python -m eval.usefulness.scaled_files check --tier 10000 --dir <tier dir>
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import sqlite3
import sys
import time
from collections.abc import Coroutine, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

from eval.usefulness import store_sandbox
from mem_core.config import get_settings
from mem_core.embedding.factory import build_embedding_provider
from mem_core.types import Memory
from mem_core.vector.sqlite_vec_index import SqliteVecIndex
from mem_core.wiring import build_store

#: Schema tag of a tier's ``manifest.json``.
SCHEMA: Final = "eval-usefulness/scaled-files/1"

#: The tier ladder of §2.  ``465`` is the public cut plus 229 hard negatives —
#: the smallest tier that still has a ``history/`` pile, not a flat dir of 236.
TIERS: Final = (465, 10_000, 100_000)

#: Tiers at or above this size shard the history tree two hex characters deep.
SHARD_AT: Final = 10_000

#: Characters of the memory id a shard directory takes.
SHARD_CHARS: Final = 2

#: The real-content cut of the store: the public projects the pilot kept.
PUBLIC_PROJECTS: Final = ("loci", "mem-core")

#: One seed for the ladder: it drives the hard-negative stream only, so a tier
#: is a function of the public cut plus ``(seed, size)``.
DEFAULT_SEED: Final = 20261231

#: Embedding: the preset both arms use (the ON arm's pinned embedder).
EMBED_PRESET: Final = "lemonade-embed"
EMBED_DIM: Final = 1024
EMBED_BATCH: Final = 32

#: The store filename the batch layout expects.
STORE_NAME: Final = "mem-core.db"

#: The history directory name (``pi.HISTORY_NAME``).
HISTORY_NAME: Final = "history"

#: Mode of a rendered history file: readable, never rewritten.
HISTORY_FILE_MODE: Final = 0o444

#: Separator between a file's header and its verbatim body.
HEADER_SEPARATOR: Final = "-" * 72

#: Header keys every rendered file carries (§2).
HEADER_KEYS: Final = ("memory_id", "project", "topic", "created_at")

#: The brief's parity line; rendered at 465 only (the brief artifact §2 drops).
EXCERPT_KEY: Final = "excerpt"


class ScaledFilesError(ValueError):
    """Raised when a tier corpus, its store or its files cannot be built."""


@dataclass(frozen=True, slots=True)
class TierCaps:
    """The §7 step 6 caps of one tier, recorded in the tier manifest."""

    max_completions: int
    timeout_s: float

    def to_dict(self) -> dict[str, int | float]:
        """Return the caps as a JSON-serialisable mapping."""
        return {
            "max_completions": self.max_completions,
            "timeout_s": self.timeout_s,
        }


#: Caps per tier (§2): a grep workflow grows with the tree, so the ladder does.
CAPS: Final[Mapping[int, TierCaps]] = {
    465: TierCaps(max_completions=20, timeout_s=600.0),
    10_000: TierCaps(max_completions=30, timeout_s=900.0),
    100_000: TierCaps(max_completions=40, timeout_s=1200.0),
}

#: Why the S2 distractor stream is not the padding generator of this ladder.
S2_REJECTION: Final = (
    "eval.scale.tiers.distractor_record renders a template "
    "('note {i} - {topic} came up again ...') that shares no vocabulary or "
    "date with the real rows or the questions, so grep and vector search both "
    "stay at ceiling (review §2); the hard-negative generator below is used "
    "for every tier instead"
)

#: The generator recorded for every tier's padding.
PADDING_GENERATOR: Final = "hard-negative"

#: The generator recorded for every tier's real rows.
PUBLIC_GENERATOR: Final = "public-store"

#: A token as the entity changer sees it: a run of letters, digits and the
#: punctuation real memory facts carry (``PR#32``, ``1024-d``, ``sqlite-vec``).
TOKEN_PATTERN: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/#+-]*")

#: Words a fallback swap leaves alone: changing one of these would change the
#: sentence's frame rather than an entity.
STOPWORDS: Final = frozenset(
    {
        "about",
        "after",
        "again",
        "before",
        "because",
        "from",
        "into",
        "only",
        "that",
        "their",
        "then",
        "there",
        "these",
        "they",
        "this",
        "when",
        "where",
        "which",
        "while",
        "with",
        "would",
    }
)

#: Entities an alphabetic token is swapped for, preserving the topic vocabulary.
SYNONYMS: Final[Mapping[str, str]] = {
    "store": "cache",
    "memory": "note",
    "plan": "draft",
    "test": "check",
    "server": "daemon",
    "config": "profile",
    "branch": "tag",
    "report": "summary",
    "index": "catalogue",
    "gate": "checkpoint",
}


@dataclass(frozen=True, slots=True)
class Row:
    """One corpus row: a store row's identity and the body both arms deliver."""

    memory_id: str
    project: str
    topic: str
    created_at: str
    content: str
    origin: str = PUBLIC_GENERATOR

    def header(self) -> dict[str, str]:
        """Return the header fields a rendered file carries for this row."""
        return {
            "memory_id": self.memory_id,
            "project": self.project,
            "topic": self.topic or "uncategorized",
            "created_at": self.created_at,
        }


@dataclass(frozen=True, slots=True)
class TierCorpus:
    """One tier: its size, its seed, and its rows in canonical order."""

    size: int
    seed: int
    rows: tuple[Row, ...]

    @property
    def public_rows(self) -> int:
        """Return how many rows came from the public store."""
        return sum(1 for row in self.rows if row.origin == PUBLIC_GENERATOR)

    @property
    def hard_negatives(self) -> int:
        """Return how many rows the hard-negative generator contributed."""
        return len(self.rows) - self.public_rows

    def sharded(self, shard_at: int = SHARD_AT) -> bool:
        """Return whether this tier's history tree is sharded."""
        return self.size >= shard_at

    def ids(self) -> tuple[str, ...]:
        """Return the corpus ids in canonical order."""
        return tuple(row.memory_id for row in self.rows)


# ---------------------------------------------------------------------------
# Reading the public cut
# ---------------------------------------------------------------------------


def _connect(db_path: str | Path) -> sqlite3.Connection:
    """Open a store read-only with the sandbox's busy timeout."""
    path = Path(db_path).expanduser()
    if not path.is_file():
        raise ScaledFilesError(f"store not found: {path}")
    uri = f"file:{path}?mode=ro"
    connection = sqlite3.connect(uri, uri=True, timeout=store_sandbox.BUSY_TIMEOUT_S)
    connection.row_factory = sqlite3.Row
    return connection


def read_rows(
    db_path: str | Path, *, projects: Sequence[str] = PUBLIC_PROJECTS
) -> tuple[Row, ...]:
    """Read a store's rows for the public projects, in canonical order.

    Args:
        db_path: Store to read (never written).
        projects: Project slugs that may enter the corpus.

    Returns:
        The rows, sorted by ``created_at`` then ``memory_id`` — an order that
        depends on the row content alone, so two stores holding the same rows
        yield the same cut.

    Raises:
        ScaledFilesError: When the store is missing or holds no such row.
    """
    wanted = tuple(projects)
    if not wanted:
        raise ScaledFilesError("the corpus project list is empty")
    placeholders = ", ".join("?" for _ in wanted)
    connection = _connect(db_path)
    try:
        rows = connection.execute(
            f"""\
            SELECT memory_id, project, topic_id, created_at, content
            FROM memories
            WHERE project IN ({placeholders})
            ORDER BY created_at, memory_id
            """,
            wanted,
        ).fetchall()
    finally:
        connection.close()
    if not rows:
        raise ScaledFilesError(
            f"store {db_path} holds no row of projects {list(wanted)}"
        )
    return tuple(
        Row(
            memory_id=str(row["memory_id"]),
            project=str(row["project"]),
            topic=str(row["topic_id"] or ""),
            created_at=str(row["created_at"]),
            content=str(row["content"]),
        )
        for row in rows
    )


# ---------------------------------------------------------------------------
# Hard negatives
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EntityChange:
    """The one entity a hard negative changed, and what it became."""

    before: str
    after: str


def _shift_digits(token: str, rng: random.Random) -> str:
    """Return ``token`` with every digit shifted, so the value changed."""
    shift = rng.randint(1, 9)
    return "".join(
        str((int(char) + shift) % 10) if char.isdigit() else char for char in token
    )


def _shift_letter(token: str, rng: random.Random) -> str:
    """Return ``token`` with one letter replaced by a different letter."""
    positions = [index for index, char in enumerate(token) if char.isalpha()]
    if not positions:
        return f"{token}-{rng.randint(1, 9)}"
    index = rng.choice(positions)
    replacement = rng.choice(
        [char for char in "abcdefghijklmnopqrstuvwxyz" if char != token[index].lower()]
    )
    original = token[index]
    return (
        token[:index]
        + (replacement.upper() if original.isupper() else replacement)
        + token[index + 1 :]
    )


def change_one_entity(content: str, rng: random.Random) -> tuple[str, EntityChange]:
    """Return ``content`` with exactly one entity or value changed.

    The changed span is one token: a token carrying a digit when the row has
    one (``PR #32``, ``1024-d``, ``2026-12-30``), else a synonym of a content
    word (``store`` → ``cache``), else one letter of a long word.  Nothing else
    moves, so the negative keeps the row's topic vocabulary, its dates and its
    sentence frame and differs in one value — the review's "one entity/value
    changed" (§2).

    Args:
        content: The real row's body.
        rng: Per-index generator, so the change is a pure function of
            ``(seed, index)``.

    Returns:
        ``(mutated_content, change)``.

    Raises:
        ScaledFilesError: When the body holds no replaceable token at all.
    """
    spans = [
        (match.start(), match.end(), match.group())
        for match in TOKEN_PATTERN.finditer(content)
    ]
    if not spans:
        raise ScaledFilesError("row body holds no token to change")
    with_digits = [span for span in spans if any(char.isdigit() for char in span[2])]
    content_words = [
        span for span in spans if len(span[2]) >= 4 and span[2].lower() not in STOPWORDS
    ]
    pool = with_digits or content_words or spans
    start, end, token = rng.choice(pool)
    if any(char.isdigit() for char in token):
        replacement = _shift_digits(token, rng)
    elif token.lower() in SYNONYMS:
        replacement = SYNONYMS[token.lower()]
    else:
        replacement = _shift_letter(token, rng)
    if replacement == token:
        replacement = _shift_letter(token, rng)
    mutated = content[:start] + replacement + content[end:]
    return mutated, EntityChange(before=token, after=replacement)


def hard_negative_id(seed: int, index: int) -> str:
    """Return the stable store id of hard negative ``index``.

    The id is a 64-hex digest, the shape of a real memory id, so the shard
    layout spreads negatives over the same 256 buckets as real rows and a
    negative can never collide with one (the digest of a disjoint string).
    """
    return hashlib.sha256(f"hard-negative:{seed}:{index}".encode()).hexdigest()


def hard_negative(base: Row, index: int, *, seed: int = DEFAULT_SEED) -> Row:
    """Return hard negative ``index``: ``base`` with exactly one entity changed.

    Args:
        base: The real row this negative is derived from.
        index: 0-based position in the hard-negative stream.
        seed: The tier seed.

    Returns:
        A row in the store's id shape, with the base row's project, topic and
        ``created_at`` and a single changed entity in the body.

    Raises:
        ScaledFilesError: ``index`` is negative.
    """
    if index < 0:
        raise ScaledFilesError(f"hard-negative index is negative: {index}")
    rng = random.Random(f"hard-negative:{seed}:{index}")
    mutated, _change = change_one_entity(base.content, rng)
    return Row(
        memory_id=hard_negative_id(seed, index),
        project=base.project,
        topic=base.topic,
        created_at=base.created_at,
        content=mutated,
        origin=PADDING_GENERATOR,
    )


# ---------------------------------------------------------------------------
# The tier corpus
# ---------------------------------------------------------------------------


def tier_rows(
    public: Sequence[Row], size: int, *, seed: int = DEFAULT_SEED
) -> tuple[Row, ...]:
    """Return the corpus sequence of one tier.

    The real rows come first, in the order :func:`read_rows` returns them, and
    the hard negatives follow in stream order.  Because a negative is a pure
    function of ``(seed, index)`` and the real cut does not depend on the tier,
    the 10k sequence is a strict prefix of the 100k sequence.

    Args:
        public: The public cut of the store.
        size: The tier size ``S``.
        seed: The tier seed.

    Returns:
        ``size`` rows in canonical order.

    Raises:
        ScaledFilesError: When ``size`` cannot hold the cut, or the public cut
            is empty, or the id space would collide.
    """
    if not public:
        raise ScaledFilesError("the public cut is empty")
    if size < len(public):
        raise ScaledFilesError(
            f"tier size {size} is below the public cut of {len(public)} rows"
        )
    bases = tuple(public)
    seen = {row.memory_id for row in bases}
    negatives: list[Row] = []
    for index in range(size - len(bases)):
        negative = hard_negative(bases[index % len(bases)], index, seed=seed)
        if negative.memory_id in seen:
            raise ScaledFilesError(
                f"hard negative {index} collides with row {negative.memory_id}"
            )
        seen.add(negative.memory_id)
        negatives.append(negative)
    return bases + tuple(negatives)


def corpus_rows(
    db_path: str | Path,
    size: int,
    *,
    seed: int = DEFAULT_SEED,
    projects: Sequence[str] = PUBLIC_PROJECTS,
) -> TierCorpus:
    """Return the tier corpus of a store the batch will run on.

    The rows are read back from the run store, not rebuilt from the live
    store: the store and the files must carry the same rows (§2), and this is
    the store the ON arm queries.

    Args:
        db_path: The batch's run store.
        size: The tier size.
        seed: The tier seed.
        projects: Public project slugs.

    Returns:
        The tier corpus.

    Raises:
        ScaledFilesError: When the store's row count is not the tier size.
    """
    rows = read_rows(db_path, projects=projects)
    if len(rows) > size:
        raise ScaledFilesError(
            f"store {db_path} holds {len(rows)} public rows, above the tier size {size}"
        )
    # The padding stream is a pure function of ``(seed, index)``, so the ids of
    # the first ``size`` negatives name every negative the tier can hold; a row
    # outside that set is a real row of the public cut.
    index_of = {hard_negative_id(seed, index): index for index in range(size)}
    real = tuple(row for row in rows if row.memory_id not in index_of)
    padding = [
        (index_of[row.memory_id], row) for row in rows if row.memory_id in index_of
    ]
    if len(real) + len(padding) != size:
        raise ScaledFilesError(
            f"store {db_path} holds {len(rows)} rows of which {len(padding)} are "
            f"hard negatives; the tier wants {size}"
        )
    negatives = tuple(
        Row(
            memory_id=row.memory_id,
            project=row.project,
            topic=row.topic,
            created_at=row.created_at,
            content=row.content,
            origin=PADDING_GENERATOR,
        )
        for _index, row in sorted(padding, key=lambda item: item[0])
    )
    return TierCorpus(size=size, seed=seed, rows=real + negatives)


# ---------------------------------------------------------------------------
# Rendering, layout and parity
# ---------------------------------------------------------------------------


def render_file(row: Row, *, excerpt: str | None = None) -> str:
    """Return the dated text file of one corpus row.

    The header carries the keys §2 names — ``memory_id``, ``project``,
    ``topic``, ``created_at`` — and the body is the row's verbatim content, so
    the agent reads the whole fact.  ``excerpt`` is the brief's parity line and
    is rendered at 465 only: above that the tier carries no brief, so a file
    that carried an excerpt would be delivering something the store does not.
    """
    header = row.header()
    lines = [f"{key}: {header[key]}" for key in HEADER_KEYS]
    if excerpt is not None:
        lines.append(f"{EXCERPT_KEY}: {excerpt}")
    lines.append(HEADER_SEPARATOR)
    return "\n".join(lines) + f"\n{row.content}\n"


def history_relpath(memory_id: str, size: int, *, shard_at: int = SHARD_AT) -> Path:
    """Return the path of one row's file inside the history tree.

    Args:
        memory_id: The row's id (never a slug or a topic).
        size: The tier size, which decides flat versus sharded.
        shard_at: The size at which the tree starts sharding.

    Returns:
        ``<id>.txt`` below 10k, ``<id[:2]>/<id>.txt`` from 10k up.
    """
    name = f"{memory_id}.txt"
    if size < shard_at:
        return Path(name)
    return Path(memory_id[:SHARD_CHARS]) / name


def read_header(text: str) -> dict[str, str]:
    """Return the header fields of a rendered file, ``excerpt`` included."""
    header: dict[str, str] = {}
    for line in text.splitlines():
        if line == HEADER_SEPARATOR:
            break
        key, separator, value = line.partition(": ")
        if separator and (key in HEADER_KEYS or key == EXCERPT_KEY):
            header[key] = value
    return header


def body_of(text: str) -> str:
    """Return the verbatim body a rendered file carries."""
    _head, _separator, body = text.partition(f"{HEADER_SEPARATOR}\n")
    return body


def _digest(payload: bytes) -> str:
    """Return the sha256 hex digest of ``payload``."""
    return hashlib.sha256(payload).hexdigest()


def write_corpus(
    root: str | Path,
    corpus: TierCorpus,
    *,
    excerpt: str | None = None,
    shard_at: int = SHARD_AT,
) -> dict[str, Any]:
    """Write one tier's history tree and return its manifest.

    Args:
        root: Tier directory; the tree lands in ``root/history``.
        corpus: The tier's rows.
        excerpt: The brief's parity line, rendered at 465 only.
        shard_at: The size at which the tree shards.

    Returns:
        The tier manifest: size, seed, row split, generator, layout, caps and
        the digest of the tree (relpath and bytes, so two builds of one seed
        are byte-comparable).
    """
    target = Path(root) / HISTORY_NAME
    target.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    for row in corpus.rows:
        payload = render_file(row, excerpt=excerpt)
        relative = history_relpath(row.memory_id, corpus.size, shard_at=shard_at)
        path = target / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path.chmod(0o644)
        path.write_text(payload, encoding="utf-8")
        path.chmod(HISTORY_FILE_MODE)
        digest.update(relative.as_posix().encode())
        digest.update(b"\0")
        digest.update(payload.encode("utf-8"))
        digest.update(b"\0")
    return {
        "schema": SCHEMA,
        "tier": corpus.size,
        "seed": corpus.seed,
        "rows": len(corpus.rows),
        "public_rows": corpus.public_rows,
        "hard_negatives": corpus.hard_negatives,
        "generator": {
            "public": PUBLIC_GENERATOR,
            "padding": PADDING_GENERATOR,
            "s2_distractor_stream": S2_REJECTION,
        },
        "layout": {
            "sharded": corpus.sharded(shard_at),
            "shard_at": shard_at,
            "shard_chars": SHARD_CHARS if corpus.sharded(shard_at) else 0,
            "excerpt_line": excerpt is not None,
        },
        "caps": CAPS[corpus.size].to_dict()
        if corpus.size in CAPS
        else TierCaps(0, 0.0).to_dict(),
        "files_digest": digest.hexdigest(),
    }


def parity(
    root: str | Path,
    corpus: TierCorpus,
    *,
    excerpt: str | None = None,
    shard_at: int = SHARD_AT,
) -> dict[str, Any]:
    """Check that the files carry exactly the corpus rows (§2 "same rows").

    Every row must have a file at its layout path, with the four header keys
    equal to the row and a body byte-identical to the row's content; and the
    tree must hold no file the corpus does not name.

    Args:
        root: Tier directory holding ``history``.
        corpus: The tier's rows.
        excerpt: Expected ``excerpt`` header value, ``None`` for no such line.
        shard_at: The size at which the tree shards.

    Returns:
        ``{"ok": bool, "checked": int, "problems": [...]}``.
    """
    target = Path(root) / HISTORY_NAME
    problems: list[str] = []
    wanted: set[Path] = set()
    for row in corpus.rows:
        relative = history_relpath(row.memory_id, corpus.size, shard_at=shard_at)
        wanted.add(relative)
        path = target / relative
        if not path.is_file():
            problems.append(f"missing file {relative.as_posix()}")
            continue
        text = path.read_text(encoding="utf-8")
        header = read_header(text)
        for key, value in row.header().items():
            if header.get(key) != value:
                problems.append(
                    f"{relative.as_posix()}: header {key} is "
                    f"{header.get(key)!r}, the row says {value!r}"
                )
        if excerpt is not None and header.get(EXCERPT_KEY) != excerpt:
            problems.append(
                f"{relative.as_posix()}: excerpt line is "
                f"{header.get(EXCERPT_KEY)!r}, the brief says {excerpt!r}"
            )
        body = body_of(text)
        if body != f"{row.content}\n":
            problems.append(f"{relative.as_posix()}: body differs from the row")
    present = {path.relative_to(target) for path in target.rglob("*.txt")}
    for extra in sorted(present - wanted):
        problems.append(f"unexpected file {extra.as_posix()}")
    return {
        "ok": not problems,
        "checked": len(corpus.rows),
        "problems": problems[:50],
    }


def store_parity(db_path: str | Path, corpus: TierCorpus) -> dict[str, Any]:
    """Check that the store holds exactly the corpus rows and their bodies."""
    problems: list[str] = []
    connection = _connect(db_path)
    try:
        rows = {
            str(row["memory_id"]): str(row["content"])
            for row in connection.execute(
                """SELECT memory_id, content FROM memories"""
            ).fetchall()
        }
    finally:
        connection.close()
    for row in corpus.rows:
        stored = rows.get(row.memory_id)
        if stored is None:
            problems.append(f"store is missing row {row.memory_id}")
        elif stored != row.content:
            problems.append(f"store body of {row.memory_id} differs from the file")
    extra = sorted(set(rows) - set(corpus.ids()))
    for memory_id in extra:
        problems.append(f"store holds a row the corpus does not name: {memory_id}")
    if len(rows) != len(corpus.rows):
        problems.append(
            f"store holds {len(rows)} rows, the tier has {len(corpus.rows)}"
        )
    return {"ok": not problems, "checked": len(corpus.rows), "problems": problems[:50]}


# ---------------------------------------------------------------------------
# The tier store
# ---------------------------------------------------------------------------


def _memory(row: Row, vector: list[float], model_id: str) -> Memory:
    """Return a canonical memory for one corpus row."""
    return Memory(
        memory_id=row.memory_id,
        project=row.project,
        topic_id=row.topic or row.project,
        content=row.content,
        embedding=vector,
        idempotency_key=row.memory_id,
        embedding_model_id=model_id,
        source_uri=f"{row.origin}://{row.memory_id}",
        span="0-0",
        observed_at=row.created_at,
        created_at=row.created_at,
    )


def build_tier_store(
    source_db: str | Path,
    root: str | Path,
    *,
    size: int,
    provider: Any,
    dim: int = EMBED_DIM,
    seed: int = DEFAULT_SEED,
    batch_size: int = EMBED_BATCH,
    projects: Sequence[str] = PUBLIC_PROJECTS,
) -> dict[str, Any]:
    """Stage one tier's store: the public cut plus its hard negatives.

    The real rows are copied from the batch's public cut — their vectors come
    with them, so only the padding is embedded, once each.  The row bodies are
    written from the corpus, so the store and the files carry the same bytes.

    Args:
        source_db: The public cut's store (the pilot's minimal store).
        root: Tier directory; the store lands in ``root/store/mem-core.db``.
        size: The tier size.
        provider: Embedding provider (the pinned preset on the live path).
        dim: Embedding dimension.
        seed: The tier seed.
        batch_size: Records per embedding call.
        projects: Public project slugs.

    Returns:
        The measured build record for the manifest.

    Raises:
        ScaledFilesError: When the cut does not fit the tier, the embedder
            returns the wrong count, or the store's row count is not the tier.
    """
    if batch_size < 1:
        raise ScaledFilesError(f"batch size must be positive, not {batch_size}")
    tier_root = Path(root)
    store_dir = tier_root / "store"
    real = read_rows(source_db, projects=projects)
    corpus = TierCorpus(size=size, seed=seed, rows=tier_rows(real, size, seed=seed))
    negatives = tuple(row for row in corpus.rows if row.origin == PADDING_GENERATOR)
    started = time.perf_counter()
    store_dir.mkdir(parents=True, exist_ok=True)
    staged = store_sandbox.copy_live(source_db, store_dir)
    pruned = _prune_to_public(staged, projects)
    sqlite_store, vector_raw, lexical = build_store(staged, dim=dim)
    vector_index = cast(SqliteVecIndex, vector_raw)
    try:
        existing = sqlite_store.counts()["memories"]
        if existing != len(real):
            raise ScaledFilesError(
                f"source store holds {existing} rows, the public cut has {len(real)}"
            )

        async def run() -> str:
            # A row's topic_id is a foreign key, so every topic the corpus names
            # must exist in the copied store — including the ones the live cut
            # carries under a project they do not belong to.
            topics = sorted(
                {(row.topic or row.project, row.project) for row in corpus.rows}
            )
            for topic_id, project in topics:
                await sqlite_store.upsert_topic(topic_id, project, topic_id)
            model_id = str(await provider.model_id())
            for offset in range(0, len(negatives), batch_size):
                batch = negatives[offset : offset + batch_size]
                vectors = await provider.embed([row.content for row in batch])
                if len(vectors) != len(batch):
                    raise ScaledFilesError(
                        f"embedder returned {len(vectors)} vectors for "
                        f"{len(batch)} texts"
                    )
                for row, vector in zip(batch, vectors, strict=True):
                    memory_id = await sqlite_store.append(
                        _memory(row, vector, model_id)
                    )
                    await vector_index.index_memory(
                        memory_id,
                        vector,
                        project=row.project,
                        topic_id=row.topic or row.project,
                    )
            return model_id

        model_id = _run(run())
        indexed = len(_run(vector_index.vector_ids()))
        rows = sqlite_store.counts()["memories"]
    finally:
        lexical.close()
        vector_index.close()
        sqlite_store.close()
    if rows != size:
        raise ScaledFilesError(f"tier {size} store holds {rows} rows")
    if indexed != size:
        raise ScaledFilesError(f"tier {size} store holds {indexed} vectors")
    return {
        "db": str(staged),
        "pruned": pruned,
        "rows": rows,
        "vectors": indexed,
        "public_rows": len(real),
        "embedded": len(negatives),
        "embedding_model_id": model_id,
        "dim": dim,
        "wall_clock_s": round(time.perf_counter() - started, 3),
    }


def _prune_to_public(db_path: Path, projects: Sequence[str]) -> dict[str, Any]:
    """Reduce a store copy to the public projects (§8 rule 2).

    The corpus may only carry rows a reader is allowed to see, so the private
    projects are removed through ``mem_core``'s own forget path before any row
    is counted, embedded or rendered.
    """
    from eval.usefulness.run import prune_store

    return prune_store(db_path, keep_projects=projects)


def build_corpus(
    source_db: str | Path,
    root: str | Path,
    *,
    size: int,
    provider: Any,
    dim: int = EMBED_DIM,
    seed: int = DEFAULT_SEED,
    batch_size: int = EMBED_BATCH,
    projects: Sequence[str] = PUBLIC_PROJECTS,
    write_manifest: bool = True,
) -> dict[str, Any]:
    """Build one tier: the store, the history tree, and the manifest.

    Args:
        source_db: The public cut's store.
        root: Tier directory.
        size: The tier size.
        provider: Embedding provider.
        dim: Embedding dimension.
        seed: The tier seed.
        batch_size: Records per embedding call.
        projects: Public project slugs.
        write_manifest: Write ``root/manifest.json`` (tests pass ``False``).

    Returns:
        The tier manifest, with the store record and the parity result.

    Raises:
        ScaledFilesError: When the files and the store disagree about a row.
    """
    store = build_tier_store(
        source_db,
        root,
        size=size,
        provider=provider,
        dim=dim,
        seed=seed,
        batch_size=batch_size,
        projects=projects,
    )
    corpus = corpus_rows(store["db"], size, seed=seed, projects=projects)
    manifest = write_corpus(root, corpus)
    files = parity(root, corpus)
    stored = store_parity(store["db"], corpus)
    manifest["store"] = store
    manifest["parity"] = {"files": files, "store": stored}
    if not files["ok"] or not stored["ok"]:
        problems = files["problems"][:3] + stored["problems"][:3]
        raise ScaledFilesError(f"tier {size} parity failed: {problems}")
    if size in CAPS:
        manifest["caps"] = CAPS[size].to_dict()
    if write_manifest:
        _write_json(Path(root) / "manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------------------
# The suite hook
# ---------------------------------------------------------------------------


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write ``payload`` as sorted, indented JSON, creating parents."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def make_scaled_arm(
    size: int, *, seed: int = DEFAULT_SEED, shard_at: int = SHARD_AT
) -> Any:
    """Return the suite's ``files_arm`` callable for one tier.

    ``run.py`` calls it as ``arm(task, prompt, files_dir, store_db)``.  The
    corpus is built once per batch from the batch's own run store and reused by
    every task of the tier: at 100k, rebuilding the tree per cell would cost
    more than the cell.  Nothing task-derived enters the tree — the tier is the
    same pile for every task, which is what makes ON-FILES a measurement of
    selection rather than of the prompt.

    Args:
        size: The tier size.
        seed: The tier seed.
        shard_at: The size at which the tree shards.

    Returns:
        The generator ``run.run_suite`` calls for every ``files`` cell.

    Raises:
        ScaledFilesError: ``size`` is not a tier of the ladder.
    """
    if size not in TIERS:
        raise ScaledFilesError(f"{size} is not a tier of the ladder {list(TIERS)}")

    def arm(
        task: Any, prompt: str, files_dir: Path, store_db: Path
    ) -> tuple[Mapping[str, Any], Path]:
        tier_root = (
            Path(store_db).expanduser().parent.parent
            / "scaled-files"
            / (f"tier-{size}")
        )
        corpus = corpus_rows(store_db, size, seed=seed)
        manifest = write_corpus(tier_root, corpus, shard_at=shard_at)
        checked = parity(tier_root, corpus, shard_at=shard_at)
        if not checked["ok"]:
            raise ScaledFilesError(
                f"tier {size} files do not carry the store's rows: "
                f"{checked['problems'][:3]}"
            )
        record = dict(manifest)
        record["store_parity"] = store_parity(store_db, corpus)
        record["prompt_sha256"] = _digest(prompt.encode())
        record["task_id"] = getattr(task, "task_id", None)
        record["caps"] = CAPS[size].to_dict()
        return record, tier_root / HISTORY_NAME

    return arm


# ---------------------------------------------------------------------------
# The tier report and the crossover view
# ---------------------------------------------------------------------------


def report_tier(
    *,
    summary: str | Path,
    grades: str | Path,
    tasks: str | Path | None,
    tier: int,
    samples: int = 10_000,
) -> dict[str, Any]:
    """Return one tier's paired ON-FILES report (§2, §7 step 9).

    The numbers are the report module's, not a second implementation: the
    paired bootstrap of every metric (accuracy, turns, tool calls, grep calls,
    in_billed, out, wall-clock), the McNemar counts of the graded pairs, the
    per-arm cost row and the paired coverage column.

    Args:
        summary: The tier suite's summary JSON.
        grades: The tier's blind grades JSON.
        tasks: The audited corpus (for the gold-id check), ``None`` to skip it.
        tier: The tier size, recorded in the payload.
        samples: Bootstrap resample count.

    Returns:
        The tier's paired table, its McNemar, its costs and its coverage.
    """
    from eval.usefulness import report as report_module

    batch = report_module.load_batch(summary, grades, tasks_path=tasks, samples=samples)
    cells = batch.cells
    stats = report_module.paired_stats(
        cells,
        comparator=report_module.COMPARATOR_FILES,
        arm=report_module.COMPARATOR_ON,
        samples=samples,
    )
    mcnemar = report_module.mcnemar_for(
        cells,
        comparator=report_module.COMPARATOR_FILES,
        arm=report_module.COMPARATOR_ON,
    )
    costs = report_module.arm_costs(cells, batch.model)
    return {
        "schema": SCHEMA + "/report",
        "tier": tier,
        "size": tier,
        "model": batch.model,
        "pairs": batch.pairs,
        "unpaired": batch.unpaired,
        "capped": batch.capped,
        "timeouts": batch.timeouts,
        "violation_codes": dict(batch.violation_codes),
        "isolation_labels": dict(batch.isolation_labels),
        "paired": [stat.to_dict() for stat in stats],
        "mcnemar": mcnemar.to_dict(),
        "costs": [row.to_dict() for row in costs],
        "caps": CAPS[tier].to_dict() if tier in CAPS else TierCaps(0, 0.0).to_dict(),
    }


def _paired_by_metric(payload: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """Return one tier's paired stats keyed by metric."""
    rows = payload.get("paired")
    if not isinstance(rows, list):
        return {}
    keyed: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if isinstance(row, dict) and isinstance(row.get("metric"), str):
            keyed[str(row["metric"])] = row
    return keyed


def _arm_cost_per_cell(payload: Mapping[str, Any], arm: str) -> float | None:
    """Return one arm's cost divided by its scored cells, ``None`` if unpriced."""
    rows = payload.get("costs")
    if not isinstance(rows, list):
        return None
    for row in rows:
        if not isinstance(row, dict) or row.get("arm") != arm:
            continue
        cost = row.get("cost_usd")
        cells = row.get("cells")
        if isinstance(cost, int | float) and isinstance(cells, int) and cells:
            return float(cost) / cells
    return None


#: The report module's column names for the two arms of a paired row.
_ARM_MEAN_KEY: Final[Mapping[str, str]] = {"files": "off_mean", "on": "on_mean"}


def _mean_of(payload: Mapping[str, Any], metric: str, arm: str) -> float | None:
    """Return one arm's mean of a metric from the paired row."""
    row = _paired_by_metric(payload).get(metric)
    if row is None:
        return None
    key = _ARM_MEAN_KEY.get(arm)
    if key is None:
        return None
    value = row.get(key)
    return float(value) if isinstance(value, int | float) else None


#: The metrics of the crossover view, in the order §2 names them.
CROSSOVER_METRICS: Final = (
    ("score", "accuracy", 3),
    ("turns", "turns", 2),
    ("in_billed", "in_billed", 0),
    ("cost", "cost per cell $", 4),
    ("grep_calls", "grep calls", 2),
)


def _fmt(value: float | None, digits: int) -> str:
    """Return ``value`` rounded for a table, or an em dash when unmeasured."""
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def render_paired_table(payload: Mapping[str, Any]) -> str:
    """Return one tier's paired ON-FILES table as markdown."""
    tier = payload.get("tier")
    mcnemar = payload.get("mcnemar")
    caps = payload.get("caps")
    lines = [
        f"### tier {tier} — ON - FILES, paired per task",
        "",
        "| metric | FILES mean | ON mean | ON - FILES | 95% CI | paired coverage |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for metric, label, digits in (
        ("score", "accuracy", 3),
        ("turns", "T turns", 2),
        ("grep_calls", "grep calls", 2),
        ("in_billed", "in_billed", 0),
        ("wall_clock_s", "wall-clock s", 1),
    ):
        row = _paired_by_metric(payload).get(metric)
        if row is None:
            lines.append(f"| {label} | — | — | — | — | — |")
            continue
        interval = row.get("mean_ci")
        low = interval.get("low") if isinstance(interval, dict) else None
        high = interval.get("high") if isinstance(interval, dict) else None
        coverage = row.get("paired_coverage")
        coverage_text = (
            str(coverage.get("ratio")) if isinstance(coverage, dict) else "—"
        )
        lines.append(
            f"| {label} | {_fmt(_as_float(row.get('off_mean')), digits)} "
            f"| {_fmt(_as_float(row.get('on_mean')), digits)} "
            f"| {_fmt(_as_float(row.get('mean')), digits)} "
            f"| [{_fmt(_as_float(low), digits)}, {_fmt(_as_float(high), digits)}] "
            f"| {coverage_text} |"
        )
    detail: list[str] = []
    if isinstance(mcnemar, dict):
        detail.append(
            f"McNemar b={mcnemar.get('b_off_fail_on_pass')} "
            f"c={mcnemar.get('c_off_pass_on_fail')} "
            f"p={mcnemar.get('exact_p_two_sided')} "
            f"({mcnemar.get('discordant')} discordant)"
        )
    if isinstance(caps, dict):
        detail.append(
            f"caps {caps.get('max_completions')} completions / "
            f"{caps.get('timeout_s')} s"
        )
    detail.append(
        f"capped {payload.get('capped')}, timeouts {payload.get('timeouts')} "
        f"(the ON-OFF pair count is not this table's unit: the paired coverage "
        "column is)"
    )
    violations = payload.get("violation_codes")
    if isinstance(violations, dict) and violations:
        detail.append(f"violations {violations}")
    lines.extend(["", " · ".join(detail), ""])
    return "\n".join(lines)


def _as_float(value: object) -> float | None:
    """Return ``value`` as a float, ``None`` when it is not a number."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float):
        return float(value)
    return None


def render_crossover(payloads: Sequence[Mapping[str, Any]]) -> str:
    """Return the crossover view: each metric against ``S`` for both arms.

    Three rows per metric — one per tier — so the question §2 asks (does grep
    cost overtake ON as the pile grows, and does accuracy cross with hard
    negatives) is answerable by reading down a column.
    """
    ordered = sorted(payloads, key=lambda payload: int(payload.get("tier", 0)))
    lines = [
        "## Crossover vs S",
        "",
        "| metric | S | FILES | ON | ON - FILES |",
        "| --- | --- | --- | --- | --- |",
    ]
    for metric, label, digits in CROSSOVER_METRICS:
        for index, payload in enumerate(ordered):
            tier = int(payload.get("tier", 0))
            if metric == "cost":
                files = _arm_cost_per_cell(payload, "files")
                on = _arm_cost_per_cell(payload, "on")
            else:
                files = _mean_of(payload, metric, "files")
                on = _mean_of(payload, metric, "on")
            delta = None if files is None or on is None else on - files
            lines.append(
                f"| {label if index == 0 else ''} | {tier} "
                f"| {_fmt(files, digits)} | {_fmt(on, digits)} "
                f"| {_fmt(delta, digits)} |"
            )
    lines.append("")
    return "\n".join(lines)


def write_report(payload: Mapping[str, Any], out: str | Path) -> dict[str, Path]:
    """Write one tier's paired table beside the ladder's crossover view."""
    root = Path(out) / f"tier-{payload.get('tier')}"
    root.mkdir(parents=True, exist_ok=True)
    paired_json = root / "paired.json"
    _write_json(paired_json, payload)
    paired_md = root / "paired.md"
    paired_md.write_text(render_paired_table(payload) + "\n", encoding="utf-8")
    return {"paired_json": paired_json, "paired": paired_md}


def write_crossover(out: str | Path) -> Path:
    """Write ``crossover.md`` from the tier payloads already on disk."""
    root = Path(out)
    payloads: list[dict[str, Any]] = []
    for tier in TIERS:
        path = root / f"tier-{tier}" / "paired.json"
        if path.is_file():
            payloads.append(json.loads(path.read_text(encoding="utf-8")))
    if not payloads:
        raise ScaledFilesError(
            f"no tier report under {root}; run the tier reports first"
        )
    path = root / "crossover.md"
    path.write_text(render_crossover(payloads), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _pinned_provider(preset: str = EMBED_PRESET) -> tuple[Any, int]:
    """Return the pinned embedding provider and its dimension."""
    os.environ.setdefault("DYNACONF_ACTIVE_PRESET", preset)
    settings = get_settings()
    try:
        chosen = settings.get_preset(preset)
    except KeyError as exc:  # pragma: no cover - a settings table without the pin
        raise ScaledFilesError(f"no embedding preset {preset!r}") from exc
    provider = build_embedding_provider(chosen)
    return provider, int(chosen.dim)


def _run[T](coro: Coroutine[Any, Any, T]) -> T:
    """Run one coroutine to completion on a fresh event loop."""
    return asyncio.run(coro)


def _build_parser() -> argparse.ArgumentParser:
    """Build the parser of the two tier commands."""
    parser = argparse.ArgumentParser(
        prog="python -m eval.usefulness.scaled_files",
        description="Build or check one scaled FILES tier (R5).",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="build a tier's store and files")
    build.add_argument("--source-db", type=Path, required=True)
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--tier", type=int, choices=list(TIERS), required=True)
    build.add_argument("--seed", type=int, default=DEFAULT_SEED)
    build.add_argument("--preset", default=EMBED_PRESET)
    build.add_argument("--batch-size", type=int, default=EMBED_BATCH)
    check = commands.add_parser("check", help="check a built tier's parity")
    check.add_argument("--dir", type=Path, required=True)
    check.add_argument("--tier", type=int, choices=list(TIERS), required=True)
    check.add_argument("--seed", type=int, default=DEFAULT_SEED)
    check.add_argument("--json", action="store_true")
    build.add_argument("--json", action="store_true")
    tier_report = commands.add_parser("report", help="write one tier's paired table")
    tier_report.add_argument("--tier", type=int, choices=list(TIERS), required=True)
    tier_report.add_argument("--summary", type=Path, required=True)
    tier_report.add_argument("--grades", type=Path, required=True)
    tier_report.add_argument("--tasks-file", type=Path)
    tier_report.add_argument("--out", type=Path, required=True)
    cross = commands.add_parser("crossover", help="write the metric-vs-S view")
    cross.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Build or check one tier.

    Returns:
        0 on success, 3 when the parity check fails, 2 on a usage error.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "build":
        provider, dim = _pinned_provider(args.preset)
        try:
            manifest = build_corpus(
                args.source_db,
                args.out,
                size=args.tier,
                provider=provider,
                dim=dim,
                seed=args.seed,
                batch_size=args.batch_size,
            )
        except ScaledFilesError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(manifest, indent=2, sort_keys=True))
        else:
            print(
                f"tier {manifest['tier']}: {manifest['rows']} rows "
                f"({manifest['public_rows']} public + {manifest['hard_negatives']} "
                f"hard negatives), layout "
                f"{'sharded' if manifest['layout']['sharded'] else 'flat'}, "
                f"caps {manifest['caps']}, store rows "
                f"{manifest['store']['rows']}, "
                f"digest {manifest['files_digest'][:16]}"
            )
            print(f"manifest {Path(args.out) / 'manifest.json'}")
        return 0
    if args.command == "crossover":
        try:
            path = write_crossover(args.out)
        except ScaledFilesError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(path.read_text(encoding="utf-8"))
        return 0
    if args.command == "report":
        try:
            payload = report_tier(
                summary=args.summary,
                grades=args.grades,
                tasks=args.tasks_file,
                tier=args.tier,
            )
        except (ScaledFilesError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        artifacts = write_report(payload, args.out)
        print(render_paired_table(payload))
        print(f"report {artifacts['paired']}")
        return 0
    store_db = Path(args.dir) / "store" / STORE_NAME
    try:
        corpus = corpus_rows(store_db, args.tier, seed=args.seed)
        files = parity(Path(args.dir), corpus)
        stored = store_parity(store_db, corpus)
    except ScaledFilesError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    payload = {"tier": args.tier, "files": files, "store": stored}
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(
            f"tier {args.tier}: {files['checked']} rows, files "
            f"{'ok' if files['ok'] else 'MISMATCH'}, store "
            f"{'ok' if stored['ok'] else 'MISMATCH'}"
        )
        for problem in files["problems"][:5] + stored["problems"][:5]:
            print(f"  {problem}")
    return 0 if files["ok"] and stored["ok"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
