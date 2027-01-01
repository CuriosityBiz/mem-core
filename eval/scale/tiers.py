"""Deterministic tier corpora and their dual-engine stores (S2 of the scale stage).

The scale stage (§9 of ``docs/plan/2026-12-30-loci-usefulness-eval.md``) runs
the same fixed question panel against stores of 10k and 100k records.  The real
content is the pinned BEAM 100K slice that :mod:`eval.scale.fetch` downloads:
20 chats, ~5.7k messages, which chunk at the §9 record size (one chunk = one
exchange, ``src/mem_core/chunking.py``) into ~2.9k records.  The rest of every
tier is **seeded nested distractors** — synthetic records that are generated,
never downloaded — so a tier is a fixed size without inventing gold.

What this module guarantees, in the order a reviewer will check it:

1. **The corpus is deterministic.**  The same seed and the same fetched slice
   produce the same records, the same record digests and the same manifest
   digest.  Every distractor is generated from ``(seed, index)`` alone, so a
   record's text never depends on how many records are built before it:
   :func:`distractor_record` is a pure function of its arguments.
2. **The distractor sets are nested.**  Tier *N* uses the first ``N - R``
   distractors of one stream where *R* is the real-record count, so the 10k
   distractor set is a strict prefix of the 100k set (plan §9 "seeded nested
   distractors"; scout item 6).
3. **Gold survives.**  The panel's ``source_chat_ids`` are resolved to the
   message ids of the pinned chats and from there to the ids of the chunks
   that carry them; distractors use a disjoint ``distractor:`` id space and a
   disjoint content space, so no distractor can shadow a gold record.  A gold
   message missing from the chunked corpus fails loudly instead of scoring a
   tier whose gold has drifted.
4. **Both engines store the same vectors from one embedding pass.**  The
   sqlite row is mem-core's canonical engine (sqlite-vec + FTS5,
   :func:`mem_core.wiring.build_store`); the Lance row is the flat
   ``lancedb_ann="none"`` table (exact search, the recall ground truth).  The
   ingest loop embeds each batch once and writes the returned vector to both
   stores, so the parity costs no second embedding (plan §9 engine policy).
5. **The manifest splits determinism from measurement.**  The deterministic
   block (tier size, distractor count, seed, panel, paths, record digest) is
   byte-comparable run to run; the measured block (store bytes and digests,
   row counts, embedding wall-clock) is reported, never claimed as stable.

Panel number, resolved before the build (§9 wins over §5.3 and over the
scout's unsliced count): the scale-stage paragraph and the 10k row of the §9
tier table both say the **fixed 100-question panel**, so :data:`PANEL_SIZE` is
100 questions drawn from BEAM's resolvable scored questions.  The 160 of scout
item 5 (4 abilities x 2 x 20 chats) is the unsliced BEAM total of §3.2, and
§5.3's "100 public questions, 25 per dataset" is the four-dataset bridge
slice — neither is the tier panel.

The live build is an opt-in step, not a test: the tests drive
:func:`build_tier` and :func:`build_tier_stores` on synthetic fixture chunks
with the deterministic fake embedder, so no test touches the network.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import sys
import time
from collections.abc import Coroutine, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

from eval.scale import fetch as beam
from mem_core.chunking import chunk_records
from mem_core.config import VectorIndexConfig, get_settings
from mem_core.embedding.factory import build_embedding_provider
from mem_core.ports import EmbeddingProvider
from mem_core.storage.relational_store import RelationalStore
from mem_core.types import Memory, VerbatimRecord
from mem_core.types import Provenance as CoreProvenance
from mem_core.vector.factory import build_vector_index
from mem_core.wiring import build_store

if TYPE_CHECKING:
    from mem_core.vector.lancedb_index import LanceDBIndex
    from mem_core.vector.sqlite_vec_index import SqliteVecIndex


#: Dataset identity for the real content (mirrors :mod:`eval.scale.fetch`).
BEAM_TIER: Final = "100K"
BEAM_ABILITIES: Final = (
    "temporal_reasoning",
    "knowledge_update",
    "event_ordering",
    "contradiction_resolution",
)

#: Chunking: one chunk per exchange, the §9 record size.
CHUNK_CAP: Final = 8192

#: Panel: the plan's fixed 100-question panel (§9), drawn from BEAM's scored
#: and resolvable questions at a recorded seed.
PANEL_SIZE: Final = 100

#: The tier ladder of the §9 tier table.
TIER_SIZES: Final = (10_000, 100_000)

#: One seed for the whole tier: it drives the distractor stream and the panel
#: draw, and it is recorded in every manifest.
DEFAULT_SEED: Final = 20261231

#: Id spaces: real records and distractors never collide, so a gold id can
#: never be a distractor id.
BEAM_ID_PREFIX: Final = "beam:"
DISTRACTOR_ID_PREFIX: Final = "distractor:"

#: Store scope — one project and one topic for the whole tier.
PROJECT: Final = "beam-scale"
TOPIC_ID: Final = "beam-100k"

#: Embedding: the production preset of plan §9 (1024-d, Lemonade on 13305).
EMBED_PRESET: Final = "lemonade-embed"
EMBED_BATCH: Final = 32

#: Manifest contract.
MANIFEST_SCHEMA: Final = "eval-scale/tier/1"
MANIFEST_NAME: Final = "manifest.json"

_REPO_ROOT: Final = Path(__file__).resolve().parents[2]
#: Tier artifacts live beside the fetched corpus and share its git-ignore.
DEFAULT_TIERS_DIR: Final = _REPO_ROOT / "eval" / "data" / "scale" / "tiers"


class TierBuildError(RuntimeError):
    """The tier cannot be built from the corpus it was given."""


class CorpusFormatError(TierBuildError, ValueError):
    """A BEAM chat or probing-questions file is not the pinned shape."""


# ---------------------------------------------------------------------------
# Corpus loading
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Message:
    """One message of the pinned BEAM slice, in chat order."""

    chat: int
    message_id: int
    role: str
    content: str


@dataclass(frozen=True, slots=True)
class BeamQuestion:
    """One probing question with its gold message ids.

    ``message_ids`` are BEAM's ``source_chat_ids`` flattened in a stable order
    (first event / second event, original / updated, list order): they are
    message ids inside ``chat`` (scout item 5, verified on the pinned slice).
    """

    question_id: str
    chat: int
    ability: str
    ordinal: int
    question: str
    ideal: str
    message_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Corpus:
    """The real content of one tier: messages and the questions that probe it."""

    messages: tuple[Message, ...]
    questions: tuple[BeamQuestion, ...]


def _flatten_gold(raw: object) -> tuple[int, ...]:
    """Flatten a ``source_chat_ids`` value into message ids, order preserved."""
    values: list[object]
    if isinstance(raw, dict):
        values = [value for value in raw.values()]
    elif isinstance(raw, list):
        values = list(raw)
    else:
        raise CorpusFormatError(f"source_chat_ids is not a list or object: {raw!r}")
    flat: list[int] = []
    for value in values:
        if isinstance(value, list):
            flat.extend(
                int(item)
                for item in value
                if isinstance(item, int) and not isinstance(item, bool)
            )
        elif isinstance(value, int) and not isinstance(value, bool):
            flat.append(value)
    return tuple(flat)


def load_corpus(beam_dir: Path = beam.DEFAULT_DATA_DIR) -> Corpus:
    """Read the pinned slice into messages and scored questions.

    Args:
        beam_dir: The fetched BEAM root (``eval/data/scale/beam`` by default).

    Returns:
        The corpus, messages in chat order and questions ordered by
        ``(chat, ability, ordinal)``.

    Raises:
        CorpusFormatError: a file is missing or not the pinned shape.
        TierBuildError: no chat carries any scored question.
    """
    root = Path(beam_dir)
    messages: list[Message] = []
    questions: list[BeamQuestion] = []
    for chat in beam.BEAM_CHAT_IDS:
        chat_id = int(chat)
        chat_file = root / "chats" / BEAM_TIER / chat / "chat.json"
        probe_file = root / "chats" / BEAM_TIER / chat / beam.BEAM_CHAT_FILES[1]
        if not chat_file.is_file() or not probe_file.is_file():
            raise CorpusFormatError(
                f"chat {chat}: missing {chat_file} or {probe_file} "
                "(run python -m eval.scale.fetch first)"
            )
        messages.extend(_read_chat(chat_id, chat_file))
        questions.extend(_read_probes(chat_id, probe_file))
    if not questions:
        raise TierBuildError(f"no scored question under {root}")
    return Corpus(messages=tuple(messages), questions=tuple(questions))


def _read_chat(chat_id: int, chat_file: Path) -> list[Message]:
    """Messages of one chat file, in file order."""
    document = json.loads(chat_file.read_text(encoding="utf-8"))
    if not isinstance(document, list):
        raise CorpusFormatError(f"{chat_file}: top level is not a batch list")
    result: list[Message] = []
    for batch in document:
        if not isinstance(batch, dict):
            raise CorpusFormatError(f"{chat_file}: batch is not an object")
        turns = batch.get("turns")
        if not isinstance(turns, list):
            raise CorpusFormatError(f"{chat_file}: batch has no turns list")
        for turn in turns:
            if not isinstance(turn, list):
                raise CorpusFormatError(f"{chat_file}: turn is not a list")
            for raw in turn:
                if not isinstance(raw, dict):
                    raise CorpusFormatError(f"{chat_file}: message is not an object")
                result.append(
                    Message(
                        chat=chat_id,
                        message_id=_require_int(raw, "id", chat_file),
                        role=str(raw.get("role", "")),
                        content=_require_text(raw, "content", chat_file),
                    )
                )
    if not result:
        raise CorpusFormatError(f"{chat_file}: no message")
    return result


def _read_probes(chat_id: int, probe_file: Path) -> list[BeamQuestion]:
    """The scored questions of one probing-questions file."""
    document = json.loads(probe_file.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise CorpusFormatError(f"{probe_file}: top level is not an ability map")
    questions: list[BeamQuestion] = []
    for ability in BEAM_ABILITIES:
        entries = document.get(ability, [])
        if not isinstance(entries, list):
            raise CorpusFormatError(f"{probe_file}: {ability} is not a list")
        for ordinal, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise CorpusFormatError(f"{probe_file}: question is not an object")
            gold = entry.get("source_chat_ids")
            if gold is None:
                continue
            ideal = entry.get("ideal_answer") or entry.get("answer") or ""
            questions.append(
                BeamQuestion(
                    question_id=f"beam:{chat_id:02d}:{ability}:{ordinal:02d}",
                    chat=chat_id,
                    ability=ability,
                    ordinal=ordinal,
                    question=_require_text(entry, "question", probe_file),
                    ideal=str(ideal),
                    message_ids=_flatten_gold(gold),
                )
            )
    return questions


def _require_int(raw: dict[str, Any], key: str, where: Path) -> int:
    """An integer field, or a :class:`CorpusFormatError` naming the file."""
    value = raw.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise CorpusFormatError(f"{where}: {key} is not an integer: {value!r}")
    return value


def _require_text(raw: dict[str, Any], key: str, where: Path) -> str:
    """A non-empty string field, or a :class:`CorpusFormatError`."""
    value = raw.get(key)
    if not isinstance(value, str) or not value:
        raise CorpusFormatError(f"{where}: {key} is not a non-empty string")
    return value


# ---------------------------------------------------------------------------
# Records: real chunks and the nested distractor stream
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TierRecord:
    """One record of a tier: real BEAM chunk or generated distractor."""

    record_id: str
    content: str
    origin: str
    source: str


@dataclass(frozen=True, slots=True)
class RealChunks:
    """The real records of the corpus and the message-to-record bridge."""

    records: tuple[TierRecord, ...]
    message_index: dict[str, str]


def chunk_corpus(corpus: Corpus, *, cap: int = CHUNK_CAP) -> RealChunks:
    """Chunk every chat into exchange records (``mem_core.chunking``).

    Args:
        corpus: The loaded BEAM slice.
        cap: Token cap per chunk; the §9 record size (one exchange).

    Returns:
        The real records in chat order plus ``"<chat>:<message id>"`` ->
        record id, the bridge the panel resolves gold through.

    Raises:
        TierBuildError: two chunks of one chat claim the same first message,
            which would make record ids ambiguous.
    """
    records: list[TierRecord] = []
    index: dict[str, str] = {}
    claimed: set[str] = set()
    for chat in beam.BEAM_CHAT_IDS:
        chat_id = int(chat)
        messages = [message for message in corpus.messages if message.chat == chat_id]
        if not messages:
            continue
        verbatim = [
            VerbatimRecord(
                id=str(message.message_id),
                content=message.content,
                role=message.role,
                provenance=CoreProvenance(
                    source_uri=f"{beam.BEAM_REPO}@{beam.BEAM_REF}#{BEAM_TIER}/{chat}",
                    span=f"{message.message_id}",
                    observed_at=None,
                ),
            )
            for message in messages
        ]
        for chunk in chunk_records(verbatim, cap=cap):
            first = messages[chunk.spans[0]].message_id
            record_id = f"{BEAM_ID_PREFIX}{chat_id:02d}:{first:04d}"
            if record_id in claimed:
                raise TierBuildError(f"ambiguous record id {record_id}")
            claimed.add(record_id)
            source = f"{BEAM_TIER}/{chat_id}"
            records.append(
                TierRecord(
                    record_id=record_id,
                    content=chunk.content,
                    origin="beam",
                    source=source,
                )
            )
            for span in chunk.spans:
                message_id = messages[span].message_id
                index[f"{chat_id}:{message_id}"] = record_id
    return RealChunks(records=tuple(records), message_index=index)


_TOPICS: Final = (
    "the release checklist",
    "the deploy window",
    "the onboarding doc",
    "the billing migration",
    "the cache warm-up",
    "the audit log",
    "the retry backoff",
    "the schema bump",
    "the feature flag",
    "the quota increase",
    "the rollback plan",
    "the staging refresh",
)
_ACTIVITIES: Final = (
    "reviewing the queue",
    "cleaning up the fixtures",
    "tightening the alerts",
    "rewriting the notes",
    "comparing two builds",
    "walking the dashboard",
)
_CONSEQUENCES: Final = (
    "kept the current order",
    "moved it to next week",
    "split it into two steps",
    "dropped the extra check",
    "asked for a second opinion",
    "wrote it down in the log",
)


def distractor_record(index: int, *, seed: int = DEFAULT_SEED) -> TierRecord:
    """One distractor of the seeded stream — a pure function of ``(seed, index)``.

    The text is generated from a per-index RNG, so record *i* is byte-identical
    whether tier 10k or tier 100k asks for it: the 10k distractor set is a
    strict prefix of the 100k set by construction.

    Args:
        index: 0-based position in the distractor stream.
        seed: The tier seed recorded in the manifest.

    Returns:
        A record in the ``distractor:`` id space with exchange-shaped text.

    Raises:
        TierBuildError: ``index`` is negative.
    """
    if index < 0:
        raise TierBuildError(f"distractor index is negative: {index}")
    rng = random.Random(f"distractor:{seed}:{index}")
    topic = rng.choice(_TOPICS)
    activity = rng.choice(_ACTIVITIES)
    consequence = rng.choice(_CONSEQUENCES)
    day = rng.randint(1, 28)
    month = rng.choice(("January", "March", "May", "July", "September", "November"))
    content = (
        f"User: note {index} — {topic} came up again while I was {activity} "
        f"on {month} {day}, can we look at it before the next check-in?\n\n"
        f"Assistant: noted. We {consequence}; I put {topic} on the list for "
        f"{month} {day} and will flag it if anything changes."
    )
    return TierRecord(
        record_id=f"{DISTRACTOR_ID_PREFIX}{index:07d}",
        content=content,
        origin="distractor",
        source="distractor",
    )


# ---------------------------------------------------------------------------
# The fixed panel
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PanelEntry:
    """One question of the fixed panel, with gold resolved to record ids."""

    question_id: str
    chat: int
    ability: str
    question: str
    ideal: str
    message_ids: tuple[int, ...]
    gold_record_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TierCorpus:
    """One tier: real records, the nested distractor prefix, and the panel."""

    size: int
    seed: int
    real_count: int
    distractor_count: int
    records: tuple[TierRecord, ...]
    panel: tuple[PanelEntry, ...]

    @property
    def records_sha256(self) -> str:
        """SHA-256 over the tier's ``(record id, content digest)`` list."""
        return records_digest(self.records)


def records_digest(records: Iterable[TierRecord]) -> str:
    """SHA-256 of a record list, order-sensitive and content-complete.

    Each line is ``<record id>\\t<sha256 of content>``; ids are unique inside a
    tier, so the digest pins the record set, order and every byte of text
    without carrying ~100 MB of corpus text into the manifest.
    """
    digest = hashlib.sha256()
    for record in records:
        content_digest = hashlib.sha256(record.content.encode("utf-8")).hexdigest()
        digest.update(f"{record.record_id}\t{content_digest}\n".encode())
    return digest.hexdigest()


def select_panel(
    corpus: Corpus,
    *,
    size: int = PANEL_SIZE,
    seed: int = DEFAULT_SEED,
) -> tuple[BeamQuestion, ...]:
    """Draw the fixed panel from the corpus's resolvable questions.

    The draw is a seeded sample of the ordered question list (chat, ability,
    ordinal), returned in that order: the same corpus and seed always give the
    same panel, and a tier size never changes it.

    Args:
        corpus: The loaded BEAM slice.
        size: Panel size; the plan's §9 fixed panel is :data:`PANEL_SIZE`.
        seed: Panel seed, recorded in the manifest.

    Returns:
        The selected questions.

    Raises:
        TierBuildError: the corpus carries fewer questions than ``size``.
    """
    questions = corpus.questions
    if size < 1 or size > len(questions):
        raise TierBuildError(
            f"panel size {size} does not fit {len(questions)} resolvable questions"
        )
    picked = sorted(random.Random(f"panel:{seed}").sample(range(len(questions)), size))
    return tuple(questions[index] for index in picked)


def resolve_panel(
    panel: Sequence[BeamQuestion], message_index: dict[str, str]
) -> tuple[PanelEntry, ...]:
    """Resolve each question's message ids to the records that carry them.

    Distractor records are not consultable here: the bridge only knows the
    chunked real records, so a gold id can only ever resolve to a real record.

    Raises:
        TierBuildError: a gold message id is absent from the chunked corpus
            (a drifted slice would otherwise score a tier on wrong gold).
    """
    entries: list[PanelEntry] = []
    for question in panel:
        resolved: list[str] = []
        for message_id in question.message_ids:
            record_id = message_index.get(f"{question.chat}:{message_id}")
            if record_id is None:
                raise TierBuildError(
                    f"{question.question_id}: gold message {message_id} of chat "
                    f"{question.chat} is not in the chunked corpus"
                )
            if record_id not in resolved:
                resolved.append(record_id)
        entries.append(
            PanelEntry(
                question_id=question.question_id,
                chat=question.chat,
                ability=question.ability,
                question=question.question,
                ideal=question.ideal,
                message_ids=question.message_ids,
                gold_record_ids=tuple(resolved),
            )
        )
    return tuple(entries)


def build_tier(
    corpus: Corpus,
    *,
    size: int,
    seed: int = DEFAULT_SEED,
    panel_size: int = PANEL_SIZE,
    cap: int = CHUNK_CAP,
) -> TierCorpus:
    """Build one tier: the real records plus the nested distractor prefix.

    Args:
        corpus: The loaded BEAM slice.
        size: Target record count (the tier size).
        seed: Tier seed for the distractor stream and the panel draw.
        panel_size: Panel size (default: the plan's fixed 100).
        cap: Chunk token cap.

    Returns:
        The tier, with exactly ``size`` records and the fixed panel.

    Raises:
        TierBuildError: ``size`` is smaller than the real-record count, so the
            corpus could not be represented without dropping gold.
    """
    real = chunk_corpus(corpus, cap=cap)
    real_count = len(real.records)
    if size < real_count:
        raise TierBuildError(f"tier size {size} is below the {real_count} real records")
    distractor_count = size - real_count
    distractors = tuple(
        distractor_record(index, seed=seed) for index in range(distractor_count)
    )
    panel = resolve_panel(
        select_panel(corpus, size=panel_size, seed=seed), real.message_index
    )
    return TierCorpus(
        size=size,
        seed=seed,
        real_count=real_count,
        distractor_count=distractor_count,
        records=real.records + distractors,
        panel=panel,
    )


# ---------------------------------------------------------------------------
# Stores: one embedding pass, two engines
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StoreReport:
    """Measured state of one engine store after the ingest."""

    name: str
    engine: str
    db_path: str
    index_path: str
    memories: int
    vector_rows: int
    bytes: int
    sha256: str


@dataclass(frozen=True, slots=True)
class EmbeddingReport:
    """Measured embedding pass: preset, batches and wall-clock."""

    preset: str
    model_id: str
    dim: int
    batch_size: int
    batches: int
    records: int
    wall_clock_s: float

    @property
    def records_per_second(self) -> float:
        """Records embedded per second of the pass."""
        if self.wall_clock_s <= 0:
            return 0.0
        return self.records / self.wall_clock_s


@dataclass(frozen=True, slots=True)
class TierBuild:
    """A built tier and both engine stores, ready for the manifest."""

    tier: TierCorpus
    embedding: EmbeddingReport
    stores: tuple[StoreReport, ...]
    vector_ids_match: bool
    beam_dir: str
    beam_manifest_sha256: str


def build_tier_stores(
    tier: TierCorpus,
    root: Path,
    *,
    provider: EmbeddingProvider,
    dim: int,
    preset: str = EMBED_PRESET,
    batch_size: int = EMBED_BATCH,
    project: str = PROJECT,
    topic_id: str = TOPIC_ID,
    beam_dir: Path = beam.DEFAULT_DATA_DIR,
) -> TierBuild:
    """Write one tier into a sqlite store and derive the flat Lance table.

    One embedding pass, two engines.  Stage 1 writes every record through
    mem-core's canonical engine (``build_store``: sqlite-vec + FTS5) and
    embeds each batch exactly once.  Stage 2 builds the Lance row over the
    same canonical database with ``store="lance"``, ``lancedb_ann="none"``:
    that is the product's copy-first publish path, which reads the stored
    vectors from vec0 and publishes them into the flat Lance table without a
    second model call (plan §9 engine policy — "the sqlite cell and the Lance
    table are derived from the same vectors").  The two engine rows therefore
    share one canonical database and differ in vector engine and table.

    Args:
        tier: The built tier.
        root: Tier directory; the stores land in it.
        provider: Embedding provider (the lemonade preset on the live path).
        dim: Embedding dimension, pinned by the preset.
        preset: Preset name recorded in the report.
        batch_size: Records per embedding batch (settings default 32).
        project: Project scope of the store rows.
        topic_id: Topic scope of the store rows.
        beam_dir: The fetched slice the tier was built from (its manifest
            digest is recorded so the tier names its corpus bytes).

    Returns:
        The measured build: both store reports and the embedding pass.

    Raises:
        TierBuildError: the two engines disagree on the stored vector ids, or
            the stored vector count is not the tier size.
    """
    directory = Path(root)
    directory.mkdir(parents=True, exist_ok=True)
    sqlite_db = directory / "sqlite.db"
    lance_dir = directory / "lance.lancedb"
    sqlite_store, sqlite_vec_raw, sqlite_lex = build_store(sqlite_db, dim=dim)
    # The shipped default cell is store="sqlite" + backend="sqlite_vec"; the
    # factory's union return is narrowed here so the ingest sees one engine.
    sqlite_vec = cast("SqliteVecIndex", sqlite_vec_raw)
    try:
        stats = _ingest(
            tier,
            provider=provider,
            batch_size=batch_size,
            project=project,
            topic_id=topic_id,
            store=sqlite_store,
            vector_index=sqlite_vec,
        )
        sqlite_memories = sqlite_store.counts()["memories"]
        sqlite_rows = _run(sqlite_vec.indexed())
        sqlite_ids = _run(sqlite_vec.vector_ids())
    finally:
        sqlite_lex.close()
        sqlite_vec.close()
        sqlite_store.close()

    # Stage 2: the Lance flat row, published from the vectors just stored.
    lance_index = cast(
        "LanceDBIndex",
        build_vector_index(
            sqlite_db,
            dim=dim,
            config=VectorIndexConfig(
                store="lance",
                backend="lancedb",
                lancedb_ann="none",
                lancedb_path=str(lance_dir),
            ),
        ),
    )
    try:
        lance_rows = _run(lance_index.indexed())
        lance_ids = _run(lance_index.vector_ids())
    finally:
        lance_index.close()
    lance_memories = RelationalStore(sqlite_db).counts()["memories"]
    if sqlite_ids != lance_ids:
        raise TierBuildError(
            "the two engines stored different vector ids: "
            f"{len(sqlite_ids ^ lance_ids)} disagree"
        )
    if len(sqlite_ids) != tier.size:
        raise TierBuildError(
            f"{len(sqlite_ids)} vectors stored for a tier of {tier.size}"
        )
    return TierBuild(
        tier=tier,
        embedding=EmbeddingReport(
            preset=preset,
            model_id=stats.model_id,
            dim=dim,
            batch_size=batch_size,
            batches=stats.batches,
            records=tier.size,
            wall_clock_s=stats.wall_clock_s,
        ),
        stores=(
            StoreReport(
                name="sqlite",
                engine="sqlite-vec+fts5",
                db_path=_relative(sqlite_db),
                index_path=_relative(sqlite_db),
                memories=sqlite_memories,
                vector_rows=sqlite_rows,
                bytes=_file_bytes(sqlite_db),
                sha256=_file_digest(sqlite_db),
            ),
            StoreReport(
                name="lance",
                engine="lancedb-flat",
                db_path=_relative(sqlite_db),
                index_path=_relative(lance_dir),
                memories=lance_memories,
                vector_rows=lance_rows,
                bytes=_dir_bytes(lance_dir),
                sha256=_dir_digest(lance_dir),
            ),
        ),
        vector_ids_match=True,
        beam_dir=_relative(Path(beam_dir)),
        beam_manifest_sha256=_beam_manifest_digest(beam_dir),
    )


@dataclass(frozen=True, slots=True)
class _IngestStats:
    """What the ingest measured: batches and the embedding wall-clock."""

    batches: int
    wall_clock_s: float
    model_id: str


def _ingest(
    tier: TierCorpus,
    *,
    provider: EmbeddingProvider,
    batch_size: int,
    project: str,
    topic_id: str,
    store: RelationalStore,
    vector_index: SqliteVecIndex,
) -> _IngestStats:
    """Run the single-pass ingest on one event loop (the provider owns a loop)."""
    if batch_size < 1:
        raise TierBuildError(f"batch size must be positive, not {batch_size}")

    async def run() -> _IngestStats:
        await store.upsert_topic(topic_id, project, topic_id)
        model_id = await provider.model_id()
        batches = 0
        started = time.perf_counter()
        for offset in range(0, len(tier.records), batch_size):
            batch = tier.records[offset : offset + batch_size]
            vectors = await provider.embed([record.content for record in batch])
            batches += 1
            if len(vectors) != len(batch):
                raise TierBuildError(
                    f"embedder returned {len(vectors)} vectors for {len(batch)} texts"
                )
            for record, vector in zip(batch, vectors, strict=True):
                memory_id = await store.append(
                    _memory(record, vector, model_id, project, topic_id)
                )
                await vector_index.index_memory(
                    memory_id, vector, project=project, topic_id=topic_id
                )
        elapsed = time.perf_counter() - started
        return _IngestStats(batches=batches, wall_clock_s=elapsed, model_id=model_id)

    return _run(run())


def _memory(
    record: TierRecord,
    vector: list[float],
    model_id: str,
    project: str,
    topic_id: str,
) -> Memory:
    """A canonical :class:`~mem_core.types.Memory` for one tier record."""
    return Memory(
        memory_id=record.record_id,
        project=project,
        topic_id=topic_id,
        content=record.content,
        embedding=vector,
        idempotency_key=record.record_id,
        embedding_model_id=model_id,
        source_uri=f"{record.origin}://{record.source}",
        span="0-0",
        observed_at=None,
    )


def _run[T](coro: Coroutine[Any, Any, T]) -> T:
    """Run one coroutine to completion on a fresh event loop."""
    return asyncio.run(coro)


def _relative(path: Path) -> str:
    """Path relative to the repository root when it sits inside it."""
    try:
        return path.resolve().relative_to(_REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def _file_bytes(path: Path) -> int:
    """Size of a file in bytes (0 when it does not exist)."""
    return path.stat().st_size if path.is_file() else 0


def _file_digest(path: Path) -> str:
    """SHA-256 of a file, or an empty string when it does not exist."""
    if not path.is_file():
        return ""
    return beam.sha256_file(path)


def _beam_manifest_digest(beam_dir: Path) -> str:
    """SHA-256 of a fetched slice's manifest, empty when it has none."""
    return _file_digest(beam.manifest_path(Path(beam_dir)))


def _dir_bytes(path: Path) -> int:
    """Total bytes of a directory tree (0 when it does not exist)."""
    if not path.is_dir():
        return 0
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _dir_digest(path: Path) -> str:
    """SHA-256 over a directory's relative paths and file digests.

    File order is sorted by relative path, so the digest pins the tree without
    depending on directory iteration order.  Lance fragment files carry their
    own engine metadata, so this digest is reported as measured state, never
    as a determinism claim.
    """
    if not path.is_dir():
        return ""
    digest = hashlib.sha256()
    for item in sorted(
        (entry for entry in path.rglob("*") if entry.is_file()),
        key=lambda entry: entry.relative_to(path).as_posix(),
    ):
        relative = item.relative_to(path).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\t")
        digest.update(_file_digest(item).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TierManifest:
    """The tier manifest: a deterministic block and a measured block."""

    tier: TierCorpus
    embedding: EmbeddingReport
    stores: tuple[StoreReport, ...]
    vector_ids_match: bool
    beam_dir: str
    beam_manifest_sha256: str
    chunk_cap: int = CHUNK_CAP

    def deterministic_payload(self) -> dict[str, Any]:
        """Fields that must be byte-identical across two runs of one seed."""
        return {
            "schema": MANIFEST_SCHEMA,
            "dataset": {
                "name": beam.BEAM_DATASET,
                "ref": beam.BEAM_REF,
                "tier": BEAM_TIER,
                "data_dir": self.beam_dir,
                "fetch_manifest_sha256": self.beam_manifest_sha256,
                "citation": beam.BEAM_CITATION,
                "licenses": {
                    "code": beam.BEAM_CODE_LICENSE,
                    "data": beam.BEAM_DATA_LICENSE,
                },
            },
            "tier": {
                "size": self.tier.size,
                "real_records": self.tier.real_count,
                "distractor_records": self.tier.distractor_count,
                "seed": self.tier.seed,
                "chunk_cap": self.chunk_cap,
                "chunk_rule": "one chunk per exchange (mem_core.chunking)",
                "distractor_rule": (
                    "nested prefix of one seeded stream: tier N uses "
                    "distractors [0, N - real_records)"
                ),
                "records_sha256": self.tier.records_sha256,
            },
            "panel": {
                "size": len(self.tier.panel),
                "seed": self.tier.seed,
                "plan": (
                    "plan §9 fixed 100-question panel; drawn from the resolved "
                    "questions of §3.2's four BEAM abilities"
                ),
                "entries": [
                    {
                        "question_id": entry.question_id,
                        "chat": entry.chat,
                        "ability": entry.ability,
                        "question": entry.question,
                        "ideal": entry.ideal,
                        "message_ids": list(entry.message_ids),
                        "gold_record_ids": list(entry.gold_record_ids),
                    }
                    for entry in self.tier.panel
                ],
            },
        }

    def deterministic_sha256(self) -> str:
        """SHA-256 of the canonical JSON of :meth:`deterministic_payload`."""
        canonical = json.dumps(
            self.deterministic_payload(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def payload(self) -> dict[str, Any]:
        """The full manifest document: deterministic block plus measurements."""
        document = self.deterministic_payload()
        document["deterministic_sha256"] = self.deterministic_sha256()
        document["measured"] = {
            "embedding": {
                "preset": self.embedding.preset,
                "model_id": self.embedding.model_id,
                "dim": self.embedding.dim,
                "batch_size": self.embedding.batch_size,
                "batches": self.embedding.batches,
                "records": self.embedding.records,
                "wall_clock_s": round(self.embedding.wall_clock_s, 3),
                "records_per_second": round(self.embedding.records_per_second, 3),
            },
            "stores": [
                {
                    "name": report.name,
                    "engine": report.engine,
                    "db_path": report.db_path,
                    "index_path": report.index_path,
                    "memories": report.memories,
                    "vector_rows": report.vector_rows,
                    "bytes": report.bytes,
                    "sha256": report.sha256,
                }
                for report in self.stores
            ],
            "vector_ids_match": self.vector_ids_match,
        }
        return document

    def to_json(self) -> str:
        """Serialise the manifest as indented JSON with a trailing newline."""
        return json.dumps(self.payload(), indent=2, ensure_ascii=False) + "\n"


def manifest_path(root: Path) -> Path:
    """Where a tier's manifest lives (``<root>/manifest.json``)."""
    return Path(root) / MANIFEST_NAME


def write_manifest(root: Path, manifest: TierManifest) -> Path:
    """Write a tier manifest, returning its path."""
    path = manifest_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(manifest.to_json(), encoding="utf-8")
    return path


def verify_corpus(root: Path, tier: TierCorpus) -> str:
    """Compare a rebuilt corpus with the manifest's deterministic digest.

    Returns:
        The rebuilt deterministic digest.

    Raises:
        TierBuildError: the manifest is missing or its digest differs (the
            corpus of the stored tier is not the corpus this build produces).
    """
    stored = manifest_path(root)
    if not stored.is_file():
        raise TierBuildError(f"no manifest at {stored}")
    document = json.loads(stored.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise TierBuildError(f"{stored}: manifest root is not an object")
    dataset = document.get("dataset")
    beam_dir = dataset.get("data_dir") if isinstance(dataset, dict) else None
    if not isinstance(beam_dir, str) or not beam_dir:
        raise TierBuildError(f"{stored}: manifest records no dataset data_dir")
    recorded = document.get("deterministic_sha256")
    rebuilt_manifest = _corpus_only_manifest(tier, beam_dir=Path(beam_dir))
    rebuilt = rebuilt_manifest.deterministic_sha256()
    if recorded != rebuilt:
        raise TierBuildError(
            f"{stored}: deterministic digest is {recorded!r}, rebuilt {rebuilt!r}"
        )
    return rebuilt


def _corpus_only_manifest(tier: TierCorpus, beam_dir: Path) -> TierManifest:
    """A manifest carrying no measurements (for the corpus digest only)."""
    return TierManifest(
        tier=tier,
        embedding=EmbeddingReport(
            preset="",
            model_id="",
            dim=0,
            batch_size=0,
            batches=0,
            records=tier.size,
            wall_clock_s=0.0,
        ),
        stores=(),
        vector_ids_match=True,
        beam_dir=_relative(Path(beam_dir)),
        beam_manifest_sha256=_beam_manifest_digest(beam_dir),
    )


def build_manifest(build: TierBuild) -> TierManifest:
    """The manifest of a completed build."""
    return TierManifest(
        tier=build.tier,
        embedding=build.embedding,
        stores=build.stores,
        vector_ids_match=build.vector_ids_match,
        beam_dir=build.beam_dir,
        beam_manifest_sha256=build.beam_manifest_sha256,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_provider(preset: str) -> EmbeddingProvider:
    """The embedding provider for *preset* (``lemonade-embed`` on the live path)."""
    settings = get_settings()
    if preset not in settings.presets:
        raise TierBuildError(
            f"unknown embedding preset {preset!r}; have {sorted(settings.presets)}"
        )
    return build_embedding_provider(settings.presets[preset])


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m eval.scale.tiers`` — build one tier and print its manifest."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=int, required=True, help="tier size in records")
    parser.add_argument("--beam-dir", type=Path, default=beam.DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--panel-size", type=int, default=PANEL_SIZE)
    parser.add_argument("--preset", default=EMBED_PRESET)
    parser.add_argument("--batch-size", type=int, default=EMBED_BATCH)
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="rebuild the corpus (no embedding) and compare its digest",
    )
    args = parser.parse_args(argv)
    out_dir: Path = args.out_dir or (DEFAULT_TIERS_DIR / str(args.size))
    try:
        corpus = load_corpus(args.beam_dir)
        tier = build_tier(
            corpus, size=args.size, seed=args.seed, panel_size=args.panel_size
        )
        if args.verify_only:
            digest = verify_corpus(out_dir, tier)
            print(
                json.dumps(
                    {
                        "tier": args.size,
                        "records": len(tier.records),
                        "distractors": tier.distractor_count,
                        "deterministic_sha256": digest,
                    },
                    indent=2,
                )
            )
            return 0
        provider = build_provider(args.preset)
        dim = get_settings().presets[args.preset].dim
        build = build_tier_stores(
            tier,
            out_dir,
            provider=provider,
            dim=dim,
            preset=args.preset,
            batch_size=args.batch_size,
            beam_dir=args.beam_dir,
        )
        path = write_manifest(out_dir, build_manifest(build))
    except TierBuildError as exc:
        print(f"tier build: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"manifest": str(path), **json.loads(path.read_text())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
