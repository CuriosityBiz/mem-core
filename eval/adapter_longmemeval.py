"""LongMemEval-S adapter — dataset → mem_core store + QA pairs.

Loads the (git-ignored, download-once) LongMemEval-S ``_cleaned``
JSON, maps every question onto the harness's :class:`QAPair` schema,
and ingests each question's haystack sessions as **one chunk per
session** onto a wired ``mem_core`` :class:`RelationalStore` —
``RelationalStore`` → vector + lexical indexes via the production
:func:`mem_core.wiring.build_store` (backend from config; ``sqlite_vec``
+ ``fts5`` default, ``lancedb`` opt-in — plan 2026-12-19 L4),
``upsert_topic`` first (FTS5 is external-content on ``memories``).

Chunking decision (segment 2.5.1, recorded in ``eval/RESULTS.md``):
the 1.22 adapter chunked per-turn; this adapter chunks per **session**.
One chunk per haystack session (content = concatenated
``role: content`` turns, ``event_from`` = the session's haystack date)
matches the segment's gold-session recall protocol
(``answer_session_ids → gold chunk ids``) and gives the +``as_of``
variant a clean event-``event_from`` story.

Mappings:

- ``question_type`` → ``ability_tag`` via :data:`ABILITY_MAP`
  (vocabulary fix: ``temporal-reasoning`` → ``temporal_reasoning``,
  ``knowledge-update`` → ``knowledge_updates``; the three
  single-session types collapse to ``information_extraction``).
- ``question_id`` ending ``_abs`` overrides the type → ``abstention``
  (abstention lives in the id suffix, not ``question_type``).
- ``question_date`` → per-question ``as_of`` (sidecar, NOT a
  :class:`QAPair` field — the pair schema is frozen outside this
  segment).
- ``answer_session_ids`` → gold chunk ids
  (:func:`chunk_id`, i.e. ``lmes:<session_id>``).

Date normalization: dataset dates read ``YYYY/MM/DD (Ddd) HH:MM``;
:func:`parse_lmes_date` converts to naive ISO ``YYYY-MM-DDTHH:MM``.
Both stored ``event_from`` and the exported ``as_of`` values pass
through the same function — the mem_core temporal gate compares raw
strings lexicographically, so the two sides MUST share one
normalization.

Ingestion writes :class:`~mem_core.types.Memory` records directly
(``memory_id`` = ``idempotency_key`` = ``lmes:<session_id>``) — the
:class:`~mem_core.storer.Storer` is NOT used because it never sets
``event_from``, which would make the +``as_of`` filter a no-op.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from eval._compat import _sync_call
from eval.qa_pairs import QAPair, validate_qa_pair
from mem_core.embedding.openai_provider import EngineRequestError
from mem_core.lexical.fts5_index import FTS5Index
from mem_core.ports import EmbeddingProvider
from mem_core.storage.relational_store import RelationalStore
from mem_core.types import Memory
from mem_core.vector.sqlite_vec_index import SqliteVecIndex
from mem_core.wiring import build_store

if TYPE_CHECKING:
    from mem_core.lexical.lancedb_lexical import LanceLexicalIndex
    from mem_core.vector.lancedb_index import LanceDBIndex

ABILITY_MAP: dict[str, str] = {
    "single-session-user": "information_extraction",
    "single-session-assistant": "information_extraction",
    "single-session-preference": "information_extraction",
    "temporal-reasoning": "temporal_reasoning",
    "knowledge-update": "knowledge_updates",
    "multi-session": "multi_session_reasoning",
}
"""Dataset ``question_type`` → harness ``ability_tag``.

Vocabulary mismatch is deliberate: the dataset uses hyphens and
singular forms, ``ABILITY_TAGS`` underscores and plurals.  Unknown
types raise (fail loud) — the dataset has exactly these six types.
"""

LMES_MODEL_FAMILY: str = "lmes"
"""``answer_model_family`` for every LongMemEval QA pair."""

_DATE_RE = re.compile(r"^(\d{4}/\d{2}/\d{2}) \([A-Za-z]{3}\) (\d{2}:\d{2})$")


def chunk_id(session_id: str) -> str:
    """Deterministic chunk id for a haystack session: ``lmes:<session_id>``."""
    return f"lmes:{session_id}"


def parse_lmes_date(raw: str) -> str:
    """Normalize a dataset date ``YYYY/MM/DD (Ddd) HH:MM`` to naive ISO.

    Returns ``YYYY-MM-DDTHH:MM`` (no timezone).  Both stored
    ``event_from`` values and exported ``as_of`` values MUST come from
    this function — mem_core's temporal gate compares the strings
    lexicographically without parsing.

    Raises:
        ValueError: If *raw* does not match the dataset format.
    """
    match = _DATE_RE.match(raw.strip())
    if match is None:
        raise ValueError(f"unparseable LongMemEval date: {raw!r}")
    parsed = datetime.strptime(f"{match.group(1)} {match.group(2)}", "%Y/%m/%d %H:%M")
    return parsed.strftime("%Y-%m-%dT%H:%M")


@dataclass(frozen=True)
class LmesChunk:
    """One ingested haystack session (one memory in the store).

    Attributes:
        session_id: Dataset session id.
        content: Concatenated ``role: content`` turns (newline-joined).
        event_from: Session date as naive ISO (from :func:`parse_lmes_date`).
    """

    session_id: str
    content: str
    event_from: str


@dataclass(frozen=True)
class ParsedInstance:
    """One parsed LongMemEval question.

    Attributes:
        question_id: Dataset question id (``_abs`` suffix = abstention).
        qa_pair: Validated :class:`QAPair` (gold = answer-session chunk ids).
        as_of: Question date as naive ISO — the +``as_of`` query time.
        chunks: The question's haystack sessions as chunks.
    """

    question_id: str
    qa_pair: QAPair
    as_of: str
    chunks: list[LmesChunk]


def load_instances(path: Path) -> list[dict[str, Any]]:
    """Load the LongMemEval-S JSON file (array of question objects).

    Raises:
        ValueError: If the file is not a JSON array of objects.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or any(not isinstance(item, dict) for item in data):
        raise ValueError("LongMemEval file must contain a JSON array of objects")
    return data


def _session_content(session: list[dict[str, Any]], session_id: str) -> str:
    """Concatenate a session's turns into ``role: content`` lines."""
    if not session:
        raise ValueError(f"haystack session {session_id!r} has no turns")
    lines: list[str] = []
    for turn in session:
        role = turn.get("role", "")
        content = turn.get("content", "")
        if not isinstance(role, str) or not isinstance(content, str):
            raise ValueError(f"haystack session {session_id!r} has a malformed turn")
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def parse_instance(raw: dict[str, Any]) -> ParsedInstance:
    """Parse one dataset question into a :class:`ParsedInstance`.

    Raises:
        ValueError: On missing fields, misaligned haystack arrays,
            gold sessions outside the haystack, or unknown
            ``question_type``.
    """
    required = [
        "question_id",
        "question_type",
        "question",
        "question_date",
        "answer",
        "answer_session_ids",
        "haystack_dates",
        "haystack_session_ids",
        "haystack_sessions",
    ]
    for field in required:
        if field not in raw:
            raise ValueError(f"LongMemEval instance missing field {field!r}")

    question_id: str = raw["question_id"]
    sids: list[str] = raw["haystack_session_ids"]
    dates: list[str] = raw["haystack_dates"]
    sessions: list[list[dict[str, Any]]] = raw["haystack_sessions"]
    answer_sids: list[str] = raw["answer_session_ids"]

    if not (len(sids) == len(dates) == len(sessions)):
        raise ValueError(
            f"question {question_id!r}: haystack ids/dates/sessions misaligned"
        )
    if not answer_sids:
        raise ValueError(f"question {question_id!r}: empty answer_session_ids")
    sid_set = set(sids)
    for sid in answer_sids:
        if sid not in sid_set:
            raise ValueError(
                f"question {question_id!r}: answer session {sid!r} "
                "not in haystack_session_ids"
            )

    if question_id.endswith("_abs"):
        ability_tag = "abstention"
    else:
        question_type: str = raw["question_type"]
        if question_type not in ABILITY_MAP:
            raise ValueError(
                f"question {question_id!r}: unknown question_type "
                f"{question_type!r}; known: {sorted(ABILITY_MAP)}"
            )
        ability_tag = ABILITY_MAP[question_type]

    chunks = [
        LmesChunk(
            session_id=sid,
            content=_session_content(session, sid),
            event_from=parse_lmes_date(date),
        )
        for sid, date, session in zip(sids, dates, sessions)
    ]

    qa_pair = validate_qa_pair(
        {
            "question": raw["question"],
            "gold_answer": str(raw["answer"]),
            "source_chunk_ids": [chunk_id(sid) for sid in answer_sids],
            "ability_tag": ability_tag,
            "answer_model_family": LMES_MODEL_FAMILY,
        }
    )

    return ParsedInstance(
        question_id=question_id,
        qa_pair=qa_pair,
        as_of=parse_lmes_date(raw["question_date"]),
        chunks=chunks,
    )


def open_lmes_store(
    db_path: str | Path,
    *,
    dim: int,
    project: str = "longmemeval",
    topic_id: str = "longmemeval",
) -> tuple[
    RelationalStore,
    SqliteVecIndex | LanceDBIndex,
    FTS5Index | LanceLexicalIndex,
]:
    """Wire a ``mem_core`` store for LongMemEval ingestion.

    Recipe (plan 2026-12-19 L4): the production :func:`~mem_core.wiring.build_store`
    wiring — the same construction every transport uses — driven by the
    merged configuration (``vector_index.backend`` / ``lexical_index.backend``;
    ``DYNACONF_`` env overrides apply, and ``eval.run_eval --backend`` sets
    them).  The shipped defaults (``sqlite_vec`` + ``fts5``) construct
    exactly what this function built directly before the key existed;
    ``lancedb`` builds both retrieval legs over the one Lance table
    (plan §1.1), recovered from the canonical SQLite at construction.

    ``build_store`` creates the store first (migrations create
    ``memories`` — FTS5 is external-content on it), then the indexes;
    ``upsert_topic`` (topic FK) runs after, before any append.

    The caller owns closing the returned store (``store.close()``),
    plus ``vector_index.close()`` and ``lexical_index.close()``.

    Returns:
        (store, vector_index, lexical_index) — triple return for
        proper cleanup (segment 2.6.1).
    """
    store, vector_index, lexical_index = build_store(db_path, dim=dim)
    _sync_call(
        store.upsert_topic,
        topic_id,
        project,
        name=topic_id,
        category=None,
        subcategory=None,
    )
    return store, vector_index, lexical_index


def _embed_with_recovery(
    provider: EmbeddingProvider,
    texts: list[str],
    *,
    is_gguf: bool,
    window_tokens: int | None = None,
) -> list[list[float]]:
    """Embed texts with fail-loud on non-window HTTP 500 errors.

    The GGUF server (pinned, --ubatch-size 8192) must NOT be hit with
    inputs exceeding its context window (8192 tokens). Any caller
    exceeding that budget must truncate *before* calling this function.

    On HTTP 500 that is NOT a window-exceeded error, we abort
    immediately with the server error verbatim (fail-loud, no retry).

    Args:
        provider: Embedding provider.
        texts: Texts to embed.
        is_gguf: Whether the backend is the GGUF llamacpp server.
        window_tokens: Soft token budget; texts exceeding this are
            pre-truncated by the caller (e.g. via tiktoken counting).
    """
    if not is_gguf:
        return _sync_call(provider.embed, texts)

    # Content should already be pre-truncated by the caller.
    # We don't do any more truncation — fail-loud on any 500.
    try:
        return _sync_call(provider.embed, texts)
    except EngineRequestError as exc:
        # Fail-loud: any non-window HTTP 500 aborts the run.
        # Do NOT retry-truncate — that was the r3 failure mode.
        raise RuntimeError(
            f"GGUF server returned HTTP {exc.status_code}: {exc} "
            f"(this is a hard failure — server health may have drifted)"
        ) from exc


def append_records(
    store: RelationalStore,
    vector_index: SqliteVecIndex,
    provider: EmbeddingProvider,
    records: list[dict[str, Any]],
    *,
    id_prefix: str,
    project: str,
    topic_id: str,
    model_id: str,
    batch_size: int = 64,
    window_tokens: int | None = None,
) -> dict[str, str]:
    """Append generic ``{id, content, event_from?}`` records as memories.

    Shared write path for the adapter (LongMemEval sessions) and the
    run_eval +``as_of`` corpus ingestion.  ``memory_id`` =
    ``id_prefix + id`` (deterministic ids drive RRF tie-breaks), and
    each memory is explicitly indexed into *vector_index* —
    ``RelationalStore.append`` does not index on its own (FTS5 is
    external-content and needs no indexing; the vec0 shadow table
    does).

    Args:
        window_tokens: Context window in tokens. Callers must
            pre-truncate content exceeding this budget using tiktoken
            counting before calling. Passed to _embed_with_recovery for
            fail-loud assertion.

    Returns:
        Mapping record id → memory id.
    """
    id_map: dict[str, str] = {}
    now_str = datetime.now(UTC).isoformat()
    for offset in range(0, len(records), batch_size):
        batch = records[offset : offset + batch_size]
        embeddings = _embed_with_recovery(
            provider,
            [str(r["content"]) for r in batch],
            is_gguf=model_id != "fake",
            window_tokens=window_tokens,
        )
        for record, embedding in zip(batch, embeddings):
            record_id = str(record["id"])
            memory_id = f"{id_prefix}{record_id}"
            memory_id = str(
                _sync_call(
                    store.append,
                    _build_memory(
                        memory_id=memory_id,
                        project=project,
                        topic_id=topic_id,
                        content=str(record["content"]),
                        embedding=embedding,
                        event_from=record.get("event_from"),
                        model_id=model_id,
                        now_str=now_str,
                        source_uri=f"{id_prefix.rstrip(':')}://{record_id}",
                    ),
                )
            )
            _sync_call(
                vector_index.index_memory,
                memory_id,
                embedding,
                project=project,
                topic_id=topic_id,
            )
            id_map[record_id] = memory_id
    return id_map


def _build_memory(
    *,
    memory_id: str,
    project: str,
    topic_id: str,
    content: str,
    embedding: list[float],
    event_from: str | None,
    model_id: str,
    now_str: str,
    source_uri: str,
) -> Memory:
    """Construct a :class:`~mem_core.types.Memory` with explicit event_from.

    ``event_from`` (the session date) is what the +``as_of`` temporal
    gate filters on; the Storer path never sets it, so the adapter
    builds memories directly.
    """
    return Memory(
        memory_id=memory_id,
        project=project,
        topic_id=topic_id,
        content=content,
        embedding=embedding,
        idempotency_key=memory_id,
        importance=1.0,
        event_from=event_from,
        event_to=None,
        created_at=now_str,
        source_uri=source_uri,
        span="0-0",
        observed_at=now_str,
        embedding_model_id=model_id,
        category=None,
        subcategory=None,
    )


class LongMemEvalAdapter:
    """Ingests LongMemEval haystack sessions onto a ``mem_core`` store.

    The store must be pre-wired (:func:`open_lmes_store`) — the adapter
    writes through :meth:`~mem_core.storage.relational_store.RelationalStore.append`
    with explicit ``event_from`` (the session date), which the
    +``as_of`` temporal gate filters on.
    """

    def __init__(
        self,
        store: RelationalStore,
        vector_index: SqliteVecIndex,
        lexical_index: FTS5Index,
        provider: EmbeddingProvider,
        *,
        project: str = "longmemeval",
        topic_id: str = "longmemeval",
        model_id: str = "fake",
        batch_size: int = 64,
    ) -> None:
        """Bind adapter to a wired store, its indexes, and an embedder.

        Args:
            store: Wired ``RelationalStore`` (see :func:`open_lmes_store`).
            vector_index: The store's ``SqliteVecIndex`` (append does
                not index on its own).
            lexical_index: The store's ``FTS5Index``.
            provider: Embedding provider (async mem_core ports and
                sync eval providers both work — sync bridged via
                ``eval._compat``).
            project: Project scope for ingested memories.
            topic_id: Topic FK for ingested memories.
            model_id: ``embedding_model_id`` stamped on memories.
            batch_size: Embedding batch size (bounds peak memory on
                the ~24k-session full dataset).
        """
        self._store = store
        self._vector_index = vector_index
        self._lexical_index = lexical_index
        self._provider = provider
        self._project = project
        self._topic_id = topic_id
        self._model_id = model_id
        self._batch_size = batch_size

    def ingest(self, instances: list[dict[str, Any]]) -> list[ParsedInstance]:
        """Parse *instances* and ingest every unique haystack session.

        Sessions are deduplicated globally (haystacks overlap across
        questions); ``RelationalStore.append`` is additionally
        idempotent on the idempotency key, so re-ingestion is a no-op.

        Returns:
            The parsed instances (order preserved), with ``as_of``
            sidecar values available per instance.
        """
        parsed = [parse_instance(inst) for inst in instances]

        unique_chunks: dict[str, LmesChunk] = {}
        for instance in parsed:
            for chunk in instance.chunks:
                unique_chunks.setdefault(chunk.session_id, chunk)

        append_records(
            self._store,
            self._vector_index,
            self._provider,
            [
                {
                    "id": chunk.session_id,
                    "content": chunk.content,
                    "event_from": chunk.event_from,
                }
                for chunk in unique_chunks.values()
            ],
            id_prefix="lmes:",
            project=self._project,
            topic_id=self._topic_id,
            model_id=self._model_id,
            batch_size=self._batch_size,
        )
        return parsed


def write_pair_files(
    parsed: list[ParsedInstance], qa_path: Path, sidecar_path: Path
) -> None:
    """Export QA pairs + the ``as_of`` sidecar for ``eval.run_eval``.

    *qa_path*: JSON array of :class:`QAPair` dicts (passes
    :func:`~eval.qa_pairs.load_qa_pairs` — the five-field schema is
    untouched; ``as_of`` is NOT added to the pairs).

    *sidecar_path*: JSON array of ``as_of`` ISO strings **aligned by
    index** with the QA pairs (``QAPair`` carries no question id, so
    index alignment is the only stable join).
    """
    pairs = [dict(instance.qa_pair) for instance in parsed]
    qa_path.write_text(json.dumps(pairs), encoding="utf-8")
    sidecar_path.write_text(
        json.dumps([instance.as_of for instance in parsed]), encoding="utf-8"
    )


def write_corpus_file(parsed: list[ParsedInstance], corpus_path: Path) -> None:
    """Export the deduplicated haystack sessions as a run_eval corpus.

    Records are ``{id, content, event_from}`` with ``id`` =
    :func:`chunk_id` — identical to the QA pairs' gold chunk ids — and
    ``event_from`` set so the +``as_of`` ingestion path
    (``eval.run_eval`` core variants) filters on real session dates.
    """
    unique: dict[str, dict[str, str]] = {}
    for instance in parsed:
        for chunk in instance.chunks:
            unique.setdefault(
                chunk.session_id,
                {
                    "id": chunk_id(chunk.session_id),
                    "content": chunk.content,
                    "event_from": chunk.event_from,
                },
            )
    corpus_path.write_text(json.dumps(list(unique.values())), encoding="utf-8")
