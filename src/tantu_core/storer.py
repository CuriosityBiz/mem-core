"""Storer — the write-path orchestration layer.

Accepts verbatim records, chunks them, assigns provenance-derived
topics, batches embedding calls, and appends each chunk as a
memory record with a content-derived idempotency key.

Design source: design.md §9 (write path rules) — verbatim content
is never modified; replay is a no-op returning existing ids; topic
assignment is derivation from provenance, not judgment; batching
mandatory; all tunables via config.

Port contracts
--------------
* ``SessionSource.records()`` → ``list[VerbatimRecord]`` (1.10)
* ``chunk_records(records)`` → ``list[Chunk]`` with ``spans``  (1.11)
* ``assign_topic(source_uri, source_topics, default_topic)`` → ``str`` (1.12)
* ``EmbeddingProvider.embed(texts)`` → ``list[list[float]]`` —
  one call with ALL chunk texts; internal fixed-size batching
  enforced by the provider (not by Storer) (1.9)
* ``MemoryStore.append(memory)`` → ``str`` (ON CONFLICT DO NOTHING)
* ``MemoryStore.find_memory(memory_id)`` → ``Memory | None`` (1.5)
* ``VectorIndex.index_memory(memory_id, embedding)`` — always called
  after successful append (vec0 wiring closed by 1.6, exercised here) (1.6)
* ``config.settings`` — ``window_policy``, ``source_topics``, ``default_topic``,
  ``batch_size`` (1.3)

Content-derived ids
-------------------
``memory_id`` = ``sha256(content.encode("utf-8")).hexdigest()`` — a
64-char hex digest. ``idempotency_key`` carries the same digest so
that ``ON CONFLICT(idempotency_key) DO NOTHING`` deduplicates on
replay. Because ``memory_id IS the digest``, the replay check is a
cheap ``find_memory`` lookup before any embedding work.

Replay path (cheap)
-------------------
Two concurrent ingesters may both miss the pre-check and both append.
``ON CONFLICT`` deduplicates the row; both index the same embedding
(``INSERT OR REPLACE`` on vec0 makes index idempotent).

Window policy (config §9)
-------------------------
* ``"full"`` (default) — embed the whole chunk content.
* ``"dual"`` / ``"split"`` — not yet implemented; raise
  ``NotImplementedError``.  Config options are present, off by
  default, honest about status.

Batching
--------
ALL chunk contents are passed to ``provider.embed(texts)`` in a
SINGLE call.  The provider's internal fixed-size batching
(config ``batch_size``) is the enforcement — Storer adds no
additional batching of its own.

Provenance bridge
-----------------
Chunk spans are 0-based indices into ``records()``.  The
``Memory.source_uri`` and ``Memory.observed_at`` come from the
first covered record's ``Provenance``.  The ``Memory.span`` is
``f"{first_span}-{last_span}"`` (record indices).

Usage
-----
>>> from tantu_core.adapters.relational_store import RelationalStore
>>> from tantu_core.adapters.sqlite_vec_index import SqliteVecIndex
>>> from tantu_core.adapters.fake_provider import FakeEmbedder
>>> from tantu_core.storer import Storer
>>> from tantu_core.types import VerbatimRecord, Provenance
>>> records = [
...     VerbatimRecord(id="r0", content="hello",
...                    provenance=Provenance("file:///a", "0-0", None), role="user"),
... ]
>>> store = RelationalStore(":memory:")
>>> vec_idx = SqliteVecIndex(":memory:", dim=384)
>>> provider = FakeEmbedder(dim=384)
>>> storer = Storer(records, store, provider, project="test",
...                 vector_index=vec_idx)
>>> ids = storer.ingest()  # doctest: +SKIP
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

from tantu_core.chunking import chunk_records
from tantu_core.taxonomy import assign_topic, ensure_topic
from tantu_core.types import Memory, VerbatimRecord

if TYPE_CHECKING:
    from tantu_core.chunking import Chunk as ChunkType
    from tantu_core.config import Settings
    from tantu_core.ports import (
        EmbeddingProvider,
        MemoryStore,
        VectorIndex,
    )


class Storer:
    """Orchestrate the write path: chunk → topic → embed → append.

    Accepts a list of verbatim records, chunks them into token-bounded
    units, assigns a provenance-derived topic per chunk, verifies the
    window policy, embeds all chunk texts in a single batched call,
    and appends each chunk as a memory record.

    Args:
        records: List of verbatim records to ingest.
        store: Relational store for idempotent memory writes.
        provider: Embedding provider — one call with ALL chunk texts;
            provider's internal batching enforces ``batch_size``.
        project: Project scope for topics and memories.
            Defaults to ``"default"``.
        vector_index: Vector index adapter for post-append indexing.
            ``None`` → no-op (e.g. ``ExactScanIndex`` which is read-only).

    Usage:
        >>> from tantu_core.adapters.relational_store import RelationalStore
        >>> from tantu_core.adapters.sqlite_vec_index import SqliteVecIndex
        >>> from tantu_core.adapters.fake_provider import FakeEmbedder
        >>> from tantu_core.types import VerbatimRecord, Provenance
        >>> records = [
        ...     VerbatimRecord(
        ...         id="r0", content="hello world",
        ...         provenance=Provenance("file:///test", "0-0", None),
        ...         role="user",
        ...     ),
        ... ]
        >>> store = RelationalStore(":memory:")
        >>> vec_idx = SqliteVecIndex(":memory:", dim=384)
        >>> provider = FakeEmbedder(dim=384)
        >>> storer = Storer(records, store, provider, project="test",
        ...                 vector_index=vec_idx)
        >>> ids = storer.ingest()
        >>> len(ids) == 1
        True
    """

    _records: list[VerbatimRecord]
    _store: MemoryStore
    _provider: EmbeddingProvider
    _project: str
    _vector_index: VectorIndex | None

    def __init__(
        self,
        records: list[VerbatimRecord],
        store: MemoryStore,
        provider: EmbeddingProvider,
        *,
        project: str = "default",
        vector_index: VectorIndex | None = None,
    ) -> None:
        """Create a Storer instance.

        Args:
            records: Verbatim records to ingest.
            store: Memory store for idempotent writes.
            provider: Embedding provider — all chunk texts passed in
                ONE call; internal fixed-size batching enforced by
                the provider.
            project: Project scope (default ``"default"``).
            vector_index: Vector index for post-append indexing.
                ``None`` → no-op.
        """
        self._records = records
        self._store = store
        self._provider = provider
        self._project = project
        self._vector_index = vector_index

    # -- Public API --------------------------------------------------------

    async def ingest(self) -> list[str]:
        """Ingest records into the store.

        Full write path:

        1. Chunk records into token-bounded units (``chunk_records``,
           default cap 8192).
        2. For each chunk, check ``find_memory(memory_id)`` — hit
           means the chunk already exists, collect its id and skip
           the remaining steps (cheap replay dedupe).
        3. Miss → assign topic from provenance, verify window policy,
           embed the chunk text, build a memory record, append it,
           and call ``vector_index.index_memory``.

        All chunk texts are passed to ``provider.embed(texts)`` in a
        SINGLE call — the provider's internal batching (config
        ``batch_size``) is the enforcement; Storer adds no extra
        batching.

        Returns:
            List of memory ids (content-derived sha256 hex digests),
            one per chunk, in chunk order.
        """
        settings = self._settings()
        chunks = chunk_records(self._records)
        if not chunks:
            return []

        # Assign topics for each chunk (before embedding, so topic
        # assignment doesn't depend on embedding results).
        topics: list[str] = []
        for chunk in chunks:
            first_record = self._records[chunk.spans[0]]
            source_uri = (
                first_record.provenance.source_uri if first_record.provenance else None
            )
            topics.append(
                assign_topic(
                    source_uri,
                    source_topics=settings.source_topics,
                    default_topic=settings.default_topic,
                )
            )

        # Check which chunks already exist (cheap replay dedupe).
        ids: list[str] = []
        chunks_to_embed: list[int] = []

        for i, chunk in enumerate(chunks):
            memory_id = self._content_hash(chunk.content)
            existing = await self._store.find_memory(memory_id)
            if existing is not None:
                # Replay hit — collect existing id, skip embed+append.
                ids.append(existing.memory_id)
            else:
                chunks_to_embed.append(i)
                ids.append(memory_id)

        # Batch-embed only the missing chunks — ONE call with ALL texts.
        # The provider's internal fixed-size batching (config batch_size)
        # is the enforcement; Storer adds no additional batching.
        embeddings: dict[int, list[float]] = {}
        if chunks_to_embed:
            texts = [chunks[i].content for i in chunks_to_embed]
            all_embeddings = await self._provider.embed(texts)
            for idx, embedding in zip(chunks_to_embed, all_embeddings):
                embeddings[idx] = embedding

        # Await model_id once (single source of truth for all memories).
        embedding_model_id = await self._provider.model_id()

        # Build and append memory records.
        result_ids: list[str] = []
        for i, chunk in enumerate(chunks):
            if i not in chunks_to_embed:
                # Replay — already appended, just return existing id.
                result_ids.append(ids[i])
                continue

            await self._process_chunk(
                chunk=chunk,
                chunk_index=i,
                chunk_list=chunks,
                records=self._records,
                topic=topics[i],
                embedding=embeddings[i],
                embedding_model_id=embedding_model_id,
            )
            result_ids.append(ids[i])

        return result_ids

    # -- Private helpers ---------------------------------------------------

    def _settings(self) -> Settings:
        """Return config settings (late-bound for testability).

        Imports the config module at call time so that test monkeypatches
        of ``config.get_settings`` take effect.

        Returns:
            Validated :class:`~tantu_core.config.Settings` instance.
        """
        import tantu_core.config as _config

        return _config.get_settings()

    async def _process_chunk(
        self,
        *,
        chunk: ChunkType,
        chunk_index: int,
        chunk_list: list[ChunkType],
        records: list[VerbatimRecord],
        topic: str,
        embedding: list[float],
        embedding_model_id: str,
    ) -> None:
        """Process a single chunk: topic → policy → memory → append → index.

        Args:
            chunk: The chunk to process.
            chunk_index: Position of *chunk* in *chunk_list*.
            chunk_list: Full list of chunks (for span bridge).
            records: Original verbatim records list.
            topic: Pre-computed topic id for this chunk.
            embedding: Embedding vector produced in the batched call.
            embedding_model_id: Model identifier from the provider.

        Raises:
            NotImplementedError: If window policy is "dual" or "split".
        """
        settings = self._settings()

        # --- Window policy check ----------------------------------------
        if settings.window_policy in ("dual", "split"):
            raise NotImplementedError(
                f"window policy '{settings.window_policy}' not implemented "
                "(design.md §9 default: full)"
            )

        # --- Provenance bridge from first covered record ----------------
        first_record = records[chunk.spans[0]]
        source_uri = (
            first_record.provenance.source_uri if first_record.provenance else None
        )
        observed_at = (
            first_record.provenance.observed_at if first_record.provenance else None
        )
        span = f"{chunk.spans[0]}-{chunk.spans[-1]}"

        # --- Ensure topic exists in store (FK guard) --------------------
        await ensure_topic(self._store, topic, self._project)  # type: ignore[arg-type]

        # --- Build memory record ----------------------------------------
        memory_id = self._content_hash(chunk.content)
        memory = Memory(
            memory_id=memory_id,
            project=self._project,
            topic_id=topic,
            content=chunk.content,
            embedding=embedding,
            idempotency_key=memory_id,
            embedding_model_id=embedding_model_id,
            source_uri=source_uri,
            span=span,
            observed_at=observed_at,
        )

        # --- Append to store (idempotent) -------------------------------
        await self._store.append(memory)

        # --- Vec0 wiring: always index after successful append ----------
        if self._vector_index is not None:
            # index_memory is not in the VectorIndex Protocol but all
            # concrete adapters implement it.
            await self._vector_index.index_memory(memory_id, embedding)  # type: ignore[attr-defined]

    @staticmethod
    def _content_hash(content: str) -> str:
        """Content-derived sha256 hex digest (64 chars, utf-8).

        This hash is used as both ``memory_id`` and ``idempotency_key``
        — because ``memory_id IS the digest``, replay dedupe is a cheap
        ``find_memory`` pre-check.

        Args:
            content: Text content to hash.

        Returns:
            64-char hex digest of ``content.encode("utf-8")``.
        """
        return hashlib.sha256(content.encode("utf-8")).hexdigest()
