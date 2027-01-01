"""Storer — the write-path orchestration layer.

Accepts verbatim records, chunks them, assigns topics (explicit
``topic`` argument when the caller supplies one, else
provenance-derived), batches embedding calls, and appends each chunk as a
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
  after successful append (vec0 wiring closed by 1.6, exercised here);
  under single-copy embeddings (plan §10, L5b) this is the ONLY place a
  new vector is written — ``append`` stores no BLOB (1.6)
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
>>> from mem_core.storage.relational_store import RelationalStore
>>> from mem_core.vector.sqlite_vec_index import SqliteVecIndex
>>> from mem_core.embedding.fake_provider import FakeEmbedder
>>> from mem_core.storer import Storer
>>> from mem_core.types import VerbatimRecord, Provenance
>>> records = [
...     VerbatimRecord(id="r0", content="hello",
...                    provenance=Provenance("file:///a", "0-0", None), role="user"),
... ]
>>> store = RelationalStore("mem-core.db")
>>> vec_idx = SqliteVecIndex("mem-core.db", dim=1024)
>>> provider = FakeEmbedder(dim=1024)
>>> storer = Storer(records, store, provider, project="test",
...                 vector_index=vec_idx)
>>> ids = storer.ingest()  # doctest: +SKIP
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

from mem_core.chunking import DEFAULT_CHUNK_CAP, chunk_records, effective_chunk_cap
from mem_core.taxonomy import assign_topic, ensure_topic
from mem_core.types import Memory, VerbatimRecord, _utc_now_iso


class StorerError(Exception):
    """Base error for :class:`Storer` write-path failures.

    Typed errors let the CLI translate write-path failures into
    user-facing messages without inspecting exception strings
    (AGENT.md: exception hierarchies live in mem_core).
    """


class EmbeddingMismatchError(StorerError):
    """Raised when the ingest provider conflicts with stored embeddings.

    Raised BEFORE any mutation: an ingest whose provider model id differs
    from the memories already in the store — or whose dimension differs
    from the vector store of record (the Lance table schema, single-copy
    embeddings plan §10) — is refused, so a swapped preset can neither
    die mid-append (leaving appended-but-unindexed rows) nor silently
    mix incompatible embeddings into one recall corpus.  Mirrors the
    reembed step-3 dimension check (``reembed.re_embed_all``).
    """


if TYPE_CHECKING:
    from mem_core.chunking import Chunk as ChunkType
    from mem_core.config import Settings
    from mem_core.ports import (
        EmbeddingProvider,
        MemoryStore,
        VectorIndex,
    )


class Storer:
    """Orchestrate the write path: chunk → topic → embed → append.

    Accepts a list of verbatim records, chunks them into token-bounded
    units, assigns a topic per chunk (the explicit ``topic`` argument
    when given, else a provenance-derived one), verifies the window
    policy, embeds all chunk texts in a single batched call,
    and appends each chunk as a memory record.

    Args:
        records: List of verbatim records to ingest.
        store: Relational store for idempotent memory writes.
        provider: Embedding provider — one call with ALL chunk texts;
            provider's internal batching enforces ``batch_size``.
        project: Project scope for topics and memories.
            Defaults to ``"default"``.
        vector_index: Vector index adapter for post-append indexing.
            ``None`` → no-op (the memory is stored but not vector-visible
            until an index run; single-copy embeddings, plan §10).

    Usage:
        >>> from mem_core.storage.relational_store import RelationalStore
        >>> from mem_core.vector.sqlite_vec_index import SqliteVecIndex
        >>> from mem_core.embedding.fake_provider import FakeEmbedder
        >>> from mem_core.types import VerbatimRecord, Provenance
        >>> records = [
        ...     VerbatimRecord(
        ...         id="r0", content="hello world",
        ...         provenance=Provenance("file:///test", "0-0", None),
        ...         role="user",
        ...     ),
        ... ]
        >>> store = RelationalStore("mem-core.db")
        >>> vec_idx = SqliteVecIndex("mem-core.db", dim=_DIM)
        >>> provider = FakeEmbedder(dim=_DIM)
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
    _topic: str | None
    _vector_index: VectorIndex | None
    _created_at: str | None

    def __init__(
        self,
        records: list[VerbatimRecord],
        store: MemoryStore,
        provider: EmbeddingProvider,
        *,
        project: str = "default",
        vector_index: VectorIndex | None = None,
        topic: str | None = None,
        created_at: str | None = None,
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
            topic: Explicit topic id for every chunk.  When set and
                non-blank after stripping it wins over provenance
                derivation; ``None``, empty or whitespace-only → the
                topic is derived from provenance (config
                ``source_topics`` / ``default_topic``).  The explicit
                topic is a first-save naming decision by the caller —
                replays return the existing id and never move a memory
                to another topic.
            created_at: Explicit ISO-8601 creation timestamp for every
                memory this call writes.  ``None`` (the default) keeps
                the append-time clock.  An importer of dated material
                (a chat export with its own timeline) passes the
                source's timestamp so the stored timeline is the
                corpus's, not the import's.  A replay keeps the stored
                row untouched, exactly like ``topic``.

        Note:
            :class:`~mem_core.storage.relational_store.
            RelationalStore` and
            :class:`~mem_core.vector.sqlite_vec_index.
            SqliteVecIndex` share the SAME database path here
            (``mem-core.db``) — two separate in-memory connections would
            never see each other's writes.
        """
        self._records = records
        self._store = store
        self._provider = provider
        self._project = project
        self._topic = topic
        self._vector_index = vector_index
        self._created_at = created_at

    # -- Public API --------------------------------------------------------

    async def ingest(self) -> list[str]:
        """Ingest records into the store.

        Full write path:

        1. Chunk records into token-bounded units (``chunk_records``;
           settings ``chunk_cap`` clamped to the active preset's
           ``window_tokens``, see :meth:`_effective_chunk_cap`).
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

        Compatibility guard: when new chunks will be appended and the
        store already holds memories, the provider's model id is compared
        against the stored ``embedding_model_id`` (mirrors the reembed
        step-3 check).  A mismatch raises :class:`EmbeddingMismatchError`
        BEFORE any mutation — pure replays (append-only no-ops) are exempt
        and never trigger it.  Single-copy embeddings (plan §10, L5b):
        the dimension half of the guard is enforced by the vector index
        instead — the Lance table schema is the stored-dim record, checked
        at index open/sync (``LanceDBIndex``), and ``index_memory``
        validates every passed vector against the configured dim.

        Returns:
            List of memory ids (content-derived sha256 hex digests),
            one per chunk, in chunk order.

        Raises:
            EmbeddingMismatchError: If the provider's model id
                conflicts with the embeddings already stored.
        """
        settings = self._settings()
        chunks = chunk_records(self._records, cap=self._effective_chunk_cap(settings))
        if not chunks:
            return []

        # Assign topics for each chunk (before embedding, so topic
        # assignment doesn't depend on embedding results).  An explicit
        # topic from the caller wins over provenance derivation; it is
        # stripped here, so an empty or whitespace-only value falls back
        # to derivation instead of storing a blank-looking topic.  A
        # replay reaches this loop like any chunk, but never reaches
        # ``_process_chunk`` — so ``ensure_topic`` and ``append`` stay
        # first-save-only and the stored topic never moves.
        explicit_topic = self._topic.strip() if self._topic else ""
        topics: list[str] = []
        for chunk in chunks:
            if explicit_topic:
                topics.append(explicit_topic)
                continue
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

        # Await model_id once (single source of truth for all memories).
        embedding_model_id = await self._provider.model_id()

        # Guard BEFORE any mutation (and before any embedding work): if
        # the store already holds memories, the incoming provider's model
        # id must match the stored one, else the store would silently mix
        # incompatible embeddings under one recall corpus.  Dimension
        # compatibility is enforced downstream (plan §10, L5b): the Lance
        # table schema is the stored-dim record (checked at index
        # open/sync) and index_memory validates every passed vector —
        # SQLite stores no blobs to compare against any more.
        #
        # Pure replays (no chunk to embed → no append → no vector) run
        # without the guard: replay returns existing ids and mutates
        # nothing, so a provider swap cannot corrupt a replay.
        if chunks_to_embed:
            provider_dim = await self._provider.dim()
            await self._check_embedding_compat(embedding_model_id, provider_dim)

        # Batch-embed only the missing chunks — ONE call with ALL texts.
        # The provider's internal fixed-size batching (config batch_size)
        # is the enforcement; Storer adds no additional batching.
        embeddings: dict[int, list[float]] = {}
        if chunks_to_embed:
            texts = [chunks[i].content for i in chunks_to_embed]
            all_embeddings = await self._provider.embed(texts)
            for idx, embedding in zip(chunks_to_embed, all_embeddings):
                embeddings[idx] = embedding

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

    async def forget(self, memory_id: str) -> None:
        """Forget a memory — thin delegate to the store's ``forget``.

        The store owns the full delete flow: outbox ``"delete"`` row
        first, then the vector adapter's ``remove`` (the adapter is
        attached to the store by wiring), then the rows transaction
        (strands, memory row, cascaded occurrences, FTS trigger).
        Storer adds no vector step of its own — nothing to duplicate.

        ``forget`` is a sanctioned concrete method on
        :class:`~mem_core.storage.relational_store.RelationalStore`,
        not a :class:`~mem_core.ports.MemoryStore` port method, so it
        is taken via getattr (same concrete-method wiring as the
        ``embedding_state`` guard below).  Stores without ``forget``
        (alternate MemoryStore adapters) skip the call — there is no
        delete support to delegate to.

        Args:
            memory_id: The memory to delete.  Unknown ids are a silent
                no-op (delegated).
        """
        forget = getattr(self._store, "forget", None)
        if forget is None:
            return
        await forget(memory_id)

    # -- Private helpers ---------------------------------------------------

    def _settings(self) -> Settings:
        """Return config settings (late-bound for testability).

        Imports the config module at call time so that test monkeypatches
        of ``config.get_settings`` take effect.

        Returns:
            Validated :class:`~mem_core.config.Settings` instance.
        """
        import mem_core.config as _config

        return _config.get_settings()

    def _effective_chunk_cap(self, settings: Settings) -> int:
        """Configured ``chunk_cap``, clamped to the active preset's window.

        Reads the settings key ``chunk_cap`` (default 8192) and clamps it
        to ``active_preset.window_tokens`` via
        :func:`mem_core.chunking.effective_chunk_cap` so no chunk
        exceeds the embedding model's token window — a larger chunk would
        be truncated model-side, silently changing what gets embedded.

        Late-bound attribute access (``getattr`` with defaults) mirrors
        :meth:`_settings`: test fakes may carry only the subset of
        ``Settings`` the write path touches.

        Args:
            settings: Validated settings object.

        Returns:
            The effective token cap for chunking.
        """
        cap = int(getattr(settings, "chunk_cap", DEFAULT_CHUNK_CAP))
        active = getattr(settings, "active", None)
        window = getattr(active, "window_tokens", None)
        return effective_chunk_cap(cap, window)

    async def _check_embedding_compat(
        self,
        embedding_model_id: str,
        provider_dim: int,
    ) -> None:
        """Refuse to append vectors incompatible with the stored corpus.

        Mirrors the reembed step-2 check: if the store already holds
        memories, the incoming provider's model id is compared against the
        stored ``embedding_model_id``.  The reading is reused from the
        relational store —
        :meth:`~mem_core.storage.relational_store.RelationalStore.embedding_state`
        — not re-implemented here.

        Single-copy embeddings (plan §10, L5b): the old dim half of this
        guard read the stored BLOB dimension, which no longer exists.
        The dimension is instead read from the vector store of record —
        ``stored_dim()`` on the wired vector index (the Lance table
        schema; plan §10.7 "dim check against Lance metadata") — and
        skipped when no index is wired or no Lance TABLE exists yet:
        ``stored_dim()`` returns None only then, because a fresh EMPTY
        table still reports its schema width — a zero-vector store does
        NOT skip the guard.  Without either check a dim-mismatched
        ingest would die mid-path inside ``index_memory`` AFTER the
        append committed, leaving appended-but-unindexed rows.

        Called BEFORE the first append (and before any embed call), so a
        mismatch never leaves appended-but-unindexed rows behind and
        never mixes incompatible embeddings into one recall corpus.

        Stores without ``embedding_state`` (e.g. alternate MemoryStore
        adapters) skip the model half of the guard — nothing to compare
        against is assumed.

        Args:
            embedding_model_id: Model identifier from the provider.
            provider_dim: Dimension of vectors the provider produces.

        Raises:
            EmbeddingMismatchError: On model-id or stored-dim mismatch.
        """
        # embedding_state() is a concrete RelationalStore reader, not a
        # MemoryStore port method — the port carries no bulk readers by
        # design, so the concrete method is taken via getattr (same
        # concrete-method wiring as ensure_topic / index_memory above).
        get_state = getattr(self._store, "embedding_state", None)
        if get_state is not None:
            stored_model_id: str | None = await get_state()
            if stored_model_id is not None and stored_model_id != embedding_model_id:
                raise EmbeddingMismatchError(
                    f"provider model '{embedding_model_id}' does not match stored "
                    f"embedding model '{stored_model_id}' — ingest refused before "
                    "any mutation; mixing different models' embeddings is not "
                    "supported without a re-embed"
                )
        # Dim half: the vector store of record (Lance table schema) is
        # the stored-dim source (plan §10.7).  Skip only when no index
        # is wired or no Lance TABLE exists yet (stored_dim() is None);
        # a fresh EMPTY table still reports its schema width, so zero
        # stored vectors does NOT skip.
        stored_dim_fn = getattr(self._vector_index, "stored_dim", None)
        if stored_dim_fn is not None:
            stored_dim: int | None = await stored_dim_fn()
            if stored_dim is not None and stored_dim != provider_dim:
                raise EmbeddingMismatchError(
                    f"provider dim {provider_dim} does not match stored vector "
                    f"dim {stored_dim} — ingest refused before any mutation; "
                    "point the provider back at the model that built this "
                    "store, or run a re-embed with the new provider first"
                )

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
        # Category and sub-category come from the creator, carried on the
        # first record of the chunk; nothing infers or defaults them here.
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
            category=first_record.category,
            subcategory=first_record.subcategory,
            created_at=self._created_at or _utc_now_iso(),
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
