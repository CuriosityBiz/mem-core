"""Tests for the LanceDB native FTS lexical adapter (plan 2026-12-19, L2).

Port conformance on a real Lance table, the §3.2 parity probes (no
stemming, no stop-word loss — negative cases; ASCII folding ON mirrors
FTS5's default diacritic folding — positive twin, reviewer-corrected
2026-12-19), fts5_escape-driven query normalization, scope pushdown,
index upkeep (overwrite → recreate, reconcile-then-search, merge_insert
deltas, typed errors for the table-creation race), and the FTS5↔Lance
top-k overlap tool that gates the segment (§5 L2, §3.2).

Optional engine: every test skips without the ``lancedb`` extra and
hard-fails under ``MEM_CORE_REQUIRE_LANCEDB=1`` (same pattern as
tests/mem_core/vector).
"""

from __future__ import annotations

import asyncio
import importlib.util
import math
import os
import pathlib
import random
import sqlite3
import typing
from collections.abc import Callable
from typing import ClassVar

import pytest

from mem_core.lexical.errors import LexicalIndexError
from mem_core.lexical.fts5_index import FTS5Index
from mem_core.lexical.lancedb_lexical import LanceLexicalIndex
from mem_core.ports import LexicalIndex
from mem_core.storage.migrations import apply_migrations
from mem_core.storage.relational_store import RelationalStore
from mem_core.types import Hit, Memory, Scope
from mem_core.vector.lancedb_index import LanceDBIndex

if typing.TYPE_CHECKING:
    pass

DIM = 8

# ---------------------------------------------------------------------------
# Optional-engine gate (same contract as tests/mem_core/vector)
# ---------------------------------------------------------------------------


def _require_lance() -> None:
    """Optional local skip becomes a required-extra failure in Lance CI."""
    if importlib.util.find_spec("lancedb") is None:
        if os.environ.get("MEM_CORE_REQUIRE_LANCEDB") == "1":
            pytest.fail("LanceDB is required by this test job")
        pytest.skip("Install the lancedb extra to exercise the real engine")


@pytest.fixture()
def lance_installed() -> None:
    _require_lance()


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _fake_embedding(seed: int, dim: int = DIM) -> list[float]:
    rng = random.Random(seed)
    vec = [rng.gauss(0, 1) for _ in range(dim)]
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm else [0.0] * dim


def _make_memory(
    memory_id: str,
    project: str,
    topic_id: str,
    content: str,
    seed: int,
) -> Memory:
    from datetime import UTC, datetime

    now = datetime.now(UTC).isoformat()
    return Memory(
        memory_id=memory_id,
        project=project,
        topic_id=topic_id,
        content=content,
        embedding=_fake_embedding(seed),
        idempotency_key=f"idem-{memory_id}",
        embedding_model_id="fake-0",
        event_from=now,
        created_at=now,
    )


def _create_schema(db_path: str) -> None:
    conn = sqlite3.connect(db_path)
    apply_migrations(conn)
    conn.commit()
    conn.close()


def _append(store: RelationalStore, memory: Memory) -> None:
    asyncio.run(store.append(memory))


def _upsert_topics(store: RelationalStore) -> None:
    for topic_id, project in (("t1", "proj-x"), ("t2", "proj-y")):
        asyncio.run(
            store.upsert_topic(
                topic_id, project, f"Topic {topic_id}", category="c", subcategory="s"
            )
        )


class _Pair:
    """A canonical store + both retrieval legs over one Lance table."""

    def __init__(
        self,
        store: RelationalStore,
        vector: LanceDBIndex,
        lexical: LanceLexicalIndex,
    ) -> None:
        self.store = store
        self.vector = vector
        self.lexical = lexical
        self.hook_calls = 0

    def close(self) -> None:
        self.vector.close()
        self.lexical.close()
        self.store.close()

    def _count_hook(
        self, inner: Callable[[typing.Any], None]
    ) -> Callable[[typing.Any], None]:
        """Wrap the lexical recreate hook with a call counter."""

        def hook(table: typing.Any) -> None:
            self.hook_calls += 1
            inner(table)

        return hook

    def search(self, query: str, **kw: typing.Any) -> list[Hit]:
        return asyncio.run(self.lexical.search(query, **kw))


def _build_pair(
    tmp_path: pathlib.Path,
    docs: list[tuple[str, str, str, str]],
    *,
    register_hook: bool = True,
) -> _Pair:
    """Canonical SQLite + Lance vector index + Lance lexical adapter.

    ``docs`` is a list of ``(memory_id, project, topic_id, content)``.
    The FTS5 leg is NOT built here — the overlap tool builds it beside
    the Lance leg on the same canonical DB.

    Single-copy embeddings (plan §10, L5b): the canonical store carries
    no vectors, so the shared Lance table is populated here via
    ``index_memory`` — the same write path the Storer uses at ingest.
    Both retrieval legs read this one table.  Population runs BEFORE the
    overwrite hook is registered, so fixture writes never count toward
    ``hook_calls``.
    """
    db_path = str(tmp_path / "mem.db")
    _create_schema(db_path)
    store = RelationalStore(db_path)
    _upsert_topics(store)
    for seed, (memory_id, project, topic_id, content) in enumerate(docs, 1):
        _append(store, _make_memory(memory_id, project, topic_id, content, seed))
    vector = LanceDBIndex(db_path, dim=DIM)
    # Write each doc's vector into the shared table (content rides along).
    for seed, (memory_id, project, topic_id, content) in enumerate(docs, 1):
        asyncio.run(vector.index_memory(memory_id, _fake_embedding(seed)))
    lexical = LanceLexicalIndex(db_path + ".lancedb")
    pair = _Pair(store, vector, lexical)
    if register_hook:
        inner = lexical.on_table_overwritten
        vector.add_overwrite_hook(pair._count_hook(inner))
    return pair


# ---------------------------------------------------------------------------
# Port conformance
# ---------------------------------------------------------------------------


class TestPortConformance:
    def test_isinstance_lexicalindex(self, lance_installed, tmp_path) -> None:
        pair = _build_pair(tmp_path, [("m1", "proj-x", "t1", "api key stored in env")])
        try:
            assert isinstance(pair.lexical, LexicalIndex)
        finally:
            pair.close()

    def test_hits_are_ranked_port_shape(self, lance_installed, tmp_path) -> None:
        docs = [
            ("m1", "proj-x", "t1", "The API key is stored in the environment file"),
            ("m2", "proj-x", "t1", "Rotate your API keys regularly and audit"),
            ("m3", "proj-y", "t2", "Unrelated database migration notes"),
        ]
        pair = _build_pair(tmp_path, docs)
        try:
            hits = pair.search("Where is the API key stored?", k=10)
            assert hits, "expected hits"
            assert [h.rank for h in hits] == list(range(1, len(hits) + 1))
            scores = [h.score for h in hits]
            assert scores == sorted(scores, reverse=True)
            assert all(s > 0 for s in scores), "port convention: higher is better"
            assert hits[0].memory_id == "m1"
            assert all(isinstance(h.score, float) for h in hits)
        finally:
            pair.close()

    def test_indexed_counts_rows(self, lance_installed, tmp_path) -> None:
        docs = [
            ("m1", "proj-x", "t1", "alpha beta"),
            ("m2", "proj-y", "t2", "gamma delta"),
        ]
        pair = _build_pair(tmp_path, docs)
        try:
            assert asyncio.run(pair.lexical.indexed()) == 2
        finally:
            pair.close()


# ---------------------------------------------------------------------------
# Query normalization — fts5_escape is the single token normalizer (§3.2)
# ---------------------------------------------------------------------------


class TestQueryNormalization:
    def test_empty_query_no_hits(self, lance_installed, tmp_path) -> None:
        pair = _build_pair(tmp_path, [("m1", "proj-x", "t1", "api key")])
        try:
            assert pair.search("") == []
        finally:
            pair.close()

    def test_no_word_tokens_no_hits(self, lance_installed, tmp_path) -> None:
        pair = _build_pair(tmp_path, [("m1", "proj-x", "t1", "api key")])
        try:
            assert pair.search("??? — — ???") == []
        finally:
            pair.close()

    def test_syntax_characters_stripped(self, lance_installed, tmp_path) -> None:
        docs = [
            ("m1", "proj-x", "t1", 'say "hi" (now) please'),
            ("m2", "proj-y", "t2", "nothing relevant here"),
        ]
        pair = _build_pair(tmp_path, docs)
        try:
            hits = pair.search('say "hi" (now)', k=10)
            assert [h.memory_id for h in hits] == ["m1"]
        finally:
            pair.close()

    def test_raw_question_runs_without_syntax_error(
        self, lance_installed, tmp_path
    ) -> None:
        # Plan §2 probe: a raw question with '?' must run without error.
        docs = [("m1", "proj-x", "t1", "The API key is stored in the environment")]
        pair = _build_pair(tmp_path, docs)
        try:
            hits = pair.search("Where is the API key stored?", k=10)
            assert hits
        finally:
            pair.close()

    def test_case_insensitive(self, lance_installed, tmp_path) -> None:
        docs = [("m1", "proj-x", "t1", "MIXED CASE LanceDB tokens")]
        pair = _build_pair(tmp_path, docs)
        try:
            assert [h.memory_id for h in pair.search("lancedb")] == ["m1"]
            assert [h.memory_id for h in pair.search("LANCEDB")] == ["m1"]
        finally:
            pair.close()

    def test_k_limits_results(self, lance_installed, tmp_path) -> None:
        docs = [(f"m{i}", "proj-x", "t1", "common token alpha") for i in range(1, 6)]
        pair = _build_pair(tmp_path, docs)
        try:
            assert len(pair.search("alpha", k=2)) == 2
            assert pair.search("alpha", k=0) == []
        finally:
            pair.close()


# ---------------------------------------------------------------------------
# §3.2 parity probes (reviewer-corrected 2026-12-19): no stemming and no
# stop-word loss stay negative cases; ASCII folding is ON to mirror FTS5's
# unicode61 default (remove_diacritics=1), so the accented pair is a
# positive cross-match probe.
# ---------------------------------------------------------------------------


class TestFts5ParityProbes:
    def test_no_stemming_inflected_form_does_not_match_stem(
        self, lance_installed, tmp_path
    ) -> None:
        # §2 probe row: Lance defaults made "runs" match "running".
        docs = [
            ("m1", "proj-x", "t1", "The service is running well after the deploy"),
            ("m2", "proj-y", "t2", "The test suite runs daily at midnight"),
        ]
        pair = _build_pair(tmp_path, docs)
        try:
            assert [h.memory_id for h in pair.search("runs")] == ["m2"]
            assert [h.memory_id for h in pair.search("running")] == ["m1"]
        finally:
            pair.close()

    def test_stopwords_kept_question_behaves_like_fts5(
        self, lance_installed, tmp_path
    ) -> None:
        # §2 probe row: Lance defaults scored "Where is the API key
        # stored?" identically to "api key" (stop words dropped).
        # With remove_stop_words=False the stop words participate, like
        # FTS5 (unicode61 has no stop-word list): a stop-word-only doc
        # is recallable by the full question.
        docs = [("m1", "proj-x", "t1", "the")]
        pair = _build_pair(tmp_path, docs)
        try:
            hits = pair.search("Where is the API key stored?", k=10)
            assert [h.memory_id for h in hits] == ["m1"]
        finally:
            pair.close()
            # FTS5 side: same membership for the same corpus/query.
            db_path = str(tmp_path / "mem.db")
            fts5 = FTS5Index(db_path)
            try:
                fts5_hits = asyncio.run(
                    fts5.search("Where is the API key stored?", k=10)
                )
                assert [h.memory_id for h in fts5_hits] == ["m1"]
            finally:
                fts5.close()

    def test_ascii_folding_accented_pair_cross_matches(
        self, lance_installed, tmp_path
    ) -> None:
        # Positive twin of the old no-folding probe (reviewer-corrected
        # 2026-12-19): FTS5's unicode61 folds diacritics by default
        # (remove_diacritics=1), so parity means the Lance adapter folds
        # too — accented-vs-unaccented pairs MUST cross-match.
        docs = [("m1", "proj-x", "t1", "Le café naïve est ouvert toute la journée")]
        pair = _build_pair(tmp_path, docs)
        try:
            assert [h.memory_id for h in pair.search("cafe")] == ["m1"]
            assert [h.memory_id for h in pair.search("naive")] == ["m1"]
            assert [h.memory_id for h in pair.search("café")] == ["m1"]
            assert [h.memory_id for h in pair.search("naïve")] == ["m1"]
        finally:
            pair.close()
            # FTS5 side: same cross-match, same membership — the folding
            # axis is at parity, not a divergence (measured overlap row
            # "cafe" → 1.000, plan §3.2 reviewer-corrected).
            db_path = str(tmp_path / "mem.db")
            fts5 = FTS5Index(db_path)
            try:
                fts5_hits = asyncio.run(fts5.search("cafe", k=10))
                assert [h.memory_id for h in fts5_hits] == ["m1"]
            finally:
                fts5.close()


# ---------------------------------------------------------------------------
# Scope pushdown
# ---------------------------------------------------------------------------


class TestScopePushdown:
    DOCS: ClassVar[list[tuple[str, str, str, str]]] = [
        ("m1", "proj-x", "t1", "authentication tokens are stored in env"),
        ("m2", "proj-x", "t1", "how to authenticate with oauth2"),
        ("m3", "proj-y", "t2", "api key management best practices"),
        ("m4", "o'brien", "t1", "authenticate the o'brien service"),
    ]

    def _pair(self, tmp_path: pathlib.Path) -> _Pair:
        return _build_pair(tmp_path, self.DOCS)

    def test_project_scope(self, lance_installed, tmp_path) -> None:
        pair = self._pair(tmp_path)
        try:
            hits = pair.search("authenticate", k=10, scope=Scope(project="proj-x"))
            assert {h.memory_id for h in hits} == {"m2"}
        finally:
            pair.close()

    def test_topic_scope(self, lance_installed, tmp_path) -> None:
        pair = self._pair(tmp_path)
        try:
            hits = pair.search("authenticate", k=10, scope=Scope(topic="t2"))
            assert {h.memory_id for h in hits} == set()
        finally:
            pair.close()

    def test_project_and_topic_scope(self, lance_installed, tmp_path) -> None:
        pair = self._pair(tmp_path)
        try:
            hits = pair.search(
                "authenticate", k=10, scope=Scope(project="proj-x", topic="t1")
            )
            assert {h.memory_id for h in hits} == {"m2"}
        finally:
            pair.close()

    def test_scope_quote_escaping(self, lance_installed, tmp_path) -> None:
        # The project name contains a single quote: the filter literal
        # must be escaped (same convention as the vector side) — no
        # injection, correct membership.
        pair = self._pair(tmp_path)
        try:
            hits = pair.search("authenticate", k=10, scope=Scope(project="o'brien"))
            assert {h.memory_id for h in hits} == {"m4"}
            hits = pair.search("authenticate", k=10, scope=Scope(project="o''brien"))
            assert {h.memory_id for h in hits} == set()
        finally:
            pair.close()


# ---------------------------------------------------------------------------
# Index upkeep — plan §3.4, §6 risk rows
# ---------------------------------------------------------------------------


class TestIndexUpkeep:
    def test_search_right_after_slow_path_reconcile(
        self, lance_installed, tmp_path
    ) -> None:
        # §6 risk row: an overwrite drops every index, so a reconcile
        # must end with the FTS index recreated — and search must work
        # immediately afterwards (the hook, L1's maintenance pattern).
        docs = [("m1", "proj-x", "t1", "api key stored in env")]
        pair = _build_pair(tmp_path, docs)
        try:
            # The initial publish ran BEFORE the hook was registered
            # (the lexical adapter attaches after the vector index); the
            # first search auto-creates the FTS index instead.
            assert pair.hook_calls == 0
            _append(
                pair.store,
                _make_memory("m2", "proj-y", "t2", "sprints and marathon training", 9),
            )
            # Single-copy (plan §10): m2 is appended WITHOUT a vector write,
            # so the canonical change (data_version + fingerprint mismatch)
            # drives the slow-path reconcile → overwrite republish → the
            # hook recreates the FTS index.  m2 is content-only (NULL
            # vector): not vector-visible, but its text is republished so
            # the lexical leg finds it.
            assert asyncio.run(pair.vector.indexed()) == 1  # m1 vector-visible
            assert pair.hook_calls == 1, "reconcile republished through the hook"
            hits = pair.search("marathon")
            assert [h.memory_id for h in hits] == ["m2"]
        finally:
            pair.close()

    def test_overwrite_without_hook_still_searchable(
        self, lance_installed, tmp_path
    ) -> None:
        # Safety net: even with NO hook registered, a missing FTS index
        # is auto-created at the first search after the overwrite.
        docs = [("m1", "proj-x", "t1", "api key stored in env")]
        pair = _build_pair(tmp_path, docs, register_hook=False)
        try:
            assert pair.search("api")  # auto-creates the index on search
            _append(
                pair.store,
                _make_memory("m2", "proj-y", "t2", "marathon training plan", 9),
            )
            asyncio.run(pair.vector.indexed())  # overwrite, no hook
            hits = pair.search("marathon")
            assert [h.memory_id for h in hits] == ["m2"]
        finally:
            pair.close()

    def test_first_search_auto_creates_missing_index(
        self, lance_installed, tmp_path
    ) -> None:
        # Table-creation race decision (task item 3): the vector adapter
        # created the table first; at the first lexical search no FTS
        # index exists yet → the adapter AUTO-CREATES it (documented in
        # the module docstring) instead of raising.
        docs = [
            ("m1", "proj-x", "t1", "api key stored in env"),
            ("m2", "proj-y", "t2", "marathon training plan"),
        ]
        pair = _build_pair(tmp_path, docs, register_hook=False)
        try:
            import lancedb  # type: ignore[import-not-found]

            db = lancedb.connect(str(tmp_path / "mem.db.lancedb"))
            table = db.open_table("memories")
            assert not [c for c in table.list_indices() if c.index_type == "FTS"], (
                "no FTS index before the first search"
            )
            db.close()
            hits = pair.search("api")
            assert [h.memory_id for h in hits] == ["m1"]
            db = lancedb.connect(str(tmp_path / "mem.db.lancedb"))
            table = db.open_table("memories")
            assert any(c.index_type == "FTS" for c in table.list_indices())
            db.close()
        finally:
            pair.close()

    def test_missing_table_raises_typed_error(self, lance_installed, tmp_path) -> None:
        # The other side of the race decision: the lexical adapter never
        # creates the shared table (the vector adapter owns its
        # lifecycle, plan §1.1) — a missing table is a typed error.
        lex = LanceLexicalIndex(str(tmp_path / "nowhere.lancedb"))
        try:
            with pytest.raises(LexicalIndexError, match="does not exist"):
                asyncio.run(lex.search("anything"))
            with pytest.raises(LexicalIndexError, match="does not exist"):
                asyncio.run(lex.indexed())
        finally:
            lex.close()

    def test_missing_content_column_raises_typed_error(
        self, lance_installed, tmp_path
    ) -> None:
        # A table predating the content feed (no 'content' column) is
        # rejected with a typed error, not a raw engine failure.
        import lancedb  # type: ignore[import-not-found]
        import pyarrow as pa

        lancedb_path = tmp_path / "legacy.lancedb"
        db = lancedb.connect(str(lancedb_path))
        schema = pa.schema(
            [
                pa.field("memory_id", pa.string()),
                pa.field("project", pa.string()),
                pa.field("topic_id", pa.string()),
                pa.field("vector", pa.list_(pa.float32(), DIM)),
            ]
        )
        db.create_table(
            "memories",
            data=pa.Table.from_pylist([], schema=schema),
            schema=schema,
            mode="overwrite",
        )
        db.close()
        lex = LanceLexicalIndex(str(lancedb_path))
        try:
            with pytest.raises(LexicalIndexError, match="content"):
                asyncio.run(lex.search("anything"))
        finally:
            lex.close()

    def test_deleted_row_hidden_after_reconcile(
        self, lance_installed, tmp_path
    ) -> None:
        docs = [
            ("m1", "proj-x", "t1", "api key stored in env"),
            ("m2", "proj-y", "t2", "marathon training plan"),
        ]
        pair = _build_pair(tmp_path, docs)
        try:
            assert pair.search("marathon")
            conn = sqlite3.connect(str(tmp_path / "mem.db"))
            conn.execute("DELETE FROM memories WHERE memory_id = 'm2'")
            conn.commit()
            conn.close()
            assert asyncio.run(pair.vector.indexed()) == 1  # republish
            assert pair.search("marathon") == []
            assert pair.search("api")  # survivor still recallable
        finally:
            pair.close()

    def test_merge_insert_delta_visible_without_rebuild(
        self, lance_installed, tmp_path
    ) -> None:
        # §2 probe: merge_insert deltas are visible to FTS without an
        # index rebuild — so the index_memory feed path must NOT need
        # the overwrite hook (and must not fire it).
        docs = [("m1", "proj-x", "t1", "api key stored in env")]
        pair = _build_pair(tmp_path, docs)
        try:
            assert pair.search("api")
            _append(
                pair.store,
                _make_memory("m2", "proj-y", "t2", "hypervisor tuning guide", 9),
            )
            asyncio.run(pair.vector.index_memory("m2", _fake_embedding(9)))
            assert pair.hook_calls == 0, "merge_insert must not republish"
            hits = pair.search("hypervisor")
            assert [h.memory_id for h in hits] == ["m2"]
        finally:
            pair.close()

    def test_recreate_for_dim_keeps_fts_index_usable(
        self, lance_installed, tmp_path
    ) -> None:
        # recreate_for_dim republishes through _replace; the hook must
        # leave a usable (empty) FTS index behind (plan §4 row).
        docs = [("m1", "proj-x", "t1", "api key stored in env")]
        pair = _build_pair(tmp_path, docs)
        try:
            assert pair.search("api")
            asyncio.run(pair.vector.recreate_for_dim(DIM + 1))
            assert pair.hook_calls == 1
            assert asyncio.run(pair.lexical.indexed()) == 0
            assert pair.search("api") == []
        finally:
            pair.close()


# ---------------------------------------------------------------------------
# Empty index — parity with tests/mem_core/lexical/test_fts5_index.py
# ---------------------------------------------------------------------------


class TestEmptyIndex:
    def test_empty_index_behaviour(self, lance_installed, tmp_path) -> None:
        db_path = str(tmp_path / "mem.db")
        _create_schema(db_path)
        store = RelationalStore(db_path)
        vector = LanceDBIndex(db_path, dim=DIM)
        lexical = LanceLexicalIndex(db_path + ".lancedb")
        try:
            assert asyncio.run(lexical.search("anything")) == []
            assert asyncio.run(lexical.indexed()) == 0
        finally:
            lexical.close()
            vector.close()
            store.close()


# ---------------------------------------------------------------------------
# FTS5 ↔ Lance top-k overlap tool (plan §5 L2 gate, §3.2)
# ---------------------------------------------------------------------------

# Committed fixture corpus: real small texts — code snippets, questions,
# mixed case, accents, punctuation, identifier-heavy strings.  Deliberately
# NOT random tokens.  The identifier query carries the one remaining
# measured tokenizer divergence (token boundaries) so the report shows it
# instead of hiding it; the accented pair is at parity since the folding
# flip (ascii_folding=True, reviewer-corrected 2026-12-19).
OVERLAP_DOCS: list[tuple[str, str, str, str]] = [
    ("d01", "proj-x", "t1", "The API key is stored in the environment file"),
    ("d02", "proj-x", "t1", "Rotate your API keys regularly and audit access"),
    ("d03", "proj-x", "t1", "def authenticate(user, password): verify hmac digest"),
    ("d04", "proj-x", "t2", "How do I authenticate with OAuth2 tokens?"),
    ("d05", "proj-y", "t2", "Le café est ouvert toute la journée"),
    ("d06", "proj-y", "t2", "Naïve résumé of the café incident"),
    ("d07", "proj-y", "t1", "The service is running well after the deploy"),
    ("d08", "proj-y", "t1", "The test suite runs daily at midnight"),
    ("d09", "proj-x", "t2", "Contact user_123@example.com for the report"),
    ("d10", "proj-x", "t1", "MIXED CASE tokens like LanceDB and SQL"),
    ("d11", "proj-y", "t1", "Database migration failed on column rename"),
    ("d12", "proj-y", "t2", "the"),
]

OVERLAP_QUERIES: list[tuple[str, Scope | None]] = [
    ("Where is the API key stored?", None),
    ("rotate api keys", None),
    ("authenticate hmac", None),
    ("how do I authenticate with oauth2 tokens?", None),
    ("café", None),
    ("cafe", None),  # folding parity: both legs fold diacritics → same set
    ("running", None),
    ("runs", None),
    ("user_123@example.com", None),  # token-boundary divergence probe
    ("database migration", None),
    ("MIXED CASE lancedb", None),
    ("authenticate", Scope(project="proj-x")),  # scoped pushdown parity
]

OVERLAP_K = 5
# Gate floor: the mean Jaccard overlap must stay high — a regression that
# flips a tokenizer axis (stem/stop-words/folding) or the query grammar
# drops it below this.  Measured 2026-12-20 after the folding flip
# (ascii_folding=True): mean 0.9583 (11/12 queries at 1.000; the one miss
# is the remaining documented divergence — Lance splits "user_123" at the
# query level → 0.5).  Folding OFF measured 0.8750.  Floor set with margin.
OVERLAP_MIN_MEAN_JACCARD = 0.75


class _OverlapRow(typing.NamedTuple):
    query: str
    scope: str
    fts5_ids: tuple[str, ...]
    lance_ids: tuple[str, ...]
    jaccard: float


def _jaccard(a: set[str], b: set[str]) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def overlap_report(
    tmp_path: pathlib.Path,
) -> tuple[list[_OverlapRow], float]:
    """Run the fixture corpus through BOTH legs; return per-query rows + mean.

    FTS5 leg: sqlite (no extra needed), trigger-maintained on the same
    canonical DB.  Lance leg: the vector adapter's table + the native FTS
    adapter.  Same queries, same k, same scopes; overlap is the Jaccard
    of the two top-k memory_id sets (score magnitudes differ between
    engines by design — the legs are fused by rank, never by score).
    """
    db_path = str(tmp_path / "overlap.db")
    _create_schema(db_path)
    fts5 = FTS5Index(db_path)  # created before appends: triggers maintain it
    store = RelationalStore(db_path)
    try:
        _upsert_topics(store)
        for seed, (memory_id, project, topic_id, content) in enumerate(OVERLAP_DOCS, 1):
            _append(store, _make_memory(memory_id, project, topic_id, content, seed))
        vector = LanceDBIndex(db_path, dim=DIM)
        lexical = LanceLexicalIndex(db_path + ".lancedb")
        vector.add_overwrite_hook(lexical.on_table_overwritten)
        rows: list[_OverlapRow] = []
        try:
            for query, scope in OVERLAP_QUERIES:
                fts5_hits = asyncio.run(fts5.search(query, k=OVERLAP_K, scope=scope))
                lance_hits = asyncio.run(
                    lexical.search(query, k=OVERLAP_K, scope=scope)
                )
                fts_ids = {h.memory_id for h in fts5_hits}
                lance_ids = {h.memory_id for h in lance_hits}
                rows.append(
                    _OverlapRow(
                        query=query,
                        scope=scope.project or scope.topic or "-" if scope else "-",
                        fts5_ids=tuple(sorted(fts_ids)),
                        lance_ids=tuple(sorted(lance_ids)),
                        jaccard=_jaccard(fts_ids, lance_ids),
                    )
                )
        finally:
            lexical.close()
            vector.close()
        mean = sum(r.jaccard for r in rows) / len(rows)
        return rows, mean
    finally:
        store.close()
        fts5.close()


class TestFts5LanceOverlap:
    def test_topk_overlap_report(self, lance_installed, tmp_path) -> None:
        rows, mean = overlap_report(tmp_path)
        print(f"\n=== FTS5 ↔ Lance top-k overlap (k={OVERLAP_K}) ===")
        for row in rows:
            print(
                f"  q={row.query!r} scope={row.scope}\n"
                f"    fts5={row.fts5_ids}\n"
                f"    lance={row.lance_ids}\n"
                f"    jaccard={row.jaccard:.3f}"
            )
        print(f"  mean Jaccard@{OVERLAP_K}: {mean:.4f}")
        assert mean >= OVERLAP_MIN_MEAN_JACCARD, (
            f"mean top-k overlap {mean:.4f} fell below the gate "
            f"{OVERLAP_MIN_MEAN_JACCARD} — a tokenizer/grammar regression?"
        )

    def test_overlap_rows_nonempty_and_stable(self, lance_installed, tmp_path) -> None:
        rows, _ = overlap_report(tmp_path)
        assert len(rows) == len(OVERLAP_QUERIES)
        # Every query must produce at least one hit on BOTH legs.
        for row in rows:
            assert row.fts5_ids, f"FTS5 returned nothing for {row.query!r}"
            assert row.lance_ids, f"Lance returned nothing for {row.query!r}"
