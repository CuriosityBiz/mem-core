"""Tests for :mod:`eval.usefulness.qa_build` — the B2 corpus builder.

Gate of segment B2 (plan §5.1 M subset, §5.2 C subset, §5.5 record, §10 row
B2): the deterministic validators, the sampler, the recall pre-check seam and
the emitted files.  Every fixture store is a throwaway seeded through
``mem_core`` itself; no test touches the network or the live store.

Covered:

* :func:`sample_memories` keeps only public-repository, fact-bearing rows,
  drops credential-gate hits and short rows, and is deterministic per seed.
* :func:`pair_drop_reason` reports each validator by name — token-in-source,
  token-in-gold, token-in-question, gold-in-question, self-check — and passes
  a clean pair.
* :func:`stratum_for` maps rank <= 3 to the seeded stratum and a lower or
  absent rank to ``unreachable`` (never a widened k).
* :func:`store_mentions` is the §5.2 store-absence test.
* :class:`OllamaCloudGenerator` posts temperature 0, accounts usage, retries
  once on a transient status, and raises :class:`GenerationError` on an
  unusable body — all through an ``httpx.MockTransport``.
* :class:`LocalRecallProbe` ranks a seeded memory through the real
  ``LocalSearch`` path with the offline fake embedder.
* :func:`build_corpus` emits ``tasks.json`` and ``manifest.json`` with
  provenance (``source_memory_id``, ``recall_rank``, ``generator_model``),
  the stratum split, the drop tally and the run's generator cost.
* The CLI refuses to build without ``--allow-network`` (network opt-in).
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from eval.usefulness.qa_build import (
    C_SEEDS,
    DEFAULT_SEED,
    DEVIATIONS,
    DROP_EXCERPT_ANSWERS,
    DROP_GENERAL_KNOWLEDGE,
    DROP_GOLD_IN_QUESTION,
    DROP_MALFORMED,
    DROP_STORE_MENTIONS_GOLD,
    DROP_TOKEN_IN_QUESTION,
    DROP_TOKEN_NOT_IN_GOLD,
    DROP_TOKEN_NOT_IN_SOURCE,
    GENERATOR_MODEL,
    PINNED_CHECKOUT_REV,
    PROMPT_TEMPLATE,
    TASKS_SCHEMA,
    CSeed,
    GenerationError,
    HitView,
    LocalRecallProbe,
    MemoryRow,
    OllamaCloudGenerator,
    Pair,
    PinnedSourceError,
    TaskRecord,
    _extract_json_object,
    _pair_from_payload,
    build_corpus,
    load_memories,
    main,
    pair_drop_reason,
    rank_for,
    sample_memories,
    store_mentions,
    stratum_for,
    tasks_payload,
    write_outputs,
)
from eval.usefulness.store_sandbox import copy_live, fingerprint

from mem_core.embedding.fake_provider import FakeEmbedder
from mem_core.storer import Storer
from mem_core.types import Provenance, VerbatimRecord
from mem_core.wiring import build_store

DIM = 384

FACT_CONTENT = (
    "[decision] The B2 fixture store pins sqlite-vec==0.1.9 for the vector "
    "leg and keeps FTS5 as the lexical leg."
)


# ---------------------------------------------------------------------------
# Fixtures and stubs
# ---------------------------------------------------------------------------


def _row(
    memory_id: str,
    *,
    project: str = "mem-core",
    category: str = "decision",
    content: str = FACT_CONTENT,
) -> MemoryRow:
    """Build one :class:`MemoryRow` for the sampler tests."""
    return MemoryRow(
        memory_id=memory_id, project=project, category=category, content=content
    )


class StubGenerator:
    """A scripted generator: one pair per source label, no network."""

    def __init__(self, pairs: Mapping[str, Pair]) -> None:
        self._pairs = dict(pairs)
        self._stats_calls = 0
        self.excerpt_answer = False
        self.excerpt_calls: list[tuple[str, tuple[str, ...]]] = []

    @property
    def model(self) -> str:
        """Return the pinned generator id."""
        return GENERATOR_MODEL

    @property
    def temperature(self) -> float:
        """Return the pinned temperature."""
        return 0.0

    @property
    def stats(self) -> Any:
        """Return a stats object with the counters the manifest reads."""
        from eval.usefulness.qa_build import GenerationStats

        return GenerationStats(
            calls=self._stats_calls, prompt_tokens=1000, completion_tokens=200
        )

    async def generate_pair(self, source_text: str, *, source_label: str) -> Pair:
        """Return the scripted pair for *source_label*."""
        self._stats_calls += 1
        if source_label not in self._pairs:
            raise GenerationError(f"no scripted pair for {source_label}")
        return self._pairs[source_label]

    async def any_excerpt_answers(self, question: str, excerpts: Sequence[str]) -> bool:
        """Record the excerpts and return the scripted verdict."""
        self.excerpt_calls.append((question, tuple(excerpts)))
        return self.excerpt_answer

    async def aclose(self) -> None:
        """No client to close."""


class StubProbe:
    """A scripted recall probe: fixed hits per question."""

    def __init__(self, hits: Mapping[str, Sequence[HitView]]) -> None:
        self._hits = {key: tuple(value) for key, value in hits.items()}
        self.questions: list[str] = []

    @property
    def k(self) -> int:
        """Return the probe depth."""
        return 5

    @property
    def label(self) -> str:
        """Return the probe label recorded in manifests."""
        return "stub probe"

    async def hits(self, question: str) -> tuple[HitView, ...]:
        """Return the scripted hits for *question*."""
        self.questions.append(question)
        return self._hits.get(question, ())

    async def aclose(self) -> None:
        """Nothing held."""


class DictSource:
    """A pinned source backed by a dict of file texts."""

    def __init__(self, files: Mapping[str, str]) -> None:
        self._files = dict(files)

    @property
    def revision(self) -> str:
        """Return the pinned revision."""
        return PINNED_CHECKOUT_REV

    def read(self, path: str) -> str:
        """Return the file text, raising when the pin lacks it."""
        try:
            return self._files[path]
        except KeyError as exc:
            raise PinnedSourceError(path) from exc


class MissingSource:
    """A pinned source that never has a file."""

    @property
    def revision(self) -> str:
        """Return the pinned revision."""
        return PINNED_CHECKOUT_REV

    def read(self, path: str) -> str:
        """Always fail: the pin is incomplete."""
        raise PinnedSourceError(path)


def _seed_store(db_path: Path, texts: Sequence[str]) -> None:
    """Seed a searchable throwaway store through the real ingest path."""
    store, vec_idx, lex_idx = build_store(db_path, DIM)
    provider = FakeEmbedder(dim=DIM)
    try:
        records = [
            VerbatimRecord(
                id=f"fixture-{index}",
                content=text,
                provenance=Provenance(
                    source_uri=f"fixture://{index}", span=None, observed_at=None
                ),
                role="user",
                category="decision",
            )
            for index, text in enumerate(texts)
        ]
        storer = Storer(
            records, store, provider, project="mem-core", vector_index=vec_idx
        )
        asyncio.run(storer.ingest())
    finally:
        vec_idx.close()
        lex_idx.close()
        store.close()


@pytest.fixture(autouse=True)
def _fresh_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Reload settings per test so an inherited env cannot leak a preset."""
    monkeypatch.setattr("mem_core.config._settings", None, raising=False)
    yield
    monkeypatch.setattr("mem_core.config._settings", None, raising=False)


# ---------------------------------------------------------------------------
# Sampler
# ---------------------------------------------------------------------------


def test_sample_memories_keeps_public_fact_rows_and_counts_the_rest() -> None:
    rows = [
        _row("a" * 64),
        _row("b" * 64, project="loci", category="ops-fact"),
        _row("c" * 64, project="skymere"),
        _row("d" * 64, category="preference"),
        _row("e" * 64, content="[decision] short"),
        _row(
            "f" * 64,
            content="[ops-fact] token AKIAIOSFODNN7EXAMPLE is documented, "
            "but sk_live_abcdefghijklmnopqrstuv holds a memory back",
        ),
    ]
    sampled, stats = sample_memories(rows, limit=10, seed=DEFAULT_SEED)
    assert {row.memory_id for row in sampled} == {"a" * 64, "b" * 64}
    assert stats.total == 6
    assert stats.pool == 2
    assert stats.excluded_project == 1
    assert stats.excluded_category == 1
    assert stats.excluded_secret == 1
    assert stats.excluded_short == 1
    assert stats.sampled == 2


def test_sample_memories_is_deterministic_and_honours_the_limit() -> None:
    rows = [_row(f"{index:064x}") for index in range(12)]
    first, _ = sample_memories(rows, limit=5, seed="alpha")
    again, _ = sample_memories(list(reversed(rows)), limit=5, seed="alpha")
    other, _ = sample_memories(rows, limit=5, seed="beta")
    assert [row.memory_id for row in first] == [row.memory_id for row in again]
    assert len(first) == 5
    assert [row.memory_id for row in first] != [row.memory_id for row in other]


# ---------------------------------------------------------------------------
# Validators
# ---------------------------------------------------------------------------


def test_pair_drop_reason_names_every_validator() -> None:
    good = Pair(
        question="Which vector extension does the fixture store pin?",
        gold_answer="The fixture store pins sqlite-vec==0.1.9 for the vector leg.",
        id_token="sqlite-vec==0.1.9",
    )
    assert pair_drop_reason(good, FACT_CONTENT) is None
    assert pair_drop_reason(Pair("", "x", "y"), FACT_CONTENT) == DROP_MALFORMED
    assert (
        pair_drop_reason(
            Pair("Q about the pin?", "sqlite-vec==0.1.9 is pinned.", "not-in-store"),
            FACT_CONTENT,
        )
        == DROP_TOKEN_NOT_IN_SOURCE
    )
    assert (
        pair_drop_reason(
            Pair("Q about the pin?", "It is pinned.", "sqlite-vec==0.1.9"),
            FACT_CONTENT,
        )
        == DROP_TOKEN_NOT_IN_GOLD
    )
    assert (
        pair_drop_reason(
            Pair(
                "Which version of sqlite-vec==0.1.9 is pinned?",
                "sqlite-vec==0.1.9 is pinned.",
                "sqlite-vec==0.1.9",
            ),
            FACT_CONTENT,
        )
        == DROP_TOKEN_IN_QUESTION
    )
    assert (
        pair_drop_reason(
            Pair(
                "Does the fixture store pin sqlite-vec==0.1.9 for the vector leg?",
                "The fixture store pins sqlite-vec==0.1.9 for the vector leg.",
                "sqlite-vec==0.1.9",
            ),
            FACT_CONTENT,
        )
        == DROP_TOKEN_IN_QUESTION
    )
    assert (
        pair_drop_reason(
            Pair(
                "Is it true the fixture store pins sqlite-vec==0.1.9 for the "
                "vector leg?",
                "The fixture store pins sqlite-vec==0.1.9 for the vector leg.",
                "sqlite-vec==0.1.9",
            ),
            "Some other text that carries no token 0.1.9.",
        )
        == DROP_TOKEN_NOT_IN_SOURCE
    )
    assert (
        pair_drop_reason(
            Pair(
                "Which version is pinned?",
                "The fixture pins sqlite-vec==0.1.9 for the vector leg.",
                "sqlite-vec==0.1.9",
                general_knowledge_only=True,
            ),
            FACT_CONTENT,
        )
        == DROP_GENERAL_KNOWLEDGE
    )


def test_pair_drop_reason_catches_a_gold_answer_in_the_question() -> None:
    gold = "The fixture store pins sqlite-vec==0.1.9 for its vector leg."
    pair = Pair(
        question="Is it true the fixture store pins for its vector leg?",
        gold_answer=gold,
        id_token="sqlite-vec==0.1.9",
    )
    assert pair_drop_reason(pair, FACT_CONTENT) == DROP_GOLD_IN_QUESTION


def test_stratum_and_rank_helpers() -> None:
    hits = (
        HitView(memory_id="a", rank=1, excerpt="x"),
        HitView(memory_id="b", rank=4, excerpt="y"),
    )
    assert rank_for(hits, "b") == 4
    assert rank_for(hits, "z") is None
    assert stratum_for(1) == "seeded"
    assert stratum_for(3) == "seeded"
    assert stratum_for(4) == "unreachable"
    assert stratum_for(None) == "unreachable"
    assert store_mentions(["excerpt holds SQLITE-VEC==0.1.9"], "sqlite-vec==0.1.9")
    assert not store_mentions(["nothing here"], "sqlite-vec==0.1.9")
    assert not store_mentions(["nothing here"], "   ")


# ---------------------------------------------------------------------------
# Generator (mock transport, no network)
# ---------------------------------------------------------------------------


def _completion(content: str, *, prompt_tokens: int = 120) -> dict[str, Any]:
    """Return one OpenAI-compatible chat-completion payload."""
    return {
        "choices": [{"message": {"content": content}}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 40,
            "prompt_tokens_details": {"cached_tokens": 20},
        },
    }


def test_generator_posts_temperature_zero_and_accounts_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("B2_TEST_KEY", "secret-value")
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        body = json.dumps(
            {
                "question": "Which vector extension is pinned?",
                "gold_answer": "sqlite-vec==0.1.9 is pinned.",
                "id_token": "sqlite-vec==0.1.9",
                "general_knowledge_only": False,
            }
        )
        return httpx.Response(200, json=_completion(body))

    generator = OllamaCloudGenerator(
        api_key_env="B2_TEST_KEY", transport=httpx.MockTransport(handler)
    )

    async def run() -> Pair:
        try:
            return await generator.generate_pair(
                FACT_CONTENT, source_label="m:" + "a" * 64
            )
        finally:
            await generator.aclose()

    pair = asyncio.run(run())
    assert pair.id_token == "sqlite-vec==0.1.9"
    assert pair.general_knowledge_only is False
    assert seen[0]["temperature"] == 0
    assert seen[0]["model"] == "glm-5.4"
    assert "sqlite-vec==0.1.9" in seen[0]["messages"][0]["content"]
    assert generator.stats.calls == 1
    assert generator.stats.prompt_tokens == 120
    assert generator.stats.completion_tokens == 40
    assert generator.stats.cached_tokens == 20
    assert generator.model == GENERATOR_MODEL
    assert generator.temperature == 0.0


def test_generator_retries_once_on_a_transient_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("B2_TEST_KEY", "secret-value")
    statuses = [429, 200]

    def handler(request: httpx.Request) -> httpx.Response:
        status = statuses.pop(0)
        if status != 200:
            return httpx.Response(status, json={"error": "slow down"})
        body = json.dumps(
            {
                "question": "Q?",
                "gold_answer": "sqlite-vec==0.1.9 is pinned.",
                "id_token": "sqlite-vec==0.1.9",
            }
        )
        return httpx.Response(200, json=_completion(body))

    generator = OllamaCloudGenerator(
        api_key_env="B2_TEST_KEY", transport=httpx.MockTransport(handler)
    )

    async def run() -> Pair:
        try:
            return await generator.generate_pair("x", source_label="m:x")
        finally:
            await generator.aclose()

    pair = asyncio.run(run())
    assert pair.id_token == "sqlite-vec==0.1.9"
    assert statuses == []


def test_generator_raises_on_an_unusable_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("B2_TEST_KEY", "secret-value")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_completion("no json here at all"))

    generator = OllamaCloudGenerator(
        api_key_env="B2_TEST_KEY", transport=httpx.MockTransport(handler)
    )

    async def run() -> None:
        try:
            await generator.generate_pair("x", source_label="m:x")
        finally:
            await generator.aclose()

    with pytest.raises(GenerationError):
        asyncio.run(run())


def test_generator_without_a_key_is_a_generation_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("B2_TEST_KEY", raising=False)
    generator = OllamaCloudGenerator(api_key_env="B2_TEST_KEY")

    async def run() -> None:
        await generator.generate_pair("x", source_label="m:x")

    with pytest.raises(GenerationError):
        asyncio.run(run())


def test_extract_json_object_and_payload_parsing() -> None:
    assert _extract_json_object('prose {"a": 1} tail') == {"a": 1}
    assert _extract_json_object('```json\n{"a": {"b": 2}}\n```') == {"a": {"b": 2}}
    with pytest.raises(GenerationError):
        _extract_json_object("no braces")
    pair = _pair_from_payload(
        {
            "question": " Q? ",
            "gold_answer": "A.",
            "id_token": "tok",
            "general_knowledge_only": "true",
        }
    )
    assert pair.question == "Q?"
    assert pair.general_knowledge_only is True
    with pytest.raises(GenerationError):
        _pair_from_payload({"question": "Q?"})


def test_excerpt_audit_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("B2_TEST_KEY", "secret-value")
    answers = {"any_excerpt_answers": False}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_completion(json.dumps(answers)))

    generator = OllamaCloudGenerator(
        api_key_env="B2_TEST_KEY", transport=httpx.MockTransport(handler)
    )

    async def run() -> tuple[bool, bool, bool]:
        try:
            empty = await generator.any_excerpt_answers("Q?", [])
            no = await generator.any_excerpt_answers("Q?", ["e1", "e2"])
            answers.clear()
            missing = await generator.any_excerpt_answers("Q?", ["e1"])
            return empty, no, missing
        finally:
            await generator.aclose()

    assert asyncio.run(run()) == (False, False, True)


# ---------------------------------------------------------------------------
# Recall probe (real LocalSearch, offline fake embedder)
# ---------------------------------------------------------------------------


def test_local_recall_probe_ranks_the_seeded_memory(tmp_path: Path) -> None:
    db = tmp_path / "probe.db"
    _seed_store(db, [FACT_CONTENT])
    probe = LocalRecallProbe(db, k=5, provider="fake")

    async def run() -> tuple[HitView, ...]:
        try:
            return await probe.hits("Which vector extension does the store pin?")
        finally:
            await probe.aclose()

    hits = asyncio.run(run())
    assert hits, "the seeded memory must be retrievable"
    assert hits[0].rank == 1
    assert "sqlite-vec" in hits[0].excerpt
    assert probe.k == 5
    assert "LocalSearch" in probe.label


# ---------------------------------------------------------------------------
# build_corpus: M and C end to end, scripted generator
# ---------------------------------------------------------------------------


M_MEMORY_ID = "a" * 64


def _m_pair() -> Pair:
    """Return the scripted M pair for the fixture memory."""
    return Pair(
        question="Which vector extension version does the fixture store pin?",
        gold_answer="The fixture store pins sqlite-vec==0.1.9 for its vector leg.",
        id_token="sqlite-vec==0.1.9",
    )


def _c_seeds() -> tuple[CSeed, ...]:
    """Return two C seeds the fixture pinned files carry."""
    return (
        CSeed("fixture-pin", "pyproject.toml", 'name = "mem-core"', "name"),
        CSeed("fixture-version", "pyproject.toml", 'version = "0.1.0"', "version"),
        CSeed("fixture-missing", "pyproject.toml", "needle-absent", "absent"),
    )


C_FILES = {
    "pyproject.toml": (
        '[project]\nname = "mem-core"\nversion = "0.1.0"\nrequires-python = ">=3.14"\n'
    )
}


def _c_pair(source_text: str) -> Pair:
    """Return a C pair anchored on the line the generator received."""
    token = "0.1.0" if "0.1.0" in source_text else "mem-core"
    return Pair(
        question=(
            "Which version does the public mem-core package declare?"
            if token == "0.1.0"
            else "What is the distribution name of the public package?"
        ),
        gold_answer=f"The pinned checkout declares {token}.",
        id_token=token,
    )


def test_build_corpus_emits_tasks_and_manifest(tmp_path: Path) -> None:
    live = tmp_path / "live.db"
    _seed_store(live, [FACT_CONTENT])
    row_id = load_memories(live)[0].memory_id

    pairs = {
        f"m:{row_id}": _m_pair(),
        "c:fixture-pin": _c_pair('name = "mem-core"'),
        "c:fixture-version": _c_pair('version = "0.1.0"'),
        "c:fixture-missing": _c_pair("whatever"),
    }
    generator = StubGenerator(pairs)
    probe = StubProbe(
        {
            _m_pair().question: (
                HitView(memory_id=row_id, rank=2, excerpt=FACT_CONTENT),
            ),
            pairs["c:fixture-pin"].question: (
                HitView(memory_id="x", rank=1, excerpt="unrelated memory"),
            ),
            pairs["c:fixture-version"].question: (
                HitView(memory_id="y", rank=1, excerpt="unrelated memory"),
            ),
        }
    )

    result = asyncio.run(
        build_corpus(
            live_db=live,
            out_dir=tmp_path / "out",
            generator=generator,
            source=DictSource(C_FILES),
            m_tasks=1,
            c_tasks=3,
            provider="fake",
            recall_probe=probe,
            c_seeds=_c_seeds(),
        )
    )

    subset_ids = [task.task_id for task in result.tasks]
    assert subset_ids[0].startswith("m-01-")
    assert [task.subset for task in result.tasks] == ["m", "c", "c"]
    m_task = result.tasks[0]
    assert m_task.source_memory_id == row_id
    assert m_task.recall_rank == 2
    assert m_task.provenance["stratum"] == "seeded"
    assert m_task.provenance["project"] == "mem-core"
    assert m_task.generator_model == GENERATOR_MODEL
    assert m_task.audit == {"by": None, "at": None, "verdict": None}
    assert result.tasks[1].provenance["checkout_path"] == "pyproject.toml"
    assert result.tasks[1].provenance["checkout_rev"] == PINNED_CHECKOUT_REV
    assert result.tasks[1].recall_rank is None

    payload = json.loads(result.tasks_path.read_text(encoding="utf-8"))
    assert payload["schema"] == TASKS_SCHEMA
    assert payload["prompt_template"] == PROMPT_TEMPLATE
    assert payload["counts"] == {"m": 1, "c": 2}

    manifest = result.manifest
    assert manifest["task_count"] == 3
    assert manifest["per_subset"]["m"] == {"tasks": 1, "strata": {"seeded": 1}}
    assert manifest["per_subset"]["c"]["tasks"] == 2
    assert manifest["generator"]["model"] == GENERATOR_MODEL
    assert manifest["generator"]["cost"]["usd"] > 0
    assert manifest["source"]["sandbox_fingerprint"]["row_count"] == 1
    assert manifest["dropped"]["needle_missing"] == 1
    assert manifest["deviations"] == list(DEVIATIONS)
    assert manifest["tasks_sha256"]
    assert json.loads(result.manifest_path.read_text(encoding="utf-8")) == manifest


def test_build_corpus_unreachable_stratum_and_c_store_absence(tmp_path: Path) -> None:
    live = tmp_path / "live.db"
    _seed_store(live, [FACT_CONTENT])
    row_id = load_memories(live)[0].memory_id

    m_pair = _m_pair()
    c_pair = _c_pair('version = "0.1.0"')
    generator = StubGenerator({f"m:{row_id}": m_pair, "c:fixture-version": c_pair})
    probe = StubProbe(
        {
            m_pair.question: (HitView(memory_id="other", rank=1, excerpt="x"),),
            c_pair.question: (
                HitView(memory_id="z", rank=1, excerpt="the store says 0.1.0"),
            ),
        }
    )

    result = asyncio.run(
        build_corpus(
            live_db=live,
            out_dir=tmp_path / "out",
            generator=generator,
            source=DictSource(C_FILES),
            m_tasks=1,
            c_tasks=1,
            provider="fake",
            recall_probe=probe,
            c_seeds=(
                CSeed("fixture-version", "pyproject.toml", 'version = "0.1.0"', "v"),
            ),
        )
    )
    assert [task.subset for task in result.tasks] == ["m"]
    assert result.tasks[0].recall_rank is None
    assert result.tasks[0].provenance["stratum"] == "unreachable"
    assert result.manifest["dropped"][DROP_STORE_MENTIONS_GOLD] == 1


def test_build_corpus_drops_a_c_pair_an_excerpt_answers(tmp_path: Path) -> None:
    live = tmp_path / "live.db"
    _seed_store(live, [FACT_CONTENT])
    c_pair = _c_pair('version = "0.1.0"')
    generator = StubGenerator({"c:fixture-version": c_pair})
    generator.excerpt_answer = True
    probe = StubProbe(
        {c_pair.question: (HitView(memory_id="z", rank=1, excerpt="plain text"),)}
    )

    result = asyncio.run(
        build_corpus(
            live_db=live,
            out_dir=tmp_path / "out",
            generator=generator,
            source=DictSource(C_FILES),
            m_tasks=0,
            c_tasks=1,
            provider="fake",
            recall_probe=probe,
            c_seeds=(
                CSeed("fixture-version", "pyproject.toml", 'version = "0.1.0"', "v"),
            ),
        )
    )
    assert result.tasks == ()
    assert result.manifest["dropped"][DROP_EXCERPT_ANSWERS] == 1
    assert generator.excerpt_calls


def test_build_corpus_counts_generator_and_source_failures(tmp_path: Path) -> None:
    live = tmp_path / "live.db"
    _seed_store(live, [FACT_CONTENT])

    generator = StubGenerator({})
    probe = StubProbe({})
    result = asyncio.run(
        build_corpus(
            live_db=live,
            out_dir=tmp_path / "out",
            generator=generator,
            source=MissingSource(),
            m_tasks=1,
            c_tasks=1,
            provider="fake",
            recall_probe=probe,
            c_seeds=(CSeed("gone", "pyproject.toml", "x", "x"),),
        )
    )
    assert result.tasks == ()
    assert result.manifest["dropped"]["generator_error"] == 1
    assert result.manifest["dropped"]["source_missing"] == 1


# ---------------------------------------------------------------------------
# Output writing and CLI
# ---------------------------------------------------------------------------


def test_write_outputs_and_payload_round_trip(tmp_path: Path) -> None:
    task = TaskRecord(
        task_id="m-01-abcdef12",
        subset="m",
        question="Q?",
        gold_answer="A.",
        id_token="tok",
        source_memory_id="a" * 64,
        recall_rank=1,
        generator_model=GENERATOR_MODEL,
    )
    tasks_path, manifest_path = write_outputs(
        out_dir=tmp_path / "nested" / "dir",
        tasks=[task],
        manifest={"task_count": 1},
    )
    assert json.loads(tasks_path.read_text(encoding="utf-8")) == tasks_payload([task])
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == {"task_count": 1}


def test_cli_requires_the_network_opt_in(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["build", "--live-db", str(tmp_path / "live.db")])
    assert code == 2
    assert "network opt-in" in capsys.readouterr().err


def test_cli_requires_an_api_key(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("B2_TEST_KEY", raising=False)
    code = main(
        [
            "build",
            "--live-db",
            str(tmp_path / "live.db"),
            "--allow-network",
            "--api-key-env",
            "B2_TEST_KEY",
        ]
    )
    assert code == 2
    assert "no API key" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# C seed table and pinned source
# ---------------------------------------------------------------------------


def test_c_seed_table_shape() -> None:
    ids = [seed.seed_id for seed in C_SEEDS]
    assert len(ids) == len(set(ids))
    assert len(C_SEEDS) >= 10
    assert all(seed.path.endswith((".toml", ".py")) for seed in C_SEEDS)


def test_load_memories_reads_a_copied_store(tmp_path: Path) -> None:
    live = tmp_path / "live.db"
    _seed_store(live, [FACT_CONTENT])
    sandbox = copy_live(live, tmp_path / "sandbox")
    rows = load_memories(sandbox)
    assert len(rows) == 1
    assert rows[0].content == FACT_CONTENT
    assert rows[0].category == "decision"
    assert fingerprint(sandbox).row_count == 1
    assert os.path.exists(sandbox)


def test_git_pinned_source_reads_the_pin(tmp_path: Path) -> None:
    from eval.usefulness.qa_build import GitPinnedSource

    source = GitPinnedSource(Path(__file__).resolve().parents[2], PINNED_CHECKOUT_REV)
    text = source.read("pyproject.toml")
    assert 'name = "mem-core"' in text
    assert source.revision == PINNED_CHECKOUT_REV
    with pytest.raises(PinnedSourceError):
        source.read("no/such/file.txt")
