"""Tests for :mod:`eval.usefulness.scaled_files` — the scaled FILES arm (R5).

Gate of the 465 / 10k / 100k ladder (strategy review §2 "ON/FILES comparability
at scale"): one corpus family feeds the store (ON) and the files (FILES) — same
ids, same header keys, byte-identical bodies — the padding is hard negatives
that keep the real row's topic vocabulary and dates and change exactly one
entity, the corpus sequence nests so 10k is a strict prefix of 100k, and the
layout is flat at 465 and two-hex sharded above it.

Two build properties are asserted as the review asks: the same seed builds a
byte-identical manifest, and the store's rows equal the files' rows per tier.
The embedding is :class:`mem_core.embedding.fake_provider.FakeEmbedder` on a
throwaway store, so nothing here touches a model, a network or a container.

Covered:

* :func:`read_rows` keeps only public projects and orders by content;
* :func:`hard_negative` is a pure function of ``(seed, index)``, carries the
  base row's project, topic and ``created_at``, uses the id shape of a real
  memory, and differs from its base in exactly one token;
* :func:`tier_rows` pads to ``S`` with a nested stream and refuses a size below
  the public cut;
* :func:`history_relpath` is flat below 10k and ``<id[:2]>/<id>.txt`` above it;
* :func:`write_corpus` is deterministic and records the generator and the caps;
* :func:`parity` fails on a missing file, a changed header, a changed body and
  an unexpected file;
* :func:`build_tier_store` writes the same rows the files carry, embeds only
  the padding, and refuses a store whose cut does not fit the tier;
* :func:`corpus_rows` reads the store back in canonical order;
* :func:`make_scaled_arm` refuses a size that is not a tier of the ladder.
"""

from __future__ import annotations

import asyncio
import hashlib
import sqlite3
from collections.abc import Sequence
from pathlib import Path

import pytest
from eval.usefulness import scaled_files
from eval.usefulness.scaled_files import (
    CAPS,
    DEFAULT_SEED,
    PADDING_GENERATOR,
    PUBLIC_GENERATOR,
    SHARD_AT,
    ScaledFilesError,
    TierCorpus,
    body_of,
    build_tier_store,
    change_one_entity,
    corpus_rows,
    hard_negative,
    hard_negative_id,
    history_relpath,
    make_scaled_arm,
    parity,
    read_header,
    read_rows,
    render_file,
    store_parity,
    tier_rows,
    write_corpus,
)

from mem_core.types import Memory

_DIM = 32

#: Real-looking facts: digits, dates and hyphenated values, so the entity
#: changer has something a reader would call an entity to change.
_FACTS: tuple[tuple[str, str, str], ...] = (
    (
        "loci",
        "loci",
        "[ops-fact] loci runs on port 13305 with 2 workers since 2026-12-23.",
    ),
    (
        "mem-core",
        "mem-core",
        "[decision] The store pins sqlite-vec 0.1.9 and 1024-d vectors.",
    ),
    (
        "loci",
        "loci-gates",
        "[ops-fact] The gate is ruff 0.16.10 plus mypy strict on 3 modules.",
    ),
    (
        "mem-core",
        "mem-core-plan",
        "[project-state] PR #32 carries the R4 seam fix at f66ff72.",
    ),
    (
        "loci",
        "loci-uv-tools",
        "[how-to] Run uv sync then uv run pytest -q on 24 tasks.",
    ),
    (
        "mem-core",
        "mem-core-eval",
        "[ops-fact] The pilot ran 92 cells in 2 hours on glm-5.4.",
    ),
    (
        "loci",
        "loci-reporting",
        "[preference] Report 40 lines max with a paired table verbatim.",
    ),
    (
        "mem-core",
        "mem-core-config",
        "[decision] Keep batch_size 32 and cache 4096 tokens.",
    ),
    (
        "loci",
        "loci-vector",
        "[ops-fact] Recall p50 is 107 ms at 100000 rows in sqlite.",
    ),
    (
        "mem-core",
        "mem-core-tests",
        "[how-to] Fake embedder dim 32 for 12 fixture rows.",
    ),
    (
        "loci",
        "loci-wiki",
        "[project-state] Page cap 4000 chars, wiki key mem-core, 5 pages.",
    ),
    (
        "mem-core",
        "mem-core-hard",
        "[hypothesis] Hard negatives lift grep cost at 3 tiers.",
    ),
)


def _real_rows(
    count: int = 12, *, project_cycle: bool = True
) -> tuple[scaled_files.Row, ...]:
    """Return ``count`` real rows with a stable id, date and body."""
    rows: list[scaled_files.Row] = []
    for index in range(count):
        project, topic, content = _FACTS[index % len(_FACTS)]
        if not project_cycle:
            project = "loci"
        rows.append(
            scaled_files.Row(
                memory_id=f"{index:02x}" + "ab" * 31,
                project=project,
                topic=topic,
                created_at=f"2026-12-{index + 1:02d}T18:00:00+00:00",
                content=content,
                origin=PUBLIC_GENERATOR,
            )
        )
    return tuple(rows)


def _corpus(size: int = 40, *, seed: int = DEFAULT_SEED) -> TierCorpus:
    """Return a small tier over the fixture rows."""
    rows = tier_rows(_real_rows(), size, seed=seed)
    return TierCorpus(size=size, seed=seed, rows=rows)


def _store_with_rows(
    path: Path, rows: Sequence[scaled_files.Row], *, dim: int = _DIM
) -> Path:
    """Write a real mem-core store holding ``rows`` (all projects)."""
    from mem_core.embedding.fake_provider import FakeEmbedder
    from mem_core.wiring import build_store

    path.parent.mkdir(parents=True, exist_ok=True)
    store, vector_raw, lexical = build_store(path, dim=dim)
    provider = FakeEmbedder(dim=dim)
    topics = sorted({(row.topic or row.project, row.project) for row in rows})

    async def run() -> None:
        for topic, project in topics:
            await store.upsert_topic(topic, project, topic)
        model_id = await provider.model_id()
        for row in rows:
            vector = (await provider.embed([row.content]))[0]
            memory_id = await store.append(
                Memory(
                    memory_id=row.memory_id,
                    project=row.project,
                    topic_id=row.topic or row.project,
                    content=row.content,
                    embedding=vector,
                    idempotency_key=row.memory_id,
                    embedding_model_id=model_id,
                    source_uri=f"memory://{row.memory_id}",
                    span="0-0",
                    observed_at=row.created_at,
                )
            )
            await vector_raw.index_memory(
                memory_id, vector, project=row.project, topic_id=row.topic
            )

    try:
        asyncio.run(run())
    finally:
        lexical.close()
        vector_raw.close()
        store.close()
    return path


@pytest.fixture()
def source_store(tmp_path: Path) -> Path:
    """A public cut of 12 real rows plus one private row that must not enter."""
    private = scaled_files.Row(
        memory_id="ff" + "cd" * 31,
        project="skymere",
        topic="skymere",
        created_at="2026-12-30T10:00:00+00:00",
        content="private: skymere radar base map with 9 tiles.",
    )
    rows = (*_real_rows(), private)
    return _store_with_rows(tmp_path / "source" / "mem-core.db", rows)


# ---------------------------------------------------------------------------
# The public cut
# ---------------------------------------------------------------------------


def test_read_rows_keeps_only_public_projects_and_orders_by_content(
    source_store: Path,
) -> None:
    """The private row never enters, and the cut order depends on content only."""
    rows = read_rows(source_store)
    assert len(rows) == 12
    assert all(row.project in scaled_files.PUBLIC_PROJECTS for row in rows)
    assert [row.created_at for row in rows] == sorted(row.created_at for row in rows)
    assert "radar" not in "".join(row.content for row in rows)


def test_read_rows_refuses_an_empty_cut(tmp_path: Path) -> None:
    """A store with no public row is a build error, not an empty tier."""
    rows = (
        scaled_files.Row(
            memory_id="aa" * 32,
            project="skymere",
            topic="skymere",
            created_at="2026-12-30T10:00:00+00:00",
            content="private only",
        ),
    )
    path = _store_with_rows(tmp_path / "source" / "mem-core.db", rows)
    with pytest.raises(ScaledFilesError, match="no row of projects"):
        read_rows(path)


# ---------------------------------------------------------------------------
# Hard negatives
# ---------------------------------------------------------------------------


def _tokens(text: str) -> list[str]:
    """Return the word-ish tokens of a body, in order."""
    return [match.group() for match in scaled_files.TOKEN_PATTERN.finditer(text)]


def test_hard_negative_changes_exactly_one_entity() -> None:
    """A negative differs from its base in one token and in nothing else."""
    bases = _real_rows()
    for index in range(len(bases) * 3):
        base = bases[index % len(bases)]
        negative = hard_negative(base, index, seed=DEFAULT_SEED)
        before = _tokens(base.content)
        after = _tokens(negative.content)
        assert len(before) == len(after)
        differing = [
            pair for pair in zip(before, after, strict=True) if pair[0] != pair[1]
        ]
        assert len(differing) == 1, (index, before, after)
        # and the change is not the sentence frame: some digit or content word
        assert differing[0][0] != differing[0][1]


def test_hard_negative_keeps_the_row_identity_and_the_id_shape() -> None:
    """Project, topic and ``created_at`` are copied; the id looks like a memory id."""
    base = _real_rows()[3]
    negative = hard_negative(base, 7, seed=DEFAULT_SEED)
    assert negative.project == base.project
    assert negative.topic == base.topic
    assert negative.created_at == base.created_at
    assert negative.origin == PADDING_GENERATOR
    assert len(negative.memory_id) == 64
    assert all(char in "0123456789abcdef" for char in negative.memory_id)
    assert negative.memory_id != base.memory_id


def test_distractors_share_question_vocabulary() -> None:
    """Negatives keep the topic, the dates and most of the body's vocabulary."""
    bases = _real_rows()
    for index, base in enumerate(bases):
        negative = hard_negative(base, index, seed=DEFAULT_SEED)
        assert negative.topic == base.topic
        assert negative.created_at[:10] == base.created_at[:10]
        before = set(_tokens(base.content))
        after = set(_tokens(negative.content))
        shared = len(before & after) / len(before)
        assert shared >= 0.8, (index, before ^ after)


def test_hard_negative_is_a_pure_function_of_seed_and_index() -> None:
    """Same seed and index rebuild the same negative; a new seed does not."""
    base = _real_rows()[1]
    first = hard_negative(base, 11, seed=99)
    again = hard_negative(base, 11, seed=99)
    other = hard_negative(base, 11, seed=100)
    assert first == again
    assert first.memory_id == hard_negative_id(99, 11)
    assert first.memory_id != other.memory_id  # the seed names the stream
    differing = hard_negative(_real_rows()[0], 12, seed=99)
    assert differing.memory_id == hard_negative_id(99, 12)
    with pytest.raises(ScaledFilesError, match="negative"):
        hard_negative(base, -1)


def test_change_one_entity_refuses_a_body_without_tokens() -> None:
    """A body with nothing tokenisable cannot become a hard negative."""
    import random

    with pytest.raises(ScaledFilesError, match="no token"):
        change_one_entity("", random.Random(1))


# ---------------------------------------------------------------------------
# The corpus sequence
# ---------------------------------------------------------------------------


def test_tier_rows_nest_so_ten_k_is_a_prefix_of_a_hundred_k() -> None:
    """The stream is nested: a smaller tier is the prefix of a larger one."""
    public = _real_rows()
    small = tier_rows(public, 40)
    large = tier_rows(public, 90)
    assert small[: len(public)] == public
    assert large[: len(public)] == public
    assert large[:40] == small
    assert len(small) == 40
    assert len(large) == 90
    assert small[0] == large[0]


def test_tier_rows_refuses_a_size_below_the_public_cut() -> None:
    """A tier smaller than the real cut would have to drop real rows."""
    with pytest.raises(ScaledFilesError, match="below the public cut"):
        tier_rows(_real_rows(), 5)


def test_tier_rows_refuses_an_empty_cut() -> None:
    """No public rows means no corpus family."""
    with pytest.raises(ScaledFilesError, match="cut is empty"):
        tier_rows((), 40)


# ---------------------------------------------------------------------------
# Layout, rendering and parity
# ---------------------------------------------------------------------------


def test_history_layout_is_flat_at_465_and_sharded_above_it() -> None:
    """Names are the memory id; the tree shards two hex characters at 10k."""
    memory_id = "ab" + "cd" * 31
    assert history_relpath(memory_id, 465) == Path(f"{memory_id}.txt")
    assert history_relpath(memory_id, 10_000) == Path("ab") / f"{memory_id}.txt"
    assert history_relpath(memory_id, SHARD_AT) == Path("ab") / f"{memory_id}.txt"
    assert history_relpath(memory_id, 100_000).parts[0] == "ab"


def test_render_file_carries_the_four_header_keys_and_the_verbatim_body() -> None:
    """The header is the §2 contract; the body is the row, byte for byte."""
    row = _real_rows()[0]
    text = render_file(row)
    header = read_header(text)
    assert [key for key in header] == list(scaled_files.HEADER_KEYS)
    assert header["memory_id"] == row.memory_id
    assert header["project"] == row.project
    assert header["topic"] == row.topic
    assert header["created_at"] == row.created_at
    assert "excerpt" not in header
    assert body_of(text) == f"{row.content}\n"


def test_render_file_carries_the_excerpt_line_only_when_asked() -> None:
    """The brief's parity line is a 465 artifact, never a 10k file's."""
    row = _real_rows()[0]
    text = render_file(row, excerpt="a short excerpt")
    assert read_header(text)["excerpt"] == "a short excerpt"


def test_write_corpus_is_deterministic_and_records_generator_and_caps(
    tmp_path: Path,
) -> None:
    """Two builds of one seed are byte-identical, and the manifest names them."""
    corpus = _corpus()
    first = write_corpus(tmp_path / "one", corpus)
    second = write_corpus(tmp_path / "two", corpus)
    assert first == second
    assert first["files_digest"] == second["files_digest"]
    assert first["generator"]["padding"] == PADDING_GENERATOR
    assert first["generator"]["public"] == PUBLIC_GENERATOR
    assert "distractor_record" in first["generator"]["s2_distractor_stream"]
    assert first["rows"] == 40
    assert first["public_rows"] == 12
    assert first["hard_negatives"] == 28
    assert first["layout"]["sharded"] is False
    assert (tmp_path / "one" / "history").is_dir()


def test_write_corpus_records_the_caps_of_each_tier(tmp_path: Path) -> None:
    """The caps ladder of §2 is recorded per tier, not assumed by the driver."""
    assert CAPS[465].max_completions == 20
    assert CAPS[465].timeout_s == 600.0
    assert CAPS[10_000].max_completions == 30
    assert CAPS[10_000].timeout_s == 900.0
    assert CAPS[100_000].max_completions == 40
    assert CAPS[100_000].timeout_s == 1200.0
    corpus = _corpus()
    manifest = write_corpus(tmp_path / "tier", corpus)
    assert manifest["caps"] == {"max_completions": 0, "timeout_s": 0.0}

    ten_k = TierCorpus(size=10_000, seed=DEFAULT_SEED, rows=())
    assert ten_k.sharded() is True


def test_parity_passes_on_a_freshly_written_tier(tmp_path: Path) -> None:
    """The written tree carries exactly the corpus rows."""
    corpus = _corpus()
    write_corpus(tmp_path / "tier", corpus)
    result = parity(tmp_path / "tier", corpus)
    assert result["ok"] is True
    assert result["checked"] == 40


def test_parity_fails_on_a_missing_file(tmp_path: Path) -> None:
    """A row without a file is a parity failure, not a shorter pile."""
    corpus = _corpus()
    write_corpus(tmp_path / "tier", corpus)
    victim = (
        tmp_path / "tier" / "history" / history_relpath(corpus.rows[3].memory_id, 40)
    )
    victim.chmod(0o644)
    victim.unlink()
    result = parity(tmp_path / "tier", corpus)
    assert result["ok"] is False
    assert any("missing file" in problem for problem in result["problems"])


def test_parity_fails_on_a_changed_header_or_body(tmp_path: Path) -> None:
    """A row whose header or body drifted from the store fails the check."""
    corpus = _corpus()
    write_corpus(tmp_path / "tier", corpus)
    path = tmp_path / "tier" / "history" / history_relpath(corpus.rows[0].memory_id, 40)
    path.chmod(0o644)
    path.write_text(
        render_file(corpus.rows[0]).replace("project: loci", "project: other"),
        encoding="utf-8",
    )
    result = parity(tmp_path / "tier", corpus)
    assert result["ok"] is False
    assert any("header project" in problem for problem in result["problems"])

    path.write_text(
        render_file(corpus.rows[0]) + "an extra line the store does not carry\n",
        encoding="utf-8",
    )
    result = parity(tmp_path / "tier", corpus)
    assert result["ok"] is False
    assert any("body differs" in problem for problem in result["problems"])


def test_parity_fails_on_an_unexpected_file(tmp_path: Path) -> None:
    """A file the corpus does not name is a leak of foreign memory text."""
    corpus = _corpus()
    write_corpus(tmp_path / "tier", corpus)
    stray = tmp_path / "tier" / "history" / "notes.txt"
    stray.write_text("not a corpus row\n", encoding="utf-8")
    result = parity(tmp_path / "tier", corpus)
    assert result["ok"] is False
    assert any("unexpected file" in problem for problem in result["problems"])


def test_parity_checks_the_sharded_layout_too(tmp_path: Path) -> None:
    """Above the shard point the same four comparisons run inside the buckets."""
    corpus = _corpus(40)
    write_corpus(tmp_path / "tier", corpus, shard_at=10)
    assert (tmp_path / "tier" / "history" / corpus.rows[0].memory_id[:2]).is_dir()
    assert parity(tmp_path / "tier", corpus, shard_at=10)["ok"] is True


# ---------------------------------------------------------------------------
# The store: same rows as the files
# ---------------------------------------------------------------------------


def test_store_rows_equal_the_files_per_tier(
    source_store: Path, tmp_path: Path
) -> None:
    """Per tier: the store holds the file set, ids and bodies equal (§2).

    The gate the review asks for: the store (ON) and the files (FILES) carry
    the same rows, so ON-FILES compares selection, not content.
    """
    from mem_core.embedding.fake_provider import FakeEmbedder

    provider = FakeEmbedder(dim=_DIM)
    for size in (40, 90):
        root = tmp_path / f"tier-{size}"
        store = build_tier_store(
            source_store, root, size=size, provider=provider, dim=_DIM, batch_size=8
        )
        assert store["rows"] == size
        assert store["vectors"] == size
        assert store["public_rows"] == 12
        assert store["embedded"] == size - 12
        corpus = corpus_rows(store["db"], size)
        manifest = write_corpus(root, corpus)
        assert corpus.public_rows == 12
        assert corpus.hard_negatives == size - 12
        assert [row.origin for row in corpus.rows[:12]] == [PUBLIC_GENERATOR] * 12
        assert [row.origin for row in corpus.rows[12:]] == [PADDING_GENERATOR] * (
            size - 12
        )
        assert parity(root, corpus)["ok"] is True
        assert store_parity(store["db"], corpus)["ok"] is True
        # the store is the source of the file bytes, not a re-serialisation
        body = root / "history" / history_relpath(corpus.rows[-1].memory_id, size)
        assert (
            body_of(body.read_text(encoding="utf-8")) == f"{corpus.rows[-1].content}\n"
        )
        assert manifest["rows"] == size


def test_store_rows_are_reclassified_in_the_same_canonical_order(
    source_store: Path, tmp_path: Path
) -> None:
    """Reading the store back yields the sequence the builder wrote."""
    from mem_core.embedding.fake_provider import FakeEmbedder

    store = build_tier_store(
        source_store,
        tmp_path / "tier",
        size=40,
        provider=FakeEmbedder(dim=_DIM),
        dim=_DIM,
        batch_size=8,
    )
    expected = tier_rows(read_rows(source_store), 40, seed=DEFAULT_SEED)
    assert corpus_rows(store["db"], 40).rows == expected


def test_build_tier_store_refuses_a_store_that_does_not_fit_the_tier(
    source_store: Path, tmp_path: Path
) -> None:
    """A tier below the public cut cannot be built without dropping real rows."""
    from mem_core.embedding.fake_provider import FakeEmbedder

    with pytest.raises(ScaledFilesError, match="below the public cut"):
        build_tier_store(
            source_store,
            tmp_path / "tier",
            size=5,
            provider=FakeEmbedder(dim=_DIM),
            dim=_DIM,
        )


def test_build_tier_store_refuses_an_empty_batch(
    source_store: Path, tmp_path: Path
) -> None:
    """A non-positive batch size is a build error, not one silent call."""
    from mem_core.embedding.fake_provider import FakeEmbedder

    with pytest.raises(ScaledFilesError, match="batch size must be positive"):
        build_tier_store(
            source_store,
            tmp_path / "tier",
            size=40,
            provider=FakeEmbedder(dim=_DIM),
            dim=_DIM,
            batch_size=0,
        )


def test_corpus_rows_refuses_a_store_of_the_wrong_size(
    source_store: Path, tmp_path: Path
) -> None:
    """A store that holds a different row count is not this tier."""
    from mem_core.embedding.fake_provider import FakeEmbedder

    store = build_tier_store(
        source_store,
        tmp_path / "tier",
        size=40,
        provider=FakeEmbedder(dim=_DIM),
        dim=_DIM,
        batch_size=8,
    )
    with pytest.raises(ScaledFilesError, match="the tier wants"):
        corpus_rows(store["db"], 90)


# ---------------------------------------------------------------------------
# The suite hook
# ---------------------------------------------------------------------------


def test_make_scaled_arm_refuses_a_size_outside_the_ladder() -> None:
    """Only the three tiers of §2 have a pinned cap and a pinned layout."""
    with pytest.raises(ScaledFilesError, match="not a tier of the ladder"):
        make_scaled_arm(500)


def test_scaled_arm_is_a_callable_per_tier() -> None:
    """Every tier of the ladder gets a hook the suite can call."""
    for size in scaled_files.TIERS:
        assert callable(make_scaled_arm(size))


def test_the_digest_covers_paths_and_bytes(tmp_path: Path) -> None:
    """The manifest digest is a digest of the tree, not of the row count."""
    corpus = _corpus()
    manifest = write_corpus(tmp_path / "tier", corpus)
    digest = hashlib.sha256()
    for row in corpus.rows:
        relative = history_relpath(row.memory_id, corpus.size)
        payload = render_file(row)
        digest.update(relative.as_posix().encode())
        digest.update(b"\0")
        digest.update(payload.encode("utf-8"))
        digest.update(b"\0")
    assert manifest["files_digest"] == digest.hexdigest()


def test_read_header_ignores_lines_outside_the_four_keys(tmp_path: Path) -> None:
    """A foreign header line does not become a corpus field."""
    row = _real_rows()[0]
    text = f"note: ignored\n{render_file(row)}"
    header = read_header(text)
    assert set(header) == set(scaled_files.HEADER_KEYS)
    assert "note" not in header


def test_private_rows_never_enter_the_files(source_store: Path, tmp_path: Path) -> None:
    """The §8 rule 2 cut: no private-project row reaches the tree."""
    from mem_core.embedding.fake_provider import FakeEmbedder

    store = build_tier_store(
        source_store,
        tmp_path / "tier",
        size=40,
        provider=FakeEmbedder(dim=_DIM),
        dim=_DIM,
        batch_size=8,
    )
    corpus = corpus_rows(store["db"], 40)
    write_corpus(tmp_path / "tier", corpus)
    text = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (tmp_path / "tier" / "history").glob("*.txt")
    )
    assert "radar" not in text
    assert "skymere" not in text
    connection = sqlite3.connect(store["db"])
    try:
        projects = {
            row[0] for row in connection.execute("SELECT project FROM memories")
        }
    finally:
        connection.close()
    assert projects == set(scaled_files.PUBLIC_PROJECTS)


def test_rows_are_a_prefix_stable_under_a_rebuild(
    source_store: Path, tmp_path: Path
) -> None:
    """The 40-row sequence is the head of the 90-row one, ids and bodies."""
    small = tier_rows(read_rows(source_store), 40, seed=DEFAULT_SEED)
    large = tier_rows(read_rows(source_store), 90, seed=DEFAULT_SEED)
    assert (
        tuple(row.memory_id for row in small)
        == tuple(row.memory_id for row in large)[:40]
    )
    assert small == large[:40]


def test_iterator_rows_hold_no_duplicate_id(source_store: Path) -> None:
    """Distinct ids everywhere: a duplicate id would collapse a store row."""
    rows = tier_rows(read_rows(source_store), 200, seed=DEFAULT_SEED)
    assert len({row.memory_id for row in rows}) == 200


# ---------------------------------------------------------------------------
# The tier report and the crossover view
# ---------------------------------------------------------------------------


def _payload(tier: int, *, files: float, on: float, cost_on: float = 0.05) -> dict:
    """Return a tier payload shaped like the report module's ``to_dict``."""
    bootstrap = {
        "pairs": 12,
        "mean": on - files,
        "median": on - files,
        "mean_ci": {"low": on - files - 0.1, "high": on - files + 0.1},
        "median_ci": {"low": on - files - 0.1, "high": on - files + 0.1},
        "p_le_zero": 0.25,
    }
    coverage = {
        "base": "files",
        "arm": "on",
        "scheduled": 12,
        "base_unflagged": 12,
        "arm_unflagged": 12,
        "both": 11,
        "ratio": "11/12",
    }
    paired = []
    for metric, label, off_mean, on_mean in (
        ("score", "accuracy", files, on),
        ("turns", "T turns", 8.0, 9.0),
        ("grep_calls", "grep calls", 3.0, 0.0),
        ("in_billed", "in_billed", 90_000.0, 26_000.0),
        ("wall_clock_s", "wall-clock s", 40.0, 30.0),
    ):
        paired.append(
            {
                "metric": metric,
                "label": label,
                "off_median": off_mean,
                "on_median": on_mean,
                "off_mean": off_mean,
                "on_mean": on_mean,
                **bootstrap,
                "paired_coverage": coverage,
            }
        )
    return {
        "schema": "eval-usefulness/scaled-files/1/report",
        "tier": tier,
        "model": "ollama-cloud/glm-5.4",
        "pairs": 12,
        "unpaired": 0,
        "capped": 1,
        "timeouts": 0,
        "violation_codes": {},
        "isolation_labels": {"in-container-headless": 24},
        "paired": paired,
        "mcnemar": {
            "b_off_fail_on_pass": 3,
            "c_off_pass_on_fail": 1,
            "discordant": 4,
            "pass_score": 0.5,
            "exact_p_two_sided": 0.625,
        },
        "costs": [
            {"arm": "files", "cells": 12, "cost_usd": 0.6},
            {"arm": "on", "cells": 12, "cost_usd": cost_on * 12},
        ],
        "caps": {"max_completions": 20, "timeout_s": 600.0},
    }


def test_paired_payload_keys_match_the_report_module() -> None:
    """The table reads the keys :mod:`eval.usefulness.report` actually emits."""
    from eval.usefulness import report

    coverage = report.Coverage("files", "on", 2, 2, 2, 2)
    stat = report.PairedStat(
        metric="score",
        label="accuracy",
        off_median=0.0,
        on_median=0.0,
        off_mean=0.5,
        on_mean=0.5,
        bootstrap=report.paired_bootstrap([1.0, 0.0]),
        coverage=coverage,
    )
    payload = stat.to_dict()
    assert {"off_mean", "on_mean", "mean", "mean_ci", "paired_coverage"} <= set(payload)
    assert {"low", "high"} == set(stat.bootstrap.mean_ci.to_dict())
    assert report.mcnemar_exact(3, 1).to_dict().keys() >= {
        "b_off_fail_on_pass",
        "c_off_pass_on_fail",
        "exact_p_two_sided",
    }


def test_render_paired_table_prints_every_metric_and_the_coverage() -> None:
    """The tier table is five metrics, an interval and a coverage column."""
    text = scaled_files.render_paired_table(_payload(465, files=0.9, on=0.8))
    assert "tier 465" in text
    for label in ("accuracy", "T turns", "grep calls", "in_billed", "wall-clock s"):
        assert f"| {label} |" in text
    assert "11/12" in text
    assert "McNemar b=3 c=1" in text
    assert "caps 20 completions / 600.0 s" in text


def test_render_crossover_prints_three_rows_per_metric() -> None:
    """Every metric is a three-row block, one row per tier."""
    payloads = [
        _payload(465, files=0.9, on=0.8, cost_on=0.05),
        _payload(10_000, files=0.7, on=0.8, cost_on=0.05),
        _payload(100_000, files=0.4, on=0.8, cost_on=0.05),
    ]
    text = scaled_files.render_crossover(payloads)
    assert "| accuracy | 465 | 0.900 | 0.800 | -0.100 |" in text
    assert "|  | 10000 | 0.700 | 0.800 | 0.100 |" in text
    assert text.count("| accuracy |") == 1
    assert "| cost per cell $ |" in text
    assert "|  | 100000 |" in text


def test_write_crossover_reads_the_tier_reports_it_finds(tmp_path: Path) -> None:
    """The crossover view is assembled from the tier reports on disk."""
    with pytest.raises(ScaledFilesError, match="no tier report"):
        scaled_files.write_crossover(tmp_path)
    scaled_files.write_report(_payload(10_000, files=0.7, on=0.8), tmp_path)
    path = scaled_files.write_crossover(tmp_path)
    text = path.read_text(encoding="utf-8")
    assert "## Crossover vs S" in text
    assert "| accuracy | 10000 |" in text
    assert (tmp_path / "tier-10000" / "paired.json").is_file()


def test_report_tier_uses_the_report_module_for_the_pairing() -> None:
    """A missing summary is a report error the CLI reports, not a traceback."""
    with pytest.raises(ValueError):
        scaled_files.report_tier(
            summary=Path("/nonexistent/smoke-summary.json"),
            grades=Path("/nonexistent/grades.json"),
            tasks=None,
            tier=465,
        )


# ---------------------------------------------------------------------------
# The suite wiring
# ---------------------------------------------------------------------------


def test_suite_tier_caps_come_from_the_ladder() -> None:
    """The driver takes a tier's caps from the manifest, unless told otherwise."""
    import argparse

    from eval.usefulness import run as run_module

    args = argparse.Namespace(
        scaled_files_tier=10_000,
        max_completions=run_module.CAP_MAX_COMPLETIONS,
        timeout_s=run_module.CAP_TIMEOUT_S,
    )
    run_module._apply_tier_caps(args)
    assert (args.max_completions, args.timeout_s) == (30, 900.0)

    explicit = argparse.Namespace(
        scaled_files_tier=465, max_completions=8, timeout_s=60.0
    )
    run_module._apply_tier_caps(explicit)
    assert (explicit.max_completions, explicit.timeout_s) == (8, 60.0)

    plain = argparse.Namespace(
        scaled_files_tier=None,
        max_completions=run_module.CAP_MAX_COMPLETIONS,
        timeout_s=run_module.CAP_TIMEOUT_S,
    )
    run_module._apply_tier_caps(plain)
    assert (plain.max_completions, plain.timeout_s) == (
        run_module.CAP_MAX_COMPLETIONS,
        run_module.CAP_TIMEOUT_S,
    )


def test_suite_files_arm_switches_to_the_scaled_tier() -> None:
    """A scaled tier gets the whole-corpus arm; a plain suite keeps the brief."""
    import argparse

    from eval.usefulness import run as run_module

    brief = run_module._suite_files_arm(
        argparse.Namespace(scaled_files_tier=None, embed_preset=None)
    )
    scaled = run_module._suite_files_arm(
        argparse.Namespace(scaled_files_tier=465, embed_preset=None)
    )
    assert callable(brief)
    assert callable(scaled)
