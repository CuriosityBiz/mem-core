"""Tests for :mod:`eval.usefulness.files_arm` — the FILES arm generator.

Gate of the FILES arm (plan §1 "Memory FILES", §4.2 workspace contents, §4.4
item 6 parity, §5 issue #30's third condition): the briefing the ON arm would
deliver is recomputed driver-side from the run's store, rendered once as a
brief and once as dated files, and the two are compared string for string.

Every test here is deterministic: no store embedding, no model, no network, no
container.  The recall seam is injected, the store is a throwaway SQLite file
with the two tables the arm reads, and the brief itself is pinned by a literal
golden string — a change in the ported extension rules (``composeBrief``) or in
the ported excerpt rule (``loci/server.py _make_excerpt``) fails here instead of
silently changing what the pilot measured.

Covered:

* :func:`sanitize_prompt` / :func:`brief_query` strip fences, URLs and paths and
  prefix the project slug;
* :func:`informative_tokens` drops the extension's stopwords and short tokens;
* :func:`make_excerpt` returns short content whole, a query-token window for
  long content, and the first sentence when no query token occurs;
* :func:`compose_brief` keeps only items sharing two informative tokens (plus
  the first ``[preference]``), caps at four items, and matches the golden text;
* :func:`write_history` writes one dated file per delivered memory, read-only,
  and :func:`parity` passes on it;
* :func:`parity` fails on a missing file, a changed header and a body that lost
  the excerpt — the three comparisons of §4.4 item 6;
* :func:`generate` raises :class:`FilesArmError` when the briefing delivers
  nothing, and otherwise records the ids, the brief text and the parity result.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest
from eval.usefulness import files_arm
from eval.usefulness.files_arm import (
    BRIEF_CHARS,
    BRIEF_FRAME_CLOSE,
    BRIEF_FRAME_CLOSE_INSTALLED,
    BRIEF_FRAME_OPEN,
    EXCERPT_MAX_CHARS,
    FilesArmError,
    Hit,
    MemoryRow,
    brief_items,
    brief_query,
    compose_brief,
    generate,
    informative_tokens,
    load_rows,
    make_excerpt,
    parity,
    read_header,
    render_memory_file,
    sanitize_prompt,
    write_history,
)

PROMPT_TEMPLATE = (
    "Answer the question below using what is available to you.\n"
    "End with one line `Answer: <one sentence>`; if you cannot determine the "
    "answer, end with `Answer: UNKNOWN`.\n"
    "Question: {question}\n"
)

QUESTION = "What embedder does the loci machine build use?"
PROMPT = PROMPT_TEMPLATE.replace("{question}", QUESTION)
SLUG = "eval-m-01-9cbe97e0"

GOLD_ID = "9cbe97e0532eff03400d302c929f7ce8b73fd17f289c315a924767dc277f50f1"
GOLD_CONTENT = (
    "[decision] loci machine build: local build with a ../mem-core path dep "
    "and the Lemonade Qwen3-Embedding-0.6B embedder."
)


def _hit(
    memory_id: str,
    excerpt: str,
    *,
    topic: str = "loci-machine",
    created_at: str = "2026-12-28T10:00:00+00:00",
) -> Hit:
    """Build one recall hit."""
    return Hit(
        memory_id=memory_id,
        topic=topic,
        created_at=created_at,
        excerpt=excerpt,
    )


def _seed_store(db: Path, rows: list[MemoryRow]) -> Path:
    """Write a throwaway store with the ``memories`` and ``topics`` tables."""
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db)
    try:
        conn.execute(
            "CREATE TABLE topics (topic_id TEXT PRIMARY KEY, name TEXT, project TEXT)"
        )
        conn.execute(
            "CREATE TABLE memories (memory_id TEXT PRIMARY KEY, project TEXT,"
            " topic_id TEXT, content TEXT, created_at TEXT)"
        )
        for index, row in enumerate(rows):
            conn.execute(
                "INSERT INTO topics VALUES (?, ?, ?)",
                (f"t-{index}", row.topic, row.project),
            )
            conn.execute(
                "INSERT INTO memories VALUES (?, ?, ?, ?, ?)",
                (
                    row.memory_id,
                    row.project,
                    f"t-{index}",
                    row.content,
                    row.created_at,
                ),
            )
        conn.commit()
    finally:
        conn.close()
    return db


def _row(memory_id: str, content: str, *, topic: str = "loci-machine") -> MemoryRow:
    """Build one store row."""
    return MemoryRow(
        memory_id=memory_id,
        project="loci",
        topic=topic,
        created_at="2026-12-28T10:00:00+00:00",
        content=content,
    )


#: The three hits the selection rules below are exercised on.
HITS = (
    _hit(GOLD_ID, "[decision] loci machine build: local build with a mem-core dep"),
    _hit(
        "be76881cac112c7263601387a989a7c1619fb3a38307eccf5eaa0124813b4120",
        "[preference] never write test rows into the canonical store",
        topic="store-hygiene",
    ),
    _hit(
        "bce8393efc21fa310e43eca6b789bb6428b9c81b5a9670949cd594f6415b71db",
        "[decision] unrelated topic about release notes",
        topic="release",
    ),
)

#: The brief the three hits above compose, pinned (§4.4 item 6).  The closing
#: frame is the installed image extension's (400-character save rule): that is
#: the text an ON cell is given, so it is the text the FILES arm must reproduce
#: (R1 fix1 F3).
GOLDEN_BRIEF = (
    BRIEF_FRAME_OPEN
    + "\n- 9cbe97e0 (loci-machine, 2026-12-28): [decision] loci machine build:"
    " local build with a mem-core dep"
    + "\n- be76881c (store-hygiene, 2026-12-28): [preference] never write test"
    " rows into the canonical store" + "\n" + BRIEF_FRAME_CLOSE_INSTALLED
)


class TestBriefingQuery:
    """The extension's briefing query (§4.3)."""

    def test_strips_fences_urls_and_paths(self) -> None:
        """Fences, URLs and path-like runs never reach the recall query."""
        text = (
            "see ```ls -la``` and https://example.com/x and /home/user/x "
            "plus ~/notes/y then the fact"
        )
        assert sanitize_prompt(text) == "see and and plus then the fact"

    def test_query_is_the_slug_then_the_prompt_head(self) -> None:
        """The query is ``<slug> <sanitized prompt[:400]>``."""
        query = brief_query(PROMPT, SLUG)
        assert query.startswith(f"{SLUG} Answer the question below")
        assert "\n" not in query
        assert query.endswith("use?")

    def test_long_prompt_is_cut_before_sanitizing(self) -> None:
        """Only the first 400 characters of the prompt reach the query."""
        query = brief_query("a" * 400 + "tail", "s")
        assert "tail" not in query

    def test_informative_tokens_drop_stopwords_and_short_words(self) -> None:
        """Tokens under four characters and stopwords are not informative."""
        tokens = informative_tokens("the loci build uses what it will")
        assert tokens == {"loci", "build", "uses"}


class TestExcerpt:
    """The loci server's excerpt rule (§5.4), vendored."""

    def test_short_content_is_whole(self) -> None:
        """Content inside the budget is returned unchanged."""
        assert make_excerpt("short fact", ["short"]) == "short fact"

    def test_long_content_keeps_the_query_window(self) -> None:
        """A long memory yields a window holding its query tokens, with ``…``."""
        content = "filler " * 60 + "the embedder is Qwen3-Embedding-0.6B today"
        excerpt = make_excerpt(content, ["embedder"])
        assert "embedder" in excerpt
        assert excerpt.startswith("…")
        assert len(excerpt) <= EXCERPT_MAX_CHARS

    def test_no_query_token_falls_back_to_the_first_sentence(self) -> None:
        """A vector-leg-only hit shows its first sentence."""
        content = "First sentence here. " + "second " * 60
        assert make_excerpt(content, ["absent"]) == "First sentence here."

    def test_line_breaks_never_survive(self) -> None:
        """An excerpt is one line: newlines become spaces."""
        assert "\n" not in make_excerpt("a\nb", [])


class TestBrief:
    """The ported ``composeBrief`` (§4.2, §4.4 item 6)."""

    def test_golden_brief_is_pinned(self) -> None:
        """The composed brief matches the literal string, byte for byte."""
        assert compose_brief(HITS, PROMPT) == GOLDEN_BRIEF

    def test_the_loci_tree_frame_composes_when_asked_for_by_name(self) -> None:
        """``BRIEF_FRAME_CLOSE`` is kept as the loci tree's text, not the default.

        The eval image's extension says 400, the tree's current extension says
        1000; only an explicit ``frame_close`` produces the tree's brief, so a
        rebuilt image fails the golden test above instead of drifting.
        """
        text = compose_brief(HITS, PROMPT, frame_close=BRIEF_FRAME_CLOSE)
        assert text is not None
        assert text.endswith(BRIEF_FRAME_CLOSE)
        assert text != GOLDEN_BRIEF
        assert len(BRIEF_FRAME_CLOSE_INSTALLED) == 301  # the recorded live frame

    def test_item_with_one_shared_token_is_dropped(self) -> None:
        """Two shared informative tokens are required, one is not."""
        text = compose_brief(
            (_hit("a" * 40, "[decision] build notes only", topic="release"),),
            "What embedder does the loci machine build use?",
        )
        assert text is None

    def test_first_preference_is_kept_without_shared_tokens(self) -> None:
        """The first ``[preference]`` item survives the token rule, the second not."""
        text = compose_brief(
            (
                _hit("a" * 40, "[preference] first preference about nothing"),
                _hit("b" * 40, "[preference] second preference about nothing"),
            ),
            "embedder question",
        )
        assert text is not None
        assert "first preference" in text
        assert "second preference" not in text

    def test_at_most_four_items(self) -> None:
        """The brief carries four items at most."""
        hits = tuple(
            _hit(str(index) * 40, f"[decision] loci machine build number {index}")
            for index in range(1, 7)
        )
        text = compose_brief(hits, PROMPT)
        assert text is not None
        assert text.count("\n- ") == 4

    def test_brief_never_exceeds_the_budget(self) -> None:
        """The text is cut at the 1,200-character budget."""
        hits = tuple(
            _hit(str(index) * 40, "[decision] loci machine build " + "x" * 300)
            for index in range(1, 5)
        )
        text = compose_brief(hits, PROMPT)
        assert text is not None
        assert len(text) <= BRIEF_CHARS

    def test_items_carry_the_briefed_ids(self) -> None:
        """Every id the brief text shows is a delivered item."""
        items = brief_items(HITS, PROMPT)
        assert [item.hit.memory_id for item in items] == [GOLD_ID, HITS[1].memory_id]


class TestFiles:
    """The files themselves and the §4.4 item 6 parity check."""

    def test_rendered_file_is_pinned(self) -> None:
        """The file header and body match the literal rendering."""
        row = _row(GOLD_ID, GOLD_CONTENT)
        item = brief_items((_hit(GOLD_ID, "the excerpt"),), PROMPT)[0]
        text = render_memory_file(row, item)
        assert text == (
            f"memory_id: {GOLD_ID}\n"
            "project: loci\n"
            "topic: loci-machine\n"
            "created_at: 2026-12-28T10:00:00+00:00\n"
            "excerpt: the excerpt\n" + "-" * 72 + "\n"
            f"{GOLD_CONTENT}\n"
        )

    def test_history_is_one_file_per_delivered_memory(self, tmp_path: Path) -> None:
        """Six delivered memories give six read-only files, and parity passes."""
        hits = tuple(
            _hit(f"{index:02d}" + "a" * 38, f"[decision] loci machine build {index}")
            for index in range(1, 5)
        )
        rows = {
            hit.memory_id: _row(
                hit.memory_id, f"{hit.excerpt} and the detail that follows"
            )
            for hit in hits
        }
        plan = files_arm.BriefPlan(
            project=SLUG,
            query=brief_query(PROMPT, SLUG),
            brief_text=compose_brief(hits, PROMPT) or "",
            items=brief_items(hits, PROMPT),
            rows=rows,
        )
        paths = write_history(tmp_path, plan)
        assert len(paths) == len(plan.items) == 4
        assert all(path.stat().st_mode & 0o777 == 0o444 for path in paths)
        assert parity(plan, paths)["ok"] is True

    def test_parity_fails_on_a_missing_file(self, tmp_path: Path) -> None:
        """A file set that lost a delivered id fails comparison 1."""
        hits = (_hit(GOLD_ID, "the fact"),)
        plan = files_arm.BriefPlan(
            project=SLUG,
            query="q",
            brief_text=compose_brief(hits, PROMPT) or "",
            items=brief_items(hits, PROMPT),
            rows={GOLD_ID: _row(GOLD_ID, GOLD_CONTENT)},
        )
        paths = write_history(tmp_path, plan)
        paths[0].unlink()
        record = parity(plan, ())
        assert record["ok"] is False

    def test_parity_fails_on_a_changed_header(self, tmp_path: Path) -> None:
        """A changed topic breaks the item-line comparison."""
        hits = (_hit(GOLD_ID, "the fact"),)
        plan = files_arm.BriefPlan(
            project=SLUG,
            query="q",
            brief_text=compose_brief(hits, PROMPT) or "",
            items=brief_items(hits, PROMPT),
            rows={GOLD_ID: _row(GOLD_ID, GOLD_CONTENT)},
        )
        paths = write_history(tmp_path, plan)
        paths[0].chmod(0o644)
        paths[0].write_text(
            paths[0].read_text().replace("topic: loci-machine", "topic: other")
        )
        record = parity(plan, paths)
        assert record["ok"] is False
        assert any("item line differs" in problem for problem in record["problems"])

    def test_parity_fails_when_the_body_lost_the_excerpt(self, tmp_path: Path) -> None:
        """A body without the excerpt breaks comparison 3."""
        hits = (_hit(GOLD_ID, "the embedder is Lemonade"),)
        plan = files_arm.BriefPlan(
            project=SLUG,
            query="q",
            brief_text=compose_brief(hits, PROMPT) or "",
            items=brief_items(hits, PROMPT),
            rows={GOLD_ID: _row(GOLD_ID, GOLD_CONTENT)},
        )
        paths = write_history(tmp_path, plan)
        paths[0].chmod(0o644)
        paths[0].write_text(
            paths[0].read_text().split("-" * 72)[0] + "-" * 72 + "\nsomething else\n"
        )
        record = parity(plan, paths)
        assert record["ok"] is False
        assert any("absent from the body" in problem for problem in record["problems"])

    def test_header_round_trip(self, tmp_path: Path) -> None:
        """The header the parity check reads back is the one the file carries."""
        hits = (_hit(GOLD_ID, "the fact"),)
        plan = files_arm.BriefPlan(
            project=SLUG,
            query="q",
            brief_text=compose_brief(hits, PROMPT) or "",
            items=brief_items(hits, PROMPT),
            rows={GOLD_ID: _row(GOLD_ID, GOLD_CONTENT)},
        )
        (path,) = write_history(tmp_path, plan)
        header = read_header(path.read_text())
        assert header["memory_id"] == GOLD_ID
        assert header["project"] == "loci"
        assert header["topic"] == "loci-machine"


class TestStoreRows:
    """The one store read of the arm."""

    def test_rows_carry_topic_and_created_at(self, tmp_path: Path) -> None:
        """Rows are joined to their topic name and keep ``created_at``."""
        db = _seed_store(
            tmp_path / "store" / "mem-core.db", [_row(GOLD_ID, GOLD_CONTENT)]
        )
        rows = load_rows(db, [GOLD_ID, "absent"])
        assert set(rows) == {GOLD_ID}
        assert rows[GOLD_ID].topic == "loci-machine"
        assert rows[GOLD_ID].created_at == "2026-12-28T10:00:00+00:00"

    def test_empty_request_reads_nothing(self) -> None:
        """No ids means no connection and no rows."""
        assert load_rows("does-not-exist.db", []) == {}


class TestGenerate:
    """The arm as the suite calls it."""

    def test_generate_writes_files_and_reports_parity(self, tmp_path: Path) -> None:
        """A delivery writes the history and the record's parity check passes."""
        db = _seed_store(
            tmp_path / "store" / "mem-core.db", [_row(GOLD_ID, GOLD_CONTENT)]
        )
        cwd = tmp_path / "cwd" / SLUG
        cwd.mkdir(parents=True)
        import asyncio

        record = asyncio.run(
            generate(
                store_db=db,
                prompt=PROMPT,
                project=SLUG,
                cwd=cwd,
                recall=lambda _db, _query: (_hit(GOLD_ID, GOLD_CONTENT),),
            )
        )
        assert record["ok"] is True
        assert record["ids"] == [GOLD_ID]
        assert record["history_dir"] == "history"
        assert record["brief_text"].startswith(BRIEF_FRAME_OPEN)
        assert (cwd / "history" / f"{GOLD_ID}.txt").is_file()

    def test_generate_refuses_an_empty_briefing(self, tmp_path: Path) -> None:
        """A brief that delivers nothing is not a pair: the arm raises."""
        db = _seed_store(tmp_path / "store" / "mem-core.db", [])
        cwd = tmp_path / "cwd" / SLUG
        cwd.mkdir(parents=True)
        import asyncio

        with pytest.raises(FilesArmError):
            asyncio.run(
                generate(
                    store_db=db,
                    prompt=PROMPT,
                    project=SLUG,
                    cwd=cwd,
                    recall=lambda _db, _query: (),
                )
            )


# ---------------------------------------------------------------------------
# The pinned embedder (R1 fix2, N2): both arms must query one index with one
# model.  The ON arm's endpoint child pins ``lemonade-embed``; the FILES arm
# used to resolve the ambient ``active_preset`` (shipped default ``mxbai``).
# ---------------------------------------------------------------------------


def _reload() -> None:
    """Clear mem_core's cached settings so the environment takes effect."""
    from mem_core.config import reload_settings

    reload_settings()


@pytest.fixture
def ambient_mxbai(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Make the ambient preset the shipped ``mxbai``, as on an owner's host."""
    monkeypatch.setenv("DYNACONF_ACTIVE_PRESET", "mxbai")
    _reload()
    try:
        yield
    finally:
        monkeypatch.undo()
        _reload()


def test_the_pinned_preset_is_not_the_ambient_one(ambient_mxbai: None) -> None:
    """``pinned_preset`` resolves by name; ``active_preset`` stays ``mxbai``."""
    from mem_core.config import get_settings

    assert get_settings().active_preset == "mxbai"
    preset = files_arm.pinned_preset()
    assert preset.model_id == "Qwen3-Embedding-0.6B-GGUF"
    assert preset.engine == "openai"
    identity = files_arm.embedder_identity()
    assert identity["preset"] == files_arm.BRIEF_EMBED_PRESET == "lemonade-embed"
    from eval.usefulness.launchers.pi import LEMONADE_HOST_URL

    assert identity["base_url"] == LEMONADE_HOST_URL


def test_a_batch_level_pin_wins_over_the_arm_default(ambient_mxbai: None) -> None:
    """An explicit preset name is built, not the arm's default."""
    assert files_arm.pinned_preset("gemma").model_id == "google/embeddinggemma-300m"
    with pytest.raises(FilesArmError, match="no embedding preset"):
        files_arm.pinned_preset("nope")


def test_the_two_arms_pin_the_same_embedder(ambient_mxbai: None) -> None:
    """The ON child's env and the FILES arm's preset name one model."""
    from eval.usefulness.launchers import pi as launcher

    env = launcher.endpoint_env(Path("/tmp/private-home"), Path("/tmp/s.db"))
    assert env["DYNACONF_ACTIVE_PRESET"] == files_arm.BRIEF_EMBED_PRESET
    identity = files_arm.embedder_identity(env["DYNACONF_ACTIVE_PRESET"])
    assert env[launcher.LEMONADE_BASE_URL_ENV] == identity["base_url"]


def test_the_batch_pin_reaches_the_arm_generator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``make_files_arm(preset)`` passes the pin to ``generate`` (pin wins)."""
    from eval.usefulness import run as suite

    recorded: list[str | None] = []

    async def fake_generate(**kwargs: object) -> dict[str, object]:
        recorded.append(str(kwargs.get("preset")))
        return {"ok": True, "ids": []}

    task = suite.Task(
        task_id="m-01-abc12345",
        subset="m",
        question="q",
        gold_answer="a",
        id_token="abc12345",
        source_memory_id=None,
        recall_rank=None,
        generator_model=None,
    )
    monkeypatch.setattr(files_arm, "generate", fake_generate)
    arm = suite.make_files_arm("gemma")
    arm(task, "prompt", Path("/tmp/staging"), Path("/tmp/store.db"))
    suite.make_files_arm()(task, "prompt", Path("/tmp/staging"), Path("/tmp/store.db"))
    assert recorded == ["gemma", files_arm.BRIEF_EMBED_PRESET]


def test_generate_records_the_embedder_identity(ambient_mxbai: None) -> None:
    """The FILES cell record names the embedder the hits came from."""
    import asyncio
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        db = _seed_store(root / "store" / "mem-core.db", [_row(GOLD_ID, GOLD_CONTENT)])
        cwd = root / "cwd" / SLUG
        cwd.mkdir(parents=True)
        record = asyncio.run(
            generate(
                store_db=db,
                prompt=PROMPT,
                project=SLUG,
                cwd=cwd,
                recall=lambda _db, _query: (_hit(GOLD_ID, GOLD_CONTENT),),
            )
        )
    assert record["embedder"]["preset"] == "lemonade-embed"
    assert record["embedder"]["model_id"] == "Qwen3-Embedding-0.6B-GGUF"
    assert record["embedder"]["engine"] == "openai"


def test_the_files_recall_hits_use_the_pinned_embedder(
    ambient_mxbai: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``recall_hits`` builds the pinned preset, never the ambient provider.

    The reviewer's N2 mutation (``pinned_preset(preset)`` replaced by the
    ambient ``build_provider("config")``) left every other test green, because
    they check the pin's *name* and the cell record, not the provider the recall
    actually embeds with.  This test captures the preset the factory is called
    with: with the ambient preset set to ``mxbai``, the captured preset must
    still be ``lemonade-embed`` (R3 leftover item 1).
    """
    import asyncio
    import tempfile

    from mem_core.embedding.fake_provider import FakeEmbedder

    captured: list[object] = []
    real = FakeEmbedder(dim=1024)

    def fake_factory(preset: object) -> FakeEmbedder:
        captured.append(preset)
        return real

    monkeypatch.setattr(
        "mem_core.embedding.factory.build_embedding_provider", fake_factory
    )
    from mem_core.wiring import build_store

    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "store" / "mem-core.db"
        db.parent.mkdir(parents=True)
        # mem_core's own migrations build the store the search reads; it holds
        # no memory, so the query exercises embedding and returns no hit.
        build_store(db, 1024)
        hits = asyncio.run(files_arm.recall_hits(db, PROMPT, project=SLUG))
    assert captured, "recall_hits built no embedding provider"
    preset = captured[0]
    assert getattr(preset, "model_id", None) == "Qwen3-Embedding-0.6B-GGUF"
    assert getattr(preset, "engine", None) == "openai"
    assert getattr(preset, "base_url", None) == files_arm.LEMONADE_HOST_URL
    assert hits == ()
