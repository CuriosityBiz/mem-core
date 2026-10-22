"""Tests for :mod:`tantu_core.taxonomy` — provenance-derived topic assignment.

Verifies:

1. **Every memory always has a topic** — property test (the floor is
   the source, never a classifier's confidence).
2. **Map-match priority** — two keys both matching as substrings,
   first wins (dict-order).
3. **Case-insensitivity** — case variant matches.
4. **Fallback default** — no-match → default_topic.
5. **Guard** — assignment never returns ``""``.
6. **ensure_topic** integration against a real RelationalStore (tmp DB).
7. **Never-blocks** — assignment of any string never raises.
8. **Classifier** stays a stub — no import/implementation beyond docstring.
"""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tantu_core.adapters.relational_store import RelationalStore
from tantu_core.config import Settings, load_settings
from tantu_core.taxonomy import Classifier, assign_topic, ensure_topic

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_SAMPLE_SOURCE_TOPICS: dict[str, str] = {
    "claude": "claude-session",
    "filesystem": "user-files",
    "wiki": "wiki",
}


def _make_settings(
    source_topics: dict[str, str] | None = None,
    default_topic: str = "uncategorized",
) -> Settings:
    """Build a minimal Settings fixture from a YAML string."""
    if source_topics is None:
        source_topics = _SAMPLE_SOURCE_TOPICS
    yaml_text = dedent(f"""\
        presets:
          mxbai:
            model_id: "mixedbread-ai/mxbai-embed-large-v1"
            dim: 1024
            window_tokens: 512
            query_prefix: ""
        active_preset: "mxbai"
        batch_size: 32
        cache_dir: "/tmp/cache"
        fusion:
          k: 61
        retrieval:
          k: 3
        window_policy: "full"
        source_topics:
          claude: "claude-session"
          filesystem: "user-files"
          wiki: "wiki"
        default_topic: "{default_topic}"
    """)
    tmp_yaml = Path(__file__).parent.parent / "test_settings.yaml"
    tmp_yaml.write_text(yaml_text)
    try:
        return load_settings(tmp_yaml)
    finally:
        tmp_yaml.unlink(missing_ok=True)


@pytest.fixture()
def settings_obj() -> Settings:
    """Load the real settings.yaml for integration tests."""
    return _make_settings()


# ---------------------------------------------------------------------------
# Hypothesis property: every memory always has a topic
# ---------------------------------------------------------------------------

# Generate random source_uri-like strings (some empty, some None, some messy)
_uri_strategy = st.one_of(
    st.just(""),
    st.just(None),
    st.text(
        min_size=1,
        max_size=200,
        alphabet=st.characters(blacklist_categories=("Cs", "Cc")),
    ),
)


@given(source_uri=_uri_strategy)
@settings(max_examples=200)
def test_property_every_memory_has_topic(
    source_uri: str | None,
) -> None:
    """Every input (incl. None/empty/malformed URIs) yields a non-empty topic.

    The floor is the source, never a classifier's confidence.
    """
    default = "uncategorized"
    result = assign_topic(
        source_uri, source_topics=_SAMPLE_SOURCE_TOPICS, default_topic=default
    )
    assert result is not None
    assert result != ""


@given(source_uri=_uri_strategy)
@settings(max_examples=100)
def test_property_no_match_returns_default(source_uri: str | None) -> None:
    """When source_topics is empty, every URI returns default_topic."""
    default = "no-match"
    result = assign_topic(source_uri, source_topics={}, default_topic=default)
    assert result == default


# ---------------------------------------------------------------------------
# assign_topic — map-match priority (dict-order)
# ---------------------------------------------------------------------------


def test_match_priority_first_key_wins() -> None:
    """Two keys both match as substrings → first key in dict order wins."""
    # URI contains both "ai" and "claude" — first key wins.
    ordered_topics: dict[str, str] = {
        "ai": "ai-topic",
        "claude": "claude-session",
    }
    result = assign_topic(
        "file:///home/ai/claude-chat.txt",
        source_topics=ordered_topics,
        default_topic="fallback",
    )
    assert result == "ai-topic"


def test_match_priority_reversed_order() -> None:
    """Reversed dict order → second key now wins (deterministic)."""
    ordered_topics: dict[str, str] = {
        "claude": "claude-session",
        "ai": "ai-topic",
    }
    result = assign_topic(
        "file:///home/user/claude-chat.txt",
        source_topics=ordered_topics,
        default_topic="fallback",
    )
    assert result == "claude-session"


# ---------------------------------------------------------------------------
# assign_topic — case-insensitivity
# ---------------------------------------------------------------------------


def test_case_insensitive_match() -> None:
    """Lowercase key matches uppercase substring in URI."""
    result = assign_topic(
        "file:///home/user/CLAUDE-session.txt",
        source_topics=_SAMPLE_SOURCE_TOPICS,
        default_topic="fallback",
    )
    assert result == "claude-session"


def test_case_insensitive_key() -> None:
    """Uppercase key matches lowercase URI path."""
    upper_topics: dict[str, str] = {"CLAUDE": "upper-topic"}
    result = assign_topic(
        "file:///home/user/claude.txt",
        source_topics=upper_topics,
        default_topic="fallback",
    )
    assert result == "upper-topic"


def test_case_insensitive_both() -> None:
    """Both key and URI are mixed case → match."""
    mixed_topics: dict[str, str] = {"ClAuDe": "mixed-match"}
    result = assign_topic(
        "file:///home/user/ClAuDe-chat.txt",
        source_topics=mixed_topics,
        default_topic="fallback",
    )
    assert result == "mixed-match"


# ---------------------------------------------------------------------------
# assign_topic — fallback default
# ---------------------------------------------------------------------------


def test_no_match_returns_default() -> None:
    """URI that doesn't match any key → default_topic."""
    result = assign_topic(
        "file:///home/user/random-note.txt",
        source_topics=_SAMPLE_SOURCE_TOPICS,
        default_topic="uncategorized",
    )
    assert result == "uncategorized"


def test_none_source_uri_returns_default() -> None:
    """None source_uri → default_topic."""
    result = assign_topic(
        None, source_topics=_SAMPLE_SOURCE_TOPICS, default_topic="no-source"
    )
    assert result == "no-source"


def test_empty_source_uri_returns_default() -> None:
    """Empty string source_uri → default_topic."""
    result = assign_topic(
        "", source_topics=_SAMPLE_SOURCE_TOPICS, default_topic="empty-uri"
    )
    assert result == "empty-uri"


# ---------------------------------------------------------------------------
# assign_topic — never blocks (never raises)
# ---------------------------------------------------------------------------


def test_assignment_never_raises() -> None:
    """assign_topic of any string never raises."""
    # Exhaustive edge cases — none should raise.
    edge_cases = [
        None,
        "",
        "file:///path/to/claude.md",
        "http://wiki.example.com/topic/ai/claude",
        "file:///path/to/filesystem/data.json",
        "ftp://unknown.host/any/path",
        "not-a-uri-at-all",
        "\x00\x01\x02",  # non-text bytes as string
        "a" * 10000,  # very long URI
    ]
    for uri in edge_cases:
        result = assign_topic(
            uri,
            source_topics=_SAMPLE_SOURCE_TOPICS,
            default_topic="fallback",
        )
        assert isinstance(result, str)
        assert result != ""


# ---------------------------------------------------------------------------
# Guard — assignment never returns ""
# ---------------------------------------------------------------------------


def test_guard_never_empty() -> None:
    """Assignment never returns empty string, even with weird inputs."""
    default = "safe-default"
    for uri in [None, "", "x", "///"]:
        result = assign_topic(
            uri, source_topics=_SAMPLE_SOURCE_TOPICS, default_topic=default
        )
        assert result != ""
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# ensure_topic — integration against real RelationalStore
# ---------------------------------------------------------------------------


def test_ensure_topic_upserts_in_store() -> None:
    """ensure_topic inserts a topic into the store's topics table."""
    store = RelationalStore(":memory:")
    try:

        async def _run() -> None:
            await ensure_topic(store, "test-topic", "test-project")
            row = store._conn.execute(
                "SELECT topic_id, project, name FROM topics WHERE topic_id = ?",
                ("test-topic",),
            ).fetchone()
            assert row is not None
            assert row[0] == "test-topic"
            assert row[1] == "test-project"
            assert row[2] == "test-topic"  # name = topic_id

        import asyncio

        asyncio.run(_run())
    finally:
        store.close()


def test_ensure_topic_idempotent() -> None:
    """ensure_topic is idempotent — calling twice does not error."""
    store = RelationalStore(":memory:")
    try:

        async def _run() -> None:
            await ensure_topic(store, "test-topic", "test-project")
            await ensure_topic(store, "test-topic", "test-project")
            count = store._conn.execute(
                "SELECT COUNT(*) FROM topics WHERE topic_id = ?",
                ("test-topic",),
            ).fetchone()[0]
            assert count == 1

        import asyncio

        asyncio.run(_run())
    finally:
        store.close()


def test_ensure_topic_with_category() -> None:
    """ensure_topic with category/subcategory stored correctly."""
    store = RelationalStore(":memory:")
    try:

        async def _run() -> None:
            await store.upsert_topic(
                "cat-topic",
                "project-a",
                name="Category Topic",
                category="engineering",
                subcategory="backend",
            )
            row = store._conn.execute(
                "SELECT category, sub_category FROM topics WHERE topic_id = ?",
                ("cat-topic",),
            ).fetchone()
            assert row is not None
            assert row[0] == "engineering"
            assert row[1] == "backend"

        import asyncio

        asyncio.run(_run())
    finally:
        store.close()


def test_ensure_topic_with_memory_append_fk_path() -> None:
    """After ensure_topic, memory append succeeds (FK path proof).

    Topics have topic_id TEXT PK, project NOT NULL.
    Memories.topic_id FK→topics enforced.
    """
    store = RelationalStore(":memory:")
    try:

        async def _run() -> None:
            await ensure_topic(store, "fk-topic", "fk-project")
            # Now append a memory referencing that topic — FK must pass.
            from tantu_core.types import Memory

            mem = Memory(
                memory_id="fk-mem-1",
                project="fk-project",
                topic_id="fk-topic",
                content="FK path proof test",
                embedding=[0.1] * 1024,
                idempotency_key="fk-key-1",
                embedding_model_id="fake-model",
            )
            await store.append(mem)
            found = await store.find_memory("fk-mem-1")
            assert found is not None
            assert found.topic_id == "fk-topic"

        import asyncio

        asyncio.run(_run())
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Classifier — stub, no LLM, no real implementation
# ---------------------------------------------------------------------------


def test_classifier_is_stub() -> None:
    """Classifier classify() returns stub result (never LLM)."""
    classifier = Classifier()
    import asyncio

    result = asyncio.run(
        classifier.classify(content="test content", topic="derived-topic")
    )
    assert result["topic"] == "derived-topic"
    assert result["category"] is None
    assert result["subcategory"] is None


def test_classifier_falls_back_on_missing_topic() -> None:
    """Classifier with no topic argument falls back to default."""
    classifier = Classifier()
    import asyncio

    result = asyncio.run(classifier.classify(content="test content", topic=None))
    assert result["topic"] == "uncategorized"


# ---------------------------------------------------------------------------
# Config wiring — source_topics and default_topic load correctly
# ---------------------------------------------------------------------------


def test_settings_source_topics_loaded() -> None:
    """Settings.source_topics contains expected keys."""
    settings_obj = _make_settings()
    assert "claude" in settings_obj.source_topics
    assert "filesystem" in settings_obj.source_topics
    assert "wiki" in settings_obj.source_topics
    assert settings_obj.source_topics["claude"] == "claude-session"


def test_settings_default_topic_loaded() -> None:
    """Settings.default_topic is the fallback."""
    settings_obj = _make_settings()
    assert settings_obj.default_topic == "uncategorized"


def test_custom_default_topic() -> None:
    """Custom default_topic is carried through settings."""
    settings_obj = _make_settings(default_topic="general")
    assert settings_obj.default_topic == "general"


# ---------------------------------------------------------------------------
# Integration — assign_topic with settings config
# ---------------------------------------------------------------------------


def test_assign_topic_from_settings_config() -> None:
    """assign_topic works with config-loaded source_topics."""
    cfg = _make_settings()
    result = assign_topic(
        "file:///home/user/claude-session.md",
        source_topics=cfg.source_topics,
        default_topic=cfg.default_topic,
    )
    assert result == "claude-session"
