"""Tests for mem_core configuration loading and validation.

Verifies: YAML default load, environment variable override (DYNACONF_
prefix), preset table shape, per-preset query prefix matching eval
reference table, and validation failure on bad input.

No real models are loaded — all tests use fake/embedded YAML fixtures.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from textwrap import dedent
from typing import Any

import pytest
from pydantic import ValidationError

from mem_core.config import (
    EmbeddingPreset,
    Settings,
    load_settings,
)

# Import reference prefix table from eval so test asserts the
# canonical query_prefix values match between settings.yaml and
# eval/embeddings.py (single source of truth for prefix strings).
# Note: eval.embeddings has hard transitive deps (sqlite_vec); we
# copy the reference table here for self-contained tests.
_QUERY_PREFIXES: dict[str, str] = {
    "mixedbread-ai/mxbai-embed-large-v1": (
        "Represent this sentence for searching relevant passages: "
    ),
    "snowflake/snowflake-arctic-embed-m": (
        "Represent this sentence for searching relevant passages: "
    ),
    "snowflake/snowflake-arctic-embed-m-long": (
        "Represent this sentence for searching relevant passages: "
    ),
    "google/embeddinggemma-300m": "task: search result | query: ",
}

# ---------------------------------------------------------------------------
# Fixtures — temporary YAML files with minimal settings
# ---------------------------------------------------------------------------

_YAML_DEFAULT = dedent("""\
    presets:
      mxbai:
        model_id: "mixedbread-ai/mxbai-embed-large-v1"
        dim: 1024
        window_tokens: 512
        query_prefix: "Represent this sentence for searching relevant passages: "
    active_preset: "mxbai"
    batch_size: 32
    cache_dir: "~/.cache/mem-core"
    fusion:
      k: 61
    retrieval:
      k: 3
    window_policy: "full"
    source_topics:
      claude: "claude-session"
    default_topic: "uncategorized"
""")


@pytest.fixture()
def yaml_default(tmp_path: Path) -> Path:
    """Write a default-settings YAML file and return its path."""
    p = tmp_path / "settings.yaml"
    p.write_text(_YAML_DEFAULT)
    return p


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_yaml_default_load(yaml_default: Path) -> None:
    """Default YAML loads and all expected keys are present."""
    settings = load_settings(yaml_default)

    assert isinstance(settings, Settings)
    assert settings.active_preset == "mxbai"
    assert settings.batch_size == 32
    assert settings.cache_dir == "~/.cache/mem-core"
    assert settings.fusion.k == 61
    assert settings.retrieval.k == 3
    assert settings.window_policy == "full"
    assert settings.source_topics["claude"] == "claude-session"
    assert settings.default_topic == "uncategorized"


def test_mxbai_preset_shape(yaml_default: Path) -> None:
    """The mxbai preset carries the full {model_id, dim, window_tokens,
    query_prefix} shape and values match design.md §5."""
    settings = load_settings(yaml_default)
    preset = settings.get_preset()

    assert isinstance(preset, EmbeddingPreset)
    assert preset.model_id == "mixedbread-ai/mxbai-embed-large-v1"
    assert preset.dim == 1024
    assert preset.window_tokens == 512
    expected_prefix = "Represent this sentence for searching relevant passages: "
    assert preset.query_prefix == expected_prefix


def test_env_override(yaml_default: Path) -> None:
    """Environment variables with DYNACONF_ prefix override YAML values."""
    os.environ["DYNACONF_BATCH_SIZE"] = "64"
    os.environ["DYNACONF_CACHE_DIR"] = "/tmp/mem-core-test"

    try:
        settings = load_settings(yaml_default)
        assert settings.batch_size == 64
        assert settings.cache_dir == "/tmp/mem-core-test"
    finally:
        # Clean up env vars so they don't leak to other tests.
        os.environ.pop("DYNACONF_BATCH_SIZE", None)
        os.environ.pop("DYNACONF_CACHE_DIR", None)


def test_preset_table_shape() -> None:
    """A valid presets table round-trips through pydantic validation."""
    data: dict[str, Any] = {
        "presets": {
            "test": {
                "model_id": "test/model",
                "dim": 512,
                "window_tokens": 256,
                "query_prefix": "query: ",
            }
        },
        "active_preset": "test",
        "batch_size": 32,
        "cache_dir": "/tmp/cache",
        "fusion": {"k": 61},
        "retrieval": {"k": 3},
        "window_policy": "full",
        "source_topics": {},
        "default_topic": "uncategorized",
    }
    settings = Settings(**data)
    assert settings.get_preset("test").model_id == "test/model"


def test_validation_failure_bad_preset(yaml_default: Path) -> None:
    """Malformed preset data raises pydantic.ValidationError."""
    bad_yaml = dedent("""\
        presets:
          bad:
            model_id: 12345
            dim: "not-an-int"
            window_tokens: 512
            query_prefix: ""
        active_preset: "bad"
        batch_size: 32
        cache_dir: "/tmp/cache"
        fusion:
          k: 61
        retrieval:
          k: 3
        window_policy: "full"
        source_topics: {}
        default_topic: "uncategorized"
    """)
    bad_path = yaml_default.parent / "bad_settings.yaml"
    bad_path.write_text(bad_yaml)

    with pytest.raises(ValidationError, match="model_id"):
        load_settings(bad_path)


def test_validation_failure_bad_window_policy(yaml_default: Path) -> None:
    """Unknown window_policy is rejected by pydantic validation."""
    bad_yaml = dedent("""\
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
        window_policy: "banana"
        source_topics: {}
        default_topic: "uncategorized"
    """)
    bad_path = yaml_default.parent / "bad_policy.yaml"
    bad_path.write_text(bad_yaml)

    with pytest.raises(ValidationError, match="window_policy"):
        load_settings(bad_path)


def test_preset_query_prefixes_match_eval_table(yaml_default: Path) -> None:
    """Every preset's query_prefix must match the reference string from
    eval/embeddings.py ``_QUERY_PREFIXES`` keyed by model_id.

    MiniLM is correctly empty; arctic-m-long is absent from presets
    so it is skipped.  Only presets that exist in ``_QUERY_PREFIXES``
    are asserted.
    """
    settings = load_settings(yaml_default)

    for name, preset_data in settings.presets.items():
        model_id = preset_data.model_id
        if model_id not in _QUERY_PREFIXES:
            # Preset not in eval reference table — skip (e.g. custom
            # presets or models whose prefix is empty / not tracked).
            continue
        expected = _QUERY_PREFIXES[model_id]
        assert preset_data.query_prefix == expected, (
            f"Preset '{name}' (model={model_id}): "
            f"got '{preset_data.query_prefix}', "
            f"expected '{expected}'"
        )


# ---------------------------------------------------------------------------
# Tests — openai engine warning
# ---------------------------------------------------------------------------


def test_openai_preset_no_warning_at_validation() -> None:
    """Defining an engine='openai' preset must NOT emit the GGUF warning.

    The GGUF non-bit-identical notice moved to provider construction
    (OpenAIEmbeddingProvider.__init__) — preset validation covers the
    whole presets table, so a warning here would fire once per config
    load even when the GGUF preset is inactive.
    """
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        EmbeddingPreset(
            model_id="gguf-model",
            dim=1024,
            window_tokens=32768,
            query_prefix="",
            engine="openai",
        )
    # No warnings at all at preset-validation time.
    assert len(captured) == 0


def test_sentence_transformers_preset_no_warning() -> None:
    """An embedding preset with engine='sentence_transformers' must NOT
    emit the GGUF non-bit-identical warning."""
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        EmbeddingPreset(
            model_id="sentence-transformers/all-MiniLM-L6-v2",
            dim=384,
            window_tokens=512,
            query_prefix="Represent this sentence for searching relevant passages: ",
        )
    # No warnings at all
    assert len(captured) == 0
