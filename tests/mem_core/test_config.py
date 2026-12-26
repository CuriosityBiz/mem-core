"""Tests for mem_core configuration loading and validation.

Verifies: YAML default load, environment variable override (DYNACONF_
prefix), preset table shape, per-preset query prefix matching eval
reference table, validation failure on bad input, the segment 3.5 sync
block (defaults, clusters-only user file, local_project cluster-name
default), the segment W6 wiki block (defaults, preset mirroring, typed
unknown-preset error, strict extra guard), the user-level settings file
merged over the package
defaults (hermetic explicit loads, env overrides last), dynaconf
``@format`` template resolution from the environment, and the
platformdirs-resolved user settings location.

No real models are loaded — all tests use fake/embedded YAML fixtures.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from textwrap import dedent
from typing import Any

import platformdirs
import pytest
from dynaconf import DynaconfFormatError
from pydantic import ValidationError

from mem_core.config import (
    ClusterConfig,
    EmbeddingPreset,
    JudgePreset,
    Settings,
    SyncConfig,
    WikiConfig,
    WikiPreset,
    load_settings,
    user_settings_file,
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


@pytest.fixture()
def user_config_dir_redirect(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect the platformdirs user-config location at a temporary dir.

    Keeps default-path loads hermetic: a real user settings file (if
    any) is never read, and expectations are computed from the
    redirected location instead of hard-coded paths (invariant 6).
    """
    cfg = tmp_path / "user-config"
    monkeypatch.setattr(platformdirs, "user_config_dir", lambda appname=None, **kw: cfg)
    return cfg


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


# ---------------------------------------------------------------------------
# Tests — segment 3.5: sync config, user-level merge, judge presets
# ---------------------------------------------------------------------------


def test_sync_defaults_offline_unchanged(user_config_dir_redirect: Path) -> None:
    """Default load keeps the offline default: no cluster configured.

    The redirected user dir holds no settings file, so dynaconf skips
    it silently and the package defaults stand: ``sync`` fully
    defaulted (off, no clusters) — nothing on the write path or in the
    CLI reads the block yet.

    Deliberate 3.20 update (stage gate J, 2026-12-19): this test used
    to assert ``judge_presets == {}``.  Gate J calibrated the
    candidates against the labelled fixture and pinned the cheapest
    PASSING cloud candidate — ``gemma4-31b`` (``gemma4:31b`` via
    ollama-cloud) — as ``sync.judge.active_preset``, with the gate
    result recorded beside it in ``settings.yaml``.  The judge stays
    opt-in: ``enabled`` is still ``False`` and no runtime path reads
    the block while the judge is off.
    """
    settings = load_settings()  # default path: package + (absent) user file

    assert settings.sync.outbox_threshold == 200
    assert settings.sync.source_paths is False
    assert settings.sync.observer == ""
    assert settings.sync.judge.enabled is False
    assert settings.sync.judge.active_preset == "gemma4-31b"
    assert settings.sync.clusters == {}
    preset = settings.judge_presets["gemma4-31b"]
    assert preset.model_id == "gemma4:31b"
    assert preset.engine == "openai"
    assert preset.base_url == "https://ollama.com/v1"
    assert preset.api_key_env == "OLLAMA_API_KEY"
    assert preset.timeout == 60.0


def test_user_settings_file_merged_over_package_defaults(
    user_config_dir_redirect: Path,
) -> None:
    """A user-level file merges over the package defaults (default load).

    Non-colliding top-level keys coexist; the user's colliding top-level
    key wins — dynaconf merges shallowly at top level.
    """
    remote = "git@github.com:acme/team-otter-memory.git"
    user_config_dir_redirect.mkdir(parents=True)
    (user_config_dir_redirect / "settings.yaml").write_text(
        dedent(f"""\
            batch_size: 64
            sync:
              clusters:
                team-otter:
                  remote: "{remote}"
                  projects: ["memcore"]
        """)
    )

    settings = load_settings()

    assert settings.batch_size == 64  # user key wins
    assert "mxbai" in settings.presets  # package key survives
    assert settings.sync.clusters["team-otter"].remote == remote


def test_user_file_with_only_sync_clusters_validates(
    user_config_dir_redirect: Path,
) -> None:
    """A user file containing only ``sync.clusters`` validates.

    Every ``SyncConfig`` field carries a default, so the user's
    ``sync:`` block — which replaces the package's wholesale under the
    shallow top-level merge — validates with the omitted keys refilled
    by the pydantic defaults.  An empty ``local_project`` defaults to
    the cluster's dict key, with the key's case preserved.
    """
    user_config_dir_redirect.mkdir(parents=True)
    (user_config_dir_redirect / "settings.yaml").write_text(
        dedent("""\
            sync:
              clusters:
                team-otter:
                  remote: "git@github.com:acme/team-otter-memory.git"
                  projects: ["memcore"]
                Personal:
                  remote: "git@github.com:me/personal-memory.git"
                  projects: ["searches", "questions", "notes"]
        """)
    )

    settings = load_settings()

    team = settings.sync.clusters["team-otter"]
    assert team.remote == "git@github.com:acme/team-otter-memory.git"
    assert team.branch == "main"  # default (omitted by the user file)
    assert team.projects == ["memcore"]
    assert team.local_project == "team-otter"  # defaults to cluster name
    personal = settings.sync.clusters["Personal"]
    assert personal.local_project == "Personal"  # dict-key case preserved
    assert settings.sync.outbox_threshold == 200  # pydantic default refills
    assert settings.sync.judge.enabled is False
    assert settings.batch_size == 32  # package default stands


def test_explicit_path_load_is_hermetic(
    yaml_default: Path, user_config_dir_redirect: Path
) -> None:
    """An explicit ``settings_path`` loads that file only — no user merge.

    Keeps tests and deployments independent of the host's user
    configuration even when a real user settings file exists.
    """
    user_config_dir_redirect.mkdir(parents=True)
    (user_config_dir_redirect / "settings.yaml").write_text("batch_size: 99\n")

    settings = load_settings(yaml_default)

    assert settings.batch_size == 32


def test_dynaconf_env_override_applies_over_merged_files(
    user_config_dir_redirect: Path,
) -> None:
    """``DYNACONF_`` env overrides still apply on a merged default load.

    Environment overrides stay last: they win over both the package
    defaults and the user-level file.
    """
    user_config_dir_redirect.mkdir(parents=True)
    (user_config_dir_redirect / "settings.yaml").write_text("batch_size: 64\n")

    os.environ["DYNACONF_BATCH_SIZE"] = "128"
    try:
        settings = load_settings()
        assert settings.batch_size == 128
    finally:
        os.environ.pop("DYNACONF_BATCH_SIZE", None)


_JUDGE_PRESET_YAML = _YAML_DEFAULT + dedent("""\
    sync:
      judge:
        enabled: true
        active_preset: "ollama-cloud"
    judge_presets:
      ollama-cloud:
        model_id: "glm-5.3-flash"
        engine: "openai"
        base_url: "@format {env[MEM_CORE_JUDGE_BASE_URL]}"
        api_key_env: "OLLAMA_CLOUD_API_KEY"
        timeout: 30.0
""")


def test_judge_preset_template_resolves_from_env(tmp_path: Path) -> None:
    """A ``@format`` template in ``judge_presets`` resolves from the
    environment before validation (dynaconf resolves at ``as_dict()``).

    ``sync.judge.active_preset`` selects the preset by name from the
    top-level ``judge_presets`` table.
    """
    p = tmp_path / "judge_settings.yaml"
    p.write_text(_JUDGE_PRESET_YAML)

    os.environ["MEM_CORE_JUDGE_BASE_URL"] = "https://judge.example/v1"
    try:
        settings = load_settings(p)
    finally:
        os.environ.pop("MEM_CORE_JUDGE_BASE_URL", None)

    preset = settings.judge_presets["ollama-cloud"]
    assert preset.base_url == "https://judge.example/v1"
    assert preset.model_id == "glm-5.3-flash"
    assert preset.engine == "openai"
    assert preset.api_key_env == "OLLAMA_CLOUD_API_KEY"
    assert preset.timeout == 30.0
    assert settings.sync.judge.enabled is True
    assert settings.sync.judge.active_preset == "ollama-cloud"


def test_judge_preset_template_unset_env_raises(tmp_path: Path) -> None:
    """A ``@format`` template with an UNSET env var raises
    ``DynaconfFormatError`` at load — this is why the package
    ``settings.yaml`` ships ``judge_presets`` empty and no live
    templates (they would crash every load on a fresh machine).
    """
    p = tmp_path / "judge_settings.yaml"
    p.write_text(_JUDGE_PRESET_YAML)
    os.environ.pop("MEM_CORE_JUDGE_BASE_URL", None)

    with pytest.raises(DynaconfFormatError):
        load_settings(p)


def test_sync_and_judge_model_defaults() -> None:
    """``SyncConfig`` carries a default for every field; ``ClusterConfig``
    requires ``remote`` and forbids unknown keys (typo guard for user
    files); ``JudgePreset`` defaults mirror ``EmbeddingPreset``'s
    optional fields.
    """
    sync = SyncConfig()
    assert sync.outbox_threshold == 200
    assert sync.source_paths is False
    assert sync.observer == ""
    assert sync.judge.enabled is False
    assert sync.judge.active_preset == ""
    assert sync.clusters == {}
    wiki = WikiConfig()
    assert wiki.enabled is False
    assert wiki.route_cos == 0.50
    assert wiki.debounce_stale_min_atoms == 3
    assert wiki.debounce_stale_days == 7
    assert wiki.run_cap_pages == 5
    assert wiki.max_atoms_per_page == 60
    assert wiki.max_input_chars_per_page == 16000
    assert wiki.max_body_chars == 3200
    assert wiki.max_summary_chars == 240
    assert wiki.active_preset == ""
    assert sync.wiki == wiki  # SyncConfig refills the whole wiki block

    sync = SyncConfig(clusters={"team": {"remote": "git@example.com:a/b.git"}})
    assert sync.clusters["team"].branch == "main"
    assert sync.clusters["team"].local_project == "team"

    with pytest.raises(ValidationError, match="remote"):
        ClusterConfig()
    with pytest.raises(ValidationError):
        ClusterConfig(remote="r", bogus=1)

    preset = JudgePreset(model_id="m")
    assert preset.engine == "openai"
    assert preset.base_url == ""
    assert preset.api_key_env == ""
    assert preset.timeout == 60.0


def test_user_settings_location_uses_platformdirs() -> None:
    """The user settings location resolves via platformdirs itself
    (invariant 6).  The expectation is computed through platformdirs —
    never a hard-coded path — so the test holds on all three platforms.
    """
    expected = Path(platformdirs.user_config_dir("mem-core")) / "settings.yaml"
    assert user_settings_file() == expected


# ---------------------------------------------------------------------------
# Tests — segment W6: wiki config and presets
# ---------------------------------------------------------------------------


def test_wiki_defaults_validate_without_wiki_block(
    user_config_dir_redirect: Path,
) -> None:
    """A settings file with NO ``sync.wiki`` block validates: the package
    ``sync`` block (and the pydantic defaults behind it) carry every
    wiki field, and the compile pass is off with the design §3.4
    cadence defaults explicit.
    """
    settings = load_settings()  # default path: package + (absent) user file

    wiki = settings.sync.wiki
    assert isinstance(wiki, WikiConfig)
    assert wiki.enabled is False
    assert wiki.route_cos == 0.50
    assert wiki.debounce_stale_min_atoms == 3
    assert wiki.debounce_stale_days == 7
    assert wiki.run_cap_pages == 5
    assert wiki.max_atoms_per_page == 60
    assert wiki.max_input_chars_per_page == 16000
    assert wiki.max_body_chars == 3200
    assert wiki.max_summary_chars == 240
    assert wiki.active_preset == "lemonade-qwen4"  # pinned in the package file
    # The pinned key resolves against the package wiki_presets table.
    preset = settings.wiki_presets[wiki.active_preset]
    assert preset.model_id == "Qwen4-35B-A3B-UD-Q6_K_XL-Loom"
    assert preset.engine == "openai"
    assert preset.base_url == "http://localhost:13305/v1"
    assert preset.api_key_env == "LEMONADE_API_KEY"
    assert preset.timeout == 60.0
    # The commented ollama-cloud preset is NOT in the live table.
    assert "ollama-cloud-glm-5.4" not in settings.wiki_presets


def test_user_file_enables_wiki_and_resolves_preset(
    user_config_dir_redirect: Path,
) -> None:
    """A user file setting ``sync.wiki.enabled`` true plus a preset key
    resolves: the shallow top-level merge replaces the user's ``sync:``
    block wholesale, the wiki block inside it wins, and the package
    ``wiki_presets`` table (a non-colliding top-level key) supplies the
    named preset.
    """
    user_config_dir_redirect.mkdir(parents=True)
    (user_config_dir_redirect / "settings.yaml").write_text(
        dedent("""\
            sync:
              wiki:
                enabled: true
                active_preset: "lemonade-qwen4"
        """)
    )

    settings = load_settings()

    assert settings.sync.wiki.enabled is True
    assert settings.sync.wiki.active_preset == "lemonade-qwen4"
    # Omitted wiki keys refill from the pydantic defaults.
    assert settings.sync.wiki.route_cos == 0.50
    assert settings.sync.wiki.max_body_chars == 3200
    preset = settings.wiki_presets[settings.sync.wiki.active_preset]
    assert isinstance(preset, WikiPreset)
    assert preset.base_url == "http://localhost:13305/v1"


def test_user_file_with_only_sync_clusters_keeps_wiki_defaults(
    user_config_dir_redirect: Path,
) -> None:
    """A user file setting ONLY ``sync.clusters`` keeps every wiki
    default — the known shallow-merge behavior asserted: the user's
    ``sync:`` block replaces the package's wholesale, so the wiki keys
    the user omits refill from the pydantic field defaults (which
    therefore carry the design §3.4 numbers), and ``active_preset``
    resets to the pydantic default empty string (the judge precedent:
    the package pins the key, the pydantic default is "no model").
    """
    user_config_dir_redirect.mkdir(parents=True)
    (user_config_dir_redirect / "settings.yaml").write_text(
        dedent("""\
            sync:
              clusters:
                team-otter:
                  remote: "git@github.com:acme/team-otter-memory.git"
        """)
    )

    settings = load_settings()

    wiki = settings.sync.wiki
    assert wiki.enabled is False
    assert wiki.route_cos == 0.50
    assert wiki.debounce_stale_min_atoms == 3
    assert wiki.debounce_stale_days == 7
    assert wiki.run_cap_pages == 5
    assert wiki.max_atoms_per_page == 60
    assert wiki.max_input_chars_per_page == 16000
    assert wiki.max_body_chars == 3200
    assert wiki.max_summary_chars == 240
    assert wiki.active_preset == ""  # pydantic default, not the package pin
    # The package wiki_presets table survives (non-colliding top-level).
    assert "lemonade-qwen4" in settings.wiki_presets
    # The clusters themselves still land.
    assert settings.sync.clusters["team-otter"].remote == (
        "git@github.com:acme/team-otter-memory.git"
    )


@pytest.mark.parametrize(
    "field_name",
    ["model_id", "engine", "base_url", "api_key_env", "timeout"],
)
def test_wiki_preset_fields_mirror_judge_preset(field_name: str) -> None:
    """``WikiPreset`` mirrors ``JudgePreset``'s field scheme exactly —
    same names, same types, same defaults (design §3.1: the wiki
    compiler is preset-driven like the judge).
    """
    assert set(WikiPreset.model_fields) == set(JudgePreset.model_fields)
    wiki_field = WikiPreset.model_fields[field_name]
    judge_field = JudgePreset.model_fields[field_name]
    assert wiki_field.annotation is judge_field.annotation
    assert wiki_field.default == judge_field.default


def test_wiki_unknown_preset_key_raises_typed_error() -> None:
    """A non-empty ``sync.wiki.active_preset`` naming no key in
    ``wiki_presets`` raises a typed pydantic error at load — the
    compile pass never discovers a missing preset at run time.
    """
    data: dict[str, Any] = {
        "presets": {
            "mxbai": {
                "model_id": "mixedbread-ai/mxbai-embed-large-v1",
                "dim": 1024,
                "window_tokens": 512,
                "query_prefix": "",
            }
        },
        "active_preset": "mxbai",
        "batch_size": 32,
        "cache_dir": "/tmp/cache",
        "fusion": {"k": 61},
        "retrieval": {"k": 3},
        "window_policy": "full",
        "source_topics": {},
        "default_topic": "uncategorized",
        "wiki_presets": {
            "some-other": {
                "model_id": "m",
                "engine": "openai",
                "base_url": "http://localhost:1/v1",
                "api_key_env": "",
                "timeout": 60.0,
            }
        },
        "sync": {"wiki": {"enabled": True, "active_preset": "lemonade-qwen4"}},
    }

    with pytest.raises(ValidationError, match="wiki_presets"):
        Settings(**data)


def test_wiki_extra_field_rejected() -> None:
    """``extra='forbid'`` on ``WikiConfig`` rejects a mistyped wiki key
    (the typo guard for user files — same convention as ClusterConfig).
    """
    with pytest.raises(ValidationError, match="route_coss"):
        WikiConfig(route_coss=0.6)
    with pytest.raises(ValidationError):
        WikiConfig(enabled=False, debounce_stale_dayz=7)


def test_wiki_preset_extra_field_rejected() -> None:
    """``WikiPreset`` carries the same strict/forbid convention."""
    with pytest.raises(ValidationError):
        WikiPreset(model_id="m", model_ids="typo")
