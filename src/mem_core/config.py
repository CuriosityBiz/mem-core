"""Configuration object for mem_core.

Loads YAML defaults via dynaconf, merges an optional user-level
settings file (platformdirs-resolved) and environment variable
overrides (prefixed ``DYNACONF_``), and validates the merged result
with pydantic.  Every tunable lives in ``settings.yaml`` — nothing
is hard-coded as a literal anywhere else in the codebase.

Design sources: design.md §3 (fusion constant), §5 (config object —
model presets, cache dir, batch size), §9 (window policy, source→topic
map, query prefixes), plan ACTIVE.md §3.5 (palace ↔ project routing).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import platformdirs
from dynaconf import Dynaconf  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field, model_validator

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class EmbeddingPreset(BaseModel):
    """A single embedding model preset.

    Attributes:
        model_id: HuggingFace model identifier (e.g.
            ``"mixedbread-ai/mxbai-embed-large-v1"``).
        dim: Output vector dimension.
        window_tokens: Token window size for the model.
        query_prefix: Prefix to prepend to query texts before embedding.
            Empty string when the model requires no prefix.
        engine: Backend engine to use. Defaults to ``"sentence_transformers"``
            for HuggingFace-based embedding providers. Set to ``"openai"``
            for OpenAI-compatible API servers (e.g. Lemonade GGUF).
        base_url: Base URL for the embedding API.  Empty string falls back
            to the provider's built-in default.  Used by OpenAI-compatible
            providers to point at a local server (e.g. Lemonade).
        api_key_env: Name of the environment variable that carries the API
            key for the provider.  Empty string means "no key needed".
        timeout: Request timeout in seconds.  Defaults to ``60.0``.

    Note:
        When ``engine`` is ``"openai"`` the model runs GGUF-quantised (via
        the GGUF engine) which is **not** bit-identical to the fp32
        ``sentence_transformers`` embedding.  Switching between these
        presets requires a full re-embed (segment 1.18) with ``RESULTS``
        provenance — existing vectors become incompatible.  The runtime
        warning is emitted when the GGUF engine is actually constructed
        (in OpenAIEmbeddingProvider.__init__), not when presets are
        validated — a defined-but-inactive GGUF preset (e.g.
        ``lemonade-embed``) must not warn at every config load.
    """

    model_id: str
    dim: int
    window_tokens: int
    query_prefix: str
    engine: str = "sentence_transformers"
    base_url: str = ""
    api_key_env: str = ""
    timeout: float = 60.0


class JudgePreset(BaseModel):
    """A single judge (LLM) preset — a named table like the embedding
    presets (top-level ``judge_presets`` in settings.yaml).

    Each entry names the model, the harness that serves it (engine +
    base_url) and how to call it.  A value may be a dynaconf template
    (``"@format {env[VAR]}"``); the loader resolves templates from the
    environment before validation, so a deployment supplies its own
    endpoint or key through the environment.

    Attributes:
        model_id: Identifier of the judge model as the harness serves it.
        engine: Backend engine to use.  Both harness families in the
            plan are OpenAI-compatible endpoints, so that is the default.
        base_url: Base URL of the judge endpoint.  Empty string falls
            back to the provider's built-in default.
        api_key_env: Name of the environment variable that carries the
            API key for the provider.  Empty string means "no key needed".
        timeout: Request timeout in seconds.  Defaults to ``60.0``.
    """

    model_id: str
    engine: str = "openai"
    base_url: str = ""
    api_key_env: str = ""
    timeout: float = 60.0


class FusionConfig(BaseModel):
    """Fusion policy configuration.

    Attributes:
        k: RRF constant.  The literature default is 61, used as-is.
    """

    k: int = Field(ge=1)


class RetrievalConfig(BaseModel):
    """Retrieval configuration.

    Attributes:
        k: Default number of results to return from retrieval.
        fetch_max_chars: Maximum content characters per fetched memory
            (``None`` = no per-memory limit).
        fetch_history_max_chars: Maximum characters in the full history response.
    """

    k: int = Field(ge=1)
    fetch_max_chars: int | None = None
    fetch_history_max_chars: int = Field(default=16_384, ge=2048)


class VectorIndexConfig(BaseModel):
    """Startup selection for the derived vector index.

    SQLite remains the canonical memory store and lexical index for either
    backend. LanceDB is an optional, local-only vector index; an empty path
    derives a sibling directory from the canonical database filename.
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    backend: Literal["sqlite_vec", "lancedb"] = "sqlite_vec"
    lancedb_path: str = ""
    lancedb_table: str = Field(default="memories", pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    store_cache_max: int = Field(
        default=8,
        ge=1,
        description=(
            "Maximum number of store tuples cached by the MCP server "
            "process-level cache (LRU by-replacement).  Tuned via "
            "vector_index.store_cache_max in settings.yaml."
        ),
    )


class JudgeConfig(BaseModel):
    """The ``sync.judge`` block — the judge pass, off by default.

    The preset is a recommendation, not a rule (plan ACTIVE.md §3.5;
    segment 7.6 records the calibrated default for :attr:`active_preset`
    later).

    Attributes:
        enabled: Opt-in switch for the judge pass.  False by default
            (invariant 3 — offline by default).
        active_preset: Key into :attr:`Settings.judge_presets` selecting
            the judge model by name.  Empty string means no model chosen.
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    enabled: bool = False
    active_preset: str = ""


class PalaceConfig(BaseModel):
    """One palace — a remote git repository that memories sync with.

    Attributes:
        remote: Any git remote: SSH, HTTPS or a local path.  Required —
            both plan examples declare it.
        branch: Branch to sync.  Defaults to ``"main"`` (the personal
            palace example omits it).
        projects: Local projects pushed to this palace; each is a wing
            in the palace.
        local_project: Local scope that pulled memories land in.  Empty
            string means "the palace name" — resolved to the palace's
            dict key by :class:`SyncConfig`'s validator, because
            pydantic does not pass dict keys into item validators.
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    remote: str
    branch: str = "main"
    projects: list[str] = Field(default_factory=list)
    local_project: str = ""


class SyncConfig(BaseModel):
    """The ``sync`` block — palace ↔ project routing configuration.

    Every field carries a default so a user settings file containing
    only ``sync.palaces`` validates: dynaconf merges a user-level file
    shallowly at top level, so a user ``sync:`` block replaces the
    package ``sync:`` block wholesale and the pydantic defaults refill
    whatever the user file omits (the package defaults in settings.yaml
    equal these field defaults, so nothing resets silently).

    Rules that keep this small (plan ACTIVE.md §3.5): a palace is one
    local scope on pull (:attr:`PalaceConfig.local_project`), pulls
    never propagate onward — ``local_project`` is excluded from the
    push set — and pulled topics are namespaced locally
    (``<palace>:<topic_id>``).

    Attributes:
        outbox_threshold: Starting guess — the sync loop runs early at
            this many pending rows.
        source_paths: Share provenance.source_uri verbatim (False =
            basename only).
        observer: Empty string means the checkout's git user.name.
        judge: The judge pass (Stage J), off by default.
        palaces: Palaces keyed by name.
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    outbox_threshold: int = Field(default=200, ge=1)
    source_paths: bool = False
    observer: str = ""
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    palaces: dict[str, PalaceConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _fill_local_projects(self) -> SyncConfig:
        """Resolve an empty ``local_project`` to the palace's dict key.

        The palace name is the dict key, which pydantic does not pass
        into item validators — an empty (defaulted) ``local_project``
        therefore defaults to the palace name here.
        """
        for name, palace in self.palaces.items():
            if not palace.local_project:
                palace.local_project = name
        return self


class Settings(BaseModel):
    """Top-level configuration for mem_core.

    All tunables are sourced from the merged settings dict (YAML
    defaults + environment variable override).  Validation happens
    on construction via pydantic.

    Attributes:
        presets: Named embedding presets (``{"mxbai": EmbeddingPreset, ...}``).
        active_preset: The key into ``presets`` to use at runtime.
        batch_size: Fixed batch size for embedding calls (mandatory: 32).
        cache_dir: Directory where HF models are cached on first download.
        fusion: Fusion policy (RRF constant, etc.).
        retrieval: Retrieval defaults (k, etc.).
        vector_index: Startup vector engine and optional local LanceDB location.
        window_policy: Window policy for document chunking —
            ``"full"``, ``"dual"``, or ``"split"``.
        chunk_cap: Maximum token count per chunk (tiktoken counting).
            The Storer clamps this to the active preset's
            ``window_tokens`` when the model window is smaller, so no
            chunk is ever silently truncated by the embedding model.
            Documented default: 8192 (``DEFAULT_CHUNK_CAP`` in chunking).
        source_topics: Map of source identifier → topic id.
        default_topic: Topic used when a source is not in ``source_topics``.
        sync: Palace ↔ project routing configuration (plan ACTIVE.md
            §3.5), off and empty by default.
        judge_presets: Named judge presets (``{"ollama-cloud":
            JudgePreset, ...}``) selected by name from
            :attr:`SyncConfig.judge` ``active_preset``.  Empty by
            default; templates inside are resolved from the environment
            by the loader before validation.
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    presets: dict[str, EmbeddingPreset]
    active_preset: str
    batch_size: int = Field(ge=1)
    cache_dir: str = Field(
        description="Directory where HF models are cached on first download. "
        "Expands ``~`` to the user's cache directory via ``Path.expanduser()`` "
        "(platformdirs-based canonicalisation is deferred per invariant 6)."
    )
    fusion: FusionConfig
    retrieval: RetrievalConfig
    vector_index: VectorIndexConfig = Field(default_factory=VectorIndexConfig)
    window_policy: str = Field(pattern=r"^(full|dual|split)$")
    chunk_cap: int = Field(default=8192, ge=1)
    source_topics: dict[str, str]
    default_topic: str
    sync: SyncConfig = Field(default_factory=SyncConfig)
    judge_presets: dict[str, JudgePreset] = Field(default_factory=dict)

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_preset(self, name: str = "") -> EmbeddingPreset:
        """Return the active preset (or *name* if given).

        Args:
            name: Override the active preset.  If empty string, returns
                the preset keyed by :attr:`active_preset`.

        Returns:
            The requested :class:`EmbeddingPreset`.

        Raises:
            KeyError: If *name* is not in :attr:`presets`.
        """
        key = name or self.active_preset
        return self.presets[key]

    @property
    def active(self) -> EmbeddingPreset:
        """Shorthand for ``get_preset()`` (active preset)."""
        return self.get_preset()

    @property
    def cache_dir_path(self) -> Path:
        """Expanded cache directory path (``~`` resolved via ``expanduser``)."""
        return Path(self.cache_dir).expanduser()


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

_SETTINGS_DIR: Path = Path(__file__).resolve().parent
_APP_NAME = "mem-core"


def user_settings_file() -> Path:
    """Path of the user-level settings file.

    Resolved via :func:`platformdirs.user_config_dir` (invariant 6 —
    no hard-coded paths): the per-platform user-config directory for
    the ``mem-core`` application (e.g. ``~/.config/mem-core`` on Linux,
    ``~/Library/Application Support/mem-core`` on macOS, ``%LOCALAPPDATA%``
    on Windows) plus ``settings.yaml``.

    The file is optional: dynaconf silently skips it when absent, so a
    fresh machine works without a user directory.

    Returns:
        The resolved path (the file need not exist).
    """
    return Path(platformdirs.user_config_dir(_APP_NAME)) / "settings.yaml"


def load_settings(settings_path: str | Path | None = None) -> Settings:
    """Load and validate the mem_core configuration.

    Reads YAML defaults via dynaconf, which automatically merges
    ``DYNACONF_``-prefixed environment variables — applied last, over
    every loaded file — then validates the merged dict against the
    :class:`Settings` pydantic model.

    Loading is hermetic for an explicit *settings_path*: only that file
    is read (no user-level merge), which keeps tests and deployments
    independent of the host's user configuration.  The default load
    merges the optional user-level settings file
    (:func:`user_settings_file`) over the package defaults: non-
    colliding top-level keys coexist, a colliding top-level block is
    replaced wholesale by the user's, and the pydantic defaults refill
    whatever the user file omits.

    Args:
        settings_path: Optional override for the YAML settings file.
            Defaults to ``settings.yaml`` alongside this module plus
            the user-level settings file.

    Returns:
        A validated :class:`Settings` instance.

    Raises:
        FileNotFoundError: If the settings file does not exist.
        dynaconf.DynaconfFormatError: If a ``@format`` template in the
            loaded settings references an unset environment variable.
        pydantic.ValidationError: When merged settings fail validation
            (e.g. missing required fields, wrong types, bad enum values).
    """
    path = Path(settings_path) if settings_path else _SETTINGS_DIR / "settings.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Settings file not found: {path}")

    settings_files = [str(path)]
    if settings_path is None:
        # Default load: merge the user-level file over package defaults.
        # dynaconf skips a missing user file silently; DYNACONF_ env
        # overrides still apply last, over every file.
        settings_files.append(str(user_settings_file()))

    # Dynaconf handles DYNACONF_ env overrides natively — no manual merge needed.
    raw: dict[str, Any] = {
        k.lower(): v
        for k, v in Dynaconf(settings_files=settings_files).as_dict().items()
        if not k.endswith("_FOR_DYNACONF") and k != "RENAMED_VARS"
    }

    return Settings(**raw)


# ---------------------------------------------------------------------------
# Module-level cache
# ---------------------------------------------------------------------------

_settings: Settings | None = None


def get_settings() -> Settings:
    """Return the module-level cached :class:`Settings` singleton.

    Loads on first call; subsequent calls return the cached instance.
    Use :func:`reload_settings` in tests to clear the cache.

    Returns:
        The validated :class:`Settings` instance.
    """
    global _settings
    if _settings is None:
        _settings = load_settings()
    return _settings


def reload_settings() -> None:
    """Clear the cached :class:`Settings` instance.

    Intended for tests that need a fresh load with different env vars
    or a different settings file.
    """
    global _settings
    _settings = None
