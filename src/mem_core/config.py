"""Configuration object for mem_core.

Loads YAML defaults via dynaconf, merges with environment variable
overrides (prefixed ``DYNACONF_``), and validates the merged result
with pydantic.  Every tunable lives in ``settings.yaml`` — nothing
is hard-coded as a literal anywhere else in the codebase.

Design sources: design.md §3 (fusion constant), §5 (config object —
model presets, cache dir, batch size), §9 (window policy, source→topic
map, query prefixes).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from dynaconf import Dynaconf  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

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

    The shipped default is ``sqlite_vec`` — the bundled ``settings.yaml``
    and this model's field default AGREE (owner decision 2026-12-20, plan
    §11); ``lancedb`` is the opt-in engine (pair it with ``lexical_index``
    on ``lancedb``).  SQLite remains the canonical memory store under
    either choice, and an empty ``lancedb_path`` derives a sibling
    directory from the canonical database filename.

    Single-copy embeddings (plan §10, L5b) are unchanged by the default
    restoration: stored vectors live ONLY in the Lance table — the SQLite
    ``memories`` table keeps no embedding BLOBs (migration 005).  BOTH
    engines therefore need the ``lancedb`` extra: ``sqlite_vec`` DERIVES
    its vec0 mirror from the shared Lance table (plan §10.3), so the
    default install still needs it.  The pre-L5 ``exact_scan`` backend is
    RETIRED (its SQL-side scorer read the dropped BLOB column; Lance flat
    search and the derived vec0 mirror cover the exact-scan role).
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    backend: Literal["sqlite_vec", "lancedb"] = "sqlite_vec"

    @field_validator("backend", mode="before")
    @classmethod
    def _reject_retired_backends(cls, value: object) -> object:
        """Typed, actionable error for the retired ``exact_scan`` backend.

        A generic pydantic Literal error does not say WHY the value is
        gone; this names the retirement and points at the live engines —
        ``sqlite_vec`` (the default engines, whose vec0 mirror derives
        from the shared Lance table) or ``lancedb`` (the opt-in).  Same
        message style as the coupling validator on :class:`Settings`.
        """
        if value == "exact_scan":
            raise ValueError(
                "vector_index.backend='exact_scan' is RETIRED under "
                "single-copy embeddings (plan 2026-12-19 §10, L5b): its "
                "SQL-side scorer read the dropped memories.embedding BLOB "
                "column.  Use 'sqlite_vec' (the default engines — its "
                "vec0 mirror derives from the shared Lance table) or "
                "'lancedb' (the opt-in — both legs on one Lance table)."
            )
        return value

    lancedb_path: str = ""
    lancedb_table: str = Field(default="memories", pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    lancedb_ann: Literal["none", "ivf_pq"] = "none"
    """Vector index build mode for LanceDB (plan §3.3).

    ``"none"`` keeps the default exact flat search (no vector index,
    ``bypass_vector_index``) whose parity with sqlite-vec is a bit-identity
    gate. ``"ivf_pq"`` is a quality-gated opt-in: it builds a LanceDB
    IVF_PQ index and equivalence is reported as measured recall vs flat,
    never as bit-identity. Ignored by the sqlite_vec backend.
    """
    lancedb_nprobes: int | None = Field(default=None, ge=1)
    """IVF probe count for ANN queries; ``None`` uses the engine default.

    Passed to the query only when an ANN index exists (``lancedb_ann``
    != ``"none"``); ignored otherwise. Tuned via
    ``vector_index.lancedb_nprobes`` in settings.yaml.

    Honesty note: nprobes had no measurable effect on lancedb 0.42.1
    (recall within build jitter for nprobes 1..256 at 1k rows); the
    measured recall-vs-flat number is the quality gate for this opt-in,
    not nprobes.
    """
    lancedb_compact_fragments: int = Field(default=100, ge=1)
    """Fragment-compaction threshold for the Lance fast path (L5b).

    Per-memory ``merge_insert`` writes each become their own Lance
    fragment; when the table holds MORE than this many fragments, the
    write path calls ``table.optimize()`` to compact them (preserving the
    native FTS and ANN indices).  Default 100 matches the engine's own
    "100 small fragments" warning point; the L4 reviewer probe measured
    121 fragments → 71.5 ms flat search at 2k rows vs 2.6 ms after
    optimize().  Applies to BOTH engines — the sqlite_vec default
    double-writes through the same Lance table (plan §10.3).
    """
    store_cache_max: int = Field(
        default=8,
        ge=1,
        description=(
            "Maximum number of store tuples cached by the MCP server "
            "process-level cache (LRU by-replacement).  Tuned via "
            "vector_index.store_cache_max in settings.yaml."
        ),
    )


class LexicalIndexConfig(BaseModel):
    """Startup selection for the derived lexical index.

    The shipped default is ``fts5`` — the bundled ``settings.yaml`` and
    this model's field default AGREE (owner decision 2026-12-20, plan
    §11).  Lance native FTS is the opt-in engine: it reads the SAME Lance
    table that carries the vector leg, so selecting it requires
    ``vector_index.backend: "lancedb"`` (validated on :class:`Settings`).
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    backend: Literal["fts5", "lancedb"] = "fts5"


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
        vector_index: Startup vector engine (``sqlite_vec`` shipped
            default, ``lancedb`` opt-in) and local LanceDB location.
        lexical_index: Startup lexical engine (``fts5`` shipped default,
            ``lancedb`` opt-in; Lance lexical requires Lance vector —
            shared table).
        window_policy: Window policy for document chunking —
            ``"full"``, ``"dual"``, or ``"split"``.
        chunk_cap: Maximum token count per chunk (tiktoken counting).
            The Storer clamps this to the active preset's
            ``window_tokens`` when the model window is smaller, so no
            chunk is ever silently truncated by the embedding model.
            Documented default: 8192 (``DEFAULT_CHUNK_CAP`` in chunking).
        source_topics: Map of source identifier → topic id.
        default_topic: Topic used when a source is not in ``source_topics``.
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
    lexical_index: LexicalIndexConfig = Field(default_factory=LexicalIndexConfig)
    window_policy: str = Field(pattern=r"^(full|dual|split)$")
    chunk_cap: int = Field(default=8192, ge=1)
    source_topics: dict[str, str]
    default_topic: str

    @model_validator(mode="after")
    def _check_lexical_lance_shares_vector_table(self) -> Settings:
        """Lance lexical reads the shared Lance table (plan 2026-12-19 §1.1).

        Both retrieval legs live in one Lance table, so Lance lexical over
        a non-Lance vector store would have no table to read — a typed
        config error beats a runtime surprise.
        """
        if (
            self.lexical_index.backend == "lancedb"
            and self.vector_index.backend != "lancedb"
        ):
            raise ValueError(
                "lexical_index.backend='lancedb' requires "
                "vector_index.backend='lancedb' — both retrieval legs "
                "share one Lance table (plan 2026-12-19 §1.1); opt both "
                "legs in together (DYNACONF_VECTOR_INDEX__BACKEND=lancedb "
                "+ DYNACONF_LEXICAL_INDEX__BACKEND=lancedb) or keep the "
                "default engines (sqlite_vec + fts5)"
            )
        return self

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


def load_settings(settings_path: str | Path | None = None) -> Settings:
    """Load and validate the mem_core configuration.

    Reads YAML defaults via dynaconf, which automatically merges
    ``DYNACONF_``-prefixed environment variables, then validates the
    merged dict against the :class:`Settings` pydantic model.

    Args:
        settings_path: Optional override for the YAML settings file.
            Defaults to ``settings.yaml`` alongside this module.

    Returns:
        A validated :class:`Settings` instance.

    Raises:
        FileNotFoundError: If the settings file does not exist.
        pydantic.ValidationError: When merged settings fail validation
            (e.g. missing required fields, wrong types, bad enum values).
    """
    path = Path(settings_path) if settings_path else _SETTINGS_DIR / "settings.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Settings file not found: {path}")

    # Dynaconf handles DYNACONF_ env overrides natively — no manual merge needed.
    raw: dict[str, Any] = {
        k.lower(): v
        for k, v in Dynaconf(settings_files=[str(path)]).as_dict().items()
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
