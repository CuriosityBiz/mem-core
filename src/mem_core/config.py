"""Configuration object for mem_core.

Loads YAML defaults via dynaconf, merges an optional user-level
settings file (platformdirs-resolved) and environment variable
overrides (prefixed ``DYNACONF_``), and validates the merged result
with pydantic.  Every tunable lives in ``settings.yaml`` — nothing
is hard-coded as a literal anywhere else in the codebase.

Design sources: design.md §3 (fusion constant), §5 (config object —
model presets, cache dir, batch size), §9 (window policy, source→topic
map, query prefixes), plan ACTIVE.md §3.5 (cluster ↔ project routing).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import platformdirs
from dynaconf import Dynaconf  # type: ignore[import-untyped]
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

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


class WikiPreset(BaseModel):
    """A single wiki compiler (LLM) preset — a named table like the
    judge presets (top-level ``wiki_presets`` in settings.yaml).

    The field scheme MIRRORS :class:`JudgePreset` exactly (W6 design:
    ``mem_core/wiki/`` mirrors ``sync/judge/``) — same names, same
    defaults, same meaning — so an operator who knows one preset table
    knows the other.  A value may be a dynaconf template
    (``"@format {env[VAR]}"``); the loader resolves templates from the
    environment before validation.

    Attributes:
        model_id: Identifier of the compiler model as the harness
            serves it.
        engine: Backend engine to use.  Both harness families in the
            plan are OpenAI-compatible endpoints, so that is the default.
        base_url: Base URL of the compiler endpoint.  Empty string falls
            back to the provider's built-in default.
        api_key_env: Name of the environment variable that carries the
            API key for the provider.  Empty string means "no key needed".
        timeout: Request timeout in seconds.  Defaults to ``60.0``.
    """

    model_config = ConfigDict(strict=True, extra="forbid")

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
    """Startup selection for the vector index: STORE x ENGINE.

    The store x index matrix (plan 2026-12-21) separates WHERE stored
    vectors live (``store`` — the copy that is never rebuilt) from WHAT
    answers a search (``backend``).  The shipped default is the
    ALL-SQLITE cell: ``store="sqlite"`` with the ``sqlite_vec`` engine —
    the vec0 ``memories_vec`` table IS the store of record (vectors are
    written to it directly, search reads it), so the default install
    needs NO ``lancedb`` extra.  The bundled ``settings.yaml`` and this
    model's field defaults AGREE on store AND engines (owner decision
    2026-12-21; the L7 agreement lesson applies to the store key too).

    ``store="lance"`` keeps single-copy embeddings (plan 2026-12-19
    §10, L5b): the shared Lance table is the store of record, the SQLite
    ``memories`` table keeps no embedding BLOBs (migration 005), and the
    ``lancedb`` extra is REQUIRED on that path — ``sqlite_vec`` then
    DERIVES its vec0 mirror from the Lance table (plan §10.3) and
    ``lancedb`` searches the table directly.  An empty ``lancedb_path``
    derives a sibling directory from the canonical database filename.

    The store is an explicit axis: engines do not imply a store (plan
    2026-12-21 §2.1), and the engine x store x lexical matrix is
    validated on :class:`Settings` (plan §2.2).

    The pre-L5 ``exact_scan`` backend is RETIRED (its SQL-side scorer
    read the dropped BLOB column; Lance flat search and the vec0 table
    cover the exact-scan role).
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    store: Literal["lance", "sqlite"] = "sqlite"
    """Vector store of record — where the stored vectors live.

    ``"sqlite"`` (shipped default, owner-approved 2026-12-21): the vec0
    ``memories_vec`` table is the store of record; the ``lancedb`` extra
    is not needed.  ``"lance"``: the shared Lance table is the store of
    record and the vec0 table is a derived mirror reconciled from it at
    startup (plan 2026-12-19 §10.3); the ``lancedb`` extra is required.
    A config switch never deletes vectors — copy first, then switch
    authority (plan 2026-12-21 §3.4).
    """

    backend: Literal["sqlite_vec", "lancedb"] = "sqlite_vec"

    @field_validator("backend", mode="before")
    @classmethod
    def _reject_retired_backends(cls, value: object) -> object:
        """Typed, actionable error for the retired ``exact_scan`` backend.

        A generic pydantic Literal error does not say WHY the value is
        gone; this names the retirement and points at the live engines —
        ``sqlite_vec`` (the default engine — the vec0 table is the store
        under ``store='sqlite'``, a derived mirror under ``store='lance'``)
        or ``lancedb`` (the opt-in — requires ``store='lance'``).  Same
        message style as the store x engine matrix validator on
        :class:`Settings`.
        """
        if value == "exact_scan":
            raise ValueError(
                "vector_index.backend='exact_scan' is RETIRED under "
                "single-copy embeddings (plan 2026-12-19 §10, L5b): its "
                "SQL-side scorer read the dropped memories.embedding BLOB "
                "column.  Use 'sqlite_vec' (the default engine — the vec0 "
                "table is the store under store='sqlite', a derived mirror "
                "under store='lance') or 'lancedb' (the opt-in — requires "
                "store='lance')."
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
    """Startup selection for the lexical index engine.

    The shipped default is ``fts5`` — the bundled ``settings.yaml`` and
    this model's field default AGREE (owner decision 2026-12-20, plan
    §11).  Lance native FTS is the opt-in engine: it reads the Lance
    ``content`` column, so it requires a Lance table maintainer to
    exist — ``store="lance"`` (any vector engine) or
    ``vector_index.backend="lancedb"`` (plan 2026-12-21 §1.3,
    validated on :class:`Settings`).  It is never required by the
    all-sqlite default (``store="sqlite"`` + ``sqlite_vec`` keeps no
    Lance table).
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    backend: Literal["fts5", "lancedb"] = "fts5"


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


class WikiConfig(BaseModel):
    """The ``sync.wiki`` block — the wiki compile pass, off by default.

    Mirrors :class:`JudgeConfig` (design §3.1: ``mem_core/wiki/`` mirrors
    ``sync/judge/``, opt-in and off by default — invariant 1: the atom
    write path stays deterministic, the compile is a separate pass).  The
    cadence defaults are the design's anti-thrash numbers (design §3.4):
    fingerprint-then-debounce, a run cap, and per-page input/output caps
    (design §3.3 rule 6).

    Attributes:
        enabled: Opt-in switch for the compile pass.  False by default
            (offline by default, like the judge).
        route_cos: Cosine threshold for atom→page routing (design §3.2:
            an atom joins every page above this cosine, at most the top
            two).  Bounded to [0, 1].
        debounce_stale_min_atoms: A stale page compiles when it has this
            many or more new atoms (design §3.4 rule 2).
        debounce_stale_days: A stale page also compiles when its oldest
            new atom is this many days old (design §3.4 rule 2).
        run_cap_pages: At most this many pages compile per run,
            oldest-stale first (design §3.4 rule 3).
        max_atoms_per_page: At most this many atoms per page input —
            newest atoms win the last slots (design §3.3 rule 6, §3.4
            rule 3).
        max_input_chars_per_page: At most this many characters per page
            input (design §3.4 rule 3).
        max_body_chars: Compiled body without Sources is at most this
            many characters (design §3.3 rule 6).
        max_summary_chars: The one-line summary is at most this many
            characters (design §3.3 rule 5).
        active_preset: Key into :attr:`Settings.wiki_presets` selecting
            the compiler model by name.  Empty string means no model
            chosen (same convention as :attr:`JudgeConfig.active_preset`).
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    enabled: bool = False
    route_cos: float = Field(default=0.50, ge=0.0, le=1.0)
    debounce_stale_min_atoms: int = Field(default=3, ge=1)
    debounce_stale_days: int = Field(default=7, ge=1)
    run_cap_pages: int = Field(default=5, ge=1)
    max_atoms_per_page: int = Field(default=60, ge=1)
    max_input_chars_per_page: int = Field(default=16_000, ge=1)
    max_body_chars: int = Field(default=3_200, ge=1)
    max_summary_chars: int = Field(default=240, ge=1)
    active_preset: str = ""


class ClusterConfig(BaseModel):
    """One cluster — a remote git repository that memories sync with.

    Attributes:
        remote: Any git remote: SSH, HTTPS or a local path.  Required —
            both plan examples declare it.
        branch: Branch to sync.  Defaults to ``"main"`` (the personal
            cluster example omits it).
        projects: Local projects pushed to this cluster; each is a wing
            in the cluster.
        local_project: Local scope that pulled memories land in.  Empty
            string means "the cluster name" — resolved to the cluster's
            dict key by :class:`SyncConfig`'s validator, because
            pydantic does not pass dict keys into item validators.
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    remote: str
    branch: str = "main"
    projects: list[str] = Field(default_factory=list)
    local_project: str = ""


class SyncConfig(BaseModel):
    """The ``sync`` block — cluster ↔ project routing configuration.

    Every field carries a default so a user settings file containing
    only ``sync.clusters`` validates: dynaconf merges a user-level file
    shallowly at top level, so a user ``sync:`` block replaces the
    package ``sync:`` block wholesale and the pydantic defaults refill
    whatever the user file omits (the package defaults in settings.yaml
    equal these field defaults, so nothing resets silently).

    Rules that keep this small (plan ACTIVE.md §3.5): a cluster is one
    local scope on pull (:attr:`ClusterConfig.local_project`), pulls
    never propagate onward — ``local_project`` is excluded from the
    push set — and pulled topics are namespaced locally
    (``<cluster>:<topic_id>``).

    Attributes:
        outbox_threshold: Starting guess — the sync loop runs early at
            this many pending rows.
        source_paths: Share provenance.source_uri verbatim (False =
            basename only).
        observer: Empty string means the checkout's git user.name.
        judge: The judge pass (Stage J), off by default.
        wiki: The wiki compile pass (W6), off by default.
        clusters: Clusters keyed by name.
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    outbox_threshold: int = Field(default=200, ge=1)
    source_paths: bool = False
    observer: str = ""
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    wiki: WikiConfig = Field(default_factory=WikiConfig)
    clusters: dict[str, ClusterConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _fill_local_projects(self) -> SyncConfig:
        """Resolve an empty ``local_project`` to the cluster's dict key.

        The cluster name is the dict key, which pydantic does not pass
        into item validators — an empty (defaulted) ``local_project``
        therefore defaults to the cluster name here.
        """
        for name, cluster in self.clusters.items():
            if not cluster.local_project:
                cluster.local_project = name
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
        vector_index: Vector store of record (``sqlite`` shipped default
            — the all-sqlite cell, no ``lancedb`` extra — or ``lance``
            for the single-copy Lance store) and the vector engine
            (``sqlite_vec`` shipped default, ``lancedb`` opt-in).
        lexical_index: Lexical engine (``fts5`` shipped default,
            ``lancedb`` opt-in; Lance lexical requires a Lance table —
            ``store='lance'`` or the Lance vector engine, plan
            2026-12-21 §1.3).
        window_policy: Window policy for document chunking —
            ``"full"``, ``"dual"``, or ``"split"``.
        chunk_cap: Maximum token count per chunk (tiktoken counting).
            The Storer clamps this to the active preset's
            ``window_tokens`` when the model window is smaller, so no
            chunk is ever silently truncated by the embedding model.
            Documented default: 8192 (``DEFAULT_CHUNK_CAP`` in chunking).
        source_topics: Map of source identifier → topic id.
        default_topic: Topic used when a source is not in ``source_topics``.
        sync: Cluster ↔ project routing configuration (plan ACTIVE.md
            §3.5), off and empty by default.
        judge_presets: Named judge presets (``{"ollama-cloud":
            JudgePreset, ...}``) selected by name from
            :attr:`SyncConfig.judge` ``active_preset``.  Empty by
            default; templates inside are resolved from the environment
            by the loader before validation.
        wiki_presets: Named wiki compiler presets (``{"lemonade-qwen4":
            WikiPreset, ...}``) selected by name from
            :attr:`SyncConfig.wiki` ``active_preset``.  Empty by default;
            a non-empty ``active_preset`` that is not a key here raises a
            typed validation error (same style as the store x engine
            matrix check below).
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
    sync: SyncConfig = Field(default_factory=SyncConfig)
    judge_presets: dict[str, JudgePreset] = Field(default_factory=dict)
    wiki_presets: dict[str, WikiPreset] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_store_engine_matrix(self) -> Settings:
        """Store x engine matrix validation (plan 2026-12-21 §2.2).

        The coupling rule is "Lance lexical requires a Lance TABLE"
        (plan §1.3), replacing the old "Lance lexical requires the Lance
        engine" check: under ``store='lance'`` every engine pair is
        allowed (cells A-D — the store maintainer exists whatever the
        engines), while ``store='sqlite'`` keeps no Lance table — the
        vec0 table is the store of record.  Each rejected combination
        raises a typed, actionable error naming the fix (same style as
        the retired-backend Literal guard on
        :class:`VectorIndexConfig`):

        * ``store='sqlite'`` + ``vector_index.backend='lancedb'`` —
          cells G/H (a one-time vec0 → Lance copy) are designed and
          DEFERRED (plan §3.3).
        * ``store='sqlite'`` + ``lexical_index.backend='lancedb'`` —
          cell F would need a Lance table fed from SQLite vectors; the
          all-sqlite cell keeps none (plan §2.2).
        """
        if self.vector_index.store == "sqlite":
            if self.vector_index.backend == "lancedb":
                raise ValueError(
                    "store='sqlite' with vector_index.backend='lancedb' "
                    "is not supported yet; use store='lance'."
                )
            if self.lexical_index.backend == "lancedb":
                raise ValueError(
                    "lexical_index.backend='lancedb' needs a Lance table; "
                    "store='sqlite' with the sqlite_vec engine keeps none. "
                    "Use backend='fts5' or store='lance'."
                )
        return self

    @model_validator(mode="after")
    def _check_wiki_preset(self) -> Settings:
        """``sync.wiki.active_preset`` must be a key in ``wiki_presets``.

        A non-empty key that names no preset in the table is a config
        mistake the compile pass would only discover at run time; it
        fails here instead, with a typed error naming the available keys
        (same style as the store x engine matrix check above).  An empty
        key (the pydantic default — "no model chosen") is valid whatever
        the table holds.
        """
        key = self.sync.wiki.active_preset
        if key and key not in self.wiki_presets:
            available = ", ".join(sorted(self.wiki_presets)) or "(none)"
            raise ValueError(
                f"sync.wiki.active_preset={key!r} is not a key in "
                f"wiki_presets (available: {available}); add the preset "
                "to the wiki_presets table or clear "
                "sync.wiki.active_preset."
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
