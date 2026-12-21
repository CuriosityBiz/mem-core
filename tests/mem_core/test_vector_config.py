"""Validate vector backend configuration without importing optional engines.

The shipped default is sqlite_vec + fts5 (owner decision 2026-12-20, plan
§11); the opt-in ``lancedb`` pair and every typed validation error are
pinned here and in tests/mem_core/test_wiring.py.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from mem_core import config
from mem_core.config import VectorIndexConfig, load_settings


def test_vector_defaults_are_all_sqlite() -> None:
    """The shipped default is the ALL-SQLITE cell (plan 2026-12-21)."""
    settings = load_settings()
    assert settings.vector_index.store == "sqlite"
    assert settings.vector_index.backend == "sqlite_vec"
    # The bundled settings.yaml and the pydantic field defaults AGREE on
    # store AND engines (owner decision 2026-12-21 — the L7 agreement
    # lesson applies to the store key too).
    assert settings.vector_index == VectorIndexConfig(
        store="sqlite", backend="sqlite_vec"
    )
    assert settings.vector_index.lancedb_path == ""
    assert settings.vector_index.lancedb_table == "memories"
    # ANN stays flat-exact by default (plan 2026-12-19 §3.3 quality gate).
    assert settings.vector_index.lancedb_ann == "none"
    assert settings.vector_index.lancedb_nprobes is None


def test_vector_yaml_and_environment_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Startup settings honor YAML and the existing dynaconf env merge."""
    # Resolve from the installed source module, independent of test cwd.
    settings_path = Path(config.__file__).with_name("settings.yaml")
    raw = yaml.safe_load(settings_path.read_text())
    raw["vector_index"] = {
        "store": "lance",
        "backend": "lancedb",
        "lancedb_path": str(tmp_path / "vectors"),
        "lancedb_table": "test_memories",
    }
    custom = tmp_path / "settings.yaml"
    custom.write_text(yaml.safe_dump(raw))
    assert load_settings(custom).vector_index.backend == "lancedb"
    # The env pair moves both legs together — the same pair the shipped
    # default now uses (plan §11), so the override mechanism is pinned
    # against the default.
    monkeypatch.setenv("DYNACONF_VECTOR_INDEX__BACKEND", "sqlite_vec")
    monkeypatch.setenv("DYNACONF_LEXICAL_INDEX__BACKEND", "fts5")
    assert load_settings(custom).vector_index.backend == "sqlite_vec"
    assert load_settings(custom).lexical_index.backend == "fts5"
    assert load_settings(custom).vector_index.lancedb_table == "test_memories"


@pytest.mark.parametrize("value", ["sqlite", "unknown", "LanceDB", ""])
def test_unknown_vector_backend_rejected(value: str) -> None:
    """Misspelled backend names cannot silently select a different engine."""
    with pytest.raises(ValidationError, match="backend"):
        VectorIndexConfig.model_validate({"backend": value})


@pytest.mark.parametrize("name", ["", "../other", "a'b", "one.two"])
def test_table_identifier_rejected(name: str) -> None:
    """Table names stay in one simple local namespace."""
    with pytest.raises(ValidationError, match="lancedb_table"):
        VectorIndexConfig(lancedb_table=name)


@pytest.mark.parametrize("value", ["hnsw", "flat", "IVF_PQ", "", "None"])
def test_unknown_ann_mode_rejected(value: str) -> None:
    """Misspelled ANN modes cannot silently select an untested index build."""
    with pytest.raises(ValidationError, match="lancedb_ann"):
        VectorIndexConfig.model_validate({"lancedb_ann": value})


@pytest.mark.parametrize("value", [0, -1])
def test_nonpositive_nprobes_rejected(value: int) -> None:
    """ANN probe counts must be positive when configured."""
    with pytest.raises(ValidationError, match="lancedb_nprobes"):
        VectorIndexConfig(lancedb_nprobes=value)


def test_lancedb_ann_yaml_and_environment_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ANN keys honor YAML and the existing dynaconf env merge."""
    settings_path = Path(config.__file__).with_name("settings.yaml")
    raw = yaml.safe_load(settings_path.read_text())
    raw["vector_index"] = {
        "store": "lance",
        "backend": "lancedb",
        "lancedb_ann": "ivf_pq",
        "lancedb_nprobes": 8,
    }
    custom = tmp_path / "settings.yaml"
    custom.write_text(yaml.safe_dump(raw))
    loaded = load_settings(custom).vector_index
    assert loaded.lancedb_ann == "ivf_pq"
    assert loaded.lancedb_nprobes == 8
    monkeypatch.setenv("DYNACONF_VECTOR_INDEX__LANCEDB_ANN", "none")
    monkeypatch.setenv("DYNACONF_VECTOR_INDEX__LANCEDB_NPROBES", "4")
    overridden = load_settings(custom).vector_index
    assert overridden.lancedb_ann == "none"
    assert overridden.lancedb_nprobes == 4


@pytest.mark.parametrize("value", ["lanced", "sqlite-vec", "LanceDB", "", "None"])
def test_unknown_store_rejected(value: str) -> None:
    """Misspelled store names cannot silently select a different store."""
    with pytest.raises(ValidationError, match="store"):
        VectorIndexConfig.model_validate({"store": value})


def test_store_roundtrips_via_dynoconf_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``DYNACONF_VECTOR_INDEX__STORE`` moves the store key both ways.

    The bundled default is the all-sqlite cell (store=sqlite, plan
    2026-12-21); the env override flips to the Lance store and back —
    the same merge path every other key uses.
    """
    settings_path = Path(config.__file__).with_name("settings.yaml")
    for name in list(os.environ):
        if name.startswith("DYNACONF_VECTOR_INDEX"):
            monkeypatch.delenv(name)
    assert load_settings(settings_path).vector_index.store == "sqlite"
    monkeypatch.setenv("DYNACONF_VECTOR_INDEX__STORE", "lance")
    assert load_settings(settings_path).vector_index.store == "lance"
    monkeypatch.setenv("DYNACONF_VECTOR_INDEX__STORE", "sqlite")
    assert load_settings(settings_path).vector_index.store == "sqlite"
    # Invalid store values fail typed through the env path.
    monkeypatch.setenv("DYNACONF_VECTOR_INDEX__STORE", "postgres")
    with pytest.raises(ValidationError, match="store"):
        load_settings(settings_path)


def test_factory_refuses_lancedb_engine_under_sqlite_store(tmp_path: Path) -> None:
    """The factory refuses the deferred cell G/H even hand-built.

    The Settings validator rejects ``store='sqlite'`` +
    ``vector_index.backend='lancedb'`` (plan 2026-12-21 §2.2 — cells G/H
    are designed and deferred); a hand-built ``VectorIndexConfig``
    bypasses pydantic, so ``build_vector_index`` refuses too instead of
    silently writing vectors to Lance under a sqlite-store config.
    """
    from mem_core.vector.factory import build_vector_index

    db = tmp_path / "guard.db"
    with pytest.raises(ValueError, match=r"not supported yet; use store='lance'"):
        build_vector_index(
            db, dim=4, config=VectorIndexConfig(store="sqlite", backend="lancedb")
        )
    assert not Path(f"{db}.lancedb").exists()


def test_retired_exact_scan_backend_gets_actionable_error() -> None:
    """The retired ``exact_scan`` value fails with the retirement message.

    Pins the typed validator on ``VectorIndexConfig.backend``: a generic
    Literal error would not say WHY the value is gone.  The message must
    name the retirement (single-copy embeddings dropped the blob column
    its scorer read) and point at the live pair — ``sqlite_vec`` (the
    default engines, vec0 derived from the shared Lance table) or
    ``lancedb`` (the opt-in) — the same coupling-validator style as the
    ``lexical_index`` ↔ ``vector_index`` check on Settings.
    """
    with pytest.raises(ValidationError) as excinfo:
        VectorIndexConfig.model_validate({"backend": "exact_scan"})
    message = str(excinfo.value)
    assert "RETIRED" in message
    assert "exact_scan" in message
    assert "lancedb" in message and "sqlite_vec" in message


def test_retired_exact_scan_via_dynoconf_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same typed error fires through the DYNACONF override path.

    ``DYNACONF_VECTOR_INDEX__BACKEND=exact_scan`` must surface the
    retirement message (wrapped by pydantic) instead of the bare Literal
    error — this is the operator-facing path the reviewer flagged.
    """
    settings_path = Path(config.__file__).with_name("settings.yaml")
    monkeypatch.setenv("DYNACONF_VECTOR_INDEX__BACKEND", "exact_scan")
    with pytest.raises(ValidationError) as excinfo:
        load_settings(settings_path)
    assert "RETIRED" in str(excinfo.value)
    assert "exact_scan" in str(excinfo.value)
