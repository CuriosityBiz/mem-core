"""Validate vector backend configuration without importing optional engines.

The shipped default is LanceDB (plan 2026-12-19 §5 L5); the explicit
``sqlite_vec``/``fts5`` rollback pair and every typed validation error are
pinned here and in tests/mem_core/test_wiring.py.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from mem_core import config
from mem_core.config import VectorIndexConfig, load_settings


def test_vector_defaults_use_lancedb() -> None:
    """L5: the shipped default is LanceDB for the vector leg (plan §5 L5)."""
    settings = load_settings()
    assert settings.vector_index.backend == "lancedb"
    assert settings.vector_index == VectorIndexConfig(backend="lancedb")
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
        "backend": "lancedb",
        "lancedb_path": str(tmp_path / "vectors"),
        "lancedb_table": "test_memories",
    }
    custom = tmp_path / "settings.yaml"
    custom.write_text(yaml.safe_dump(raw))
    assert load_settings(custom).vector_index.backend == "lancedb"
    # Roll the vector leg back to sqlite_vec; the coupled lexical leg rolls
    # back with it (Lance lexical requires Lance vector, plan §1.1), so the
    # env override moves both — exactly the documented rollback pair.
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
