"""Tests for mem_core.sync.state — the sync state file (segment 3.8).

Segment 3.8 verify clauses carried here: the sync state (last synced
commit, last run, the projects already exported in full) is a small
file kept beside the checkout and never committed — the state path is
a sibling of the checkout, the write is atomic, a missing file is a
first run, and a corrupt file warns and falls back without raising.
The push-engine clauses live further down this file once push.py lands.
"""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from mem_core.sync import state as state_module
from mem_core.sync.state import SyncState, load, save, state_path

# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


def _checkout(tmp_path: Path) -> Path:
    """A checkout directory that exists but is not a git repo."""
    checkout = tmp_path / "palace"
    checkout.mkdir()
    return checkout


# ---------------------------------------------------------------------------
# state_path — beside the checkout, never inside it
# ---------------------------------------------------------------------------


def test_state_path_is_sibling_never_inside(tmp_path: Path) -> None:
    """The state file sits beside the checkout, never inside it."""
    checkout = _checkout(tmp_path)
    path = state_path(checkout)
    assert path.parent == checkout.parent
    assert path.name == "palace.sync.json"
    assert not path.is_relative_to(checkout)


def test_state_path_trailing_slash_normalises(tmp_path: Path) -> None:
    """A trailing slash on the checkout never doubles the separator."""
    path = state_path(Path(str(tmp_path / "palace") + "/"))
    assert path == tmp_path / "palace.sync.json"


def test_saved_state_is_never_inside_the_checkout(tmp_path: Path) -> None:
    """After a save, no state file exists inside the checkout tree."""
    checkout = _checkout(tmp_path)
    save(checkout, SyncState(last_synced_commit="abc123"))
    inside = [p.name for p in checkout.rglob("*.sync.json")]
    assert inside == []
    assert state_path(checkout).is_file()


# ---------------------------------------------------------------------------
# load — first run, round-trip, corrupt files
# ---------------------------------------------------------------------------


def test_load_missing_file_is_fresh_state(tmp_path: Path) -> None:
    """A missing state file is a first run: fresh state, no complaint."""
    checkout = _checkout(tmp_path)
    state = load(checkout)
    assert state == SyncState()
    assert state.last_synced_commit is None
    assert state.last_run is None
    assert state.exported_projects == ()


def test_save_load_roundtrip(tmp_path: Path) -> None:
    """Every field survives a save/load round-trip."""
    checkout = _checkout(tmp_path)
    state = SyncState(
        last_synced_commit="0123456789abcdef",
        last_run="2026-12-18T12:00:00+00:00",
        exported_projects=("alpha", "beta"),
    )
    save(checkout, state)
    assert load(checkout) == state


def test_saved_file_holds_the_three_documented_fields(tmp_path: Path) -> None:
    """The file carries exactly last synced commit, last run, projects."""
    checkout = _checkout(tmp_path)
    save(
        checkout,
        SyncState(last_synced_commit="c1", last_run="r1", exported_projects=("p",)),
    )
    payload = json.loads(state_path(checkout).read_text(encoding="utf-8"))
    assert payload == {
        "last_synced_commit": "c1",
        "last_run": "r1",
        "exported_projects": ["p"],
    }


def test_exported_projects_sorted_on_save(tmp_path: Path) -> None:
    """The project list is written sorted, so saves are deterministic."""
    checkout = _checkout(tmp_path)
    save(checkout, SyncState(exported_projects=("zeta", "alpha", "mid")))
    payload = json.loads(state_path(checkout).read_text(encoding="utf-8"))
    assert payload["exported_projects"] == ["alpha", "mid", "zeta"]
    assert load(checkout).exported_projects == ("alpha", "mid", "zeta")


def test_save_is_deterministic_and_replaces(tmp_path: Path) -> None:
    """The same state saves identical bytes; a new state replaces."""
    checkout = _checkout(tmp_path)
    state = SyncState(last_synced_commit="c1", exported_projects=("p",))
    save(checkout, state)
    first = state_path(checkout).read_bytes()
    save(checkout, state)
    assert state_path(checkout).read_bytes() == first
    save(checkout, SyncState(last_synced_commit="c2"))
    assert load(checkout).last_synced_commit == "c2"


def test_save_leaves_no_temp_files(tmp_path: Path) -> None:
    """A completed save leaves no ``.sync-tmp-`` leftover behind."""
    checkout = _checkout(tmp_path)
    save(checkout, SyncState(last_run="r"))
    leftovers = list(state_path(checkout).parent.glob(".sync-tmp-*"))
    assert leftovers == []


def test_failed_save_removes_its_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing replace raises and leaves no temp file behind."""
    checkout = _checkout(tmp_path)

    def _boom(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(state_module.os, "replace", _boom)
    with pytest.raises(OSError, match="disk full"):
        save(checkout, SyncState(last_run="r"))
    assert list(state_path(checkout).parent.glob(".sync-tmp-*")) == []
    assert not state_path(checkout).exists()


def test_unreadable_state_file_warns_and_returns_fresh_state(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unreadable state file warns and falls back without raising."""
    checkout = _checkout(tmp_path)
    save(checkout, SyncState(last_synced_commit="c1"))

    def _boom(self: Path, *args: object, **kwargs: object) -> str:
        raise PermissionError("denied")

    monkeypatch.setattr(Path, "read_text", _boom)
    with caplog.at_level(logging.WARNING):
        state = load(checkout)
    assert state == SyncState()
    assert any("starting fresh" in record.message for record in caplog.records)


def test_corrupt_file_warns_and_returns_fresh_state(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A non-JSON state file warns and falls back to a fresh state."""
    checkout = _checkout(tmp_path)
    state_path(checkout).write_text("not json at all", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        state = load(checkout)
    assert state == SyncState()
    assert any("not valid JSON" in record.message for record in caplog.records)


def test_json_scalar_warns_and_returns_fresh_state(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A JSON file that is not an object warns and falls back."""
    checkout = _checkout(tmp_path)
    state_path(checkout).write_text("[1, 2, 3]", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        state = load(checkout)
    assert state == SyncState()
    assert any("not a JSON object" in record.message for record in caplog.records)


def test_wrong_field_types_warn_and_keep_valid_fields(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A wrong-typed field falls back; the valid fields survive."""
    checkout = _checkout(tmp_path)
    state_path(checkout).write_text(
        json.dumps(
            {
                "last_synced_commit": 5,
                "last_run": 7,
                "exported_projects": "alpha",
            }
        ),
        encoding="utf-8",
    )
    with caplog.at_level(logging.WARNING):
        state = load(checkout)
    assert state == SyncState()
    messages = " ".join(record.message for record in caplog.records)
    assert "last_synced_commit is not a string" in messages
    assert "last_run is not a string" in messages
    assert "exported_projects is not a string list" in messages


def test_partial_payload_fills_defaults(tmp_path: Path) -> None:
    """Absent fields take their defaults."""
    checkout = _checkout(tmp_path)
    state_path(checkout).write_text(
        json.dumps({"last_synced_commit": "c1"}), encoding="utf-8"
    )
    assert load(checkout) == SyncState(last_synced_commit="c1")


# ---------------------------------------------------------------------------
# Hypothesis — save/load round-trip over arbitrary state values
# ---------------------------------------------------------------------------

_PROJECTS = st.lists(
    st.text(
        alphabet=st.characters(blacklist_categories=("Cs",)), min_size=1, max_size=8
    ),
    max_size=5,
)

_OptionalText = st.none() | st.text(
    alphabet=st.characters(blacklist_categories=("Cs",)), max_size=16
)


@given(
    commit=_OptionalText,
    last_run=_OptionalText,
    projects=_PROJECTS,
)
def test_roundtrip_property(
    commit: str | None, last_run: str | None, projects: list[str]
) -> None:
    """Any state value survives save/load with the sorted-projects rule."""
    with tempfile.TemporaryDirectory() as work:
        checkout = Path(work) / "palace"
        checkout.mkdir()
        state = SyncState(
            last_synced_commit=commit,
            last_run=last_run,
            exported_projects=tuple(projects),
        )
        save(checkout, state)
        loaded = load(checkout)
        assert loaded.last_synced_commit == state.last_synced_commit
        assert loaded.last_run == state.last_run
        assert loaded.exported_projects == tuple(sorted(set(state.exported_projects)))
