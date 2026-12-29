"""Exercise both temporal arms through the fixture comparison entry point."""

import json

import pytest
from eval.temporal_fixtures import Evidence
from eval.temporal_phase2 import main, phase2_memory


def test_phase2_memory_keeps_event_and_expiry_separate() -> None:
    item = Evidence("v", "An undated decision", expired_at="2025-02-01T00:00:00Z")
    memory = phase2_memory(item, [1.0], "test")
    assert memory.event_from is None
    assert memory.event_to is None
    assert memory.expired_at == item.expired_at


def test_native_window_diagnostic(capsys: pytest.CaptureFixture[str]) -> None:
    main()
    report = json.loads(capsys.readouterr().out)
    diagnostic = report["labeled_window_diagnostic"]
    assert diagnostic == {
        "native_k": 3,
        "questions_with_exclusions": 7,
        "budgeted_out_of_window_hits": {"filters-off": 9, "filters-on": 0},
    }
    for mode, run in report["runs"].items():
        assert run["overall"]["questions"] == 7
        assert diagnostic["budgeted_out_of_window_hits"][mode] == sum(
            len(q["out_of_window"]) for q in run["questions"]
        )
