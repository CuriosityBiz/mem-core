"""Live brief parity through the store endpoint's bridge (R1 fix1, F3).

The R1/R2 review refused the "brief is unchanged" claim because no test drove
the real path: the port (:mod:`eval.usefulness.files_arm`) composes a brief
from hits it computes in-process, while an ON cell receives its brief from the
``orca-loci-memory`` extension, which reaches ``loci_recall`` through the
stdio bridge and the launcher-side endpoint.  The fixture beside this test is
one live cell's own evidence (``eval/usefulness/fixtures/
brief_parity_on_brief_m01.json``): the prompt, the six hits the endpoint
returned, the text the extension delivered, and what the port composes from
those same hits.

The test pins the three facts the review asked for — the ids, the 1200
character cap and the >=2-shared-token filter — and reproduces the delivered
text byte for byte.  It is not tautological: it fails if the port's composition,
its token filter or its frame changes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from eval.usefulness import files_arm

FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "eval"
    / "usefulness"
    / "fixtures"
    / "brief_parity_on_brief_m01.json"
)


def load_fixture() -> dict[str, Any]:
    """Return the recorded live cell's parity evidence."""
    data: dict[str, Any] = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return data


def hits_of(fixture: dict[str, Any]) -> tuple[files_arm.Hit, ...]:
    """Return the endpoint's hits as the port's own hit type."""
    return tuple(
        files_arm.Hit(
            memory_id=hit["memory_id"],
            topic=hit["topic"],
            created_at=hit["created_at"],
            excerpt=hit["excerpt"],
        )
        for hit in fixture["hits"]
    )


def test_the_query_is_the_one_the_extension_sent() -> None:
    """The port's briefing query is byte-identical to the extension's."""
    fixture = load_fixture()
    assert (
        files_arm.brief_query(fixture["prompt"], fixture["project"]) == fixture["query"]
    )
    assert fixture["k"] == files_arm.BRIEF_RECALL_K


def test_the_port_reproduces_the_live_brief_byte_for_byte() -> None:
    """One live ON cell's brief == the port's output for the same prompt.

    The closing frame is the one the *installed* extension sent: the eval image
    predates the 1000-character save rule, so the fixture records both frames
    and the port is asked for the delivered one.
    """
    fixture = load_fixture()
    hits = hits_of(fixture)
    delivered = fixture["delivered"]["text"]
    composed = files_arm.compose_brief(
        hits,
        fixture["prompt"],
        frame_close=fixture["frame_close_delivered"],
    )
    assert composed is not None and composed == delivered
    assert len(composed) == fixture["delivered"]["chars"]
    # the same ids, in the same order, from both sides
    ids = [
        item.hit.memory_id for item in files_arm.brief_items(hits, fixture["prompt"])
    ]
    assert ids == fixture["delivered"]["ids"] == fixture["port"]["ids"]
    assert ids == [hit["memory_id"] for hit in fixture["hits"][: len(ids)]]


def test_the_cap_and_the_shared_token_filter_hold_on_the_live_hits() -> None:
    """The delivered brief is inside 1200 characters and every item passes."""
    fixture = load_fixture()
    hits = hits_of(fixture)
    delivered = fixture["delivered"]["text"]
    assert len(delivered) <= files_arm.BRIEF_CHARS == 1200
    assert len(delivered) <= files_arm.BRIEF_CHARS + 1  # frame drift: 400 vs 1000
    items = files_arm.brief_items(hits, fixture["prompt"])
    assert 0 < len(items) <= files_arm.BRIEF_ITEMS
    tokens = files_arm.informative_tokens(fixture["prompt"])
    for item in items:
        shared = (
            files_arm.informative_tokens(f"{item.hit.excerpt} {item.hit.topic}")
            & tokens
        )
        assert len(shared) >= 2, item.line
        assert item.line in delivered


def test_a_hit_without_shared_tokens_is_filtered_out() -> None:
    """The >=2-shared-token filter is the port's, not the fixture's luck."""
    fixture = load_fixture()
    unrelated = files_arm.Hit(
        memory_id="f" * 64,
        topic="unrelated",
        created_at="2026-12-30",
        excerpt="Nothing here concerns this question at all.",
    )
    hits = (*hits_of(fixture), unrelated)
    items = files_arm.brief_items(hits, fixture["prompt"])
    assert unrelated.memory_id not in [item.hit.memory_id for item in items]
    assert "unrelated" not in (files_arm.compose_brief(hits, fixture["prompt"]) or "")


def test_the_chars_cap_truncates_the_live_items() -> None:
    """A smaller budget cuts items (never mid-line), so the cap is real."""
    fixture = load_fixture()
    hits = hits_of(fixture)
    full = files_arm.compose_brief(hits, fixture["prompt"])
    narrow = files_arm.compose_brief(hits, fixture["prompt"], chars_max=600)
    assert full is not None and narrow is not None
    assert len(narrow) == 600 < len(full)  # the hard cut lands on the budget
    kept = [line for line in narrow.splitlines() if line.startswith("- ")]
    assert kept and kept == full.splitlines()[1 : 1 + len(kept)]


def test_the_vendored_frame_and_the_image_frame_differ_by_one_constant() -> None:
    """The recorded drift is explicit: the image's extension says 400, not 1000.

    Left as evidence rather than smoothed over: a rebuilt image with the
    current extension makes the two identical, and this assertion then fails on
    purpose so the fixture is re-recorded (R1 fix1 report, deviation F3b).
    """
    fixture = load_fixture()
    delivered = fixture["frame_close_delivered"]
    assert "at most 400 characters" in delivered
    assert "at most 1000 characters" in files_arm.BRIEF_FRAME_CLOSE
    assert len(delivered) + 1 == len(files_arm.BRIEF_FRAME_CLOSE)
