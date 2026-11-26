"""Check the published comparison's ID selection and cutoff semantics."""

from eval.temporal_fixtures import Evidence, History, Question
from eval.temporal_published import native_at_five, paired_histories


def test_native_cutoff_uses_five_distinct_source_ids() -> None:
    """A duplicate in the raw ranking uses no additional result slot."""
    ranked = ["a", "a", "b", "c", "d", "e", "f"]
    assert native_at_five(ranked, ("a", "e")) == (True, True)
    assert native_at_five(ranked, ("a", "f")) == (True, False)


def test_published_pairs_require_official_ids_and_a_complete_gold_set() -> None:
    """Raw reference rows can be scored only within the same record scope."""
    history = History(
        (Evidence("e", "record"),),
        (
            Question("eligible", "test", "Question?", ("e",)),
            Question("bad_label", "test", "Question?", ("missing",)),
            Question("bad_result", "test", "Question?", ("e",)),
            Question("different_split", "test", "Question?", ("e",)),
        ),
    )
    (matched,), skips = paired_histories(
        iter((history,)),
        {"eligible": ["e"], "bad_label": ["e"], "bad_result": ["elsewhere"]},
        None,
    )
    assert [q.id for q in matched.questions] == ["eligible"]
    assert skips == {"incomplete_gold": 1, "unknown_reference_record": 1}
