"""Hand-labeled synthetic histories for temporal retrieval."""

from dataclasses import dataclass
from typing import Any

ARCHIVE = "2024-12-01T00:00:00Z"
EARLY = "2025-01-01T00:00:00Z"
CHANGE = "2025-02-01T00:00:00Z"
LATE = "2025-03-01T00:00:00Z"
AFTER = "2025-04-01T00:00:00Z"


@dataclass(frozen=True)
class Evidence:
    """One indexable document with optional temporal metadata."""

    id: str
    text: str
    event_from: str | None = None
    event_to: str | None = None
    created_at: str = EARLY
    expired_at: str | None = None
    observed_at: str | None = None


@dataclass(frozen=True)
class AnswerReference:
    """Gold QA material used only by the opt-in grader."""

    answer: object
    rubric: object | None = None
    question_date: str | None = None
    source: dict[str, Any] | None = None


@dataclass(frozen=True)
class Question:
    """Query, gold document IDs, and optional explicit time cutoffs."""

    id: str
    category: str
    text: str
    gold: tuple[str, ...]
    as_of: str | None = None
    as_known_at: str | None = None
    excluded: tuple[str, ...] = ()
    reference: AnswerReference | None = None


@dataclass(frozen=True)
class History:
    """An isolated corpus and its associated questions."""

    evidence: tuple[Evidence, ...]
    questions: tuple[Question, ...]
    unscored_questions: int = 0


ROSTER_NEW_IDS = tuple(f"roster-new-{number:02d}" for number in range(1, 21))


FIXTURES = (
    History(
        (
            Evidence("venue-elm", "Orchid workshop venue: Elm Hall.", EARLY, CHANGE),
            Evidence("venue-ash", "Orchid workshop venue: Ash Hall.", CHANGE),
            Evidence("venue-note", "Orchid workshop registration opens at nine."),
        ),
        (
            Question(
                "venue-before-move",
                "event-time",
                "Where was the Orchid workshop on January 1?",
                ("venue-elm",),
                as_of=EARLY,
                excluded=("venue-ash",),
            ),
            Question(
                "venue-at-move",
                "event-time",
                "Where was the Orchid workshop on February 1?",
                ("venue-ash",),
                # Same instant as CHANGE, expressed in a different offset.
                as_of="2025-01-31T16:00:00-08:00",
                excluded=("venue-elm",),
            ),
        ),
    ),
    History(
        (
            Evidence(
                "permit-first",
                "Harbor permit status: pending.",
                EARLY,
                created_at=EARLY,
                expired_at=LATE,
            ),
            Evidence(
                "permit-corrected",
                "Harbor permit status: approved.",
                EARLY,
                created_at=LATE,
            ),
            Evidence("permit-note", "Harbor permit office closes at four."),
        ),
        (
            Question(
                "permit-before-correction",
                "knowledge-time",
                "On February 1, what did we know about the January 1 "
                "Harbor permit status?",
                ("permit-first",),
                as_of=EARLY,
                as_known_at=CHANGE,
                excluded=("permit-corrected",),
            ),
            Question(
                "permit-at-correction",
                "knowledge-time",
                "On March 1, what did we know about the January 1 "
                "Harbor permit status?",
                ("permit-corrected",),
                as_of=EARLY,
                as_known_at=LATE,
                excluded=("permit-first",),
            ),
        ),
    ),
    History(
        (
            Evidence(
                "roster-archived",
                "Commanding officer: Lian.",
                ARCHIVE,
                EARLY,
                created_at=ARCHIVE,
            ),
            Evidence(
                "roster-older",
                "In the January Kestrel exercise, Nia was in charge.",
                EARLY,
                CHANGE,
            ),
            *(
                Evidence(
                    item_id,
                    "Kestrel roster. Kestrel roster drill lead for "
                    f"exercise {number}: Remy."
                    + (" Exercise codename Saffron." if number == 7 else ""),
                    LATE,
                    created_at=LATE,
                )
                for number, item_id in enumerate(ROSTER_NEW_IDS, 1)
            ),
        ),
        (
            Question(
                "roster-older-crowded",
                "crowded-history",
                "Who led the January Kestrel drill?",
                ("roster-older",),
                as_of=EARLY,
                excluded=("roster-archived", *ROSTER_NEW_IDS),
            ),
            Question(
                "roster-archive-crowded",
                "crowded-history",
                "Who was the Kestrel roster drill lead?",
                ("roster-archived",),
                as_of=ARCHIVE,
                excluded=("roster-older", *ROSTER_NEW_IDS),
            ),
            Question(
                "roster-new-control",
                "crowded-history",
                "Who led exercise Saffron?",
                ("roster-new-07",),
                as_of=AFTER,
                excluded=("roster-archived", "roster-older"),
            ),
        ),
    ),
)
