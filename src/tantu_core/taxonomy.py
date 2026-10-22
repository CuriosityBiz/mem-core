"""Topic assignment — provenance-derived defaults (design.md §11).

Every memory gets a topic from its provenance via the config's
source→topic map.  Fallback: the source's default topic.  Every
memory always has a topic because the floor is its source, not a
classifier's confidence.

Match strategy.  A config key matches when it appears as a
**case-insensitive substring of the ``source_uri`` path**
(first key in dict-iteration order wins — deterministic because
the YAML order fixes the pydantic ``dict`` order; document that
dict order is the priority order).

Classifier (optional refinement).  The :class:`~tantu_core.ports.Classifier`
port can adjust ``category``/``subcategory`` but never a missing
topic.  Eval gate before any default (design.md §11) — stub only,
no implementation here.

Design sources: design.md §11 (topic taxonomy, derivation-first),
§6 (Classifier port).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tantu_core.adapters.relational_store import RelationalStore

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def assign_topic(
    source_uri: str | None,
    *,
    source_topics: dict[str, str],
    default_topic: str,
) -> str:
    """Derive a topic ID from a memory's provenance source URI.

    A config key matches when it appears as a **case-insensitive
    substring of the ``source_uri`` path** (first key in dict-iteration
    order wins — deterministic because the YAML order fixes the
    pydantic ``dict`` order; this dict order is the priority order).

    * ``source_uri`` is ``None`` or empty → ``default_topic``.
    * No config key matches → ``default_topic``.
    * Result is **never** ``""`` — ``default_topic`` is the guard.

    Args:
        source_uri: Source URI from provenance (e.g. ``"file:///home/user/claude.md"``).
        source_topics: Config's source→topic map (YAML order = priority order).
        default_topic: Fallback topic when nothing matches.

    Returns:
        A non-empty topic ID string.  ``default_topic`` when no match.

    Note:
        This function is raise-free — assignment never blocks.
    """
    if not source_uri:
        return default_topic

    source_lower = source_uri.lower()

    for key, topic in source_topics.items():
        if key.lower() in source_lower:
            return topic

    # No match — fallback to default.
    return default_topic


async def ensure_topic(
    store: RelationalStore,
    topic_id: str,
    project: str,
) -> None:
    """Ensure a topic exists in the store.

    Thin async wrapper around
    ``RelationalStore.upsert_topic``
    — stores ``topic_id`` as both the topic ID and the human-readable
    name.  Caller may update the name later via a dedicated method.

    Args:
        store: The relational store.
        topic_id: Topic identifier (also used as display name).
        project: Project this topic belongs to.

    Returns:
        None.  Topic is inserted or updated in-place.

    Raises:
        asyncio.CancelledError: If the async call is cancelled.
    """
    return await store.upsert_topic(
        topic_id, project, name=topic_id, category=None, subcategory=None
    )


# ---------------------------------------------------------------------------
# Classifier stub
# ---------------------------------------------------------------------------


class Classifier:
    """Topic classifier — refinement only, never strands.

    **Eval-gated before default** (design.md §11).

    The provenance-derived topic stands as the floor (always on,
    design.md §11).  This classifier **refines** — it can adjust
    category/sub-category but never stranding a memory without a topic.
    No LLM by default.

    Currently a **stub**: no implementation ships here.  The Classifier
    port must beat provenance-derivation on the project-labeled corpus
    (ground truth exists for free) before it defaults.

    See Also:
        :class:`~tantu_core.ports.Classifier` — the protocol interface.
    """

    async def classify(
        self,
        *,
        content: str,
        project: str | None = None,
        topic: str | None = None,
    ) -> dict[str, str | None]:
        """Classify content — **stub**.

        Returns empty refinement; real logic is gated behind the eval
        threshold (design.md §11).

        Args:
            content: The text to classify.
            project: Optional project context.
            topic: Optional existing topic (from provenance).

        Returns:
            Dict with keys ``topic``, ``category``, ``subcategory``.
            Topic is never None — provenance stands.
        """
        # Stub: eval-gated before default (design.md §11).
        return {
            "topic": topic or "uncategorized",
            "category": None,
            "subcategory": None,
        }
