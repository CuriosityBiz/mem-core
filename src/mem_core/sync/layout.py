"""Cluster storage layout v2 — pure path functions for memory files.

Computes where a memory lives in the cluster repo (cluster layout
version 2, plan v3 §2): the folder tree is ``<topic>``,
``<topic>/<category>``, ``<topic>/<category>/<subcategory>`` or the full
depth, and a memory file is always ``<memory_id>.md`` inside its folder.
The depth is decided by whether the memory carries a category and a
sub-category: an unset level is removed instead of adding a stand-in
folder, so a memory without either sits at the topic level.  Every
function here is pure: the result depends only on its inputs, there is no
filesystem access and no network access, and paths are always joined with
``/`` (the git path separator on every platform).

Slugs are safe on Linux, macOS and Windows: path separators, ``..``,
control characters and the Windows reserved character set are removed,
Windows reserved names sanitize to the empty string, trailing dots and
spaces cannot survive, every segment has a length cap, and text is
Unicode-normalised (NFKC) and case-folded so a case-insensitive
filesystem cannot hold two spellings of one directory.  Two values that
slug alike share one folder; their headers keep the distinct values, so
nothing is lost.

This module is a storage layout only — it decides nothing about recall
and routes nothing.
"""

from __future__ import annotations

import re
import unicodedata

#: Length cap for every directory segment (topic, category, sub-category).
#: At the UTF-8 worst case of four bytes per character this stays below the
#: 255-byte ``NAME_MAX`` shared by ext4, APFS and NTFS.
MAX_SEGMENT_LENGTH = 60

_DEFAULT_SEGMENT = "memory"
"""Fallback segment for a level whose source text sanitizes to nothing
(punctuation-only, or a Windows reserved name).  An unset category or
sub-category is a different thing: it removes the level instead of taking
the fallback."""

_MEMORY_ID_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
"""The id rule: a sha256 hex digest — 64 lowercase hex characters, and
nothing after them (the ``\\Z`` anchor; ``match`` anchors the start).  The
file name is the memory id, so an id outside this shape is refused rather
than turned into a path."""

_WINDOWS_RESERVED = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)
"""Windows reserved device names, case-insensitive.  A slug never contains
a dot, so the stem check reduces to an exact match; the file name is the
64-character hex id plus ``.md``, whose stem is off the reserved set by
construction."""

_HYPHEN_RUN = re.compile(r"-{2,}")


def _normalize(text: str) -> str:
    """Normalise to NFKC, case-fold, and re-normalise.

    The second normalisation pass keeps the result in NFKC even when
    case-folding expands a character (for example ``İ`` folds to ``i`` plus a
    combining dot).  The output is a function of the input alone, so inputs
    that are equal under normalisation and case-folding — the equivalence a
    case-insensitive filesystem uses — produce the same slug.
    """
    folded = unicodedata.normalize("NFKC", text).casefold()
    return unicodedata.normalize("NFKC", folded)


def _sanitize_chars(text: str) -> str:
    """Map every non-alphanumeric character to a hyphen, collapse runs, strip.

    Separators, dots, spaces, control characters and every other character
    outside the Unicode alphanumeric set become hyphens; hyphen runs collapse
    to one and leading/trailing hyphens are stripped, so trailing dots and
    spaces (which Windows strips on write) can never survive.
    """
    chars = [ch if ch.isalnum() else "-" for ch in text]
    collapsed = _HYPHEN_RUN.sub("-", "".join(chars))
    return collapsed.strip("-")


def slugify(text: str, max_length: int = MAX_SEGMENT_LENGTH) -> str:
    """Return ``text`` as a filesystem-safe, case-folded slug.

    The result is NFKC-normalised and case-folded, contains only Unicode
    alphanumeric characters and single hyphens, is at most ``max_length``
    characters long, and is never a Windows reserved name: reserved names
    (``CON``, ``NUL``, ``COM1``-``COM9``, ``LPT1``-``LPT9``, case-insensitive)
    sanitize to the empty string so callers can apply their own fallback.  A
    non-positive ``max_length`` yields the empty string.

    Pure function: no filesystem access, same input, same output, always.
    """
    if max_length <= 0:
        return ""
    slug = _sanitize_chars(_normalize(text))[:max_length].rstrip("-")
    if slug in _WINDOWS_RESERVED:
        return ""
    return slug


def memory_path(
    *,
    topic: str,
    category: str | None,
    subcategory: str | None,
    memory_id: str,
) -> str:
    """Return the cluster-relative path of one memory file.

    The path is ``<topic>/<category>/<subcategory>/<memory_id>.md`` (plan
    v3 §2): the topic level is the slug of the topic; the category level
    appears only when ``category`` is set, the sub-category level only when
    ``subcategory`` is set; the file is the memory id plus ``.md``.  An
    unset category or sub-category (``None``) removes that level instead of
    adding a stand-in folder; a set value whose slug comes out empty
    (punctuation-only, or a Windows reserved name) takes the fallback
    segment ``memory`` for that level only.  ``memory_id`` must be 64
    lowercase hex characters — the sha256 id rule — and anything else is
    refused with a ``ValueError``, so an id can never inject a separator or
    ``..`` into the path.

    Category and sub-category come from the creator and nothing here infers
    or reads them from config.  Pure function: no filesystem access, a new
    memory maps to exactly one path and always the same one.
    """
    if not _MEMORY_ID_PATTERN.match(memory_id):
        raise ValueError(f"memory_id is not 64 lowercase hex characters: {memory_id!r}")
    segments = [slugify(topic) or _DEFAULT_SEGMENT]
    if category is not None:
        segments.append(slugify(category) or _DEFAULT_SEGMENT)
    if subcategory is not None:
        segments.append(slugify(subcategory) or _DEFAULT_SEGMENT)
    segments.append(f"{memory_id}.md")
    return "/".join(segments)
