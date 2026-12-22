"""Cluster storage layout — pure path functions for memory files.

Computes where a memory lives in the cluster repo:
``<wing>/<hall>/<room>/<drawer>/<file>.md`` (plan §3.2, ACTIVE.md).  Every
function here is pure: the result depends only on its inputs, there is no
filesystem access and no network access, and paths are always joined with
``/`` (the git path separator on every platform).

Slugs are safe on Linux, macOS and Windows: path separators, ``..``, control
characters and the Windows reserved character set are removed, Windows
reserved names sanitize to the empty string, trailing dots and spaces cannot
survive, every segment has a length cap, and text is Unicode-normalised
(NFKC) and case-folded so a case-insensitive filesystem cannot hold two
spellings of one directory.

This module is a storage layout only — it decides nothing about recall and
carries no ``room_id``-style concept.
"""

from __future__ import annotations

import re
import unicodedata

#: Length cap for every directory segment (wing, hall, room, drawer).  At the
#: UTF-8 worst case of four bytes per character this stays below the 255-byte
#: ``NAME_MAX`` shared by ext4, APFS and NTFS.
MAX_SEGMENT_LENGTH = 60

_OPENING_WORDS_LIMIT = 30
"""The opening-words slug of a file name is cut at a word boundary within
this many characters (plan §3.2: "cut at a word boundary within 30
characters")."""

_ID_SUFFIX_LENGTH = 12
"""A file name carries the first this-many characters of the memory id."""

_DEFAULT_HALL = "general"
"""Hall for a memory whose creator gave no category."""

_DEFAULT_ROOM = "unsorted"
"""Room for a memory whose creator gave no sub-category."""

_DEFAULT_SEGMENT = "memory"
"""Fallback segment for a wing or drawer whose source text sanitizes to
nothing (unset, punctuation-only, or a Windows reserved name)."""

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
"""Windows reserved device names, case-insensitive.  A slug never contains a
dot, so the stem check reduces to an exact match; on Windows a name is
reserved with any extension, but slugs carry none, and file names end in the
id suffix plus ``.md``, which keeps their stem off the reserved set."""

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


def _opening_words_slug(text: str) -> str:
    """Slug of the opening words of ``text``, cut at a word boundary.

    Words are appended while the joined slug stays within
    ``_OPENING_WORDS_LIMIT`` characters; the first word that would overflow
    ends the run, so the cut never lands inside a word.  If the first word
    alone exceeds the limit it is hard-cut at the limit.  Punctuation-only or
    empty text yields the empty string.
    """
    normalized = _normalize(text)
    slug = ""
    first_piece = ""
    for word in normalized.split():
        piece = _sanitize_chars(word)
        if not piece:
            continue
        if not first_piece:
            first_piece = piece
        candidate = f"{slug}-{piece}" if slug else piece
        if len(candidate) > _OPENING_WORDS_LIMIT:
            break
        slug = candidate
    if slug:
        return slug
    return first_piece[:_OPENING_WORDS_LIMIT]


def memory_file_name(text: str, memory_id: str) -> str:
    """Return the file name for one memory: ``<words>-<suffix>.md``.

    ``words`` is the opening-words slug (see :func:`_opening_words_slug`);
    ``suffix`` is the first :data:`_ID_SUFFIX_LENGTH` characters of the id
    after the same normalisation and sanitisation as any slug — the identity
    for the system's sha256 hex ids — so an id outside the hexadecimal id
    space can never inject a separator or ``..`` (invariant 7) and the
    suffix stays within its cap even when normalisation expands it.  A text
    whose opening words leave an empty slug, or whose opening words form a
    Windows reserved name, is named ``memory-<suffix>.md``; a suffix that
    sanitizes to nothing drops the hyphen.  The name is computed only from
    the text and the id, so it is the same for everyone.

    Pure function: no filesystem access, same input, same output, always.
    """
    words = _opening_words_slug(text)
    if words in _WINDOWS_RESERVED:
        # A stem that is exactly a reserved name is unsafe on Windows even
        # with the .md extension; fall back to the memory prefix.
        words = ""
    suffix = _sanitize_chars(_normalize(memory_id))[:_ID_SUFFIX_LENGTH].rstrip("-")
    if words and suffix:
        return f"{words}-{suffix}.md"
    if words:
        return f"{words}.md"
    if suffix:
        return f"memory-{suffix}.md"
    return "memory.md"


def _segment(value: str | None, fallback: str) -> str:
    """Slug of ``value``, or ``fallback`` when unset or unsanitizable.

    ``None``, the empty string and whitespace-only all count as unset; a
    value that sanitizes to nothing (punctuation-only, or a Windows reserved
    name) also takes the fallback.
    """
    if value is None:
        return fallback
    return slugify(value) or fallback


def memory_path(
    *,
    project: str,
    category: str | None,
    subcategory: str | None,
    topic: str,
    text: str,
    memory_id: str,
) -> str:
    """Return the cluster-relative path of one memory file.

    The path is ``<wing>/<hall>/<room>/<drawer>/<file>.md`` (plan §3.2):
    the wing is the slug of the project name, the hall the slug of the
    creator-supplied category (``general`` when none was given), the room
    the slug of the sub-category (``unsorted`` when none was given; a
    sub-category without a category stands in ``general`` under that room),
    the drawer the slug of the topic, and the file the
    :func:`memory_file_name` of the text and id.  A wing or drawer whose
    source sanitizes to nothing falls back to ``memory``.

    Category and sub-category come from the creator and nothing here infers
    or reads them from config.  Pure function: no filesystem access, a new
    memory maps to exactly one path and always the same one.
    """
    wing = slugify(project) or _DEFAULT_SEGMENT
    hall = _segment(category, _DEFAULT_HALL)
    room = _segment(subcategory, _DEFAULT_ROOM)
    drawer = slugify(topic) or _DEFAULT_SEGMENT
    file_name = memory_file_name(text, memory_id)
    return "/".join((wing, hall, room, drawer, file_name))
