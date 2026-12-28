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

Wiki pages (wiki-layer plan §2.3-2.4) live under one reserved root:
:func:`page_path` maps a page key to ``_wiki/<page_key>.md`` and
:func:`index_path` names the generated catalog ``_wiki/index.md``.
Page keys are pure-ASCII slugs — decision (a) of the W1 review — and
every refusal is a typed :class:`PageKeyError`.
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


# ---------------------------------------------------------------------------
# Wiki page paths (wiki-layer plan §2.3-2.4, addendum §12.5)
# ---------------------------------------------------------------------------

WIKI_ROOT = "_wiki"
#: The reserved cluster root for every wiki page file.  Pages live under
#: this one root (``_wiki/<page_key>.md``), so no page can collide with a
#: topic folder: ``slugify`` maps ``_`` to a hyphen and strips it, so no
#: topic slug can start with ``_wiki`` (plan §2.3).

INDEX_KEY = "index"
#: The reserved page key of the generated catalog (``_wiki/index.md``).
#: The catalog is generated from the page rows on every push, so
#: ``"index"`` is refused wherever a page key is accepted (plan §2.2-2.3).

_PAGE_KEY_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*\Z")
"""The page-key shape: ASCII lowercase alphanumerics in single-hyphen
runs.  The ``\\Z`` anchor plus ``match`` (which anchors the start) make
the check end-to-end, the idiom of :data:`_MEMORY_ID_PATTERN`.  This is
the §2.2 schema rule, pinned to the same shape the store enforces
(``page_store._PAGE_KEY_RE``, W1).  The ASCII-only choice is decision
(a) of the W1 review: page keys are agent-minted slugs and GitHub URLs
behave better pure-ASCII, so a key carrying non-ASCII letters — which
``slugify`` keeps for topic folders — is refused here instead of
widening the store's regex.  Both sides therefore accept exactly the
same slug shape."""


class PageKeyError(ValueError):
    """A wiki page key is not a valid page slug.

    A typed refusal — a ``ValueError`` subclass, so callers that already
    catch ``ValueError`` keep working — naming the rule that failed.  The
    message carries the offending key only, never memory content.
    """


def validate_page_key(page_key: str, *, max_length: int = MAX_SEGMENT_LENGTH) -> str:
    """Validate ``page_key`` as a wiki page slug and return it unchanged.

    The rules (plan §2.2, §2.3, §12.5, and decision (a) of the W1 review):

    * not empty;
    * not :data:`INDEX_KEY` — the generated catalog owns ``"index"``;
    * at most ``max_length`` characters — the default is the 60-character
      segment cap; the store's 30-character chip budget (§12.5) is a
      caller-supplied cap, and both caps share this one shape rule;
    * never starts with ``_`` — the reserved-root rule of §2.3, so no
      slug can impersonate a reserved marker;
    * matches the ``\\Z``-anchored :data:`_PAGE_KEY_PATTERN` end to end —
      ASCII lowercase alphanumerics in single-hyphen runs.  A pure-ASCII
      slug passes identically in the store and here; an accent-bearing
      slug is refused here (decision (a)) exactly as the store's regex
      refuses it.

    The pattern also guarantees ``slugify(slug) == slug`` (it is the shape
    ``slugify`` outputs for ASCII text) and that no slug contains ``_``;
    the tests pin both implications.

    Raises :class:`PageKeyError` otherwise.  Pure function: no filesystem
    access, same input, same verdict, always.
    """
    if not page_key:
        raise PageKeyError("page key must not be empty")
    if page_key == INDEX_KEY:
        raise PageKeyError(
            f"page key {INDEX_KEY!r} is reserved for the generated wiki index"
        )
    if len(page_key) > max_length:
        raise PageKeyError(
            f"page key exceeds the {max_length}-character cap: {page_key!r}"
        )
    if page_key.startswith("_"):
        raise PageKeyError(
            f"page key must not start with '_' (reserved root {WIKI_ROOT!r}): "
            f"{page_key!r}"
        )
    if not _PAGE_KEY_PATTERN.match(page_key):
        raise PageKeyError(
            "page key must be a pure-ASCII slug "
            f"(lowercase alphanumerics in single-hyphen runs): {page_key!r}"
        )
    return page_key


def page_path(page_key: str) -> str:
    """Return the cluster-relative path of one wiki page file.

    The path is ``_wiki/<page_key>.md`` (plan §2.3): the reserved root
    :data:`WIKI_ROOT`, the slug of the key, and ``.md`` — exactly two
    segments, so a page can never collide with a topic folder.

    ``page_key`` may be a human title: it is slugified first, so
    ``page_path("Mem Core Deck")`` is ``_wiki/mem-core-deck.md``.  A key
    whose slug comes out empty, over the 60-character segment cap,
    reserved (``"index"``), or outside the pure-ASCII slug shape is
    refused with a :class:`PageKeyError` — an over-length key is refused,
    never silently truncated.  Pure function, like :func:`memory_path`.
    """
    # Refuse an over-length key instead of truncating it: slugify cuts a
    # long key to the cap, and the cut slug can land exactly on another
    # key's slug — two keys, one path, one page silently overwritten
    # (the W3 collision: ``"a"*60 + "-x"`` and ``"a"*60`` both cut to
    # the same 60-character slug).  The length check must run on the
    # slug BEFORE slugify truncates it.  The first cut tied ``max_length
    # `` to the key's own length (``len(page_key) + 1``), but NFKC
    # normalisation and case-folding EXPAND characters — ``ﬁ`` folds to
    # ``fi``, ``ß`` to ``ss``, ``İ`` to ``i`` plus a combining dot — so
    # a key's natural slug can be LONGER than the key, and a cap tied to
    # ``len(page_key)`` would truncate an expanded slug onto a shorter
    # key's path (``page_path("ﬁ"*31)`` landing on ``"fi"*16``'s slug).
    # Measure the un-truncated natural slug — slugify's own transform
    # with no length cut — and refuse what exceeds the cap; the store
    # never reaches here (its regex is pure-ASCII and caps keys at 30),
    # so this is the defensive refusal for a human title handed straight
    # to ``page_path``.
    if len(_sanitize_chars(_normalize(page_key))) > MAX_SEGMENT_LENGTH:
        raise PageKeyError(
            f"page key exceeds the {MAX_SEGMENT_LENGTH}-character segment "
            f"cap: {page_key!r}"
        )
    # The natural slug fits the cap, so slugify's default window cannot
    # shorten it; slugify still applies the reserved-name rule.
    slug = slugify(page_key)
    validate_page_key(slug)
    return f"{WIKI_ROOT}/{slug}.md"


def index_path() -> str:
    """Return the cluster-relative path of the generated wiki catalog.

    ``_wiki/index.md`` (plan §2.3): one generated row per pushable page.
    The path is a constant — the catalog is generated from the page rows
    and is never keyed by a page key.
    """
    return f"{WIKI_ROOT}/{INDEX_KEY}.md"
