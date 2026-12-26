"""Tests for the wiki page paths of mem_core.sync.layout (segment W3).

Plan §2.3-2.4 and addendum §12.5: the reserved root ``_wiki``, the
generated catalog key ``index``, :func:`page_path` / :func:`index_path`,
the pure-ASCII page-key rule (decision (a) of the W1 review), and the
regression pin that the memory path functions are byte-identical after
W3.
"""

import random
import re

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mem_core.sync.layout import (
    INDEX_KEY,
    MAX_SEGMENT_LENGTH,
    WIKI_ROOT,
    PageKeyError,
    index_path,
    memory_path,
    page_path,
    slugify,
    validate_page_key,
)

# Independent pins — deliberately not imported from the implementation
# (the pattern used by tests/mem_core/sync/test_layout.py).  The store
# side is pinned from page_store.py as landed in W1 (0c9df11): the two
# sides must accept the same slug shape, and this file must not depend on
# the store module to prove it.
_STORE_PAGE_KEY_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_STORE_PAGE_KEY_MAX_LEN = 30  # §12.5 chip budget, enforced by upsert_page
_STORE_RESERVED_KEY = "index"

_ID_1 = "3f9a1c5d90b2" + "0" * 52
_ID_2 = "9b0d4e7f1a2c" + "1" * 52
_ID_3 = "7c21e0ab55f1" + "2" * 52
_ID_4 = "c1d2e3f4a5b6" + "3" * 52

# Pure-ASCII slugs both sides accept (decision (a): the shape rule is the
# store's regex; the caps differ by policy — store 30 for the chip budget,
# layout 60 as the segment ceiling, §12.5).
_ASCII_SLUGS = [
    "a",
    "z9",
    "loci",
    "deck-v2",
    "mem-core-deck",
    "9",
    "a-b-c",
    "x" * MAX_SEGMENT_LENGTH,
]

# Slugs the store's regex refuses; the layout must refuse them identically.
_NON_SHAPE_SLUGS = [
    "café-deck",
    "проект",
    "Ünicode",
    "_foo",
    "_",
    "foo_bar",
    "foo--bar",
    "-foo",
    "foo-",
    "FOO",
]


class TestPagePathShapes:
    """The reserved root, the catalog key, and the two-segment page path."""

    def test_reserved_root_and_index_constants(self) -> None:
        assert WIKI_ROOT == "_wiki"
        assert INDEX_KEY == "index"

    def test_index_path(self) -> None:
        assert index_path() == "_wiki/index.md"

    def test_page_path_slugifies_a_title(self) -> None:
        """The gate example: a human title slugifies into the page path."""
        assert page_path("Mem Core Deck") == "_wiki/mem-core-deck.md"

    @pytest.mark.parametrize(
        "key,expected",
        [
            ("Loci", "_wiki/loci.md"),
            ("deck v2", "_wiki/deck-v2.md"),
            ("WORK", "_wiki/work.md"),
            ("C++ notes", "_wiki/c-notes.md"),
            ("mem-core-deck", "_wiki/mem-core-deck.md"),
            ("a" * MAX_SEGMENT_LENGTH, f"_wiki/{'a' * MAX_SEGMENT_LENGTH}.md"),
        ],
    )
    def test_page_path_is_two_segments_under_the_reserved_root(
        self, key: str, expected: str
    ) -> None:
        path = page_path(key)
        assert path == expected
        segments = path.split("/")
        assert len(segments) == 2
        assert segments[0] == WIKI_ROOT
        assert segments[1].endswith(".md")

    def test_page_path_is_deterministic(self) -> None:
        first = page_path("Mem Core Deck")
        second = page_path("Mem Core Deck")
        assert first == second

    def test_page_path_slug_round_trips(self) -> None:
        """Note (c): the path stem IS the key — slugifying the stem gives
        the stem back and the stem validates as a page key, so the
        cluster shape guard's ``slugify(slug) == slug`` check can never
        disagree with this layout."""
        for key in ("deck-v2", "Mem Core Deck", "a" * 60, "9", "x-b-c"):
            stem = page_path(key).split("/")[-1][: -len(".md")]
            assert slugify(stem) == stem
            assert validate_page_key(stem) == stem


class TestPageKeyRefusals:
    """Every refused key raises the typed :class:`PageKeyError`."""

    @pytest.mark.parametrize(
        "key",
        [
            "index",  # reserved for the generated catalog
            "INDEX",  # the reserved key case-folds onto it
            " Index ",  # ... and strips onto it
            "",  # empty
            "   ",  # slugifies to empty
            "***",  # punctuation-only slugifies to empty
            "a" * (MAX_SEGMENT_LENGTH + 1),  # over the 60-character cap
            "Café Deck",  # accent-bearing slug (decision (a))
            "café",
            "Ünicode",
        ],
    )
    def test_page_path_refuses(self, key: str) -> None:
        with pytest.raises(PageKeyError):
            page_path(key)

    @pytest.mark.parametrize(
        "key",
        [
            "",
            "index",
            "a" * (MAX_SEGMENT_LENGTH + 1),
            "_foo",
            "_",
            "_wiki",
            "foo_bar",
            "foo--bar",
            "-foo",
            "foo-",
            "FOO",
            "café",
            "café-deck",
            "проект",
        ],
    )
    def test_validate_page_key_refuses(self, key: str) -> None:
        with pytest.raises(PageKeyError):
            validate_page_key(key)

    def test_oversize_is_refused_not_truncated(self) -> None:
        """An over-length key is a refusal, never a silent 60-character cut."""
        with pytest.raises(PageKeyError):
            page_path("a" * (MAX_SEGMENT_LENGTH + 1))
        # The cap is inclusive: exactly 60 characters pass.
        cap_slug = "a" * MAX_SEGMENT_LENGTH
        assert page_path(cap_slug) == f"_wiki/{cap_slug}.md"

    def test_truncation_collision_is_refused_not_reused(self) -> None:
        """The W3 collision edge (W4 review note b): a key whose
        slugified form cuts onto a shorter key's slug is refused — two
        keys must never share one path, which would silently overwrite
        the other page."""
        cap_slug = "a" * MAX_SEGMENT_LENGTH
        assert page_path(cap_slug) == f"_wiki/{cap_slug}.md"
        # "a"*60 + "-x" cuts to the same 60-character slug under
        # slugify's truncation; the unshortened length check refuses
        # it instead of reusing the shorter key's path.
        with pytest.raises(PageKeyError):
            page_path(cap_slug + "-x")

    def test_nfkc_expansion_never_truncates_onto_a_shorter_slug(self) -> None:
        """The W5 truncation collision, closed over the whole corpus.

        NFKC normalisation and case-folding EXPAND several characters —
        ``ﬁ`` folds to ``fi``, ``ß`` to ``ss``, ``İ`` to ``i`` plus a
        combining dot, and fullwidth or circled forms fold to their
        ASCII equivalents — so a key's natural slug can be LONGER than
        the key.  The cap first tied to ``len(page_key)`` truncated
        such a slug onto a shorter key's path (``page_path("ﬁ"*31)``
        landed on ``"fi"*16``'s slug).  Over
        a 20,019-key corpus — the review's edge-case list plus 20,000
        seeded random keys across a mixed ASCII / NFKC-expanding
        alphabet — the fixed ``page_path`` must refuse every key whose
        natural slug exceeds the segment cap, so no accepted key is a
        cut-down version of a longer one.
        """
        from mem_core.sync.layout import _normalize, _sanitize_chars

        def natural(key: str) -> str:
            return _sanitize_chars(_normalize(key))

        alphabet = "abcXYZ019 -_.éﬁßİ①Ｍ"
        rng = random.Random(7)
        cases = [
            "a" * 60,
            "a" * 60 + "-x",
            "a" * 59 + "-x",
            "a" * 61,
            "Mem Core Deck",
            "deck",
            "x" * 59 + " ",
            "x" * 58 + "-y",
            "x" * 58 + "--y",
            "",
            "index",
            "_x",
            "Ｍem-core-deck",  # noqa: RUF001 — the fullwidth M is the point
            "ß" * 30,
            "ß" * 31,
            "İ" * 35,
            "ﬁ" * 31,
            "İ" * 30,
            "ß" * 29 + "x",
            "ﬁ" * 32,
            "i-" * 17 + "i",
        ]
        cases += [
            "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 64)))
            for _ in range(20_000)
        ]
        accepted = 0
        for key in cases:
            try:
                page_path(key)
            except PageKeyError:
                # Refused — over the cap or an invalid slug, never a
                # silent truncation.
                continue
            accepted += 1
            # An accepted key's slug is its own natural slug within the
            # cap: the fix refuses anything longer, so nothing accepted
            # here is a truncation of a longer slug onto this path.
            assert len(natural(key)) <= MAX_SEGMENT_LENGTH, repr(key)
        assert accepted > 0  # the corpus still exercises real pages

        # The review's named collisions: the expanding key is refused
        # while its shorter partner still resolves to its own path.
        for expanding in ("ﬁ" * 31, "ß" * 31, "İ" * 35):
            with pytest.raises(PageKeyError):
                page_path(expanding)
        assert page_path("fi" * 16) == f"_wiki/{'fi' * 16}.md"
        assert page_path("s" * 32) == f"_wiki/{'s' * 32}.md"

    def test_accent_bearing_slug_refused_with_typed_error(self) -> None:
        """Decision (a): the layout refuses what the store's regex refuses."""
        with pytest.raises(PageKeyError, match="pure-ASCII"):
            page_path("Café Deck")
        with pytest.raises(PageKeyError):
            validate_page_key("café-deck")
        # The typed error stays catchable as ValueError, as memory_path's.
        with pytest.raises(ValueError):
            page_path("Café Deck")

    def test_reserved_key_message_names_the_rule(self) -> None:
        with pytest.raises(PageKeyError, match="reserved"):
            page_path("index")

    def test_underscore_prefix_message_names_the_root(self) -> None:
        with pytest.raises(PageKeyError, match=WIKI_ROOT):
            validate_page_key("_foo")


class TestNoUnderscoreSlugs:
    """No page slug can start with ``_`` — the reserved-root rule (§2.3)."""

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("_foo", "foo"),
            ("_wiki", "wiki"),
            ("__double", "double"),
        ],
    )
    def test_slugify_never_keeps_an_underscore(self, raw: str, expected: str) -> None:
        assert slugify(raw) == expected

    def test_no_accepted_page_path_has_an_underscore_slug(self) -> None:
        for key in _ASCII_SLUGS:
            path = page_path(key)
            stem = path.rsplit("/", 1)[-1][: -len(".md")]
            assert not stem.startswith("_")
            assert "_" not in stem


class TestStoreLayoutAgreement:
    """The contract pin: store and layout accept the same slug shape.

    The store rule is pinned as landed in W1 (``page_store._PAGE_KEY_RE``
    and ``_validate_page_key``, 0c9df11) and deliberately not imported —
    W3 must not depend on the store module.  If either side's rule drifts,
    these tests fail.
    """

    def test_reserved_key_and_empty_agree(self) -> None:
        assert _STORE_RESERVED_KEY == INDEX_KEY
        with pytest.raises(PageKeyError):
            validate_page_key(INDEX_KEY)
        with pytest.raises(PageKeyError):
            validate_page_key("")
        assert _STORE_PAGE_KEY_PATTERN.fullmatch(INDEX_KEY) is not None
        assert _STORE_PAGE_KEY_PATTERN.fullmatch("") is None

    @pytest.mark.parametrize("slug", _ASCII_SLUGS)
    def test_pure_ascii_slugs_pass_both_sides_identically(self, slug: str) -> None:
        assert validate_page_key(slug) == slug  # layout accepts
        assert _STORE_PAGE_KEY_PATTERN.fullmatch(slug) is not None  # store accepts
        assert page_path(slug) == f"_wiki/{slug}.md"

    @pytest.mark.parametrize("slug", _NON_SHAPE_SLUGS)
    def test_non_shape_slugs_are_refused_by_both_sides(self, slug: str) -> None:
        with pytest.raises(PageKeyError):
            validate_page_key(slug)  # layout refuses
        assert _STORE_PAGE_KEY_PATTERN.fullmatch(slug) is None  # store refuses

    def test_the_60_cap_is_the_ceiling_over_the_store_cap(self) -> None:
        """§12.5: the store's 30 characters is the chip budget; the
        layout's 60-character segment cap is the ceiling.  Both refuse
        anything over 60, and the layout never accepts a shape the store
        would refuse."""
        assert MAX_SEGMENT_LENGTH > _STORE_PAGE_KEY_MAX_LEN
        over = "a" * (MAX_SEGMENT_LENGTH + 1)
        with pytest.raises(PageKeyError):
            validate_page_key(over)
        assert len(over) > _STORE_PAGE_KEY_MAX_LEN  # the store refuses it too


class TestMemoryPathRegression:
    """The gate: the memory path functions are byte-identical after W3.

    The expected strings below were computed from the pre-W3 layout and
    are pinned here so no later change can move a memory path or a slug
    silently.  W3 adds the wiki surface only; ``memory_path`` and
    ``slugify`` keep their behaviour verbatim.
    """

    @pytest.mark.parametrize(
        ("topic", "category", "subcategory", "memory_id", "expected"),
        [
            ("claude", None, None, _ID_1, f"claude/{_ID_1}.md"),
            ("sql", "index", None, _ID_1, f"sql/index/{_ID_1}.md"),
            ("sql", None, "sqlite-vec", _ID_2, f"sql/sqlite-vec/{_ID_2}.md"),
            ("sql", "index", "sqlite-vec", _ID_3, f"sql/index/sqlite-vec/{_ID_3}.md"),
            ("sql", "migrations", None, _ID_4, f"sql/migrations/{_ID_4}.md"),
            ("", None, None, _ID_1, f"memory/{_ID_1}.md"),
            ("CON", None, None, _ID_1, f"memory/{_ID_1}.md"),
            ("com9", "LPT1", None, _ID_2, f"memory/memory/{_ID_2}.md"),
            ("WORK", None, None, _ID_4, f"work/{_ID_4}.md"),
            ("Work", None, None, _ID_4, f"work/{_ID_4}.md"),
            ("C++", None, None, _ID_1, f"c/{_ID_1}.md"),
            ("../etc", None, None, _ID_1, f"etc/{_ID_1}.md"),
            ("Проект", None, None, _ID_2, f"проект/{_ID_2}.md"),
            ("Straße", None, None, _ID_3, f"strasse/{_ID_3}.md"),
            ("loci", "", None, _ID_4, f"loci/memory/{_ID_4}.md"),
            ("mem-core", "ops fact", None, _ID_1, f"mem-core/ops-fact/{_ID_1}.md"),
        ],
    )
    def test_memory_path_bytes_unchanged(
        self,
        topic: str,
        category: str | None,
        subcategory: str | None,
        memory_id: str,
        expected: str,
    ) -> None:
        path = memory_path(
            topic=topic, category=category, subcategory=subcategory, memory_id=memory_id
        )
        assert path == expected

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("Mem Core Deck", "mem-core-deck"),
            # Unicode letters survive slugify for topic folders — unchanged
            # behaviour; pages refuse the non-ASCII result (decision (a)).
            ("café", "café"),
            ("cafe\u0301", "café"),
            ("Проект", "проект"),
            ("Straße", "strasse"),
            ("C++", "c"),
            ("../etc/passwd", "etc-passwd"),
            ("work.  ", "work"),
            ("CON", ""),
            ('a/b\\c:d*e?f"g<h>i|j', "a-b-c-d-e-f-g-h-i-j"),
            ("index", "index"),
            ("_wiki", "wiki"),
            ("İ", "i"),
        ],
    )
    def test_slugify_bytes_unchanged(self, raw: str, expected: str) -> None:
        assert slugify(raw) == expected


@given(key=st.text())
@settings(max_examples=100)
def test_property_page_path_shape(key: str) -> None:
    """Every accepted page path has exactly two segments under the
    reserved root, a slug that is pure-ASCII (the store's shape), never
    starts with ``_``, is idempotent under ``slugify``, and is within the
    segment cap.  A refused key raises the typed error, never a path."""
    try:
        path = page_path(key)
    except PageKeyError:
        return
    segments = path.split("/")
    assert len(segments) == 2
    assert segments[0] == WIKI_ROOT
    stem = segments[1][: -len(".md")]
    assert stem != ""
    assert not stem.startswith("_")
    assert "_" not in stem
    assert stem != INDEX_KEY
    assert len(stem) <= MAX_SEGMENT_LENGTH
    assert stem == slugify(stem)
    assert _STORE_PAGE_KEY_PATTERN.fullmatch(stem) is not None
    assert page_path(key) == path  # deterministic


@given(key=st.text())
@settings(max_examples=100)
def test_property_accepted_keys_agree_with_the_store_shape(key: str) -> None:
    """If the layout accepts a key, the slug it produced is exactly the
    shape the store's regex accepts — the two sides never diverge on a
    slug the layout mints."""
    try:
        path = page_path(key)
    except PageKeyError:
        return
    stem = path.rsplit("/", 1)[-1][: -len(".md")]
    assert validate_page_key(stem) == stem
    assert _STORE_PAGE_KEY_PATTERN.fullmatch(stem) is not None
