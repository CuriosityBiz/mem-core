"""Tests for mem_core.sync.layout — the cluster layout pure path functions.

Segment 3.2 verify gate: golden examples from the plan tree, slug safety on
Linux/macOS/Windows, unset category/sub-category mapping, and hypothesis
properties for determinism and path safety on hostile unicode.
"""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mem_core.sync import layout
from mem_core.sync.layout import (
    MAX_SEGMENT_LENGTH,
    memory_file_name,
    memory_path,
    slugify,
)

_GOLDEN_ID_1 = "3f9a1c5d90b2" + "0" * 52
_GOLDEN_ID_2 = "9b0d4e7f1a2c" + "1" * 52

# Independent pins — deliberately not imported from the implementation.
_OPENING_WORDS_LIMIT = 30
_ID_SUFFIX_LENGTH = 12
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
_FORBIDDEN_NAME_CHARS = set('<>:"/\\|?*')

_FORBIDDEN_IO_TOKENS = (
    "open(",
    "os.path",
    "os.sep",
    "os.makedirs",
    "pathlib",
    "mkdir",
    "listdir",
    "scandir",
    "socket",
    "subprocess",
    "shutil",
    "tempfile",
    "httpx",
    "requests",
    "glob",
    "llm",
)

_PATH_ARGS = st.fixed_dictionaries(
    {
        "project": st.text(),
        "category": st.one_of(st.none(), st.text()),
        "subcategory": st.one_of(st.none(), st.text()),
        "topic": st.text(),
        "text": st.text(),
        "memory_id": st.text(),
    }
)


class TestGoldenExamples:
    """The golden paths of the plan tree (ACTIVE.md §3.2, golden tree)."""

    def test_golden_general_unsorted_claude_path(self) -> None:
        """Unset category/sub-category, topic 'claude': the first golden file."""
        path = memory_path(
            project="memcore",
            category=None,
            subcategory=None,
            topic="claude",
            text="decided to keep sqlite vec as the primary store for vector data",
            memory_id=_GOLDEN_ID_1,
        )
        assert (
            path == "memcore/general/unsorted/claude/"
            "decided-to-keep-sqlite-vec-as-3f9a1c5d90b2.md"
        )

    def test_golden_work_coding_claude_follows_the_30_char_rule(self) -> None:
        """Second golden tree entry, corrected by the coordinator ruling:

        the rule text wins — the opening-words slug is cut at a word boundary
        within 30 characters, so the 32-character golden string
        ``use-a-single-sqlite-file-per-sto`` is not reproduced; the
        rule-correct form stops at ``use-a-single-sqlite-file-per`` (28).
        """
        path = memory_path(
            project="memcore",
            category="work",
            subcategory="coding",
            topic="claude",
            text="use a single sqlite file per storage engine, not per database",
            memory_id=_GOLDEN_ID_2,
        )
        assert (
            path == "memcore/work/coding/claude/"
            "use-a-single-sqlite-file-per-9b0d4e7f1a2c.md"
        )
        assert "use-a-single-sqlite-file-per-sto" not in path

    def test_golden_opening_words_slugs_are_within_the_limit(self) -> None:
        """Both golden slugs fit the 30-character word-boundary rule."""
        assert len("decided-to-keep-sqlite-vec-as") == 29 <= _OPENING_WORDS_LIMIT
        assert len("use-a-single-sqlite-file-per") == 28 <= _OPENING_WORDS_LIMIT


class TestSlugify:
    """Slug sanitiser: safe on Linux, macOS and Windows."""

    @pytest.mark.parametrize(
        "raw",
        ["a/b", "a\\b", "a:b", "a*b", "a?b", 'a"b', "a<b", "a>b", "a|b"],
    )
    def test_separators_and_reserved_chars_removed(self, raw: str) -> None:
        """Every Windows/POSIX separator character is gone from the slug."""
        slug = slugify(raw)
        assert slug != ""
        assert not _FORBIDDEN_NAME_CHARS & set(slug)

    def test_mixed_separators_collapse_to_single_hyphens(self) -> None:
        assert slugify('a/b\\c:d*e?f"g<h>i|j') == "a-b-c-d-e-f-g-h-i-j"

    def test_dot_dot_never_survives(self) -> None:
        assert ".." not in slugify("../etc/passwd")
        assert slugify("../etc/passwd") == "etc-passwd"
        assert slugify("..") == ""
        assert slugify("....") == ""

    @pytest.mark.parametrize(
        "reserved",
        [
            "CON",
            "con",
            "Con",
            "PRN",
            "AUX",
            "NUL",
            "nul",
            "COM1",
            "com9",
            "LPT1",
            "lpt9",
            "CON ",
            ".CON",
        ],
    )
    def test_windows_reserved_names_sanitize_to_empty(self, reserved: str) -> None:
        """Reserved names (case-insensitive) yield '' so callers fall back."""
        assert slugify(reserved) == ""

    def test_truncation_cannot_create_a_reserved_name(self) -> None:
        """The reserved check runs after the length cap, not before."""
        assert slugify("console", max_length=3) == ""
        assert slugify("console", max_length=4) == "cons"

    def test_trailing_dots_and_spaces_stripped(self) -> None:
        """Windows strips trailing dots and spaces on write; slugs never end in one."""
        assert slugify("work.  ") == "work"
        assert slugify("work\t\n") == "work"
        assert slugify("... ") == ""
        for raw in ("work.  ", "work\t", "... "):
            slug = slugify(raw)
            assert slug == slug.rstrip(". ")

    def test_control_characters_replaced(self) -> None:
        assert slugify("ab\x00cd") == "ab-cd"
        assert slugify("a\x1fb") == "a-b"

    def test_default_length_cap(self) -> None:
        assert slugify("x" * 200) == "x" * MAX_SEGMENT_LENGTH

    def test_custom_length_cap(self) -> None:
        assert slugify("x" * 20, max_length=5) == "x" * 5
        assert slugify("ab-cd", max_length=3) == "ab"
        assert slugify("x", max_length=0) == ""
        assert slugify("x", max_length=-1) == ""

    def test_casefolded_so_case_insensitive_filesystems_merge_spellings(self) -> None:
        assert slugify("WORK") == slugify("Work") == slugify("work") == "work"
        # German sharp s folds to ss: both spellings land in one directory.
        assert slugify("Stra\u00dfe") == slugify("STRASSE") == "strasse"

    def test_normalised_and_casefolded_together(self) -> None:
        # Precomposed vs decomposed e-acute: one slug.
        assert slugify("caf\u00e9") == slugify("cafe\u0301")
        # fi ligature and fullwidth letters fold under NFKC.
        assert slugify("\ufb01le") == "file"
        assert slugify("\uff21\uff22") == "ab"
        # Turkish capital I with dot folds to i plus a combining dot; the
        # dot is not alphanumeric and becomes a hyphen.
        assert slugify("\u0130stanbul") == "i-stanbul"
        assert slugify("\u0130") == "i"

    def test_non_ascii_letters_are_kept(self) -> None:
        """Unambiguous unicode survives; only the case folding applies."""
        project = "\u041f\u0440\u043e\u0435\u043a\u0442"
        assert slugify(project) == "\u043f\u0440\u043e\u0435\u043a\u0442"

    def test_empty_or_punctuation_only_text(self) -> None:
        assert slugify("") == ""
        assert slugify("   ") == ""
        assert slugify("***") == ""
        assert slugify("\U0001f600\U0001f680") == ""


class TestUnsetMapping:
    """Unset category/sub-category map to general/unsorted; fallbacks pinned."""

    @pytest.mark.parametrize("unset", [None, "", "   ", "\t\n "])
    def test_unset_category_maps_to_general(self, unset: str | None) -> None:
        path = memory_path(
            project="memcore",
            category=unset,
            subcategory=None,
            topic="claude",
            text="hello world",
            memory_id=_GOLDEN_ID_1,
        )
        assert path.startswith("memcore/general/unsorted/claude/")

    @pytest.mark.parametrize("unset", [None, "", "   ", "\t\n "])
    def test_unset_subcategory_maps_to_unsorted(self, unset: str | None) -> None:
        path = memory_path(
            project="memcore",
            category="work",
            subcategory=unset,
            topic="claude",
            text="hello world",
            memory_id=_GOLDEN_ID_1,
        )
        assert path.startswith("memcore/work/unsorted/claude/")

    def test_subcategory_without_category_stands_in_general_under_that_room(
        self,
    ) -> None:
        path = memory_path(
            project="p",
            category=None,
            subcategory="coding",
            topic="t",
            text="x",
            memory_id="abc",
        )
        assert path == "p/general/coding/t/x-abc.md"

    @pytest.mark.parametrize("junk", ["***", "...", "CON", "  \t "])
    def test_unsanitizable_category_falls_back_to_general(self, junk: str) -> None:
        path = memory_path(
            project="p",
            category=junk,
            subcategory=None,
            topic="t",
            text="x",
            memory_id="abc",
        )
        assert path.startswith("p/general/unsorted/t/")

    @pytest.mark.parametrize("junk", ["***", "...", "CON"])
    def test_unsanitizable_subcategory_falls_back_to_unsorted(self, junk: str) -> None:
        path = memory_path(
            project="p",
            category="work",
            subcategory=junk,
            topic="t",
            text="x",
            memory_id="abc",
        )
        assert path.startswith("p/work/unsorted/t/")

    @pytest.mark.parametrize("blank", ["", "   ", "***", "CON"])
    def test_blank_or_reserved_project_falls_back_to_memory_wing(
        self, blank: str
    ) -> None:
        path = memory_path(
            project=blank,
            category=None,
            subcategory=None,
            topic="t",
            text="x",
            memory_id="abc",
        )
        assert path.startswith("memory/general/unsorted/t/")

    @pytest.mark.parametrize("blank", ["", "   ", "***", "CON"])
    def test_blank_or_reserved_topic_falls_back_to_memory_drawer(
        self, blank: str
    ) -> None:
        path = memory_path(
            project="p",
            category=None,
            subcategory=None,
            topic=blank,
            text="x",
            memory_id="abc",
        )
        assert path == "p/general/unsorted/memory/x-abc.md"


class TestMemoryFileName:
    """File names: opening words plus 12 id characters, never empty or unsafe."""

    def test_opening_words_plus_id_suffix(self) -> None:
        assert (
            memory_file_name("hello world", _GOLDEN_ID_1)
            == "hello-world-3f9a1c5d90b2.md"
        )

    @pytest.mark.parametrize("text", ["", "   \n ", "***", "\U0001f600"])
    def test_empty_opening_words_fall_back_to_memory_prefix(self, text: str) -> None:
        assert memory_file_name(text, _GOLDEN_ID_1) == "memory-3f9a1c5d90b2.md"

    def test_id_shorter_than_twelve_chars_used_as_is(self) -> None:
        assert memory_file_name("hi there", "abc") == "hi-there-abc.md"

    def test_empty_id_drops_the_hyphen(self) -> None:
        assert memory_file_name("hi there", "") == "hi-there.md"
        assert memory_file_name("", "") == "memory.md"

    def test_hostile_id_cannot_inject_separators(self) -> None:
        """The id suffix is sanitized like any slug (invariant 7)."""
        assert memory_file_name("hi", "../../etc") == "hi-etc.md"
        assert memory_file_name("hi", "../") == "hi.md"
        assert memory_file_name("hi", "a\\b:c*?") == "hi-a-b-c.md"

    def test_normalisation_expansion_cannot_grow_the_suffix(self) -> None:
        """The fi ligature normalises to two letters; the suffix stays at 12."""
        assert memory_file_name("hi", "\ufb01" * 12) == "hi-fifififififi.md"

    def test_opening_words_cut_at_word_boundary_within_limit(self) -> None:
        name = memory_file_name(
            "use a single sqlite file per storage engine, not per database",
            _GOLDEN_ID_2,
        )
        assert name == "use-a-single-sqlite-file-per-9b0d4e7f1a2c.md"

    def test_first_word_longer_than_limit_is_hard_cut(self) -> None:
        name = memory_file_name("x" * 40 + " y", "abc")
        assert name == "x" * _OPENING_WORDS_LIMIT + "-abc.md"

    def test_reserved_opening_words_fall_back_to_memory_prefix(self) -> None:
        """A stem that is exactly a reserved name is unsafe on Windows even
        with the .md extension; a multi-word slug is not reserved."""
        assert memory_file_name("CON", _GOLDEN_ID_1) == "memory-3f9a1c5d90b2.md"
        assert memory_file_name("CON", "") == "memory.md"
        assert memory_file_name("CON plan", _GOLDEN_ID_1) == "con-plan-3f9a1c5d90b2.md"


class TestNoIoAndNoModelInLayout:
    """The layout module performs no I/O and imports no model runtime."""

    def test_layout_source_has_no_io_or_model_tokens(self) -> None:
        """Grep the module source (pattern: test_storer.py TestNoLLM)."""
        source = open(layout.__file__, encoding="utf-8").read().lower()
        for token in _FORBIDDEN_IO_TOKENS:
            assert token not in source, f"Found '{token}' in layout.py"


@given(args=_PATH_ARGS)
@settings(max_examples=100)
def test_property_path_is_deterministic(args: dict[str, str | None]) -> None:
    """A new memory maps to exactly one file path, and always the same one."""
    first = memory_path(**args)  # type: ignore[arg-type]
    second = memory_path(**args)  # type: ignore[arg-type]
    assert first == second


@given(args=_PATH_ARGS)
@settings(max_examples=100)
def test_property_path_is_safe_on_all_platforms(args: dict[str, str | None]) -> None:
    """Every segment is a valid, non-empty, non-traversing directory name on
    Linux, macOS and Windows; the file name always ends in .md."""
    path = memory_path(**args)  # type: ignore[arg-type]
    segments = path.split("/")
    assert len(segments) == 5
    directories, file_name = segments[:-1], segments[-1]
    for segment in directories:
        assert segment != ""
        assert ".." not in segment
        assert not _FORBIDDEN_NAME_CHARS & set(segment)
        assert len(segment) <= MAX_SEGMENT_LENGTH
        assert segment == segment.strip(". ")
        assert segment not in _WINDOWS_RESERVED
    assert file_name.endswith(".md")
    assert ".." not in file_name
    assert not _FORBIDDEN_NAME_CHARS & set(file_name)
    assert len(file_name) <= _OPENING_WORDS_LIMIT + 1 + _ID_SUFFIX_LENGTH + 3


@given(text=st.text())
@settings(max_examples=100)
def test_property_opening_words_within_limit(text: str) -> None:
    """The opening-words part of a file name never exceeds 30 characters."""
    suffix = "0123456789ab"
    name = memory_file_name(text, suffix)
    stem = name[: -len(".md")]
    assert stem.endswith("-" + suffix)
    words_part = stem[: -len(suffix) - 1]
    assert len(words_part) <= _OPENING_WORDS_LIMIT
