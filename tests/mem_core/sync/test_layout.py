"""Tests for mem_core.sync.layout — the cluster layout v2 pure path functions.

Depth tests for the four placements of the plan v3 §2 tree (topic level,
category level, sub-category level, full depth), determinism, the fallback
segment for empty and reserved slugs, the id rule (64 lowercase hex), and
the slug rules unchanged from layout v1.
"""

import re

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mem_core.sync import layout
from mem_core.sync.layout import MAX_SEGMENT_LENGTH, memory_path, slugify

_ID_1 = "3f9a1c5d90b2" + "0" * 52
_ID_2 = "9b0d4e7f1a2c" + "1" * 52
_ID_3 = "7c21e0ab55f1" + "2" * 52
_ID_4 = "c1d2e3f4a5b6" + "3" * 52

# Independent pins — deliberately not imported from the implementation.
_HEX_ID_PATTERN = re.compile(r"[0-9a-f]{64}")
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

_HEX_ID = st.text(alphabet="0123456789abcdef", min_size=64, max_size=64)

_PATH_ARGS = st.fixed_dictionaries(
    {
        "topic": st.text(),
        "category": st.one_of(st.none(), st.text()),
        "subcategory": st.one_of(st.none(), st.text()),
        "memory_id": _HEX_ID,
    }
)


class TestDepthPlacements:
    """The four placements of the plan v3 §2 tree, at every depth."""

    def test_topic_level_no_category_no_subcategory(self) -> None:
        """A memory without category or sub-category sits at the topic level."""
        path = memory_path(
            topic="claude",
            category=None,
            subcategory=None,
            memory_id=_ID_1,
        )
        assert path == f"claude/{_ID_1}.md"

    def test_category_level_category_without_subcategory(self) -> None:
        """A memory with a category but no sub-category adds one level."""
        path = memory_path(
            topic="sql",
            category="index",
            subcategory=None,
            memory_id=_ID_1,
        )
        assert path == f"sql/index/{_ID_1}.md"

    def test_subcategory_level_without_category_removes_the_category_level(
        self,
    ) -> None:
        """An unset category removes that level instead of standing in for
        it; a set sub-category then sits directly under the topic."""
        path = memory_path(
            topic="sql",
            category=None,
            subcategory="sqlite-vec",
            memory_id=_ID_1,
        )
        assert path == f"sql/sqlite-vec/{_ID_1}.md"

    def test_full_depth_category_and_subcategory(self) -> None:
        """A memory with both levels sits at the full depth."""
        path = memory_path(
            topic="sql",
            category="index",
            subcategory="sqlite-vec",
            memory_id=_ID_2,
        )
        assert path == f"sql/index/sqlite-vec/{_ID_2}.md"

    def test_golden_folder_of_the_plan_tree(self) -> None:
        """The example topic folder of plan v3 §2, one memory per depth."""
        base = "sql"
        assert (
            memory_path(topic=base, category=None, subcategory=None, memory_id=_ID_2)
            == f"{base}/{_ID_2}.md"
        )
        assert (
            memory_path(topic=base, category="index", subcategory=None, memory_id=_ID_1)
            == f"{base}/index/{_ID_1}.md"
        )
        assert (
            memory_path(
                topic=base,
                category="index",
                subcategory="sqlite-vec",
                memory_id=_ID_3,
            )
            == f"{base}/index/sqlite-vec/{_ID_3}.md"
        )
        assert (
            memory_path(
                topic=base,
                category="migrations",
                subcategory=None,
                memory_id=_ID_4,
            )
            == f"{base}/migrations/{_ID_4}.md"
        )

    def test_file_name_is_the_id(self) -> None:
        """The file name carries the id — the rule a deleted path names its
        memory by — and nothing else (no opening words, no id suffix)."""
        path = memory_path(
            topic="claude",
            category=None,
            subcategory=None,
            memory_id=_ID_1,
        )
        file_name = path.rsplit("/", 1)[-1]
        assert file_name == f"{_ID_1}.md"
        assert "decided" not in file_name


class TestFallbackSegment:
    """Empty and reserved values take the fallback segment ``memory``;
    unset (``None``) removes the level instead."""

    @pytest.mark.parametrize("blank", ["", "   ", "***", "CON", "com9", "\U0001f600"])
    def test_blank_or_reserved_topic_falls_back_to_memory(self, blank: str) -> None:
        path = memory_path(
            topic=blank,
            category=None,
            subcategory=None,
            memory_id=_ID_1,
        )
        assert path == f"memory/{_ID_1}.md"

    @pytest.mark.parametrize("junk", ["", "   ", "***", "CON"])
    def test_empty_or_reserved_category_takes_the_memory_level(self, junk: str) -> None:
        path = memory_path(
            topic="sql",
            category=junk,
            subcategory=None,
            memory_id=_ID_1,
        )
        assert path == f"sql/memory/{_ID_1}.md"

    @pytest.mark.parametrize("junk", ["", "   ", "***", "LPT1"])
    def test_empty_or_reserved_subcategory_takes_the_memory_level(
        self, junk: str
    ) -> None:
        path = memory_path(
            topic="sql",
            category="index",
            subcategory=junk,
            memory_id=_ID_1,
        )
        assert path == f"sql/index/memory/{_ID_1}.md"

    def test_unset_levels_remove_rather_than_fall_back(self) -> None:
        """``None`` is not an empty slug: it removes the level, so neither
        ``general`` nor ``unsorted`` nor a stand-in ``memory`` appears."""
        path = memory_path(
            topic="sql",
            category=None,
            subcategory=None,
            memory_id=_ID_1,
        )
        assert path == f"sql/{_ID_1}.md"
        for stand_in in ("general", "unsorted"):
            assert stand_in not in path

    def test_values_that_slug_alike_share_one_folder(self) -> None:
        """Plan v3 §2: ``C++`` and ``c`` share a folder; the headers keep
        the distinct values, so nothing is lost."""
        a = memory_path(topic="C++", category=None, subcategory=None, memory_id=_ID_1)
        b = memory_path(topic="c", category=None, subcategory=None, memory_id=_ID_1)
        assert a == b == f"c/{_ID_1}.md"

    def test_case_and_normalisation_variants_share_one_folder(self) -> None:
        """Case-folding and NFKC merge spellings, as in layout v1."""
        assert (
            memory_path(topic="WORK", category=None, subcategory=None, memory_id=_ID_1)
            == memory_path(
                topic="Work", category=None, subcategory=None, memory_id=_ID_1
            )
            == f"work/{_ID_1}.md"
        )


class TestIdRule:
    """The file name is the id: 64 lowercase hex characters or nothing."""

    @pytest.mark.parametrize("memory_id", [_ID_1, _ID_2, "0" * 64, "a" * 64])
    def test_valid_ids_are_accepted(self, memory_id: str) -> None:
        path = memory_path(
            topic="t", category=None, subcategory=None, memory_id=memory_id
        )
        assert path.endswith(f"/{memory_id}.md")

    @pytest.mark.parametrize(
        "memory_id",
        [
            "",  # empty
            "abc",  # short
            "0" * 63,  # one short of 64
            "0" * 65,  # one over 64
            "A" * 64,  # uppercase is not lowercase hex
            "0123456789abcdefG" + "0" * 47,  # one non-hex character
            "3f9a1c5d90b2" + "0" * 51 + "z",  # non-hex character at the end
            " " + _ID_1,  # leading whitespace
            _ID_1 + " ",  # trailing whitespace
            "../../etc/passwd",  # traversal attempt
            "a/b",  # separator attempt
            "con",  # a Windows reserved name is not a valid id either
        ],
    )
    def test_non_hex_id_raises(self, memory_id: str) -> None:
        with pytest.raises(ValueError, match="64 lowercase hex"):
            memory_path(
                topic="t",
                category=None,
                subcategory=None,
                memory_id=memory_id,
            )

    def test_a_refused_id_never_reaches_the_path(self) -> None:
        """The id validation runs before any path assembly, so no hostile
        id can produce a path at all (invariant 7)."""
        with pytest.raises(ValueError):
            memory_path(
                topic="t",
                category="../../etc",
                subcategory=None,
                memory_id=".." + "0" * 63,
            )


class TestSlugify:
    """Slug sanitiser: safe on Linux, macOS and Windows — unchanged from
    layout v1."""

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
def test_property_depth_follows_set_levels(args: dict[str, str | None]) -> None:
    """The path has 2 + (category set) + (subcategory set) segments: the
    topic level plus one segment per set level, then the file."""
    path = memory_path(**args)  # type: ignore[arg-type]
    category = args["category"]
    subcategory = args["subcategory"]
    expected_depth = 2 + (category is not None) + (subcategory is not None)
    assert len(path.split("/")) == expected_depth


@given(args=_PATH_ARGS)
@settings(max_examples=100)
def test_property_path_is_safe_on_all_platforms(args: dict[str, str | None]) -> None:
    """Every segment is a valid, non-empty, non-traversing directory name on
    Linux, macOS and Windows; the file name is exactly ``<id>.md``."""
    path = memory_path(**args)  # type: ignore[arg-type]
    memory_id = args["memory_id"]
    assert isinstance(memory_id, str)
    segments = path.split("/")
    assert 2 <= len(segments) <= 4
    directories, file_name = segments[:-1], segments[-1]
    for segment in directories:
        assert segment != ""
        assert ".." not in segment
        assert not _FORBIDDEN_NAME_CHARS & set(segment)
        assert len(segment) <= MAX_SEGMENT_LENGTH
        assert segment == segment.strip(". ")
        assert segment not in _WINDOWS_RESERVED
    assert file_name == f"{memory_id}.md"
    assert _HEX_ID_PATTERN.fullmatch(memory_id)


@given(memory_id=_HEX_ID)
@settings(max_examples=100)
def test_property_id_rule_accepts_exactly_the_pinned_shape(memory_id: str) -> None:
    """Every generated id is 64 lowercase hex and produces a valid path;
    mutating one character out of the hex alphabet is refused."""
    path = memory_path(topic="t", category="c", subcategory="s", memory_id=memory_id)
    assert path == f"t/c/s/{memory_id}.md"
    mutated = ("g" if memory_id[0] != "g" else "0") + memory_id[1:]
    with pytest.raises(ValueError):
        memory_path(topic="t", category="c", subcategory="s", memory_id=mutated)
