"""Tests for the page codec — wiki-layer plan §2.3, segment W2.

Covers, per the segment brief:

- a full round trip — a page row plus its atoms to bytes and back, the
  same header values out and a byte-identical body
- deterministic index encoding — two runs over the same rows produce
  identical bytes
- ``is_memory_file`` / ``is_page_file`` mutual exclusion, both ways
- an oversized body raising the typed oversize error
- decode rejecting a missing format field, a wrong marker, an unquoted
  value, an unknown field and a count mismatch
- the header field ORDER asserted on the raw bytes, not on parsed
  values

The byte discipline of the memory files carries over verbatim: UTF-8,
LF, no BOM, double-quoted header values through the same escaping, one
final newline, the 64 KiB cap.
"""

import hashlib
import json

import pytest
from hypothesis import given
from hypothesis import strategies as st

from mem_core.sync import codec
from mem_core.sync.codec import (
    INDEX_GENERATED_MARKER,
    MAX_TEXT_BYTES,
    PAGE_FORMAT_MARKER,
    decode_page_file,
    encode_page_file,
    encode_page_index_file,
    is_memory_file,
    is_page_file,
)
from mem_core.sync.errors import (
    ClusterDecodeError,
    ClusterFormatError,
    ClusterOversizeError,
)

# Independent pins — re-declared here, never imported from the
# implementation, so a change to a value breaks these tests.
_PAGE_MARKER_PIN = "mem-core-page/1"
_INDEX_GENERATED_PIN = "mem-core-wiki-index/1"
_MAX_TEXT_BYTES_PIN = 65_536
_PAGE_HEADER_ORDER_PIN = (
    "format",
    "page",
    "project",
    "title",
    "summary",
    "atoms",
    "count",
    "compiler",
    "compiled_at",
)
_PAGE_INDEX_HEADER_ORDER_PIN = ("format", "page", "generated", "count")
_SOURCES_HEADING_PIN = "## Sources"

_text = st.text()
_nonempty_text = st.text(min_size=1)


def _atom_row(
    idx: int = 0,
    *,
    project: str = "curiosity-site",
    created_at: str = "2026-12-23 05:10:00",
) -> dict:
    """One cited-atom row in the memory-record shape of plan §2.3."""
    return {
        "memory_id": hashlib.sha256(f"atom-{idx}".encode()).hexdigest(),
        "created_at": created_at,
        "project": project,
    }


def _atom_rows(count: int = 2) -> list[dict]:
    return [_atom_row(i) for i in range(count)]


def _page_row(**overrides) -> dict:
    row = {
        "page_key": "mem-core-deck",
        "project": "curiosity-site",
        "title": "mem-core pitch deck: story spine, sharing slide, verification",
        "summary": "How the mem-core deck is built and checked.",
        "body": "# mem-core pitch deck\n\nSome body text.\n",
        "compiler": "wiki-compile/1+test",
        "compiled_at": "2026-12-26T05:10:00+00:00",
    }
    row.update(overrides)
    return row


def _index_row(**overrides) -> dict:
    row = {
        "page_key": "mem-core-deck",
        "project": "curiosity-site",
        "title": "mem-core pitch deck",
        "summary": "How the deck is built.",
        "atom_ids": ["a" * 64, "b" * 64],
        "compiled_at": "2026-12-26T05:10:00+00:00",
    }
    row.update(overrides)
    return row


def _memory_file_bytes() -> bytes:
    record = {
        "type": "memory",
        "key": hashlib.sha256(b"a note").hexdigest(),
        "content": "a note",
        "provenance": {},
        "topic": "loci",
        "importance": 1.0,
        "project": "mem-core",
    }
    return codec.encode_memory_file(record)


def _encode_one() -> bytes:
    return encode_page_file(_page_row(), _atom_rows(2))


def _header_names(data: bytes) -> list[str]:
    """Header field names of a page file, in raw order, parsed by hand."""
    lines = data.decode("utf-8").split("\n")
    assert lines[0] == "---"
    names: list[str] = []
    for line in lines[1:]:
        if line == "---":
            break
        name, _, value = line.partition(": ")
        assert value.startswith('"') and value.endswith('"'), line
        names.append(name)
    return names


def _mutated(data: bytes, old: bytes, new: bytes) -> bytes:
    assert old in data, "mutation target missing from the fixture"
    return data.replace(old, new, 1)


def _expected_atoms_hash(atoms: list[dict]) -> str:
    joined = "\n".join(sorted(a["memory_id"] for a in atoms))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Pins and the full round trip
# ---------------------------------------------------------------------------


def test_pins_match_the_brief() -> None:
    assert PAGE_FORMAT_MARKER == _PAGE_MARKER_PIN
    assert INDEX_GENERATED_MARKER == _INDEX_GENERATED_PIN
    assert MAX_TEXT_BYTES == _MAX_TEXT_BYTES_PIN
    assert codec.PAGE_INDEX_KEY == "index"


def test_full_round_trip() -> None:
    row = _page_row()
    atoms = _atom_rows(2)
    data = encode_page_file(row, atoms)
    decoded = decode_page_file(data)

    # Same header values out.
    assert decoded.page_key == row["page_key"]
    assert decoded.project == row["project"]
    assert decoded.title == row["title"]
    assert decoded.summary == row["summary"]
    assert decoded.compiler == row["compiler"]
    assert decoded.compiled_at == row["compiled_at"]
    assert decoded.count == 2
    assert decoded.generated is None
    assert decoded.atoms_hash == _expected_atoms_hash(atoms)
    # Sources lines in the §2.3 shape, sorted by atom id.
    ordered = sorted(atoms, key=lambda a: a["memory_id"])
    assert decoded.sources == tuple(
        f"{a['memory_id'][:8]} ({a['created_at'][:10]}) {a['project']}" for a in ordered
    )
    # Byte-identical body, and re-encoding produces the same bytes.
    assert decoded.body == row["body"]
    assert encode_page_file(row, atoms) == data
    # The byte discipline: one final newline, LF only, no BOM.
    assert data.endswith(b"\n") and not data.endswith(b"\n\n")
    assert b"\r" not in data
    assert not data.startswith(b"\xef\xbb\xbf")


def test_body_without_final_newline_round_trips_verbatim() -> None:
    row = _page_row(body="# deck\n\nNo trailing newline.")
    decoded = decode_page_file(encode_page_file(row, _atom_rows(1)))
    assert decoded.body == row["body"]


def test_body_mentioning_the_sources_heading_round_trips() -> None:
    row = _page_row(body="# deck\n\nA ## Sources line inside the body.\n")
    decoded = decode_page_file(encode_page_file(row, _atom_rows(1)))
    assert decoded.body == row["body"]


def test_empty_citation_set() -> None:
    data = encode_page_file(_page_row(), [])
    decoded = decode_page_file(data)
    assert decoded.count == 0
    assert decoded.sources == ()
    assert decoded.body == _page_row()["body"]
    # sha256 of the empty string — the hash of "no cited atoms".
    assert decoded.atoms_hash == hashlib.sha256(b"").hexdigest()


def test_page_encoding_is_deterministic_and_atom_order_free() -> None:
    row = _page_row()
    atoms = _atom_rows(3)
    first = encode_page_file(row, atoms)
    assert encode_page_file(row, _atom_rows(3)) == first
    assert encode_page_file(row, list(reversed(atoms))) == first


def test_empty_optional_fields_are_omitted() -> None:
    row = _page_row(summary="", compiler=None, compiled_at=None)
    data = encode_page_file(row, _atom_rows(1))
    names = _header_names(data)
    assert "summary" not in names
    assert "compiler" not in names
    assert "compiled_at" not in names
    decoded = decode_page_file(data)
    assert decoded.summary is None
    assert decoded.compiler is None
    assert decoded.compiled_at is None


# ---------------------------------------------------------------------------
# Header field ORDER asserted on the raw bytes
# ---------------------------------------------------------------------------


def test_header_field_order_on_raw_bytes() -> None:
    data = _encode_one()
    assert _header_names(data) == list(_PAGE_HEADER_ORDER_PIN)
    # No layout and no key field: that is what keeps is_memory_file false.
    assert b"\nlayout:" not in data
    assert b"\nkey:" not in data


def test_exact_header_block_bytes() -> None:
    atoms = _atom_rows(2)
    data = _encode_one()
    expected = (
        "---\n"
        f'format: "{_PAGE_MARKER_PIN}"\n'
        'page: "mem-core-deck"\n'
        'project: "curiosity-site"\n'
        'title: "mem-core pitch deck: story spine, sharing slide, verification"\n'
        'summary: "How the mem-core deck is built and checked."\n'
        f'atoms: "{_expected_atoms_hash(atoms)}"\n'
        'count: "2"\n'
        'compiler: "wiki-compile/1+test"\n'
        'compiled_at: "2026-12-26T05:10:00+00:00"\n'
        "---\n"
        "\n"
    )
    assert data.startswith(expected.encode("utf-8"))


# ---------------------------------------------------------------------------
# The generated index: determinism and shape
# ---------------------------------------------------------------------------


def test_index_encoding_is_deterministic_two_runs_identical_bytes() -> None:
    rows = [
        _index_row(page_key="b-page", title="B page"),
        _index_row(page_key="a-page", title="A page", project="mem-core"),
    ]
    first = encode_page_index_file(rows)
    assert encode_page_index_file(list(rows)) == first
    # Row order does not matter: pages are grouped and sorted.
    assert encode_page_index_file(list(reversed(rows))) == first


def test_index_round_trip() -> None:
    rows = [
        _index_row(page_key="b-page", title="B page"),
        _index_row(
            page_key="a-page", title="A page", project="mem-core", compiled_at=None
        ),
    ]
    data = encode_page_index_file(rows)
    decoded = decode_page_file(data)

    assert decoded.page_key == "index"
    assert decoded.generated == _INDEX_GENERATED_PIN
    assert decoded.count == 2
    assert decoded.sources == ()
    assert data.endswith(b"\n") and not data.endswith(b"\n\n")
    assert b"\r" not in data
    # Header field order on raw bytes: no clock value anywhere.
    assert _header_names(data) == list(_PAGE_INDEX_HEADER_ORDER_PIN)
    # Body: projects in lexicographic order (curiosity-site < mem-core),
    # pages by page_key, date or "-".
    assert decoded.body.startswith("# mem-core wiki\n\n>")
    assert decoded.body.index("## curiosity-site") < decoded.body.index("## mem-core")
    assert "| [A page](./a-page.md) | How the deck is built. | 2 | - |" in decoded.body
    assert (
        "| [B page](./b-page.md) | How the deck is built. | 2 | 2026-12-26 |"
        in decoded.body
    )


def test_index_empty_rows() -> None:
    data = encode_page_index_file([])
    decoded = decode_page_file(data)
    assert decoded.count == 0
    assert decoded.body.startswith("# mem-core wiki\n\n>")
    assert "## " not in decoded.body


def test_index_accepts_json_string_atom_ids() -> None:
    list_row = _index_row(atom_ids=["a" * 64, "b" * 64])
    str_row = _index_row(atom_ids=json.dumps(["a" * 64, "b" * 64]))
    assert encode_page_index_file([list_row]) == encode_page_index_file([str_row])


# ---------------------------------------------------------------------------
# Recogniser mutual exclusion, both ways
# ---------------------------------------------------------------------------


def test_recognisers_are_mutually_exclusive() -> None:
    page = _encode_one()
    index = encode_page_index_file([_index_row()])
    memory = _memory_file_bytes()

    # Pages are pages, and never memories.
    assert is_page_file(page) and is_page_file(index)
    assert not is_memory_file(page) and not is_memory_file(index)
    # Memories are memories, and never pages.
    assert is_memory_file(memory)
    assert not is_page_file(memory)
    # Non-page markdown and garbage are left alone.
    assert not is_page_file(b"# README\n\nNothing here.\n")
    assert not is_page_file(b"")
    assert not is_page_file(b"\xff\xfe not utf-8")
    assert not is_page_file(b"\xef\xbb\xbf" + page)
    assert not is_memory_file(b"")
    # And the decoders agree with the recognisers.
    with pytest.raises(ClusterFormatError, match="missing the format"):
        decode_page_file(memory)
    with pytest.raises(ClusterFormatError, match="layout version"):
        codec.decode_memory_file(index)


# ---------------------------------------------------------------------------
# The oversize cap — the same typed error as the memory codec
# ---------------------------------------------------------------------------


def test_oversized_body_raises_the_typed_error_on_encode() -> None:
    row = _page_row(body="x" * (_MAX_TEXT_BYTES_PIN + 10))
    with pytest.raises(ClusterOversizeError) as exc:
        encode_page_file(row, _atom_rows(1))
    assert "over the 65536-byte cap" in str(exc.value)


def test_decode_rejects_an_oversized_body() -> None:
    # Hand-built: the encoder refuses it, so the cap is exercised on the
    # decode side with a file that is otherwise valid.
    atom = _atom_rows(1)[0]
    line = f"{atom['memory_id'][:8]} ({atom['created_at'][:10]}) {atom['project']}"
    body_section = (
        "y" * (_MAX_TEXT_BYTES_PIN + 10)
        + "\n"
        + _SOURCES_HEADING_PIN
        + "\n"
        + line
        + "\n"
    )
    data = (
        "---\n"
        f'format: "{_PAGE_MARKER_PIN}"\n'
        'page: "big"\n'
        'project: "curiosity-site"\n'
        'title: "Big"\n'
        f'atoms: "{_expected_atoms_hash([atom])}"\n'
        'count: "1"\n'
        "---\n"
        "\n" + body_section
    ).encode("utf-8")
    with pytest.raises(ClusterOversizeError):
        decode_page_file(data)


# ---------------------------------------------------------------------------
# Decode rejections
# ---------------------------------------------------------------------------


def test_decode_rejects_missing_format_field() -> None:
    data = _mutated(_encode_one(), b'format: "mem-core-page/1"\n', b"")
    with pytest.raises(ClusterFormatError, match="missing the format"):
        decode_page_file(data)


def test_decode_rejects_a_wrong_marker() -> None:
    data = _mutated(_encode_one(), b'"mem-core-page/1"', b'"mem-core-page/2"')
    with pytest.raises(ClusterFormatError, match="is not"):
        decode_page_file(data)
    data = _mutated(_encode_one(), b'"mem-core-page/1"', b'"mem-core-cluster/1"')
    with pytest.raises(ClusterFormatError, match="is not"):
        decode_page_file(data)


def test_decode_rejects_an_unquoted_value() -> None:
    data = _mutated(_encode_one(), b'summary: "How', b"summary: How")
    with pytest.raises(ClusterFormatError, match="double-quoted"):
        decode_page_file(data)


def test_decode_rejects_an_unknown_field() -> None:
    # layout is a memory-file field — a page file may not carry it.
    data = _mutated(_encode_one(), b"count:", b'layout: "2"\ncount:')
    with pytest.raises(ClusterFormatError, match="unknown header field"):
        decode_page_file(data)
    data = _mutated(_encode_one(), b"count:", b'embedding: "none"\ncount:')
    with pytest.raises(ClusterFormatError, match="unknown header field"):
        decode_page_file(data)


def test_decode_rejects_a_missing_required_field() -> None:
    data = _mutated(_encode_one(), b'count: "2"\n', b"")
    with pytest.raises(ClusterFormatError, match="missing field"):
        decode_page_file(data)


def test_decode_rejects_a_count_mismatch() -> None:
    data = _mutated(_encode_one(), b'count: "2"', b'count: "3"')
    with pytest.raises(ClusterFormatError, match="does not match"):
        decode_page_file(data)
    data = _mutated(_encode_one(), b'count: "2"', b'count: "1"')
    with pytest.raises(ClusterFormatError, match="does not match"):
        decode_page_file(data)


def test_decode_rejects_a_non_numeric_count() -> None:
    data = _mutated(_encode_one(), b'count: "2"', b'count: "two"')
    with pytest.raises(ClusterFormatError, match="is not a number"):
        decode_page_file(data)


def test_decode_rejects_a_bad_atoms_hash() -> None:
    good = f'atoms: "{_expected_atoms_hash(_atom_rows(2))}"'.encode()
    data = _mutated(_encode_one(), good, b'atoms: "not-a-hash"')
    with pytest.raises(ClusterFormatError, match="sha256"):
        decode_page_file(data)


def test_decode_rejects_a_header_without_the_page_field() -> None:
    data = _mutated(_encode_one(), b'page: "mem-core-deck"\n', b"")
    with pytest.raises(ClusterFormatError, match="non-empty string"):
        decode_page_file(data)


def test_decode_rejects_a_body_without_the_sources_section() -> None:
    data = _mutated(_encode_one(), b"\n## Sources\n", b"\n## No Sources here\n")
    with pytest.raises(ClusterFormatError, match="no '## Sources' section"):
        decode_page_file(data)


def test_decode_rejects_bom_and_non_utf8() -> None:
    page = _encode_one()
    with pytest.raises(ClusterDecodeError):
        decode_page_file(b"\xef\xbb\xbf" + page)
    with pytest.raises(ClusterDecodeError):
        decode_page_file(b"\xff\xfe\x00not utf-8")


def test_decode_rejects_index_shape_violations() -> None:
    index = encode_page_index_file([_index_row()])
    # A clock value instead of the generated marker.
    data = _mutated(index, b'"mem-core-wiki-index/1"', b'"2026-12-26T05:10:00+00:00"')
    with pytest.raises(ClusterFormatError, match="is not"):
        decode_page_file(data)
    # The generated field missing entirely.
    data = _mutated(index, b'generated: "mem-core-wiki-index/1"\n', b"")
    with pytest.raises(ClusterFormatError, match="missing field"):
        decode_page_file(data)
    # A page field on the index shape.
    data = _mutated(index, b"count:", b'project: "curiosity-site"\ncount:')
    with pytest.raises(ClusterFormatError, match="unknown header field"):
        decode_page_file(data)
    # A page row claiming the index key carries the page fields.
    data = _mutated(_encode_one(), b'page: "mem-core-deck"', b'page: "index"')
    with pytest.raises(ClusterFormatError, match="unknown header field"):
        decode_page_file(data)


# ---------------------------------------------------------------------------
# Encode rejections
# ---------------------------------------------------------------------------


def test_encode_rejects_the_reserved_index_key() -> None:
    with pytest.raises(ClusterFormatError, match="reserved index key"):
        encode_page_file(_page_row(page_key="index"), _atom_rows(1))


def test_encode_rejects_duplicate_cited_atoms() -> None:
    atoms = _atom_rows(2)
    with pytest.raises(ClusterFormatError, match="appears twice"):
        encode_page_file(_page_row(), [atoms[0], atoms[0], atoms[1]])


def test_encode_rejects_a_bad_atom_created_at() -> None:
    with pytest.raises(ClusterFormatError, match="YYYY-MM-DD"):
        encode_page_file(_page_row(), [_atom_row(0, created_at="not a date")])


def test_encode_rejects_a_line_break_in_an_atom_field() -> None:
    with pytest.raises(ClusterFormatError, match="line break"):
        encode_page_file(_page_row(), [_atom_row(0, project="a\nb")])


def test_encode_rejects_an_atom_row_missing_memory_id() -> None:
    with pytest.raises(ClusterFormatError, match="memory_id"):
        encode_page_file(
            _page_row(), [{"created_at": "2026-12-23 05:10:00", "project": "p"}]
        )


def test_encode_rejects_an_uncompiled_page() -> None:
    with pytest.raises(ClusterFormatError, match="body must be a string"):
        encode_page_file(_page_row(body=None), _atom_rows(1))


def test_encode_rejects_a_non_mapping_row() -> None:
    with pytest.raises(ClusterFormatError, match="must be a mapping"):
        encode_page_file("not a row", _atom_rows(1))  # type: ignore[arg-type]


def test_index_rejects_bad_rows() -> None:
    with pytest.raises(ClusterFormatError, match="reserved index key"):
        encode_page_index_file([_index_row(page_key="index")])
    with pytest.raises(ClusterFormatError, match="appears twice"):
        encode_page_index_file([_index_row(), _index_row()])
    with pytest.raises(ClusterFormatError, match="line break"):
        encode_page_index_file([_index_row(title="a\nb")])
    with pytest.raises(ClusterFormatError, match="line break"):
        encode_page_index_file([_index_row(compiled_at="2026-12-26T05:10:00\n+00:00")])
    with pytest.raises(ClusterFormatError, match="not valid JSON"):
        encode_page_index_file([_index_row(atom_ids="not json")])
    with pytest.raises(ClusterFormatError, match="must be a list"):
        encode_page_index_file([_index_row(atom_ids=5)])
    with pytest.raises(ClusterFormatError, match="non-empty strings"):
        encode_page_index_file([_index_row(atom_ids=["", "x"])])
    with pytest.raises(ClusterFormatError, match="must be a mapping"):
        encode_page_index_file(["not a row"])  # type: ignore[list-item]


# ---------------------------------------------------------------------------
# Property: round trip over arbitrary text
# ---------------------------------------------------------------------------


@given(title=_nonempty_text, body=_text, summary=_text)
def test_round_trip_hypothesis(title: str, body: str, summary: str) -> None:
    row = _page_row(title=title, body=body, summary=summary)
    atoms = _atom_rows(1)
    decoded = decode_page_file(encode_page_file(row, atoms))
    assert decoded.title == title
    assert decoded.body == body
    # An empty summary is omitted and decodes to None, as for memories.
    assert decoded.summary == (summary if summary else None)
    assert decoded.sources == (
        f"{atoms[0]['memory_id'][:8]} (2026-12-23) curiosity-site",
    )
