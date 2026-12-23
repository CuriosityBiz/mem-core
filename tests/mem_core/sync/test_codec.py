"""Tests for mem_core.sync.codec — the cluster codec pure encode/decode functions.

Segment 3.4 verify gate: the file shape (header between ``---`` fences,
blank line, verbatim text, exactly one final newline), byte determinism
across runs, exact round-trip including trailing whitespace and
non-printables, the forced-quoting header rule and its escaping, header-
based recognition (never by name), every typed failure kind (non-string
value, wrong id, oversize text, non-UTF-8, BOM, unknown layout version),
the manifest/occurrence/judgment/strand round-trips with their exact
field sets, the layout-version gate (a layout-1 manifest or header is
refused), and the no-I/O source guarantee.
"""

import hashlib
import json
import re
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mem_core.exchange import OccurrenceData, StrandData
from mem_core.sync import codec
from mem_core.sync.codec import (
    FORMAT_MARKER,
    LAYOUT_VERSION,
    MAX_TEXT_BYTES,
    decode_judgment,
    decode_manifest,
    decode_memory_file,
    decode_occurrence_line,
    decode_strand_record,
    encode_judgment,
    encode_manifest,
    encode_memory_file,
    encode_occurrence_line,
    encode_strand_record,
    is_memory_file,
    memory_record_from_decoded,
    occurrence_shard_name,
    strand_id_for,
)
from mem_core.sync.errors import (
    ClusterBOMError,
    ClusterDecodeError,
    ClusterError,
    ClusterFormatError,
    ClusterIdMismatchError,
    ClusterLayoutVersionError,
    ClusterOversizeError,
)

# Independent pins — deliberately re-declared here, never imported from
# the implementation, so a drift in a codec constant fails a test.
_LAYOUT_PIN = "2"
_LAYOUT_VERSION_PIN = 2
_FORMAT_PIN = "mem-core-cluster/1"
_MAX_TEXT_BYTES_PIN = 65_536
_VERDICTS_PIN = frozenset({"same", "related", "distinct"})
_LINK_TYPES_PIN = frozenset({"near", "caused", "supersedes"})
_HEADER_ORDER_PIN = (
    "layout",
    "key",
    "project",
    "topic",
    "category",
    "subcategory",
    "source_uri",
    "span",
    "observed_at",
    "event_from",
    "event_to",
    "expired_at",
    "importance",
)
_FORBIDDEN_IO_TOKENS = (
    "open(",
    "os.path",
    "os.sep",
    "os.linesep",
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
    "datetime",
)

_DOUBLE_QUOTED_SCALAR_LINE = re.compile(r'^[a-z_]+: "(?:[^"\\]|\\.)*"$')


def _sha256_hex(text: str) -> str:
    """The id rule, pinned independently of the implementation."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_text = st.text(alphabet=st.characters(exclude_categories=("Cs",)))
"""Text without lone surrogates — those are not UTF-8-encodable and sit
outside the codec's input contract (module docstring)."""


def _valid_record(content: str = "a note") -> dict:
    """A complete exchange memory record whose key satisfies the id rule."""
    return {
        "type": "memory",
        "key": _sha256_hex(content),
        "content": content,
        "provenance": {
            "source_uri": "notes.md",
            "span": None,
            "observed_at": "2026-12-18T00:00:00+00:00",
        },
        "event_from": None,
        "event_to": None,
        "expired_at": None,
        "topic": "claude",
        "importance": 1.0,
        "project": "memcore",
    }


@st.composite
def memory_records(draw: st.DrawFn) -> dict:
    """Exchange memory records with random content and provenance."""
    content = draw(_text)
    return {
        "type": "memory",
        "key": _sha256_hex(content),
        "content": content,
        "provenance": {
            "source_uri": draw(st.one_of(st.none(), _text)),
            "span": draw(st.one_of(st.none(), _text)),
            "observed_at": draw(st.one_of(st.none(), _text)),
        },
        "event_from": draw(st.one_of(st.none(), _text)),
        "event_to": draw(st.one_of(st.none(), _text)),
        "expired_at": draw(st.one_of(st.none(), _text)),
        "topic": draw(st.one_of(_text.filter(bool), st.just("claude"))),
        "importance": draw(st.floats(allow_nan=False, allow_infinity=False)),
        "project": draw(st.one_of(_text.filter(bool), st.just("memcore"))),
    }


def _expect(value: str | None) -> str | None:
    """What the header round-trip must preserve: ``None`` and ``""`` both
    mean "no value" — omitted from the header, ``None`` back."""
    return None if value is None or value == "" else value


def _valid_file_bytes() -> bytes:
    """Bytes of a valid, decoded-ready memory file."""
    return encode_memory_file(_valid_record())


class TestIndependentPins:
    """The pins describe the format; the implementation must match them."""

    def test_pins_are_the_documented_format(self) -> None:
        assert _LAYOUT_PIN == str(LAYOUT_VERSION)
        assert _LAYOUT_VERSION_PIN == LAYOUT_VERSION
        assert _FORMAT_PIN == FORMAT_MARKER
        assert _MAX_TEXT_BYTES_PIN == MAX_TEXT_BYTES
        assert _VERDICTS_PIN == frozenset({"same", "related", "distinct"})
        assert _LINK_TYPES_PIN == frozenset({"near", "caused", "supersedes"})


class TestGoldenExamples:
    """Fixed records give exactly the documented bytes — cross-run and
    cross-version determinism, pinned as literal bytes."""

    def test_golden_memory_file_bytes(self) -> None:
        content = "decided to keep sqlite vec as the primary store"
        record = {
            "type": "memory",
            "key": _sha256_hex(content),
            "content": content,
            "provenance": {
                "source_uri": "notes.md",
                "span": None,
                "observed_at": "2026-12-18T00:00:00+00:00",
            },
            "event_from": None,
            "event_to": None,
            "expired_at": None,
            "topic": "claude",
            "importance": 1.0,
            "project": "memcore",
        }
        expected = (
            "---\n"
            f'layout: "{_LAYOUT_PIN}"\n'
            f'key: "{record["key"]}"\n'
            'project: "memcore"\n'
            'topic: "claude"\n'
            'source_uri: "notes.md"\n'
            'observed_at: "2026-12-18T00:00:00+00:00"\n'
            'importance: "1.0"\n'
            "---\n"
            "\n"
            f"{content}\n"
        )
        data = encode_memory_file(record)
        assert data == expected.encode("utf-8")
        decoded = decode_memory_file(data)
        assert decoded.text == content
        assert decoded.memory_id == record["key"]
        assert decoded.project == "memcore"
        assert decoded.topic == "claude"
        assert decoded.importance == 1.0

    def test_empty_text_golden(self) -> None:
        record = _valid_record("")
        data = encode_memory_file(record)
        expected = (
            "---\n"
            f'layout: "{_LAYOUT_PIN}"\n'
            f'key: "{record["key"]}"\n'
            'project: "memcore"\n'
            'topic: "claude"\n'
            'source_uri: "notes.md"\n'
            'observed_at: "2026-12-18T00:00:00+00:00"\n'
            'importance: "1.0"\n'
            "---\n"
            "\n"
            "\n"
        )
        assert data == expected.encode("utf-8")
        assert data.endswith(b"---\n\n\n")


class TestMemoryRoundTrip:
    """encode -> decode preserves everything, byte-deterministic."""

    @given(record=memory_records())
    @settings(max_examples=100)
    def test_round_trip(self, record: dict) -> None:
        data = encode_memory_file(record)
        decoded = decode_memory_file(data)
        assert decoded.text == record["content"]
        assert decoded.memory_id == record["key"]
        assert decoded.project == record["project"]
        assert decoded.topic == record["topic"]
        assert decoded.importance == record["importance"]
        prov = record["provenance"]
        assert decoded.source_uri == _expect(prov["source_uri"])
        assert decoded.span == _expect(prov["span"])
        assert decoded.observed_at == _expect(prov["observed_at"])
        assert decoded.event_from == _expect(record["event_from"])
        assert decoded.event_to == _expect(record["event_to"])
        assert decoded.expired_at == _expect(record["expired_at"])
        assert decoded.category is None
        assert decoded.subcategory is None

    @given(
        record=memory_records(),
        category=st.one_of(st.none(), _text),
        subcategory=st.one_of(st.none(), _text),
    )
    @settings(max_examples=100)
    def test_round_trip_with_category(
        self, record: dict, category: str | None, subcategory: str | None
    ) -> None:
        data = encode_memory_file(record, category=category, subcategory=subcategory)
        decoded = decode_memory_file(data)
        assert decoded.text == record["content"]
        assert decoded.category == _expect(category)
        assert decoded.subcategory == _expect(subcategory)

    @given(record=memory_records())
    @settings(max_examples=100)
    def test_byte_determinism_and_lf_only(self, record: dict) -> None:
        first = encode_memory_file(record)
        second = encode_memory_file(record)
        assert first == second
        # Structural lines are LF only — never the platform separator. The
        # verbatim body may contain \r (the text is preserved exactly).
        text = first.decode("utf-8")
        header_part = text[: text.index("\n---\n")]
        assert "\r" not in header_part
        assert first.startswith(b"---\n")
        assert first.endswith(b"\n")
        assert not first.startswith(b"\xef\xbb\xbf")  # no BOM

    @given(record=memory_records())
    @settings(max_examples=100)
    def test_header_field_order_is_fixed(self, record: dict) -> None:
        data = encode_memory_file(record)
        text = data.decode("utf-8")
        rest = text[len("---\n") :]
        block = rest[: rest.find("\n---\n")]
        keys = tuple(line.split(":", 1)[0] for line in block.split("\n"))
        assert keys[0] == "layout"
        assert keys[-1] == "importance"
        assert keys == tuple(k for k in _HEADER_ORDER_PIN if k in keys)

    def test_text_with_trailing_newline(self) -> None:
        content = "a note\n"
        data = encode_memory_file(_valid_record(content))
        assert data.endswith(b"a note\n\n")  # text newline + file newline
        assert decode_memory_file(data).text == content

    def test_text_with_trailing_spaces_and_tabs(self) -> None:
        content = "a note   \t\n  "
        data = encode_memory_file(_valid_record(content))
        assert decode_memory_file(data).text == content

    def test_unknown_record_keys_are_ignored(self) -> None:
        record = _valid_record()
        record["foo"] = "bar"
        data = encode_memory_file(record)
        assert b"foo" not in data
        assert decode_memory_file(data).text == record["content"]

    def test_missing_provenance_key_is_accepted(self) -> None:
        record = _valid_record()
        del record["provenance"]
        data = encode_memory_file(record)
        assert b"source_uri" not in data
        decoded = decode_memory_file(data)
        assert decoded.source_uri is None

    def test_encode_is_all_or_nothing(self) -> None:
        """Rejected input raises a typed error and never yields bytes —
        no partial value exists, so no partial write is possible by
        construction (the writers of 3.7 only ever see complete bytes)."""
        bad = _valid_record()
        bad["key"] = "0" * 64  # wrong id
        with pytest.raises(ClusterError):
            encode_memory_file(bad)
        # The module keeps no state: a valid encode still works after.
        assert isinstance(encode_memory_file(_valid_record()), bytes)


class TestHeaderStyle:
    """Every header value is a forced double-quoted string, and hostile
    characters round-trip through the escaping."""

    def test_every_value_matches_quoted_grammar(self) -> None:
        data = encode_memory_file(_valid_record())
        text = data.decode("utf-8")
        rest = text[len("---\n") :]
        block = rest[: rest.find("\n---\n")]
        lines = block.split("\n")
        assert lines
        for line in lines:
            assert _DOUBLE_QUOTED_SCALAR_LINE.match(line), line

    def test_hostile_value_round_trip(self) -> None:
        hostile = 'wei"rd\\path\n\t\x00\x85\u2028\u2029\u001f'
        record = _valid_record()
        record["topic"] = hostile
        data = encode_memory_file(record)
        assert b"\r" not in data
        # The NEL must be escaped, never literal — PyYAML folds a literal
        # NEL to a space on re-read (verified empirically for 6.0.3).
        assert "\\u0085" in data.decode("utf-8")
        decoded = decode_memory_file(data)
        assert decoded.topic == hostile

    @given(value=st.one_of(_text, st.text(min_size=0, max_size=8)))
    @settings(max_examples=100)
    def test_any_text_value_round_trips(self, value: str) -> None:
        record = _valid_record()
        record["topic"] = value or "fallback"
        decoded = decode_memory_file(encode_memory_file(record))
        assert decoded.topic == (value or "fallback")

    def test_unquoted_value_rejected(self) -> None:
        data = _valid_file_bytes().replace(b'importance: "1.0"', b"importance: 1.0")
        with pytest.raises(ClusterFormatError):
            decode_memory_file(data)

    def test_non_string_scalar_rejected(self) -> None:
        data = _valid_file_bytes().replace(b'key: "', b"key: ", 1)
        # key value is now an unquoted hex string — still rejected.
        with pytest.raises(ClusterFormatError):
            decode_memory_file(data)

    def test_sequence_value_rejected(self) -> None:
        data = _valid_file_bytes().replace(
            b'topic: "claude"', b"topic: [claude, other]"
        )
        with pytest.raises(ClusterFormatError):
            decode_memory_file(data)

    def test_mapping_value_rejected(self) -> None:
        data = _valid_file_bytes().replace(b'topic: "claude"', b"topic: {a: b}")
        with pytest.raises(ClusterFormatError):
            decode_memory_file(data)


class TestTypedFailures:
    """Every rejected kind raises its typed error — never a bare
    UnicodeDecodeError, never a silent acceptance."""

    def test_wrong_id_is_reported_never_imported(self) -> None:
        data = _valid_file_bytes()
        hand_edited = data.replace(b"a note", b"a NOTE", 1)
        assert hand_edited != data
        with pytest.raises(ClusterIdMismatchError):
            decode_memory_file(hand_edited)

    def test_wrong_key_on_encode_is_refused(self) -> None:
        record = _valid_record()
        record["key"] = "0" * 64
        with pytest.raises(ClusterIdMismatchError):
            encode_memory_file(record)

    def test_oversize_text_rejected_on_write(self) -> None:
        record = _valid_record("x" * (_MAX_TEXT_BYTES_PIN + 1))
        with pytest.raises(ClusterOversizeError):
            encode_memory_file(record)

    def test_oversize_cap_counts_bytes_not_characters(self) -> None:
        # Two-byte characters: under the cap by count, over it by bytes.
        record = _valid_record("\u00e9" * (_MAX_TEXT_BYTES_PIN // 2 + 1))
        with pytest.raises(ClusterOversizeError):
            encode_memory_file(record)

    def test_oversize_boundary_is_exact(self) -> None:
        record = _valid_record("x" * _MAX_TEXT_BYTES_PIN)
        data = encode_memory_file(record)
        assert decode_memory_file(data).text == "x" * _MAX_TEXT_BYTES_PIN

    def test_oversize_text_rejected_on_read(self) -> None:
        header = (
            f'---\nlayout: "{_LAYOUT_PIN}"\nkey: "abc"\n'
            'project: "p"\ntopic: "t"\nimportance: "1.0"\n---\n\n'
        )
        data = header.encode("utf-8") + b"x" * (_MAX_TEXT_BYTES_PIN + 1) + b"\n"
        with pytest.raises(ClusterOversizeError):
            decode_memory_file(data)

    def test_non_utf8_typed_not_bare(self) -> None:
        data = _valid_file_bytes()[:16] + b"\xff\xfe\xfa"
        with pytest.raises(ClusterDecodeError) as excinfo:
            decode_memory_file(data)
        assert not isinstance(excinfo.value, UnicodeDecodeError)

    def test_bom_rejected(self) -> None:
        data = b"\xef\xbb\xbf" + _valid_file_bytes()
        with pytest.raises(ClusterBOMError):
            decode_memory_file(data)

    def test_bom_recognised_as_not_a_memory_file(self) -> None:
        assert is_memory_file(b"\xef\xbb\xbf" + _valid_file_bytes()) is False

    def test_layout_1_header_rejected(self) -> None:
        # Layout 1 is the pre-v2 flat tree; this build writes layout 2.
        data = _valid_file_bytes().replace(b'layout: "2"', b'layout: "1"')
        with pytest.raises(ClusterLayoutVersionError):
            decode_memory_file(data)

    def test_unknown_layout_version(self) -> None:
        data = _valid_file_bytes().replace(b'layout: "2"', b'layout: "3"')
        with pytest.raises(ClusterLayoutVersionError):
            decode_memory_file(data)

    def test_missing_layout_version(self) -> None:
        data = _valid_file_bytes().replace(b'layout: "2"\n', b"")
        with pytest.raises(ClusterLayoutVersionError):
            decode_memory_file(data)

    def test_embedding_in_record_rejected(self) -> None:
        record = _valid_record()
        record["embedding"] = [0.1, 0.2, 0.3]
        with pytest.raises(ClusterFormatError):
            encode_memory_file(record)

    def test_null_embedding_field_is_absent(self) -> None:
        # The exchange builders pop the key entirely when no vectors are
        # asked for; a record whose embedding is None carries no vectors.
        record = _valid_record()
        record["embedding"] = None
        data = encode_memory_file(record)
        assert b"embedding" not in data

    def test_embedding_in_header_rejected(self) -> None:
        data = _valid_file_bytes().replace(
            b'topic: "claude"', b'topic: "claude"\nembedding: "[0.1]"'
        )
        with pytest.raises(ClusterFormatError):
            decode_memory_file(data)

    def test_unknown_header_field_rejected(self) -> None:
        data = _valid_file_bytes().replace(
            b'topic: "claude"', b'topic: "claude"\nbogus: "x"'
        )
        with pytest.raises(ClusterFormatError):
            decode_memory_file(data)

    def test_missing_required_header_field_rejected(self) -> None:
        data = _valid_file_bytes().replace(b'topic: "claude"\n', b"")
        with pytest.raises(ClusterFormatError):
            decode_memory_file(data)

    def test_non_numeric_importance_rejected(self) -> None:
        data = _valid_file_bytes().replace(b'importance: "1.0"', b'importance: "x"')
        with pytest.raises(ClusterFormatError):
            decode_memory_file(data)

    def test_crlf_rejected(self) -> None:
        data = _valid_file_bytes().replace(b"\n", b"\r\n")
        with pytest.raises(ClusterFormatError):
            decode_memory_file(data)

    def test_no_fences_rejected(self) -> None:
        with pytest.raises(ClusterFormatError):
            decode_memory_file(b"# just a readme\n")

    def test_no_blank_line_after_header_rejected(self) -> None:
        data = _valid_file_bytes().replace(b"\n---\n\n", b"\n---\n")
        with pytest.raises(ClusterFormatError):
            decode_memory_file(data)

    def test_every_error_is_a_cluster_error_with_no_content(self) -> None:
        # Error strings carry ids/names/numbers, never memory text.
        content = "secret note body"
        record = _valid_record(content)
        bad = dict(record)
        bad["key"] = "0" * 64
        with pytest.raises(ClusterIdMismatchError) as excinfo:
            encode_memory_file(bad)
        assert content not in str(excinfo.value)


class TestRecognition:
    """Recognition is by header, never by file name; malformed input is
    never mistaken for a memory."""

    @given(record=memory_records())
    @settings(max_examples=100)
    def test_encoded_files_are_recognised(self, record: dict) -> None:
        assert is_memory_file(encode_memory_file(record)) is True

    @pytest.mark.parametrize(
        "data",
        [
            b"",
            b"# README\n\njust notes\n",
            b'---\nREADME: "x"\n---\n\nnotes\n',
            b'---\nlayout: "1"\n---\n\nno key field\n',
            b'---\nkey: "abc"\nproject: "p"\n---\n\nno layout\n',
            b'---\nlayout: 1\nkey: "abc"\n---\n\nunquoted layout\n',
            b'---\nlayout: "9"\nkey: "abc"\n---\n\nforeign layout\n',
            b'---\nlayout: "1"\nkey: "x"\n',  # unclosed fence
            b"\xef\xbb\xbf" + _valid_file_bytes(),  # BOM
            b"\xff\xfe" + _valid_file_bytes()[2:],  # non-UTF-8
        ],
    )
    def test_non_memory_files_not_recognised(self, data: bytes) -> None:
        assert is_memory_file(data) is False


class TestManifest:
    """cluster.json: format marker and layout version only."""

    def test_round_trip(self) -> None:
        data = encode_manifest()
        assert decode_manifest(data) == {
            "format": _FORMAT_PIN,
            "layout_version": _LAYOUT_VERSION_PIN,
        }

    def test_deterministic(self) -> None:
        assert encode_manifest() == encode_manifest()

    def test_embedding_model_never_accepted(self) -> None:
        payload = {"format": _FORMAT_PIN, "layout_version": _LAYOUT_VERSION_PIN}
        payload["embedding"] = {"model_id": "m"}
        with pytest.raises(ClusterFormatError):
            decode_manifest(json.dumps(payload).encode("utf-8"))

    def test_layout_1_rejected(self) -> None:
        # Layout 1 is the pre-v2 flat tree; this build writes layout 2.
        payload = {"format": _FORMAT_PIN, "layout_version": 1}
        with pytest.raises(ClusterLayoutVersionError):
            decode_manifest(json.dumps(payload).encode("utf-8"))

    def test_unknown_layout_version(self) -> None:
        payload = {"format": _FORMAT_PIN, "layout_version": _LAYOUT_VERSION_PIN + 1}
        with pytest.raises(ClusterLayoutVersionError):
            decode_manifest(json.dumps(payload).encode("utf-8"))

    def test_foreign_format_rejected(self) -> None:
        payload = {
            "format": "mem-core-export/1",
            "layout_version": _LAYOUT_VERSION_PIN,
        }
        with pytest.raises(ClusterFormatError):
            decode_manifest(json.dumps(payload).encode("utf-8"))

    def test_missing_field_rejected(self) -> None:
        with pytest.raises(ClusterFormatError):
            decode_manifest(json.dumps({"format": _FORMAT_PIN}).encode("utf-8"))

    def test_non_object_rejected(self) -> None:
        with pytest.raises(ClusterFormatError):
            decode_manifest(b"[]")

    def test_bom_rejected(self) -> None:
        with pytest.raises(ClusterBOMError):
            decode_manifest(b"\xef\xbb\xbf" + encode_manifest())

    def test_non_utf8_rejected(self) -> None:
        with pytest.raises(ClusterDecodeError):
            decode_manifest(b"\xff\xfe\xfa")


class TestOccurrenceLines:
    """occurrences/<observer>/<memory_id[:2]>.jsonl — one JSON object per
    line, the exchange OccurrenceData shape."""

    def test_round_trip(self) -> None:
        line = encode_occurrence_line(
            "3f9a1c2b", "memcore", "notes.md", "2026-12-18T00:00:00+00:00"
        )
        assert not line.endswith("\n")  # the shard joins lines itself
        occ = decode_occurrence_line(line)
        assert occ == OccurrenceData(
            memory_id="3f9a1c2b",
            project="memcore",
            source_uri="notes.md",
            observed_at="2026-12-18T00:00:00+00:00",
        )

    def test_null_fields_round_trip(self) -> None:
        line = encode_occurrence_line("3f9a1c2b", "memcore", None, None)
        occ = decode_occurrence_line(line)
        assert occ.source_uri is None
        assert occ.observed_at is None

    @given(
        memory_id=st.text(
            alphabet=st.characters(min_codepoint=0x21, exclude_categories=("Cs",)),
            min_size=2,
            max_size=64,
        ),
        project=st.text(min_size=1).filter(bool),
        source_uri=st.one_of(st.none(), _text),
        observed_at=st.one_of(st.none(), _text),
    )
    @settings(max_examples=100)
    def test_round_trip_property(
        self,
        memory_id: str,
        project: str,
        source_uri: str | None,
        observed_at: str | None,
    ) -> None:
        line = encode_occurrence_line(memory_id, project, source_uri, observed_at)
        occ = decode_occurrence_line(line)
        assert occ == OccurrenceData(
            memory_id=memory_id,
            project=project,
            source_uri=source_uri,
            observed_at=observed_at,
        )

    def test_shard_name_is_id_prefix(self) -> None:
        assert occurrence_shard_name("3f9a1c2b") == "3f.jsonl"
        assert occurrence_shard_name("ff") == "ff.jsonl"

    def test_empty_memory_id_rejected(self) -> None:
        with pytest.raises(ClusterFormatError):
            occurrence_shard_name("")
        with pytest.raises(ClusterFormatError):
            encode_occurrence_line("", "memcore", None, None)

    def test_unknown_field_rejected(self) -> None:
        line = json.dumps(
            {
                "memory_id": "3f9a",
                "project": "memcore",
                "source_uri": None,
                "observed_at": None,
                "embedding": [0.1],
            }
        )
        with pytest.raises(ClusterFormatError):
            decode_occurrence_line(line)

    def test_missing_field_rejected(self) -> None:
        line = json.dumps({"memory_id": "3f9a", "project": "memcore"})
        with pytest.raises(ClusterFormatError):
            decode_occurrence_line(line)

    def test_bad_json_rejected(self) -> None:
        with pytest.raises(ClusterFormatError):
            decode_occurrence_line("{not json")

    def test_non_object_rejected(self) -> None:
        with pytest.raises(ClusterFormatError):
            decode_occurrence_line("[]")


class TestJudgmentRecords:
    """judgments/<memory_id>.json — minimal, round-trippable, fixed
    verdict schema."""

    def test_round_trip(self) -> None:
        data = encode_judgment("3f9a1c2b", "ab12", "same", 0.75)
        assert decode_judgment(data) == {
            "memory_id": "3f9a1c2b",
            "candidate_id": "ab12",
            "verdict": "same",
            "confidence": 0.75,
        }

    def test_all_verdicts_accepted(self) -> None:
        for verdict in sorted(_VERDICTS_PIN):
            data = encode_judgment("3f9a1c2b", "ab12", verdict, 0.5)
            assert decode_judgment(data)["verdict"] == verdict

    def test_bad_verdict_rejected_on_both_sides(self) -> None:
        with pytest.raises(ClusterFormatError):
            encode_judgment("3f9a1c2b", "ab12", "maybe", 0.5)
        payload = {
            "memory_id": "3f9a1c2b",
            "candidate_id": "ab12",
            "verdict": "maybe",
            "confidence": 0.5,
        }
        with pytest.raises(ClusterFormatError):
            decode_judgment(json.dumps(payload).encode("utf-8"))

    def test_content_field_rejected(self) -> None:
        payload = {
            "memory_id": "3f9a1c2b",
            "candidate_id": "ab12",
            "verdict": "same",
            "confidence": 0.5,
            "content": "leaked text",
        }
        with pytest.raises(ClusterFormatError):
            decode_judgment(json.dumps(payload).encode("utf-8"))

    def test_non_finite_confidence_rejected(self) -> None:
        with pytest.raises(ClusterFormatError):
            encode_judgment("3f9a1c2b", "ab12", "same", float("nan"))
        payload = {
            "memory_id": "3f9a1c2b",
            "candidate_id": "ab12",
            "verdict": "same",
            "confidence": float("inf"),
        }
        with pytest.raises(ClusterFormatError):
            decode_judgment(json.dumps(payload, allow_nan=True).encode("utf-8"))

    def test_integer_confidence_decodes_to_float(self) -> None:
        payload = {
            "memory_id": "3f9a1c2b",
            "candidate_id": "ab12",
            "verdict": "related",
            "confidence": 1,
        }
        decoded = decode_judgment(json.dumps(payload).encode("utf-8"))
        assert decoded["confidence"] == 1.0
        assert isinstance(decoded["confidence"], float)

    def test_empty_ids_rejected(self) -> None:
        with pytest.raises(ClusterFormatError):
            encode_judgment("", "ab12", "same", 0.5)
        with pytest.raises(ClusterFormatError):
            encode_judgment("3f9a", "", "same", 0.5)


class TestStrandRecords:
    """strands/<strand_id>.json — the strand row plus the cluster
    format marker, minimal, byte-deterministic and round-trippable."""

    def test_round_trip(self) -> None:
        data = encode_strand_record("ab12cd34", "3f9a1c2b", "ab12cd34", "near", 0.75)
        assert decode_strand_record(data) == {
            "strand_id": "ab12cd34",
            "source_id": "3f9a1c2b",
            "target_id": "ab12cd34",
            "link_type": "near",
            "weight": 0.75,
        }

    def test_format_marker_is_the_cluster_marker(self) -> None:
        data = encode_strand_record("ab12", "3f9a", "ab12", "caused", 1.0)
        assert json.loads(data)["format"] == _FORMAT_PIN
        # The marker is a gate, not part of the returned row.
        assert "format" not in decode_strand_record(data)

    def test_bytes_are_pinned(self) -> None:
        data = encode_strand_record(
            "ab12cd34", "3f9a1c2b", "ab12cd34", "supersedes", 1.0
        )
        expected = (
            '{"format":"mem-core-cluster/1","strand_id":"ab12cd34",'
            '"source_id":"3f9a1c2b","target_id":"ab12cd34",'
            '"link_type":"supersedes","weight":1.0}\n'
        )
        assert data == expected.encode("utf-8")

    def test_byte_determinism(self) -> None:
        args = ("ab12cd34", "3f9a1c2b", "ab12cd34", "near", 0.75)
        assert encode_strand_record(*args) == encode_strand_record(*args)

    def test_strand_id_for_is_the_exchange_derivation(self) -> None:
        """``strand_id_for`` is the one rule both sides apply — the
        exchange ``StrandData`` derivation, spelled out here — so the
        file the push names and the id the pull checks can never drift."""
        source, target = "3f9a" * 16, "ab12" * 16
        expected = hashlib.sha256(f"{source}:{target}:near".encode()).hexdigest()
        assert strand_id_for(source, target, "near") == expected
        assert (
            strand_id_for(source, target, "near")
            == StrandData(from_=source, to=target, strand_type="near").strand_id
        )
        # Endpoint order and link type are both part of the id.
        assert strand_id_for(target, source, "near") != expected
        assert strand_id_for(source, target, "caused") != expected

    @given(
        strand_id=_text.filter(bool),
        source_id=_text.filter(bool),
        target_id=_text.filter(bool),
        link_type=st.sampled_from(sorted(_LINK_TYPES_PIN)),
        weight=st.floats(allow_nan=False, allow_infinity=False),
    )
    @settings(max_examples=100)
    def test_round_trip_property_and_determinism(
        self,
        strand_id: str,
        source_id: str,
        target_id: str,
        link_type: str,
        weight: float,
    ) -> None:
        data = encode_strand_record(strand_id, source_id, target_id, link_type, weight)
        assert decode_strand_record(data) == {
            "strand_id": strand_id,
            "source_id": source_id,
            "target_id": target_id,
            "link_type": link_type,
            "weight": float(weight),
        }
        again = encode_strand_record(strand_id, source_id, target_id, link_type, weight)
        assert again == data
        assert data.endswith(b"\n")
        assert not data.startswith(b"\xef\xbb\xbf")  # no BOM

    def test_all_link_types_accepted(self) -> None:
        for link_type in sorted(_LINK_TYPES_PIN):
            data = encode_strand_record("ab12", "3f9a", "ab12", link_type, 1.0)
            assert decode_strand_record(data)["link_type"] == link_type

    def test_bad_link_type_rejected_on_both_sides(self) -> None:
        with pytest.raises(ClusterFormatError):
            encode_strand_record("ab12", "3f9a", "ab12", "linked", 1.0)
        payload = {
            "format": _FORMAT_PIN,
            "strand_id": "ab12",
            "source_id": "3f9a",
            "target_id": "ab12",
            "link_type": "linked",
            "weight": 1.0,
        }
        with pytest.raises(ClusterFormatError):
            decode_strand_record(json.dumps(payload).encode("utf-8"))

    def test_content_field_rejected(self) -> None:
        payload = {
            "format": _FORMAT_PIN,
            "strand_id": "ab12",
            "source_id": "3f9a",
            "target_id": "ab12",
            "link_type": "near",
            "weight": 1.0,
            "content": "leaked text",
        }
        with pytest.raises(ClusterFormatError):
            decode_strand_record(json.dumps(payload).encode("utf-8"))

    def test_missing_field_rejected(self) -> None:
        payload = {"format": _FORMAT_PIN, "strand_id": "ab12"}
        with pytest.raises(ClusterFormatError):
            decode_strand_record(json.dumps(payload).encode("utf-8"))

    def test_foreign_format_rejected(self) -> None:
        payload = {
            "format": "mem-core-cluster/2",
            "strand_id": "ab12",
            "source_id": "3f9a",
            "target_id": "ab12",
            "link_type": "near",
            "weight": 1.0,
        }
        with pytest.raises(ClusterFormatError):
            decode_strand_record(json.dumps(payload).encode("utf-8"))

    def test_empty_ids_rejected(self) -> None:
        with pytest.raises(ClusterFormatError):
            encode_strand_record("", "3f9a", "ab12", "near", 1.0)
        with pytest.raises(ClusterFormatError):
            encode_strand_record("ab12", "", "ab12", "near", 1.0)
        with pytest.raises(ClusterFormatError):
            encode_strand_record("ab12", "3f9a", "", "near", 1.0)

    def test_non_finite_weight_rejected(self) -> None:
        with pytest.raises(ClusterFormatError):
            encode_strand_record("ab12", "3f9a", "ab12", "near", float("nan"))
        payload = {
            "format": _FORMAT_PIN,
            "strand_id": "ab12",
            "source_id": "3f9a",
            "target_id": "ab12",
            "link_type": "near",
            "weight": float("inf"),
        }
        with pytest.raises(ClusterFormatError):
            decode_strand_record(json.dumps(payload, allow_nan=True).encode("utf-8"))

    def test_integer_weight_decodes_to_float(self) -> None:
        payload = {
            "format": _FORMAT_PIN,
            "strand_id": "ab12",
            "source_id": "3f9a",
            "target_id": "ab12",
            "link_type": "caused",
            "weight": 2,
        }
        decoded = decode_strand_record(json.dumps(payload).encode("utf-8"))
        assert decoded["weight"] == 2.0
        assert isinstance(decoded["weight"], float)

    def test_bom_rejected(self) -> None:
        data = encode_strand_record("ab12", "3f9a", "ab12", "near", 1.0)
        with pytest.raises(ClusterBOMError):
            decode_strand_record(b"\xef\xbb\xbf" + data)

    def test_non_utf8_rejected(self) -> None:
        with pytest.raises(ClusterDecodeError):
            decode_strand_record(b"\xff\xfe\xfa")


class TestRecordConversion:
    """The decoded file converts back to the exchange record shape —
    category/subcategory pass through verbatim, no embedding."""

    def test_decoded_to_exchange_record(self) -> None:
        record = _valid_record("a note")
        decoded = decode_memory_file(
            encode_memory_file(record, category="work", subcategory="coding")
        )
        rebuilt = memory_record_from_decoded(decoded)
        assert rebuilt["type"] == "memory"
        assert rebuilt["key"] == record["key"]
        assert rebuilt["content"] == record["content"]
        assert rebuilt["provenance"] == record["provenance"]
        assert rebuilt["topic"] == record["topic"]
        assert rebuilt["importance"] == record["importance"]
        assert rebuilt["project"] == record["project"]
        assert rebuilt["event_from"] == record["event_from"]
        assert rebuilt["event_to"] == record["event_to"]
        assert rebuilt["expired_at"] == record["expired_at"]
        # The cluster fields pass through verbatim (layout v2).
        assert rebuilt["category"] == "work"
        assert rebuilt["subcategory"] == "coding"
        # The cluster stores no vectors.
        assert "embedding" not in rebuilt
        # The rebuilt record satisfies the exchange id rule.
        assert rebuilt["key"] == _sha256_hex(rebuilt["content"])

    def test_category_and_subcategory_pass_through_verbatim(self) -> None:
        """The codec never normalises: spacing, case and punctuation
        survive the file and the conversion exactly as written."""
        record = _valid_record("a note")
        decoded = decode_memory_file(
            encode_memory_file(record, category="  Work Stuff  ", subcategory="C++")
        )
        rebuilt = memory_record_from_decoded(decoded)
        assert rebuilt["category"] == "  Work Stuff  "
        assert rebuilt["subcategory"] == "C++"

    def test_unset_category_stays_none(self) -> None:
        record = _valid_record("a note")
        rebuilt = memory_record_from_decoded(
            decode_memory_file(encode_memory_file(record))
        )
        assert rebuilt["category"] is None
        assert rebuilt["subcategory"] is None

    def test_empty_category_is_omitted_never_substituted(self) -> None:
        """An empty string is "no value": omitted from the header, ``None``
        back, so it can never reach the layout as a stand-in level
        (segment-1 review note).  The codec keeps every other value
        verbatim; normalisation belongs to the later segments."""
        record = _valid_record("a note")
        data = encode_memory_file(record, category="", subcategory="")
        assert b"category" not in data
        assert b"subcategory" not in data
        decoded = decode_memory_file(data)
        assert decoded.category is None
        assert decoded.subcategory is None
        rebuilt = memory_record_from_decoded(decoded)
        assert rebuilt["category"] is None
        assert rebuilt["subcategory"] is None


class TestNoIoAndNoModel:
    """The codec is pure: no filesystem, no network, no model, no clock,
    no platform path handling."""

    def test_codec_source_has_no_io_or_model_tokens(self) -> None:
        source = Path(codec.__file__).read_text(encoding="utf-8")
        for token in _FORBIDDEN_IO_TOKENS:
            assert token not in source, f"codec.py contains {token!r}"
