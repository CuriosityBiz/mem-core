"""Cluster codec — pure encode/decode for every cluster file shape.

One module, one concern: turning cluster records into bytes and bytes back
into validated records (plan §3.3-§3.4, ACTIVE.md).  Every function here
is pure — no filesystem access, no network, no model, no generated
timestamps: every time value comes from the record, never from the clock.
Encode returns complete bytes (or a string) or raises; a rejected record
never yields a partial value, so "a rejected file never causes a partial
write" holds by construction — the file writers of segment 3.7 only ever
see finished bytes.

Memory files
------------
A memory file is a short header between ``---`` fences, a blank line, the
verbatim text, and exactly one final newline.  Lines are always LF — files
are UTF-8, never carry a BOM, and never use the platform line separator —
so the same record always gives the same bytes on every platform and run.

Header field set (defined once here, per the plan's §3.3 tension between
"the header carries the same fields as the exchange record" and the
creator-supplied category): the exchange memory record fields, MINUS
``content`` (the text is the body) and MINUS ``embedding`` (the cluster
stores no vectors — a record or header carrying one is invalid), PLUS
``category`` and ``subcategory`` (creator-supplied, not part of the
exchange record — the format gate keeps them out of it).  A field with no
value — ``None`` or the empty string — is omitted; decoding returns
``None`` for omitted fields.  The fixed order is:

``layout``, ``key``, ``project``, ``topic``, ``category``,
``subcategory``, ``source_uri``, ``span``, ``observed_at``,
``event_from``, ``event_to``, ``expired_at``, ``importance``

Every header value is written as a double-quoted YAML string (the writer
forces quoting — ``yaml.dump`` does not) and the reader rejects any value
that is not one.  ``layout`` is the layout-version marker and ``key`` the
memory id; together they recognise a memory file — recognition is by
header, never by file name, so a README or any other ``.md`` without a
valid header is left alone.

Oversize cap
------------
:data:`MAX_TEXT_BYTES` is 64 KiB of UTF-8 text.  A memory is a short
verbatim note; 64 KiB is far larger than any note the system produces,
while keeping every cluster file bounded for git.  Text over the cap is
rejected on write and on read with :class:`~mem_core.sync.errors.ClusterOversizeError`.

Id rule
-------
``key`` must equal ``sha256(text)`` — the content-derived id every store
record carries.  A file whose text does not hash to its header id was
changed by hand; decoding raises
:class:`~mem_core.sync.errors.ClusterIdMismatchError` and the file is
reported, never imported.  Encoding checks the same rule, so a written
file always satisfies it.

Input contract: every string value must be UTF-8-encodable, which store
records always are; lone surrogates are outside the codec's contract.

Ancillary cluster files
----------------------
The manifest (``cluster.json``: format marker and layout version only —
never an embedding model), occurrence lines (one JSON object per line,
the exchange ``OccurrenceData`` shape, sharded by ``memory_id[:2]``),
judgment records (minimal and round-trippable; segment 3.19 consumes
them) and strand records (``strands/<strand_id>.json``: the strand row
— id, endpoints, link type and weight — plus the cluster format marker;
the strict field set makes content impossible) encode and round-trip
here.  The record shapes themselves are the exchange format's — this
module imports them from :mod:`mem_core.exchange` and never edits it.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import yaml

from mem_core.exchange import OccurrenceData, StrandData
from mem_core.sync.errors import (
    ClusterBOMError,
    ClusterDecodeError,
    ClusterFormatError,
    ClusterIdMismatchError,
    ClusterLayoutVersionError,
    ClusterOversizeError,
)

#: Format marker for cluster files (the manifest's ``format`` field).
FORMAT_MARKER = "mem-core-cluster/1"

#: Layout version this build writes — layout 2, the topic/category/
#: sub-category folder tree (plan v3 §2).  A manifest or header declaring
#: any other version — layout 1 included — is rejected with
#: :class:`~mem_core.sync.errors.ClusterLayoutVersionError`.
LAYOUT_VERSION = 2

#: Size cap for one memory's text, in UTF-8 bytes (see the module
#: docstring).  64 KiB — far larger than any short verbatim note, small
#: enough to keep every cluster file bounded for git.
MAX_TEXT_BYTES = 65_536

_UTF8_BOM = b"\xef\xbb\xbf"
_FENCE = "---"
_OPEN = "---\n"
_CLOSE = "---\n"
_BLANK = "\n"

_LAYOUT_FIELD = "layout"
_KEY_FIELD = "key"

_MEMORY_HEADER_FIELDS = (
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
"""Fixed header field order — byte determinism requires it."""

_REQUIRED_MEMORY_FIELDS = frozenset({"layout", "key", "project", "topic", "importance"})

_KNOWN_MEMORY_FIELDS = frozenset(_MEMORY_HEADER_FIELDS)

_OCCURRENCE_FIELDS = frozenset({"memory_id", "project", "source_uri", "observed_at"})

_JUDGMENT_FIELDS = frozenset({"memory_id", "candidate_id", "verdict", "confidence"})

_JUDGMENT_VERDICTS = frozenset({"same", "related", "distinct"})

_STRAND_RECORD_FIELDS = frozenset(
    {"format", "strand_id", "source_id", "target_id", "link_type", "weight"}
)

_STRAND_LINK_TYPES = frozenset({"near", "caused", "supersedes"})

_MANIFEST_FIELDS = frozenset({"format", "layout_version"})

_PROVENANCE_KEYS = ("source_uri", "span", "observed_at")

_TIME_KEYS = ("event_from", "event_to", "expired_at")


@dataclass(frozen=True, slots=True)
class DecodedMemory:
    """A validated memory file: header fields plus the verbatim text.

    ``category`` and ``subcategory`` are the creator-supplied cluster
    fields; :func:`memory_record_from_decoded` passes them through
    verbatim into the rebuilt exchange record for the import step.  An
    empty header value decodes to ``None`` (an omitted field is the only
    "no value" the layout sees), so downstream code receives ``None`` or
    the value exactly as written.

    Attributes:
        memory_id: The ``key`` — sha256 hex digest of ``text``.
        project: Project scope.
        topic: Topic id.
        category: Creator-supplied category (``None`` when omitted).
        subcategory: Creator-supplied sub-category (``None`` when omitted).
        source_uri: Provenance — source location (minimised to a basename
            by the push side; ``None`` when omitted).
        span: Provenance — position within source.
        observed_at: Provenance — when first observed.
        event_from: When this event occurred (ISO-8601).
        event_to: Optional end of event.
        expired_at: Optional expiration timestamp.
        importance: Numeric importance score.
        text: The verbatim text, exactly as stored.
    """

    memory_id: str
    project: str
    topic: str
    category: str | None
    subcategory: str | None
    source_uri: str | None
    span: str | None
    observed_at: str | None
    event_from: str | None
    event_to: str | None
    expired_at: str | None
    importance: float
    text: str


# ---------------------------------------------------------------------------
# Byte-level helpers
# ---------------------------------------------------------------------------


def _decode_bytes(data: bytes) -> str:
    """Decode cluster file bytes to text: no BOM, strict UTF-8.

    Raises :class:`~mem_core.sync.errors.ClusterBOMError` for a leading
    U+FEFF (the codec never emits one) and
    :class:`~mem_core.sync.errors.ClusterDecodeError` for non-UTF-8 bytes —
    a bare ``UnicodeDecodeError`` never leaks.
    """
    if data.startswith(_UTF8_BOM):
        raise ClusterBOMError(
            "cluster file starts with a UTF-8 BOM — the codec never emits one"
        )
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as err:
        raise ClusterDecodeError(f"cluster file is not valid UTF-8: {err}") from err


def _escape_value(value: str) -> str:
    """Escape ``value`` for emission inside a double-quoted YAML scalar.

    ``"``, ``\\``, newline, carriage return and tab take their named
    escapes; every other control character, DEL, NEL (U+0085 — PyYAML
    folds a literal NEL to a space), and the U+2028/U+2029 line
    separators take ``\\uXXXX`` escapes.  All other characters pass
    through verbatim, so the escaping style is fixed and deterministic.
    """
    out: list[str] = []
    for ch in value:
        code = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif code < 0x20 or 0x7F <= code <= 0x9F or code in (0x2028, 0x2029):
            # Controls (incl. DEL, the C1 block — NEL U+0085 is folded to
            # a space by PyYAML when literal — and the line separators)
            # take \uXXXX escapes; every other character passes through.
            out.append(f"\\u{code:04x}")
        else:
            out.append(ch)
    return "".join(out)


def _parse_header_block(block: str) -> dict[str, Any]:
    """Parse a front-matter header block, enforcing the quoting style.

    Every value must be a double-quoted YAML scalar (node-style
    inspection — ``yaml.safe_load`` alone cannot tell a quoted string
    from an unquoted one).  Keys must be strings; anything else — a
    sequence, a mapping, an alias, an unquoted scalar — raises
    :class:`~mem_core.sync.errors.ClusterFormatError`.  The raw mapping is
    returned unvalidated beyond the style rule; field-set checks belong
    to the caller.
    """
    try:
        node = yaml.compose(block, Loader=yaml.SafeLoader)
    except yaml.YAMLError as err:
        raise ClusterFormatError(f"header is not valid YAML: {err}") from err
    if not isinstance(node, yaml.MappingNode):
        raise ClusterFormatError("header is not a YAML mapping")
    raw: dict[str, Any] = {}
    for key_node, value_node in node.value:
        if not isinstance(key_node, yaml.ScalarNode):
            raise ClusterFormatError("header key is not a scalar")
        key = key_node.value
        if not isinstance(key, str):
            raise ClusterFormatError("header key is not a string")
        if not isinstance(value_node, yaml.ScalarNode) or value_node.style != '"':
            raise ClusterFormatError(
                f"header field {key!r} must be a double-quoted string"
            )
        raw[key] = value_node.value
    return raw


def _split_memory_file(text: str) -> tuple[str, str]:
    """Split memory-file text into (header block, verbatim body).

    The file is ``---`` fences around the header, a blank line, the text,
    and one final newline.  Decoding strips exactly one trailing newline
    from the body, so text ending in a newline round-trips as text plus
    two newlines in the file.  A body without a final newline is accepted
    as is — the id rule, not the newline, detects hand edits.
    """
    if not text.startswith(_OPEN):
        raise ClusterFormatError("file does not start with the '---' fence")
    rest = text[len(_OPEN) :]
    if rest.startswith(_OPEN):
        header_block = ""
        after = rest[len(_OPEN) :]
    else:
        idx = rest.find(_CLOSE)
        if idx == -1:
            raise ClusterFormatError("front-matter header has no closing '---' fence")
        header_block = rest[:idx]
        after = rest[idx + len(_CLOSE) :]
    if not after.startswith(_BLANK):
        raise ClusterFormatError("header must be followed by a blank line, then text")
    body = after[len(_BLANK) :]
    if body.endswith("\n"):
        body = body[:-1]
    return header_block, body


def _validate_optional_str(name: str, value: Any) -> str | None:
    """Return ``value`` if it is ``None`` or a string, else raise."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ClusterFormatError(f"{name} must be a string or null")
    return value


def _require_nonempty_str(name: str, value: Any) -> str:
    """Return ``value`` if it is a non-empty string, else raise."""
    if not isinstance(value, str):
        raise ClusterFormatError(f"{name} must be a non-empty string")
    if not value:
        raise ClusterFormatError(f"{name} must be a non-empty string")
    return value


def _decode_json_payload(
    data: bytes, *, known: frozenset[str], what: str
) -> dict[str, Any]:
    """Decode a structured cluster file: no BOM, UTF-8, exact JSON object.

    The field set must be exactly ``known`` — extra fields (an embedding
    model in a manifest, content in a strand record) are rejected, as are
    missing or mis-typed ones.
    """
    text = _decode_bytes(data)
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as err:
        raise ClusterFormatError(f"{what} is not valid JSON: {err}") from err
    if not isinstance(raw, dict):
        raise ClusterFormatError(f"{what} must be a JSON object")
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ClusterFormatError(f"{what} has unknown field(s): {unknown}")
    missing = sorted(known - set(raw))
    if missing:
        raise ClusterFormatError(f"{what} is missing field(s): {missing}")
    return raw


def _encode_json_payload(payload: dict[str, Any]) -> bytes:
    """Serialise a cluster JSON payload: fixed key order, LF, one newline."""
    line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return (line + "\n").encode("utf-8")


# ---------------------------------------------------------------------------
# Memory files
# ---------------------------------------------------------------------------


def encode_memory_file(
    record: Mapping[str, Any],
    *,
    category: str | None = None,
    subcategory: str | None = None,
) -> bytes:
    """Encode one exchange memory record into complete memory-file bytes.

    ``record`` is the exchange record shape built by
    :func:`mem_core.exchange.build_memory_record` (``type``, ``key``,
    ``content``, ``provenance``, ``event_from``, ``event_to``,
    ``expired_at``, ``topic``, ``importance``, ``project``); unknown keys
    are ignored.  ``category`` and ``subcategory`` are creator-supplied
    and deliberately NOT part of the exchange record — pass them here.

    The file is the header (fixed field order, every value a forced
    double-quoted string, unset fields omitted), a blank line, the
    verbatim ``content``, and one final newline — always LF, UTF-8, no
    BOM, byte-identical for the same record everywhere.

    Raises :class:`~mem_core.sync.errors.ClusterFormatError` for a record
    that does not match the shape (including one carrying an embedding —
    the cluster stores no vectors),
    :class:`~mem_core.sync.errors.ClusterOversizeError` for text over
    :data:`MAX_TEXT_BYTES`, and
    :class:`~mem_core.sync.errors.ClusterIdMismatchError` when ``key`` is
    not ``sha256(content)`` — a written file always satisfies the id
    rule.  Pure function: complete bytes or a raise, never a partial
    value.
    """
    if not isinstance(record, Mapping):
        raise ClusterFormatError("memory record must be a mapping")
    if record.get("embedding") is not None:
        raise ClusterFormatError(
            "a record that carries an embedding is invalid — the cluster "
            "stores no vectors"
        )
    key = _require_nonempty_str("record key", record.get("key"))
    content = record.get("content")
    if not isinstance(content, str):
        raise ClusterFormatError("record content must be a string")
    project = _require_nonempty_str("record project", record.get("project"))
    topic = _require_nonempty_str("record topic", record.get("topic"))
    importance = record.get("importance")
    if isinstance(importance, bool) or not isinstance(importance, (int, float)):
        raise ClusterFormatError("record importance must be a number")
    provenance = record.get("provenance")
    if provenance is None:
        provenance = {}
    if not isinstance(provenance, Mapping):
        raise ClusterFormatError("record provenance must be a mapping")
    prov: dict[str, str | None] = {}
    for name in _PROVENANCE_KEYS:
        prov[name] = _validate_optional_str(f"provenance {name}", provenance.get(name))
    record_times: dict[str, str | None] = {}
    for name in _TIME_KEYS:
        record_times[name] = _validate_optional_str(f"record {name}", record.get(name))
    for name, value in (("category", category), ("subcategory", subcategory)):
        _validate_optional_str(name, value)

    text_bytes = content.encode("utf-8")
    if len(text_bytes) > MAX_TEXT_BYTES:
        raise ClusterOversizeError(
            f"memory text is {len(text_bytes)} bytes, over the "
            f"{MAX_TEXT_BYTES}-byte cap"
        )
    if hashlib.sha256(text_bytes).hexdigest() != key:
        raise ClusterIdMismatchError(
            "record key is not sha256 of content — refusing to write a "
            "file the reader would reject"
        )

    fields: list[tuple[str, str]] = [
        (_LAYOUT_FIELD, str(LAYOUT_VERSION)),
        (_KEY_FIELD, key),
        ("project", project),
        ("topic", topic),
    ]
    optionals: tuple[tuple[str, str | None], ...] = (
        ("category", category),
        ("subcategory", subcategory),
        ("source_uri", prov["source_uri"]),
        ("span", prov["span"]),
        ("observed_at", prov["observed_at"]),
        ("event_from", record_times["event_from"]),
        ("event_to", record_times["event_to"]),
        ("expired_at", record_times["expired_at"]),
    )
    for name, value in optionals:
        if value:  # None and the empty string are both "no value": omitted.
            fields.append((name, value))
    fields.append(("importance", str(float(importance))))

    parts: list[str] = [_OPEN]
    for name, value in fields:
        parts.append(f'{name}: "{_escape_value(value)}"\n')
    parts.append(_CLOSE)
    parts.append(_BLANK)
    parts.append(content)
    parts.append("\n")
    return "".join(parts).encode("utf-8")


def decode_memory_file(data: bytes) -> DecodedMemory:
    """Decode memory-file bytes into a validated :class:`DecodedMemory`.

    Enforces, in order: no BOM and strict UTF-8, the ``---`` fence
    structure with the blank-line separator, the YAML header with every
    value a double-quoted string, the known-and-required field set (an
    ``embedding`` field is invalid), the layout version, the oversize
    cap, and finally the id rule — ``key`` must equal ``sha256(text)``,
    so a hand-edited file raises
    :class:`~mem_core.sync.errors.ClusterIdMismatchError` and is reported,
    never imported.  The text is returned exactly as stored, including
    trailing spaces, tabs and line breaks.  Pure function: a validated
    value or a raise, never a partial one.
    """
    text = _decode_bytes(data)
    header_block, body = _split_memory_file(text)
    header = _parse_header_block(header_block)

    layout = header.get(_LAYOUT_FIELD)
    if layout != str(LAYOUT_VERSION):
        raise ClusterLayoutVersionError(
            f"unknown cluster layout version {layout!r}; this build writes "
            f"{LAYOUT_VERSION}"
        )
    if "embedding" in header:
        raise ClusterFormatError(
            "a cluster header that carries an embedding is invalid — the "
            "cluster stores no vectors"
        )
    unknown = sorted(set(header) - _KNOWN_MEMORY_FIELDS)
    if unknown:
        raise ClusterFormatError(f"unknown header field(s): {unknown}")
    missing = sorted(_REQUIRED_MEMORY_FIELDS - set(header))
    if missing:
        raise ClusterFormatError(f"header is missing field(s): {missing}")

    if len(body.encode("utf-8")) > MAX_TEXT_BYTES:
        raise ClusterOversizeError(f"memory text is over the {MAX_TEXT_BYTES}-byte cap")
    memory_id = header[_KEY_FIELD]
    if hashlib.sha256(body.encode("utf-8")).hexdigest() != memory_id:
        raise ClusterIdMismatchError(
            "file text does not hash to the header id — hand-edited or "
            "corrupted; reported, never imported"
        )

    raw_importance = header["importance"]
    try:
        importance = float(raw_importance)
    except ValueError as err:
        raise ClusterFormatError(
            f"header importance {raw_importance!r} is not a number"
        ) from err
    if not math.isfinite(importance):
        raise ClusterFormatError(f"header importance {raw_importance!r} is not finite")

    def opt(name: str) -> str | None:
        value = header.get(name)
        return value if isinstance(value, str) and value else None

    return DecodedMemory(
        memory_id=memory_id,
        project=str(header["project"]),
        topic=str(header["topic"]),
        category=opt("category"),
        subcategory=opt("subcategory"),
        source_uri=opt("source_uri"),
        span=opt("span"),
        observed_at=opt("observed_at"),
        event_from=opt("event_from"),
        event_to=opt("event_to"),
        expired_at=opt("expired_at"),
        importance=importance,
        text=body,
    )


def is_memory_file(data: bytes) -> bool:
    """Return whether ``data`` is a memory file, recognised by its header.

    Recognition is by header, never by file name: the bytes must start
    with ``---`` fences around a header whose every value is a
    double-quoted string and which carries this build's ``layout``
    marker and a ``key`` field.  Any malformed input — no fences, an
    unquoted value, a BOM, non-UTF-8 bytes, an unknown layout version —
    returns ``False`` and leaves the file alone; a README or notes file
    in the same repo is never mistaken for a memory.  Whether the text
    hashes to the id is :func:`decode_memory_file`'s job, not this one's.
    """
    try:
        text = _decode_bytes(data)
        header_block, _body = _split_memory_file(text)
        header = _parse_header_block(header_block)
    except ClusterDecodeError:
        return False
    except ClusterFormatError:
        return False
    layout = header.get(_LAYOUT_FIELD)
    key = header.get(_KEY_FIELD)
    if not isinstance(layout, str) or not isinstance(key, str):
        return False
    return layout == str(LAYOUT_VERSION)


def memory_record_from_decoded(decoded: DecodedMemory) -> dict[str, Any]:
    """Rebuild the exchange memory record from a decoded file.

    This is the conversion step the plan names: the cluster header adds
    ``category``/``subcategory`` and drops ``content`` and ``embedding``
    relative to the exchange record, so the import step (segment 3.9)
    uses this to hand :func:`mem_core.exchange.import_` the record shape
    it already validates.  ``category`` and ``subcategory`` pass through
    verbatim — the codec layer never normalises them.  An omitted or
    empty header value has already decoded to ``None``, so an empty
    string can never reach the layout as a stand-in level; whatever
    normalisation the hierarchy needs belongs to the later segments.
    The result carries no embedding: the cluster stores no vectors and
    importing memories are embedded locally.
    """
    record: dict[str, Any] = {
        "type": "memory",
        "key": decoded.memory_id,
        "content": decoded.text,
        "provenance": {
            "source_uri": decoded.source_uri,
            "span": decoded.span,
            "observed_at": decoded.observed_at,
        },
        "event_from": decoded.event_from,
        "event_to": decoded.event_to,
        "expired_at": decoded.expired_at,
        "topic": decoded.topic,
        "category": decoded.category,
        "subcategory": decoded.subcategory,
        "importance": decoded.importance,
        "project": decoded.project,
    }
    return record


# ---------------------------------------------------------------------------
# Manifest (cluster.json)
# ---------------------------------------------------------------------------


def encode_manifest() -> bytes:
    """Encode the cluster manifest: format marker and layout version only.

    No embedding model ever appears in the manifest (ACTIVE.md §3.2) —
    members run different models, so the cluster describes no vectors.
    """
    payload = {"format": FORMAT_MARKER, "layout_version": LAYOUT_VERSION}
    return _encode_json_payload(payload)


def decode_manifest(data: bytes) -> dict[str, Any]:
    """Decode and validate the cluster manifest.

    Returns ``{"format": ..., "layout_version": ...}``.  A manifest with
    unknown fields (an embedding model, say), a foreign format marker or
    a layout version this build does not know raises a typed error.
    """
    raw = _decode_json_payload(data, known=_MANIFEST_FIELDS, what="manifest")
    fmt = raw["format"]
    if not isinstance(fmt, str) or fmt != FORMAT_MARKER:
        raise ClusterFormatError(f"manifest format {fmt!r} is not {FORMAT_MARKER!r}")
    version = raw["layout_version"]
    if isinstance(version, bool) or not isinstance(version, int):
        raise ClusterFormatError("manifest layout_version must be an integer")
    if version != LAYOUT_VERSION:
        raise ClusterLayoutVersionError(
            f"unknown cluster layout version {version}; this build writes "
            f"{LAYOUT_VERSION}"
        )
    return {"format": fmt, "layout_version": version}


# ---------------------------------------------------------------------------
# Occurrence lines (occurrences/<observer>/<memory_id[:2]>.jsonl)
# ---------------------------------------------------------------------------


def occurrence_shard_name(memory_id: str) -> str:
    """Return the occurrence shard file name for ``memory_id``.

    The shard is the first two characters of the id plus ``.jsonl``
    (ACTIVE.md §3.2 golden tree: ``occurrences/alice/3f.jsonl``).
    """
    _require_nonempty_str("occurrence memory_id", memory_id)
    return f"{memory_id[:2]}.jsonl"


def encode_occurrence_line(
    memory_id: str,
    project: str,
    source_uri: str | None,
    observed_at: str | None,
) -> str:
    """Encode one occurrence as a single JSON line (no trailing newline).

    The line is the exchange ``OccurrenceData`` shape — ``memory_id``,
    ``project``, ``source_uri``, ``observed_at`` — serialised with a
    fixed key order.  Occurrences are cluster-only and per observer: each
    user exports their own store's occurrences and nobody re-exports
    what they pulled.  The caller assembles the shard file by joining
    lines with ``\\n`` and ending it with one final newline.
    """
    _require_nonempty_str("occurrence memory_id", memory_id)
    _require_nonempty_str("occurrence project", project)
    _validate_optional_str("occurrence source_uri", source_uri)
    _validate_optional_str("occurrence observed_at", observed_at)
    payload = {
        "memory_id": memory_id,
        "project": project,
        "source_uri": source_uri,
        "observed_at": observed_at,
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def decode_occurrence_line(line: str) -> OccurrenceData:
    """Decode one occurrence JSON line into the exchange ``OccurrenceData``.

    The field set must be exactly the ``OccurrenceData`` shape; a line
    with an unknown or missing field, or a mis-typed one, raises
    :class:`~mem_core.sync.errors.ClusterFormatError`.
    """
    if not isinstance(line, str):
        raise ClusterFormatError("occurrence line must be a string")
    try:
        raw = json.loads(line)
    except json.JSONDecodeError as err:
        raise ClusterFormatError(f"occurrence line is not valid JSON: {err}") from err
    if not isinstance(raw, dict):
        raise ClusterFormatError("occurrence line must be a JSON object")
    unknown = sorted(set(raw) - _OCCURRENCE_FIELDS)
    if unknown:
        raise ClusterFormatError(f"occurrence line has unknown field(s): {unknown}")
    missing = sorted(_OCCURRENCE_FIELDS - set(raw))
    if missing:
        raise ClusterFormatError(f"occurrence line is missing field(s): {missing}")
    memory_id = _require_nonempty_str("occurrence memory_id", raw["memory_id"])
    project = _require_nonempty_str("occurrence project", raw["project"])
    source_uri = _validate_optional_str("occurrence source_uri", raw["source_uri"])
    observed_at = _validate_optional_str("occurrence observed_at", raw["observed_at"])
    return OccurrenceData(
        memory_id=memory_id,
        project=project,
        source_uri=source_uri,
        observed_at=observed_at,
    )


# ---------------------------------------------------------------------------
# Judgment records (judgments/<memory_id>.json)
# ---------------------------------------------------------------------------


def encode_judgment(
    memory_id: str, candidate_id: str, verdict: str, confidence: float
) -> bytes:
    """Encode one judgment record as a complete JSON file.

    Minimal and round-trippable by design: the pair identity
    (``memory_id`` and ``candidate_id``, so a pair is judged once), the
    ``verdict`` (``same``, ``related`` or ``distinct`` — the fixed
    schema of ACTIVE.md §3.7) and ``confidence``.  Segment 3.19 consumes
    these; the encoding stays open to extension through the layout
    version.  No timestamp is generated here — if a judgment grows one,
    the time comes from the caller's record, never the clock.
    """
    _require_nonempty_str("judgment memory_id", memory_id)
    _require_nonempty_str("judgment candidate_id", candidate_id)
    if not isinstance(verdict, str) or verdict not in _JUDGMENT_VERDICTS:
        raise ClusterFormatError(
            f"judgment verdict {verdict!r} is not one of {sorted(_JUDGMENT_VERDICTS)}"
        )
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ClusterFormatError("judgment confidence must be a number")
    if not math.isfinite(confidence):
        raise ClusterFormatError("judgment confidence must be finite")
    payload = {
        "memory_id": memory_id,
        "candidate_id": candidate_id,
        "verdict": verdict,
        "confidence": float(confidence),
    }
    return _encode_json_payload(payload)


def decode_judgment(data: bytes) -> dict[str, Any]:
    """Decode and validate one judgment record.

    Returns the record with ``confidence`` as a float.  An unknown field,
    a missing field, a verdict outside the fixed schema or a
    non-finite confidence raises
    :class:`~mem_core.sync.errors.ClusterFormatError`.
    """
    raw = _decode_json_payload(data, known=_JUDGMENT_FIELDS, what="judgment record")
    memory_id = _require_nonempty_str("judgment memory_id", raw["memory_id"])
    candidate_id = _require_nonempty_str("judgment candidate_id", raw["candidate_id"])
    verdict = raw["verdict"]
    if not isinstance(verdict, str) or verdict not in _JUDGMENT_VERDICTS:
        raise ClusterFormatError(
            f"judgment verdict {verdict!r} is not one of {sorted(_JUDGMENT_VERDICTS)}"
        )
    confidence = raw["confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ClusterFormatError("judgment confidence must be a number")
    if not math.isfinite(confidence):
        raise ClusterFormatError("judgment confidence must be finite")
    return {
        "memory_id": memory_id,
        "candidate_id": candidate_id,
        "verdict": verdict,
        "confidence": float(confidence),
    }


# ---------------------------------------------------------------------------
# Strand records (strands/<strand_id>.json)
# ---------------------------------------------------------------------------


def strand_id_for(source_id: str, target_id: str, link_type: str) -> str:
    """The strand id rule: ``sha256(f"{source}:{target}:{link_type}")``.

    The exchange :class:`~mem_core.exchange.StrandData` derivation — the
    one every store write path uses — exposed here so the push (which
    names the file ``strands/<strand_id>.json``) and the pull (which reads
    the record back and checks it against its file name) apply one rule
    and can never drift.  Pure function: same inputs, same id.
    """
    return StrandData(from_=source_id, to=target_id, strand_type=link_type).strand_id


def encode_strand_record(
    strand_id: str,
    source_id: str,
    target_id: str,
    link_type: str,
    weight: float,
) -> bytes:
    """Encode one strand record as a complete JSON file.

    The record is the strand row's shape — ``strand_id`` (the file name
    under ``strands/``), the two endpoint memory ids, the ``link_type``
    (``near``, ``caused`` or ``supersedes`` — the fixed schema of the
    store's strands table) and ``weight`` — plus the cluster ``format``
    marker, so a strand file from any other format is refused.  The
    strict field set makes content impossible, and no timestamp is
    generated here — every value comes from the caller's row, never the
    clock.  The strand passes of segments 5b and 7b consume these.  Same
    byte discipline as the judgment record: fixed key order, compact
    JSON, LF, one final newline.
    """
    _require_nonempty_str("strand strand_id", strand_id)
    _require_nonempty_str("strand source_id", source_id)
    _require_nonempty_str("strand target_id", target_id)
    if not isinstance(link_type, str) or link_type not in _STRAND_LINK_TYPES:
        raise ClusterFormatError(
            f"strand link_type {link_type!r} is not one of {sorted(_STRAND_LINK_TYPES)}"
        )
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise ClusterFormatError("strand weight must be a number")
    if not math.isfinite(weight):
        raise ClusterFormatError("strand weight must be finite")
    payload = {
        "format": FORMAT_MARKER,
        "strand_id": strand_id,
        "source_id": source_id,
        "target_id": target_id,
        "link_type": link_type,
        "weight": float(weight),
    }
    return _encode_json_payload(payload)


def decode_strand_record(data: bytes) -> dict[str, Any]:
    """Decode and validate one strand record.

    Returns the row — ``strand_id``, ``source_id``, ``target_id``,
    ``link_type`` and ``weight`` (as a float); the ``format`` marker is
    a gate, not part of the returned row.  An unknown field (content
    above all), a missing or mis-typed one, a foreign format marker or a
    link type outside the fixed schema raises
    :class:`~mem_core.sync.errors.ClusterFormatError`.
    """
    raw = _decode_json_payload(data, known=_STRAND_RECORD_FIELDS, what="strand record")
    fmt = raw["format"]
    if not isinstance(fmt, str) or fmt != FORMAT_MARKER:
        raise ClusterFormatError(
            f"strand record format {fmt!r} is not {FORMAT_MARKER!r}"
        )
    strand_id = _require_nonempty_str("strand strand_id", raw["strand_id"])
    source_id = _require_nonempty_str("strand source_id", raw["source_id"])
    target_id = _require_nonempty_str("strand target_id", raw["target_id"])
    link_type = raw["link_type"]
    if not isinstance(link_type, str) or link_type not in _STRAND_LINK_TYPES:
        raise ClusterFormatError(
            f"strand link_type {link_type!r} is not one of {sorted(_STRAND_LINK_TYPES)}"
        )
    weight = raw["weight"]
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise ClusterFormatError("strand weight must be a number")
    if not math.isfinite(weight):
        raise ClusterFormatError("strand weight must be finite")
    return {
        "strand_id": strand_id,
        "source_id": source_id,
        "target_id": target_id,
        "link_type": link_type,
        "weight": float(weight),
    }
