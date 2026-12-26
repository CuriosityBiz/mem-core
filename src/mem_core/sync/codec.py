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

Page files
----------
A page is the wiki-compiled record kind beside the atom (wiki-layer plan
§2.3): ``_wiki/<page_key>.md`` holds one compiled page and
``_wiki/index.md`` the generated catalog.  A page file carries
:data:`PAGE_FORMAT_MARKER` and a fixed header (``format``, ``page``,
``project``, ``title``, ``summary``, ``atoms`` — sha256 of the
newline-joined sorted cited ids — ``count``, ``compiler``,
``compiled_at``; empty fields omitted, as for memory files), a blank
line, the body verbatim, and one ``## Sources`` line per cited atom.  It
carries NO ``layout`` and NO ``key`` field — that is what keeps
:func:`is_memory_file` false for a page, so scan and pull leave pages
alone with no change to either; :func:`is_page_file` is the mirror and
the two recognisers are mutually exclusive on anything either codec
writes.  The index carries ``generated`` (:data:`INDEX_GENERATED_MARKER`)
instead of a clock value, so the same page rows always produce the same
bytes.  Same byte discipline as memory files: UTF-8, LF, no BOM,
double-quoted header values through :func:`_escape_value`, one final
newline, and the :data:`MAX_TEXT_BYTES` cap on the body section.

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
import re
from collections.abc import Iterable, Mapping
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

#: Format marker for page files (wiki-layer plan §2.3): the ``format``
#: field of every ``_wiki/`` file — a compiled page and the generated
#: index alike.  A page file carries NO ``layout`` and NO ``key`` field:
#: that is what keeps :func:`is_memory_file` false for a page, so scan
#: and pull leave pages alone with no change to either.
PAGE_FORMAT_MARKER = "mem-core-page/1"

#: ``generated`` marker of the wiki index file (plan §2.3).  The index
#: carries this marker instead of a clock value, so the same page rows
#: always produce the same bytes — two runs are byte-identical.
INDEX_GENERATED_MARKER = "mem-core-wiki-index/1"

#: The page key the generated index owns (plan §2.2).  No page row may
#: use it; :func:`encode_page_file` refuses it so a written file always
#: decodes — ``page: "index"`` selects the index's header shape.
PAGE_INDEX_KEY = "index"

_PAGE_HEADER_FIELDS = (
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
"""Fixed header field order of a page file — byte determinism requires it."""

_PAGE_REQUIRED_FIELDS = frozenset(
    {"format", "page", "project", "title", "atoms", "count"}
)
"""Fields every page header must carry.  ``summary``, ``compiler`` and
``compiled_at`` follow the memory-file rule: a value of ``None`` or the
empty string is omitted at encode time, and decoding returns ``None``."""

_PAGE_KNOWN_FIELDS = frozenset(_PAGE_HEADER_FIELDS)

_PAGE_INDEX_KNOWN_FIELDS = frozenset({"format", "page", "generated", "count"})
"""The exact field set of the generated index header (plan §2.3): the
page fields and any clock value are unknown fields there."""

_SOURCES_HEADING = "## Sources"
"""The fixed heading of the Sources section — one cited-atom line
follows it (plan §2.3)."""

_INDEX_INTRO = (
    "> Compiled pages over verbatim memories. A page cites its sources "
    "by id prefix; each source is a memory file in a topic folder."
)

_SOURCE_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")
_SHA256_HEX_RE = re.compile(r"[0-9a-f]{64}\Z")
_COUNT_RE = re.compile(r"[0-9]+\Z")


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


@dataclass(frozen=True, slots=True)
class DecodedPage:
    """A validated page file: header fields, body and source lines.

    One shape serves both page files of plan §2.3.  For a compiled
    page, every field except ``generated`` is filled (an omitted header
    value decodes to ``None``, as for memories) and ``sources`` holds
    the Sources lines in file order.  For the generated index
    (``page: "index"``) only ``page_key``, ``generated``, ``count`` and
    ``body`` are meaningful, ``sources`` is empty, and ``count`` is the
    number of pages the index lists.

    Attributes:
        page_key: The ``page`` header field — the slug for a page file,
            ``"index"`` for the generated catalog.
        project: Home project (``None`` for the index).
        title: Page title (``None`` for the index).
        summary: One-line summary (``None`` when omitted or empty).
        atoms_hash: sha256 of the newline-joined sorted cited atom ids
            (``None`` for the index).
        count: The ``count`` header field — the number of cited atoms
            for a page, the number of listed pages for the index.
        compiler: Compiler id (``None`` when omitted or empty).
        compiled_at: ISO-8601 time of the last compiled version
            (``None`` when omitted or empty).
        generated: The index ``generated`` marker (``None`` for a page).
        body: The body verbatim — markdown WITHOUT the Sources section
            for a page, the catalog markdown for the index.
        sources: The Sources lines of a page file, in file order
            (empty for the index and for a page citing no atom).
    """

    page_key: str
    project: str | None
    title: str | None
    summary: str | None
    atoms_hash: str | None
    count: int
    compiler: str | None
    compiled_at: str | None
    generated: str | None
    body: str
    sources: tuple[str, ...]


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
# Page files (_wiki/<page_key>.md and _wiki/index.md — wiki-layer plan §2.3)
# ---------------------------------------------------------------------------


def _atoms_hash_for(atom_ids: Iterable[str]) -> str:
    """sha256 of the newline-joined sorted atom ids (plan §2.2).

    The fingerprint of the cited atoms — the same derivation
    :mod:`mem_core.storage.page_store` stores in ``atoms_hash`` —
    exposed here so the encoded header always carries the hash of the
    ids the encoder actually wrote.
    """
    joined = "\n".join(sorted(atom_ids))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def _source_rows(
    atom_rows: Iterable[Mapping[str, Any]],
) -> list[tuple[str, str, str]]:
    """Validate cited atom rows into sorted ``(memory_id, date, project)``.

    Each row is a memory-record shape carrying ``memory_id``,
    ``created_at`` and ``project``.  Rows are shape-validated (a line
    break in an id or project would break the one-line-per-atom Sources
    shape), de-duplicated — a page cites an atom once — and sorted by
    ``memory_id``, so the Sources lines, and with them the file, are
    deterministic for the same citation set.  ``created_at`` must start
    with a ``YYYY-MM-DD`` date (the store writes ``YYYY-MM-DD
    HH:MM:SS``); the date is what the Sources line shows.
    """
    rows: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for row in atom_rows:
        if not isinstance(row, Mapping):
            raise ClusterFormatError("cited atom row must be a mapping")
        memory_id = _require_nonempty_str("cited atom memory_id", row.get("memory_id"))
        created_at = _require_nonempty_str(
            "cited atom created_at", row.get("created_at")
        )
        project = _require_nonempty_str("cited atom project", row.get("project"))
        for name, value in (("memory_id", memory_id), ("project", project)):
            if "\n" in value or "\r" in value:
                raise ClusterFormatError(
                    f"cited atom {name} contains a line break — the Sources "
                    "section is one line per atom"
                )
        date = created_at[:10]
        if not _SOURCE_DATE_RE.match(date):
            raise ClusterFormatError(
                f"cited atom created_at {created_at!r} does not start with "
                "a YYYY-MM-DD date"
            )
        if memory_id in seen:
            raise ClusterFormatError(
                f"cited atom {memory_id!r} appears twice — a page cites an atom once"
            )
        seen.add(memory_id)
        rows.append((memory_id, date, project))
    rows.sort(key=lambda item: item[0])
    return rows


def _page_file_bytes(fields: list[tuple[str, str]], body_section: str) -> bytes:
    """Assemble a page file: fenced header, blank line, body section.

    The body section must already end with exactly one newline, so the
    file ends with exactly one newline (the byte discipline of the
    memory files).  Every header value goes through
    :func:`_escape_value` and is written double-quoted, in the order
    given.
    """
    parts: list[str] = [_OPEN]
    for name, value in fields:
        parts.append(f'{name}: "{_escape_value(value)}"\n')
    parts.append(_CLOSE)
    parts.append(_BLANK)
    parts.append(body_section)
    return "".join(parts).encode("utf-8")


def _check_body_cap(body_section: str) -> None:
    """Reject a body section over :data:`MAX_TEXT_BYTES`.

    The same typed error the memory codec raises —
    :class:`~mem_core.sync.errors.ClusterOversizeError` — for the body
    section (the markdown plus the Sources section) of a page file.
    """
    size = len(body_section.encode("utf-8"))
    if size > MAX_TEXT_BYTES:
        raise ClusterOversizeError(
            f"page body is {size} bytes, over the {MAX_TEXT_BYTES}-byte cap"
        )


def _decode_count_field(header: Mapping[str, Any]) -> int:
    """Parse and validate the ``count`` header field (ASCII digits only)."""
    raw = _require_nonempty_str("count", header["count"])
    if not _COUNT_RE.match(raw):
        raise ClusterFormatError(f"header count {raw!r} is not a number")
    return int(raw)


def encode_page_file(
    page_row: Mapping[str, Any],
    atom_rows: Iterable[Mapping[str, Any]],
) -> bytes:
    """Encode one page row plus its cited atoms into complete page-file bytes.

    ``page_row`` is the ``pages`` row shape of plan §2.2 — it reads
    ``page_key``, ``project``, ``title``, ``summary``, ``body``,
    ``compiler`` and ``compiled_at``.  ``atom_ids`` and ``atoms_hash``
    are NOT read, because ``atom_rows`` is authoritative for the
    citation: the encoder sorts the cited ids, derives the ``atoms``
    hash (sha256 of the newline-joined sorted ids, §2.2), the ``count``
    and the Sources lines — one ``<id8> (YYYY-MM-DD) <project>`` line
    per cited atom, in the shape of §2.3.  Each ``atom_row`` carries
    ``memory_id``, ``created_at`` and ``project``.

    The file is the header (fixed field order, every value a forced
    double-quoted string through :func:`_escape_value`, empty fields
    omitted as for memory files), a blank line, the body verbatim, and
    the ``## Sources`` section — always LF, UTF-8, no BOM, one final
    newline, byte-identical for the same row everywhere.  There is NO
    ``layout`` and NO ``key`` field: that is what keeps
    :func:`is_memory_file` false for a page (§2.3).  A body section
    over :data:`MAX_TEXT_BYTES` raises
    :class:`~mem_core.sync.errors.ClusterOversizeError` — the same
    typed error the memory codec raises.  ``page_key`` ``"index"`` is
    refused: that key belongs to the generated catalog
    (:func:`encode_page_index_file`).  Pure function: complete bytes or
    a raise, never a partial value.
    """
    if not isinstance(page_row, Mapping):
        raise ClusterFormatError("page row must be a mapping")
    page_key = _require_nonempty_str("page_key", page_row.get("page_key"))
    if page_key == PAGE_INDEX_KEY:
        raise ClusterFormatError(
            f"page_key {PAGE_INDEX_KEY!r} is the reserved index key — the "
            "generated catalog owns it (plan §2.2)"
        )
    project = _require_nonempty_str("page project", page_row.get("project"))
    title = _require_nonempty_str("page title", page_row.get("title"))
    summary = _validate_optional_str("page summary", page_row.get("summary"))
    compiler = _validate_optional_str("page compiler", page_row.get("compiler"))
    compiled_at = _validate_optional_str(
        "page compiled_at", page_row.get("compiled_at")
    )
    body = page_row.get("body")
    if not isinstance(body, str):
        raise ClusterFormatError(
            "page body must be a string — an uncompiled page (body NULL) has no file"
        )

    sources = _source_rows(atom_rows)
    source_lines = [f"{mid[:8]} ({date}) {proj}" for mid, date, proj in sources]
    body_section = (
        body
        + "\n"
        + _SOURCES_HEADING
        + "\n"
        + "".join(line + "\n" for line in source_lines)
    )
    _check_body_cap(body_section)

    fields: list[tuple[str, str]] = [
        ("format", PAGE_FORMAT_MARKER),
        ("page", page_key),
        ("project", project),
        ("title", title),
    ]
    if summary:  # None and the empty string are both "no value": omitted.
        fields.append(("summary", summary))
    fields.append(("atoms", _atoms_hash_for(mid for mid, _, _ in sources)))
    fields.append(("count", str(len(sources))))
    if compiler:
        fields.append(("compiler", compiler))
    if compiled_at:
        fields.append(("compiled_at", compiled_at))
    return _page_file_bytes(fields, body_section)


def decode_page_file(data: bytes) -> DecodedPage:
    """Decode page-file bytes into a validated :class:`DecodedPage`.

    Handles both shapes of plan §2.3.  A page file: no BOM and strict
    UTF-8, the ``---`` fence structure, the YAML header with every value
    a double-quoted string, ``format`` exactly :data:`PAGE_FORMAT_MARKER`,
    the known-and-required field set, the ``atoms`` sha256 shape, the
    oversize cap, and the Sources section — its line count must equal
    ``count``, so a hand-edited or truncated file raises.  The generated
    index (``page: "index"``): the exact ``format``/``page``/
    ``generated``/``count`` field set and the
    :data:`INDEX_GENERATED_MARKER` marker — no Sources section, and no
    clock value to check.  A rejected file raises the typed error family
    of :mod:`mem_core.sync.errors`; a bare ``UnicodeDecodeError`` never
    leaks.  Pure function: a validated value or a raise, never a partial
    one.
    """
    text = _decode_bytes(data)
    header_block, body_section = _split_memory_file(text)
    header = _parse_header_block(header_block)

    fmt = header.get("format")
    if fmt is None:
        raise ClusterFormatError("page header is missing the format field")
    if fmt != PAGE_FORMAT_MARKER:
        raise ClusterFormatError(f"page format {fmt!r} is not {PAGE_FORMAT_MARKER!r}")
    page_key = header.get("page")
    if not isinstance(page_key, str) or not page_key:
        raise ClusterFormatError("page header field 'page' must be a non-empty string")

    if page_key == PAGE_INDEX_KEY:
        return _decode_page_index(header, body_section)

    unknown = sorted(set(header) - _PAGE_KNOWN_FIELDS)
    if unknown:
        raise ClusterFormatError(f"unknown header field(s): {unknown}")
    missing = sorted(_PAGE_REQUIRED_FIELDS - set(header))
    if missing:
        raise ClusterFormatError(f"header is missing field(s): {missing}")
    _check_body_cap(body_section)

    atoms_hash = _require_nonempty_str("page atoms", header["atoms"])
    if not _SHA256_HEX_RE.match(atoms_hash):
        raise ClusterFormatError(
            f"page atoms {atoms_hash!r} is not a sha256 hex digest"
        )
    count = _decode_count_field(header)

    lines = body_section.split("\n")
    heading_at = [i for i, line in enumerate(lines) if line == _SOURCES_HEADING]
    if not heading_at:
        raise ClusterFormatError(f"page body has no '{_SOURCES_HEADING}' section")
    # The appended Sources heading is the LAST such line — a body that
    # mentions the heading inside itself round-trips byte-identical.
    split_at = heading_at[-1]
    body = "\n".join(lines[:split_at])
    sources = tuple(lines[split_at + 1 :])
    if len(sources) != count:
        raise ClusterFormatError(
            f"header count {count} does not match the {len(sources)} "
            "Sources line(s) in the body"
        )

    def opt(name: str) -> str | None:
        value = header.get(name)
        return value if isinstance(value, str) and value else None

    project = _require_nonempty_str("page project", header["project"])
    title = _require_nonempty_str("page title", header["title"])
    return DecodedPage(
        page_key=page_key,
        project=project,
        title=title,
        summary=opt("summary"),
        atoms_hash=atoms_hash,
        count=count,
        compiler=opt("compiler"),
        compiled_at=opt("compiled_at"),
        generated=None,
        body=body,
        sources=sources,
    )


def _decode_page_index(header: Mapping[str, Any], body_section: str) -> DecodedPage:
    """Validate the generated-index shape and return its :class:`DecodedPage`.

    The exact field set (``format``, ``page``, ``generated``, ``count``)
    and the :data:`INDEX_GENERATED_MARKER` marker; the body is the
    catalog markdown and there are no Sources lines.
    """
    unknown = sorted(set(header) - _PAGE_INDEX_KNOWN_FIELDS)
    if unknown:
        raise ClusterFormatError(f"unknown header field(s): {unknown}")
    missing = sorted(_PAGE_INDEX_KNOWN_FIELDS - set(header))
    if missing:
        raise ClusterFormatError(f"header is missing field(s): {missing}")
    _check_body_cap(body_section)
    generated = _require_nonempty_str("index generated", header["generated"])
    if generated != INDEX_GENERATED_MARKER:
        raise ClusterFormatError(
            f"index generated {generated!r} is not {INDEX_GENERATED_MARKER!r}"
        )
    return DecodedPage(
        page_key=PAGE_INDEX_KEY,
        project=None,
        title=None,
        summary=None,
        atoms_hash=None,
        count=_decode_count_field(header),
        compiler=None,
        compiled_at=None,
        generated=generated,
        body=body_section,
        sources=(),
    )


def is_page_file(data: bytes) -> bool:
    """Return whether ``data`` is a page file, recognised by its header.

    The mirror of :func:`is_memory_file`, with the same discipline:
    recognition is by header, never by file name — the bytes must start
    with ``---`` fences around a header whose every value is a
    double-quoted string and whose ``format`` is
    :data:`PAGE_FORMAT_MARKER` and which carries a ``page`` field.  Any
    malformed input — no fences, an unquoted value, a BOM, non-UTF-8
    bytes — returns ``False`` and leaves the file alone; a README or any
    other non-page ``.md`` is never mistaken for a page.  A page file
    carries no ``layout`` and no ``key`` field, so :func:`is_memory_file`
    is false for one; a memory file carries no ``format`` field, so this
    is false for it — the two recognisers are mutually exclusive on
    anything either codec writes.  The full validation (field set, hash
    shape, count, cap) is :func:`decode_page_file`'s job, not this one's.
    """
    try:
        text = _decode_bytes(data)
        header_block, _body = _split_memory_file(text)
        header = _parse_header_block(header_block)
    except ClusterDecodeError, ClusterFormatError:
        return False
    fmt = header.get("format")
    page = header.get("page")
    if not isinstance(fmt, str) or not isinstance(page, str):
        return False
    return fmt == PAGE_FORMAT_MARKER


def _index_atom_ids(row: Mapping[str, Any]) -> list[str]:
    """Validate a page row's ``atom_ids`` — list or JSON string — to a list.

    :class:`~mem_core.storage.page_store.PageRecord` carries the cited
    ids as ``list[str]``; a raw store row holds the JSON string.  Only
    the count reaches the index, so no ordering or uniqueness check is
    needed here — the compile pass owns both.
    """
    atom_ids: Any = row.get("atom_ids")
    if isinstance(atom_ids, str):
        try:
            atom_ids = json.loads(atom_ids)
        except json.JSONDecodeError as err:
            raise ClusterFormatError(f"page atom_ids is not valid JSON: {err}") from err
    if not isinstance(atom_ids, (list, tuple)):
        raise ClusterFormatError("page atom_ids must be a list of memory ids")
    ids: list[str] = []
    for aid in atom_ids:
        if not isinstance(aid, str) or not aid:
            raise ClusterFormatError("page atom_ids entries must be non-empty strings")
        ids.append(aid)
    return ids


def encode_page_index_file(
    page_rows: Iterable[Mapping[str, Any]], *, link_base: str = "./"
) -> bytes:
    """Encode the generated ``_wiki/index.md`` catalog (plan §2.3).

    One table row per page, grouped by home project (projects in
    lexicographic order, pages within a project by ``page_key``), so
    the same page rows always produce the same bytes — two runs are
    byte-identical and a plan can skip an unchanged index.  The header
    carries ``format``, ``page: "index"``, ``generated``
    (:data:`INDEX_GENERATED_MARKER`) and ``count`` (the number of rows)
    — NO clock value: every value comes from the rows, never the clock,
    exactly as for memory files.

    Each row is the ``pages`` row shape — it reads ``page_key``,
    ``project``, ``title``, ``summary``, ``atom_ids`` (a list or the
    JSON string a raw store row holds; :func:`_index_atom_ids`) and
    ``compiled_at`` (the ``Compiled`` column shows its date, ``-`` when
    the row has none).  Table cells are written verbatim — the compile
    pass and lint own cell content.  The plan's ``Unassigned`` section
    (atoms routed to no page) needs atom data and is not this encoder's
    input.  Pure function: complete bytes or a raise, never a partial
    value.

    *link_base* prefixes every row's page link so it resolves relative
    to the catalog file's own directory.  The default ``"./"`` is right
    for the single ``_wiki/index.md``; a per-project shard part lives
    one level deeper (``_wiki/index/<project>.md``) and passes ``"../"
    `` so its rows point back up at ``_wiki/<page_key>.md`` instead of
    into the nonexistent ``_wiki/index/<page_key>.md`` (the W5 shard
    dead-link blocker).
    """
    rows: list[tuple[str, str, str, str, int, str]] = []
    seen: set[str] = set()
    for row in page_rows:
        if not isinstance(row, Mapping):
            raise ClusterFormatError("index page row must be a mapping")
        page_key = _require_nonempty_str("index page_key", row.get("page_key"))
        if page_key == PAGE_INDEX_KEY:
            raise ClusterFormatError(
                f"page_key {PAGE_INDEX_KEY!r} is the reserved index key — "
                "the index does not list itself"
            )
        if page_key in seen:
            raise ClusterFormatError(
                f"page_key {page_key!r} appears twice in the index rows"
            )
        seen.add(page_key)
        project = _require_nonempty_str("index page project", row.get("project"))
        title = _require_nonempty_str("index page title", row.get("title"))
        summary = _validate_optional_str("index page summary", row.get("summary"))
        for name, value in (("title", title), ("summary", summary or "")):
            if "\n" in value or "\r" in value:
                raise ClusterFormatError(
                    f"index page {name} contains a line break — a table row is one line"
                )
        atom_ids = _index_atom_ids(row)
        compiled_at = _validate_optional_str(
            "index page compiled_at", row.get("compiled_at")
        )
        if compiled_at and ("\n" in compiled_at or "\r" in compiled_at):
            raise ClusterFormatError(
                "index page compiled_at contains a line break — a table row is one line"
            )
        rows.append(
            (page_key, project, title, summary or "", len(atom_ids), compiled_at or "")
        )

    by_project: dict[str, list[tuple[str, str, str, int, str]]] = {}
    for page_key, project, title, summary, count, compiled_at in rows:
        by_project.setdefault(project, []).append(
            (page_key, title, summary, count, compiled_at)
        )

    body_lines = ["# mem-core wiki", "", _INDEX_INTRO, ""]
    for project in sorted(by_project):
        body_lines.append(f"## {project}")
        body_lines.append("")
        body_lines.append("| Page | Summary | Atoms | Compiled |")
        body_lines.append("|---|---|---|---|")
        for page_key, title, summary, count, compiled_at in sorted(by_project[project]):
            date = compiled_at[:10] if compiled_at else "-"
            link = f"{link_base}{page_key}.md"
            body_lines.append(f"| [{title}]({link}) | {summary} | {count} | {date} |")
        body_lines.append("")
    body_section = "\n".join(body_lines).rstrip("\n") + "\n"
    _check_body_cap(body_section)

    fields: list[tuple[str, str]] = [
        ("format", PAGE_FORMAT_MARKER),
        ("page", PAGE_INDEX_KEY),
        ("generated", INDEX_GENERATED_MARKER),
        ("count", str(len(rows))),
    ]
    return _page_file_bytes(fields, body_section)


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
