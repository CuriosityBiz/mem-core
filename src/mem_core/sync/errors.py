"""Typed failures for the palace codec (segment 3.4).

The family covers exactly the failure kinds the plan's §3.4 verify gate
names, plus a shared base so callers can catch ``PalaceError`` alone.
Every error carries ids, names or numbers only — never memory content.
"""


class PalaceError(RuntimeError):
    """Base exception for all palace codec failures."""


class PalaceFormatError(PalaceError):
    """Malformed palace data.

    Raised when YAML front matter is not valid (no ``---`` fences, a value
    that is not a double-quoted string, an unknown or missing field, a
    header carrying an embedding), when a structured palace payload
    (manifest, occurrence line, judgment record, tombstone) is not valid
    JSON or misses or mis-types a field, and when a record or argument
    passed to an encoder does not match the documented shape.
    """


class PalaceLayoutVersionError(PalaceFormatError):
    """The file declares a palace layout version this build does not know."""


class PalaceIdMismatchError(PalaceError):
    """The file's text does not hash to the id in its header.

    The file was changed by hand or by an editor; the sync reports it and
    never imports it.
    """


class PalaceOversizeError(PalaceError):
    """The file's text exceeds the documented size cap (``MAX_TEXT_BYTES``)."""


class PalaceDecodeError(PalaceError):
    """The file's bytes are not valid UTF-8.

    The codec never leaks a bare ``UnicodeDecodeError``.
    """


class PalaceBOMError(PalaceDecodeError):
    """The file starts with a UTF-8 BOM (U+FEFF), which the codec never emits."""
