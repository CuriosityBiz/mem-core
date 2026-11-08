"""Pi SessionSource adapter — normalize pi session transcripts into verbatim records.

Supports two input formats:

* **JSONL** (``.jsonl``): flat, one turn per line.  Each line::

      {
          "session": {"id": "<uuid>"},
          "role": "user" | "assistant",
          "timestamp": 1782742339052,
          "content": "<verbatim text>"
      }

  Supports the eval's nested shape as well, where ``role``/``content`` live
  inside a ``message`` dict (``message.role``, ``message.content``).

* **Exporter JSON** (``.json``): the per-session transcript shape produced
  by ``eval.export_transcripts`` ::

      {
          "session_id": "<uuid>",
          "messages": [
              {
                  "message": {"role": "user", "content": "…"},
                  "session": {"id": "<uuid>"},
                  "timestamp": "2026-01-01T00:00:00Z"
              },
              …
          ]
      }

Both shapes are normalised through a single internal turn-iterator
(:meth:`_parse_turn` → :meth:`_iter_jsonl_turns` / :meth:`_iter_json_turns`
→ ``VerbatimRecord``).

Trivial-turn filter
-------------------
Following the eval convention
(``pi_to_exporter.py``): include only roles ``user`` and ``assistant``;
drop content that is empty or whitespace-only.  Kept content is never
stripped — byte-identical to the source.

ID scheme
---------
``record.id = f"{session_id}:{turn_ordinal}"`` where *turn_ordinal* is the
1-based position **within the session after filtering** (deterministic and
stable across re-ingest).  Ordinal counts are session-scoped.

Provenance
----------
* ``source_uri``: the absolute source path rendered via
  ``Path.as_uri()`` (a well-formed ``file://`` URI on all platforms).
* ``span``: ``str(turn_ordinal)`` — positional (the chunker elaborates).
* ``observed_at``: ISO-8601 UTC derived from the epoch-ms (or ISO) timestamp,
  formatted with ``strftime("%Y-%m-%dT%H:%M:%S")`` + ``"+00:00"``
  (e.g. ``"2026-06-02T09:32:19+00:00"``).

Error handling
--------------
Malformed JSON lines (non-empty lines that cannot be parsed) raise a
clear ``ValueError`` naming the path and line number — no silent skips.
Truly empty lines are silently skipped (standard JSONL convention).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tantu_core.ports import SessionSource
from tantu_core.types import Provenance, VerbatimRecord


def _epoch_ms_to_iso(epoch_ms: int | float) -> str:
    """Convert an epoch-millisecond timestamp to ISO-8601 UTC string.

    Args:
        epoch_ms: Epoch timestamp in milliseconds.

    Returns:
        ISO-8601 UTC string with seconds precision, e.g.
        ``"2026-06-02T09:32:19+00:00"``.
    """
    dt = datetime.fromtimestamp(epoch_ms / 1000, tz=UTC)
    return dt.strftime("%Y-%m-%dT%H:%M:%S") + "+00:00"


def _iso_str_to_iso(iso_str: str) -> str:
    """Normalise an ISO-8601 string to our canonical format.

    Ensures the timestamp ends with ``+00:00`` (UTC offset with colon).

    Args:
        iso_str: An ISO-8601 timestamp string.

    Returns:
        Canonical ``YYYY-MM-DDTHH:MM:SS+00:00`` string.
    """
    dt = datetime.fromisoformat(iso_str)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.strftime("%Y-%m-%dT%H:%M:%S") + "+00:00"


def _parse_turn(entry: dict[str, Any]) -> dict[str, Any] | None:
    """Extract a normalised turn from a JSONL or message dict.

    Handles two JSONL shapes:

    1. **Flat** — ``session.id``, ``role``, ``content`` at top level.
    2. **Nested** — ``session.id``, ``message.role``, ``message.content``.

    Args:
        entry: A single parsed JSON object.

    Returns:
        Normalised turn dict with keys ``session_id``, ``role``,
        ``content``, ``observed_at``, or ``None`` if the entry is
        invalid / missing required fields.
    """
    if not isinstance(entry, dict):
        return None

    # --- session id ---
    session_obj = entry.get("session") if isinstance(entry, dict) else None
    if not isinstance(session_obj, dict):
        return None
    session_id = session_obj.get("id")
    if not session_id or not isinstance(session_id, str):
        return None

    # --- role + content ---
    # Try flat shape first (role / content at top level), fall back to
    # nested shape (message.role / message.content).
    if isinstance(entry.get("content"), str):
        # Flat shape
        role = entry.get("role")
        content = entry.get("content")
    elif isinstance(entry.get("message"), dict):
        # Nested shape
        msg = entry.get("message", {})
        role = msg.get("role")
        content = msg.get("content")
    else:
        return None

    if not isinstance(role, str):
        return None
    if not isinstance(content, str):
        return None

    # --- observed_at ---
    raw_ts = entry.get("timestamp")
    if raw_ts is None:
        observed_at = ""
    elif isinstance(raw_ts, (int, float)):
        observed_at = _epoch_ms_to_iso(raw_ts)
    elif isinstance(raw_ts, str):
        observed_at = _iso_str_to_iso(raw_ts)
    else:
        observed_at = ""

    return {
        "session_id": session_id,
        "role": role,
        "content": content,
        "observed_at": observed_at,
    }


def _is_trivial_turn(turn: dict[str, Any]) -> bool:
    """Check whether a turn should be filtered out.

    Trivial = role not ``user``/``assistant``, or content empty /
    whitespace-only.

    Args:
        turn: Normalised turn dict.

    Returns:
        ``True`` if the turn is trivial and should be dropped.
    """
    if turn["role"] not in ("user", "assistant"):
        return True
    if not turn["content"] or not turn["content"].strip():
        return True
    return False


# ---------------------------------------------------------------------------
# PiSessionSource
# ---------------------------------------------------------------------------


class PiSessionSource(SessionSource):
    """SessionSource adapter for pi session transcripts.

    Reads a JSONL file (one turn per line) or an exporter JSON file
    (single session with a ``messages`` array), normalises every turn
    through a shared parser, applies the trivial-turn filter, and
    yields :class:`~tantu_core.types.VerbatimRecord` instances with
    byte-identical content.

    Args:
        path: Path to the source JSONL or JSON file.
    """

    def __init__(self, path: Path) -> None:
        """Create a PiSessionSource from a file path.

        Args:
            path: Path to the JSONL or JSON transcript file.
        """
        self._path = Path(path).resolve()

    # -- detection ----------------------------------------------------------

    def _detect_format(self) -> str:
        """Detect whether the file is JSONL or exporter JSON.

        Returns:
            ``"jsonl"`` or ``"json"``.
        """
        suffix = self._path.suffix.lower()
        if suffix == ".jsonl":
            return "jsonl"
        if suffix == ".json":
            return "json"
        # Fallback: inspect first non-blank line.
        text = self._path.read_text(encoding="utf-8")
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                return "jsonl"
            if isinstance(obj, dict) and "session_id" in obj:
                return "json"
            return "jsonl"
        return "jsonl"  # empty file — treat as jsonl (returns [])

    # -- iteration ----------------------------------------------------------

    def _iter_jsonl_turns(self) -> list[dict[str, Any]]:
        """Yield normalised turns from a JSONL file.

        Reads line-by-line.  Empty lines are skipped silently.
        Non-empty lines that fail JSON parsing raise ``ValueError``
        (path + line number in the message).  Lines missing a valid
        session or required fields are skipped.

        Returns:
            List of normalised turn dicts.

        Raises:
            ValueError: On malformed (non-empty, non-parseable) JSONL lines.
        """
        content = self._path.read_text(encoding="utf-8")
        turns: list[dict[str, Any]] = []
        for line_no, raw_line in enumerate(content.splitlines(), start=1):
            if not raw_line.strip():
                continue
            try:
                entry = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed JSONL on {self._path} line {line_no}: {exc}"
                ) from exc

            turn = _parse_turn(entry)
            if turn is not None:
                turns.append(turn)
        return turns

    def _iter_json_turns(self) -> list[dict[str, Any]]:
        """Yield normalised turns from an exporter JSON file.

        Expects ``{"session_id": "<uuid>", "messages": [...]}``.
        Each element of ``messages`` is passed through :func:`_parse_turn`.

        Returns:
            List of normalised turn dicts.

        Raises:
            ValueError: If the file is not valid exporter JSON.
        """
        text = self._path.read_text(encoding="utf-8")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON on {self._path}: {exc}") from exc

        if not isinstance(data, dict):
            raise ValueError(
                f"Exporter JSON on {self._path}: expected a top-level object"
            )

        session_id = data.get("session_id")
        if not session_id or not isinstance(session_id, str):
            raise ValueError(
                f"Exporter JSON on {self._path}: missing or invalid 'session_id'"
            )

        messages = data.get("messages")
        if not isinstance(messages, list):
            raise ValueError(
                f"Exporter JSON on {self._path}: 'messages' must be a list"
            )

        turns: list[dict[str, Any]] = []
        for msg in messages:
            turn = _parse_turn(msg)
            if turn is not None:
                # If the message's session id differs from the file's,
                # override to the file-level session_id for consistency.
                turn["session_id"] = session_id
                turns.append(turn)
        return turns

    # -- port ---------------------------------------------------------------

    async def records(self) -> list[VerbatimRecord]:
        """Return normalised, filtered verbatim records from the source.

        Records are grouped by session, in file order.  Within each session,
        turn ordinals count only filtered turns (1-based, session-scoped).

        Returns:
            List of :class:`~tantu_core.types.VerbatimRecord` instances.
        """
        fmt = self._detect_format()
        if fmt == "jsonl":
            turns = self._iter_jsonl_turns()
        else:
            turns = self._iter_json_turns()

        # Process turns in file order, with session-scoped ordinals.
        # Session ordinals count only kept turns (filter-aware).
        session_counters: dict[str, int] = {}  # session_id → next ordinal

        records: list[VerbatimRecord] = []
        # Path.as_uri() — correct file URI on every platform (Windows
        # drives become file:///C:/...; hand-concatenating f"file://{path}"
        # would emit the malformed file://C:\...).  self._path is made
        # absolute in __init__ (Path.resolve()), so this is always valid.
        source_uri = self._path.as_uri()

        for turn in turns:
            if _is_trivial_turn(turn):
                continue
            sid = turn["session_id"]
            ordinal = session_counters.get(sid, 0) + 1
            session_counters[sid] = ordinal
            provenance = Provenance(
                source_uri=source_uri,
                span=str(ordinal),
                observed_at=turn["observed_at"],
            )
            record = VerbatimRecord(
                id=f"{sid}:{ordinal}",
                content=turn["content"],
                provenance=provenance,
                role=turn["role"],
            )
            records.append(record)

        return records
