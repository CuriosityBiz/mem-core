"""Sync state — the small per-checkout state file (segment 3.8).

One cluster checkout carries one sync state file holding three values
(the clusters plan §3.8 Notes): the last synced commit, the last run
timestamp, and the projects already exported in full.  The file lives
*beside* the checkout — ``<checkout>.sync.json``, the sibling-path
convention the outbox already uses (``<store>.outbox.db`` beside the
store file) — and never inside it, so no member can ever commit it
(coordinator ruling on scout Gotcha 1; plan §3.8: "beside the checkout
and never committed").

The state is derived runtime data, not a source of truth:

* A **missing** file is a first run — :func:`load` returns a fresh
  :class:`SyncState` without complaint.
* A **corrupt** file (unreadable, non-JSON, or holding a field of the
  wrong type) is logged as a warning and that field falls back to its
  default; the remaining valid fields survive.  Nothing is ever raised
  at the caller — the next sync rebuilds what it needs, because the
  push plan re-exports anything the cluster lacks.

Writes are **atomic**: the bytes go to a temporary file in the target's
own directory, are flushed and fsynced, then moved into place with
``os.replace`` — mirroring ``cluster.ClusterFiles._atomic_write``.  A
crash mid-write leaves a ``.sync-tmp-`` leftover beside the checkout
that the next :func:`save` overwrites via the replace; the file is
never inside the checkout, so no sweep inside it applies.

No clock is read here: ``last_run`` is stamped by the caller (the push
engine), keeping this module a pure value-plus-file layer with the same
no-clock discipline as ``cluster.py``.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_LOG = logging.getLogger(__name__)

_STATE_SUFFIX = ".sync.json"
"""Suffix of the state file, appended to the checkout's own path."""

_TEMP_FILE_PREFIX = ".sync-tmp-"
"""Prefix of the atomic writer's temporary files (see :func:`save`)."""


@dataclass(frozen=True, slots=True)
class SyncState:
    """The three values a cluster checkout's sync state file holds.

    Attributes:
        last_synced_commit: Commit id of the last synced commit, or
            ``None`` on a first run (nothing synced yet).
        last_run: ISO-8601 timestamp of the last sync run, stamped by
            the caller — this module reads no clock.
        exported_projects: The projects already exported in full to the
            cluster, kept sorted and deduplicated for determinism.
    """

    last_synced_commit: str | None = None
    last_run: str | None = None
    exported_projects: tuple[str, ...] = ()


def state_path(checkout: Path) -> Path:
    """Return the state file's sibling path beside *checkout*.

    The path is ``<checkout>.sync.json`` — a sibling of the checkout
    directory, never inside it, so it can never be committed (plan
    §3.8).  Follows the outbox's ``<store>.outbox.db`` convention.

    Args:
        checkout: The cluster checkout directory.

    Returns:
        The state file's path.
    """
    return Path(str(checkout) + _STATE_SUFFIX)


def load(checkout: Path) -> SyncState:
    """Load the sync state for *checkout*.

    A missing file is a first run: a fresh :class:`SyncState` comes back
    silently.  A corrupt file logs a warning naming the path only (never
    content) and falls back per field: a field that is absent or of the
    wrong type takes its default, and the remaining valid fields survive.
    Nothing raises — the push plan re-exports anything the cluster lacks,
    so a lost state file costs a re-export, never corruption.

    Args:
        checkout: The cluster checkout directory.

    Returns:
        The stored state, or a fresh one when absent or corrupt.
    """
    path = state_path(checkout)
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return SyncState()
    except OSError as exc:
        _LOG.warning("cannot read sync state %s: %s; starting fresh", path, exc)
        return SyncState()
    try:
        payload: Any = json.loads(raw)
    except json.JSONDecodeError, UnicodeDecodeError:
        _LOG.warning("sync state %s is not valid JSON; starting fresh", path)
        return SyncState()
    if not isinstance(payload, dict):
        _LOG.warning("sync state %s is not a JSON object; starting fresh", path)
        return SyncState()
    return _parse(payload, path)


def save(checkout: Path, state: SyncState) -> None:
    """Write *state* atomically to *checkout*'s state file.

    The bytes go to a ``.sync-tmp-`` file in the target's own directory,
    are flushed and fsynced, then moved into place with ``os.replace``
    — atomic within a filesystem, and it works on Windows where
    ``os.rename`` fails if the destination exists (AGENT.md invariant 6),
    mirroring ``cluster.ClusterFiles._atomic_write``.  ``exported_projects``
    is written sorted and deduplicated, so the same set of projects
    always yields the same bytes.

    Args:
        checkout: The cluster checkout directory.
        state: The state to persist.
    """
    path = state_path(checkout)
    payload = {
        "last_synced_commit": state.last_synced_commit,
        "last_run": state.last_run,
        "exported_projects": sorted(set(state.exported_projects)),
    }
    data = (json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=_TEMP_FILE_PREFIX)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def _parse(payload: dict[str, Any], path: Path) -> SyncState:
    """Build a :class:`SyncState` from a decoded JSON payload.

    Per-field validation: a field that is absent or of the wrong type
    logs a warning naming the path and field, and takes its default.
    """
    commit = payload.get("last_synced_commit")
    if commit is not None and not isinstance(commit, str):
        _LOG.warning("sync state %s: last_synced_commit is not a string", path)
        commit = None
    last_run = payload.get("last_run")
    if last_run is not None and not isinstance(last_run, str):
        _LOG.warning("sync state %s: last_run is not a string", path)
        last_run = None
    projects = payload.get("exported_projects")
    if not isinstance(projects, list) or not all(isinstance(p, str) for p in projects):
        _LOG.warning("sync state %s: exported_projects is not a string list", path)
        projects = []
    return SyncState(
        last_synced_commit=commit,
        last_run=last_run,
        exported_projects=tuple(sorted(set(projects))),
    )
