"""Sandbox store isolation — copy, fingerprint and freeze the run's store.

Segment B1 of the usefulness evaluation (plan
``docs/plan/2026-12-30-loci-usefulness-eval.md`` §3, §6 seam S7/S11, §7
step 1-2).  It owns the one seam every later run depends on: a run never
reads the live store, it reads its own copy, and the harness can prove the
copy did not change.

Three operations, all deterministic and cheap:

* :func:`copy_live` — copy the live store (or any source store) into a
  sandbox directory through the SQLite **backup API**.  The store runs in
  WAL mode, so a plain file copy can miss every page still sitting in
  ``mem-core.db-wal``; the backup API reads through the pager and therefore
  copies a consistent, complete database (§4.2, §8 rule 1).
* :func:`fingerprint` — ``{sha256, row_count, max_created_at, wal_bytes}``
  read from the copy: the database file's sha256, the number of ``memories``
  rows and the newest ``created_at`` through a read-only ``immutable=1``
  connection, plus the size of the ``-wal`` sidecar.  The sidecar term is not
  decoration: a write through the loci MCP server lands in the WAL, not in
  the database file, so a fingerprint without it would report a written
  store as unchanged (§4.4, §8 rule 1, seam S11).
* :func:`store_write_detected` — the integrity guard the driver calls after
  every run; a fingerprint that is missing on either side counts as a
  detected write, because an unproven store must never pass as clean.

:func:`make_read_only` freezes a sandbox copy at mode ``0444``.  The
directory stays writable on purpose: SQLite must be able to create its
``-shm`` and ``-wal`` sidecars beside the file, so a read-only *directory*
would break recall instead of protecting it (§4.5).

The module is import-safe and carries no network or model dependency, and
its CLI is the seam a later ``eval run`` driver shells out to::

    python -m eval.usefulness.store_sandbox fingerprint <db>
    python -m eval.usefulness.store_sandbox copy --source <live.db> --dest <run>/store
    python -m eval.usefulness.store_sandbox readonly <run>/store/mem-core.db
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import sqlite3
import stat
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_LOG = logging.getLogger(__name__)

#: Mode applied to a sandbox store copy by :func:`make_read_only`.
READ_ONLY_MODE = 0o444

#: Busy timeout for every connection this module opens, in seconds.
BUSY_TIMEOUT_S = 5.0

#: Tables/columns the fingerprint reads (migration-1 schema, plan §5).
_MEMORIES_TABLE = "memories"
_CREATED_AT_COLUMN = "created_at"

#: Sidecar suffixes SQLite keeps beside the store file.
_WAL_SUFFIX = "-wal"
_SHM_SUFFIX = "-shm"

#: Suffix of the sync outbox database ``mem_core.wiring.build_store`` creates.
_OUTBOX_SUFFIX = ".outbox.db"

_HASH_CHUNK_BYTES = 1 << 20


@dataclass(frozen=True, slots=True)
class Fingerprint:
    """Deterministic identity of a store file at one instant.

    Attributes:
        sha256: Lowercase hex sha256 of the database file's bytes.
        row_count: Rows in the ``memories`` table (0 when the table is absent,
            i.e. an empty store).
        max_created_at: Newest ``created_at`` value, or ``None`` when empty.
        wal_bytes: Size of the ``-wal`` sidecar in bytes, 0 when absent — the
            term that catches a server write which never reached the database
            file itself.
    """

    sha256: str
    row_count: int
    max_created_at: str | None
    wal_bytes: int

    def to_dict(self) -> dict[str, str | int | None]:
        """Return the fingerprint as a JSON-serialisable mapping."""
        return {
            "sha256": self.sha256,
            "row_count": self.row_count,
            "max_created_at": self.max_created_at,
            "wal_bytes": self.wal_bytes,
        }


def _sidecar(db_path: Path, suffix: str) -> Path:
    """Return the sidecar path SQLite uses for ``suffix`` beside ``db_path``."""
    return db_path.with_name(db_path.name + suffix)


def _sidecar_size(path: Path) -> int:
    """Return the size of ``path`` in bytes, 0 when it does not exist."""
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


def _open_source(db_path: Path) -> sqlite3.Connection:
    """Open the source store read-only, falling back to a read-write handle.

    A WAL database needs a writable directory for its shared-memory sidecar
    even for readers, so a read-only open can fail on an otherwise readable
    file.  The fallback opens the file normally; it never writes anything of
    its own, and the caller commits nothing.

    Args:
        db_path: Absolute path of the database to read.

    Returns:
        An open connection on ``db_path``.
    """
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    try:
        return sqlite3.connect(uri, uri=True, timeout=BUSY_TIMEOUT_S)
    except sqlite3.OperationalError:
        _LOG.debug("read-only open failed for %s; retrying read-write", db_path)
        return sqlite3.connect(str(db_path), timeout=BUSY_TIMEOUT_S)


def _discard_stale(path: Path) -> None:
    """Remove ``path`` and its SQLite sidecars, if any are present.

    A sandbox copy may already be frozen at ``0444``; the mode is restored
    before unlinking so the replacement never fails on a locked-down file.
    """
    for suffix in ("", _WAL_SUFFIX, _SHM_SUFFIX):
        candidate = path.with_name(path.name + suffix) if suffix else path
        if candidate.exists():
            candidate.chmod(stat.S_IRUSR | stat.S_IWUSR)
            candidate.unlink()


def _backup_into(source: Path, dest: Path) -> None:
    """Copy ``source`` into ``dest`` through the SQLite backup API.

    The backup API reads committed content through the pager, so pages that
    are still in the source's WAL are included and the result is a
    single-file, consistent database.
    """
    with (
        contextlib.closing(_open_source(source)) as src_conn,
        contextlib.closing(
            sqlite3.connect(str(dest), timeout=BUSY_TIMEOUT_S)
        ) as dst_conn,
    ):
        src_conn.backup(dst_conn)


def copy_live(source_db: str | Path, dest_dir: str | Path) -> Path:
    """Copy a store into a sandbox directory through the backup API.

    The copy keeps the source file's name (``mem-core.db`` stays
    ``mem-core.db``) so the loci MCP server's default ``db="mem-core.db"``
    resolves to it.  An existing destination is replaced, and the sync outbox
    beside the source (``<db>.outbox.db``, §4.2) is copied the same way when
    it exists.

    Never file-copy the live database: the store is in WAL mode and recent
    commits live in ``-wal`` until a checkpoint.

    Args:
        source_db: Store to copy (the live store, or an earlier snapshot).
        dest_dir: Directory that receives the copy; created if missing.

    Returns:
        Path of the copied database (inside ``dest_dir``).

    Raises:
        FileNotFoundError: When ``source_db`` is not an existing file.
        ValueError: When the destination would overwrite the source itself.
    """
    source = Path(source_db).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"store not found: {source}")
    dest_root = Path(dest_dir).expanduser()
    dest_root.mkdir(parents=True, exist_ok=True)
    dest = dest_root / source.name
    if dest.resolve() == source.resolve():
        raise ValueError(f"refusing to copy {source} onto itself")
    _discard_stale(dest)
    _backup_into(source, dest)
    source_outbox = _sidecar(source, _OUTBOX_SUFFIX)
    if source_outbox.is_file():
        dest_outbox = _sidecar(dest, _OUTBOX_SUFFIX)
        _discard_stale(dest_outbox)
        _backup_into(source_outbox, dest_outbox)
    return dest


def _sha256_file(path: Path) -> str:
    """Return the lowercase hex sha256 of ``path``, read in fixed-size chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_counts(path: Path) -> tuple[int, str | None]:
    """Read ``(row_count, max_created_at)`` from ``path`` without writing.

    The connection is opened ``immutable=1`` and ``mode=ro``, so SQLite
    neither creates sidecars nor applies migrations: a frozen sandbox copy
    stays frozen.  A store without a ``memories`` table (a fresh file, or a
    store that never ran migration-1) reports an empty store.

    Args:
        path: Database file to read.

    Returns:
        ``(row_count, max_created_at)``.
    """
    uri = f"{path.resolve().as_uri()}?mode=ro&immutable=1"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=BUSY_TIMEOUT_S)
    except sqlite3.OperationalError:
        conn = sqlite3.connect(str(path), timeout=BUSY_TIMEOUT_S)
    with contextlib.closing(conn):
        try:
            row = conn.execute(
                f"SELECT COUNT(*), MAX({_CREATED_AT_COLUMN}) FROM {_MEMORIES_TABLE}"
            ).fetchone()
        except sqlite3.OperationalError:
            return (0, None)
    if row is None:
        return (0, None)
    count, newest = row
    return (int(count), None if newest is None else str(newest))


def fingerprint(db_path: str | Path) -> Fingerprint:
    """Return the deterministic fingerprint of the store at ``db_path``.

    The hash covers the database file only; ``wal_bytes`` covers the sidecar
    a write would land in first.  Called before and after every run (§4.4).
    The row count and ``max_created_at`` are read through an ``immutable=1``
    connection, so they describe the database file as it stands: with an
    uncheckpointed WAL they are stale by design, and ``wal_bytes`` is the term
    that flags it — the copy a run reads is made by the backup API, which
    folds that WAL content in.

    Args:
        db_path: Store file to fingerprint.

    Returns:
        The store's :class:`Fingerprint`.

    Raises:
        FileNotFoundError: When ``db_path`` is not an existing file.
    """
    path = Path(db_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"store not found: {path}")
    row_count, max_created_at = _read_counts(path)
    return Fingerprint(
        sha256=_sha256_file(path),
        row_count=row_count,
        max_created_at=max_created_at,
        wal_bytes=_sidecar_size(_sidecar(path, _WAL_SUFFIX)),
    )


def _as_mapping(value: Fingerprint | Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Normalise a fingerprint, mapping or ``None`` into a plain dict."""
    if value is None:
        return None
    if isinstance(value, Fingerprint):
        return value.to_dict()
    return dict(value)


def store_write_detected(
    before: Fingerprint | Mapping[str, Any] | None,
    after: Fingerprint | Mapping[str, Any] | None,
) -> bool:
    """Report whether the store changed between two fingerprints.

    This is the integrity guard of §4.4: a run whose sandbox store changed is
    a protocol violation, not a score.  The guard fails closed — when either
    fingerprint is missing there is no proof the store stayed untouched, so
    the change is reported as detected.  Comparing mappings is allowed so a
    fingerprint read back from ``run.json`` guards the same way as a fresh one.

    Args:
        before: Fingerprint taken before the run.
        after: Fingerprint taken after the run.

    Returns:
        ``True`` when the store changed (or cannot be proven unchanged).
    """
    first = _as_mapping(before)
    second = _as_mapping(after)
    if first is None or second is None:
        return True
    return first != second


def make_read_only(db_path: str | Path) -> Path:
    """Freeze a sandbox store copy at mode ``0444``.

    Only the file is locked; the containing directory stays writable because
    SQLite must create ``-shm`` and ``-wal`` sidecars beside it (§4.5).

    Args:
        db_path: Store copy to freeze.

    Returns:
        The path, frozen.

    Raises:
        FileNotFoundError: When ``db_path`` does not exist.
    """
    path = Path(db_path).expanduser()
    path.chmod(READ_ONLY_MODE)
    return path


def _build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for the three store-isolation commands."""
    parser = argparse.ArgumentParser(
        prog="python -m eval.usefulness.store_sandbox",
        description="Sandbox store isolation for the loci usefulness evaluation.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    fingerprint_cmd = commands.add_parser(
        "fingerprint", help="print a store fingerprint as JSON"
    )
    fingerprint_cmd.add_argument("db", type=Path, help="store file to fingerprint")

    copy_cmd = commands.add_parser(
        "copy", help="backup-API copy of a store into a sandbox directory"
    )
    copy_cmd.add_argument("--source", type=Path, required=True, help="store to copy")
    copy_cmd.add_argument(
        "--dest", type=Path, required=True, help="sandbox directory for the copy"
    )

    readonly_cmd = commands.add_parser(
        "readonly", help="freeze a sandbox store copy at mode 0444"
    )
    readonly_cmd.add_argument("db", type=Path, help="store copy to freeze")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the store-isolation CLI.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit status: 0 on success, 2 on a store error.
    """
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "fingerprint":
            payload: dict[str, Any] = {
                "db": str(args.db),
                "fingerprint": fingerprint(args.db).to_dict(),
            }
        elif args.command == "copy":
            dest = copy_live(args.source, args.dest)
            payload = {
                "source": str(args.source),
                "dest": str(dest),
                "fingerprint": fingerprint(dest).to_dict(),
            }
        else:
            payload = {"db": str(make_read_only(args.db)), "mode": "0444"}
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
