"""Redact a leaked provider key from the eval's stored artifacts (R3, G4).

The pilot's per-run homes were staged with the owner's ``auth.json`` copied
verbatim, so eight cells could quote a live Ollama Cloud key in their
transcripts.  The launcher no longer does that (:mod:`.launchers.pi` passes the
key in ``OLLAMA_API_KEY`` and stages a credential file without it), but the
artifacts of the runs that already happened still hold the value on disk.
This module rewrites them in place and counts what it changed:

* the **literal** key(s) the launcher knows — the ``key`` of every provider
  entry in the owner's ``auth.json``, plus ``OLLAMA_API_KEY`` from the
  environment when it is set;
* the **shape** of an Ollama Cloud key (32 hex characters, a dot, 24
  base62 characters), so a copy the literal list does not know — a rotated
  key, a key from another account — is caught too.

A redacted value becomes :data:`~.launchers.pi.REDACTED_MARK`.  Files are
rewritten atomically with their mode kept, and a per-class count says where the
key was: ``transcript`` (``sessions/*.jsonl``), ``output`` (``out/*``),
``credential_file`` (a run home's own ``auth.json``/``models.json``) and
``other``.  The report is counts and paths only; a value is never read back
into any output.

Rotation is the owner's step, not this module's: a redacted artifact keeps the
secret out of the repository and out of a reader's hands, but the key still
exists at the provider until it is rotated.  The report recommends the exact
command (``ollama`` has no cloud-key rotation; the key is issued and revoked in
the Ollama Cloud account settings, then the operator re-exports
``OLLAMA_API_KEY``).

CLI::

    python -m eval.usefulness.redact --dry-run
    python -m eval.usefulness.redact --root ~/.local/share/loci-eval/batches
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from eval.usefulness.launchers.pi import (
    MIN_SECRET_LEN,
    OLLAMA_KEY_PATTERN,
    PROVIDER_KEY_ENV,
    REDACTED_MARK,
)

#: Default roots: the batch store and the eval worktrees' artifact directories.
DEFAULT_ROOT = Path.home() / ".local" / "share" / "loci-eval" / "batches"

#: Files above this size are reported as skipped rather than rewritten.
MAX_REDACT_BYTES = 256 << 20

#: Path classes of the count.  A transcript is the artifact the scan reads;
#: a credential file is the copy that leaked it in the first place.
CLASS_TRANSCRIPT = "transcript"
CLASS_OUTPUT = "output"
CLASS_CREDENTIAL_FILE = "credential_file"
CLASS_OTHER = "other"

#: The credential files a run home holds (§4.2 of the plan).
CREDENTIAL_FILE_NAMES = ("auth.json", "models.json", "models-store.json")


def classify_artifact(relative: str) -> str:
    """Return the count class of one artifact path (POSIX, root-relative)."""
    parts = relative.split("/")
    if "sessions" in parts:
        return CLASS_TRANSCRIPT
    if "out" in parts:
        return CLASS_OUTPUT
    if parts and parts[-1] in CREDENTIAL_FILE_NAMES:
        return CLASS_CREDENTIAL_FILE
    return CLASS_OTHER


def key_secrets(
    agent_dir: Path | str, environ: Mapping[str, str] | None = None
) -> tuple[bytes, ...]:
    """Return the provider keys the launcher can name, as bytes.

    Args:
        agent_dir: The owner's agent directory (``~/.pi/agent``).
        environ: Environment to read ``OLLAMA_API_KEY`` from (default
            ``os.environ``).

    Returns:
        The literal keys, deduplicated; empty when none is stored.
    """
    env = os.environ if environ is None else environ
    found: list[bytes] = []

    def add(value: Any) -> None:
        if isinstance(value, str) and len(value) >= MIN_SECRET_LEN:
            raw = value.encode("utf-8")
            if raw not in found:
                found.append(raw)

    add(env.get(PROVIDER_KEY_ENV, ""))
    try:
        document: Any = json.loads(
            (Path(agent_dir) / "auth.json").read_text(encoding="utf-8")
        )
    except OSError, ValueError:
        return tuple(found)
    if not isinstance(document, Mapping):
        return tuple(found)
    for entry in document.values():
        if isinstance(entry, Mapping):
            for name in ("key", "token", "access_token"):
                add(entry.get(name))
    return tuple(found)


@dataclass(frozen=True, slots=True)
class RedactionReport:
    """What one redaction pass found and changed (counts, never values)."""

    roots: tuple[str, ...]
    scanned: int
    skipped: tuple[str, ...]
    files: tuple[str, ...]
    occurrences: int
    by_class: Mapping[str, int]
    literal_hits: int
    shape_hits: int
    applied: bool

    @property
    def files_redacted(self) -> int:
        """Return how many files held the key at all."""
        return len(self.files)

    def to_dict(self) -> dict[str, Any]:
        """Return the report as a JSON mapping."""
        return {
            "roots": list(self.roots),
            "scanned": self.scanned,
            "skipped": list(self.skipped),
            "files": list(self.files),
            "files_redacted": self.files_redacted,
            "occurrences": self.occurrences,
            "by_class": dict(self.by_class),
            "literal_hits": self.literal_hits,
            "shape_hits": self.shape_hits,
            "applied": self.applied,
        }


@dataclass
class _Tally:
    """Mutable accumulator of one pass."""

    scanned: int = 0
    skipped: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    occurrences: int = 0
    by_class: dict[str, int] = field(default_factory=dict)
    literal_hits: int = 0
    shape_hits: int = 0


def _rewrite(path: Path, data: bytes) -> None:
    """Write ``data`` over ``path`` atomically, keeping its mode."""
    mode = path.stat().st_mode
    temporary = path.with_name(f".{path.name}.redact.tmp")
    temporary.write_bytes(data)
    os.chmod(temporary, mode & 0o7777)
    os.replace(temporary, path)


def _redact_bytes(data: bytes, secrets: Sequence[bytes]) -> tuple[bytes, int, int]:
    """Return ``(data, literal_hits, shape_hits)`` with every key replaced."""
    literal_hits = 0
    for secret in secrets:
        if not secret:
            continue
        count = data.count(secret)
        if count:
            literal_hits += count
            data = data.replace(secret, REDACTED_MARK.encode("utf-8"))
    shape_hits = len(OLLAMA_KEY_PATTERN.findall(data))
    if shape_hits:
        data = OLLAMA_KEY_PATTERN.sub(REDACTED_MARK.encode("utf-8"), data)
    return data, literal_hits, shape_hits


def _iter_files(root: Path) -> Iterable[Path]:
    """Yield every regular, non-symlink file under ``root``, sorted."""
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        yield path


def redact_roots(
    roots: Iterable[Path | str],
    secrets: Sequence[bytes],
    *,
    apply: bool = True,
    max_bytes: int = MAX_REDACT_BYTES,
) -> RedactionReport:
    """Redact the key from every file under ``roots`` (in place when ``apply``).

    Args:
        roots: Directories to walk; a missing root is skipped, a file root is
            handled as one file.
        secrets: Literal key values to replace.
        apply: Write the redacted bytes back; ``False`` only counts.
        max_bytes: Files above this size are recorded as skipped.

    Returns:
        The :class:`RedactionReport`.
    """
    tally = _Tally()
    resolved_roots: list[str] = []
    for root in roots:
        base = Path(root).expanduser()
        if not base.exists():
            tally.skipped.append(f"{base} (missing root)")
            continue
        resolved_roots.append(str(base))
        targets = [base] if base.is_file() else list(_iter_files(base))
        for path in targets:
            relative = (
                path.name if base.is_file() else path.relative_to(base).as_posix()
            )
            try:
                size = path.stat().st_size
            except OSError:
                tally.skipped.append(f"{relative} (unreadable)")
                continue
            tally.scanned += 1
            if size > max_bytes:
                tally.skipped.append(f"{relative} (over {max_bytes} bytes)")
                continue
            try:
                data = path.read_bytes()
            except OSError:
                tally.skipped.append(f"{relative} (unreadable)")
                continue
            cleaned, literal_hits, shape_hits = _redact_bytes(data, secrets)
            if not literal_hits and not shape_hits:
                continue
            tally.files.append(str(path))
            tally.occurrences += literal_hits + shape_hits
            tally.literal_hits += literal_hits
            tally.shape_hits += shape_hits
            kind = classify_artifact(relative)
            tally.by_class[kind] = (
                tally.by_class.get(kind, 0) + literal_hits + shape_hits
            )
            if apply:
                _rewrite(path, cleaned)
    return RedactionReport(
        roots=tuple(resolved_roots),
        scanned=tally.scanned,
        skipped=tuple(tally.skipped),
        files=tuple(tally.files),
        occurrences=tally.occurrences,
        by_class=dict(sorted(tally.by_class.items())),
        literal_hits=tally.literal_hits,
        shape_hits=tally.shape_hits,
        applied=apply,
    )


def worktree_artifacts(
    workspace_root: Path | str, pattern: str = "eval-*"
) -> list[Path]:
    """Return the artifact directories of the eval worktrees beside a repo.

    An eval worktree keeps its rendered artifacts under
    ``eval/data/usefulness/<batch>`` and its transcripts under the batch store;
    both are searched, so a transcript copied into a report directory is
    redacted with the rest.
    """
    root = Path(workspace_root).expanduser()
    found: list[Path] = []
    for candidate in sorted(root.glob(pattern)):
        if not candidate.is_dir():
            continue
        artifacts = candidate / "eval" / "data" / "usefulness"
        if artifacts.is_dir():
            found.append(artifacts)
    return found


#: The rotation step the report carries (owner action, never automated here).
ROTATION_RECOMMENDATION = (
    "Rotate the Ollama Cloud key at the provider (owner action): sign in at "
    "ollama.com, revoke the current key in Settings > API keys, create a new "
    "one, then re-export it (`export OLLAMA_API_KEY=...`, or re-login through "
    "`pi` so auth.json holds nothing), and re-run the scan.  The `ollama` CLI "
    "has no cloud-key rotation command, so this step is not scriptable here."
)


def _build_parser() -> argparse.ArgumentParser:
    """Build the parser of the redaction CLI."""
    parser = argparse.ArgumentParser(
        prog="python -m eval.usefulness.redact",
        description="Redact a leaked provider key from stored eval artifacts (R3).",
    )
    parser.add_argument(
        "--root",
        action="append",
        type=Path,
        default=None,
        help=f"directory to redact (default {DEFAULT_ROOT}); repeatable",
    )
    parser.add_argument(
        "--agent-dir",
        type=Path,
        default=Path(
            os.environ.get("PI_CODING_AGENT_DIR", str(Path.home() / ".pi" / "agent"))
        ),
        help="agent directory whose auth.json names the key",
    )
    parser.add_argument(
        "--worktrees",
        type=Path,
        default=None,
        help="workspace root whose eval-* worktrees carry artifact directories",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="count only, change no file"
    )
    parser.add_argument("--json", action="store_true", help="print the report JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the redaction pass.

    Returns:
        0 on success, 2 on a usage error.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    roots: list[Path] = list(args.root or [DEFAULT_ROOT])
    if args.worktrees is not None:
        discovered = worktree_artifacts(args.worktrees)
        if not discovered:
            print(
                f"redact: no artifact directory under {args.worktrees}/eval-*",
                file=sys.stderr,
            )
            return 2
        roots += discovered
    secrets = key_secrets(args.agent_dir)
    if not secrets:
        print(
            "redact: no provider key found in auth.json or "
            f"{PROVIDER_KEY_ENV}; the shape scan still runs",
            file=sys.stderr,
        )
    report = redact_roots(roots, secrets, apply=not args.dry_run)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        print(
            f"redact: {report.files_redacted} file(s), "
            f"{report.occurrences} occurrence(s) "
            f"({report.literal_hits} literal, {report.shape_hits} shape) "
            f"of {report.scanned} scanned"
        )
        for kind, count in report.by_class.items():
            print(f"  {kind}: {count}")
        for path in report.files:
            print(f"  {path}")
    if not report.applied and report.files:
        print("redact: dry run, no file changed", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
