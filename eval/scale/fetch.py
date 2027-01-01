"""BEAM corpus fetch — the pinned 100K slice with a per-file SHA-256 manifest (S1).

The scale stage (§9 of ``docs/plan/2026-12-30-loci-usefulness-eval.md``) builds
its 10k and 100k tiers around the gold evidence of four public datasets, and
BEAM is the temporal/update one.  The plan pins BEAM by repository commit only,
which means a clone today cannot prove it got the bytes the plan scored, so
this module adds the missing digest manifest and makes it the fetch's own
contract:

1. :func:`expected_paths` is the fixed acquisition list — 40 files, the 20
   chats of the 100K tier with the two files the slice needs
   (``chat.json`` and ``probing_questions/probing_questions.json``).  Nothing
   else from the repository is fetched, so the slice stays at 13.9 MB.
2. :func:`fetch` downloads those files from the pinned commit
   (:data:`BEAM_REF`), refuses to keep a byte stream whose SHA-256 or size
   differs from the previous run's manifest, and writes
   :data:`MANIFEST_NAME` beside the data (``eval/data/scale/beam/``, which is
   git-ignored — the corpus is a build input, never a repository artifact).
3. :func:`verify` recomputes every digest from disk and fails on a mismatch, a
   missing file or an unlisted file under ``chats/``; a re-run of :func:`fetch`
   on an intact tree touches the network zero times and still verifies.
4. :func:`summary` is the report shape the scale build consumes: file count,
   total bytes and the manifest's digest list, so a tier record can name the
   exact corpus it was built from.

Licenses are recorded in the manifest because BEAM's code is MIT while its data
is CC BY-SA 4.0 (§5.3 of the plan), and the citation is Tavakoli et al., ICLR
2026, arXiv:2510.27246.

The live download is an opt-in step, not a test: the tests drive :func:`fetch`
through an ``httpx.MockTransport`` and never open a socket.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import httpx

#: Dataset identity, recorded in every manifest (:data:`BEAM_REF` is the pin
#: of plan §5.3 and is the repository's ``main`` head as of 2026-12-31).
BEAM_DATASET: Final = "BEAM"
BEAM_CITATION: Final = (
    "Tavakoli et al., Beyond a Million Tokens: Benchmarking and Enhancing "
    "Long-Term Memory in LLMs, ICLR 2026, arXiv:2510.27246"
)
BEAM_REPO: Final = "https://github.com/mohammadtavakoli78/BEAM"
BEAM_REF: Final = "b2da22eac88bb0874c64665f13457eb99835774a"
BEAM_CODE_LICENSE: Final = "MIT"
BEAM_DATA_LICENSE: Final = "CC BY-SA 4.0"

#: The tier this module fetches: BEAM's 128k-token tier, 20 chats.
BEAM_TIER: Final = "100K"
BEAM_CHAT_IDS: Final = tuple(str(number) for number in range(1, 21))
BEAM_CHAT_FILES: Final = (
    "chat.json",
    "probing_questions/probing_questions.json",
)

#: Manifest contract.
MANIFEST_SCHEMA: Final = "eval-scale/beam-fetch/1"
MANIFEST_NAME: Final = "manifest.json"
_SHA256_HEX_LEN: Final = 64

#: Raw-content base of the pinned repository; a commit, never a branch.
RAW_BASE: Final = "https://raw.githubusercontent.com/mohammadtavakoli78/BEAM"
FETCH_TIMEOUT_S: Final = 120.0
_CHUNK: Final = 1 << 20

_REPO_ROOT: Final = Path(__file__).resolve().parents[2]
#: Data root of the scale stage; git-ignored through ``eval/data/``.
DEFAULT_DATA_DIR: Final = _REPO_ROOT / "eval" / "data" / "scale" / "beam"


class BeamFetchError(RuntimeError):
    """The BEAM slice could not be fetched or does not match its manifest."""


class ManifestFormatError(BeamFetchError, ValueError):
    """A manifest file is not the schema this module writes."""


class ManifestMismatchError(BeamFetchError):
    """Bytes on disk (or freshly downloaded) disagree with the manifest."""


@dataclass(frozen=True, slots=True)
class FileRecord:
    """One fetched file: repository-relative path, size and SHA-256."""

    path: str
    bytes: int
    sha256: str


@dataclass(frozen=True, slots=True)
class Manifest:
    """The digest manifest of one pinned BEAM slice."""

    files: tuple[FileRecord, ...]
    ref: str = BEAM_REF
    tier: str = BEAM_TIER
    fetched_at: str = ""

    @property
    def total_bytes(self) -> int:
        """Total size of the slice in bytes."""
        return sum(record.bytes for record in self.files)

    def by_path(self) -> dict[str, FileRecord]:
        """Records keyed by repository-relative path."""
        return {record.path: record for record in self.files}

    def payload(self) -> dict[str, Any]:
        """The JSON document written to :data:`MANIFEST_NAME`."""
        return {
            "schema": MANIFEST_SCHEMA,
            "dataset": BEAM_DATASET,
            "citation": BEAM_CITATION,
            "repo": BEAM_REPO,
            "ref": self.ref,
            "tier": self.tier,
            "licenses": {"code": BEAM_CODE_LICENSE, "data": BEAM_DATA_LICENSE},
            "fetched_at": self.fetched_at,
            "totals": {"files": len(self.files), "bytes": self.total_bytes},
            "files": [
                {"path": record.path, "bytes": record.bytes, "sha256": record.sha256}
                for record in self.files
            ],
        }

    def to_json(self) -> str:
        """Serialise the manifest as indented JSON with a trailing newline."""
        return json.dumps(self.payload(), indent=2, ensure_ascii=False) + "\n"

    @classmethod
    def from_json(cls, text: str) -> Manifest:
        """Parse and validate a manifest document.

        Raises:
            ManifestFormatError: the document is not a manifest of this
                schema, a record is malformed, or the totals disagree.
        """
        try:
            document = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ManifestFormatError(f"manifest is not JSON: {exc}") from exc
        if not isinstance(document, dict):
            raise ManifestFormatError("manifest root is not an object")
        schema = document.get("schema")
        if schema != MANIFEST_SCHEMA:
            raise ManifestFormatError(
                f"manifest schema {schema!r} is not {MANIFEST_SCHEMA!r}"
            )
        ref = document.get("ref")
        if not isinstance(ref, str) or not ref:
            raise ManifestFormatError("manifest ref is missing")
        tier = document.get("tier")
        if not isinstance(tier, str) or not tier:
            raise ManifestFormatError("manifest tier is missing")
        fetched_at = document.get("fetched_at", "")
        if not isinstance(fetched_at, str):
            raise ManifestFormatError("manifest fetched_at is not a string")
        raw_files = document.get("files")
        if not isinstance(raw_files, list):
            raise ManifestFormatError("manifest files is not a list")
        records: list[FileRecord] = []
        seen: set[str] = set()
        for raw in raw_files:
            if not isinstance(raw, dict):
                raise ManifestFormatError("manifest file entry is not an object")
            path = raw.get("path")
            size = raw.get("bytes")
            digest = raw.get("sha256")
            if not isinstance(path, str) or not path.endswith(tuple(BEAM_CHAT_FILES)):
                raise ManifestFormatError(
                    f"manifest path is not a slice file: {path!r}"
                )
            if path in seen:
                raise ManifestFormatError(f"duplicate manifest path: {path!r}")
            if not isinstance(size, int) or isinstance(size, bool) or size < 0:
                raise ManifestFormatError(
                    f"manifest size is not a byte count: {size!r}"
                )
            if (
                not isinstance(digest, str)
                or len(digest) != _SHA256_HEX_LEN
                or any(char not in "0123456789abcdef" for char in digest)
            ):
                raise ManifestFormatError(f"manifest sha256 is not hex: {digest!r}")
            seen.add(path)
            records.append(FileRecord(path=path, bytes=size, sha256=digest))
        manifest = cls(files=tuple(records), ref=ref, tier=tier, fetched_at=fetched_at)
        totals = document.get("totals")
        if isinstance(totals, dict):
            expected = {"files": len(manifest.files), "bytes": manifest.total_bytes}
            for key, value in expected.items():
                if totals.get(key) != value:
                    raise ManifestFormatError(
                        f"manifest totals.{key} is {totals.get(key)!r}, not {value!r}"
                    )
        return manifest


def expected_paths(tier: str = BEAM_TIER) -> tuple[str, ...]:
    """The 40 repository-relative paths of the pinned slice."""
    return tuple(
        f"chats/{tier}/{chat_id}/{name}"
        for chat_id in BEAM_CHAT_IDS
        for name in BEAM_CHAT_FILES
    )


def source_url(path: str, ref: str = BEAM_REF) -> str:
    """Raw-content URL of one slice file at a pinned commit."""
    return f"{RAW_BASE}/{ref}/{path}"


def sha256_bytes(payload: bytes) -> str:
    """SHA-256 of a byte string, lowercase hex."""
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    """SHA-256 of a file, lowercase hex, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(_CHUNK):
            digest.update(block)
    return digest.hexdigest()


def manifest_path(data_dir: Path = DEFAULT_DATA_DIR) -> Path:
    """Where the manifest of a data directory lives."""
    return data_dir / MANIFEST_NAME


def load_manifest(path: Path) -> Manifest:
    """Read a manifest from disk.

    Raises:
        ManifestFormatError: the document fails :meth:`Manifest.from_json`.
    """
    return Manifest.from_json(path.read_text(encoding="utf-8"))


def write_manifest(path: Path, manifest: Manifest) -> None:
    """Write a manifest atomically (temporary file in the same directory)."""
    _write_atomic(path, manifest.to_json().encode("utf-8"))


def verify(data_dir: Path, manifest: Manifest) -> None:
    """Check every byte of the slice against the manifest.

    Raises:
        ManifestMismatchError: a file is missing, an unlisted file sits under
            ``chats/``, or a size or digest differs.
    """
    problems: list[str] = []
    for record in manifest.files:
        target = data_dir / record.path
        if not target.is_file():
            problems.append(f"missing: {record.path}")
            continue
        size = target.stat().st_size
        if size != record.bytes:
            problems.append(f"size: {record.path} is {size}, not {record.bytes}")
            continue
        digest = sha256_file(target)
        if digest != record.sha256:
            problems.append(f"sha256: {record.path} is {digest}, not {record.sha256}")
    listed = {record.path for record in manifest.files}
    chats = data_dir / "chats"
    if chats.is_dir():
        for extra in sorted(chats.rglob("*")):
            relative = extra.relative_to(data_dir).as_posix()
            if extra.is_file() and relative not in listed:
                problems.append(f"unlisted: {relative}")
    if problems:
        raise ManifestMismatchError("; ".join(problems))


def summary(manifest: Manifest, head: int = 5) -> dict[str, Any]:
    """Manifest summary: counts, sizes and the leading digests."""
    return {
        "dataset": BEAM_DATASET,
        "ref": manifest.ref,
        "tier": manifest.tier,
        "files": len(manifest.files),
        "bytes": manifest.total_bytes,
        "sha256_head": [record.sha256 for record in manifest.files[:head]],
    }


def fetch(
    data_dir: Path = DEFAULT_DATA_DIR,
    *,
    ref: str = BEAM_REF,
    client: httpx.Client | None = None,
    force: bool = False,
) -> Manifest:
    """Fetch the pinned slice and leave a manifest beside it.

    A file that already matches the previous manifest is kept without touching
    the network; a file that is missing, truncated or corrupted is downloaded
    again, and downloaded bytes must match the previous manifest's digest.  A
    slice fetched for the first time writes the digests it measured.

    Args:
        data_dir: destination directory (created if absent).
        ref: commit to fetch, :data:`BEAM_REF` by default.
        client: HTTP client to use; the caller keeps ownership.  A client is
            created and closed here when omitted.
        force: download every file even when it already matches.

    Raises:
        BeamFetchError: an HTTP response is not 200, a download disagrees with
            the previous manifest, or the repository ref does not exist.
        ManifestMismatchError: the previous manifest is intact but the tree is not.
    """
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    previous_path = manifest_path(root)
    previous = (
        load_manifest(previous_path) if previous_path.is_file() and not force else None
    )
    if previous is not None and previous.ref != ref:
        # A new pin is a new corpus: old digests never gate new bytes.
        previous = None
    known = previous.by_path() if previous is not None else {}
    records: list[FileRecord] = []
    owned = client is None
    http = client or httpx.Client(timeout=FETCH_TIMEOUT_S, follow_redirects=True)
    try:
        for path in expected_paths():
            target = root / path
            known_record = known.get(path)
            if (
                not force
                and known_record is not None
                and target.is_file()
                and _matches(target, known_record)
            ):
                records.append(known_record)
                continue
            payload = _download(http, path, ref)
            digest = sha256_bytes(payload)
            if known_record is not None and digest != known_record.sha256:
                raise ManifestMismatchError(
                    f"{path}: ref {ref} serves {digest}, manifest has "
                    f"{known_record.sha256}"
                )
            _write_atomic(target, payload)
            records.append(FileRecord(path=path, bytes=len(payload), sha256=digest))
    finally:
        if owned:
            http.close()
    manifest = Manifest(
        files=tuple(records),
        ref=ref,
        tier=BEAM_TIER,
        fetched_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    verify(root, manifest)
    write_manifest(previous_path, manifest)
    return manifest


def _matches(target: Path, record: FileRecord) -> bool:
    """True when a file on disk matches one manifest record by size and hash."""
    return (
        target.stat().st_size == record.bytes and sha256_file(target) == record.sha256
    )


def _download(http: httpx.Client, path: str, ref: str) -> bytes:
    """One slice file's bytes, or a :class:`BeamFetchError` naming the status."""
    url = source_url(path, ref)
    response = http.get(url)
    if response.status_code != httpx.codes.OK:
        raise BeamFetchError(
            f"{path}: {response.status_code} from {url} "
            f"(pinned ref {ref} or the file is gone)"
        )
    return response.content


def _write_atomic(target: Path, payload: bytes) -> None:
    """Replace a file with new bytes without leaving a partial file behind."""
    target.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        dir=target.parent, prefix=f".{target.name}.", delete=False
    )
    try:
        with handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        Path(handle.name).replace(target)
    except BaseException:
        Path(handle.name).unlink(missing_ok=True)
        raise


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m eval.scale.fetch`` — fetch (or verify) and print the summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--force", action="store_true", help="re-download every file")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="verify the tree against the existing manifest, no network",
    )
    args = parser.parse_args(argv)
    data_dir: Path = args.data_dir
    try:
        if args.verify_only:
            manifest = load_manifest(manifest_path(data_dir))
            verify(data_dir, manifest)
        else:
            manifest = fetch(data_dir, force=args.force)
    except BeamFetchError as exc:
        print(f"beam fetch: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary(manifest), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
