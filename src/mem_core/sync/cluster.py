"""Cluster files — the file-system layer of a cluster checkout (segment 3.7).

Three concerns, all plain file-system work on a checked-out cluster repo:

* **Bootstrap** — write ``cluster.json`` (the codec's manifest bytes,
  verbatim) and ``.gitattributes`` (which mark memory files and
  occurrence shards off limits to line-ending conversion, so git cannot
  alter them on any platform — ACTIVE.md §3.3).  A manifest that is
  already present is validated through :func:`~mem_core.sync.codec.decode_manifest`,
  so an unknown layout version raises
  :class:`~mem_core.sync.errors.ClusterLayoutVersionError`.
* **Scan** — walk the checkout for ``*.md`` files, recognise memory
  files by their header (never by name) and build an id → path index.
  A recognised file whose text no longer hashes to its id is reported
  and skipped; its bytes are never touched.
* **Apply** — carry out a plan (write, replace or remove a memory file
  or an occurrence shard) with atomic replaces.  The plan is a plain
  value object built by the push engine (segment 3.8); this module only
  validates and applies it.

Namespace rule: only paths inside the cluster namespace are ever written
— memory files under a wing (the project slug ``layout.memory_path``
produces) and ``occurrences/<observer>/<id[:2]>.jsonl`` shards.  A
README or notes the team keeps in the same repo, ``judgments/`` and
``tombstones/`` are outside the write namespace and are left alone
(ACTIVE.md §3.3).  The plan is untrusted input: every path is jailed
(absolute paths, ``..`` traversal, Windows separators and symlink
escapes are refused) and every record is encoded before anything is
written, so a rejected plan changes nothing at all.

Writes are atomic (a temporary file in the target's own directory,
flushed, fsynced, then ``os.replace``d into place) and skipped when the
file already holds the planned bytes, so re-applying the same plan
repeatedly leaves byte-identical trees and untouched mtimes.  Only a
crash can leave a ``.cluster-tmp-*`` temporary file behind (the writer
removes its own on failure); such a leftover is invisible to the scan —
it never carries a ``.md`` name — and no plan can target it, and
:meth:`ClusterFiles.apply_plan` sweeps stale leftovers before applying,
so a successful apply always leaves a tree free of them for the git
commit that follows.  The commit is the durability boundary; no clock
is ever read here, so the same plan on the same starting tree always
produces the same bytes.

This module is a **sync** class, following the ``ExchangeFile``
precedent: every method does blocking file-system work, and async
callers (the push engine, segment 3.8) wrap them with
``asyncio.to_thread``.  There are no git verbs here — the transport
owns those (``ClusterTransport``); ``GitClusterTransport`` stops at
checkout and fast-forward.
"""

from __future__ import annotations

import contextlib
import enum
import logging
import os
import re
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mem_core.sync import codec, layout
from mem_core.sync.errors import ClusterError, ClusterFormatError

_LOG = logging.getLogger(__name__)

#: Name of the cluster manifest at the checkout root.
MANIFEST_NAME = "cluster.json"

#: Name of the git attribute file at the checkout root.
GITATTRIBUTES_NAME = ".gitattributes"

#: The ``.gitattributes`` bytes, written verbatim at bootstrap.  Memory
#: files (``*.md``) and occurrence shards (``*.jsonl``) both carry
#: exact, line-ending-sensitive bytes, so both are marked ``-text``:
#: git must not convert them on any platform (ACTIVE.md §3.3).  The
#: text is fixed here — it is written once and never rewritten.
GITATTRIBUTES_BYTES = (
    b"# mem-core cluster: these files carry exact bytes; git must never\n"
    b"# convert line endings on any platform (ACTIVE.md section 3.3).\n"
    b"*.md -text\n"
    b"*.jsonl -text\n"
)

_OCCURRENCES_DIR = "occurrences"
"""Root directory of the per-observer occurrence shards."""

_MEMORY_ID_PATTERN = re.compile(r"[0-9a-f]{64}")
"""The id rule: a sha256 hex digest — 64 lowercase hex characters."""

_TEMP_FILE_PREFIX = ".cluster-tmp-"
"""Prefix of the atomic writer's temporary files (see
:meth:`ClusterFiles._atomic_write` and :meth:`ClusterFiles._sweep_temp_files`)."""

_MEMORY_PATH_SEGMENTS = 5
"""``wing/hall/room/drawer/file.md`` — what :func:`layout.memory_path`
produces, and the only shape a memory-file path may take here."""


class ClusterAction(enum.StrEnum):
    """What a plan change does to its target file.

    ``WRITE`` and ``REPLACE`` differ only in intent — the target exists
    or does not — because the application is an idempotent atomic
    replace that skips files already holding the planned bytes.
    ``REMOVE`` deletes the file and is a no-op when it is absent.
    """

    WRITE = "write"
    REPLACE = "replace"
    REMOVE = "remove"


@dataclass(frozen=True, slots=True)
class MemoryFileChange:
    """One planned change to a memory file.

    Attributes:
        action: write, replace or remove.
        path: the cluster-relative POSIX path of the file, in the shape
            :func:`~mem_core.sync.layout.memory_path` produces
            (``wing/hall/room/drawer/file.md``).  The builder (3.8)
            decides where the memory lives; this module only validates.
        record: the exchange memory record, encoded through
            :func:`~mem_core.sync.codec.encode_memory_file`.  Required
            for write and replace; ignored for remove.
        category: the creator-supplied cluster category for the header.
        subcategory: the creator-supplied cluster sub-category.
    """

    action: ClusterAction
    path: str
    record: Mapping[str, Any] | None = None
    category: str | None = None
    subcategory: str | None = None


@dataclass(frozen=True, slots=True)
class OccurrenceShardChange:
    """One planned change to an occurrence shard.

    The shard path is derived, never supplied: ``occurrences/<observer>/``
    plus :func:`~mem_core.sync.codec.occurrence_shard_name` of
    ``memory_id``.

    Attributes:
        action: write, replace or remove.
        observer: the observer's directory name under ``occurrences/``;
            must be exactly one plain slug segment (what
            :func:`~mem_core.sync.layout.slugify` produces unchanged).
        memory_id: the id whose first two characters name the shard;
            must be 64 lowercase hex characters (the sha256 id rule).
            Both are validated before the shard path is derived.
        lines: pre-encoded occurrence lines (no trailing newlines, as
            :func:`~mem_core.sync.codec.encode_occurrence_line` returns
            them), joined with ``\\n`` and ended with exactly one final
            newline.  Required for write and replace; ignored for remove.
    """

    action: ClusterAction
    observer: str
    memory_id: str
    lines: tuple[str, ...] = ()


#: The plain value object a plan is made of.  Building plans — reading
#: the outbox, detecting missing memories — is segment 3.8's job; this
#: module only validates and applies them.
PlanChange = MemoryFileChange | OccurrenceShardChange


@dataclass(frozen=True, slots=True)
class ApplyResult:
    """What applying a plan did.  Cluster-relative paths only, never
    file content.

    Attributes:
        written: paths whose bytes were (re)placed.
        skipped: changes that were no-ops — the file already held the
            planned bytes, or a remove found nothing to delete.
        removed: paths that were deleted.
        swept: stale ``.cluster-tmp-*`` crash leftovers removed from the
            checkout before the plan was applied (paths only).
    """

    written: tuple[str, ...] = ()
    skipped: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    swept: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ClusterIndex:
    """The id → path index built by one :meth:`ClusterFiles.scan`.

    Attributes:
        by_id: memory id → cluster-relative POSIX path, in sorted path
            order (deterministic; on a duplicate id the later path
            wins and a warning is logged).
        skipped: paths of files recognised as memory files that failed
            to decode (a hand-edited text, say) — reported, never
            imported, never touched.
    """

    by_id: dict[str, str]
    skipped: tuple[str, ...]


def _check_relative_path(rel: str) -> None:
    """Refuse anything that is not a plain relative POSIX path.

    Absolute paths, ``.``/``..``/empty segments, backslashes, drive-letter
    colons and empty paths are all rejected.  The plan is untrusted
    input (AGENT.md invariant 7): the jail applies before any write.
    """
    if not rel or rel.startswith("/") or "\\" in rel or ":" in rel:
        raise ClusterFormatError(f"plan path is not a plain relative path: {rel!r}")
    for part in rel.split("/"):
        if part in (".", "..", ""):
            raise ClusterFormatError(f"plan path escapes the checkout: {rel!r}")


def _check_observer(observer: str) -> None:
    """Refuse anything that is not one plain slug segment.

    The observer names the directory under ``occurrences/`` and must be
    exactly what :func:`~mem_core.sync.layout.slugify` produces
    unchanged: non-empty, lowercase, filesystem-safe, within the
    segment cap and never a Windows reserved name.  Uppercase, spaces,
    punctuation, separators, doubled or trailing hyphens and emptiness
    are all rejected before the shard path is derived.
    """
    if not observer or layout.slugify(observer) != observer:
        raise ClusterFormatError(f"observer is not a plain slug segment: {observer!r}")


def _check_memory_id(memory_id: str) -> None:
    """Refuse anything that is not 64 lowercase hex characters.

    The shard path derives from ``memory_id[:2]``, so the id must
    carry the documented sha256 shape — nothing else may name a shard.
    """
    if not _MEMORY_ID_PATTERN.fullmatch(memory_id):
        raise ClusterFormatError(
            f"memory_id is not 64 lowercase hex characters: {memory_id!r}"
        )


def _memory_file_bytes(change: MemoryFileChange) -> bytes:
    """Encode the bytes a memory-file change plans to write."""
    if change.record is None:
        raise ClusterFormatError(f"memory change for {change.path!r} carries no record")
    return codec.encode_memory_file(
        change.record, category=change.category, subcategory=change.subcategory
    )


def _occurrence_shard_bytes(change: OccurrenceShardChange) -> bytes:
    """Assemble one occurrence shard: lines joined with ``\\n`` plus one
    final newline."""
    if not change.lines:
        raise ClusterFormatError(
            f"occurrence shard change for memory {change.memory_id!r} has no lines; "
            "use a remove instead"
        )
    return ("\n".join(change.lines) + "\n").encode("utf-8")


def _prepare(change: PlanChange) -> tuple[str, bytes | None]:
    """Validate one change and compute its planned bytes.

    Returns the jail-checked cluster-relative path and the bytes to
    write, or ``None`` for a remove.  Raises before any mutation when
    the path is outside the namespace or the change is incomplete.
    """
    if isinstance(change, MemoryFileChange):
        rel = change.path
        _check_relative_path(rel)
        parts = rel.split("/")
        if len(parts) != _MEMORY_PATH_SEGMENTS or not parts[-1].endswith(".md"):
            raise ClusterFormatError(
                f"plan path is outside the cluster namespace: {rel!r}"
            )
        data = (
            None
            if change.action is ClusterAction.REMOVE
            else _memory_file_bytes(change)
        )
        return rel, data
    if isinstance(change, OccurrenceShardChange):
        _check_memory_id(change.memory_id)
        _check_observer(change.observer)
        shard_name = codec.occurrence_shard_name(change.memory_id)
        rel = f"{_OCCURRENCES_DIR}/{change.observer}/{shard_name}"
        # The slug and hex checks above guarantee the derived path is
        # inside the namespace; the path jail stays as a backstop.
        _check_relative_path(rel)
        data = (
            None
            if change.action is ClusterAction.REMOVE
            else _occurrence_shard_bytes(change)
        )
        return rel, data
    raise ClusterFormatError(f"unknown plan change: {change!r}")


@dataclass(frozen=True, slots=True)
class _Staged:
    """A validated, fully prepared change: path, planned bytes, action."""

    rel: str
    data: bytes | None
    action: ClusterAction


class ClusterFiles:
    """The file-system layer of one cluster checkout.

    Sync class (see the module docstring): async callers wrap these
    methods with ``asyncio.to_thread``.  No git verbs — the transport
    owns checkout, fetch and push.
    """

    def __init__(self, checkout: Path) -> None:
        """Bind to a cluster checkout directory.

        Args:
            checkout: the directory the transport cloned or fast-forwards.
        """
        self._root = Path(checkout)

    # -- bootstrap ----------------------------------------------------------

    def bootstrap(self) -> None:
        """Write ``cluster.json`` and ``.gitattributes`` when needed.

        ``cluster.json`` holds :func:`codec.encode_manifest` bytes
        verbatim.  A manifest already present is validated through
        :func:`codec.decode_manifest` first, so an unknown layout
        version raises :class:`~mem_core.sync.errors.ClusterLayoutVersionError`
        and nothing is written.  Files that already hold the planned
        bytes are not rewritten (mtimes survive a repeated bootstrap).
        """
        if not self._root.is_dir():
            raise ClusterError(f"cluster checkout {self._root} does not exist")
        manifest_path = self._root / MANIFEST_NAME
        if manifest_path.is_file():
            codec.decode_manifest(manifest_path.read_bytes())
        self._write_if_changed(manifest_path, codec.encode_manifest())
        self._write_if_changed(self._root / GITATTRIBUTES_NAME, GITATTRIBUTES_BYTES)

    # -- scan ----------------------------------------------------------------

    def scan(self) -> ClusterIndex:
        """Build the id → path index over the checkout.

        Walks every ``*.md`` file (the ``.git`` directory is pruned),
        in sorted order for determinism.  Recognition is by header,
        never by file name (:func:`codec.is_memory_file`), so READMEs
        and notes are never mistaken for memories.  A recognised file
        that fails to decode — the text no longer hashes to the id, or
        the file is malformed — is logged (path and error only, never
        content) and listed in :attr:`ClusterIndex.skipped`; its bytes
        are never touched.
        """
        by_id: dict[str, str] = {}
        skipped: list[str] = []
        for path in sorted(self._iter_markdown_files()):
            rel = path.relative_to(self._root).as_posix()
            try:
                data = path.read_bytes()
            except OSError as exc:
                _LOG.warning("cannot read %s: %s", rel, exc)
                skipped.append(rel)
                continue
            if not codec.is_memory_file(data):
                continue
            try:
                decoded = codec.decode_memory_file(data)
            except ClusterError as exc:
                _LOG.warning("skipping malformed memory file %s: %s", rel, exc)
                skipped.append(rel)
                continue
            previous = by_id.get(decoded.memory_id)
            if previous is not None:
                _LOG.warning(
                    "duplicate memory id %s at %s and %s; keeping the latter",
                    decoded.memory_id,
                    previous,
                    rel,
                )
            by_id[decoded.memory_id] = rel
        return ClusterIndex(by_id=by_id, skipped=tuple(skipped))

    # -- plan application ----------------------------------------------------

    def apply_plan(self, plan: Iterable[PlanChange]) -> ApplyResult:
        """Apply a plan to the checkout with atomic replaces.

        Every change is validated, jailed and encoded before anything
        is written: a plan holding an out-of-namespace path, an unknown
        manifest shape or an invalid record changes nothing at all.
        Files that already hold the planned bytes are not rewritten —
        the same plan applied twice leaves byte-identical trees and
        untouched mtimes.  Stale ``.cluster-tmp-*`` crash leftovers are
        swept from the checkout before the plan is applied, so a
        successful apply always leaves a tree free of them for the git
        commit that follows.  Returns an :class:`ApplyResult` of
        cluster-relative paths (never content).
        """
        swept = self._sweep_temp_files()
        staged = [_Staged(*(_prepare(change)), change.action) for change in plan]
        resolved = [self._jail(item.rel) for item in staged]
        written: list[str] = []
        skipped: list[str] = []
        removed: list[str] = []
        for item, target in zip(staged, resolved, strict=True):
            if item.action is ClusterAction.REMOVE:
                if target.is_file():
                    os.unlink(target)
                    removed.append(item.rel)
                    _LOG.debug("removed %s", item.rel)
                else:
                    skipped.append(item.rel)
                continue
            assert item.data is not None  # guaranteed by _prepare
            if target.is_file() and target.read_bytes() == item.data:
                skipped.append(item.rel)
                continue
            self._atomic_write(target, item.data)
            written.append(item.rel)
            _LOG.debug("wrote %s", item.rel)
        return ApplyResult(tuple(written), tuple(skipped), tuple(removed), swept)

    # -- internals -----------------------------------------------------------

    def _iter_markdown_files(self) -> Iterator[Path]:
        """Yield every ``*.md`` file under the checkout, ``.git`` pruned."""
        for dir_path, dir_names, file_names in os.walk(self._root):
            dir_names[:] = [name for name in dir_names if name != ".git"]
            for name in file_names:
                if name.endswith(".md"):
                    yield Path(dir_path) / name

    def _sweep_temp_files(self) -> tuple[str, ...]:
        """Delete ``.cluster-tmp-*`` crash leftovers under the checkout.

        The atomic writer names its temporary files with the
        :data:`_TEMP_FILE_PREFIX` and removes its own on failure, so
        only a crash (or a kill) can leave one behind.  A leftover is
        invisible to :meth:`scan` — it never carries a ``.md`` name and
        so is never indexed — and no plan can ever target one (the
        namespace jail refuses those names), but sweeping here
        guarantees a successful apply leaves none for the commit that
        follows.  Returns the swept paths, cluster-relative.
        """
        swept: list[str] = []
        for dir_path, dir_names, file_names in os.walk(self._root):
            dir_names[:] = [name for name in dir_names if name != ".git"]
            for name in file_names:
                if not name.startswith(_TEMP_FILE_PREFIX):
                    continue
                path = Path(dir_path) / name
                rel = path.relative_to(self._root).as_posix()
                try:
                    path.unlink()
                except OSError as exc:
                    _LOG.warning("cannot sweep temp file %s: %s", rel, exc)
                    continue
                swept.append(rel)
                _LOG.debug("swept %s", rel)
        return tuple(swept)

    def _jail(self, rel: str) -> Path:
        """Resolve a validated relative path under the checkout root.

        The resolved path must stay inside the resolved root: a symlink
        anywhere along the way that points out of the checkout is
        refused.  ``os.path.realpath`` handles missing trailing
        components, so this works for files that do not exist yet.
        """
        root = self._root.resolve()
        target = Path(os.path.realpath(root / rel))
        if not target.is_relative_to(root):
            raise ClusterFormatError(f"plan path escapes the checkout: {rel!r}")
        return target

    def _write_if_changed(self, path: Path, data: bytes) -> bool:
        """Write ``data`` atomically unless the file already matches.

        Returns whether the file was written.
        """
        try:
            if path.read_bytes() == data:
                return False
        except FileNotFoundError:
            pass
        self._atomic_write(path, data)
        return True

    @staticmethod
    def _atomic_write(path: Path, data: bytes) -> None:
        """Replace ``path`` with ``data`` atomically.

        The bytes go to a temporary file in the target's own directory,
        are flushed and fsynced, then moved into place with
        ``os.replace`` — atomic within a filesystem, and it also works
        on Windows where ``os.rename`` fails if the destination exists
        (AGENT.md invariant 6).  A crash between the temporary write
        and the replace can leave a ``.cluster-tmp-`` file behind; the
        scan never indexes such a leftover (no ``.md`` name) and the
        next :meth:`ClusterFiles.apply_plan` sweeps it.
        """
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
