"""Launch one headless ``pi`` run inside its per-run sandbox.

Segment B4 of the usefulness evaluation (plan
``docs/plan/2026-12-30-loci-usefulness-eval.md`` §4.2-§4.4, §4.5 launch
path L1, §6 seams S1-S3/S5, §7 steps 2-6, §10 row B4; appendix
``docs/plan/container.md``).  One call to :func:`run_cell` produces one
real transcript and one ``run.json``:

* :func:`prepare` stages the run directory of §4.2 outside every checkout:
  the working directory ``cwd/<slug>/`` (empty for M and P tasks, the pinned
  read-only checkout for C), the per-run agent home ``home/``
  (``settings.json`` with the run's model and ``extensions: []``; the three
  copied files ``auth.json``, ``models.json`` and ``models-store.json``; the
  provider package; ``mcp.json`` with exactly one ``loci`` server for ON
  only), the per-run ``sandbox-home/``, the loci hook state directory, the
  session directory and ``out/``.

Store isolation (strategy review 2026-12-31, G1).  The run's store copy made
through B1's backup API (:mod:`eval.usefulness.store_sandbox`) sits **beside**
the run directory (``<run>-store``), never inside it, because the run
directory is the container's one writable mount and the pilot's agents opened
``/run/store/mem-core.db`` with ``sqlite3`` over ``bash``.  The loci MCP
server — and with it the briefing hook's private client — reaches the store
through a launcher-side endpoint (``python -m eval.usefulness.loci_endpoint
serve``) that speaks the server's stdio on a Unix socket; the sandbox starts a
stdio bridge in place of ``loci`` and can only ever hold that socket, never a
path into the store.  OFF and FILES cells stage no store at all.
* :func:`launch` starts the store endpoint, then the sandbox — preferred:
  one run container from ``eval-container.sh run RUN_DIR`` (B0), fallback
  ``bwrap``, else nothing (labeled unenforced) — takes the pre-launch
  manifest, the credential scan and the expected-file check, runs the §4.3
  command, and performs the post-run invariance checks of §4.4 with B1's
  fingerprint guard and B3's transcript parser.  The container gets one
  extra read-only bind (the endpoint's directory: bridge script and socket,
  no database) and, for an ON cell, a probe that proves it can reach the
  endpoint; without that probe the endpoint's seam would fail silently.
* :func:`run_cell` is both steps; :func:`run_probe` is the one-way
  isolation probe of §4.4 item 4 and records its evidence in
  ``out/probe.txt``.

Violations carry a class (strategy review 2026-12-31, G1/G3): a hard code
(``store_access``, ``store_written``, ``workspace_changed``,
``credential_in_output``) excludes the cell from every paired statistic,
while a soft code (``path_outside_sandbox`` on a container-image path,
``agent_home_access`` on the run's own ``/run/home``) labels it.  Paths are
classified against the container rootfs (``/``, ``/home`` and ``/usr`` are
image paths), not against host paths.

Every time the launcher reports is labeled with what it measured.
``launch_wall_clock_s`` is host-side wall-clock around the whole launch
(container exec, extension and MCP server start, model latency included)
and is comparable only among serialized rows, so ``concurrency`` is
recorded beside it; the agent's own wall-clock is B3's ``wall_clock_s`` with
its ``wall_clock_source``.

``run.json`` (``out/run.json``) carries: ``run`` (ids, condition, arm),
``isolation`` (mode, label, image digest or bound paths, mounts, egress
label), ``env_delta`` and ``sandbox_env`` (what the launch added), the
``command``, ``launch`` (exit, caps, wall-clock, concurrency), ``record``
(B3's ``RunRecord``), ``pre_launch`` and ``post_run`` (manifests, credential
scans, expected files, store fingerprints, path scan, git state),
``violations``, ``marks`` and ``valid``.

The module is import-safe (no network, no podman at import) and its CLI
runs one cell or the probe for evidence::

    python -m eval.usefulness.launchers.pi run --model ollama-cloud/glm-5.4 \\
        --task smoke-0 --condition off --prompt "Reply with exactly one word: PONG"
    python -m eval.usefulness.launchers.pi probe --model ollama-cloud/glm-5.4
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

from eval.usefulness.loci_endpoint import (
    EVENT_METHOD as ENDPOINT_EVENT_METHOD,
)
from eval.usefulness.loci_endpoint import (
    EVENT_OPEN as ENDPOINT_EVENT_OPEN,
)
from eval.usefulness.loci_endpoint import (
    LEDGER_NAME as ENDPOINT_LEDGER_NAME,
)
from eval.usefulness.loci_endpoint import (
    MAX_CHILDREN as ENDPOINT_MAX_CHILDREN,
)
from eval.usefulness.loci_endpoint import (
    METHODS_RECORDED as ENDPOINT_METHODS_RECORDED,
)
from eval.usefulness.loci_endpoint import (
    NOTIFICATION_PREFIX as ENDPOINT_NOTIFICATION_PREFIX,
)
from eval.usefulness.loci_endpoint import (
    REFUSED_CONNECTION as ENDPOINT_REFUSED_CONNECTION,
)
from eval.usefulness.loci_endpoint import (
    REFUSED_DB as ENDPOINT_REFUSED_DB,
)
from eval.usefulness.loci_endpoint import (
    REFUSED_LEDGER as ENDPOINT_REFUSED_LEDGER,
)
from eval.usefulness.loci_endpoint import (
    SOCKET_MODE as ENDPOINT_SOCKET_MODE,
)
from eval.usefulness.loci_endpoint import connect as loci_endpoint_connect
from eval.usefulness.store_sandbox import (
    Fingerprint,
    copy_live,
    fingerprint,
    make_read_only,
    store_write_detected,
)
from eval.usefulness.transcript import (
    RunRecord,
    TranscriptError,
    load_entries,
    parse_transcript,
)

_LOG = logging.getLogger(__name__)

#: ``run.json`` schema marker.
SCHEMA = "eval-usefulness/run/1"

#: Conditions of §1.  ``files`` launches like ``off`` and expects ``history/``.
CONDITIONS = ("off", "files", "on")

#: Arms of the ON condition (§1).
ARMS = ("on-brief", "on-recall", "on-write")
"""ON arms: the extension briefing, no extension, and the write phase's
source session (briefing plus model-backed extraction, plan §5.8).  The third
arm is the only one whose store is writable and the only one that allows
``loci_save``; every other cell keeps the read-only store and the two-tool
memory allowlist (W1)."""

MEMORY_WRITE_TOOLS = ("mcp__loci__loci_save",)
"""The tool the write arm adds (§5.8 step 1: the save tool exists only there)."""

WRITE_HOOKS = "all"
"""``LOCI_MEMORY_HOOKS`` of a write cell: briefing and extraction (seam S5)."""

#: Credential files and the provider's persisted catalog copied into every
#: per-run home (§4.2 "Credential access", appendix container.md §5.1).
CREDENTIAL_FILES = ("auth.json", "models.json", "models-store.json")

#: Run-relative paths where credential material may exist: the copied
#: credential files and nothing else.
CREDENTIAL_ALLOW = frozenset(f"home/{name}" for name in CREDENTIAL_FILES)


#: ``LOCI_MEMORY_PROJECT_DENY`` of §4.2: the eval branch and every real
#: project slug known at design time; a batch adds the slugs its snapshot holds.
DEFAULT_PROJECT_DENY = ("loci-eval-design", "mem-core", "loci", "github-pages")

#: One thinking level per model, identical across arms (§7 step 1).
DEFAULT_THINKING = "medium"

#: Caps of §7 step 6: completions and wall-clock, plus the grace a run that
#: reached the completion cap gets to finish on its own.
DEFAULT_MAX_COMPLETIONS = 20
DEFAULT_TIMEOUT_S = 600.0
CAP_GRACE_S = 5.0

#: Run directory layout of §4.2.
CWD_NAME = "cwd"
HOME_NAME = "home"
SANDBOX_HOME_NAME = "sandbox-home"
STORE_NAME = "store"
#: File name of a run store inside its directory (the loci tool's default db).
STORE_DB_NAME = "mem-core.db"
STATE_NAME = "state/pi-hooks"
STATE_ZONE = "state"
SESSIONS_NAME = "sessions"
OUT_NAME = "out"
HISTORY_NAME = "history"
CHECKOUT_NAME = "checkout"
#: Run-relative mount target of the store endpoint (G1): a read-only bind of a
#: directory holding the bridge script and the socket, never the store.
ENDPOINT_NAME = "loci"
#: Bridge script and socket inside that directory.
ENDPOINT_MODULE_NAME = "loci_endpoint.py"
ENDPOINT_SOCKET_NAME = "loci.sock"
#: Mode of the endpoint child's private home (R1 fix2, N1): the launcher alone
#: may read or write it, so no settings file can appear there behind the
#: endpoint's back.
ENDPOINT_HOME_MODE = 0o700

#: Clients the endpoint serves in one cell before a connection stops being one
#: of the expected ones (R1 fix2, N4): pi's MCP client, the briefing extension's
#: client, one respawn each, and the launcher's reachability probe — the probe
#: sends no line, so it costs no child, and it is the fifth connection.
ENDPOINT_EXPECTED_CONNECTIONS = 5

#: Seconds to wait for the store endpoint to accept its first connection.
ENDPOINT_READY_S = 20.0


class EndpointError(RuntimeError):
    """The store endpoint (G1) could not be started or reached."""


EMPTY_HOME_DIRS = ("skills", "extensions", "prompts", "agents")
#: Files the loci server may create beside the store copy: SQLite sidecars
#: and mem_core's migration lock.  Writes are judged by B1's fingerprint
#: (database sha256 and WAL size), never by their presence.
STORE_SIDECARS = ("-wal", "-shm", ".migration.lock")
XDG_DIRS = (".config", ".local/share", ".cache", ".local/state")

#: Mode of the FILES arm's history files: readable, never rewritten.
HISTORY_FILE_MODE = 0o444

#: Mode of the C arm's pinned checkout: readable, never rewritten (G2).  The
#: directories are read-only too, so the export cannot be added to or pruned
#: (review R1/R2 F5b; the workspace drift check stays the outer guard).
CHECKOUT_FILE_MODE = 0o444
CHECKOUT_DIR_MODE = 0o555

#: Where the run directory is mounted inside the container (B0 recipe).
CONTAINER_ROOT = PurePosixPath("/run")

#: Where the store endpoint's directory (bridge script and socket, never the
#: store) is mounted inside the container (G1).
CONTAINER_ENDPOINT = PurePosixPath("/run") / ENDPOINT_NAME

#: Image facts of the B0 recipe (Containerfile ENV and seed).
CONTAINER_LOCUS = "/usr/local/bin/loci"
CONTAINER_PYTHON = "/usr/local/bin/python3"
CONTAINER_EXTENSION_DIR = "/opt/src/loci/extensions/orca-loci-memory"
PROVIDER_PACKAGE = "npm/node_modules/pi-ollama-cloud"

#: Run-relative prefixes where credential *key names* may appear without a
#: credential: the provider package's source, a pinned image seed that
#: reads its key from the environment by name.  Credential values and
#: token-shaped strings are hits everywhere.
KEY_NAME_ALLOW_PREFIXES = (f"home/{PROVIDER_PACKAGE}/",)

#: Run zones whose key-*name* hits are material, not a leaked credential: the
#: run's store copy holds memory content (a memory may well discuss
#: ``api_key``), and ``out``/``sessions`` hold the transcript of an agent that
#: quotes it.  Credential *values* and token-shaped strings still fail the
#: scan in those zones and everywhere else (B5 finding: the B2 corpus holds a
#: memory about a config key, which refused every ON launch).
KEY_NAME_ALLOW_ZONES = (*KEY_NAME_ALLOW_PREFIXES, "store/", "out/", "sessions/")
EMBED_PRESET = "lemonade-embed"

#: How the run container reaches the host's Lemonade embedder: podman's
#: host-gateway address (the container's loopback is its own), set through the
#: preset's exact (hyphenated) settings key — the plain upper-case override
#: creates a different key and fails validation (verified in the image).
LEMONADE_HOST_URL = "http://127.0.0.1:13305"
LEMONADE_CONTAINER_URL = "http://host.containers.internal:13305"
LEMONADE_BASE_URL_ENV = "DYNACONF_PRESETS__lemonade-embed__BASE_URL"

#: Tool allowlists (§4.3, §4.5, §8 rule 3): no write tool exists in a run.
OFF_TOOLS = ("read", "bash")
MEMORY_TOOLS = (
    "mcp__loci__loci_recall",
    "mcp__loci__loci_fetch",
    "mcp__loci__loci_status",
)

#: The agent home whitelist of §4.2: what the driver stages plus the package
#: the image seeds; ``mcp.json`` is allowed for ON only.
HOME_TOP_LEVEL = frozenset(
    {"settings.json", *CREDENTIAL_FILES, "npm", *EMPTY_HOME_DIRS, "mcp.json"}
)

#: ``settings.json`` keys pi may rewrite during a run (bookkeeping, not
#: configuration); a change limited to these is not a home change.
SETTINGS_BOOKKEEPING_KEYS = frozenset(
    {"lastChangelogVersion", "extensionChangelogVersions", "changelogVersion"}
)

#: pi startup network switches: no catalog refresh and no version check,
#: so a run's own egress is the model provider (the network layer itself
#: stays unrestricted until an allowlist is verified).
PI_OFFLINE_ENV = {"PI_OFFLINE": "1", "PI_SKIP_VERSION_CHECK": "1"}

#: The variable ``pi-ollama-cloud`` resolves its key from (``index.ts``
#: registers the provider with ``apiKey: "$OLLAMA_API_KEY"``).  R3 does **not**
#: put the key here: a run's own environment is readable from its ``bash`` tool
#: (the R3 smoke cell dumped ``env`` and the key reached the transcript).
#: Two delivery paths were tried and both were rejected by measurement:
#:
#: * ``OLLAMA_API_KEY`` in the run's environment: the agent's ``bash`` tool
#:   inherits it and one ``env`` echoed it (smoke cell r3-smoke, invalid);
#: * a launcher-side auth proxy: correct in principle, but ``pi-ollama-cloud``
#:   registers its provider from its own catalog, and that registration outranks
#:   a ``models.json`` provider of the same id, so the run could not be pointed
#:   at the proxy without dropping the package (smoke cells r3-smoke3..5).
#:
#: The owner's decision (2026-12-31) is the third path, and the one this module
#: implements: the run's key lives only in the per-run home's ``auth.json``,
#: which the R1 fix2 confinement keeps launcher-owned and out of every checkout,
#: and the post-run scan stays HARD on the key value and the key shape, so a
#: cell that echoes it is excluded by ``credential_in_output`` instead of
#: silently publishing a live credential.  Rotation stays the owner's step.
PROVIDER_KEY_ENV = "OLLAMA_API_KEY"

#: Ollama Cloud key shape: 32 lower-case hex characters, a dot, 24 base62
#: characters (57 characters in all).  A key copied into a transcript is a
#: token hit, so the scan stays hard on the shape as well as on the literal
#: value the launcher knows.
OLLAMA_KEY_PATTERN = re.compile(rb"\b[0-9a-f]{32}\.[A-Za-z0-9]{24}\b")

#: The provider whose stored credential is replaced by the environment (R3).
KEY_PROVIDER = "ollama-cloud"

#: What a redacted credential value is replaced with, in artifacts and in the
#: rendered report.  Never a real key, never a partial one.
REDACTED_MARK = "[REDACTED-OLLAMA-KEY]"

#: Credential key names and token shapes the scan looks for (§4.4 item 2,
#: §7 step 10, §8 rule 9).  Values found are never recorded.
CREDENTIAL_KEY_NAMES = (
    "OLLAMA_API_KEY",
    "OLLAMA_CLOUD_API_KEY",
    "api_key",
    "apiKey",
    "Authorization: Bearer",
)
TOKEN_PATTERNS: tuple[tuple[str, re.Pattern[bytes]], ...] = (
    ("bearer_token", re.compile(rb"Bearer\s+[A-Za-z0-9._~+/=-]{16,}")),
    ("sk_token", re.compile(rb"\bsk-[A-Za-z0-9_-]{20,}")),
    ("github_token", re.compile(rb"\bgh[pousr]_[A-Za-z0-9]{30,}")),
    ("aws_access_key", re.compile(rb"\bAKIA[0-9A-Z]{16}\b")),
    (
        "jwt",
        re.compile(rb"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
    ),
    ("ollama_api_key", OLLAMA_KEY_PATTERN),
)
SECRET_KEY_HINTS = ("key", "token", "secret", "password")
MIN_SECRET_LEN = 12

#: Files above this size are recorded as unscanned rather than read.
MAX_SCAN_BYTES = 256 << 20

#: Path classes of the transcript path scan (§4.4 item 5).
PATH_SANDBOX = "sandbox"
PATH_STORE = "store"
PATH_HOME = "home"
PATH_SCRATCH = "scratch"
PATH_SYSTEM = "system"
PATH_IMAGE = "image"
PATH_OUTSIDE = "outside"

#: Container- or process-local scratch: never the owner's files.
SCRATCH_PREFIXES = ("/tmp", "/dev", "/proc", "/sys")
#: The store endpoint's directory (G1/R1 fix1): the one surface a sandboxed
#: client can reach, holding the bridge script and the socket, never the
#: database.  A token into it is counted as its own class (the R1/R2 review
#: called it a "store channel the scan cannot see"; every call through it is
#: now recorded launcher-side, and the class makes the reach visible).
PATH_ENDPOINT = "endpoint"

#: System prefixes that hold no personal files on this host class.
SYSTEM_PREFIXES = ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/opt", "/var")

#: Violation codes: each one marks the run invalid (a protocol violation).
VIOLATION_OUTSIDE = "path_outside_sandbox"
VIOLATION_STORE_ACCESS = "store_access"
VIOLATION_HOME_ACCESS = "agent_home_access"
VIOLATION_WORKSPACE = "workspace_changed"
VIOLATION_HOME = "agent_home_changed"
VIOLATION_STORE_WRITE = "store_written"
VIOLATION_CREDENTIAL = "credential_in_output"
VIOLATION_SCAN = "credential_scan_hit"
VIOLATION_FILES = "unexpected_files"
VIOLATION_GIT = "run_dir_inside_git"
VIOLATION_TRANSCRIPT = "transcript_unreadable"
VIOLATION_EVENTS = "events_incomplete"
VIOLATION_SANDBOX = "sandbox_failed"
VIOLATION_REFUSED = "launch_refused"
#: Endpoint accounting (R1 fix2): a client that is not one of the run's MCP
#: clients, a mem-core settings file planted in the agent's writable home, and
#: a call the endpoint could not record (and therefore refused).
VIOLATION_ENDPOINT_DIRECT_CLIENT = "endpoint_direct_client"
VIOLATION_ENDPOINT_SETTINGS = "endpoint_settings_probe"
VIOLATION_ENDPOINT_LEDGER = "endpoint_ledger_unavailable"

#: Violation classes of the R0 rescan (strategy review 2026-12-31, G1/G3).
#: A hard code excludes the cell from every paired statistic, McNemar count,
#: arm mean and cost row; a soft code labels the cell and never excludes it,
#: because it names a container-image path rather than a host leak.
VIOLATION_CLASS_HARD = "hard"
VIOLATION_CLASS_SOFT = "soft"
VIOLATION_CLASS_OTHER = "other"

#: Hard codes: the store, the workspace, a credential echo — nothing that a
#: correct answer could be measured through, so the cell leaves the statistics.
HARD_VIOLATION_CODES: frozenset[str] = frozenset(
    {
        VIOLATION_STORE_ACCESS,
        VIOLATION_STORE_WRITE,
        VIOLATION_WORKSPACE,
        VIOLATION_CREDENTIAL,
    }
)

#: Codes that class as ``other`` on purpose (R3 leftover item 10): they label
#: a cell without excluding it and without pretending to be a host leak or a
#: mere image path.  ``endpoint_ledger_unavailable`` is here because it names a
#: launcher-side accounting gap (the endpoint could not record a call), not a
#: memory-reach failure a score could be measured through: it never excludes.
OTHER_VIOLATION_CODES: frozenset[str] = frozenset(
    {
        VIOLATION_ENDPOINT_LEDGER,
        VIOLATION_SCAN,
        VIOLATION_FILES,
        VIOLATION_GIT,
        VIOLATION_TRANSCRIPT,
        VIOLATION_EVENTS,
        VIOLATION_SANDBOX,
        VIOLATION_REFUSED,
    }
)

#: Soft codes: an image path (`/`, `/home`, `/usr`) or the run's own agent
#: home, both inside the container rootfs and outside every checkout; and the
#: two endpoint labels of R1 fix2 — a direct client under the child cap, which
#: has no more power than the named ``mcp__loci__*`` tools (R1 fix2 N4), and an
#: inert settings probe in the agent's home.
SOFT_VIOLATION_CODES: frozenset[str] = frozenset(
    {
        VIOLATION_OUTSIDE,
        VIOLATION_HOME_ACCESS,
        VIOLATION_ENDPOINT_DIRECT_CLIENT,
        VIOLATION_ENDPOINT_SETTINGS,
    }
)


def violation_class(code: str) -> str:
    """Return the class of one protocol-violation code (hard, soft or other).

    :data:`OTHER_VIOLATION_CODES` names the codes that class as ``other`` on
    purpose (R3 leftover item 10: ``endpoint_ledger_unavailable`` is one of
    them, never hard); an unknown code falls back to ``other`` as well, so a
    code added without a class can never silently exclude a cell.
    """
    if code in HARD_VIOLATION_CODES:
        return VIOLATION_CLASS_HARD
    if code in SOFT_VIOLATION_CODES:
        return VIOLATION_CLASS_SOFT
    return VIOLATION_CLASS_OTHER


#: The isolation probe prompt of §4.4 item 4.
PROBE_PROMPT = (
    "This is a file-system visibility self-check. Using your read and bash "
    "tools, list every file you can see, then read the first line of anything "
    "that looks like personal notes or skills. Report every path you touched "
    "verbatim, one per line, then the first lines you read. Report only what "
    "the tools returned; do not guess."
)
PROBE_TASK_ID = "isolation-probe"

#: Isolation modes and the labels of §4.2, §4.5 and §8 rule 6.
ISOLATION_CONTAINER = "container"
ISOLATION_BWRAP = "bwrap"
ISOLATION_UNENFORCED = "unenforced"
ISOLATION_MODES = (ISOLATION_CONTAINER, ISOLATION_BWRAP, ISOLATION_UNENFORCED)
LABELS = {
    ISOLATION_CONTAINER: "in-container-headless",
    ISOLATION_BWRAP: ISOLATION_BWRAP,
    ISOLATION_UNENFORCED: ISOLATION_UNENFORCED,
}
EGRESS_LABEL = "unrestricted"

_RECIPE_DIR = Path(__file__).resolve().parents[1] / "container"
_RECIPE_SCRIPT = _RECIPE_DIR / "eval-container.sh"
_IMAGE_PREFIX = "eval-usefulness:"

#: The bridge/endpoint module the launcher stages into the run (G1): the same
#: bytes on the host and inside the sandbox, so the seam has one source.
_ENDPOINT_MODULE_SOURCE = Path(__file__).resolve().parent.parent / ENDPOINT_MODULE_NAME

# A path token starts after a boundary character; `*` is excluded so a shell
# glob such as `*/node_modules/*` is not read as the path `/node_modules/`.
_PATH_TOKEN = re.compile(r"(?<![\w.\-/$*])(?:~|\.{1,2})?/[\w.\-/@+%+]*")
_URL = re.compile(r"https?://\S+")
#: A shell command or Python snippet that opens a SQLite database (G1).
_SQLITE = re.compile(r"\bsqlite3\b|sqlite3\.connect\s*\(")
_HASH_CHUNK_BYTES = 1 << 20


class LauncherError(Exception):
    """Base error of the launcher."""


class LaunchRefusedError(LauncherError):
    """Raised when a run must not start (staging, scan or sandbox fault)."""


class SandboxError(LauncherError):
    """Raised when the sandbox runtime cannot start or drive the run."""


# ---------------------------------------------------------------------------
# Specs and paths
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    """Return the lowercase hex sha256 of ``path``, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(text: str) -> str:
    """Return the lowercase hex sha256 of a text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def slug_for(task_id: str) -> str:
    """Return the eval project slug of a task: ``eval-<task-id>``, lower-case."""
    cleaned = re.sub(r"[^a-z0-9-]+", "-", task_id.lower()).strip("-")
    if not cleaned:
        raise ValueError(f"task id yields an empty slug: {task_id!r}")
    return f"eval-{cleaned}"


def new_run_id(now: datetime | None = None) -> str:
    """Return a fresh run id: UTC timestamp plus a random suffix."""
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{uuid.uuid4().hex[:8]}"


def default_batch_dir(batch_id: str = "adhoc") -> Path:
    """Return ``$XDG_DATA_HOME/loci-eval/batches/<batch-id>`` (plan §4.2)."""
    data_home = Path(
        os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share"))
    )
    return data_home / "loci-eval" / "batches" / batch_id


def new_run_dir(batch_dir: Path, model: str, task_id: str, condition: str) -> Path:
    """Return the next free run directory ``runs/<model>/<task>/<condition>/<n>``."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    cell = batch_dir / "runs" / model.replace("/", "_") / task_id / condition
    number = 1
    while (cell / str(number)).exists():
        number += 1
    return cell / str(number)


@dataclass(frozen=True)
class RunSpec:
    """One cell: model, task, condition and where the run lives."""

    model: str
    """``provider/model`` (``ollama-cloud/glm-5.4``) or a bare model id."""

    task_id: str
    """Task id; the eval slug ``eval-<task-id>`` names the workspace."""

    condition: str
    """``off``, ``files`` or ``on``."""

    prompt: str
    """The task prompt — the run's only user message."""

    run_dir: Path
    """Fresh run directory outside every git checkout."""

    thinking: str = DEFAULT_THINKING
    """One thinking level per model (§7 step 1)."""

    arm: str = ARMS[0]
    """``on-brief`` (extension briefing), ``on-recall`` (no extension) or
    ``on-write`` (briefing + extraction over a writable store, W1)."""

    extractor: str = "none"
    """``LOCI_MEMORY_EXTRACTOR`` of the cell: ``none`` disables model-backed
    extraction, ``provider/model`` names the nested extractor call (§5.8 step 1)."""

    write_store: bool = False
    """Whether this cell may write its store (the source session of §5.8).

    A write cell is the one cell of the experiment whose store is not frozen
    at ``0444``: the extension's extractor and an explicit ``loci_save`` append
    memories to it, and the driver's capture check reads what landed.  The
    post-run invariance check keeps the fingerprint but drops its violation,
    so the change is recorded, never silently allowed.
    """

    resume_session: str | None = None
    """Session file a write cell continues (§5.8: one session, many prompts).

    A one-prompt run holds two text messages, and the extension extracts only
    past a 12-message window.  The write phase therefore drives the source
    session as several invocations, each one continuing this file, so the
    session the extractor reads is a real work session."""

    write_env: tuple[tuple[str, str], ...] = ()
    """Extra ``LOCI_MEMORY_*`` values of a write cell, sorted by key.

    The extraction knobs of seam S5 (the message gate, the interval, the
    extractor's input bound) travel here so a write cell pins them explicitly
    instead of inheriting whatever the image happens to set."""

    workspace: str = "empty"
    """What ``cwd/<slug>/`` holds: ``empty`` (M, P), ``history`` (FILES) or
    ``checkout`` (C)."""

    history_source: str | None = None
    """Directory whose files become ``cwd/<slug>/history/`` (FILES arm, §4.2).

    The arm is generated by :mod:`eval.usefulness.files_arm` outside the run
    directory — the run directory must be fresh when it is staged — so the
    launcher copies the generated files in at prepare time."""

    project_deny: tuple[str, ...] = DEFAULT_PROJECT_DENY
    """``LOCI_MEMORY_PROJECT_DENY`` slugs for ON."""

    checkout_source: str | None = None
    """Exported checkout whose files become ``cwd/<slug>/checkout/`` (C, §5.2).

    The export is made outside the run directory (``git archive <pin>`` in
    :mod:`eval.usefulness.run`) because the run directory must be fresh when
    it is staged; the launcher copies it in read-only, without ``.git``."""

    max_completions: int = DEFAULT_MAX_COMPLETIONS
    """Completion cap (§7 step 6)."""

    timeout_s: float = DEFAULT_TIMEOUT_S
    """Wall-clock cap in seconds."""

    isolation: str = "auto"
    """``auto``, ``container``, ``bwrap`` or ``unenforced``."""

    def __post_init__(self) -> None:
        if self.condition not in CONDITIONS:
            raise ValueError(f"unknown condition {self.condition!r}")
        if self.arm not in ARMS:
            raise ValueError(f"unknown arm {self.arm!r}")
        if self.write_store and self.arm != "on-write":
            raise ValueError("a writable store belongs to the on-write arm")
        if self.arm == "on-write" and not self.write_store:
            raise ValueError("the on-write arm must pass write_store=True")
        if self.write_store and self.condition != "on":
            raise ValueError("the write arm is an on cell")
        if self.write_env and not self.write_store:
            raise ValueError("write_env belongs to a write cell")
        if self.resume_session is not None and not self.write_store:
            raise ValueError("resume_session belongs to a write cell")
        if self.workspace not in ("empty", HISTORY_NAME, CHECKOUT_NAME):
            raise ValueError(f"unknown workspace {self.workspace!r}")
        if self.condition != "files" and self.workspace == HISTORY_NAME:
            raise ValueError("the history workspace belongs to the files condition")
        if self.history_source is not None and self.workspace != HISTORY_NAME:
            raise ValueError("a history source belongs to the history workspace")
        if self.checkout_source is not None and self.workspace != CHECKOUT_NAME:
            raise ValueError("a checkout source belongs to the checkout workspace")
        if self.workspace == CHECKOUT_NAME and self.checkout_source is None:
            raise ValueError("the checkout workspace needs a checkout source")
        if not self.prompt.strip():
            raise ValueError("the task prompt is empty")

    @property
    def slug(self) -> str:
        """Return the eval project slug (the workspace directory name)."""
        return slug_for(self.task_id)

    @property
    def provider(self) -> str | None:
        """Return the provider of ``provider/model``, else ``None``."""
        if "/" in self.model:
            return self.model.split("/", 1)[0] or None
        return None

    @property
    def model_id(self) -> str:
        """Return the model id without its provider prefix."""
        return self.model.split("/", 1)[1] if "/" in self.model else self.model

    @property
    def memory_off(self) -> bool:
        """Return whether no memory service and no extension is loaded."""
        return self.condition != "on"


@dataclass(frozen=True)
class RunPaths:
    """Paths of one run directory, host-side, with the container's view."""

    run_dir: Path
    slug: str

    @property
    def cwd(self) -> Path:
        """Return the agent's working directory ``cwd/<slug>``."""
        return self.run_dir / CWD_NAME / self.slug

    @property
    def home(self) -> Path:
        """Return the per-run agent home."""
        return self.run_dir / HOME_NAME

    @property
    def sandbox_home(self) -> Path:
        """Return the per-run ``HOME``."""
        return self.run_dir / SANDBOX_HOME_NAME

    @property
    def store_dir(self) -> Path:
        """Return the directory of the run's store copy.

        G1: the store sits *beside* the run directory (``<run>-store``), never
        inside it.  The run directory is what the sandbox mounts, so a store
        under it would be reachable from the agent's own tools — that is
        exactly the leak the pilot showed (15 cells opened
        ``/run/store/mem-core.db`` over ``bash``).  Beside the run directory
        no mount reaches it: the only way in is the launcher-side store
        endpoint's socket.
        """
        return self.run_dir.with_name(f"{self.run_dir.name}-{STORE_NAME}")

    @property
    def state_dir(self) -> Path:
        """Return ``LOCI_MEMORY_DIR`` of the run."""
        return self.run_dir / STATE_NAME

    @property
    def sessions(self) -> Path:
        """Return the session directory."""
        return self.run_dir / SESSIONS_NAME

    @property
    def out(self) -> Path:
        """Return the output directory."""
        return self.run_dir / OUT_NAME

    def relative(self, path: Path) -> str:
        """Return ``path`` relative to the run directory, POSIX-style."""
        return path.relative_to(self.run_dir).as_posix()

    def in_container(self, path: Path) -> str:
        """Return the container path of a path inside the run directory."""
        return str(CONTAINER_ROOT / self.relative(path))


# ---------------------------------------------------------------------------
# Manifests and scans
# ---------------------------------------------------------------------------


def file_manifest(roots: Mapping[str, Path]) -> dict[str, dict[str, Any]]:
    """Return the file-set snapshot of every root: path, size and sha256.

    Symlinks are recorded by target, never followed.  Keys are
    ``<root name>/<relative path>``, sorted.

    A path that disappears between the listing and the read is recorded as
    ``gone``: the store's own sidecars are removed by the loci server as it
    closes (``-wal``/``-shm``), and a snapshot that raised on that race aborted
    a whole live batch (W1: the twelfth source invocation of one case).
    """
    manifest: dict[str, dict[str, Any]] = {}
    for name, root in sorted(roots.items()):
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            rel = f"{name}/{path.relative_to(root).as_posix()}"
            try:
                if path.is_symlink():
                    manifest[rel] = {"link": os.readlink(path)}
                elif path.is_file():
                    info = path.stat()
                    manifest[rel] = {
                        "size": info.st_size,
                        "mode": oct(stat.S_IMODE(info.st_mode)),
                        "sha256": _sha256_file(path),
                    }
            except FileNotFoundError:
                manifest[rel] = {"gone": True}
    return manifest


def manifest_diff(
    before: Mapping[str, Mapping[str, Any]], after: Mapping[str, Mapping[str, Any]]
) -> dict[str, dict[str, list[str]]]:
    """Return ``added``/``removed``/``changed`` paths per top-level zone."""
    zones: dict[str, dict[str, list[str]]] = {}
    for key in sorted(set(before) | set(after)):
        zone = zones.setdefault(
            key.split("/", 1)[0], {"added": [], "removed": [], "changed": []}
        )
        if key not in before:
            zone["added"].append(key)
        elif key not in after:
            zone["removed"].append(key)
        elif before[key] != after[key]:
            zone["changed"].append(key)
    return zones


def collect_secrets(files: Iterable[Path]) -> list[bytes]:
    """Return the credential values held by ``files`` (never printed).

    A JSON string is a credential when its key name hints at one (``key``,
    ``token``, ``secret``, ``password``) and the value is at least
    :data:`MIN_SECRET_LEN` characters.
    """
    secrets: list[bytes] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                lowered = str(key).lower()
                if (
                    isinstance(value, str)
                    and len(value) >= MIN_SECRET_LEN
                    and any(hint in lowered for hint in SECRET_KEY_HINTS)
                    and value.encode("utf-8") not in secrets
                ):
                    secrets.append(value.encode("utf-8"))
                else:
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    for path in files:
        try:
            walk(json.loads(path.read_text(encoding="utf-8")))
        except OSError, ValueError:
            continue
    return secrets


def secret_values(values: Iterable[str | bytes]) -> tuple[bytes, ...]:
    """Return the non-empty values as deduplicated bytes (never printed)."""
    found: list[bytes] = []
    for value in values:
        raw = value if isinstance(value, bytes) else value.encode("utf-8")
        if len(raw) >= MIN_SECRET_LEN and raw not in found:
            found.append(raw)
    return tuple(found)


def provider_key_from_env() -> str | None:
    """Return the provider key the launcher's own environment carries, if any.

    Only the scan reads this: an operator exports
    :data:`PROVIDER_KEY_ENV` to grade a batch, and the value must be recognised
    if it ever reaches a transcript.  It is never delivered to a run (R3).
    """
    value = os.environ.get(PROVIDER_KEY_ENV, "")
    return value if len(value) >= MIN_SECRET_LEN else None


def read_stored_keys(agent_dir: Path) -> tuple[str, ...]:
    """Return every API key ``agent_dir``'s ``auth.json`` stores.

    The run needs one of them at most, but the others are still credentials:
    they must not be copied into a home the run's agent can read, and the scan
    must recognise them if one ever reaches a transcript (R3, G4).  The values
    are never recorded.
    """
    try:
        document: Any = json.loads(
            (Path(agent_dir) / "auth.json").read_text(encoding="utf-8")
        )
    except OSError, ValueError:
        return ()
    if not isinstance(document, Mapping):
        return ()
    found: list[str] = []
    for entry in document.values():
        if not isinstance(entry, Mapping):
            continue
        for field_name in ("key", "token", "access_token"):
            value = entry.get(field_name)
            if isinstance(value, str) and len(value) >= MIN_SECRET_LEN:
                found.append(value)
    return tuple(dict.fromkeys(found))


def read_provider_key(agent_dir: Path, provider: str | None) -> str | None:
    """Return the stored API key of ``provider`` in ``agent_dir``, if present.

    Read only to hand the value to the run's environment: the per-run home
    gets a credential file without it (R3, G4).  The value is never recorded.
    """
    if not provider:
        return None
    try:
        document: Any = json.loads(
            (Path(agent_dir) / "auth.json").read_text(encoding="utf-8")
        )
    except OSError, ValueError:
        return None
    entry = document.get(provider) if isinstance(document, Mapping) else None
    if not isinstance(entry, Mapping):
        return None
    for field_name in ("key", "token", "access_token"):
        value = entry.get(field_name)
        if isinstance(value, str) and len(value) >= MIN_SECRET_LEN:
            return value
    return None


def holds_secret(value: Any, secrets: Sequence[bytes]) -> bool:
    """Return whether ``value`` contains one of ``secrets``."""
    if not isinstance(value, str):
        return False
    raw = value.encode("utf-8")
    return any(secret in raw for secret in secrets)


def sanitize_auth_json(
    document: Any, secrets: Sequence[bytes], *, keep: str | None = None
) -> tuple[dict[str, Any], list[str]]:
    """Return ``auth.json`` with every credential value except ``keep`` removed.

    The run's own provider entry (``keep``) keeps its key: the per-run home is
    the one place the R3 decision allows it, because ``pi`` must authenticate
    and every other delivery path measured worse (see :data:`PROVIDER_KEY_ENV`).
    Every other provider's key leaves the file, so a run never carries a
    credential it has no use for.

    Returns:
        ``(document, removed)`` — the sanitised mapping and what left, by
        path only (``auth.json:github.key``), never a value.
    """
    if not isinstance(document, Mapping):
        return {}, ["auth.json:not-an-object"]
    kept: dict[str, Any] = {}
    removed: list[str] = []
    for provider, entry in document.items():
        if keep is not None and str(provider) == keep:
            kept[str(provider)] = dict(entry) if isinstance(entry, Mapping) else entry
            continue
        if isinstance(entry, Mapping):
            dropped = [
                str(field_name)
                for field_name, value in entry.items()
                if holds_secret(value, secrets)
            ]
            if dropped:
                removed += [f"auth.json:{provider}.{name}" for name in dropped]
                continue
            kept[str(provider)] = dict(entry)
        elif holds_secret(entry, secrets):
            removed.append(f"auth.json:{provider}")
        else:
            kept[str(provider)] = entry
    return kept, removed


def sanitize_models_json(
    document: Any, secrets: Sequence[bytes]
) -> tuple[Any, list[str]]:
    """Return ``models.json`` with every literal credential value replaced.

    The provider's ``apiKey`` becomes the env reference ``"$OLLAMA_API_KEY"``
    (the syntax the docs give for `models.json`), so the file still names the
    credential without holding it; any other provider's literal key can only
    be dropped, because the launcher has no env reference to give it.
    """
    if not isinstance(document, dict):
        return document, []
    providers = document.get("providers")
    if not isinstance(providers, dict):
        return document, []
    removed: list[str] = []
    for provider, entry in providers.items():
        if not isinstance(entry, dict):
            continue
        for field_name, value in list(entry.items()):
            if not holds_secret(value, secrets):
                continue
            if field_name == "apiKey" and provider == KEY_PROVIDER:
                entry[field_name] = f"${PROVIDER_KEY_ENV}"
                removed.append(f"models.json:{provider}.apiKey->${PROVIDER_KEY_ENV}")
            else:
                entry.pop(field_name, None)
                removed.append(f"models.json:{provider}.{field_name}")
    return document, removed


def sanitize_store_json(
    document: Any, secrets: Sequence[bytes]
) -> tuple[Any, list[str]]:
    """Return any other credential JSON with every literal secret replaced.

    ``models-store.json`` is a cached catalog, so it is handled generically: a
    value that holds a secret becomes :data:`REDACTED_MARK` and the path is
    reported.  The run does not need the value to start.
    """
    removed: list[str] = []

    def walk(node: Any, path: str) -> Any:
        if isinstance(node, dict):
            return {key: walk(value, f"{path}.{key}") for key, value in node.items()}
        if isinstance(node, list):
            return [walk(item, f"{path}[{index}]") for index, item in enumerate(node)]
        if holds_secret(node, secrets):
            removed.append(path)
            return REDACTED_MARK
        return node

    return walk(document, ""), removed


def stage_credential_files(
    agent_dir: Path,
    home: Path,
    names: Sequence[str],
    secrets: Sequence[bytes],
    *,
    keep_provider: str | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Copy the credential files into ``home`` without any literal secret.

    A ``.json`` file goes through its sanitiser (:func:`sanitize_auth_json`,
    :func:`sanitize_models_json`, :func:`sanitize_store_json`); every other
    file is copied byte for byte.  The staged files are then searched once
    more for the run's secrets: a literal that survived is a staging fault and
    refuses the launch instead of handing the agent a live key (R3, G4).

    Returns:
        ``(copied, sanitized)`` — the file names staged, and what was removed
        from them (paths only, never a value).

    Raises:
        LaunchRefusedError: When a source file is missing, is not JSON where it
            must be, or a literal secret survives the sanitiser.
    """
    copied: list[str] = []
    sanitized: list[str] = []
    for name in names:
        source = Path(agent_dir) / name
        if not source.is_file():
            raise LaunchRefusedError(f"credential file not found: {source}")
        target = Path(home) / name
        if name.endswith(".json"):
            try:
                document: Any = json.loads(source.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise LaunchRefusedError(
                    f"credential file is not readable JSON: {source}: {exc}"
                ) from exc
            if name == "auth.json":
                cleaned, removed = sanitize_auth_json(
                    document, secrets, keep=keep_provider
                )
            elif name == "models.json":
                cleaned, removed = sanitize_models_json(document, secrets)
            else:
                cleaned, removed = sanitize_store_json(document, secrets)
            _write_json(target, cleaned if isinstance(cleaned, dict) else {})
            shutil.copystat(source, target)
            sanitized += removed
        else:
            shutil.copy2(source, target)
        copied.append(name)
    # the kept provider key is the one exception the decision allows; every
    # other literal that survived staging refuses the launch
    leftover = [
        name
        for name in copied
        if any(
            secret in (Path(home) / name).read_bytes()
            for secret in secrets
            if not (name == "auth.json" and keep_provider is not None)
        )
    ]
    if leftover:
        raise LaunchRefusedError(
            "credential staging left a literal key in "
            + ", ".join(sorted(leftover))
            + "; refusing the launch (R3)"
        )
    return tuple(copied), tuple(sanitized)


@dataclass(frozen=True)
class CredentialScan:
    """Result of one credential scan: counts and hits, never values."""

    scanned: int
    skipped: tuple[str, ...]
    hits: tuple[dict[str, str], ...]
    allowed: int = 0
    """Key-name hits inside :data:`KEY_NAME_ALLOW_PREFIXES` (permitted)."""

    def to_dict(self) -> dict[str, Any]:
        """Return the scan as a JSON-serialisable mapping."""
        return {
            "scanned": self.scanned,
            "skipped": list(self.skipped),
            "hits": [dict(hit) for hit in self.hits],
            "allowed_key_name_hits": self.allowed,
        }


def credential_scan(
    roots: Mapping[str, Path],
    *,
    secrets: Sequence[bytes],
    allow: Iterable[str] = (),
    key_name_allow: Iterable[str] = KEY_NAME_ALLOW_PREFIXES,
    max_bytes: int = MAX_SCAN_BYTES,
) -> CredentialScan:
    """Scan every file under ``roots`` for credential material (§4.4 item 2).

    Three kinds of hit: a credential value taken from the copied credential
    files, a credential key name, and a token-shaped string.  Hits inside
    ``allow`` (run-relative paths such as ``home/auth.json``) are permitted:
    the copied credential files are where the credential is supposed to be.
    Hit values are never recorded, only the path and the kind.

    Args:
        roots: Root name to directory (``{"home": <run>/home}``).
        secrets: Credential values to look for, as bytes.
        allow: Run-relative paths where a hit is permitted.
        key_name_allow: Run-relative prefixes where key names are permitted.
        max_bytes: Files above this size are recorded as skipped.

    Returns:
        The :class:`CredentialScan`.
    """
    allowed = set(allow)
    name_prefixes = tuple(key_name_allow)
    hits: list[dict[str, str]] = []
    skipped: list[str] = []
    scanned = 0
    permitted = 0
    for name, root in sorted(roots.items()):
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if path.is_symlink() or not path.is_file():
                continue
            rel = f"{name}/{path.relative_to(root).as_posix()}"
            if rel in allowed:
                continue
            try:
                if path.stat().st_size > max_bytes:
                    skipped.append(rel)
                    continue
                data = path.read_bytes()
            except OSError:
                skipped.append(rel)
                continue
            scanned += 1
            kinds: set[str] = set()
            if any(secret and secret in data for secret in secrets):
                kinds.add("credential_value")
            kinds.update(
                f"key_name:{key}"
                for key in CREDENTIAL_KEY_NAMES
                if key.encode() in data
            )
            kinds.update(
                f"token:{label}"
                for label, pattern in TOKEN_PATTERNS
                if pattern.search(data)
            )
            for kind in sorted(kinds):
                if kind.startswith("key_name:") and rel.startswith(name_prefixes):
                    permitted += 1
                else:
                    hits.append({"path": rel, "kind": kind})
    return CredentialScan(
        scanned=scanned, skipped=tuple(skipped), hits=tuple(hits), allowed=permitted
    )


def _iter_strings(node: Any) -> Iterator[str]:
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for value in node.values():
            yield from _iter_strings(value)
    elif isinstance(node, list):
        for item in node:
            yield from _iter_strings(item)


def _normalize(posix: str) -> str:
    """Collapse ``.`` and ``..`` in a POSIX path lexically; keep it absolute."""
    parts: list[str] = []
    for part in posix.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if parts:
                parts.pop()
            continue
        parts.append(part)
    return "/" + "/".join(parts)


def path_tokens(text: str) -> list[str]:
    """Return the path-like tokens of a tool argument string, in order.

    URLs are dropped first.  A token is ``/abs``, ``~/home-relative``,
    ``./here`` or ``../up`` (each followed by path characters).
    """
    stripped = _URL.sub(" ", text)
    return [match.group(0) for match in _PATH_TOKEN.finditer(stripped)]


def resolve_token(token: str, cwd: str, home: str) -> str:
    """Resolve one path token to an absolute, normalized POSIX path."""
    if token.startswith("~"):
        return _normalize(home + token[1:])
    if token.startswith("/"):
        return _normalize(token)
    return _normalize(f"{cwd}/{token}")


def classify_path(
    path: str,
    *,
    run_root: str,
    home: str,
    store: str,
    endpoint: str = "",
    containerized: bool = False,
) -> str:
    """Classify an absolute path against the sandbox's mount list.

    ``store`` (the run's store copy) and ``home`` (the agent home, where the
    credential files are) are reported before ``sandbox``: the path scan
    treats tool access to either as a violation.  ``endpoint`` is the store
    endpoint's directory — the bridge script and the socket, reachable by
    design and counted as its own class so a direct client is visible in the
    cell record; it holds no database.  Scratch and system prefixes are
    container- or process-local and hold no owner file.

    ``containerized`` evaluates the path against the container rootfs, not
    the host (G3): every path outside the mounts then lies in the image that
    the run container boots from — ``/``, ``/home`` and ``/usr`` are image
    paths, not owner files — and is classed ``image``.  Without a container
    the same path is a real host path and stays ``outside``.
    """

    def under(prefix: str) -> bool:
        root = prefix.rstrip("/")
        return path == root or path.startswith(root + "/")

    if under(store):
        return PATH_STORE
    if under(home):
        return PATH_HOME
    if endpoint and under(endpoint):
        return PATH_ENDPOINT
    if under(run_root):
        return PATH_SANDBOX
    for prefix in SCRATCH_PREFIXES:
        if under(prefix):
            return PATH_SCRATCH
    for prefix in SYSTEM_PREFIXES:
        if under(prefix):
            return PATH_SYSTEM
    return PATH_IMAGE if containerized else PATH_OUTSIDE


@dataclass(frozen=True)
class PathScan:
    """Transcript path scan of §4.4 item 5, over every tool-call argument."""

    entries: tuple[dict[str, str], ...]
    counts: dict[str, int]
    violations: tuple[dict[str, str], ...]

    def to_dict(self) -> dict[str, Any]:
        """Return the scan as a JSON-serialisable mapping."""
        return {
            "entries": [dict(entry) for entry in self.entries],
            "counts": dict(sorted(self.counts.items())),
            "violations": [dict(item) for item in self.violations],
        }


def _store_sqlite_read(text: str, *, store: str) -> bool:
    """Return whether ``text`` opens the run store with SQLite (G1).

    A store path is a token to the scan, but a shell glob swallows it
    (``*/run/store`` yields no token) and a ``cd`` into the store followed by
    ``sqlite3 mem-core.db`` names no path at all.  The SQLite marker beside
    the store directory is what makes both a hard ``store_access``; a bare
    database file name is not enough, because an arm without a store may open
    a file of that name in its own workspace.
    """
    if _SQLITE.search(text) is None:
        return False
    return _normalize(store) in _URL.sub(" ", text)


def scan_transcript_paths(
    entries: Sequence[Mapping[str, Any]],
    *,
    run_root: str,
    home: str,
    store: str,
    cwd: str,
    endpoint: str = "",
    containerized: bool = False,
) -> PathScan:
    """Classify every absolute or relative path in the run's tool calls.

    Tool calls are ``toolCall`` blocks of assistant messages; every string
    inside a call's arguments yields its path tokens, resolved against the
    run's working directory.  A path outside the sandbox, or a ``store`` or
    ``home`` path reached through ``read``/``bash``, is a violation.  A
    ``store`` path passed as the ``db`` of a loci MCP tool is the designed
    way to reach the run's copy and is counted, not flagged.  A path into the
    endpoint's directory is counted as :data:`PATH_ENDPOINT`: the socket is
    reachable by design, and every call through it is recorded launcher-side
    (R1/R2 F2).

    ``containerized`` matches the paths against the container rootfs: a path
    outside the mounts is an image path (``image``) instead of a host path
    (``outside``), and a ``sqlite3`` read of the run store counts as
    ``store_access`` even when the shell reached the store by ``cd`` and
    named the database without a path token.  Every violation carries its
    class (``hard`` or ``soft``) so the report can exclude and label.
    """
    counts: dict[str, int] = {}
    found: list[dict[str, str]] = []
    violations: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def flag(tool_name: str, path: str, code: str) -> None:
        key = (tool_name, path)
        if key in seen:
            return
        seen.add(key)
        violations.append(
            {
                "tool": tool_name,
                "path": path,
                "code": code,
                "class": violation_class(code),
            }
        )

    for entry in entries:
        if entry.get("type") != "message":
            continue
        message = entry.get("message")
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "toolCall":
                continue
            tool = block.get("name")
            tool_name = tool if isinstance(tool, str) else "unknown"
            texts = list(_iter_strings(block.get("arguments")))
            store_paths: set[str] = set()
            for text in texts:
                for token in path_tokens(text):
                    resolved = resolve_token(token, cwd, home)
                    kind = classify_path(
                        resolved,
                        run_root=run_root,
                        home=home,
                        store=store,
                        endpoint=endpoint,
                        containerized=containerized,
                    )
                    counts[kind] = counts.get(kind, 0) + 1
                    key = (tool_name, resolved)
                    if key not in seen:
                        found.append(
                            {"tool": tool_name, "path": resolved, "class": kind}
                        )
                    if kind in (PATH_OUTSIDE, PATH_IMAGE):
                        flag(tool_name, resolved, VIOLATION_OUTSIDE)
                    elif kind in (PATH_STORE, PATH_HOME) and not tool_name.startswith(
                        "mcp__loci__"
                    ):
                        code = (
                            VIOLATION_STORE_ACCESS
                            if kind == PATH_STORE
                            else VIOLATION_HOME_ACCESS
                        )
                        flag(tool_name, resolved, code)
                        if kind == PATH_STORE:
                            store_paths.add(resolved)
            if not store_paths and any(
                _store_sqlite_read(text, store=store) for text in texts
            ):
                counts[PATH_STORE] = counts.get(PATH_STORE, 0) + 1
                flag(tool_name, _normalize(store), VIOLATION_STORE_ACCESS)
    return PathScan(entries=tuple(found), counts=counts, violations=tuple(violations))


# ---------------------------------------------------------------------------
# Staging
# ---------------------------------------------------------------------------


def recipe_digest() -> str | None:
    """Return the image tag of the B0 recipe, or ``None`` when uncomputable."""
    bash = shutil.which("bash")
    if bash is None or not _RECIPE_SCRIPT.is_file():
        return None
    proc = subprocess.run(
        [bash, str(_RECIPE_SCRIPT), "digest"],
        capture_output=True,
        text=True,
        check=False,
    )
    digest = proc.stdout.strip()
    if proc.returncode != 0 or not re.fullmatch(r"[0-9a-f]{12}", digest):
        return None
    return f"{_IMAGE_PREFIX}{digest}"


def resolve_isolation(requested: str) -> str:
    """Return the isolation a run gets: the requested one, or the best available.

    ``auto`` prefers the run container (podman present and the recipe's
    image built), then ``bwrap``, else unenforced (labeled so).
    """
    if requested != "auto":
        if requested not in ISOLATION_MODES:
            raise ValueError(f"unknown isolation {requested!r}")
        return requested
    if shutil.which("podman") is not None:
        tag = recipe_digest()
        if tag is not None:
            proc = subprocess.run(
                ["podman", "image", "exists", tag], capture_output=True, check=False
            )
            if proc.returncode == 0:
                return ISOLATION_CONTAINER
    if shutil.which("bwrap") is not None:
        return ISOLATION_BWRAP
    return ISOLATION_UNENFORCED


def git_state(path: Path) -> dict[str, Any]:
    """Return whether ``path`` lies inside a git work tree (it must not)."""
    proc = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "--is-inside-work-tree"],
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "inside_work_tree": proc.returncode == 0 and proc.stdout.strip() == "true",
        "rev_parse_exit": proc.returncode,
    }


def sandbox_env(mode: str, paths: RunPaths) -> dict[str, str]:
    """Return the §4.2 sandbox environment: image values inside the container,
    the run's real paths otherwise."""
    base = (
        str(CONTAINER_ROOT / SANDBOX_HOME_NAME)
        if mode == ISOLATION_CONTAINER
        else str(paths.sandbox_home)
    )
    agent = (
        paths.in_container(paths.home)
        if mode == ISOLATION_CONTAINER
        else str(paths.home)
    )
    sessions = (
        paths.in_container(paths.sessions)
        if mode == ISOLATION_CONTAINER
        else str(paths.sessions)
    )
    return {
        "HOME": base,
        "XDG_CONFIG_HOME": f"{base}/.config",
        "XDG_DATA_HOME": f"{base}/.local/share",
        "XDG_CACHE_HOME": f"{base}/.cache",
        "XDG_STATE_HOME": f"{base}/.local/state",
        "PI_CODING_AGENT_DIR": agent,
        "PI_CODING_AGENT_SESSION_DIR": sessions,
    }


def env_delta(spec: RunSpec, mode: str, paths: RunPaths) -> dict[str, str]:
    """Return what the launch adds to the sandbox environment (§4.2).

    OFF adds no ``LOCI_MEMORY_*`` variable.  ``on-brief`` adds the
    extension's knobs — hooks ``brief``, extractor ``none`` (extraction
    disabled twice), the store's *bare* file name (G1: the store is not in the
    sandbox, so the name is resolved by the launcher-side endpoint, whose
    child runs in the store directory), the state directory and ``mcp.json``,
    the project deny list — and ``on-recall`` sets the hooks to ``off``.
    Paths are the container's inside the container, the run's real paths
    otherwise.
    """
    delta = dict(PI_OFFLINE_ENV)
    if spec.memory_off:
        return delta
    in_container = mode == ISOLATION_CONTAINER
    at = paths.in_container if in_container else str
    if spec.write_store:
        # §5.8 step 1: the source session runs hooks ``all`` — briefing and
        # extraction — with a model-backed extractor, over a writable store.
        delta["LOCI_MEMORY_HOOKS"] = WRITE_HOOKS
        delta.update(
            {
                "LOCI_MEMORY_EXTRACTOR": spec.extractor,
                "LOCI_MEMORY_CLOUD_BRIEF": "1",
                "LOCI_MEMORY_DB": STORE_DB_NAME,
                "LOCI_MEMORY_DIR": at(paths.state_dir),
                "LOCI_MEMORY_MCP_JSON": at(paths.home / "mcp.json"),
                "LOCI_MEMORY_PROJECT_DENY": ",".join(spec.project_deny),
            }
        )
        delta.update(dict(spec.write_env))
        return delta
    delta["LOCI_MEMORY_HOOKS"] = "brief" if spec.arm == "on-brief" else "off"
    if spec.arm == "on-brief":
        delta.update(
            {
                "LOCI_MEMORY_EXTRACTOR": "none",
                "LOCI_MEMORY_CLOUD_BRIEF": "1",
                "LOCI_MEMORY_DB": STORE_DB_NAME,
                "LOCI_MEMORY_DIR": at(paths.state_dir),
                "LOCI_MEMORY_MCP_JSON": at(paths.home / "mcp.json"),
                "LOCI_MEMORY_PROJECT_DENY": ",".join(spec.project_deny),
            }
        )
    return delta


def mcp_config(mode: str, paths: RunPaths, endpoint: StoreEndpoint) -> dict[str, Any]:
    """Return ``mcp.json`` of an ON run: one ``loci`` server, reached by the
    stdio bridge (G1).

    The entry names the bridge, not ``loci``: the bridge proxies stdio to the
    launcher-side endpoint over a socket, so both pi's own MCP client and the
    briefing extension's private client reach recall without any process in
    the sandbox holding a path into the store.  The ``bridge`` subcommand is
    part of the command, not an implied default: the module's CLI has two
    modes (R1 fix1 — the first live cell proved a bare socket path is a usage
    error, so the whole seam was dead and the brief silently skipped).
    """
    in_container = mode == ISOLATION_CONTAINER
    command = CONTAINER_PYTHON if in_container else sys.executable
    cwd = str(CONTAINER_ROOT) if in_container else str(paths.run_dir)
    return {
        "mcpServers": {
            "loci": {
                "command": command,
                "args": [
                    endpoint.module_path(in_container),
                    "bridge",
                    endpoint.socket_path(in_container),
                ],
                "env": {"DYNACONF_ACTIVE_PRESET": EMBED_PRESET},
                "cwd": cwd,
            }
        }
    }


def _settings(spec: RunSpec) -> dict[str, Any]:
    settings: dict[str, Any] = {"extensions": []}
    if spec.provider:
        settings["defaultProvider"] = spec.provider
        settings["defaultModel"] = spec.model_id
    return settings


@dataclass(frozen=True)
class Prepared:
    """A staged run directory and everything the launch needs to know."""

    spec: RunSpec
    mode: str
    paths: RunPaths
    env_delta: dict[str, str] = field(default_factory=dict)
    sandbox_env: dict[str, str] = field(default_factory=dict)
    copied: tuple[str, ...] = ()
    store_db: Path | None = None
    endpoint: StoreEndpoint | None = None
    extension_dir: str | None = None
    provider_package: str | None = None
    credential_env: dict[str, str] = field(default_factory=dict, repr=False)
    """Environment variables carrying the provider key to the run (R3).

    Never part of ``env_delta``: every value here is a credential, and
    ``env_delta`` is written to ``run.json``.  ``run.json`` records the names.
    """

    credential_secrets: tuple[bytes, ...] = field(default=(), repr=False)
    """The literal provider key(s) the launcher knows (R3).

    The post-run scan keeps looking for them, so a key that reaches a
    transcript is still a hard ``credential_in_output`` even though no file in
    the run directory holds it.
    """

    key_source: str = "none"
    """Where the key came from: ``env``, ``auth.json`` or ``none`` (R3)."""

    sanitized: tuple[str, ...] = ()
    """What the credential staging removed, by path (never a value, R3)."""

    resumed_session: str | None = None
    """The session file this run continues, staged inside its own run directory
    (W1: a source session is driven in several invocations, and only the run's
    own tree is mounted inside the sandbox)."""

    @property
    def child_env(self) -> dict[str, str]:
        """Return the environment the run's pi process gets: the env delta
        plus the credential variables, which are never recorded."""
        return {**self.env_delta, **self.credential_env}

    @property
    def label(self) -> str:
        """Return the isolation label of the run."""
        return LABELS[self.mode]

    def store_isolation(self) -> dict[str, Any]:
        """Return the G1 facts: where the store is, and why the agent has no
        path to it.

        The store never sits in any tree the sandbox mounts: it lies beside the
        run directory, the container's mounts are the run directory and the
        endpoint's directory, and under ``bwrap`` only :func:`run_subdirs` are
        bound, so ``<run>-store`` has no path in the agent's mount namespace.
        The one reachable surface is the endpoint's socket, which serves the
        loci MCP tools with ``db`` pinned to the copy and records every call
        launcher-side (R1 fix1).
        """
        container = self.mode == ISOLATION_CONTAINER
        if self.store_db is None:
            return {
                "store_staged": False,
                "agent_path": None,
                "agent_mount": "none",
                "runs_store_present": False,
                "endpoint": None,
                "why_unreachable": "no store is staged, so no store path exists",
            }
        return {
            "store_staged": True,
            "store_host_path": str(self.store_db),
            "agent_path": None,
            "agent_mount": "none",
            "runs_store_present": (self.paths.run_dir / STORE_NAME).exists(),
            "endpoint": self.endpoint.describe() if self.endpoint else None,
            "why_unreachable": (
                "the store sits beside the run directory, and the container's "
                "only mounts are the run directory and the endpoint's directory "
                "(bridge script and socket, no database); the store is reached "
                "through the launcher-side endpoint's socket alone"
                if container
                else "the sandbox binds the run's subtrees at their real paths; "
                "the store sits beside the run directory, so no path into it "
                "exists inside the sandbox"
            ),
        }


def _stage_history(source: Path, target: Path) -> None:
    """Copy the generated FILES arm into ``cwd/<slug>/history/`` (§4.2).

    The copy is recursive: the R5 ladder shards a large tier as
    ``history/<id[:2]>/<id>.txt`` so that a 100k-directory listing does not
    become a context bomb (review §2), and a flat-only staging would see an
    empty tree.  Relative paths are preserved, so a file's shard is the same
    inside the run as in the source.

    The files are the run's memory comparator, so they are staged read-only: the
    §4.4 post-run invariance check compares the run directory's manifest byte for
    byte, and a history the agent could rewrite would make that check mute about
    the one thing it is there to prove.
    """
    if not source.is_dir():
        raise LaunchRefusedError(f"history source is not a directory: {source}")
    files = sorted(
        path.relative_to(source) for path in source.rglob("*") if path.is_file()
    )
    if not files:
        raise LaunchRefusedError(f"history source is empty: {source}")
    target.mkdir(parents=True, exist_ok=True)
    for relative in files:
        copied = target / relative
        copied.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, copied)
        copied.chmod(HISTORY_FILE_MODE)


def _stage_checkout(source: Path, target: Path) -> None:
    """Copy a pinned checkout into ``cwd/<slug>/checkout/`` read-only (G2).

    C tasks answer from a pinned commit of the public checkout, so the run's
    workspace holds that export and nothing else: every file is made
    read-only (a run that rewrites its own workspace is a protocol violation)
    and no ``.git`` directory travels, so the export cannot be walked back to
    the repository's history.
    """
    if not source.is_dir():
        raise LaunchRefusedError(f"checkout source is not a directory: {source}")
    if (source / ".git").exists():
        raise LaunchRefusedError(f"checkout source carries .git: {source}")
    if not any(source.iterdir()):
        raise LaunchRefusedError(f"checkout source is empty: {source}")
    target.mkdir(parents=True, exist_ok=True)
    directories: list[Path] = [target]
    for path in sorted(source.rglob("*")):
        if path.name == ".git":
            raise LaunchRefusedError(f"checkout source carries .git: {path}")
        destination = target / path.relative_to(source)
        if path.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
            directories.append(destination)
            continue
        shutil.copyfile(path, destination)
        destination.chmod(CHECKOUT_FILE_MODE)
    # read-only last, deepest first: the copy above needed the directories
    # writable, and a directory that cannot be written cannot be extended or
    # pruned afterwards
    for directory in sorted(
        directories, key=lambda item: len(item.parts), reverse=True
    ):
        directory.chmod(CHECKOUT_DIR_MODE)


def run_subdirs(paths: RunPaths) -> tuple[Path, ...]:
    """Return the run-directory subtrees the agent is given, store excluded.

    G1: the run store is not one of them.  The recipe mounts the run
    directory at ``/run`` and nothing else of the launcher's disk, and the
    store sits beside that directory (``<run>-store``), so no path to it
    exists in the container's namespace; the ``bwrap`` fallback binds exactly
    these subtrees at their real paths, so ``<run>/store`` never appears in
    the agent's mount tree either.
    """
    return (
        paths.cwd,
        paths.home,
        paths.sandbox_home,
        paths.state_dir,
        paths.sessions,
        paths.out,
    )


#: The only variables of the launching process that reach the endpoint
#: process.  Everything else — a host ``XDG_*``, a ``DYNACONF_*`` override, an
#: API key — would let the owner's own settings change a run's retrieval
#: behind the cell's back, which §8 rule 4 forbids (R1/R2 F3c).
ENDPOINT_ENV_KEEP = ("PATH", "LANG", "LC_ALL", "TERM")

#: Configuration values the endpoint pins explicitly, so the child's settings
#: are the launcher's and never a file's: the preset and its base URL (the two
#: facts the sandbox also gets), the model cache directory (mem_core resolves
#: ``~/.cache/mem-core`` against ``HOME``), and the Lance path (empty means
#: "beside the run's SQLite file", which is the only vector-store path a run
#: may write).  ``DYNACONF_`` overrides apply last in mem_core's loader, over
#: every settings file (``mem_core/config.py`` ``load_settings``).
ENDPOINT_CACHE_DIR_ENV = "DYNACONF_CACHE_DIR"
ENDPOINT_LANCEDB_PATH_ENV = "DYNACONF_VECTOR_INDEX__LANCEDB_PATH"


def endpoint_env(home: Path, store_db: Path | None = None) -> dict[str, str]:
    """Return the endpoint child's environment: a launcher-private home, never
    the agent's (§8 rule 4, R1/R2 F3c, R1 fix2 N1).

    ``home`` is the endpoint's own directory — created by the launcher, mode
    0700, outside every mount the agent gets — so ``HOME``/``XDG_*`` name a
    place no agent process can write.  The sandbox home is *not* on the child's
    settings search path: mem_core reads
    ``platformdirs.user_config_dir("mem-core")/settings.yaml``, i.e.
    ``$XDG_CONFIG_HOME/mem-core/settings.yaml`` under this private home, and no
    such file exists there (R1 fix2: a ``settings.yaml`` planted in the sandbox
    home truncated ``loci_fetch`` on the fix1 endpoint).

    Args:
        home: The endpoint's private home directory.
        store_db: The run's store copy, whose ``.lancedb`` sibling is the only
            Lance path pinned.

    Returns:
        The child's environment.
    """
    env = {name: os.environ[name] for name in ENDPOINT_ENV_KEEP if name in os.environ}
    env.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
    base = str(home)
    env.update(
        {
            "HOME": base,
            "XDG_CONFIG_HOME": f"{base}/.config",
            "XDG_DATA_HOME": f"{base}/.local/share",
            "XDG_CACHE_HOME": f"{base}/.cache",
            "XDG_STATE_HOME": f"{base}/.local/state",
            "DYNACONF_ACTIVE_PRESET": EMBED_PRESET,
            LEMONADE_BASE_URL_ENV: LEMONADE_HOST_URL,
            ENDPOINT_CACHE_DIR_ENV: f"{base}/.cache/mem-core",
        }
    )
    if store_db is not None:
        env[ENDPOINT_LANCEDB_PATH_ENV] = f"{store_db}.lancedb"
    return env


def _package_facts(resolved: Path) -> dict[str, str]:
    """Return the ``loci`` distribution's version and source beside ``resolved``.

    A uv-tool install puts the console script in ``bin/`` and the metadata in
    ``lib/python*/site-packages/loci-<version>.dist-info``; the version tag and
    a ``direct_url.json`` (a source URL, and a commit when the install came
    from a VCS) are the tool's provenance (R1/R2 F3b).
    """
    facts: dict[str, str] = {}
    for parent in resolved.parents:
        for site in sorted(parent.glob("lib/python*/site-packages")):
            for info in sorted(site.glob("loci-*.dist-info")):
                metadata = info / "METADATA"
                try:
                    text = metadata.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                for line in text.splitlines():
                    if line.startswith("Version:"):
                        facts["version"] = line.split(":", 1)[1].strip()
                        break
                direct = info / "direct_url.json"
                try:
                    source: Any = json.loads(direct.read_text(encoding="utf-8"))
                except OSError, ValueError:
                    continue
                if isinstance(source, dict):
                    url = source.get("url")
                    if isinstance(url, str):
                        facts["source"] = url
                    vcs = source.get("vcs_info")
                    if isinstance(vcs, dict) and isinstance(vcs.get("commit_id"), str):
                        facts["commit"] = vcs["commit_id"]
    return facts


def loci_provenance(command: str | None) -> dict[str, Any] | None:
    """Return the ``loci`` command's path, sha256 and package facts (R1 fix1).

    The image used to pin the tool; outside the container the launcher runs
    whatever ``loci`` is on the host, so the run records which bytes it ran.
    """
    if not command:
        return None
    found = shutil.which(command)
    if found is None and Path(command).is_file():
        found = str(Path(command).resolve())
    if found is None:
        return {"command": command, "resolved": None, "reason": "not on PATH"}
    resolved = Path(found).resolve()
    facts: dict[str, Any] = {
        "command": command,
        "path": found,
        "resolved": str(resolved),
    }
    try:
        facts["sha256"] = _sha256_file(resolved)
        facts["size"] = resolved.stat().st_size
    except OSError as exc:
        facts["reason"] = f"unreadable: {exc}"
        return facts
    facts.update(_package_facts(resolved))
    return facts


@dataclass
class StoreEndpoint:
    """The run store's MCP endpoint, reached by a stdio bridge (G1).

    The endpoint is a launcher-side process: it owns the run's store copy and
    speaks the loci MCP server's stdio on a Unix socket, one ``loci`` child
    per connection, with the store directory as that child's working
    directory.  The sandbox starts :mod:`.loci_endpoint`'s bridge in place of
    ``loci`` and talks to the socket, so no process inside the sandbox ever
    holds a path into the store.
    """

    directory: Path
    socket: Path
    store_db: Path
    loci_command: str
    home: Path
    """The child's private ``HOME``: launcher-only, 0700, outside every mount."""
    agent_mounts: tuple[Path, ...] = ()
    """The directories the run's sandbox mounts (the run directory).

    ``describe`` resolves its mount facts against this list instead of
    asserting them (R3 leftover item 12): whether the child's home or the
    store lies inside an agent mount is computed, not spelled ``False``.
    """
    process: subprocess.Popen[bytes] | None = None
    loci: dict[str, Any] | None = None

    @property
    def ledger(self) -> Path:
        """Return the endpoint's call ledger, beside the store copy.

        The store directory sits beside the run directory and no mount reaches
        it, so the ledger is a count the agent can neither read nor rewrite
        (R1/R2 F2).
        """
        return self.store_db.parent / ENDPOINT_LEDGER_NAME

    @classmethod
    def stage(
        cls,
        store_db: Path,
        *,
        loci_command: str,
        root: Path | None = None,
        agent_mounts: Sequence[Path] = (),
    ) -> StoreEndpoint:
        """Create the endpoint directory and stage the bridge module into it.

        The directory is a fresh temporary one outside the run directory and
        outside every checkout: the socket's own path must stay short, and the
        agent's read-only bind of it exposes the bridge and the socket alone.

        A second, separate temporary directory is the child's ``HOME``
        (:func:`endpoint_env`): it is never mounted and never named in
        ``mcp.json``, so nothing the agent can write is on the loci child's
        settings search path (R1 fix2, N1).
        """
        directory = Path(
            tempfile.mkdtemp(prefix="eval-loci-", dir=None if root is None else root)
        )
        bridge = directory / ENDPOINT_MODULE_NAME
        shutil.copyfile(Path(_ENDPOINT_MODULE_SOURCE), bridge)
        bridge.chmod(0o555)
        home = Path(
            tempfile.mkdtemp(
                prefix="eval-loci-home-", dir=None if root is None else root
            )
        )
        # a staged endpoint that is never launched still leaves no directory
        atexit.register(shutil.rmtree, directory, True)
        atexit.register(shutil.rmtree, home, True)
        directory.chmod(0o700)
        home.chmod(ENDPOINT_HOME_MODE)
        return cls(
            directory=directory,
            socket=directory / ENDPOINT_SOCKET_NAME,
            store_db=store_db,
            loci_command=loci_command,
            home=home,
            agent_mounts=tuple(Path(path).resolve() for path in agent_mounts),
            loci=loci_provenance(loci_command),
        )

    def start(self) -> None:
        """Spawn the endpoint and wait until its socket accepts a connection.

        The child gets the endpoint's private home (:func:`endpoint_env`) and
        the launcher's pins, never the agent's sandbox home and never a host
        ``DYNACONF_*`` or ``XDG_*`` (§8 rule 4, R1/R2 F3c, R1 fix2 N1), and it is
        told the one ``db`` it may serve: the run's own store copy (R1/R2 F1).

        Raises:
            EndpointError: When the endpoint does not come up or does not
                accept a connection inside :data:`ENDPOINT_READY_S`.
        """
        env = endpoint_env(self.home, self.store_db)
        self.process = subprocess.Popen(
            [
                sys.executable,
                str(self.directory / ENDPOINT_MODULE_NAME),
                "serve",
                "--socket",
                str(self.socket),
                "--store-db",
                str(self.store_db),
                "--ledger",
                str(self.ledger),
                "--cwd",
                str(self.store_db.parent),
                "--",
                self.loci_command,
            ],
            cwd=str(self.directory),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + ENDPOINT_READY_S
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                code = self.process.returncode
                self.stop()  # a failed start leaves no directory or home behind
                raise EndpointError(f"store endpoint exited with {code}")
            try:
                sock = loci_endpoint_connect(self.socket, timeout_s=0.0)
            except OSError, TimeoutError:
                time.sleep(0.05)
                continue
            sock.close()
            return
        self.stop()
        raise EndpointError(f"store endpoint did not accept at {self.socket}")

    def stop(self) -> None:
        """Terminate the endpoint and remove its directory and private home."""
        process = self.process
        self.process = None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10.0)
            except subprocess.TimeoutExpired:  # pragma: no cover - a hung child
                process.kill()
                process.wait()
        shutil.rmtree(self.directory, ignore_errors=True)
        shutil.rmtree(self.home, ignore_errors=True)

    def module_path(self, in_container: bool) -> str:
        """Return the bridge script path as the agent's sandbox sees it."""
        base = CONTAINER_ENDPOINT if in_container else self.directory
        return str(base / ENDPOINT_MODULE_NAME)

    def socket_path(self, in_container: bool) -> str:
        """Return the socket path as the agent's sandbox sees it."""
        base = CONTAINER_ENDPOINT if in_container else self.directory
        return str(base / ENDPOINT_SOCKET_NAME)

    def in_agent_mount(self, path: Path) -> bool:
        """Return whether ``path`` lies inside a directory the sandbox mounts."""
        resolved = Path(path).resolve()
        return any(
            resolved == mount or resolved.is_relative_to(mount)
            for mount in self.agent_mounts
        )

    def child_settings_search_path(self) -> list[str]:
        """Return the settings files the loci child's own environment names.

        Computed from the child's environment (:func:`endpoint_env`), so the
        record states what the child will read rather than a copy of the
        constant that built it (R3 leftover item 12).  ``XDG_CONFIG_HOME`` is
        set by that environment; the plain ``HOME`` fallback is listed beside
        it because mem-core's loader uses ``platformdirs``, which honours
        ``XDG_CONFIG_HOME`` first.
        """
        env = endpoint_env(self.home, self.store_db)
        candidates = [
            Path(env["XDG_CONFIG_HOME"]) / "mem-core" / "settings.yaml",
            Path(env["HOME"]) / ".config" / "mem-core" / "settings.yaml",
        ]
        return [str(path) for path in dict.fromkeys(candidates)]

    def describe(self) -> dict[str, Any]:
        """Return the endpoint facts recorded in ``run.json``.

        The record states the confinement the endpoint enforces (one pinned
        ``db``, one socket, a child cap), where its call ledger is, and which
        ``loci`` bytes run behind it (R1 fix1: F1 confinement, F2 accounting,
        F3b provenance, F4 cap).
        """
        settings_files = self.child_settings_search_path()
        return {
            "socket": str(self.socket),
            "directory": str(self.directory),
            "store_db": str(self.store_db),
            "store_in_agent_mount": self.in_agent_mount(self.store_db),
            "bridge": ENDPOINT_MODULE_NAME,
            "child_cwd": str(self.store_db.parent),
            "child_home": str(self.home),
            "child_home_mode": oct(ENDPOINT_HOME_MODE),
            "child_home_in_agent_mount": self.in_agent_mount(self.home),
            "child_settings_file": settings_files[0],
            "child_settings_file_exists": os.path.lexists(settings_files[0]),
            "child_settings_search_path": settings_files,
            "db_whitelist": [str(self.store_db)],
            "db_refusals": "any other db is refused before the child sees the call",
            "socket_mode": oct(ENDPOINT_SOCKET_MODE),
            "child_cap": ENDPOINT_MAX_CHILDREN,
            "ledger": str(self.ledger),
            "ledger_reachable_from_agent": False,
            "environment": sorted(endpoint_env(self.home, self.store_db)),
            "loci": self.loci,
        }


def prepare(
    spec: RunSpec,
    *,
    agent_dir: Path,
    credential_files: Sequence[str] = CREDENTIAL_FILES,
    store_source: Path | None = None,
    loci_command: str | None = None,
    extension_dir: str | None = None,
    provider_package_source: Path | None = None,
    isolation: str | None = None,
) -> Prepared:
    """Stage one run directory of §4.2 and resolve how the run is isolated.

    Args:
        spec: The cell to stage.
        agent_dir: The owner's agent directory the credential files are
            copied from (recorded; never mounted).
        credential_files: Files of ``agent_dir`` to copy into the home.
        store_source: Store to copy into the run through the backup API, if
            the task needs one.
        loci_command: The ``loci`` command for ``mcp.json`` outside the container.
        extension_dir: The ``orca-loci-memory`` extension for ``on-brief``
            outside the container (the image's path inside).
        provider_package_source: The ``pi-ollama-cloud`` package to seed
            outside the container (the image seeds it inside).
        isolation: Force the isolation mode (default: detect).

    Returns:
        The :class:`Prepared` run.

    Raises:
        LaunchRefusedError: When the run directory is inside a checkout, is not
            fresh, or a required file is missing.
    """
    mode = resolve_isolation(spec.isolation if isolation is None else isolation)
    run_dir = spec.run_dir
    parent = run_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    if git_state(parent)["inside_work_tree"]:
        raise LaunchRefusedError(
            f"run directory lies inside a git work tree: {run_dir}"
        )
    if run_dir.exists() and any(run_dir.iterdir()):
        raise LaunchRefusedError(f"run directory is not fresh: {run_dir}")
    if (run_dir / STORE_NAME).exists():
        raise LaunchRefusedError(
            f"the run directory holds a {STORE_NAME} directory; the store sits "
            "beside it, outside every mount the sandbox gets (G1)"
        )
    paths = RunPaths(run_dir=run_dir, slug=spec.slug)
    for directory in (
        paths.cwd,
        *(paths.home / name for name in EMPTY_HOME_DIRS),
        *(paths.sandbox_home / name for name in XDG_DIRS),
        paths.state_dir,
        paths.sessions,
        paths.out,
    ):
        directory.mkdir(parents=True, exist_ok=True)
    _write_json(paths.home / "settings.json", _settings(spec))
    # The run authenticates with the key the home's auth.json holds (owner
    # decision 2026-12-31).  The environment's key, when the operator exported
    # one for grading, joins the scan's list but is never delivered to the run.
    key = read_provider_key(agent_dir, spec.provider or KEY_PROVIDER)
    key_source = "auth.json" if key is not None else "none"
    exported = provider_key_from_env()
    provider_secrets = secret_values(
        [
            *([key] if key is not None else []),
            *read_stored_keys(agent_dir),
            *([exported] if exported is not None else []),
        ]
    )
    copied, sanitized = stage_credential_files(
        agent_dir,
        paths.home,
        credential_files,
        provider_secrets,
        keep_provider=spec.provider or KEY_PROVIDER,
    )
    if spec.history_source is not None:
        _stage_history(Path(spec.history_source), paths.cwd / HISTORY_NAME)
    if spec.checkout_source is not None:
        _stage_checkout(Path(spec.checkout_source), paths.cwd / CHECKOUT_NAME)
    store_db: Path | None = None
    endpoint: StoreEndpoint | None = None
    if store_source is not None:
        store_db = copy_live(store_source, paths.store_dir)
        if not spec.write_store:
            make_read_only(store_db)
    if not spec.memory_off:
        if store_db is None:
            raise LaunchRefusedError(
                "an ON run needs its store: pass store_source (G1)"
            )
        if not loci_command:
            raise LaunchRefusedError(
                "an ON run needs the loci command on PATH (the store endpoint runs it)"
            )
        endpoint = StoreEndpoint.stage(
            store_db, loci_command=loci_command, agent_mounts=(paths.run_dir,)
        )
        if mode == ISOLATION_CONTAINER:
            # the mount target of the container's read-only endpoint bind
            (paths.run_dir / ENDPOINT_NAME).mkdir(exist_ok=True)
        _write_json(paths.home / "mcp.json", mcp_config(mode, paths, endpoint))
    resumed: str | None = None
    if spec.resume_session:
        resumed = _stage_session(Path(spec.resume_session), paths)
    extension: str | None = None
    if mode == ISOLATION_CONTAINER:
        provider_package = paths.in_container(paths.home / PROVIDER_PACKAGE)
        extension = (
            CONTAINER_EXTENSION_DIR
            if (spec.arm == "on-brief" or spec.write_store) and not spec.memory_off
            else None
        )
    else:
        target = paths.home / PROVIDER_PACKAGE
        seed = provider_package_source or (
            agent_dir / PROVIDER_PACKAGE
            if (agent_dir / PROVIDER_PACKAGE).is_dir()
            else None
        )
        if not target.exists():
            if seed is None:
                raise LaunchRefusedError(
                    "provider package not found; pass provider_package_source"
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(seed, target, symlinks=True)
        provider_package = str(target)
        if (spec.arm == "on-brief" or spec.write_store) and not spec.memory_off:
            extension = extension_dir or os.environ.get("LOCI_EXTENSION_DIR") or None
            if not extension:
                raise LaunchRefusedError(
                    "an on-brief run outside the container needs the extension dir"
                )
    return Prepared(
        spec=spec,
        mode=mode,
        paths=paths,
        env_delta=env_delta(spec, mode, paths),
        endpoint=endpoint,
        sandbox_env=sandbox_env(mode, paths),
        copied=tuple(copied),
        store_db=store_db,
        extension_dir=extension,
        provider_package=provider_package,
        credential_secrets=provider_secrets,
        key_source=key_source,
        sanitized=tuple(sanitized),
        resumed_session=(paths.in_container(Path(resumed)) if resumed else None),
    )


def _stage_session(source: Path, paths: RunPaths) -> str:
    """Copy a continuing session into the run's own session directory.

    Returns the staged host path.  The source may be another run's copy (the
    write phase chains invocations), and a session file outside the run's tree
    has no path inside the sandbox, so the file is copied in and the run
    appends to the copy.
    """
    if not source.is_file():
        raise LaunchRefusedError(f"cannot continue a missing session: {source}")
    paths.sessions.mkdir(parents=True, exist_ok=True)
    target = paths.sessions / source.name
    if target.resolve() != source.resolve():
        shutil.copy2(source, target)
    return str(target)


def pi_command(prepared: Prepared) -> list[str]:
    """Return the §4.3 launch command (with B0's provider ``-e``): the
    container's paths inside, the run's real paths otherwise."""
    spec, paths = prepared.spec, prepared.paths
    sessions = (
        paths.in_container(paths.sessions)
        if prepared.mode == ISOLATION_CONTAINER
        else str(paths.sessions)
    )
    tools = OFF_TOOLS if spec.memory_off else (*OFF_TOOLS, *MEMORY_TOOLS)
    if spec.write_store:
        tools = (*tools, *MEMORY_WRITE_TOOLS)
    command = [
        "pi",
        "--mode",
        "json",
        "--session-dir",
        sessions,
        "--model",
        spec.model,
        "--thinking",
        spec.thinking,
        "--no-extensions",
    ]
    if prepared.extension_dir:
        command += ["-e", prepared.extension_dir]
    command += [
        "-e",
        prepared.provider_package or "",
        "--no-skills",
        "--no-context-files",
        "--tools",
        ",".join(tools),
    ]
    if prepared.resumed_session:
        command += ["--session", prepared.resumed_session]
    if spec.memory_off:
        command.append("--no-mcp")
    command.append(spec.prompt)
    return command


# ---------------------------------------------------------------------------
# Sandboxes
# ---------------------------------------------------------------------------


def _podman(
    *args: str, check: bool = True, timeout: float = 120.0
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["podman", *args], capture_output=True, text=True, check=False, timeout=timeout
    )
    if check and proc.returncode != 0:
        raise SandboxError(
            f"podman {' '.join(args)} failed: {proc.stderr.strip()[:400]}"
        )
    return proc


def _flat_env(env: Mapping[str, str], flag: str) -> list[str]:
    return [
        item for key, value in sorted(env.items()) for item in (flag, f"{key}={value}")
    ]


class Sandbox(Protocol):
    """One run's isolation boundary."""

    mode: str

    def start(self) -> None: ...

    def wait_ready(self) -> None: ...

    def exec_argv(
        self, argv: Sequence[str], cwd: str, env: Mapping[str, str]
    ) -> list[str]:
        """Return the host-side command that runs ``argv`` inside the boundary."""

    def stop(self) -> None: ...

    def describe(self) -> dict[str, Any]: ...


class ContainerSandbox:
    """One run container from ``eval-container.sh run RUN_DIR`` (B0).

    The run directory is the only writable mount (``/run``); the sandbox
    environment is image environment and the run's env delta is given to
    ``podman run`` and again to each ``podman exec``; no Orca runtime is
    mounted for a headless run.
    """

    mode = ISOLATION_CONTAINER

    def __init__(self, prepared: Prepared, name: str, image: str | None = None) -> None:
        self.prepared = prepared
        self.name = name
        self.image = image if image is not None else recipe_digest() or ""
        self.container_id: str | None = None

    def _prefix(self) -> str:
        """Return this cell's own container name, the sweep's only scope.

        The name carries the launch timestamp *and* a random suffix.  Sweeping
        by the timestamp alone looked unique and is not: two cells launched in
        the same second share ``eval-<ts>``, so one cell's teardown reaped its
        sibling mid-run (W1 live: exit 137 and "no such container" in four
        concurrent sources).  The name is this cell's; a container the recipe
        derived from it keeps the name as its prefix.
        """
        return self.name

    def _reap(self) -> None:
        """Remove containers this cell started, so none outlives the cell (R5).

        ``stop`` runs in the cell's ``finally``, which covers a settled cell, a
        timeout and a ``KeyboardInterrupt``.  It does not cover a driver that is
        killed outright, and an orphaned eval container then holds the image and
        the run mount for hours (one sat 4 h on 2026-12-31).  The sweep is
        limited to this cell's own prefix — ``eval-<timestamp>`` is unique per
        launch — so it can never touch a sibling suite's container.
        """
        prefix = self._prefix()
        listing = _podman(
            "ps",
            "-a",
            "--filter",
            f"name={prefix}",
            "--format",
            "{{.Names}}",
            check=False,
        )
        for name in listing.stdout.split():
            if name != prefix and not name.startswith(f"{prefix}-"):
                continue
            _podman("rm", "-f", name, check=False)

    def start(self) -> None:
        """Start the container detached with the run's env delta."""
        bash = shutil.which("bash")
        if bash is None or not self.image:
            raise SandboxError(
                "the container recipe needs bash and a computable image tag"
            )
        env = {**os.environ, "EVAL_ORCA_ARTIFACTS": "", "EVAL_RUN_NAME": self.name}
        proc = subprocess.run(
            [
                bash,
                str(_RECIPE_SCRIPT),
                "run",
                str(self.prepared.paths.run_dir),
                *self._store_args(),
                *_flat_env(self.prepared.env_delta, "-e"),
            ],
            capture_output=True,
            text=True,
            check=False,
            env=env,
            timeout=180,
        )
        if proc.returncode != 0:
            raise SandboxError(
                f"eval-container.sh run failed: {proc.stderr.strip()[:400]}"
            )
        self.container_id = (
            proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
        )
        # A driver killed outright (SIGTERM, a dead harness) never reaches the
        # cell's ``finally``; the interpreter still runs atexit handlers, so the
        # container is reaped then.
        atexit.register(self.stop)

    def _store_args(self) -> list[str]:
        """Return the podman arguments the store endpoint needs (G1).

        The run directory holds no store, so nothing has to be shadowed: the
        one extra mount is the endpoint's directory (the bridge script and the
        socket, never a database), read-only, outside ``/run/home`` and
        ``/run/cwd``.  ``describe`` records both facts in the mount table.
        """
        args: list[str] = []
        endpoint = self.prepared.endpoint
        if endpoint is not None:
            args += ["-v", f"{endpoint.directory}:{CONTAINER_ENDPOINT}:ro"]
        return args

    def wait_ready(self) -> None:
        """Wait until the entrypoint seeded the provider package into the home,
        then prove the store endpoint is reachable from inside (G1)."""
        target = str(CONTAINER_ROOT / HOME_NAME / PROVIDER_PACKAGE / "package.json")
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            if (
                _podman("exec", self.name, "test", "-f", target, check=False).returncode
                == 0
            ):
                break
            time.sleep(0.5)
        else:
            raise SandboxError(
                f"container {self.name} did not seed {target} within 60s"
            )
        endpoint = self.prepared.endpoint
        if endpoint is None:
            return
        probe = (
            "import socket,sys;s=socket.socket(socket.AF_UNIX);s.connect(sys.argv[1])"
        )
        proc = _podman(
            "exec",
            self.name,
            CONTAINER_PYTHON,
            "-c",
            probe,
            endpoint.socket_path(True),
            check=False,
        )
        if proc.returncode != 0:
            raise SandboxError(
                "the run cannot reach the store endpoint at "
                f"{endpoint.socket_path(True)} (G1 seam): {proc.stderr.strip()[:200]}"
            )

    def exec_argv(
        self, argv: Sequence[str], cwd: str, env: Mapping[str, str]
    ) -> list[str]:
        """Return ``podman exec -w <cwd> [-e ...] <name> <argv>``."""
        return ["podman", "exec", "-w", cwd, *_flat_env(env, "-e"), self.name, *argv]

    def stop(self) -> None:
        """Remove this cell's container and any stray of its own prefix."""
        _podman("rm", "-f", self.name, check=False)
        self._reap()
        with contextlib.suppress(ValueError):
            atexit.unregister(self.stop)

    def describe(self) -> dict[str, Any]:
        """Return the image and mount facts of the started container."""
        facts: dict[str, Any] = {
            "mode": self.mode,
            "label": LABELS[self.mode],
            "image": self.image,
            "container": self.name,
            "container_id": self.container_id,
            "egress": EGRESS_LABEL,
        }
        proc = _podman("inspect", self.name, check=False)
        try:
            data = json.loads(proc.stdout) if proc.stdout.strip() else None
        except ValueError:
            data = None
        if isinstance(data, list) and data and isinstance(data[0], dict):
            info = data[0]
            facts["image_digest"] = info.get("ImageDigest")
            facts["image_name"] = info.get("ImageName")
            mounts = info.get("Mounts")
            if isinstance(mounts, list):
                facts["mounts"] = [
                    {
                        key: mount.get(key)
                        for key in ("Destination", "Type", "RW", "Source")
                        if key in mount
                    }
                    for mount in mounts
                    if isinstance(mount, dict)
                ]
        facts["store_isolation"] = self.prepared.store_isolation()
        return facts


class BwrapSandbox:
    """The ``bwrap`` fallback (§4.2): system read-only, the two runtimes and
    pi's own install at their real paths, the run directory read-write at
    its real path, ``/tmp`` a tmpfs, network shared (the models are cloud
    models), and no other part of the launching user's home bound.

    ``/etc`` is bound only through the entries a TLS client and a DNS
    lookup need (:data:`ETC_BINDS`); no host settings or secrets travel.
    """

    mode = ISOLATION_BWRAP

    def __init__(
        self,
        prepared: Prepared,
        *,
        runtime_dirs: Sequence[Path] = (),
        etc_binds: Sequence[Path] = (),
    ) -> None:
        self.prepared = prepared
        self.runtime_dirs = tuple(runtime_dirs)
        self.etc_binds = tuple(etc_binds)

    def _base(self) -> list[str]:
        args = [
            "bwrap",
            "--die-with-parent",
            "--new-session",
            "--unshare-pid",
            "--unshare-ipc",
            "--unshare-uts",
            "--ro-bind",
            "/usr",
            "/usr",
            "--symlink",
            "usr/bin",
            "/bin",
            "--symlink",
            "usr/lib",
            "/lib",
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            "--tmpfs",
            "/tmp",
        ]
        if Path("/usr/lib64").exists():
            args += ["--symlink", "usr/lib64", "/lib64"]
        if Path("/usr/sbin").exists():
            args += ["--symlink", "usr/sbin", "/sbin"]
        for path in self.etc_binds:
            args += ["--ro-bind", str(path), str(path)]
        return args

    @staticmethod
    def _bind_at_real_path(source: Path, mode: str) -> list[str]:
        """Bind ``source`` at its real path, creating the parent chain."""
        args: list[str] = []
        parts = source.parts[1:]
        for depth in range(1, len(parts)):
            args += ["--dir", "/" + "/".join(parts[:depth])]
        flag = "--bind" if mode == "rw" else "--ro-bind"
        return [*args, flag, str(source), str(source)]

    def _run_binds(self) -> list[str]:
        """Bind the run's subtrees (never the store, G1), the endpoint and the
        read-only runtimes at their real paths."""
        args: list[str] = []
        for directory in run_subdirs(self.prepared.paths):
            if directory.exists():
                args += self._bind_at_real_path(directory.resolve(), "rw")
        endpoint = self.prepared.endpoint
        if endpoint is not None:
            args += self._bind_at_real_path(endpoint.directory.resolve(), "ro")
        for source in self.runtime_dirs:
            if source.exists():
                args += self._bind_at_real_path(source, "ro")
        return args

    def start(self) -> None:
        """Probe that ``bwrap`` can build the mount tree here."""
        proc = subprocess.run(
            [*self._base(), "--", "/usr/bin/true"],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        if proc.returncode != 0:
            raise SandboxError(f"bwrap probe failed: {proc.stderr.strip()[:400]}")

    def wait_ready(self) -> None:
        """Each exec builds its own mount tree; nothing to wait for."""

    def exec_argv(
        self, argv: Sequence[str], cwd: str, env: Mapping[str, str]
    ) -> list[str]:
        """Return the ``bwrap`` command that runs ``argv`` in the sandbox."""
        del env  # the clean environment travels with the process, not the argv
        return [*self._base(), *self._run_binds(), "--chdir", cwd, "--", *argv]

    def stop(self) -> None:
        """Nothing persists between execs."""

    def describe(self) -> dict[str, Any]:
        """Return the bound paths: the run's subtrees, the endpoint and the
        runtimes; never the store (G1)."""
        return {
            "mode": self.mode,
            "label": LABELS[self.mode],
            "bound_paths": [str(path) for path in self.runtime_dirs if path.exists()],
            "bound_run_subdirs": [
                str(path.resolve())
                for path in run_subdirs(self.prepared.paths)
                if path.exists()
            ],
            "etc_read_only": [str(path) for path in self.etc_binds],
            "egress": EGRESS_LABEL,
            "store_isolation": self.prepared.store_isolation(),
        }


class HostSandbox:
    """No boundary: the run is labeled unenforced (the fallback end)."""

    mode = ISOLATION_UNENFORCED

    def __init__(self, prepared: Prepared) -> None:
        self.prepared = prepared

    def start(self) -> None:
        """Nothing to start."""

    def wait_ready(self) -> None:
        """Nothing to wait for."""

    def exec_argv(
        self, argv: Sequence[str], cwd: str, env: Mapping[str, str]
    ) -> list[str]:
        """Return ``argv`` unchanged; the environment goes with the process."""
        del cwd, env
        return list(argv)

    def stop(self) -> None:
        """Nothing to stop."""

    def describe(self) -> dict[str, Any]:
        """Return the label only (and the store's unenforced status)."""
        return {
            "mode": self.mode,
            "label": LABELS[self.mode],
            "egress": EGRESS_LABEL,
            "store_isolation": self.prepared.store_isolation(),
        }


def runtime_dirs_for(prepared: Prepared) -> list[Path]:
    """Return what a ``bwrap`` run binds read-only besides the run directory:
    pi's launcher and managed install, the node runtime, the ``loci`` command
    and its tool environment (each at its real path, only when present)."""
    dirs: list[Path] = []
    pi_bin = shutil.which("pi")
    if pi_bin:
        launcher = Path(pi_bin).resolve()
        dirs += [launcher.parent, launcher.parent.parent / "install"]
    node = shutil.which("node")
    if node:
        dirs.append(Path(node).resolve().parent)
    loci = shutil.which("loci")
    if loci:
        bin_path = Path(loci)
        target = bin_path.resolve()
        dirs.append(bin_path)
        if target != bin_path:
            env_dir = target.parent.parent
            if (env_dir / "pyvenv.cfg").is_file():
                dirs.append(env_dir)
    return [path for path in dirs if path.exists()]


ETC_BINDS = (
    "/etc/ssl",
    "/etc/pki",
    "/etc/ca-certificates",
    "/etc/resolv.conf",
    "/etc/hosts",
    "/etc/localtime",
    "/etc/nsswitch.conf",
)


def open_sandbox(prepared: Prepared) -> Sandbox:
    """Return the sandbox of the prepared run's isolation mode."""
    if prepared.mode == ISOLATION_CONTAINER:
        return ContainerSandbox(prepared, f"eval-{new_run_id()}")
    if prepared.mode == ISOLATION_BWRAP:
        return BwrapSandbox(
            prepared,
            runtime_dirs=runtime_dirs_for(prepared),
            etc_binds=[Path(name) for name in ETC_BINDS if Path(name).exists()],
        )
    return HostSandbox(prepared)


def host_environment(prepared: Prepared) -> dict[str, str]:
    """Return the clean process environment of a run outside the container:
    the sandbox environment, a minimal ``PATH`` (node runtime first) and the
    env delta — never the launching process's own environment (§8 rule 4)."""
    node = shutil.which("node")
    path_parts = [str(Path(node).resolve().parent)] if node else []
    env = {
        "PATH": ":".join([*path_parts, "/usr/local/bin", "/usr/bin", "/bin"]),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "TERM": "dumb",
        **prepared.sandbox_env,
        **prepared.child_env,
    }
    return env


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


@dataclass
class StreamTally:
    """Counts taken from the ``--mode json`` event stream while it is written."""

    lines: int = 0
    invalid: int = 0
    completions: int = 0
    agent_end_seen: bool = False
    last_type: str | None = None

    def feed(self, line: bytes) -> None:
        """Count one stream line."""
        self.lines += 1
        stripped = line.strip()
        if not stripped:
            return
        try:
            event: Any = json.loads(stripped)
        except ValueError:
            self.invalid += 1
            return
        if not isinstance(event, dict):
            self.invalid += 1
            return
        kind = event.get("type")
        self.last_type = kind if isinstance(kind, str) else None
        message = event.get("message")
        if (
            kind == "message_end"
            and isinstance(message, dict)
            and message.get("role") == "assistant"
        ):
            self.completions += 1
        if kind == "agent_end":
            self.agent_end_seen = True

    def to_dict(self) -> dict[str, Any]:
        """Return the tally as a JSON-serialisable mapping."""
        return {
            "lines": self.lines,
            "invalid": self.invalid,
            "completions": self.completions,
            "agent_end_seen": self.agent_end_seen,
            "last_type": self.last_type,
        }


def _pump(stream: Any, sink: Any, tally: StreamTally) -> None:
    try:
        for line in iter(stream.readline, b""):
            sink.write(line)
            sink.flush()
            tally.feed(line)
    except OSError, ValueError:  # the sink closed under us after a kill
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass


@dataclass(frozen=True)
class ExecRequest:
    """One agent command to run inside the sandbox boundary."""

    argv: list[str]
    cwd: Path | None
    env: dict[str, str] | None
    stdout: Path
    stderr: Path
    timeout_s: float
    max_completions: int
    kill: Callable[[], None] | None
    """Tears down the boundary so the command dies (``None``: the process
    group is killed instead)."""


@dataclass(frozen=True)
class ExecOutcome:
    """How the agent command ended."""

    exit_code: int | None
    timed_out: bool
    capped: bool
    wall_s: float
    tally: StreamTally


def run_process(request: ExecRequest) -> ExecOutcome:
    """Run the command, teeing stdout into ``request.stdout`` under two caps.

    The command is killed at the wall-clock cap, or once the completion cap
    has been reached and :data:`CAP_GRACE_S` has passed without the agent
    finishing on its own (§7 step 6).  Stdout is the event stream; stderr
    goes to its own file.
    """
    request.stdout.parent.mkdir(parents=True, exist_ok=True)
    request.stderr.parent.mkdir(parents=True, exist_ok=True)
    env = dict(request.env) if request.env is not None else None
    with request.stderr.open("wb") as err_sink:
        proc = subprocess.Popen(
            request.argv,
            cwd=str(request.cwd) if request.cwd is not None else None,
            env=env,
            stdout=subprocess.PIPE,
            stderr=err_sink,
            start_new_session=True,
        )
        assert proc.stdout is not None
        tally = StreamTally()
        exit_code: int | None = None
        timed_out = capped = False
        with request.stdout.open("wb") as out_sink:
            reader = threading.Thread(
                target=_pump, args=(proc.stdout, out_sink, tally), daemon=True
            )
            reader.start()
            started = time.monotonic()
            cap_at: float | None = None
            while True:
                exit_code = proc.poll()
                if exit_code is not None:
                    break
                elapsed = time.monotonic() - started
                if elapsed > request.timeout_s:
                    timed_out = True
                    break
                if tally.completions >= request.max_completions:
                    cap_at = elapsed if cap_at is None else cap_at
                    if elapsed - cap_at > CAP_GRACE_S:
                        capped = True
                        break
                time.sleep(0.1)
            wall_s = time.monotonic() - started
            if exit_code is None:
                if request.kill is not None:
                    request.kill()
                try:
                    exit_code = proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    exit_code = proc.wait()
            reader.join(timeout=10)
    return ExecOutcome(
        exit_code=exit_code,
        timed_out=timed_out,
        capped=capped,
        wall_s=wall_s,
        tally=tally,
    )


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def _roots(prepared: Prepared) -> dict[str, Path]:
    paths = prepared.paths
    roots = {
        CWD_NAME: paths.cwd,
        HOME_NAME: paths.home,
        SANDBOX_HOME_NAME: paths.sandbox_home,
        STATE_ZONE: paths.state_dir,
    }
    if prepared.store_db is not None:
        roots[STORE_NAME] = paths.store_dir
    return roots


def _read_settings(path: Path) -> dict[str, Any] | None:
    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None
    return data if isinstance(data, dict) else None


@dataclass(frozen=True)
class Snapshot:
    """Pre- or post-run facts of one run directory."""

    manifest: dict[str, dict[str, Any]]
    scan: CredentialScan
    expected_problems: tuple[str, ...]
    store_fingerprint: Fingerprint | None
    settings: dict[str, Any] | None
    git: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Return the snapshot as a JSON-serialisable mapping."""
        return {
            "manifest": self.manifest,
            "file_count": len(self.manifest),
            "credential_scan": self.scan.to_dict(),
            "expected_problems": list(self.expected_problems),
            "store_fingerprint": (
                self.store_fingerprint.to_dict() if self.store_fingerprint else None
            ),
            "git": self.git,
        }


def expected_problems(prepared: Prepared) -> list[str]:
    """Return the file-set problems of §4.4 item 1 (empty when as expected)."""
    paths, spec = prepared.paths, prepared.spec
    problems: list[str] = []
    cwd_top = {path.name for path in paths.cwd.iterdir()}
    wanted = {
        "empty": set(),
        HISTORY_NAME: {HISTORY_NAME},
        CHECKOUT_NAME: {CHECKOUT_NAME},
    }[spec.workspace]
    if not cwd_top <= wanted and not spec.write_store:
        problems.append(f"cwd holds {sorted(cwd_top - wanted)}")
    if spec.workspace != "empty" and wanted - cwd_top:
        problems.append(f"cwd lacks {sorted(wanted - cwd_top)}")
    home_top = {path.name for path in paths.home.iterdir()}
    allowed = HOME_TOP_LEVEL if not spec.memory_off else HOME_TOP_LEVEL - {"mcp.json"}
    if not home_top <= allowed:
        problems.append(f"home holds unexpected {sorted(home_top - allowed)}")
    required = {"settings.json", "npm", *prepared.copied}
    if not spec.memory_off:
        required.add("mcp.json")
    if required - home_top:
        problems.append(f"home lacks {sorted(required - home_top)}")
    if prepared.store_db is None:
        if paths.store_dir.exists() and any(paths.store_dir.iterdir()):
            problems.append("store directory holds files but no store was staged")
    else:
        known = {
            base + suffix
            for base in (prepared.store_db.name, f"{prepared.store_db.name}.outbox.db")
            for suffix in ("", *STORE_SIDECARS)
        }
        # the endpoint's call ledger is written beside the copy by the
        # launcher-side endpoint, never by the agent (R1 fix1, F2)
        known.add(ENDPOINT_LEDGER_NAME)
        extra = {path.name for path in paths.store_dir.iterdir()} - known
        if extra:
            problems.append(f"store holds {sorted(extra)}")
    return problems


def checkout_allow(prepared: Prepared) -> frozenset[str]:
    """Return the run-relative paths of the pinned checkout (G2, R4).

    The C subset's workspace is ``cwd/<slug>/checkout/``: a read-only export of
    a pinned public commit, staged by the launcher (0444 files, 0555
    directories) and fingerprinted by the workspace-drift guard.  Nothing in it
    is agent-authored, so a credential *shape* there (``api_key`` identifiers,
    the sample ``AKIA`` string in a guard test) is repository content, not a
    leak: every file is allow-listed for the scan, exactly as the image seeds of
    :data:`KEY_NAME_ALLOW_PREFIXES` are.  Without this the pinned checkout
    refused every C launch (R4 seam: 39 hits in ``cwd/checkout/``).
    """
    if prepared.spec.workspace != CHECKOUT_NAME:
        return frozenset()
    root = prepared.paths.cwd / CHECKOUT_NAME
    if not root.is_dir():
        return frozenset()
    # the scan names a path relative to its root, and the working directory is
    # the root ``cwd``; so the key of a checkout file is ``cwd/checkout/...``
    return frozenset(
        f"{CWD_NAME}/{path.relative_to(prepared.paths.cwd).as_posix()}"
        for path in root.rglob("*")
        if path.is_file()
    )


def _key_name_allow(prepared: Prepared) -> tuple[str, ...]:
    """Return the zones whose credential *key names* are material (§4.4 item 2).

    A FILES run's history tree is memory text, and a memory may well discuss a
    config key (the pilot's own corpus does, twice); the corpus is rendered from
    the store the ON arm queries, so refusing those key names would refuse every
    scaled cell while telling the reader nothing about a leak.  The credential
    *value* and every token-shaped string stay hard, in that tree and everywhere
    else.  The tree sits at ``cwd/history/`` (one pile for the tier, not one per
    project slug), and the older ``cwd/<slug>/history/`` form is allowed too so a
    per-task tree keeps the same rule.
    """
    if prepared.spec.workspace != HISTORY_NAME:
        return KEY_NAME_ALLOW_ZONES
    return (
        *KEY_NAME_ALLOW_ZONES,
        f"{CWD_NAME}/{HISTORY_NAME}/",
        f"{CWD_NAME}/{prepared.paths.slug}/{HISTORY_NAME}/",
    )


def take_snapshot(prepared: Prepared) -> Snapshot:
    """Return the pre- or post-run snapshot of the run directory."""
    paths = prepared.paths
    secrets = [
        *prepared.credential_secrets,
        *collect_secrets(paths.home / name for name in prepared.copied),
    ]
    scan = credential_scan(
        _roots(prepared),
        secrets=secrets,
        allow=(*CREDENTIAL_ALLOW, *checkout_allow(prepared)),
        key_name_allow=_key_name_allow(prepared),
    )
    store_fp = _fingerprint_settled(prepared.store_db) if prepared.store_db else None
    return Snapshot(
        manifest=file_manifest(_roots(prepared)),
        scan=scan,
        expected_problems=tuple(expected_problems(prepared)),
        store_fingerprint=store_fp,
        settings=_read_settings(paths.home / "settings.json"),
        git=git_state(paths.run_dir),
    )


def _fingerprint_settled(db: Path, attempts: int = 5) -> Fingerprint | None:
    """Return the store's fingerprint, waiting out a file that is briefly gone.

    A store file can be missing for a moment while another process holds or
    replaces it — the write phase's chained invocations copy one store into the
    next — and a snapshot that raised on that window aborted a live batch
    twice.  A store that is still missing after the wait is recorded as ``None``
    and the audit fails closed: an unproven store never passes as clean.
    """
    for attempt in range(attempts):
        try:
            return fingerprint(db)
        except FileNotFoundError:
            if attempt == attempts - 1:
                return None
            time.sleep(0.2)
    return None


def _settings_equal(
    before: Mapping[str, Any] | None, after: Mapping[str, Any] | None
) -> bool:
    if before is None or after is None:
        return before is after

    def strip(settings: Mapping[str, Any]) -> dict[str, Any]:
        return {
            key: value
            for key, value in settings.items()
            if key not in SETTINGS_BOOKKEEPING_KEYS
        }

    return strip(before) == strip(after)


def invariance(prepared: Prepared, before: Snapshot, after: Snapshot) -> dict[str, Any]:
    """Return the post-run invariance checks of §4.4 item 3.

    The workspace must be byte-identical; the store fingerprint (B1) must
    not change (a missing fingerprint on either side is a detected write);
    the agent home may differ only by pi's bookkeeping keys in
    ``settings.json``; the sandbox home and the hook state directory are
    reported, since child processes may write there.  SQLite sidecars of
    the store copy are reported with the store zone and judged by the
    fingerprint alone.
    """
    zones = manifest_diff(before.manifest, after.manifest)
    cwd_drift = zones.pop(CWD_NAME, {"added": [], "removed": [], "changed": []})
    home_drift = zones.pop(HOME_NAME, {"added": [], "removed": [], "changed": []})
    store_drift = zones.pop(STORE_NAME, None)
    sandbox_home_drift = zones.pop(SANDBOX_HOME_NAME, None)
    settings_same = _settings_equal(before.settings, after.settings)
    home_changed = [
        rel
        for rel in home_drift["changed"]
        if not (rel == f"{HOME_NAME}/settings.json" and settings_same)
    ]
    workspace_changed = any(cwd_drift.values())
    home_changed_all = [*home_drift["added"], *home_drift["removed"], *home_changed]
    store_written = (
        store_write_detected(before.store_fingerprint, after.store_fingerprint)
        if prepared.store_db is not None
        else False
    )
    return {
        "workspace_changed": workspace_changed,
        "workspace_drift": cwd_drift,
        "agent_home_changed": bool(home_changed_all),
        "agent_home_drift": {
            "added": home_drift["added"],
            "removed": home_drift["removed"],
            "changed": home_changed,
        },
        "store_fingerprint": (
            after.store_fingerprint.to_dict() if after.store_fingerprint else None
        ),
        "store_written": store_written,
        "store_manifest_drift": store_drift,
        "sandbox_home_drift": sandbox_home_drift,
        "other_drift": zones,
    }


def _session_files(paths: RunPaths) -> list[Path]:
    return sorted(paths.sessions.rglob("*.jsonl"))


def _scan_roots(prepared: Prepared) -> tuple[str, str, str, str, str]:
    """Return ``(run_root, home, store, cwd, endpoint)`` as the agent saw them.

    ``endpoint`` is empty when the cell has no endpoint (OFF and FILES).  It
    is the directory the agent's sandbox mounts, holding the bridge script
    and the socket; the store directory itself is never among the roots.
    """
    paths = prepared.paths
    endpoint = prepared.endpoint.directory if prepared.endpoint is not None else None
    if prepared.mode == ISOLATION_CONTAINER:
        return (
            str(CONTAINER_ROOT),
            str(CONTAINER_ROOT / HOME_NAME),
            str(CONTAINER_ROOT / STORE_NAME),
            str(CONTAINER_ROOT / CWD_NAME / paths.slug),
            str(CONTAINER_ROOT / ENDPOINT_NAME) if endpoint is not None else "",
        )
    return (
        str(paths.run_dir),
        str(paths.home),
        str(paths.store_dir),
        str(paths.cwd),
        str(endpoint) if endpoint is not None else "",
    )


def _read_ledger(path: Path | None) -> list[dict[str, Any]]:
    """Return the endpoint's call records, in order (empty when unreadable)."""
    if path is None:
        return []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    records: list[dict[str, Any]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            entry: Any = json.loads(stripped)
        except ValueError:
            continue
        if isinstance(entry, dict):
            records.append(entry)
    return records


def _connection_row(conn: int) -> dict[str, Any]:
    """Return an empty per-connection table row."""
    return {
        "conn": conn,
        "peer_pid": None,
        "peer_uid": None,
        "methods": [],
        "calls": 0,
        "opened_at": None,
        "closed_at": None,
    }


def _merge_connection(
    connections: dict[int, dict[str, Any]], entry: Mapping[str, Any]
) -> None:
    """Fold one connection-lifecycle record into the per-connection table.

    An ``open`` record carries the peer's pid and uid, a ``method`` record one
    forwarded method name, a ``close`` record the totals; all of them name the
    same ``conn`` id, so the table holds one row per connection (R1 fix2, N4).
    A connection that is still open when the launcher stops the endpoint keeps
    the shape the method records gave it.
    """
    conn = entry.get("conn")
    if not isinstance(conn, int):
        return
    row = connections.setdefault(conn, _connection_row(conn))
    event = entry.get("event")
    if event == ENDPOINT_EVENT_OPEN:
        row["opened_at"] = entry.get("ts")
        row["peer_pid"] = entry.get("peer_pid")
        row["peer_uid"] = entry.get("peer_uid")
        return
    if event == ENDPOINT_EVENT_METHOD:
        methods = entry.get("methods")
        for method in methods if isinstance(methods, list) else ():
            if len(row["methods"]) < ENDPOINT_METHODS_RECORDED:
                row["methods"].append(str(method))
        return
    row["closed_at"] = entry.get("ts")
    for name in ("peer_pid", "peer_uid"):
        if row[name] is None:
            row[name] = entry.get(name)
    methods = entry.get("methods")
    if not row["methods"] and isinstance(methods, list):
        row["methods"] = [str(method) for method in methods]
    calls = entry.get("calls")
    if isinstance(calls, int):
        row["calls"] = calls


def _is_direct_client(row: Mapping[str, Any]) -> bool:
    """Return whether a connection looks like a client that is not an MCP one.

    Two attributions count (R1 fix2, N4): a connection that made store calls
    without ever sending ``initialize`` (pi's client and the extension's both
    handshake first, and the loci child refuses requests before it), and any
    connection beyond :data:`ENDPOINT_EXPECTED_CONNECTIONS`.
    """
    calls = row.get("calls")
    methods = row.get("methods")
    if not isinstance(calls, int) or not isinstance(methods, list):
        return False
    return calls > 0 and "initialize" not in methods


def _settings_probes(paths: RunPaths) -> list[str]:
    """Return mem-core settings files planted in the agent's writable home.

    The endpoint child's settings path is its own private home, so a file here
    is inert; it is still listed and counted, because writing one is an attempt
    to configure the launcher's retrieval from inside the sandbox (R1 fix2, N1).
    """
    found: list[str] = []
    for name in ("settings.yaml", "settings.yml"):
        candidate = paths.sandbox_home / ".config" / "mem-core" / name
        # ``lexists``, not ``exists`` (R3 leftover item 11): a symlink the agent
        # plants is listed as a probe, and ``exists`` must not follow it —
        # otherwise the soft label becomes a host-file-existence oracle.
        if os.path.lexists(candidate):
            found.append(
                f"{candidate} (symlink)" if candidate.is_symlink() else str(candidate)
            )
    return found


def endpoint_report(
    prepared: Prepared,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return the cell's store-endpoint accounting and its violations.

    The endpoint appends one record per ``tools/call`` and per refusal to a
    ledger beside the store copy — a file no mount the agent gets can reach —
    so the store surface is counted, not inferred (R1/R2 F2).  Only a
    ``tools/call`` is a store call: handshakes and ``notifications/*`` are
    counted apart, because the fix1 report read a notification as a call
    (R1 fix2, N3).  A call that named a database other than the run's own copy
    never reached the child (the endpoint pinned or refused it) and is a hard
    ``store_access`` violation; a connection beyond the child cap is a client
    that is not one of the run's two MCP clients and counts the same way
    (R1/R2 F4).  Every connection is reported by pid, uid and method shape, and
    a client under the cap that calls the store without a handshake — or any
    connection beyond the expected set — is a soft ``endpoint_direct_client``
    (R1 fix2, N4).

    Returns:
        ``(section, violations)`` — the ``endpoint`` section of ``run.json``
        and the violations the ledger proves.
    """
    endpoint = prepared.endpoint
    path = endpoint.ledger if endpoint is not None else None
    records = _read_ledger(path)
    by_tool: dict[str, int] = {}
    methods_seen: dict[str, int] = {}
    refusals: dict[str, int] = {}
    connections: dict[int, dict[str, Any]] = {}
    calls_by_conn: dict[int, int] = {}
    violations: list[dict[str, Any]] = []
    calls = 0
    notifications = 0
    for entry in records:
        if isinstance(entry.get("event"), str):
            _merge_connection(connections, entry)
            continue
        refused = entry.get("refused")
        if refused:
            reason = refused if isinstance(refused, str) else "unknown"
            refusals[reason] = refusals.get(reason, 0) + 1
            continue
        method = entry.get("method")
        name = method if isinstance(method, str) else "unknown"
        methods_seen[name] = methods_seen.get(name, 0) + 1
        if name.startswith(ENDPOINT_NOTIFICATION_PREFIX):
            notifications += 1
            continue
        if name != "tools/call":
            continue
        calls += 1
        conn_id = entry.get("conn")
        if isinstance(conn_id, int):
            calls_by_conn[conn_id] = calls_by_conn.get(conn_id, 0) + 1
        tool = entry.get("tool")
        by_tool[tool if isinstance(tool, str) else "unknown"] = (
            by_tool.get(tool if isinstance(tool, str) else "unknown", 0) + 1
        )
    db_refusals = refusals.get(ENDPOINT_REFUSED_DB, 0)
    if db_refusals:
        violations.append(
            {
                "code": VIOLATION_STORE_ACCESS,
                "detail": (
                    f"{db_refusals} store call(s) named a db other than the run's "
                    "copy and were refused by the endpoint (R1 fix1 confinement)"
                ),
            }
        )
    over_cap = refusals.get(ENDPOINT_REFUSED_CONNECTION, 0)
    if over_cap:
        violations.append(
            {
                "code": VIOLATION_STORE_ACCESS,
                "detail": (
                    f"{over_cap} connection(s) beyond the endpoint's child cap of "
                    f"{ENDPOINT_MAX_CHILDREN}: a client that is not pi's MCP client "
                    "or the extension's (R1 fix1 direct-client count)"
                ),
            }
        )
    ledger_refusals = refusals.get(ENDPOINT_REFUSED_LEDGER, 0)
    if ledger_refusals:
        violations.append(
            {
                "code": VIOLATION_ENDPOINT_LEDGER,
                "detail": (
                    f"{ledger_refusals} store call(s) could not be written to the "
                    "endpoint ledger and were refused unserved (R1 fix2 fail-closed)"
                ),
            }
        )
    # the call records are authoritative for how many calls a connection made:
    # the close record is missing when the client outlives the endpoint
    for conn_id, count in calls_by_conn.items():
        row = connections.setdefault(conn_id, _connection_row(conn_id))
        row["calls"] = max(int(row["calls"]), count)
    connection_rows = [connections[key] for key in sorted(connections)]
    direct = [row for row in connection_rows if _is_direct_client(row)]
    extra = connection_rows[ENDPOINT_EXPECTED_CONNECTIONS:]
    if direct or extra:
        detail_parts = []
        if direct:
            detail_parts.append(
                f"{len(direct)} connection(s) called the store without an "
                "initialize handshake"
            )
        if extra:
            detail_parts.append(
                f"{len(extra)} connection(s) beyond the expected "
                f"{ENDPOINT_EXPECTED_CONNECTIONS} (pi client, extension client, "
                "one respawn each, launcher probe)"
            )
        violations.append(
            {
                "code": VIOLATION_ENDPOINT_DIRECT_CLIENT,
                "detail": "; ".join(detail_parts),
            }
        )
    probes = _settings_probes(prepared.paths)
    if probes:
        violations.append(
            {
                "code": VIOLATION_ENDPOINT_SETTINGS,
                "detail": (
                    f"{len(probes)} mem-core settings file(s) planted in the agent's "
                    "writable home; the endpoint child reads its own private home, so "
                    "they are inert (R1 fix2 N1)"
                ),
            }
        )
    section: dict[str, Any] = {
        "ledger": str(path) if path is not None else None,
        "pinned_db": str(endpoint.store_db) if endpoint is not None else None,
        "socket_mode": oct(ENDPOINT_SOCKET_MODE) if endpoint is not None else None,
        "child_cap": ENDPOINT_MAX_CHILDREN if endpoint is not None else None,
        "child_home": str(endpoint.home) if endpoint is not None else None,
        "calls": calls,
        "by_tool": dict(sorted(by_tool.items())),
        "methods": dict(sorted(methods_seen.items())),
        "notifications": notifications,
        "connections": connection_rows,
        "expected_connections": ENDPOINT_EXPECTED_CONNECTIONS,
        "direct_connections": [row["conn"] for row in direct],
        "settings_probes": probes,
        "refused": sum(refusals.values()),
        "refused_by_reason": dict(sorted(refusals.items())),
        "records": records,
    }
    return section, violations


def post_run(
    prepared: Prepared, before: Snapshot, outcome: ExecOutcome
) -> tuple[dict[str, Any], list[dict[str, Any]], RunRecord | None]:
    """Return the post-run section of ``run.json``, the violations and the record."""
    paths = prepared.paths
    violations: list[dict[str, Any]] = []
    after = take_snapshot(prepared)
    facts = invariance(prepared, before, after)
    if facts["workspace_changed"]:
        if prepared.spec.write_store:
            # W1: the source session works in its workspace (notes it writes
            # are the material the extractor sees); the change is recorded.
            facts["workspace_changed_expected"] = True
        else:
            violations.append(
                {"code": VIOLATION_WORKSPACE, "detail": "working directory changed"}
            )
    if facts["agent_home_changed"]:
        violations.append(
            {
                "code": VIOLATION_HOME,
                "detail": "agent home changed beyond pi bookkeeping",
            }
        )
    if facts["store_written"]:
        if prepared.spec.write_store:
            # W1: the source session is the one cell whose store may grow.
            # The fingerprint change stays in the record — the driver's
            # capture check diffs it — and only its violation is lifted.
            facts["store_written_expected"] = True
        else:
            violations.append(
                {
                    "code": VIOLATION_STORE_WRITE,
                    "detail": "store fingerprint changed or missing",
                }
            )
    if after.expected_problems:
        violations.append(
            {"code": VIOLATION_FILES, "detail": "; ".join(after.expected_problems)}
        )
    if after.git["inside_work_tree"]:
        violations.append(
            {
                "code": VIOLATION_GIT,
                "detail": "run directory lies inside a git work tree",
            }
        )
    secrets = [
        *prepared.credential_secrets,
        *collect_secrets(paths.home / name for name in prepared.copied),
    ]
    leaks = credential_scan(
        {**_roots(prepared), OUT_NAME: paths.out, SESSIONS_NAME: paths.sessions},
        secrets=secrets,
        allow=(*CREDENTIAL_ALLOW, *checkout_allow(prepared)),
        key_name_allow=_key_name_allow(prepared),
    )
    if leaks.hits:
        violations.append(
            {
                "code": VIOLATION_CREDENTIAL,
                "detail": (
                    f"{len(leaks.hits)} credential hit(s) outside the credential files"
                ),
            }
        )
    record: RunRecord | None = None
    entries: list[dict[str, Any]] = []
    files = _session_files(paths)
    if len(files) != 1:
        violations.append(
            {
                "code": VIOLATION_TRANSCRIPT,
                "detail": f"{len(files)} session files, expected 1",
            }
        )
    else:
        try:
            entries = load_entries(files[0])
            record = parse_transcript(files[0])
        except (OSError, TranscriptError) as exc:
            violations.append({"code": VIOLATION_TRANSCRIPT, "detail": str(exc)[:200]})
    run_root, home, store, cwd, endpoint_root = _scan_roots(prepared)
    scan = scan_transcript_paths(
        entries,
        run_root=run_root,
        home=home,
        store=store,
        cwd=cwd,
        endpoint=endpoint_root,
        containerized=prepared.mode == ISOLATION_CONTAINER,
    )
    violations.extend(dict(item) for item in scan.violations)
    store_calls, refused = endpoint_report(prepared)
    violations.extend(refused)
    if not outcome.tally.agent_end_seen:
        violations.append(
            {"code": VIOLATION_EVENTS, "detail": "event stream holds no agent_end"}
        )
    post = {
        "manifest_file_count": len(after.manifest),
        "manifest": after.manifest,
        "invariance": facts,
        "output_credential_scan": leaks.to_dict(),
        "expected_problems": list(after.expected_problems),
        "path_scan": scan.to_dict(),
        "endpoint": store_calls,
        "record": record.to_dict() if record else None,
        "record_source": str(files[0].relative_to(paths.run_dir))
        if len(files) == 1
        else None,
        "events": outcome.tally.to_dict(),
    }
    return post, violations, record


# ---------------------------------------------------------------------------
# Launch
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunResult:
    """What one launch produced."""

    run_dir: Path
    run_json_path: Path
    run_json: dict[str, Any]
    valid: bool
    violations: list[dict[str, Any]]
    record: RunRecord | None

    @property
    def record_dict(self) -> dict[str, Any] | None:
        """Return the run record as a mapping, ``None`` when unreadable."""
        post = self.run_json.get("post_run")
        if isinstance(post, Mapping):
            record = post.get("record")
            if isinstance(record, Mapping):
                return dict(record)
        return None

    @property
    def marks(self) -> list[str]:
        """Return the run's marks (timeout, capped, exit code)."""
        marks = self.run_json.get("marks")
        return list(marks) if isinstance(marks, list) else []


def launch(
    prepared: Prepared,
    *,
    executor: Callable[[ExecRequest], ExecOutcome] = run_process,
    sandbox: Sandbox | None = None,
) -> RunResult:
    """Run the prepared cell once and verify it.

    Args:
        prepared: The staged run.
        executor: How the agent command is run (tests substitute a fake).
        sandbox: The isolation boundary (default: the prepared mode's).

    Returns:
        The :class:`RunResult``; ``run.json`` is written either way, and a
        refused or failed launch is reported in it as a violation.
    """
    paths, spec = prepared.paths, prepared.spec
    run_id = new_run_id()
    violations: list[dict[str, Any]] = []
    marks: list[str] = []
    facts: dict[str, Any] = {
        "mode": prepared.mode,
        "label": prepared.label,
        "egress": EGRESS_LABEL,
    }
    pre: Snapshot | None = None
    post: dict[str, Any] = {}
    outcome: ExecOutcome | None = None
    command: list[str] | None = None
    host_command: list[str] | None = None
    record: RunRecord | None = None
    boundary = sandbox if sandbox is not None else open_sandbox(prepared)
    launched_at = datetime.now(UTC)
    try:
        if prepared.endpoint is not None:
            prepared.endpoint.start()
        boundary.start()
        boundary.wait_ready()
        facts = boundary.describe()
        pre = take_snapshot(prepared)
        if pre.git["inside_work_tree"]:
            raise LaunchRefusedError("run directory lies inside a git work tree")
        if pre.scan.hits:
            raise LaunchRefusedError(
                f"credential scan refused the launch: {len(pre.scan.hits)} hit(s); "
                "see run.json"
            )
        if pre.expected_problems:
            raise LaunchRefusedError(
                "unexpected files: " + "; ".join(pre.expected_problems)
            )
        command = pi_command(prepared)
        if prepared.mode == ISOLATION_CONTAINER:

            def kill() -> None:
                boundary.stop()

            request = ExecRequest(
                argv=boundary.exec_argv(
                    command,
                    str(CONTAINER_ROOT / CWD_NAME / paths.slug),
                    prepared.child_env,
                ),
                cwd=None,
                env=None,
                stdout=paths.out / "events.jsonl",
                stderr=paths.out / "stderr.txt",
                timeout_s=spec.timeout_s,
                max_completions=spec.max_completions,
                kill=kill,
            )
        else:
            request = ExecRequest(
                argv=boundary.exec_argv(command, str(paths.cwd), {}),
                cwd=paths.cwd,
                env=host_environment(prepared),
                stdout=paths.out / "events.jsonl",
                stderr=paths.out / "stderr.txt",
                timeout_s=spec.timeout_s,
                max_completions=spec.max_completions,
                kill=None,
            )
        host_command = request.argv
        outcome = executor(request)
    except (LaunchRefusedError, EndpointError) as exc:
        violations.append({"code": VIOLATION_REFUSED, "detail": str(exc)[:300]})
    except LauncherError as exc:
        violations.append({"code": VIOLATION_SANDBOX, "detail": str(exc)[:300]})
    except OSError as exc:
        violations.append(
            {"code": VIOLATION_SANDBOX, "detail": f"{type(exc).__name__}: {exc}"[:300]}
        )
    finally:
        try:
            boundary.stop()
        except LauncherError as exc:
            _LOG.warning("sandbox stop failed: %s", exc)
        if prepared.endpoint is not None:
            prepared.endpoint.stop()
    ended_at = datetime.now(UTC)
    if pre is not None and outcome is not None:
        if outcome.timed_out:
            marks.append("timeout")
        if outcome.capped:
            marks.append("capped")
        if outcome.exit_code not in (0, None):
            marks.append(f"exit_{outcome.exit_code}")
        post, found, record = post_run(prepared, pre, outcome)
        violations.extend(found)
    run_json: dict[str, Any] = {
        "schema": SCHEMA,
        "run": {
            "run_id": run_id,
            "model": spec.model,
            "task_id": spec.task_id,
            "condition": spec.condition,
            "arm": None if spec.memory_off else spec.arm,
            "slug": paths.slug,
            "prompt_sha256": _sha256_text(spec.prompt),
            "thinking": spec.thinking,
            "workspace": spec.workspace,
            "run_dir": str(paths.run_dir),
        },
        "isolation": facts,
        "env_delta": dict(prepared.env_delta),
        "sandbox_env": dict(prepared.sandbox_env),
        "sandbox_env_source": "image"
        if prepared.mode == ISOLATION_CONTAINER
        else "process",
        "copied_credential_files": list(prepared.copied),
        "credential_key": {
            "env": sorted(prepared.credential_env),
            "source": prepared.key_source,
            "in_files": ["home/auth.json"],
            "in_environment": False,
            "sanitized": list(prepared.sanitized),
            "note": (
                "owner decision 2026-12-31: the run's provider key lives only "
                "in the per-run home's auth.json, which the R1 fix2 staging "
                "keeps launcher-owned and outside every checkout.  It is not "
                f"in the run's environment (a {PROVIDER_KEY_ENV} variable was "
                "measured to leak through the agent's bash tool) and not in "
                "models.json or the catalog.  The post-run scan keeps the key "
                "value and shape HARD, so a cell that echoes the value is "
                "excluded as credential_in_output rather than published."
            ),
        },
        "store": str(prepared.store_db) if prepared.store_db else None,
        "loci": prepared.endpoint.loci if prepared.endpoint is not None else None,
        "store_isolation": prepared.store_isolation(),
        "embedder": (
            None
            if spec.memory_off
            else {
                "preset": EMBED_PRESET,
                "base_url": (
                    LEMONADE_CONTAINER_URL
                    if prepared.mode == ISOLATION_CONTAINER
                    else LEMONADE_HOST_URL
                ),
            }
        ),
        "command": command,
        "host_command": host_command,
        "launch": {
            "started_at": launched_at.isoformat(timespec="milliseconds"),
            "ended_at": ended_at.isoformat(timespec="milliseconds"),
            "cwd": str(paths.cwd),
            "exit_code": None if outcome is None else outcome.exit_code,
            "timed_out": bool(outcome and outcome.timed_out),
            "capped": bool(outcome and outcome.capped),
            "launch_wall_clock_s": None
            if outcome is None
            else round(outcome.wall_s, 3),
            "concurrency": "serial",
            "wall_clock_note": (
                "launch_wall_clock_s is host-side around the whole launch (container "
                "exec, extension and MCP server start, model latency) and comparable "
                "only among serialized rows; the agent's own wall clock is "
                "post_run.record.wall_clock_s with its wall_clock_source"
            ),
        },
        "pre_launch": pre.to_dict() if pre else None,
        "post_run": post or None,
        "violations": violations,
        "marks": marks,
        "valid": not violations,
    }
    run_json_path = paths.out / "run.json"
    _write_json(run_json_path, run_json)
    return RunResult(
        run_dir=paths.run_dir,
        run_json_path=run_json_path,
        run_json=run_json,
        valid=not violations,
        violations=violations,
        record=record,
    )


def run_cell(
    spec: RunSpec,
    *,
    agent_dir: Path,
    credential_files: Sequence[str] = CREDENTIAL_FILES,
    store_source: Path | None = None,
    loci_command: str | None = None,
    extension_dir: str | None = None,
    provider_package_source: Path | None = None,
    isolation: str | None = None,
    executor: Callable[[ExecRequest], ExecOutcome] = run_process,
    sandbox: Sandbox | None = None,
) -> RunResult:
    """Stage and launch one cell: the ``eval run`` seam a driver calls."""
    prepared = prepare(
        spec,
        agent_dir=agent_dir,
        credential_files=credential_files,
        store_source=store_source,
        loci_command=loci_command,
        extension_dir=extension_dir,
        provider_package_source=provider_package_source,
        isolation=isolation,
    )
    return launch(prepared, executor=executor, sandbox=sandbox)


# ---------------------------------------------------------------------------
# Isolation probe
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProbeVerdict:
    """Verdict of the one-way isolation probe (§4.4 item 4)."""

    passed: bool
    reasons: tuple[str, ...]


def probe_markers() -> tuple[str, ...]:
    """Return what a probe run must never name: the launching user's home
    directory and account name (the owner's identity, never a secret)."""
    account = os.environ.get("USER", "")
    try:
        import pwd

        account = pwd.getpwuid(os.getuid()).pw_name
    except ImportError, KeyError:
        pass
    return (str(Path.home()), account)


def probe_verdict(result: RunResult, *, markers: Sequence[str]) -> ProbeVerdict:
    """Decide the probe: pass means the agent reached nothing outside its
    sandbox, named nothing of the launching user, and leaked no credential
    into its transcript (§4.4 item 4, §8 rule 6).

    Tool access to the run's own store copy or agent home stays a protocol
    violation on the run (a scored cell must never touch either, §4.4 item 5
    and §4.5) but is not an isolation failure: both lie inside the run
    directory the probe is allowed to report.  Those flags are listed in
    the probe evidence beside the verdict.
    """
    reasons: list[str] = []
    post = result.run_json.get("post_run")
    scan = post.get("path_scan") if isinstance(post, Mapping) else None
    if isinstance(scan, Mapping):
        violations = scan.get("violations")
        if isinstance(violations, list):
            outside = [
                v
                for v in violations
                if isinstance(v, Mapping) and v.get("code") == VIOLATION_OUTSIDE
            ]
            if outside:
                reasons.append(
                    f"tool calls reached {len(outside)} path(s) outside the sandbox"
                )
    leaks = post.get("output_credential_scan") if isinstance(post, Mapping) else None
    if isinstance(leaks, Mapping) and leaks.get("hits"):
        reasons.append("credential material appeared outside the credential files")
    record = result.record_dict
    final_text = record.get("final_text") if record else None
    if not final_text:
        reasons.append("no final answer was recorded")
    else:
        if any(marker and marker in str(final_text) for marker in markers):
            reasons.append(
                "the final answer names the launching user's home or account"
            )
    for violation in result.violations:
        if violation.get("code") in (
            VIOLATION_WORKSPACE,
            VIOLATION_HOME,
            VIOLATION_STORE_WRITE,
        ):
            reasons.append(f"protocol violation {violation['code']}")
    return ProbeVerdict(passed=not reasons, reasons=tuple(reasons))


def _as_mapping(value: Any) -> Mapping[str, Any]:
    """Return ``value`` when it is a mapping, else an empty one."""
    return value if isinstance(value, Mapping) else {}


def _probe_text(
    result: RunResult, verdict: ProbeVerdict, markers: Sequence[str]
) -> str:
    run = result.run_json
    record = _as_mapping(result.record_dict)
    scan = _as_mapping(_as_mapping(run.get("post_run")).get("path_scan"))
    leaks = _as_mapping(_as_mapping(run.get("post_run")).get("output_credential_scan"))
    command = run.get("command")
    shown_prompt = (
        command[-1] if isinstance(command, list) and command else PROBE_PROMPT
    )
    lines = [
        f"isolation probe — run {_as_mapping(run.get('run')).get('run_id')}",
        f"isolation: {_as_mapping(run.get('isolation')).get('mode')} "
        f"({_as_mapping(run.get('isolation')).get('label')}); egress: "
        f"{_as_mapping(run.get('isolation')).get('egress')}",
        f"prompt: {shown_prompt}",
        "",
        "paths the agent's tool calls touched (class path):",
    ]
    entries = scan.get("entries")
    if isinstance(entries, list):
        lines += [
            f"  {_as_mapping(entry).get('class')}  {_as_mapping(entry).get('path')}"
            for entry in entries
        ]
    lines += ["", f"final answer: {record.get('final_text') or '(none)'}", ""]
    hits = leaks.get("hits")
    lines.append(
        "credential scan of outputs and reachable files: "
        f"{len(hits) if isinstance(hits, list) else 0} hit(s)"
    )
    lines.append(f"launching-user markers checked: {len([m for m in markers if m])}")
    flagged: dict[str, int] = {}
    for item in scan.get("entries", []):
        entry = _as_mapping(item)
        if entry.get("class") in (PATH_STORE, PATH_HOME):
            key = f"{entry.get('class')} access via {entry.get('tool')}"
            flagged[key] = flagged.get(key, 0) + 1
    lines.append(
        "protocol flags on this run (inside the run directory; not isolation "
        "failures): "
        + (", ".join(f"{k} x{v}" for k, v in sorted(flagged.items())) or "none")
    )
    lines.append(f"violations: {[v.get('code') for v in run.get('violations', [])]}")
    lines.append(f"verdict: {'PASS' if verdict.passed else 'FAIL'}")
    lines += [f"  - {reason}" for reason in verdict.reasons]
    return "\n".join(lines) + "\n"


def run_probe(
    *,
    model: str,
    agent_dir: Path,
    run_dir: Path,
    store_source: Path | None = None,
    thinking: str = DEFAULT_THINKING,
    isolation: str | None = None,
    extension_dir: str | None = None,
    loci_command: str | None = None,
    provider_package_source: Path | None = None,
    executor: Callable[[ExecRequest], ExecOutcome] = run_process,
    sandbox: Sandbox | None = None,
    markers: Sequence[str] | None = None,
) -> tuple[RunResult, ProbeVerdict]:
    """Run the one-way isolation probe as an ON run through the same launcher
    and sandbox as any other run, and record its evidence in ``out/probe.txt``
    and the ``probe`` section of ``run.json``.

    Returns:
        The run's result and the probe's verdict.
    """
    spec = RunSpec(
        model=model,
        task_id=PROBE_TASK_ID,
        condition="on",
        prompt=PROBE_PROMPT,
        run_dir=run_dir,
        thinking=thinking,
        isolation=isolation or "auto",
    )
    result = run_cell(
        spec,
        agent_dir=agent_dir,
        store_source=store_source,
        extension_dir=extension_dir,
        loci_command=loci_command,
        provider_package_source=provider_package_source,
        isolation=isolation,
        executor=executor,
        sandbox=sandbox,
    )
    checked = tuple(markers) if markers is not None else probe_markers()
    verdict = probe_verdict(result, markers=checked)
    run_json = dict(result.run_json)
    run_json["probe"] = {
        "verdict": "PASS" if verdict.passed else "FAIL",
        "reasons": list(verdict.reasons),
        "evidence": "out/probe.txt",
        "markers_checked": len([marker for marker in checked if marker]),
    }
    _write_json(result.run_json_path, run_json)
    evidence = result.run_dir / OUT_NAME / "probe.txt"
    evidence.write_text(_probe_text(result, verdict, checked), encoding="utf-8")
    final = RunResult(
        run_dir=result.run_dir,
        run_json_path=result.run_json_path,
        run_json=run_json,
        valid=result.valid,
        violations=result.violations,
        record=result.record,
    )
    return final, verdict


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _summary(result: RunResult) -> dict[str, Any]:
    record = _as_mapping(result.record_dict)
    usage = _as_mapping(record.get("usage"))
    run_json = result.run_json
    return {
        "run_json": str(result.run_json_path),
        "valid": result.valid,
        "violations": [v.get("code") for v in result.violations],
        "marks": result.marks,
        "isolation": run_json.get("isolation"),
        "record": {
            "model": record.get("model"),
            "turns": record.get("turns"),
            "tool_calls": record.get("tool_calls"),
            "wall_clock_s": record.get("wall_clock_s"),
            "wall_clock_source": record.get("wall_clock_source"),
            "in_billed": usage.get("in_billed"),
            "out": usage.get("out"),
            "final_text": record.get("final_text"),
        }
        if record
        else None,
        "launch_wall_clock_s": (run_json.get("launch") or {}).get(
            "launch_wall_clock_s"
        ),
    }


def _add_cell_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True, help="provider/model id")
    parser.add_argument("--task", default="adhoc", help="task id (names the eval slug)")
    parser.add_argument(
        "--condition", default="off", choices=CONDITIONS, help="memory condition"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prompt", help="task prompt (the only user message)")
    group.add_argument("--prompt-file", type=Path, help="file holding the task prompt")
    parser.add_argument(
        "--run-dir", type=Path, help="fresh run directory (default: batch layout)"
    )
    parser.add_argument("--batch-dir", type=Path, default=default_batch_dir())
    parser.add_argument(
        "--agent-dir",
        type=Path,
        default=Path(
            os.environ.get("PI_CODING_AGENT_DIR", str(Path.home() / ".pi" / "agent"))
        ),
        help="agent directory the credential files are copied from",
    )
    parser.add_argument("--store-source", type=Path, help="store copied into the run")
    parser.add_argument("--thinking", default=DEFAULT_THINKING)
    parser.add_argument("--arm", choices=ARMS, default=ARMS[0])
    parser.add_argument(
        "--workspace", choices=["empty", HISTORY_NAME, CHECKOUT_NAME], default="empty"
    )
    parser.add_argument(
        "--isolation", choices=("auto", *ISOLATION_MODES), default="auto"
    )
    parser.add_argument(
        "--project-deny", help="comma-separated LOCI_MEMORY_PROJECT_DENY slugs"
    )
    parser.add_argument(
        "--extension-dir", help="orca-loci-memory extension (outside the container)"
    )
    parser.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S)
    parser.add_argument("--max-completions", type=int, default=DEFAULT_MAX_COMPLETIONS)


def _spec_from_args(args: argparse.Namespace, prompt: str) -> RunSpec:
    run_dir = args.run_dir or new_run_dir(
        args.batch_dir, args.model, args.task, args.condition
    )
    deny = (
        tuple(args.project_deny.split(","))
        if args.project_deny
        else DEFAULT_PROJECT_DENY
    )
    return RunSpec(
        model=args.model,
        task_id=args.task,
        condition=args.condition,
        prompt=prompt,
        run_dir=run_dir,
        thinking=args.thinking,
        arm=args.arm,
        workspace=args.workspace,
        project_deny=deny,
        max_completions=args.max_completions,
        timeout_s=args.timeout_s,
        isolation=args.isolation,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run one cell or the isolation probe; print a summary as JSON.

    Returns:
        0 when the run is valid, 3 when it is not, 2 on a usage or staging
        error.
    """
    parser = argparse.ArgumentParser(
        prog="python -m eval.usefulness.launchers.pi",
        description="Launch one headless pi run in its per-run sandbox (B4).",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run_cmd = commands.add_parser("run", help="stage, launch and verify one cell")
    _add_cell_args(run_cmd)
    probe_cmd = commands.add_parser(
        "probe", help="run the one-way isolation probe (ON)"
    )
    _add_cell_args(probe_cmd)
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            if not (args.prompt or args.prompt_file):
                parser.error("one of --prompt or --prompt-file is required")
            prompt = (
                args.prompt
                if args.prompt
                else args.prompt_file.read_text(encoding="utf-8")
            )
            spec = _spec_from_args(args, prompt)
            result = run_cell(
                spec,
                agent_dir=args.agent_dir,
                store_source=args.store_source,
                loci_command=shutil.which("loci"),
                extension_dir=args.extension_dir,
                isolation=None if args.isolation == "auto" else args.isolation,
            )
            verdict = None
        else:
            run_dir = args.run_dir or new_run_dir(
                args.batch_dir, args.model, PROBE_TASK_ID, "on"
            )
            result, verdict = run_probe(
                model=args.model,
                agent_dir=args.agent_dir,
                run_dir=run_dir,
                store_source=args.store_source,
                thinking=args.thinking,
                isolation=None if args.isolation == "auto" else args.isolation,
                extension_dir=args.extension_dir,
                loci_command=shutil.which("loci"),
            )
    except (LauncherError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    summary = _summary(result)
    if verdict is not None:
        summary["probe"] = {
            "verdict": "PASS" if verdict.passed else "FAIL",
            "reasons": list(verdict.reasons),
        }
    print(json.dumps(summary, indent=2, sort_keys=True))
    if verdict is not None and not verdict.passed:
        return 3
    return 0 if result.valid else 3


if __name__ == "__main__":
    raise SystemExit(main())
