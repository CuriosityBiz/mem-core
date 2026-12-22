"""The sync trigger loop (plan §3.6, segment 3.10).

The loop is the ``--loop`` mode of ``mem-core sync``: ONE long-lived
process (invariant 6 — no shell scripts, and mem-core installs no
cron job; any scheduler can run the CLI instead) that runs a sync
cycle when either trigger fires:

* the pending outbox count grows past the threshold — NEW arrivals,
  not the raw count (a count that never drains, like a held memory's
  row, stops firing the threshold; see the trigger note below), or
* the interval elapses since the last clean cycle round.

Threshold scope — coordinator ruling on scout Gotcha 7: the trigger
uses :meth:`~mem_core.ports.Outbox.pending_count`, the GLOBAL count
across all projects and clusters.  §3.6 words it "the pending outbox
count", not a per-cluster count, so the assumption is recorded here.

Trigger note (review fix): the threshold fires only when the count
above the threshold GREW since the last wake — a held memory's row
stays pending forever (the guard holds it back and the row is never
acked), and counting it every tick would fire a full cycle every
tick, forever.  A failed round still retries on the raw count (the
``failures`` counter), so a stuck push is not mistaken for idle work;
the interval trigger keeps re-running every cluster regardless.

Shape:

* ``runners`` maps a cluster name to a zero-argument async callable
  that runs one cluster's cycle — the caller builds it from
  :func:`mem_core.sync.engine.run_cycle` plus the wiring.  The loop
  imports no wiring and no UI package (invariants 4 and 5).
* **Per-cluster isolation** — each runner is awaited under its own
  guard: one cluster raising never stops the others' run in the same
  round, and the round is marked failed so the next wait backs off.
  The error is logged with the cluster name and the exception message
  only — never memory content.
* **Backoff** — after a failed round the loop waits
  ``backoff_base * 2 ** (consecutive_failures - 1)`` capped at
  ``max_backoff`` (bounded growth, the ``MAX_REPLAY_RETRIES`` spirit);
  a clean round resets the counter and the wait back to ``tick``.
* **Interrupt** — Ctrl-C cancels the loop's task under
  ``asyncio.run``; the loop catches :class:`asyncio.CancelledError`
  (and :class:`KeyboardInterrupt`, for sync embedders that raise it
  into the loop) and returns cleanly.  ``sleep`` is injectable, so
  tests simulate the interrupt by raising from it.  There is no
  signal-handler path: ``add_signal_handler`` is Unix-only and
  invariant 6 rules it out.
* **Clock** — ``monotonic`` is injectable (default ``time.monotonic``)
  and never wall-clock: an interval must survive clock changes.  The
  sync package's one wall-clock read (``push._utc_now``) stays out of
  the loop; ``last_run`` is only stamped by a clean round, so a run
  that keeps failing does not reset the interval deadline.
* **Tunables** — ``threshold`` comes from
  ``settings.sync.outbox_threshold`` (the CLI passes it).  The interval
  default and the backoff bounds have NO settings field yet (scout
  Gotcha 12): the module constants below are the starting guess, and a
  later settings segment should adopt them into ``SyncConfig``.
  :func:`parse_interval` turns the CLI's ``--interval 15m`` form into
  seconds.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Awaitable, Callable, Mapping

from mem_core.ports import Outbox

_LOG = logging.getLogger(__name__)

ClusterRunner = Callable[[], Awaitable[None]]
"""Zero-argument async callable that runs one cluster's sync cycle.

Raises on failure — the loop isolates the error, logs it (cluster name
and exception message only) and backs off; a raised
:class:`asyncio.CancelledError` or :class:`KeyboardInterrupt` is never
isolated: it is the interrupt, and it stops the loop.
"""

SleepFn = Callable[[float], Awaitable[None]]
"""Injectable sleep — ``asyncio.sleep`` in production, a recording
fake in tests (which may also advance an injectable clock and raise
the scripted interrupt)."""

MonotonicFn = Callable[[], float]
"""Injectable monotonic clock — ``time.monotonic`` in production."""

DEFAULT_TICK_SECONDS = 5.0
"""Poll period: the loop wakes every ``tick`` seconds to check the
threshold and the interval deadline.  Candidate ``SyncConfig`` field
(no settings field yet — scout Gotcha 12)."""

DEFAULT_BACKOFF_SECONDS = 30.0
"""First backoff wait after a failed round; it then grows by doubling
per consecutive failed round, up to :data:`DEFAULT_MAX_BACKOFF_SECONDS`.
Candidate ``SyncConfig`` field."""

DEFAULT_MAX_BACKOFF_SECONDS = 600.0
"""Cap of the exponential backoff — the bound on the growth."""

_INTERVAL_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*([smh]?)", re.IGNORECASE)
"""A number of seconds or a value with an ``s``/``m``/``h`` suffix."""

_UNIT_SECONDS = {"s": 1.0, "m": 60.0, "h": 3600.0}


def parse_interval(text: str) -> float:
    """Parse a human interval into seconds (the ``--interval`` form).

    Accepts a plain number of seconds (``"900"``, ``"1.5"``) or a value
    with a unit suffix — ``s`` (seconds), ``m`` (minutes), ``h``
    (hours), case-insensitive: ``"15m"`` → 900.0, ``"2h"`` → 7200.0.
    The parser lives here so the CLI (3.11) reuses it and the loop
    itself stays unit-agnostic (its ``interval`` is always seconds).

    Args:
        text: The raw interval text (surrounding whitespace is
            tolerated).

    Returns:
        The interval in seconds.

    Raises:
        ValueError: The text is not a non-negative number, optionally
            followed by a unit suffix — an unknown unit, a sign or
            embedded text is rejected rather than guessed at.
    """
    match = _INTERVAL_PATTERN.fullmatch(text.strip())
    if match is None:
        raise ValueError(
            f"invalid interval {text!r}: use a number of seconds or a "
            "value with an s/m/h suffix, e.g. '15m'"
        )
    value = float(match.group(1))
    unit = (match.group(2) or "s").lower()
    return value * _UNIT_SECONDS[unit]


async def run_loop(
    runners: Mapping[str, ClusterRunner],
    outbox: Outbox,
    *,
    threshold: int,
    interval: float,
    tick: float = DEFAULT_TICK_SECONDS,
    sleep: SleepFn = asyncio.sleep,
    monotonic: MonotonicFn = time.monotonic,
    backoff_base: float = DEFAULT_BACKOFF_SECONDS,
    max_backoff: float = DEFAULT_MAX_BACKOFF_SECONDS,
) -> None:
    """Run the trigger loop until interrupted (plan §3.6).

    Each wake-up checks the two triggers — the global pending outbox
    count against ``threshold`` on NEW arrivals (coordinator ruling:
    the global count, see the module docstring; the review fix: a
    count that never drains, like a held row, stops firing the
    threshold, while a failed round retries on the raw count) — and
    the elapsed time since the last clean round against ``interval``
    — and when either fires, runs every cluster's runner with
    per-cluster error isolation.  A round
    with a failure backs off (exponential from ``backoff_base``, capped
    at ``max_backoff``) and keeps the interval deadline; a clean round
    resets the failure counter, stamps ``last_run`` and waits ``tick``.

    The loop starts with ``last_run`` stamped at the current monotonic
    time: the first cycle runs when the threshold is already reached or
    the interval has elapsed — the loop does not run a cycle on
    startup.

    Stopping is clean: :class:`asyncio.CancelledError` (what Ctrl-C
    delivers under ``asyncio.run``) and :class:`KeyboardInterrupt`
    return from the coroutine instead of propagating, so the caller's
    ``asyncio.run`` finishes normally.

    Args:
        runners: Cluster name → zero-argument async cycle callable, in
            the order the round should run them.  The caller builds
            each from :func:`mem_core.sync.engine.run_cycle` plus the
            wiring; the loop imports no wiring (invariants 4 and 5).
        outbox: The sync outbox — its global ``pending_count`` is the
            threshold trigger.
        threshold: Run when the pending count reaches this many rows
            (``settings.sync.outbox_threshold``).
        interval: Run when this many seconds elapsed since the last
            clean round (:func:`parse_interval` feeds it from the CLI).
        tick: Poll period between trigger checks.
        sleep: Injectable sleep (tests record the waits and raise the
            scripted interrupt from it).
        monotonic: Injectable monotonic clock (never wall-clock).
        backoff_base: First backoff wait after a failed round.
        max_backoff: Cap of the exponential backoff.

    Returns:
        ``None`` — the loop stops only on interrupt; every cluster error
        is isolated, logged and backed off from instead.
    """
    _LOG.info(
        "loop: started — %d cluster(s), threshold %d, interval %gs",
        len(runners),
        threshold,
        interval,
    )
    last_run = monotonic()
    failures = 0
    # Rows present at the last wake.  The threshold trigger fires on
    # NEW arrivals above the threshold, never on the raw count alone:
    # a held memory's row stays pending forever (the guard holds it
    # back and the row is never acked), and counting it every tick
    # would fire a full cycle every tick — the thrash review fix.
    # A failed round still retries on the raw count (``failures``), so
    # a stuck push is not mistaken for idle work.
    pending_seen = 0
    try:
        while True:
            wait = tick
            try:
                pending = await outbox.pending_count()
                gained = pending > pending_seen
                pending_seen = pending
                if (pending >= threshold and (gained or failures)) or (
                    monotonic() - last_run
                ) >= interval:
                    failed = 0
                    for name, runner in runners.items():
                        try:
                            await runner()
                        except Exception as exc:
                            # One cluster's failure must not kill the
                            # others' run — log name + message only.
                            failed += 1
                            _LOG.warning("loop: cluster %s failed: %s", name, exc)
                    if failed:
                        failures += 1
                        wait = min(backoff_base * 2 ** (failures - 1), max_backoff)
                        _LOG.info(
                            "loop: %d cluster run(s) failed — backing off %gs",
                            failed,
                            wait,
                        )
                    else:
                        failures = 0
                        last_run = monotonic()
            except Exception as exc:
                # The tick itself failed (e.g. the outbox) — the loop
                # survives it like a cluster error and backs off.
                _LOG.warning("loop: tick failed: %s", exc)
                failures += 1
                wait = min(backoff_base * 2 ** (failures - 1), max_backoff)
            await sleep(wait)
    except asyncio.CancelledError, KeyboardInterrupt:
        # Clean stop on interrupt (module docstring): no signal handler
        # (Unix-only — invariant 6); cancellation and KeyboardInterrupt
        # both end the loop here, and the caller's asyncio.run finishes.
        _LOG.info("loop: stopped on interrupt")
