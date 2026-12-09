"""Eval compat module — async helpers for sync layers.

This module provides synchronous wrappers for async tantu_core methods,
used by eval spatial layers (1-7) that wrap async embedding providers.

Import from here, NOT from tantu_core, in eval layers that need
synchronous async operation.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from typing import Any


def async_run(coro: Awaitable[Any]) -> Any:
    """Run an async coroutine synchronously.

    Uses the existing event loop if available, otherwise creates one.
    If the loop is already running (e.g., nested async context),
    delegates to ``asyncio.run()``.

    Args:
        coro: An awaitable coroutine.

    Returns:
        The coroutine result.

    Raises:
        RuntimeError: If the coroutine type is invalid.
    """
    if coro is None:
        raise TypeError("coro must be an awaitable")

    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

    if loop.is_running():
        return asyncio.run(coro)
    return loop.run_until_complete(coro)


# Backwards-compatible alias
_async_run = async_run


def _sync_call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call *fn* with args/kwargs, resolving coroutines synchronously.

    If *fn* returns an awaitable, ``_async_run`` is used.  Otherwise
    the result is returned directly — this keeps the same function
    usable for synchronous providers.

    Args:
        fn: Callable to invoke.
        *args: Positional arguments forwarded to *fn*.
        **kwargs: Keyword arguments forwarded to *fn*.

    Returns:
        The result of *fn*, synchronously resolved.
    """
    result = fn(*args, **kwargs)
    if inspect.isawaitable(result) or asyncio.isfuture(result):
        return async_run(result)
    return result
