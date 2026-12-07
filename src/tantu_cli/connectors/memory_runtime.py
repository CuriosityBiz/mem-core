"""Embedding-provider lifetime owned by one connector server instance."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from tantu_cli.cli import _build_provider
from tantu_cli.connectors.config import ConnectorSettings
from tantu_core.async_closeable import AsyncCloseable
from tantu_core.ports import EmbeddingProvider


class MemoryRuntime:
    """Load a provider once, lazily, without a process-wide model cache."""

    def __init__(self, settings: ConnectorSettings) -> None:
        self._provider_name = settings.provider
        self._provider: EmbeddingProvider | None = None
        self._lock = asyncio.Lock()
        self._operation_lock = asyncio.Lock()

    @asynccontextmanager
    async def operation(self) -> AsyncIterator[None]:
        """Serialize memory work, including the model's lazy first embedding.

        The provider may lazily load its engine in a worker thread. Keeping
        requests serial for this instance avoids duplicate cold-start loads
        and does not assume the embedding engine is thread-safe.
        """
        async with self._operation_lock:
            yield

    async def provider(self) -> EmbeddingProvider:
        """Reuse the provider and its loaded model for later memory calls."""
        async with self._lock:
            if self._provider is None:
                self._provider = await asyncio.to_thread(
                    _build_provider, self._provider_name
                )
            return self._provider

    async def aclose(self) -> None:
        """Wait for in-flight work, then close any owned provider resources."""
        async with self._operation_lock, self._lock:
            provider, self._provider = self._provider, None
            if isinstance(provider, AsyncCloseable):
                await provider.close()
