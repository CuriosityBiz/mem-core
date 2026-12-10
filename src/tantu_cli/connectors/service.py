"""Thin binding between connector configuration and core memory operations."""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from tantu_cli.cli import _build_store
from tantu_cli.connectors.config import ConnectorSettings
from tantu_cli.connectors.memory_runtime import MemoryRuntime
from tantu_core.memory_session import MemoryPermissionError, MemorySession
from tantu_core.storage.relational_store import RelationalStore


class MemoryRequest(BaseModel):
    """Transport-independent request; clients cannot override instance scope."""

    model_config = ConfigDict(extra="forbid", strict=True)
    operation: Literal["save", "recall", "fetch", "status"]
    content: str = ""
    query: str = ""
    memory_id: str = ""
    source_uri: str = "tantu://connector"
    role: Literal["user", "assistant", "system", "tool"] = "user"
    k: int = Field(default=3, ge=1, le=100)


async def execute_operation(
    settings: ConnectorSettings,
    request: MemoryRequest,
    *,
    runtime: MemoryRuntime | None = None,
) -> dict[str, Any]:
    """Dispatch a validated operation with server-owned storage and project."""
    owned_runtime = runtime or MemoryRuntime(settings)
    try:
        async with owned_runtime.operation():
            return await _execute_operation(settings, request, runtime=owned_runtime)
    finally:
        if runtime is None:
            await owned_runtime.aclose()


async def _execute_operation(
    settings: ConnectorSettings,
    request: MemoryRequest,
    *,
    runtime: MemoryRuntime,
) -> dict[str, Any]:
    """Perform one operation after its server's lifetime lock is acquired."""
    if request.operation == "save" and not settings.allow_write:
        raise MemoryPermissionError("Memory writes are disabled for this instance")
    provider = None
    vector_index = None
    lexical_index = None
    if request.operation in {"save", "recall"}:
        provider = await runtime.provider()
        store, vector_index, lexical_index = await asyncio.to_thread(
            _build_store, settings.db, await provider.dim()
        )
    else:
        store = await asyncio.to_thread(RelationalStore, settings.db)
    try:
        session = MemorySession(
            store,
            project=settings.project,
            provider=provider,
            vector_index=vector_index,
            allow_write=settings.allow_write,
        )
        match request.operation:
            case "save":
                return await session.save(
                    request.content, source_uri=request.source_uri, role=request.role
                )
            case "recall":
                return await session.recall(request.query, k=request.k)
            case "fetch":
                return await session.fetch(request.memory_id)
            case "status":
                return await session.status()
    finally:
        if vector_index is not None:
            vector_index.close()
        if lexical_index is not None:
            lexical_index.close()
        store.close()
