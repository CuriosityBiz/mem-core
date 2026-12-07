"""Project-bound memory operations shared by protocol adapters.

Transport code supplies a store/provider and a fixed project. Memories remain
verbatim and all writes use Storer; retrieved content is untrusted data.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from tantu_core.fusion.rrf_fusion import RRFFusionPolicy
from tantu_core.memory_input_error import MemoryInputError as MemoryInputError
from tantu_core.memory_not_found_error import MemoryNotFoundError as MemoryNotFoundError
from tantu_core.memory_permission_error import (
    MemoryPermissionError as MemoryPermissionError,
)
from tantu_core.ports import EmbeddingProvider, VectorIndex
from tantu_core.search import LocalSearch
from tantu_core.storage.relational_store import RelationalStore
from tantu_core.storer import Storer
from tantu_core.types import Provenance, Scope, VerbatimRecord


class MemorySession:
    """Expose memory operations within one immutable project boundary."""

    def __init__(
        self,
        store: RelationalStore,
        *,
        project: str,
        provider: EmbeddingProvider | None = None,
        vector_index: VectorIndex | None = None,
        allow_write: bool = False,
    ) -> None:
        if not project.strip():
            raise MemoryInputError("A nonempty project is required")
        self.store = store
        self.project = project
        self.provider = provider
        self.vector_index = vector_index
        self.allow_write = allow_write

    async def save(
        self,
        content: str,
        *,
        source_uri: str = "tantu://connector",
        role: str = "user",
    ) -> dict[str, Any]:
        """Save authorized verbatim content, with idempotent core ingestion."""
        if not self.allow_write:
            raise MemoryPermissionError("Memory writes are disabled for this instance")
        if not content.strip():
            raise MemoryInputError("Memory content must not be empty")
        if role not in {"user", "assistant", "system", "tool"}:
            raise MemoryInputError("role must be user, assistant, system, or tool")
        if self.provider is None:
            raise RuntimeError("An embedding provider is required for saving")
        record = VerbatimRecord(
            id="connector:save",
            content=content,
            provenance=Provenance(source_uri, None, None),
            role=role,
        )
        ids = await Storer(
            [record],
            self.store,
            self.provider,
            project=self.project,
            vector_index=self.vector_index,
        ).ingest()
        # Existing content IDs are global in Tantu. Do not disclose a record
        # from another project on replay; separate DBs avoid those collisions.
        for memory_id in ids:
            await self.fetch(memory_id)
        return {"memory_ids": ids, "project": self.project}

    async def recall(self, query: str, *, k: int = 3) -> dict[str, Any]:
        """Return ranked IDs within the configured project."""
        if not query.strip():
            raise MemoryInputError("Search query must not be empty")
        if not 1 <= k <= 100:
            raise MemoryInputError("k must be between 1 and 100")
        if self.provider is None:
            raise RuntimeError("An embedding provider is required for recall")
        scope = Scope(project=self.project)
        search = LocalSearch(
            provider=self.provider,
            store=self.store,
            fusion=RRFFusionPolicy(),
            embedder_id=await self.provider.model_id(),
            scope=scope,
        )
        hits, explanation = await search.search(query, k=k, scope=scope)
        return {
            "project": self.project,
            "results": [
                {"memory_id": hit.memory_id, "score": hit.score, "rank": hit.rank}
                for hit in hits
            ],
            "explanation": asdict(explanation),
        }

    async def fetch(self, memory_id: str) -> dict[str, Any]:
        """Fetch verbatim content, hiding missing and out-of-project IDs alike."""
        memory = await self.store.find_memory(memory_id)
        if memory is None or memory.project != self.project:
            raise MemoryNotFoundError("Memory not found in this project")
        return {
            "memory_id": memory.memory_id,
            "project": memory.project,
            "content": memory.content,
            "source_uri": memory.source_uri,
            "observed_at": memory.observed_at,
        }

    async def status(self) -> dict[str, Any]:
        """Report only the configured project's memory count."""
        memories = await self.store.list_memories()
        return {
            "project": self.project,
            "memories": sum(m.project == self.project for m in memories),
            "writes_enabled": self.allow_write,
        }
