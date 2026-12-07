"""Optional lifecycle contract for adapters that own asynchronous resources."""

from typing import Protocol, runtime_checkable


@runtime_checkable
class AsyncCloseable(Protocol):
    """Release resources owned by an adapter without blocking the event loop."""

    async def close(self) -> None:
        """Close resources; implementations should tolerate repeated calls."""
        ...
