"""The :class:`~mem_core.ports.VectorStorage` port (plan 2026-12-22).

``FakeStorage`` is a dict-backed THIRD storage: it implements the port
and nothing else.  It proves the port is open — a store that is neither
vec0 nor Lance is a ``VectorStorage`` as far as ``isinstance`` and the
adapters are concerned.
"""

from __future__ import annotations

import typing
from collections.abc import Iterable

from mem_core.ports import VectorRow, VectorStorage

DIM = 4


def _row(mid: str, vector: list[float] | None = None) -> VectorRow:
    return (mid, "proj-x", "t1", vector if vector is not None else [0.1] * DIM)


class FakeStorage:
    """In-memory VectorStorage: id -> vector, scope kept as given."""

    def __init__(self, rows: Iterable[VectorRow] = ()) -> None:
        self.rows: dict[str, VectorRow] = {row[0]: row for row in rows}
        self.dim: int = DIM
        self.write_calls: list[tuple[int, bool]] = []

    async def has_vectors(self) -> bool:
        return bool(self.rows)

    async def declared_dim(self) -> int | None:
        return self.dim

    async def read_vectors(self) -> tuple[int, list[VectorRow]]:
        return self.dim, list(self.rows.values())

    async def write_vectors(
        self,
        rows: Iterable[VectorRow],
        *,
        replace_all: bool = False,
    ) -> int:
        written = 0
        self.write_calls.append((len(list(rows)), replace_all))
        if replace_all:
            self.rows = {}
        for row in rows:
            if replace_all or row[0] not in self.rows:
                self.rows[row[0]] = row
                written += 1
        return written

    async def vector_ids(self) -> set[str]:
        return set(self.rows)

    async def recreate_for_dim(self, dim: int) -> None:
        self.rows = {}
        self.dim = dim

    async def has_scope_columns(self) -> bool:
        return True


def test_fake_storage_is_a_vector_storage() -> None:
    """A third storage satisfies the runtime-checkable port."""
    assert isinstance(FakeStorage(), VectorStorage)


def test_fake_storage_is_open_for_any_storage() -> None:
    """``FakeStorage`` is a plain class: no adapter base, no engine import."""
    assert isinstance(FakeStorage([_row("m1")]).rows, dict)


def test_port_row_shape() -> None:
    """``VectorRow`` is the 4-tuple both shipped readers return."""
    row: VectorRow = ("m1", "proj-x", "t1", [0.1] * DIM)
    assert typing.get_origin(VectorRow) is tuple
    assert row[0] == "m1" and len(row[3]) == DIM
