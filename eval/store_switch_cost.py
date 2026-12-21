"""Store-switch cost probe — the E→A publish leg (plan 2026-12-21 §M3).

One-time measurement of the switch rule's cost at ~5k rows, synthetic and
deterministic (seed 42).  It builds a vec0 store (``store='sqlite'``) with
N unit-length vectors, then measures the FIRST startup under
``store='lance'`` — the union-fill publish (``iter_vec0_vectors`` read +
Lance ``_snapshot`` republish + table create) — plus the idempotent second
startup (reconcile no-op) for context.

Reproduce (needs the ``lancedb`` extra)::

    uv run --extra lancedb python eval/store_switch_cost.py

The numbers are a design probe, not evidence: they are deliberately NOT
recorded in ``eval/RESULTS.md`` (that file carries the corpus-driven
L4 gate only).
"""

from __future__ import annotations

import asyncio
import math
import random
import tempfile
import time
from pathlib import Path

from mem_core.storage.relational_store import RelationalStore
from mem_core.types import Memory
from mem_core.vector.sqlite_vec_index import SqliteVecIndex

DIM = 384
N = 5000
SEED = 42


def main() -> None:
    tmp = Path(tempfile.mkdtemp())
    db = str(tmp / "store-switch-cost.db")

    # Phase 1 — seed a vec0 store: canonical rows + their vectors.
    store = RelationalStore(db)
    asyncio.run(store.upsert_topic("t1", "proj-x", "Topic one"))
    rng = random.Random(SEED)
    corpus: list[tuple[str, list[float]]] = []
    for i in range(N):
        vec = [rng.gauss(0, 1) for _ in range(DIM)]
        norm = math.sqrt(sum(x * x for x in vec))
        corpus.append((f"m{i}", [x / norm for x in vec]))
    for mid, vec in corpus:
        asyncio.run(
            store.append(
                Memory(
                    memory_id=mid,
                    project="proj-x",
                    topic_id="t1",
                    content=f"content {mid}",
                    embedding=vec,
                    idempotency_key=f"idem-{mid}",
                    embedding_model_id="fake-0",
                )
            )
        )
    store.close()

    vec_idx = SqliteVecIndex(db, dim=DIM, store="sqlite")
    for mid, vec in corpus:
        asyncio.run(vec_idx.index_memory(mid, vec, project="proj-x", topic_id="t1"))
    vec_idx.close()

    # The measured switch: first store='lance' startup over the vec0
    # store — the union-fill publish (open + synchronize).
    t0 = time.perf_counter()
    vec2 = SqliteVecIndex(db, dim=DIM, store="lance")
    vec2.synchronize()
    t1 = time.perf_counter()
    publish_ms = (t1 - t0) * 1000

    # Idempotent second startup (reconcile no-op) for context.
    t2 = time.perf_counter()
    vec2.synchronize()
    t3 = time.perf_counter()
    noop_ms = (t3 - t2) * 1000

    from mem_core.vector.lancedb_index import iter_lance_vectors

    dim, rows = iter_lance_vectors(db)
    print(f"rows published: {len(rows)} (dim {dim})")
    print(f"E->A switch (open+synchronize/publish): {publish_ms:.1f} ms")
    print(f"second startup (idempotent reconcile):  {noop_ms:.1f} ms")
    vec2.close()


if __name__ == "__main__":
    main()
