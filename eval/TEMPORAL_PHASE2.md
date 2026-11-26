# Phase 2 temporal filter comparison

Run from this checkout with Python 3.14.

```sh
uv sync --locked
uv run python -m eval.temporal_phase2
```

Both modes use the same seven fixture questions and SQLite histories on
upstream Phase 2 revision `9d464c7`, deterministic 384-dimensional embeddings,
RRF k=61 and a 128-token context budget. Filters-on passes the fixtures'
explicit `as_of` and `as_known_at` timestamps to native search.

| Measurement | Filters off | Filters on |
|---|---:|---:|
| Native top-3 recall | 6/7 | 6/7 |
| Native top-3 MRR | 0.571 | 0.690 |
| Native top-3 labeled out-of-window hits | 9 | 0 |
| Shared scorecard at 3 | 4/7 | 6/7 |
| Shared scorecard at 5 | 4/7 | 6/7 |
| Shared scorecard at 10 | 5/7 | 6/7 |

The shared scores use budgeted prefixes of a native top-10 ranking.
Hit, fractional recall and all-evidence coincide because every fixture has one
gold ID. The archived record is eligible at the older cutoff. The native
top-3 search misses it, while the wider candidate pool makes it available
to the filter.
The recent control's gold record is rank 7 and outside the token budget in
both wide searches. This measures fixture retrieval. Stage T remains unmeasured.

This PR carries only the shared fixture definitions and fixture scorer adapted
to the Phase 2 schema. All public-data benchmarking lives in #6, which runs
independently of this comparison. The [Linux fixture artifact](https://github.com/Bowenislandsong/memAI/actions/runs/45877368236)
from the earlier hosted comparison matches this runner's local output.
The Phase 2 base imports `fcntl` during migration setup, which is unavailable
on native Windows.
