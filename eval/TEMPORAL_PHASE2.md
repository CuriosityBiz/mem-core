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
both wide searches.

The fixture runner and the public baseline both import `score_histories` from
`eval.temporal_scoring`. The scorer reports `labeled_window_diagnostic` when
questions carry explicit exclusions. For each mode it counts labeled
out-of-window hits in the budgeted native top-three contexts. The same record
can count once for each question that excludes it. All seven fixtures have
exclusions. The Phase 2 adapter preserves unknown event dates and passes
transaction-time expiry separately. [Public baseline PR](https://github.com/nkanish2002/tantu/pull/6)

The original fixture comparison ran on `9d464c7`. On macOS, the shared scorer
reproduced every previously reported field, including the per-question
rankings. A local integration with the Phase 2 history change at `59445c0`
produced the same complete report, including the new counter.
[Earlier Linux fixture run](https://github.com/Bowenislandsong/memAI/actions/runs/45877368236)

The project evaluated Stage T on 211 LongMemEval questions. Across three
runs, recall@3 rose from 0.2985 to 0.3203 with the event-time filter. The
+2.2 percentage point gain fell below the precommitted +10-point threshold,
so the project cut Stage D. The seven fixtures above diagnose individual
retrieval behaviors. [Stage T gate record](https://github.com/nkanish2002/tantu/blob/59445c038203eb8405180bc2e602fe670eaeba45/eval/RESULTS.md#L2260-L2293)

The Phase 2 base imports `fcntl` during migration setup, which is unavailable
on native Windows.
