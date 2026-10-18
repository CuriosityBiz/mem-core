<!-- bench-vector: thresholds pinned before first measured run -->

## Vector gate-2 benchmark (segment 0.15)

Thresholds — constants in `eval/bench_vector.py`, pinned **before**
the first measured run (guesses pending 0.16 calibration):

- recall@k gap (vec0 vs exact scan): abs diff ≤ 0.0000 (sqlite-vec 0.1.9 is brute force; any gap signals a bench bug)
- rank agreement (vec0 vs exact scan, identical top-k): ≥ 1.0000
- per-room p95 latency budgets (ms): exact_scan: 100->60ms, 500->150ms, 2000->450ms, 5000->1200ms; vec0: 100->20ms, 500->40ms, 2000->120ms, 5000->300ms; lexical: 100->20ms, 500->40ms, 2000->120ms, 5000->300ms
- fallback budget for unlisted room sizes: 2000ms

FTS5 side pinned (vector-backend-comparison.md §7 gate 1): lexical
rows are the fixed reference; only the vector backend varies.

| date | backend | room_size | k | queries | recall@k | recall_diff_vs_exact | rank_agreement | mean_ms | p95_ms | ok |
|------|---------|-----------|---|---------|----------|----------------------|----------------|---------|--------|-----|
| 2026-10-18T16:46:39.927265+00:00 | exact_scan | 100 | 3 | 5 | 1.0000 | - | - | 6.381 | 6.436 | PASS |
| 2026-10-18T16:46:39.927306+00:00 | vec0 | 100 | 3 | 5 | 1.0000 | +0.0000 | 1.0000 | 0.366 | 0.697 | PASS |
| 2026-10-18T16:46:39.927311+00:00 | lexical | 100 | 3 | 5 | 1.0000 | - | - | 0.240 | 0.252 | PASS |
| 2026-10-18T16:46:39.927314+00:00 | exact_scan | 500 | 3 | 5 | 1.0000 | - | - | 30.703 | 30.863 | PASS |
| 2026-10-18T16:46:39.927318+00:00 | vec0 | 500 | 3 | 5 | 1.0000 | +0.0000 | 1.0000 | 0.409 | 0.525 | PASS |
| 2026-10-18T16:46:39.927320+00:00 | lexical | 500 | 3 | 5 | 1.0000 | - | - | 0.300 | 0.330 | PASS |
| 2026-10-18T16:46:39.927323+00:00 | exact_scan | 2000 | 3 | 5 | 1.0000 | - | - | 122.024 | 123.369 | PASS |
| 2026-10-18T16:46:39.927326+00:00 | vec0 | 2000 | 3 | 5 | 1.0000 | +0.0000 | 1.0000 | 0.652 | 0.878 | PASS |
| 2026-10-18T16:46:39.927328+00:00 | lexical | 2000 | 3 | 5 | 1.0000 | - | - | 0.547 | 0.620 | PASS |
| 2026-10-18T16:46:39.927330+00:00 | exact_scan | 5000 | 3 | 5 | 1.0000 | - | - | 306.196 | 309.979 | PASS |
| 2026-10-18T16:46:39.927332+00:00 | vec0 | 5000 | 3 | 5 | 1.0000 | +0.0000 | 1.0000 | 1.081 | 1.387 | PASS |
| 2026-10-18T16:46:39.927334+00:00 | lexical | 5000 | 3 | 5 | 1.0000 | - | - | 0.627 | 0.860 | PASS |
