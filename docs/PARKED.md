# Parked discoveries

Out-of-scope findings made during a segment land here — never inside the segment. One bullet per discovery, format:

`- PARKED (from <SEG>): <finding> [→ belongs to <segment, plan, or PLAN.md open question>]`

The file is append-only from segment sessions; a parked item is never a reason to expand a segment's scope.
- PARKED (from 0.8): eval/store.py search_lexical feeds raw question text to FTS5 MATCH — '?' raises fts5 syntax error, hyphenated words (on-call) raise 'no such column' — crashes layer2 lexical path on natural-language QA. Fix = query escaping/quoting in eval/store.py (eval-side) + the same discipline in tantu_core FTS5 adapter. Must land before 0.16 (real-dataset segments); fixture segments unaffected. [→ belongs to 1.7 gate 'MATCH/quote escaping tests' + eval harness fix]
- PARKED (from 0.10): lazy place_all() write-cost on first query hides inside query-1 mean_latency_s — placement cost lands in no write-cost column. Measure placement cost explicitly when 0.16 runs on the real dataset. [→ belongs to 0.16/0.7 runner write-cost accounting]
