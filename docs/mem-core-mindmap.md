# Mem core — planning mind map

Transcribed from the mind map image on 2026-12-12. Text in (parentheses) is an
annotation from the original map. This file is the canonical, diffable copy;
`mem-core-mindmap.opml` beside it is the interchange export for mind-map editors.

## Applications

- Harness
- Mem App

## Protocols & integrations

- MCP/A2A protocol
- Obsidian plugin

## Stack

- Rust?
- C++
- Cross platform build somehow
- Store?
  - Local/Embedded
    - SQLite
    - LanceDB
    - ChromaDB
    - DuckDB
  - Remote
    - PG Vector
    - LanceDB Enterprise?
    - Milvus
    - QDrant

## Embedding/Ranking models

- Sentence-transformers (too big)
- Llama CPP (can it run everywhere?)
- Fastembed (doesn't support Metal or ROCm, and whatever is on Android)
- OpenRouter (remote and $$)
- Over API (not exactly user friendly)

## Sharing memories

- Store?
  - Git
  - Database
  - Files
    - Vector bin file
    - JSON
    - SQLite
    - On cloud storage?