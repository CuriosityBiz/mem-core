"""Storage layer for tantu_core — migrations, relational store, and adapters.

The storage module provides:

- Numbered migration runner with WAL, busy_timeout, and FK enforcement.
- Idempotent migration execution tracked in a ``_migrations`` sidecar table.
- The initial relational schema (topics, memories, strands).

All migration files live in ``migrations/`` as numbered ``.sql`` scripts.
Never edit an applied migration — add a new numbered script instead.
"""
