"""Adapters — concrete engine implementations for tantu_core ports.

Each adapter plugs into a port (Protocol) from :mod:`tantu_core.ports`
and provides the actual storage, indexing, or retrieval logic.
Adapters are optional extras — the core contract lives in ports.

No engine imports leak into :mod:`tantu_core` — every adapter is
behind its port interface.
"""
