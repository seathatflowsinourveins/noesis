"""Read-Only Terminal Data Plane (Item 631).

Provides the shared Pydantic v2 generation manifest, zero-lookahead server overlays,
linked RVOL + PIT catalyst radar, and strictly read-only FastAPI + WebSocket data router.
"""

from __future__ import annotations

from tier0_sota.terminal.manifest import (
    DOCKVIEW_LAYOUT_DEFAULT,
    LOCKED_UPSTREAM_PINS,
    TERMINAL_ID,
    TERMINAL_MANIFEST_SCHEMA,
    SlotFinalityRecord,
    TerminalManifestV1,
    build_terminal_generation_manifest,
    compute_generation_hash,
    resolve_terminal_manifest_dir,
)

__all__ = [
    "DOCKVIEW_LAYOUT_DEFAULT",
    "LOCKED_UPSTREAM_PINS",
    "TERMINAL_ID",
    "TERMINAL_MANIFEST_SCHEMA",
    "SlotFinalityRecord",
    "TerminalManifestV1",
    "build_terminal_generation_manifest",
    "compute_generation_hash",
    "resolve_terminal_manifest_dir",
]
