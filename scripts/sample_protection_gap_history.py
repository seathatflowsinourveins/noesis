#!/usr/bin/env python3
"""CLI entry point for the read-only T2 <=5s protection gap-history sampler and C1-C8 verifier."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from tier0_sota.live.protection_gap_sampler import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
