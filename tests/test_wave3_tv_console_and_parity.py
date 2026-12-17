"""Wave 3 additive verification for macOS pbcopy/pbpaste & ALPACA_PAPER_1000 tv_console parity."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_tv_console_supports_macos_pbcopy_pbpaste_and_alpaca_paper_1000() -> None:
    """tv_console.sh supports macOS pbcopy/pbpaste, ALPACA_PAPER_1000 default, and valid bash."""
    script_path = REPO_ROOT / "scripts/tv_console.sh"
    text = script_path.read_text(encoding="utf-8")

    assert "command -v pbcopy" in text
    assert "command -v pbpaste" in text
    assert "tv_copy_pure_upstream()" in text
    assert "copy-pure-upstream)" in text
    assert 'TIER0_ALPACA_RPM="${TIER0_ALPACA_RPM:-1000}"' in text

    bash = shutil.which("bash")
    assert bash is not None
    syntax = subprocess.run([bash, "-n", str(script_path)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr


def test_justfile_tv_tickets_defaults_to_alpaca_paper_1000() -> None:
    """justfile tv-tickets defaults TIER0_ALPACA_RPM to 1000 on both unix and windows."""
    just_text = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    assert 'TIER0_ALPACA_RPM="${TIER0_ALPACA_RPM:-1000}"' in just_text
    assert "else { '1000' }" in just_text
