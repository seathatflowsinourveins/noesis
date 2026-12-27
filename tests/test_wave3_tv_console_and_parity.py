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

    # A local smoke test cannot establish personal OAuth, chart or cloud alert state.
    status = text.split("tv_mcp_status() {", 1)[1].split("\n}", 1)[0]
    powershell = script_path.with_suffix(".ps1").read_text(encoding="utf-8")
    ps_status = powershell.split("function tv-mcp-status {", 1)[1].split("\n}", 1)[0]
    ps_checks = powershell.split("function tv-e2e {", 1)[1].split("\n}", 1)[0]
    assert "continuing with local manifests" not in ps_checks
    assert "1000/3000rpm" not in ps_checks
    assert "LIVE_" not in ps_checks
    assert "tv-handles -VenueProfile $VenueProfile" in ps_checks
    assert "Marimo" not in status
    for body in (status, ps_status):
        assert "claude mcp list" not in body
        assert "uvx pinescript-mcp binary: available" not in body
        assert "tv_mcp_sync_receipt.json" not in body
        assert "curl " not in body
        assert "https://mcp.tradingview.com/mcp" in body
        assert "pinescript-mcp==0.7.7" in body
        assert "auth=unverified layout=unverified alerts=unverified" in body

    bash = shutil.which("bash")
    assert bash is not None
    syntax = subprocess.run([bash, "-n", str(script_path)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr


def test_justfile_tv_tickets_defaults_to_alpaca_paper_1000() -> None:
    """justfile tv-tickets defaults TIER0_ALPACA_RPM to 1000 on both unix and windows."""
    just_text = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    # The console adds the tick-chart guard to the three local pine-ci suites.
    console = (REPO_ROOT / "scripts" / "tv_console.sh").read_text(encoding="utf-8")
    pine_console = console.split("tv_pine_ci() {", 1)[1].split("\n}", 1)[0]
    powershell = (REPO_ROOT / "scripts/tv_console.ps1").read_text(encoding="utf-8")
    status = powershell.split("function tv-mcp-status {", 1)[1].split("\n}", 1)[0]
    guide = (REPO_ROOT / "src/tier0_sota/tv/REVIEW.md").read_text(encoding="utf-8")
    assert "uv run --offline --no-sync pytest -q" in pine_console
    assert "uvx" not in pine_console
    assert "just pine-ci" not in pine_console
    pine_recipe = just_text.split("\npine-ci:\n", 1)[1].split("\n#", 1)[0]
    assert "uvx" not in pine_recipe and "uvx" not in status
    assert "just pine-ci" in status and "can download" not in status
    assert "tests/test_tv_pine_v6_and_bridge.py" in pine_recipe
    for suite in (
        "tests/test_tv_pine_v6_and_bridge.py",
        "tests/test_zero_self_invention_strategies.py",
        "tests/test_wave38_tv_ta14_and_layout_manifest.py",
        "tests/test_w61_pine_isticks_guard.py",
    ):
        assert suite in pine_console
        assert suite in status
        assert suite in guide.split("## Required Verification Commands", 1)[1]
    assert 'TIER0_ALPACA_RPM="${TIER0_ALPACA_RPM:-1000}"' in just_text
    assert "else { '1000' }" in just_text
