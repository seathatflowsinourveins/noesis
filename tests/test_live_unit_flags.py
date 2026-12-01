"""Pins the live supervisor's launch flags: both launch paths agree and encode the E2E stage."""

from __future__ import annotations

import re
from decimal import Decimal
from pathlib import Path

from tier0_sota.live import paper_farm as pf

REPO_ROOT = Path(__file__).resolve().parents[1]
UNIT_PATH = REPO_ROOT / "docker" / "systemd" / "tier0-live-supervisor.service"
JUSTFILE_PATH = REPO_ROOT / "justfile"

_FNOX_LIVE_EXEC = (
    "fnox exec --profile live --no-defaults -- env -u APCA_API_KEY_ID -u APCA_API_SECRET_KEY"
)
_FLAG_RE = re.compile(r"(?<![A-Z0-9_])(LIVE_EXECUTION_ENABLED|TIER0_LIVE_[A-Z0-9_]+)=([^\s\"']+)")

# Live E2E stage: scanner-originated entries take the 1-share micro path. Confidence-scaled
# sizing and high-confidence auto-leverage stay off until the E2E checklist passes.
E2E_STAGE_FLAGS = {
    "LIVE_EXECUTION_ENABLED": "false",
    "TIER0_LIVE_MICRO_1SHARE_ENABLED": "true",
    "TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED": "false",
    "TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED": "false",
}


def _launch_flag_pairs(launch_tail: str) -> list[tuple[str, str]]:
    """Return every live flag assignment that follows the fnox live exec prefix."""
    return [(m.group(1), m.group(2)) for m in _FLAG_RE.finditer(launch_tail)]


def _unit_launch_tail() -> str:
    unit = UNIT_PATH.read_text(encoding="utf-8")
    launch = unit.split("ExecStart=", 1)[1].split("[Install]", 1)[0]
    assert launch.count(_FNOX_LIVE_EXEC) == 1
    return launch.split(_FNOX_LIVE_EXEC, 1)[1]


def _live_up_foreground_tail() -> str:
    just_txt = JUSTFILE_PATH.read_text(encoding="utf-8")
    match = re.search(r"(?m)^\[unix\]\nlive-up[^\n:]*:\n((?:    [^\n]*\n?)+)", just_txt)
    assert match is not None, "justfile missing [unix] live-up"
    body = match.group(1)
    assert body.count(_FNOX_LIVE_EXEC) == 1
    return body.split(_FNOX_LIVE_EXEC, 1)[1]


def test_live_flags_are_set_after_the_fnox_exec_prefix_and_never_before_it() -> None:
    """Flags placed inside the fnox exec cannot be overridden by the fnox profile."""
    unit = UNIT_PATH.read_text(encoding="utf-8")
    unit_head = unit.split("ExecStart=", 1)[1].split(_FNOX_LIVE_EXEC, 1)[0]
    assert _launch_flag_pairs(unit_head) == []
    assert not any(line.startswith("Environment=TIER0_LIVE_") for line in unit.splitlines())
    assert not any(line.startswith("Environment=LIVE_EXECUTION") for line in unit.splitlines())


def test_unit_and_foreground_launch_carry_identical_live_flags() -> None:
    unit_pairs = _launch_flag_pairs(_unit_launch_tail())
    fg_pairs = _launch_flag_pairs(_live_up_foreground_tail())
    for pairs in (unit_pairs, fg_pairs):
        names = [name for name, _ in pairs]
        assert len(names) == len(set(names)), f"duplicate live flag assignment: {names}"
    assert dict(unit_pairs) == dict(fg_pairs)


def test_launch_flags_encode_the_live_e2e_stage() -> None:
    flags = dict(_launch_flag_pairs(_unit_launch_tail()))
    for name, value in E2E_STAGE_FLAGS.items():
        assert flags.get(name) == value, f"{name} must be {value} during the live E2E stage"

    # The code reads the same strings the unit sets: scanner entries resolve to the micro path.
    assert pf.is_live_micro_1share_enabled(flags) is True
    assert pf.is_live_dynamic_confidence_sizing_enabled(flags) is False
    assert pf.is_live_auto_leverage_high_confidence_enabled(flags) is False


def test_launch_caps_are_explicit_and_inside_the_hard_bounds() -> None:
    flags = dict(_launch_flag_pairs(_unit_launch_tail()))
    for name in (
        "TIER0_LIVE_MAX_NOTIONAL_PCT",
        "TIER0_LIVE_RISK_PER_TRADE_PCT",
        "TIER0_LIVE_MAX_PORTFOLIO_NOTIONAL_PCT",
    ):
        assert name in flags, f"{name} must be explicit in the live launch line"
    max_notional, risk_per_trade, max_portfolio = pf.resolve_live_confidence_bounds(flags)
    assert Decimal("0") < max_notional <= Decimal("0.20")
    assert Decimal("0") < risk_per_trade <= Decimal("0.0050")
    assert Decimal("0") < max_portfolio <= Decimal("0.60")
