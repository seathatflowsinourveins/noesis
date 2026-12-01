"""Pins the live supervisor's launch flags: both launch paths agree and encode the E2E stage."""

from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal

import pytest
from tests import live_launch_flags as llf

from tier0_sota.live import paper_farm as pf

# Live E2E stage (ADR-0045): scanner-originated entries take the 1-share micro path.
# Confidence-scaled sizing and high-confidence auto-leverage stay off until the exit checklist in
# LIVE_E2E_STAGE_MANIFEST.json passes.
E2E_STAGE_FLAGS = {
    "LIVE_EXECUTION_ENABLED": "false",
    "TIER0_LIVE_MICRO_1SHARE_ENABLED": "true",
    "TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED": "false",
    "TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED": "false",
}
CAP_FLAGS = (
    "TIER0_LIVE_MAX_NOTIONAL_PCT",
    "TIER0_LIVE_RISK_PER_TRADE_PCT",
    "TIER0_LIVE_MAX_PORTFOLIO_NOTIONAL_PCT",
)
_SIZING = "TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED"


def _launch_text_is_clean(text: str) -> bool:
    """True iff every live flag is assigned exactly once, and only after the fnox exec prefix."""
    try:
        flags = llf.live_flags_after_fnox(text)
    except AssertionError:
        return False
    occurrences = llf.live_flag_name_occurrences(text)
    return set(occurrences) == set(flags) and all(count == 1 for count in occurrences.values())


def test_each_live_flag_is_assigned_exactly_once_per_launch_path() -> None:
    """No duplicate, quoted duplicate, `Environment=` line or pre-prefix assignment can hide."""
    assert _launch_text_is_clean(llf.unit_text())
    assert _launch_text_is_clean(llf.live_up_unix_body())


def test_unit_and_foreground_launch_carry_identical_live_flags() -> None:
    assert llf.unit_live_flags() == llf.live_up_live_flags()


def test_launch_flags_encode_the_live_e2e_stage() -> None:
    flags = llf.unit_live_flags()
    assert set(flags) == set(E2E_STAGE_FLAGS) | set(CAP_FLAGS)
    for name, value in E2E_STAGE_FLAGS.items():
        assert flags.get(name) == value, f"{name} must be {value} during the live E2E stage"

    # The code reads the same strings the unit sets: scanner entries resolve to the micro path.
    assert pf.is_live_micro_1share_enabled(flags) is True
    assert pf.is_live_dynamic_confidence_sizing_enabled(flags) is False
    assert pf.is_live_auto_leverage_high_confidence_enabled(flags) is False


def test_launch_caps_are_explicit_and_inside_the_hard_bounds() -> None:
    flags = llf.unit_live_flags()
    for name in CAP_FLAGS:
        assert name in flags, f"{name} must be explicit in the live launch line"
    max_notional, risk_per_trade, max_portfolio = pf.resolve_live_confidence_bounds(flags)
    assert Decimal("0") < max_notional <= Decimal("0.20")
    assert Decimal("0") < risk_per_trade <= Decimal("0.0050")
    assert Decimal("0") < max_portfolio <= Decimal("0.60")


def _quoted_duplicate(text: str) -> str:
    return text.replace(f"{_SIZING}=false", f'{_SIZING}=false {_SIZING}="true"', 1)


def _quoted_word_duplicate(text: str) -> str:
    return text.replace(f"{_SIZING}=false", f"{_SIZING}=false '{_SIZING}=true'", 1)


def _before_the_fnox_prefix(text: str) -> str:
    return text.replace("fnox exec --profile live", f"{_SIZING}=true fnox exec --profile live", 1)


def _environment_line(text: str) -> str:
    return text.replace("[Service]\n", f"[Service]\nEnvironment={_SIZING}=true\n", 1)


def _second_fnox_invocation(text: str) -> str:
    return text + f"\nfnox  exec --profile live -- env {_SIZING}=true python\n"


@pytest.mark.parametrize(
    "tamper",
    [
        _quoted_duplicate,
        _quoted_word_duplicate,
        _before_the_fnox_prefix,
        _environment_line,
        _second_fnox_invocation,
    ],
)
def test_tampered_unit_text_is_detected(tamper: Callable[[str], str]) -> None:
    """A later or differently quoted assignment would win at run time; each form must be caught."""
    original = llf.unit_text()
    tampered = tamper(original)
    assert tampered != original
    assert _launch_text_is_clean(original) is True
    assert _launch_text_is_clean(tampered) is False
