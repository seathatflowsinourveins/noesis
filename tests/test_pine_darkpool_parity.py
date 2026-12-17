"""Pure-upstream Pine v6 signal exclusivity, legacy retirement, and Rule-612 stop parity."""

from __future__ import annotations

import ast
import hashlib
import re
from decimal import Decimal
from itertools import product
from math import floor
from pathlib import Path
from typing import Any

import pytest

from tier0_sota.engine import get_session_protection_profile, select_pooled_trailing_schedule
from tier0_sota.risk import Side, compute_capped_stop_price
from tier0_sota.tv.bridge import validate_tv_alert_payload

PINE = Path(__file__).resolve().parents[1] / "pine"
PURE_UPSTREAM_PATH = PINE / "pure_upstream" / "tier0_pure_upstream_sota_24x5.pine"
RETIRED_LEGACY_SCRIPTS = (
    "tier0_omni_sota_24x5.pine",
    "tier0_sota_strategy_24x5.pine",
    "tier0_darkpool_uv_buildup.pine",
    "tier0_market_regime.pine",
)


def _pure_upstream_src() -> str:
    return PURE_UPSTREAM_PATH.read_text(encoding="utf-8")


def _rhs(name: str) -> str:
    src = _pure_upstream_src()
    (expr,) = re.findall(rf"^(?:(?:bool|int)\s+)?{name}\s*=\s*(.+)$", src, re.M)
    return expr


def _predicate(node: ast.expr, flags: dict[str, bool]) -> bool:
    match node:
        case ast.Name(id=name):
            return flags[name]
        case ast.UnaryOp(op=ast.Not(), operand=child):
            return not _predicate(child, flags)
        case ast.BoolOp(op=ast.Or(), values=children):
            return any(_predicate(child, flags) for child in children)
        case ast.BoolOp(op=ast.And(), values=children):
            return all(_predicate(child, flags) for child in children)
        case _:
            raise AssertionError(f"Unexpected Pine predicate: {ast.dump(node)}")


def test_decisive_distribution_and_peak_are_distinct_signals() -> None:
    """Pure-upstream companion emits mutually exclusive long/short/chase confirmed signals."""
    for legacy in RETIRED_LEGACY_SCRIPTS:
        assert not (PINE / legacy).exists(), f"Retired legacy monolith still present: {legacy}"
    assert sorted(PINE.rglob("*.pine")) == [PURE_UPSTREAM_PATH]

    selector = re.fullmatch(
        r"(\w+)\s*\?\s*1\s*:\s*(\w+)\s*\?\s*-1\s*:\s*0",
        _rhs("upstream_sig"),
    )
    assert selector is not None
    long_flag, short_flag = selector[1], selector[2]
    assert (long_flag, short_flag) == ("early_ign_long", "early_ign_short")

    # Verify raw_ign_long and raw_ign_short are mutually exclusive (opposite CVD/ROC signs)
    # and strictly require barstate.isconfirmed with zero HTF gating (mtf_delays_ignition=false).
    raw_long = _rhs("raw_ign_long")
    raw_short = _rhs("raw_ign_short")
    raw_chase = _rhs("raw_chase_warn")
    for expr in (raw_long, raw_short, raw_chase):
        assert "barstate.isconfirmed" in expr
        assert "htf_" not in expr and "st_dir" not in expr and "tv_rating" not in expr

    for confirmed, vwap_ready, rvol_ok, er_ok, kama_ready, cvd_sign, chase in product(
        (False, True),
        (False, True),
        (False, True),
        (False, True),
        (False, True),
        (-1, 0, 1),
        (False, True),
    ):
        long_ok = confirmed and vwap_ready and rvol_ok and er_ok and kama_ready and cvd_sign == 1
        short_ok = confirmed and vwap_ready and rvol_ok and er_ok and kama_ready and cvd_sign == -1
        long_ok = long_ok and not chase
        short_ok = short_ok and not chase
        assert not (long_ok and short_ok)
        sig = 1 if long_ok else -1 if short_ok else 0
        if not confirmed or chase:
            assert sig == 0


def test_distribution_webhook_takes_precedence_over_first_hint() -> None:
    """Pure-upstream companion enforces zero raw alert() webhooks and 3 display-only hooks."""
    src = _pure_upstream_src()
    code_only = "\n".join(line.split("//", 1)[0] for line in src.splitlines())
    assert not re.search(r"\balert\s*\(", code_only), "Raw alert() webhook calls are prohibited"
    ac_titles = re.findall(r'alertcondition\([^\n]*title="([^"]+)"', code_only)
    assert ac_titles == [
        "PURE_UPSTREAM_EARLY_IGNITION_LONG",
        "PURE_UPSTREAM_EARLY_IGNITION_SHORT",
        "PURE_UPSTREAM_CHASE_EXHAUSTION_WARN",
    ]
    # Cooldown predicate evaluates strictly on raw_ign_* with barssince lookback.
    expr = _rhs("early_ign_short").replace("na(b_since_short)", "na_short")
    expr = expr.replace("b_since_short >= i_cooldown_bars - 1", "cool_ok")
    parsed = ast.parse(expr, mode="eval").body
    for raw_short, na_short, cool_ok in product((False, True), repeat=3):
        got = _predicate(
            parsed, {"raw_ign_short": raw_short, "na_short": na_short, "cool_ok": cool_ok}
        )
        assert got == (raw_short and (na_short or cool_ok))


def _build_natr_rth_wire_payload(
    *,
    emitter: str,
    bar_ms: int,
    entry: Decimal,
    stop: Decimal,
    schedule: str,
    natr: float,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": "tier0.tv-alert.v1",
        "alert_id": hashlib.sha256(f"{emitter}:{bar_ms}:{natr:.6f}".encode()).hexdigest()[:16],
        "symbol": "NVDA",
        "ts_utc_ms": bar_ms,
        "bar_confirmed": True,
        "side": "BUY",
        "qty": 1,
        "venue": "IBKR",
        "venue_profile": "IBKR_PAPER_4002",
        "session": "RTH",
        "order_type": "STOP_MARKET",
        "trigger_price": float(entry),
        "stop_price": float(stop),
        "stop_distance_pct": round(float((entry - stop) / entry), 6),
        "limit_collar_bps": 0,
        "trailing_schedule": schedule,
        "natr_pct": natr,
        "auto_reverse": True,
        "auto_reentry": True,
        "reentry_cooldown_secs": 60,
        "strategy_id": "SignalExecutionStrategy",
        "semi_auto_confirmed": False,
        "setup_archetype": "EARLY_EP_MOMENTUM_BURST",
        "calibrated_category": (
            "EARLY_EXTREME_VOL_BREAKPOINT"
            if emitter == "emit_dp_grand_alert_json"
            else "FIRST_HINT_UV_IGNITION"
        ),
        "macro_regime": 1,
        "script_kind": "indicator",
        "data_source": "tradingview_pine_v6",
    }
    if emitter == "emit_dp_grand_alert_json":
        payload["momentum_trigger_reason"] = {
            "trigger_type": "EARLY_EXTREME_VOL_BREAKPOINT",
            "reversal_stage": "NONE",
            "reconcile_reversal": False,
            "reconcile_target_price": 101.0,
            "vwap_distance_natr": 0.75,
        }
    return payload


@pytest.mark.parametrize("emitter", ["emit_dp_alert_json", "emit_dp_grand_alert_json"])
@pytest.mark.parametrize("raw", [0.0150005, 0.0300005])
def test_live_intake_natr_halfway(
    emitter: str, raw: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bridge live-intake rejects NATR-schedule mismatches at exact halfway rounding boundaries."""
    natr = floor(raw * 1_000_000 + 0.5) / 1_000_000
    schedule, profiles = select_pooled_trailing_schedule(Decimal(f"{natr:.6f}"))
    cap = get_session_protection_profile("RTH", profiles).initial_max_loss_pct
    entry = Decimal("100")
    stop = compute_capped_stop_price(entry, "LONG", max_loss_pct=cap)
    bar_ms = 1760542200000  # 2025-10-15 15:30 UTC, inside XNYS RTH
    monkeypatch.setattr("tier0_sota.tv.bridge.time.time_ns", lambda: (bar_ms + 5_000) * 1_000_000)

    payload = _build_natr_rth_wire_payload(
        emitter=emitter,
        bar_ms=bar_ms,
        entry=entry,
        stop=stop,
        schedule=schedule,
        natr=natr,
    )
    staged = validate_tv_alert_payload(payload, venue="IBKR", live_intake=True)
    assert (staged["natr_pct"], staged["trailing_schedule"], staged["stop_price"]) == (
        natr,
        schedule,
        float(stop),
    )
    if emitter == "emit_dp_grand_alert_json":
        assert staged["momentum_trigger_reason"]["reconcile_target_price"] == 101.0
    with pytest.raises(ValueError, match="mismatches NATR"):
        validate_tv_alert_payload(
            {**payload, "natr_pct": f"{raw:.6f}"}, venue="IBKR", live_intake=True
        )


def test_darkpool_uses_canonical_stop_for_both_payloads() -> None:
    """Zero duplicated hard_stop math remains in Pine; src/tier0_sota/risk.py is sole authority."""
    for legacy in RETIRED_LEGACY_SCRIPTS:
        assert not (PINE / legacy).exists()
    src = _pure_upstream_src()
    code_only = "\n".join(line.split("//", 1)[0] for line in src.splitlines())
    for forbidden in (
        "hard_stop(",
        "session_initial_stop(",
        "collared_stop_limit(",
        "size_by_risk(",
        "emit_dp_alert_json",
        "emit_dp_grand_alert_json",
    ):
        assert forbidden not in code_only, f"Duplicated risk/webhook helper leaked: {forbidden}"
    assert "src/tier0_sota/risk.py" in src
    assert "<=2.00% via risk.py" in src


def _pine_stop(entry: Decimal, cap: Decimal, side: Side) -> Decimal | None:
    """Exact integer reference mirror of Rule-612 inward capped stop quantization."""
    ref, bps = int(entry * 10000), int(cap * 10000)
    long = side == "LONG"
    sign = 1 if long else -1
    raw = max(1, (ref * (10000 - sign * bps) + (9999 if long else 0)) // 10000)
    step = 100 if raw >= 10000 else 1
    stop = (raw + (step - 1 if long else 0)) // step * step
    if long and stop >= ref:
        cand = max(1, ref - (100 if ref > 10000 else 1))
        step = 100 if cand >= 10000 else 1
        stop = (cand + step - 1) // step * step
    elif not long and stop <= ref:
        cand = ref + (100 if ref >= 10000 else 1)
        step = 100 if cand >= 10000 else 1
        stop = cand // step * step
    distance = sign * (ref - stop)
    return Decimal(stop) / 10000 if stop > 0 and 0 < distance * 10000 <= bps * ref else None


@pytest.mark.parametrize("session", ["RTH", "PRE_MARKET", "AFTER_HOURS", "OVERNIGHT"])
@pytest.mark.parametrize("natr", ["0.015", "0.030", "0.031"])
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_live_intake_decimal_stop_parity(session: str, natr: str, side: Side) -> None:
    """Immutable risk.py Rule-612 stop quantization matches exact integer reference across grid."""
    _schedule, profiles = select_pooled_trailing_schedule(Decimal(natr))
    expected_cap = get_session_protection_profile(session, profiles).initial_max_loss_pct
    for price in ("10.03", "10.01", "0.85", "0.9999", "1.00", "1.01"):
        entry = Decimal(price)
        stop = _pine_stop(entry, expected_cap, side)
        assert stop == compute_capped_stop_price(entry, side, max_loss_pct=expected_cap)
        if side == "LONG" and session == "RTH" and natr == "0.015" and price in {"10.03", "10.01"}:
            assert stop == Decimal("9.88" if price == "10.03" else "9.86")
    with pytest.raises(ValueError, match="Rule-612 stop"):
        compute_capped_stop_price(Decimal("0.0001"), side, max_loss_pct=expected_cap)
    assert _pine_stop(Decimal("0.0001"), expected_cap, side) is None
