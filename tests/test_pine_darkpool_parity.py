"""Darkpool decisive signal and webhook stop parity without a cloud Pine runtime."""

import ast
import re
from decimal import Decimal
from itertools import product
from math import floor
from pathlib import Path

import pytest
from tests.test_tv_pine_v6_and_bridge import _render_darkpool_rth_payload

from tier0_sota.engine import get_session_protection_profile, select_pooled_trailing_schedule
from tier0_sota.risk import Side, compute_capped_stop_price
from tier0_sota.tv.bridge import validate_tv_alert_payload

PINE = Path(__file__).resolve().parents[1] / "pine"
DARKPOOL = (PINE / "tier0_darkpool_uv_buildup.pine").read_text(encoding="utf-8")


def _rhs(name: str) -> str:
    (expr,) = re.findall(rf"^(?:(?:bool|int)\s+)?{name}\s*=\s*(.+)$", DARKPOOL, re.M)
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
    names = ("peak_rev_proxy", "decisive_long_mover", "decisive_short_mover", "decisive_short_rev")
    predicates = {
        name: ast.parse(_rhs(name).replace("barstate.isconfirmed", "confirmed"), mode="eval").body
        for name in names
    }
    # Exercise the actual selector order, including distribution on a UV ramp.
    selector = re.fullmatch(r"((?:\w+ \? -?\d+ : )+)0", _rhs("decisive_signal"))
    assert selector is not None
    branches = re.findall(r"(\w+) \? (-?\d+) : ", selector[1])
    for confirmed, gate, divergence, climax, ramp in product((False, True), repeat=5):
        flags = dict(
            confirmed=confirmed,
            dp_distrib_bear=confirmed,
            dp_decisive_gate=gate,
            cvd_bear_div=divergence,
            climax_spike=climax,
            uv_ramp=ramp,
            first_hint_uv_ignition=False,
            dp_absorb_bull=False,
            decisive_long_rev=False,
        )
        for name, expr in predicates.items():
            flags[name] = _predicate(expr, flags)
        signal = next((int(value) for name, value in branches if flags[name]), 0)
        peak = divergence or climax
        assert flags["decisive_short_mover"] == (confirmed and gate and not peak)
        assert flags["decisive_short_rev"] == (confirmed and gate and peak)
        assert signal == ((-1 if peak else -2) if confirmed and gate else 0)


def test_distribution_webhook_takes_precedence_over_first_hint() -> None:
    # A green candle can reclaim VWAP but still close near its low (distribution).
    branches = re.findall(
        r'^    (?:else )?if (.+)\n        send_dp_alert\("(BUY|SELL)"', DARKPOOL, re.M
    )
    for distribution, expected in ((False, "BUY"), (True, "SELL")):
        flags = dict(
            first_hint_uv_ignition=True, dp_absorb_bull=False, dp_distrib_bear=distribution
        )
        side = next(
            side for expr, side in branches if _predicate(ast.parse(expr, mode="eval").body, flags)
        )
        assert side == expected


@pytest.mark.parametrize("emitter", ["emit_dp_alert_json", "emit_dp_grand_alert_json"])
@pytest.mark.parametrize("raw", [0.0150005, 0.0300005])
def test_live_intake_natr_halfway(
    emitter: str, raw: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Pine math.round rounds positive ties up; formatting the raw float separately can round down.
    assert _rhs("dp_natr") == "math.round(atr_pct_dp, 6)"
    natr = floor(raw * 1_000_000 + 0.5) / 1_000_000
    tiers = re.fullmatch(
        r'dp_natr <= ([\d.]+) \? "(\w+)" : dp_natr <= ([\d.]+) \? "(\w+)" : "(\w+)"',
        _rhs("dp_sched"),
    )
    assert tiers is not None
    schedule = (
        tiers[2] if natr <= float(tiers[1]) else tiers[4] if natr <= float(tiers[3]) else tiers[5]
    )
    cap = _pine_cap(schedule, "RTH")
    entry = Decimal("100")
    stop = _pine_stop(entry, cap, "LONG")
    assert stop is not None
    bar_ms = 1760542200000  # 2025-10-15 15:30 UTC, inside XNYS RTH
    monkeypatch.setattr("tier0_sota.tv.bridge.time.time_ns", lambda: (bar_ms + 5_000) * 1_000_000)
    subs = {
        'str.tostring(time_close, "0")': str(bar_ms),
        'str.tostring(trig_px, "0.####")': str(entry),
        'str.tostring(stp_px, "0.####")': str(stop),
        'str.tostring(stp_d, "0.######")': str((entry - stop) / entry),
        "dp_sched": schedule,
        'str.tostring(dp_natr, "0.######")': f"{natr:.6f}",
    }
    if emitter == "emit_dp_grand_alert_json":
        subs.update(
            {
                "cal_cat": "EARLY_EXTREME_VOL_BREAKPOINT",
                "rev_stage": "NONE",
                "str.tostring(reconcile_rev_sig != 0)": "false",
                'str.tostring(rec_px, "0.####")': "101",
                'str.tostring(dp_vwap_dist_natr, "0.##")': "0.75",
            }
        )
    payload = _render_darkpool_rth_payload(emitter, subs)
    staged = validate_tv_alert_payload(payload, venue="IBKR", live_intake=True)
    assert (staged["natr_pct"], staged["trailing_schedule"], staged["stop_price"]) == (
        natr,
        schedule,
        float(stop),
    )
    if emitter == "emit_dp_grand_alert_json":
        assert staged["momentum_trigger_reason"]["reconcile_target_price"] == 101
    with pytest.raises(ValueError, match="mismatches NATR"):
        validate_tv_alert_payload(
            {**payload, "natr_pct": f"{raw:.6f}"}, venue="IBKR", live_intake=True
        )


def test_darkpool_uses_canonical_stop_for_both_payloads() -> None:
    def kernel(source: str) -> str:
        (body,) = re.findall(r"^hard_stop\([^\n]+\n((?:    [^\n]*\n)+)", source, re.M)
        return body

    for sibling in ("tier0_omni_sota_24x5.pine", "tier0_sota_strategy_24x5.pine"):
        assert kernel(DARKPOOL) == kernel((PINE / sibling).read_text(encoding="utf-8"))
    assert 'hard_stop(trig_px, sig_side == "BUY" ? 1 : -1, dp_init_cap)' in DARKPOOL
    for name in ("emit_dp_alert_json", "emit_dp_grand_alert_json"):
        (body,) = re.findall(rf"^{name}\([^\n]+\n((?:    [^\n]*\n)+)", DARKPOOL, re.M)
        assert r'",\"stop_price\":" + str.tostring(stp_px, "0.####")' in body
        assert re.search(rf"\b{name}\([^\n()]+, trig_px, stp_px\)", DARKPOOL)
    assert re.search(r"if not na\(stp_px\)\n        string payload = .*\n        alert\(", DARKPOOL)


def _pine_cap(schedule: str, session: str) -> Decimal:
    # Extract the two branches of the actual Pine table, not a copy of its rates.
    row = r"\(dp_is_rth \? ([\d.]+) : dp_is_ext \? ([\d.]+) : ([\d.]+)\)"
    table = re.fullmatch(rf'dp_sched == "(\w+)" \? {row} : {row}', _rhs("dp_init_cap"))
    assert table is not None
    assert _rhs("dp_is_ext") == "is_pre or dp_is_after"
    col = 0 if session == "RTH" else 2 if session == "OVERNIGHT" else 1
    return Decimal(table[(2 if schedule == table[1] else 5) + col])


def _pine_stop(entry: Decimal, cap: Decimal, side: Side) -> Decimal | None:
    """Integer mirror of hard_stop, including its strict distance and cap checks."""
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
    schedule, profiles = select_pooled_trailing_schedule(Decimal(natr))
    cap = _pine_cap(schedule, session)
    expected_cap = get_session_protection_profile(session, profiles).initial_max_loss_pct
    assert cap == expected_cap
    for price in ("10.03", "10.01", "0.85", "0.9999", "1.00", "1.01"):
        entry = Decimal(price)
        stop = _pine_stop(entry, cap, side)
        assert stop == compute_capped_stop_price(entry, side, max_loss_pct=expected_cap)
        if side == "LONG" and session == "RTH" and natr == "0.015" and price in {"10.03", "10.01"}:
            assert stop == Decimal("9.88" if price == "10.03" else "9.86")
    with pytest.raises(ValueError, match="Rule-612 stop"):
        compute_capped_stop_price(Decimal("0.0001"), side, max_loss_pct=expected_cap)
    assert _pine_stop(Decimal("0.0001"), cap, side) is None
