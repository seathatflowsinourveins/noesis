"""Deterministic Hypothesis CI & unit parity tests for IBKR XNYS calendar and Rule 612 SSR."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import exchange_calendars as ec
import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from tests.test_ibkr_paper_native_submitter import _du_test_account, _StubIbkrTransport

from tier0_sota import engine
from tier0_sota.live.ibkr_submitter import (
    _classify_active_ibkr_session_at_et,
    classify_ibkr_session_et,
    resolve_ibkr_session_order_contract,
)
from tier0_sota.live.paper_farm import IbkrPaperAdapter, evaluate_pretrade_ssr_short_entry

NY_TZ = ZoneInfo("America/New_York")

# Deterministic Hypothesis CI settings (Review 07 verified safe-to-land settings;
# applied per-test so importing this module never mutates global Hypothesis state).
_CI_HYPOTHESIS_SETTINGS = settings(
    derandomize=True,
    database=None,
    deadline=None,
    max_examples=100,
    suppress_health_check=[HealthCheck.too_slow],
)


def _et_to_utc(year: int, month: int, day: int, hour: int, minute: int) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=NY_TZ).astimezone(UTC)


@pytest.mark.parametrize(
    ("et_tuple", "expected"),
    [
        # Regular trading week (Mon Dec 7, 2026)
        ((2026, 12, 7, 2, 0), "OVERNIGHT"),
        ((2026, 12, 7, 3, 49), "OVERNIGHT"),
        ((2026, 12, 7, 3, 50), "CLOSED"),
        ((2026, 12, 7, 3, 59), "CLOSED"),
        ((2026, 12, 7, 4, 0), "PRE_MARKET"),
        ((2026, 12, 7, 9, 29), "PRE_MARKET"),
        ((2026, 12, 7, 9, 30), "RTH"),
        ((2026, 12, 7, 15, 59), "RTH"),
        ((2026, 12, 7, 16, 0), "AFTER_HOURS"),
        ((2026, 12, 7, 19, 59), "AFTER_HOURS"),
        ((2026, 12, 7, 20, 0), "EARLY"),
        ((2026, 12, 7, 20, 59), "EARLY"),
        ((2026, 12, 7, 21, 0), "OVERNIGHT"),
        # Sunday evening before regular Monday (Sun Dec 6, 2026)
        ((2026, 12, 6, 17, 59), "CLOSED"),
        ((2026, 12, 6, 18, 0), "EARLY"),
        ((2026, 12, 6, 20, 59), "EARLY"),
        ((2026, 12, 6, 21, 0), "OVERNIGHT"),
        # Sunday evening before Monday US holiday (Sun Jan 18 before MLK Day Mon Jan 19, 2026)
        ((2026, 1, 18, 18, 30), "CLOSED"),
        ((2026, 1, 18, 20, 30), "CLOSED"),
        ((2026, 1, 18, 21, 30), "CLOSED"),
        # MLK Day full holiday (Mon Jan 19, 2026) -> closed until 20:00 ET opening for Tue Jan 20
        ((2026, 1, 19, 1, 30), "CLOSED"),
        ((2026, 1, 19, 10, 30), "CLOSED"),
        ((2026, 1, 19, 19, 59), "CLOSED"),
        ((2026, 1, 19, 20, 30), "EARLY"),
        ((2026, 1, 19, 21, 30), "OVERNIGHT"),
        # Thanksgiving Eve (Wed Nov 25, 2026): evening closed because Thu Nov 26 is Thanksgiving
        ((2026, 11, 25, 19, 59), "AFTER_HOURS"),
        ((2026, 11, 25, 20, 0), "CLOSED"),
        ((2026, 11, 25, 21, 30), "CLOSED"),
        # Thanksgiving Day (Thu Nov 26, 2026): closed all day, opens 20:00 ET for Black Friday
        ((2026, 11, 26, 1, 0), "CLOSED"),
        ((2026, 11, 26, 12, 0), "CLOSED"),
        ((2026, 11, 26, 19, 59), "CLOSED"),
        ((2026, 11, 26, 20, 30), "EARLY"),
        ((2026, 11, 26, 21, 30), "OVERNIGHT"),
        # Black Friday early close (Fri Nov 27, 2026): RTH ends 13:00 ET, AH ends 17:00 ET
        ((2026, 11, 27, 2, 0), "OVERNIGHT"),
        ((2026, 11, 27, 3, 55), "CLOSED"),
        ((2026, 11, 27, 12, 59), "RTH"),
        ((2026, 11, 27, 13, 0), "AFTER_HOURS"),
        ((2026, 11, 27, 16, 59), "AFTER_HOURS"),
        ((2026, 11, 27, 17, 0), "CLOSED"),
        ((2026, 11, 27, 20, 30), "CLOSED"),
        # Christmas Eve early close (Thu Dec 24, 2026): RTH 13:00, AH 17:00, evening CLOSED (Dec 25)
        ((2026, 12, 24, 12, 59), "RTH"),
        ((2026, 12, 24, 13, 0), "AFTER_HOURS"),
        ((2026, 12, 24, 16, 59), "AFTER_HOURS"),
        ((2026, 12, 24, 17, 0), "CLOSED"),
        ((2026, 12, 24, 20, 30), "CLOSED"),
        ((2026, 12, 24, 21, 30), "CLOSED"),
        # Christmas Day full holiday (Fri Dec 25, 2026): closed all 24h
        ((2026, 12, 25, 1, 0), "CLOSED"),
        ((2026, 12, 25, 10, 30), "CLOSED"),
        ((2026, 12, 25, 15, 0), "CLOSED"),
        ((2026, 12, 25, 20, 30), "CLOSED"),
        ((2026, 12, 25, 22, 0), "CLOSED"),
    ],
    ids=[
        "regular-mon-0200-overnight",
        "regular-mon-0349-overnight",
        "regular-mon-0350-pause-closed",
        "regular-mon-0359-pause-closed",
        "regular-mon-0400-premarket",
        "regular-mon-0929-premarket",
        "regular-mon-0930-rth",
        "regular-mon-1559-rth",
        "regular-mon-1600-afterhours",
        "regular-mon-1959-afterhours",
        "regular-mon-2000-early",
        "regular-mon-2059-early",
        "regular-mon-2100-overnight",
        "regular-sun-1759-closed",
        "regular-sun-1800-early",
        "regular-sun-2059-early",
        "regular-sun-2100-overnight",
        "holiday-eve-sun-1830-closed-before-mlk",
        "holiday-eve-sun-2030-closed-before-mlk",
        "holiday-eve-sun-2130-closed-before-mlk",
        "mlk-holiday-0130-closed",
        "mlk-holiday-1030-closed",
        "mlk-holiday-1959-closed",
        "mlk-holiday-2030-early-for-tue",
        "mlk-holiday-2130-overnight-for-tue",
        "thanksgiving-eve-1959-afterhours",
        "thanksgiving-eve-2000-closed",
        "thanksgiving-eve-2130-closed",
        "thanksgiving-0100-closed",
        "thanksgiving-1200-closed",
        "thanksgiving-1959-closed",
        "thanksgiving-2030-early-for-black-friday",
        "thanksgiving-2130-overnight-for-black-friday",
        "black-friday-0200-overnight",
        "black-friday-0355-pause-closed",
        "black-friday-1259-rth",
        "black-friday-1300-afterhours",
        "black-friday-1659-afterhours",
        "black-friday-1700-closed",
        "black-friday-2030-closed",
        "xmas-eve-1259-rth",
        "xmas-eve-1300-afterhours",
        "xmas-eve-1659-afterhours",
        "xmas-eve-1700-closed",
        "xmas-eve-2030-closed-before-xmas",
        "xmas-eve-2130-closed-before-xmas",
        "xmas-day-0100-closed",
        "xmas-day-1030-closed",
        "xmas-day-1500-closed",
        "xmas-day-2030-closed",
        "xmas-day-2200-closed",
    ],
)
def test_ibkr_session_holidays_and_early_closes_gated_by_xnys(
    et_tuple: tuple[int, int, int, int, int],
    expected: str,
) -> None:
    utc_dt = _et_to_utc(*et_tuple)
    actual = _classify_active_ibkr_session_at_et(utc_dt)
    assert actual == expected
    if expected == "CLOSED":
        contract = resolve_ibkr_session_order_contract("OVERNIGHT", now_utc=utc_dt)
        assert contract.ibkr_session == "CLOSED"
        assert contract.admitted is False
    elif expected == "EARLY":
        contract = resolve_ibkr_session_order_contract("EARLY", now_utc=utc_dt)
        assert contract.admitted is True
        assert contract.venue == "EARLY"
        assert contract.omit_outside_rth is True
        assert not any("outsideRth" in tag for tag in contract.format_nautilus_tags())
    elif expected == "OVERNIGHT":
        contract = resolve_ibkr_session_order_contract("OVERNIGHT", now_utc=utc_dt)
        assert contract.admitted is True
        assert contract.venue == "SMART"
        assert contract.outside_rth is True
        assert contract.omit_outside_rth is False
        assert contract.include_overnight is False


@_CI_HYPOTHESIS_SETTINGS
@given(
    day_offset=st.integers(min_value=0, max_value=364),
    minute_of_day=st.integers(min_value=0, max_value=1439),
)
@example(day_offset=357, minute_of_day=13 * 60)  # Dec 24, 2026 13:00 ET early close
@example(day_offset=358, minute_of_day=10 * 60)  # Dec 25, 2026 10:00 ET Christmas holiday
@example(day_offset=329, minute_of_day=12 * 60)  # Nov 26, 2026 12:00 ET Thanksgiving holiday
@example(day_offset=330, minute_of_day=17 * 60)  # Nov 27, 2026 17:00 ET Black Friday AH close
@example(day_offset=17, minute_of_day=20 * 60 + 30)  # Sun Jan 18, 2026 20:30 ET before MLK Day
@example(day_offset=340, minute_of_day=3 * 60 + 55)  # Mon Dec 7, 2026 03:55 ET closed pause
def test_ibkr_session_hypothesis_ci_calendar_and_pause_invariants(
    day_offset: int,
    minute_of_day: int,
) -> None:
    """Deterministic Hypothesis CI invariant check against XNYS across full 2026 calendar."""
    ny_day = date(2026, 1, 1) + timedelta(days=day_offset)
    et_dt = datetime(
        ny_day.year, ny_day.month, ny_day.day, minute_of_day // 60, minute_of_day % 60, tzinfo=NY_TZ
    )
    utc_dt = et_dt.astimezone(UTC)
    label = _classify_active_ibkr_session_at_et(utc_dt)

    xnys = ec.get_calendar("XNYS")
    today_is_session = xnys.is_session(ny_day.isoformat())
    next_is_session = xnys.is_session((ny_day + timedelta(days=1)).isoformat())
    bounds = engine.us_equity_session_bounds_et(ny_day)

    # 1. Daily 03:50-04:00 ET transition pause is ALWAYS CLOSED.
    if 3 * 60 + 50 <= minute_of_day < 4 * 60:
        assert label == "CLOSED"
        return

    # 2. Post-midnight 00:00-03:50 ET is OVERNIGHT iff today is an XNYS session.
    if minute_of_day < 3 * 60 + 50:
        assert label == ("OVERNIGHT" if today_is_session else "CLOSED")
        return

    # 3. Evening EARLY/OVERNIGHT opens ONLY if tomorrow is an XNYS session (no holiday jump).
    if ny_day.weekday() == 6 and minute_of_day >= 18 * 60:
        if not next_is_session:
            assert label == "CLOSED"
        else:
            assert label == ("EARLY" if minute_of_day < 21 * 60 else "OVERNIGHT")
        return
    if ny_day.weekday() in (0, 1, 2, 3) and minute_of_day >= 20 * 60:
        if not next_is_session:
            assert label == "CLOSED"
        else:
            assert label == ("EARLY" if minute_of_day < 21 * 60 else "OVERNIGHT")
        return

    # 4. Full holidays and weekends are ALWAYS CLOSED outside verified evening openers.
    if not today_is_session:
        assert label == "CLOSED"
        return

    # 5. Active trading days match exact upstream XNYS/NYSE regular & early-close bounds.
    assert bounds is not None
    rth_close_min = bounds.regular_close.hour * 60 + bounds.regular_close.minute
    post_close_min = bounds.post_close.hour * 60 + bounds.post_close.minute
    if 4 * 60 <= minute_of_day < 9 * 60 + 30:
        assert label == "PRE_MARKET"
    elif 9 * 60 + 30 <= minute_of_day < rth_close_min:
        assert label == "RTH"
    elif rth_close_min <= minute_of_day < post_close_min:
        assert label == "AFTER_HOURS"
    else:
        assert label == "CLOSED"

    # 6. classify_ibkr_session_et matches active session when queried with active label.
    assert classify_ibkr_session_et(label, now_utc=utc_dt) == label


def test_ibkr_early_to_overnight_stop_rollover_and_rule612_subpenny_rejection(
    tmp_path: Path,
) -> None:
    """Verify EARLY -> OVERNIGHT stop rollover, Christmas refusal, and P2-1 sub-penny >= $1.00."""
    # 1. Synthetic stop armed in EARLY rolls cleanly into OVERNIGHT SMART, fails closed on Dec 25.
    thu_early_utc = _et_to_utc(2026, 11, 26, 20, 30)  # Thanksgiving eve for Black Friday -> EARLY
    thu_ovn_utc = _et_to_utc(2026, 11, 26, 21, 15)  # OVERNIGHT SMART for Black Friday
    fri_pause_utc = _et_to_utc(2026, 11, 27, 3, 55)  # 03:50-04:00 ET CLOSED pause
    xmas_utc = _et_to_utc(2026, 12, 25, 11, 0)  # Christmas holiday CLOSED

    adapter = IbkrPaperAdapter(tmp_path, port=4002, client_id=203)
    transport = _StubIbkrTransport()
    adapter.attach_native_submitter(account_id=_du_test_account("8877665"), transport=transport)
    assert adapter.submitter is not None
    adapter.write_status(
        gateway_ready=True, equity=200_000.0, tcp_reachable=True, now_utc=thu_early_utc
    )
    adapter.submitter.early_permission_verified = True
    adapter.submitter.synthetic_supervisor_armed = True
    assert adapter.submitter.heartbeat_synthetic_supervisor(now_utc=thu_early_utc) is not None

    entry = adapter.submit_guarded_entry(
        symbol="NVDA",
        side="SHORT",
        ref_price=Decimal("140.00"),
        session="EARLY",
        now_utc=thu_early_utc,
        client_order_id="cid-cal-early-entry",
    )
    assert entry["admitted"] is True
    assert entry["session"] == "EARLY"
    assert entry["venue"] == "EARLY"
    assert entry["omit_outside_rth"] is True

    transport.executions.append(
        {
            "exec_id": "EXEC-CAL-1",
            "client_order_id": "cid-cal-early-entry",
            "venue_order_id": entry["broker_order_id"],
            "symbol": "NVDA",
            "side": "SHORT",
            "filled_qty": entry["qty"],
            "fill_price": 140.0,
            "session": "EARLY",
            "exec_time_utc": thu_early_utc.isoformat(),
        }
    )
    transport.positions.append({"symbol": "NVDA", "qty": -entry["qty"]})
    adapter.reconcile_broker_state(now_utc=thu_early_utc)

    breach_px = Decimal(str(entry["stop_price"])) + Decimal("0.50")

    # Closed pause (03:55 ET) fails closed.
    pause_exit = adapter.trigger_synthetic_protective_exit(
        symbol="NVDA",
        mark_price=breach_px,
        session=None,
        now_utc=fri_pause_utc,
        client_order_id="cid-cal-pause-refused",
    )
    assert pause_exit["admitted"] is False
    assert pause_exit["triggered"] is True

    # Christmas Day full holiday fails closed.
    xmas_exit = adapter.trigger_synthetic_protective_exit(
        symbol="NVDA",
        mark_price=breach_px,
        session=None,
        now_utc=xmas_utc,
        client_order_id="cid-cal-xmas-refused",
    )
    assert xmas_exit["admitted"] is False
    assert xmas_exit["triggered"] is True

    # Rollover to OVERNIGHT (21:15 ET) routes to SMART + outsideRth=True.
    rolled = adapter.trigger_synthetic_protective_exit(
        symbol="NVDA",
        mark_price=breach_px,
        session=None,
        now_utc=thu_ovn_utc,
        client_order_id="cid-cal-ovn-rollover",
    )
    assert rolled["admitted"] is True
    assert rolled["session"] == "OVERNIGHT"
    assert rolled["venue"] == "SMART"
    assert rolled["outside_rth"] is True
    assert rolled["omit_outside_rth"] is False
    assert rolled["unprotected_shares_count"] == 0

    # 2. P2-1 aligned to paper_farm.py:3995-4008: sub-penny >= $1.00 bid & off-grid price checks.
    subpenny_bid_101 = evaluate_pretrade_ssr_short_entry(
        symbol="NVDA",
        side="SHORT",
        ssr_active=True,
        order_price=Decimal("1.01"),
        best_bid=Decimal("1.0001"),
    )
    assert subpenny_bid_101.allowed is False
    assert subpenny_bid_101.reason == "REG_SHO_201_SSR_REJECT_AT_OR_BELOW_NBB"
    assert subpenny_bid_101.repriced_price == Decimal("1.02")

    subpenny_bid_102 = evaluate_pretrade_ssr_short_entry(
        symbol="NVDA",
        side="SHORT",
        ssr_active=True,
        order_price=Decimal("1.02"),
        best_bid=Decimal("1.0001"),
    )
    assert subpenny_bid_102.allowed is True
    assert subpenny_bid_102.reason == "REG_SHO_201_PASSIVE_ABOVE_NBB"

    sub_dollar_boundary = evaluate_pretrade_ssr_short_entry(
        symbol="PENNY",
        side="SHORT",
        ssr_active=True,
        order_price=Decimal("1.00"),
        best_bid=Decimal("0.9999"),
    )
    assert sub_dollar_boundary.allowed is True
    assert sub_dollar_boundary.reason == "REG_SHO_201_PASSIVE_ABOVE_NBB"

    off_grid_order = evaluate_pretrade_ssr_short_entry(
        symbol="NVDA",
        side="SHORT",
        ssr_active=True,
        order_price=Decimal("1.011"),
        best_bid=Decimal("1.00"),
    )
    assert off_grid_order.allowed is False
    assert off_grid_order.reason == "REG_SHO_201_SSR_OFF_GRID_PRICE"
    assert off_grid_order.repriced_price == Decimal("1.02")


@_CI_HYPOTHESIS_SETTINGS
@given(
    sub_cents=st.integers(min_value=1, max_value=99),
    whole_dollars=st.integers(min_value=1, max_value=500),
)
@example(sub_cents=1, whole_dollars=1)  # best_bid=1.0001 vs order_price=1.01 (Review 07 P2-1)
def test_hypothesis_ci_subpenny_ge_one_dollar_rule612_rejection(
    sub_cents: int,
    whole_dollars: int,
) -> None:
    """Off-grid sub-penny orders >= $1.00 reject; sub-penny bids require +$0.02 uptick."""
    off_grid_px = Decimal(whole_dollars) + Decimal(sub_cents) / Decimal("10000")
    # Skip exact $0.01 multiples (only test strictly sub-penny prices >= $1.00).
    if (off_grid_px % Decimal("0.01")) != Decimal("0"):
        res_off = evaluate_pretrade_ssr_short_entry(
            symbol="TEST",
            side="SHORT",
            ssr_active=True,
            order_price=off_grid_px,
            best_bid=Decimal(whole_dollars),
        )
        assert res_off.allowed is False
        assert res_off.reason == "REG_SHO_201_SSR_OFF_GRID_PRICE"
        assert res_off.repriced_price is not None
        assert (res_off.repriced_price % Decimal("0.01")) == Decimal("0")

        # Sub-penny bid >= $1.00 (e.g. 1.0001) rejects +$0.01 (1.01) and requires ceil(bid+$0.01).
        plus_one_cent = Decimal(whole_dollars) + Decimal("0.01")
        res_bid = evaluate_pretrade_ssr_short_entry(
            symbol="TEST",
            side="SHORT",
            ssr_active=True,
            order_price=plus_one_cent,
            best_bid=off_grid_px,
        )
        assert res_bid.allowed is False
        assert res_bid.reason == "REG_SHO_201_SSR_REJECT_AT_OR_BELOW_NBB"
        assert res_bid.repriced_price is not None
        assert res_bid.repriced_price >= Decimal(whole_dollars) + Decimal("0.02")
