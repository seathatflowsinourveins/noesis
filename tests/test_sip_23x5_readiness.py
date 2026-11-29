"""Operational readiness tests for the 2026-12-06 CTA/UTP SIP 23x5 cutover (ADR-0013).

Verifies:
1. Pre-cutover BOATS overnight week (2026-11-29..2026-12-05) incurs zero regressions.
2. Post-cutover CTA/UTP SIP 23x5 launch night (Sun 2026-12-06 20:00->21:00 ET) and
   daily 20:00-21:00 ET SIP maintenance pause boundaries.
3. Post-cutover holiday & early-close handling (2026-12-24 Christmas Eve 13:00/17:00 ET).
4. Rule-612 collared STOP_LIMIT, 4-tier progressive trailing, and venue handle invariants
   across OVERNIGHT / EXTENDED / RTH / CLOSED sessions.
5. Alpaca DataFeed enum readiness (SIP, BOATS, OVERNIGHT) and fail-closed overnight short
   blocking / inverse-hedge routing in paper_farm.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

from alpaca.data.enums import DataFeed

from tier0_sota import engine
from tier0_sota import risk as rk
from tier0_sota.live import paper_farm

_NY = ZoneInfo("America/New_York")


def _et_ns(day: date, hh: int, mm: int) -> int:
    dt = datetime(day.year, day.month, day.day, hh, mm, tzinfo=_NY)
    return int(dt.astimezone(UTC).timestamp()) * 1_000_000_000


class _FakePaperTradingClient:
    """Minimal fail-closed Paper-only Alpaca client stub for overnight guard checks."""

    _sandbox = True
    paper = True
    _base_url = paper_farm.PAPER_ALPACA_ENDPOINT

    def __init__(self) -> None:
        self.submitted: list[Any] = []

    def submit_order(self, order_data: Any) -> Any:
        self.submitted.append(order_data)
        return SimpleNamespace(id=f"ord-sip23x5-{len(self.submitted)}", status="accepted")


def test_pre_cutover_boats_week_zero_regressions_2026_11_29_to_2026_12_05() -> None:
    """Before 2026-12-06, dark-SIP window stays False and 24/5 BOATS sessions stay intact."""
    assert date(2026, 12, 6) == engine.SIP_23X5_CUTOVER_DATE

    probe_times = (
        (0, 0),
        (3, 59),
        (4, 0),
        (9, 29),
        (9, 30),
        (15, 59),
        (16, 0),
        (19, 59),
        (20, 0),
        (20, 30),
        (20, 59),
        (21, 0),
        (23, 59),
    )
    day = date(2026, 11, 29)
    while day < engine.SIP_23X5_CUTOVER_DATE:
        consistency = engine.session_calendar_consistency(day)
        assert consistency["consistent"] is True, (day, consistency)
        assert consistency["reason"] == "ok", (day, consistency)
        assert consistency["source"] == "upstream", (day, consistency)
        for hh, mm in probe_times:
            assert not engine.is_sip_dark_boats_overnight_window_et(_et_ns(day, hh, mm)), (
                day,
                hh,
                mm,
            )
        day += timedelta(days=1)

    pre_cutover_checks = (
        (date(2026, 11, 29), 19, 59, "CLOSED"),
        (date(2026, 11, 29), 20, 0, "OVERNIGHT"),
        (date(2026, 11, 29), 21, 0, "OVERNIGHT"),
        (date(2026, 11, 30), 3, 59, "OVERNIGHT"),
        (date(2026, 11, 30), 4, 0, "PRE_MARKET"),
        (date(2026, 11, 30), 9, 30, "RTH"),
        (date(2026, 11, 30), 16, 0, "AFTER_HOURS"),
        (date(2026, 11, 30), 20, 0, "OVERNIGHT"),
        (date(2026, 12, 4), 19, 59, "AFTER_HOURS"),
        (date(2026, 12, 4), 20, 0, "CLOSED"),
        (date(2026, 12, 5), 12, 0, "CLOSED"),
        (date(2026, 12, 5), 20, 30, "CLOSED"),
    )
    for d, hh, mm, expected in pre_cutover_checks:
        assert engine.classify_us_equity_session_et(_et_ns(d, hh, mm)) == expected, (d, hh, mm)


def test_post_cutover_sip_23x5_launch_and_daily_maintenance_pause_boundaries() -> None:
    """Verify Sun 2026-12-06 20:00->21:00 ET cutover launch and Mon-Fri 23x5 boundaries."""
    cases = (
        # Sunday 2026-12-06 launch night: BOATS opens 20:00 (SIP dark), SIP 23x5 live at 21:00.
        (date(2026, 12, 6), 19, 59, "CLOSED", False),
        (date(2026, 12, 6), 20, 0, "OVERNIGHT", True),
        (date(2026, 12, 6), 20, 30, "OVERNIGHT", True),
        (date(2026, 12, 6), 20, 59, "OVERNIGHT", True),
        (date(2026, 12, 6), 21, 0, "OVERNIGHT", False),
        (date(2026, 12, 6), 23, 59, "OVERNIGHT", False),
        # Monday 2026-12-07 full 23x5 cycle + daily 20:00-21:00 ET SIP maintenance pause.
        (date(2026, 12, 7), 0, 0, "OVERNIGHT", False),
        (date(2026, 12, 7), 3, 59, "OVERNIGHT", False),
        (date(2026, 12, 7), 4, 0, "PRE_MARKET", False),
        (date(2026, 12, 7), 9, 29, "PRE_MARKET", False),
        (date(2026, 12, 7), 9, 30, "RTH", False),
        (date(2026, 12, 7), 15, 59, "RTH", False),
        (date(2026, 12, 7), 16, 0, "AFTER_HOURS", False),
        (date(2026, 12, 7), 19, 59, "AFTER_HOURS", False),
        (date(2026, 12, 7), 20, 0, "OVERNIGHT", True),
        (date(2026, 12, 7), 20, 59, "OVERNIGHT", True),
        (date(2026, 12, 7), 21, 0, "OVERNIGHT", False),
        # Thursday 2026-12-10 night (before Friday session) has daily dark-SIP window.
        (date(2026, 12, 10), 20, 15, "OVERNIGHT", True),
        (date(2026, 12, 10), 21, 0, "OVERNIGHT", False),
        # Friday 2026-12-11 night & Saturday 2026-12-12: weekend CLOSED (not dark-BOATS).
        (date(2026, 12, 11), 19, 59, "AFTER_HOURS", False),
        (date(2026, 12, 11), 20, 0, "CLOSED", False),
        (date(2026, 12, 11), 20, 30, "CLOSED", False),
        (date(2026, 12, 11), 21, 0, "CLOSED", False),
        (date(2026, 12, 12), 20, 30, "CLOSED", False),
        # Sunday 2026-12-13 weekly reopen repeats 20:00-20:59 dark-BOATS -> 21:00 SIP.
        (date(2026, 12, 13), 19, 59, "CLOSED", False),
        (date(2026, 12, 13), 20, 0, "OVERNIGHT", True),
        (date(2026, 12, 13), 20, 59, "OVERNIGHT", True),
        (date(2026, 12, 13), 21, 0, "OVERNIGHT", False),
    )
    for d, hh, mm, expected_sess, expected_dark in cases:
        ts_ns = _et_ns(d, hh, mm)
        assert engine.classify_us_equity_session_et(ts_ns) == expected_sess, (d, hh, mm)
        assert engine.is_sip_dark_boats_overnight_window_et(ts_ns) is expected_dark, (d, hh, mm)

    # Exhaustive 1,440-minute check on launch Sunday (2026-12-06) and launch Monday (2026-12-07).
    for d in (date(2026, 12, 6), date(2026, 12, 7)):
        dark_minutes = [
            hm
            for hm in range(1440)
            if engine.is_sip_dark_boats_overnight_window_et(_et_ns(d, hm // 60, hm % 60))
        ]
        assert dark_minutes == list(range(1200, 1260)), d


def test_post_cutover_holiday_and_early_close_christmas_eve_2026() -> None:
    """Post-cutover 13:00 early close (2026-12-24) & holiday (2026-12-25) stay fail-closed."""
    # Verify uninterrupted upstream calendar agreement across the entire cutover month.
    day = date(2026, 11, 29)
    while day <= date(2026, 12, 31):
        consistency = engine.session_calendar_consistency(day)
        assert consistency["consistent"] is True, (day, consistency)
        assert consistency["reason"] == "ok", (day, consistency)
        assert consistency["source"] == "upstream", (day, consistency)
        day += timedelta(days=1)

    eve = date(2026, 12, 24)
    bounds = engine.us_equity_session_bounds_et(eve)
    assert bounds is not None and bounds.source == "upstream"
    assert [
        mark.strftime("%H:%M")
        for mark in (bounds.pre_open, bounds.regular_open, bounds.regular_close, bounds.post_close)
    ] == ["04:00", "09:30", "13:00", "17:00"]
    assert engine.us_equity_session_bounds_et(date(2026, 12, 25)) is None

    holiday_checks = (
        (eve, 12, 59, "RTH", False),
        (eve, 13, 0, "AFTER_HOURS", False),
        (eve, 16, 59, "AFTER_HOURS", False),
        (eve, 17, 0, "CLOSED", False),
        (eve, 20, 0, "CLOSED", False),
        (eve, 20, 30, "CLOSED", False),
        (date(2026, 12, 25), 10, 0, "CLOSED", False),
        (date(2026, 12, 25), 20, 30, "CLOSED", False),
        # Sunday 2026-12-27 reopens into Monday 2026-12-28 with dark-SIP 20:00-20:59 ET.
        (date(2026, 12, 27), 19, 59, "CLOSED", False),
        (date(2026, 12, 27), 20, 0, "OVERNIGHT", True),
        (date(2026, 12, 27), 21, 0, "OVERNIGHT", False),
    )
    for d, hh, mm, expected_sess, expected_dark in holiday_checks:
        ts_ns = _et_ns(d, hh, mm)
        assert engine.classify_us_equity_session_et(ts_ns) == expected_sess, (d, hh, mm)
        assert engine.is_sip_dark_boats_overnight_window_et(ts_ns) is expected_dark, (d, hh, mm)


def test_sip_23x5_overnight_rule612_collared_stop_limit_and_protection_invariants() -> None:
    """Verify Rule-612 collared STOP_LIMIT, <=2% cap, and 4-tier ratchet in OVERNIGHT 23x5."""
    ovn = engine.get_session_protection_profile("OVERNIGHT")
    assert ovn == engine.get_session_protection_profile("OVERNIGHT_BOATS")
    assert ovn.order_mode == "STOP_LIMIT"
    assert ovn.outside_rth is True
    assert ovn.initial_max_loss_pct == Decimal("0.0100")
    assert ovn.initial_max_loss_pct <= rk.MAX_STOP_LOSS_PCT
    assert ovn.limit_collar_bps == Decimal("50")
    assert ovn.max_notional_scale == Decimal("0.35")

    for closed_alias in ("CLOSED", "DAILY_PAUSE_CLOSED", "WEEKEND_CLOSED"):
        closed_prof = engine.get_session_protection_profile(closed_alias)
        assert closed_prof.order_mode == "STOP_LIMIT"
        assert closed_prof.outside_rth is True
        assert closed_prof.max_notional_scale == Decimal("0.00")

    # Penny-grid (>= $1.00) and sub-dollar (< $1.00) Rule-612 collared STOP_LIMIT checks.
    for ref_px in (Decimal("100.00"), Decimal("24.37"), Decimal("0.8500")):
        tick = rk.tick_size_for(ref_px)
        for side in ("LONG", "SHORT"):
            entry_lim = engine.compute_collared_entry_limit_price(
                ref_px, side, ovn.limit_collar_pct
            )
            stop_px = rk.compute_capped_stop_price(
                entry_lim, side, max_loss_pct=ovn.initial_max_loss_pct
            )
            exit_lim = engine.compute_collared_limit_price(stop_px, side, ovn.limit_collar_pct)

            assert (entry_lim / tick) == int(entry_lim / tick)
            assert (stop_px / tick) == int(stop_px / tick)
            assert (exit_lim / tick) == int(exit_lim / tick)
            loss_frac = abs(entry_lim - stop_px) / entry_lim
            assert loss_frac <= ovn.initial_max_loss_pct <= rk.MAX_STOP_LOSS_PCT

            if side == "LONG":
                assert entry_lim >= ref_px
                assert exit_lim < stop_px < entry_lim
            else:
                assert entry_lim <= ref_px
                assert exit_lim > stop_px > entry_lim

    # Monotonic 4-tier progressive trailing stop ratchet in OVERNIGHT (1R = $1.00 on $100).
    entry = Decimal("100.00")
    cur_stop = rk.compute_capped_stop_price(entry, "LONG", max_loss_pct=ovn.initial_max_loss_pct)
    init_stop = cur_stop
    seen_tiers: list[int] = []
    for favorable in (Decimal("100.35"), Decimal("101.05"), Decimal("102.05"), Decimal("103.05")):
        nxt_stop, tier, _ = engine.compute_progressive_trailing_stop(
            entry_price=entry,
            side="LONG",
            favorable_extreme=favorable,
            current_stop=cur_stop,
            profile=ovn,
            initial_stop=init_stop,
        )
        assert nxt_stop >= cur_stop
        cur_stop = nxt_stop
        seen_tiers.append(tier)
    assert seen_tiers == [1, 2, 3, 4]
    assert cur_stop > entry

    # Venue order-handle specs stay collared STOP_LIMIT, paper-only, with >=10% exit reserve.
    for venue_id in ("ALPACA_PAPER_1000", "IBKR_PAPER_4002"):
        spec = engine.build_venue_order_handle_spec(venue_id, session="OVERNIGHT")
        assert spec["session"] == "OVERNIGHT"
        assert spec["session_order_mode"] == "STOP_LIMIT"
        assert spec["limit_collar_bps"] == 50.0
        assert spec["outside_rth"] is True
        assert spec["paper_only"] is True
        assert spec["live_execution_enabled"] is False
        assert spec["min_exit_reserve_fraction"] >= float(rk.MIN_EXIT_RATE_RESERVE_FRACTION)


def test_sip_23x5_alpaca_feed_enums_and_overnight_short_fail_closed(tmp_path: Path) -> None:
    """Verify alpaca-py DataFeed enums and fail-closed OVERNIGHT short/untradable blocks."""
    feed_names = {member.name for member in DataFeed}
    assert {"SIP", "BOATS", "OVERNIGHT"} <= feed_names
    assert DataFeed.SIP.value == "sip"
    assert DataFeed.BOATS.value == "boats"
    assert DataFeed.OVERNIGHT.value == "overnight"

    # Even for a verified ETB stock, OVERNIGHT crash/climax routes to inverse ETF LONG, never SHORT.
    etb_meta = {
        "shortable": True,
        "easy_to_borrow": True,
        "borrow_source": "alpaca_paper_asset",
        "peak_confirmed": True,
    }
    routed_rth = paper_farm.select_short_or_inverse_fallback(
        "NVDA",
        market_regime=-1,
        session="RTH",
        borrow_meta=etb_meta,
    )
    assert routed_rth == ("NVDA", "SHORT", "DIRECT_SHORT_ETB")

    routed_ovn = paper_farm.select_short_or_inverse_fallback(
        "NVDA",
        market_regime=-1,
        session="OVERNIGHT",
        borrow_meta=etb_meta,
    )
    assert routed_ovn is not None
    assert routed_ovn[1] == "LONG"
    assert routed_ovn[2].startswith("INVERSE_HEDGE_")
    assert (
        paper_farm.select_short_or_inverse_fallback(
            "NVDA",
            market_regime=-1,
            session="CLOSED",
            borrow_meta=etb_meta,
        )
        is None
    )

    presets = paper_farm.build_symbol_24x5_session_presets(
        symbol="SOXL",
        side="LONG",
        ref_price=Decimal("40.00"),
        natr_pct=Decimal("0.025"),
    )
    assert presets["OVERNIGHT"]["order_mode"] == "STOP_LIMIT"
    assert presets["OVERNIGHT"]["extended_hours"] is True
    assert presets["OVERNIGHT"]["outside_rth"] is True
    assert presets["OVERNIGHT"]["collar_bps"] == 50.0
    assert presets["OVERNIGHT"]["stop_limit_price"] is not None
    assert presets["RTH"]["order_mode"] == "STOP_MARKET"
    assert presets["RTH"]["outside_rth"] is False

    # AlpacaPaperLane fail-closed checks for OVERNIGHT SHORT and non-overnight_tradable symbols.
    client = _FakePaperTradingClient()
    lock = paper_farm.CrossLaneSymbolLock()
    lane = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        manifest_dir=tmp_path,
        trading_client=client,
        symbol_lock=lock,
        venue_profile="ALPACA_PAPER_1000",
    )
    assert (
        lane.submit_guarded_entry(
            symbol="NVDA",
            side="SHORT",
            ref_price=Decimal("140.00"),
            overnight_tradable=True,
            session="OVERNIGHT",
        )
        is None
    )
    assert (
        lane.submit_guarded_entry(
            symbol="NVDA",
            side="LONG",
            ref_price=Decimal("140.00"),
            overnight_tradable=False,
            session="OVERNIGHT",
        )
        is None
    )
    assert len(client.submitted) == 0

    accepted = lane.submit_guarded_entry(
        symbol="SOXS",
        side="LONG",
        ref_price=Decimal("25.00"),
        overnight_tradable=True,
        session="OVERNIGHT",
        annual_borrow_rate=Decimal("0.0095"),
        prior_close=Decimal("24.80"),
        origin="INVERSE_HEDGE_SOXS",
    )
    assert accepted is not None
    assert accepted["session"] == "OVERNIGHT"
    assert accepted["protective_stop_mode"] == "COLLARED_STOP_LIMIT_SUPERVISED"
    assert accepted["stop_limit_price"] is not None
    assert len(client.submitted) == 1
    assert getattr(client.submitted[0], "extended_hours", False) is True
