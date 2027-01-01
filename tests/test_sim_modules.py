"""Unit and Hypothesis property tests for the 4 native US-equities Nautilus SimulationModules."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal
from functools import partial
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from nautilus_trader import model as nm

from tier0_sota import discovery as disc
from tier0_sota import engine as eng
from tier0_sota.live.paper_farm import compute_short_borrow_accrual
from tier0_sota.sim_modules import (
    CorporateActionEvent,
    LuldHaltReopenConfig,
    LuldHaltReopenModule,
    PitCorporateActionsConfig,
    PitCorporateActionsModule,
    RegShoRule201SsrConfig,
    RegShoRule201SsrModule,
    ShortBorrowCtbRecallConfig,
    ShortBorrowCtbRecallModule,
    UsEquitiesMicrostructureFillModel,
    adjust_bars_df_pit,
    build_us_equities_sim_modules,
)

_NY_TZ = ZoneInfo("America/New_York")
_MIN_NS = 60_000_000_000


def _et_ns(y: int, m: int, d: int, hh: int, mm: int) -> int:
    return int(datetime(y, m, d, hh, mm, tzinfo=_NY_TZ).astimezone(UTC).timestamp() * 1e9)


def _make_bars_df(
    symbol: str,
    timestamps_ns: list[int],
    ohlc: list[tuple[float, float, float, float]],
    vol: float = 100_000.0,
) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": [symbol] * len(timestamps_ns),
            "t_ns": timestamps_ns,
            "o": [x[0] for x in ohlc],
            "h": [x[1] for x in ohlc],
            "l": [x[2] for x in ohlc],
            "c": [x[3] for x in ohlc],
            "v": [vol] * len(timestamps_ns),
        }
    )


# ---------------------------------------------------------------------------
# 1. Reg SHO Rule 201 SSR Module Tests
# ---------------------------------------------------------------------------


def test_reg_sho_rule201_ssr_triggers_spans_next_session_and_enforces_uptick() -> None:
    """SSR triggers on -10% drop vs prior close, persists through next trading session."""
    # Friday 2026-10-09 (drop >= 10% below $100 prior close) -> active Friday + Monday 2026-10-12,
    # expires Tuesday 2026-10-13!
    fri_0935 = _et_ns(2026, 10, 9, 9, 35)
    fri_0936 = _et_ns(2026, 10, 9, 9, 36)
    mon_1000 = _et_ns(2026, 10, 12, 10, 0)
    tue_1000 = _et_ns(2026, 10, 13, 10, 0)

    df = _make_bars_df(
        "NVDA",
        [fri_0935, fri_0936, mon_1000, tue_1000],
        [
            (95.0, 95.5, 92.0, 93.0),  # -8% low -> no trigger
            (93.0, 93.2, 89.5, 90.0),  # -10.5% low <= 90.0 -> SSR TRIGGERS!
            (90.0, 90.5, 89.5, 90.2),  # Monday -> SSR STILL ACTIVE!
            (90.2, 91.0, 90.0, 90.8),  # Tuesday -> SSR EXPIRED!
        ],
    )
    usd = nm.Currency.from_str("USD")
    _, _, bars, _ = disc.df_to_equity_and_bars(df, "NVDA", usd)

    mod = RegShoRule201SsrModule(
        RegShoRule201SsrConfig(
            prior_close_by_symbol={"NVDA": Decimal("100.00")},
            enforce_mode="REJECT_AT_OR_BELOW_NBB",
        )
    )
    mod.pre_process(bars[0])
    assert mod.is_ssr_active("NVDA", bars[0].ts_event) is False

    mod.pre_process(bars[1])
    assert mod.is_ssr_active("NVDA", bars[1].ts_event) is True
    assert len(mod.triggered_events) == 1
    assert mod.triggered_events[0]["trigger_date"] == "2026-10-09"
    assert mod.triggered_events[0]["active_until_date"] == "2026-10-12"

    # Active through Monday 2026-10-12
    mod.pre_process(bars[2])
    assert mod.is_ssr_active("NVDA", bars[2].ts_event) is True
    # Aggressive short at/below NBB rejected; passive short strictly above NBB allowed;
    # closing a LONG position is always exempt from Reg SHO!
    ev_mkt = mod.evaluate_short_order(
        symbol="NVDA",
        ts_ns=bars[2].ts_event,
        best_bid=Decimal("90.20"),
        order_price=None,
        tick_size=Decimal("0.01"),
        is_market=True,
    )
    assert ev_mkt.allowed is False
    ev_agg_lim = mod.evaluate_short_order(
        symbol="NVDA",
        ts_ns=bars[2].ts_event,
        best_bid=Decimal("90.20"),
        order_price=Decimal("90.20"),
        tick_size=Decimal("0.01"),
        is_market=False,
    )
    assert ev_agg_lim.allowed is False
    ev_pass_lim = mod.evaluate_short_order(
        symbol="NVDA",
        ts_ns=bars[2].ts_event,
        best_bid=Decimal("90.20"),
        order_price=Decimal("90.21"),
        tick_size=Decimal("0.01"),
        is_market=False,
    )
    assert ev_pass_lim.allowed is True
    ev_long_close = mod.evaluate_short_order(
        symbol="NVDA",
        ts_ns=bars[2].ts_event,
        best_bid=Decimal("90.20"),
        order_price=None,
        tick_size=Decimal("0.01"),
        is_market=True,
        is_long_close=True,
    )
    assert ev_long_close.allowed is True

    # Expired Tuesday 2026-10-13
    mod.pre_process(bars[3])
    assert mod.is_ssr_active("NVDA", bars[3].ts_event) is False


def test_reg_sho_ssr_engine_integration_reject_and_reprice() -> None:
    """Inside real Nautilus BacktestEngine, SSR rejects aggressive shorts or reprices +1 tick."""
    t0 = _et_ns(2026, 10, 14, 9, 35)
    ts = [t0 + i * _MIN_NS for i in range(8)]
    # Prior close $100 -> Bar 0 low $89.00 triggers SSR immediately.
    ohlc = [
        (91.0, 91.5, 89.0, 90.0),
        (90.0, 90.2, 89.8, 90.0),
        (90.0, 90.2, 89.8, 90.0),
        (90.0, 90.2, 89.8, 90.0),
        (90.0, 90.2, 89.8, 90.0),
        (90.0, 90.2, 89.8, 90.0),
        (90.0, 90.2, 89.8, 90.0),
        (90.0, 90.2, 89.8, 90.0),
    ]
    df = _make_bars_df("AMD", ts, ohlc)
    sigs = {ts[2] + _MIN_NS: -1}

    # Mode A: REJECT_AT_OR_BELOW_NBB -> aggressive market short gets blocked (0 fills)
    ssr_reject = RegShoRule201SsrModule(
        RegShoRule201SsrConfig(
            prior_close_by_symbol={"AMD": Decimal("100.00")},
            enforce_mode="REJECT_AT_OR_BELOW_NBB",
        )
    )
    res_rej = eng.run_nautilus_signal_backtest(
        df,
        sigs,
        rth_entry_mode="MARKET",
        auto_reverse=False,
        auto_reentry=False,
        fixed_qty=10,
        modules=[ssr_reject],
    )
    assert ssr_reject.rejected_short_orders >= 1
    assert res_rej.fills_total == 0

    # Mode B: REPRICE_UPTICK -> aggressive market short fills strictly above NBB (+1 tick)
    ssr_reprice = RegShoRule201SsrModule(
        RegShoRule201SsrConfig(
            prior_close_by_symbol={"AMD": Decimal("100.00")},
            enforce_mode="REPRICE_UPTICK",
        )
    )
    res_rep = eng.run_nautilus_signal_backtest(
        df,
        sigs,
        rth_entry_mode="MARKET",
        auto_reverse=False,
        auto_reentry=False,
        fixed_qty=10,
        modules=[ssr_reprice],
    )
    assert ssr_reprice.repriced_short_orders >= 1
    assert res_rep.fills_total >= 1

    # Mode C: COLLARED_LIMIT_OTO with reprice_aggressive_limits=True reprices to NBB + 1 tick
    ssr_reprice_lim = RegShoRule201SsrModule(
        RegShoRule201SsrConfig(
            prior_close_by_symbol={"AMD": Decimal("100.00")},
            enforce_mode="REPRICE_UPTICK",
            reprice_aggressive_limits=True,
        )
    )
    res_rep_lim = eng.run_nautilus_signal_backtest(
        df,
        sigs,
        rth_entry_mode="COLLARED_LIMIT_OTO",
        auto_reverse=False,
        auto_reentry=False,
        fixed_qty=10,
        modules=[ssr_reprice_lim],
    )
    assert ssr_reprice_lim.rejected_short_orders == 0
    assert ssr_reprice_lim.repriced_short_orders >= 1
    assert res_rep_lim.fills_total >= 1


@given(
    prior_close=st.decimals(min_value=Decimal("5.00"), max_value=Decimal("1000.00"), places=2),
    drop_extra=st.decimals(min_value=Decimal("0.001"), max_value=Decimal("0.30"), places=3),
    tick=st.sampled_from([Decimal("0.01"), Decimal("0.0001")]),
)
@settings(max_examples=40, deadline=None)
def test_hypothesis_ssr_never_allows_short_at_or_below_nbb(
    prior_close: Decimal, drop_extra: Decimal, tick: Decimal
) -> None:
    mod = RegShoRule201SsrModule(
        RegShoRule201SsrConfig(
            prior_close_by_symbol={"TEST": prior_close},
            trigger_drop_pct=Decimal("0.10"),
            enforce_mode="REPRICE_UPTICK",
        )
    )
    low_px = max(tick, (prior_close * (Decimal("0.90") - drop_extra)).quantize(Decimal("0.01")))
    t0 = _et_ns(2026, 10, 14, 10, 0)
    df = _make_bars_df("TEST", [t0], [(float(low_px), float(low_px), float(low_px), float(low_px))])
    _, _, bars, _ = disc.df_to_equity_and_bars(df, "TEST", nm.Currency.from_str("USD"))
    mod.pre_process(bars[0])
    assert mod.is_ssr_active("TEST", bars[0].ts_event) is True

    # Market short repriced strictly > NBB
    ev_mkt = mod.evaluate_short_order(
        symbol="TEST",
        ts_ns=bars[0].ts_event,
        best_bid=low_px,
        order_price=None,
        tick_size=tick,
        is_market=True,
    )
    assert ev_mkt.allowed is True and ev_mkt.repriced_price is not None
    assert ev_mkt.repriced_price > low_px

    # Aggressive limit short <= NBB rejected
    ev_lim = mod.evaluate_short_order(
        symbol="TEST",
        ts_ns=bars[0].ts_event,
        best_bid=low_px,
        order_price=low_px,
        tick_size=tick,
        is_market=False,
    )
    assert ev_lim.allowed is False


# ---------------------------------------------------------------------------
# 2. LULD 5-Min Halt Freeze & Reopening Cross Tests
# ---------------------------------------------------------------------------


def test_luld_halt_freezes_stops_and_executes_at_reopen_cross_with_collar() -> None:
    """Explicit 5-min LULD halt freezes triggered stop fills until reopen cross with collar."""
    t0 = _et_ns(2026, 10, 14, 10, 0)
    # Enter LONG at bar 1 ($100). Halt spans bar 3..7 (5 mins) while price gaps to $94 -> $92.
    # Reopen cross at bar 8 ($92) applies 50 bps adverse collar slippage!
    prices = [100.0, 100.0, 100.1, 96.0, 95.0, 94.0, 93.0, 92.5, 92.0, 92.0]
    ts = [t0 + i * _MIN_NS for i in range(len(prices))]
    ohlc = [(p, p + 0.1, p - 0.1, p) for p in prices]
    df = _make_bars_df("SMCI", ts, ohlc)

    halt_start = ts[3] + _MIN_NS
    halt_end = ts[8] + _MIN_NS
    luld = LuldHaltReopenModule(
        LuldHaltReopenConfig(
            explicit_halt_windows={"SMCI": ((halt_start, halt_end),)},
            auto_detect_band_breach=False,
            reopen_collar_slippage_bps=Decimal("50.0"),
        )
    )
    # Compare against unhalted baseline: halted run must freeze during halt and suffer deeper
    # reopen-cross gap + 50 bps collar loss!
    base_res = eng.run_nautilus_signal_backtest(
        df,
        {ts[1] + _MIN_NS: 1},
        rth_entry_mode="MARKET",
        enable_24x5_trailing=False,
        auto_reverse=False,
        auto_reentry=False,
        fixed_qty=100,
    )
    halt_res = eng.run_nautilus_signal_backtest(
        df,
        {ts[1] + _MIN_NS: 1},
        rth_entry_mode="MARKET",
        enable_24x5_trailing=False,
        auto_reverse=False,
        auto_reentry=False,
        fixed_qty=100,
        modules=[luld],
    )
    assert luld.frozen_order_attempts >= 1
    assert luld.reopen_cross_fills >= 1
    assert halt_res.total_return_pct < base_res.total_return_pct


def test_luld_auto_detects_5pct_rth_band_breach_causally() -> None:
    """Rolling 5-bar reference band breach triggers a 5-min LULD halt without lookahead."""
    t0 = _et_ns(2026, 10, 14, 10, 0)
    # 5 calm bars around $100, then bar 5 crashes to $94 (-6% > 5% Tier 1 band)
    prices = [100.0, 100.0, 100.0, 100.0, 100.0, 94.0, 93.5, 93.0, 93.0, 93.0, 93.0]
    ts = [t0 + i * _MIN_NS for i in range(len(prices))]
    df = _make_bars_df("NVDA", ts, [(p, p + 0.05, p - 0.05, p) for p in prices])
    _, _, bars, _ = disc.df_to_equity_and_bars(df, "NVDA", nm.Currency.from_str("USD"))

    luld = LuldHaltReopenModule(
        LuldHaltReopenConfig(
            auto_detect_band_breach=True,
            tier1_band_pct=Decimal("0.05"),
            halt_duration_ns=5 * _MIN_NS,
            reference_window_bars=5,
        )
    )
    for b in bars[:5]:
        luld.pre_process(b)
        assert luld.is_halted("NVDA", b.ts_event) is False
    # Bar 5 breaches -5% band -> halts for 5 minutes (bars 5..9), reopens on bar 10!
    luld.pre_process(bars[5])
    assert len(luld.halt_events) == 1
    assert luld.halt_events[0]["direction"] == "LIMIT_DOWN"
    assert luld.is_halted("NVDA", bars[5].ts_event) is True
    for b in bars[6:10]:
        luld.pre_process(b)
        assert luld.is_halted("NVDA", b.ts_event) is True
    luld.pre_process(bars[10])
    assert luld.is_halted("NVDA", bars[10].ts_event) is False
    assert luld.is_reopen_cross("NVDA", bars[10].ts_event) is True


@given(
    ref_px=st.decimals(min_value=Decimal("2.00"), max_value=Decimal("500.00"), places=2),
    collar_bps=st.decimals(min_value=Decimal("0.0"), max_value=Decimal("200.0"), places=1),
)
@settings(max_examples=40, deadline=None)
def test_hypothesis_luld_reopen_collar_is_always_adverse(
    ref_px: Decimal, collar_bps: Decimal
) -> None:
    luld = LuldHaltReopenModule(LuldHaltReopenConfig(reopen_collar_slippage_bps=collar_bps))
    sell_px = luld.compute_reopen_cross_price(
        reference_price=ref_px, order_side=nm.OrderSide.SELL, tick_size=Decimal("0.01")
    )
    buy_px = luld.compute_reopen_cross_price(
        reference_price=ref_px, order_side=nm.OrderSide.BUY, tick_size=Decimal("0.01")
    )
    assert Decimal("0.01") <= sell_px <= ref_px
    assert buy_px >= ref_px


# ---------------------------------------------------------------------------
# 3. Short Borrow CTB Accrual, Locate Cap & HTB Recall Module Tests
# ---------------------------------------------------------------------------


def test_short_borrow_ctb_matches_paper_farm_and_debits_nautilus_account() -> None:
    """CTB accrual matches paper_farm.py (incl. Friday 3-day accrual) & debits equity."""
    mod = ShortBorrowCtbRecallModule(
        ShortBorrowCtbRecallConfig(
            annual_ctb_rate_by_symbol={"SMCI": Decimal("0.36")},
            round_lot_size=100,
        )
    )
    # Thursday (1 day) vs Friday (3 weekend settlement days)
    fee_thu, days_thu = mod.compute_daily_ctb_usd(
        symbol="SMCI",
        short_qty=Decimal("150"),
        mark_price=Decimal("50.00"),
        session_day=date(2026, 10, 8),
    )
    fee_fri, days_fri = mod.compute_daily_ctb_usd(
        symbol="SMCI",
        short_qty=Decimal("150"),
        mark_price=Decimal("50.00"),
        session_day=date(2026, 10, 9),
    )
    pf_thu, _, pf_days_thu = compute_short_borrow_accrual(
        qty=150,
        prior_close=Decimal("50.00"),
        annual_borrow_rate=Decimal("0.36"),
        trade_date=date(2026, 10, 8),
    )
    pf_fri, _, pf_days_fri = compute_short_borrow_accrual(
        qty=150,
        prior_close=Decimal("50.00"),
        annual_borrow_rate=Decimal("0.36"),
        trade_date=date(2026, 10, 9),
    )
    assert days_thu == pf_days_thu == 1
    assert days_fri == pf_days_fri == 3
    assert fee_thu == pf_thu.quantize(Decimal("0.01"))
    assert fee_fri == pf_fri.quantize(Decimal("0.01"))

    # Inside live Nautilus BacktestEngine: high-CTB short position debits simulated equity!
    t0 = _et_ns(2026, 10, 9, 10, 0)  # Friday -> 3-day weekend accrual
    ts = [t0 + i * _MIN_NS for i in range(6)]
    df = _make_bars_df("SMCI", ts, [(100.0, 100.1, 99.9, 100.0)] * 6)
    sigs = {ts[0] + _MIN_NS: -1, ts[4] + _MIN_NS: 0}

    no_ctb = eng.run_nautilus_signal_backtest(
        df, sigs, rth_entry_mode="MARKET", auto_reverse=False, auto_reentry=False, fixed_qty=500
    )
    ctb_mod = ShortBorrowCtbRecallModule(
        ShortBorrowCtbRecallConfig(
            annual_ctb_rate_by_symbol={"SMCI": Decimal("1.80")},  # 180%/yr HTB
            recall_timestamps_ns_by_symbol={"SMCI": (ts[2] + _MIN_NS,)},
            recall_buyin_penalty_bps=Decimal("100.0"),
        )
    )
    with_ctb = eng.run_nautilus_signal_backtest(
        df,
        sigs,
        rth_entry_mode="MARKET",
        auto_reverse=False,
        auto_reentry=False,
        fixed_qty=500,
        modules=[ctb_mod],
    )
    assert ctb_mod.total_ctb_fee_usd > Decimal("0")
    assert ctb_mod.total_recall_penalty_usd > Decimal("0")
    assert len(ctb_mod.ctb_accruals) == 1
    assert len(ctb_mod.recall_events) == 1
    assert ctb_mod.is_recalled("SMCI") is True
    assert all(ok for ok, _err in ctb_mod.adjustment_outcomes)
    assert with_ctb.total_return_pct < no_ctb.total_return_pct


@pytest.mark.parametrize(
    ("signals", "paid_days"),
    [
        ({(25, 15, 1): -1}, [("2026-09-25", 3), ("2026-09-28", 1)]),
        ({(27, 20, 6): -1}, [("2026-09-27", 1), ("2026-09-28", 1)]),
        (
            {(25, 15, 1): -1, (25, 15, 3): 0, (27, 20, 6): -1},
            [("2026-09-25", 3), ("2026-09-27", 1), ("2026-09-28", 1)],
        ),
        (
            {(25, 15, 1): -1, (27, 20, 6): 0, (27, 20, 8): -1},
            [("2026-09-25", 3), ("2026-09-27", 1), ("2026-09-28", 1)],
        ),
    ],
)
def test_friday_pays_the_borrowing_fee_for_the_weekend(
    signals: dict[tuple[int, int, int], int], paid_days: list[tuple[str, int]]
) -> None:
    """100 shares are sold short at 50 and held until Monday. At 36% a year, a day costs 5 dollars.

    The 25th is a Friday. A position opened on Sunday night pays for Sunday, also if an earlier one
    paid on Friday and was closed then or on Sunday night.
    """
    starts = ((25, 15, 0), (27, 20, 5), (28, 10, 0))
    ts = [_et_ns(2026, 9, *start) + i * _MIN_NS for start in starts for i in range(4)]
    borrow = ShortBorrowCtbRecallModule(
        ShortBorrowCtbRecallConfig(annual_ctb_rate_by_symbol={"SMCI": Decimal("0.36")})
    )
    result = eng.run_nautilus_signal_backtest(
        _make_bars_df("SMCI", ts, [(50.0, 50.0, 50.0, 50.0)] * 12),
        {_et_ns(2026, 9, *time): signal for time, signal in signals.items()},
        fixed_qty=100,
        auto_reverse=False,
        modules=[borrow],
    )
    assert result.fills_total == len(signals)  # still open on Monday
    assert [(a["session_date"], a["accrual_days"]) for a in borrow.ctb_accruals] == paid_days
    assert borrow.total_ctb_fee_usd == 5 * sum(days for _, days in paid_days)


def test_friday_pays_for_its_own_shares_and_its_own_weekend() -> None:
    """150 shares pay as 200 on Friday the 18th. 50 more cost nothing extra on Saturday and Sunday.

    The next 50, added on Sunday night, pay for Sunday. The run has no prices on Friday the 25th, so
    the Sunday after it is not paid yet. Another stock, sold short at the same moment, does not
    matter.
    """
    borrow = ShortBorrowCtbRecallModule(
        ShortBorrowCtbRecallConfig(annual_ctb_rate_by_symbol={"SMCI": Decimal("0.36")})
    )
    steps = ((18, 12, 150), (19, 12, 200), (20, 12, 200), (20, 20, 250), (21, 12, 250))
    for day, hour, shares in (*steps, (27, 12, 250)):
        positions = [
            SimpleNamespace(
                instrument_id=nm.InstrumentId.from_str(name),
                is_open=True,
                is_short=True,
                quantity=nm.Quantity.from_int(quantity),
                avg_px_open=50.0,
                ts_opened=1,
            )
            for name, quantity in (("SMCI.XNAS", shares), ("AMD.XNAS", 100))
        ]
        context: Any = SimpleNamespace(positions=positions, base_currency=None)
        borrow.process(_et_ns(2026, 9, day, hour, 0), context)
    rows = [a for a in borrow.ctb_accruals if a["symbol"] == "SMCI"]
    assert [
        (a["session_date"], a["short_qty"], a["round_lot_qty"], a["fee_usd"]) for a in rows
    ] == [
        ("2026-09-18", 150, 200, 30),
        ("2026-09-20", 50, 100, 5),
        ("2026-09-21", 250, 300, 15),
        ("2026-09-27", 250, 300, 15),
    ]


def test_short_borrow_locate_cap_blocks_oversized_short_in_engine() -> None:
    """Per-symbol locate cap rejects short entries exceeding available locate inventory."""
    t0 = _et_ns(2026, 10, 14, 10, 0)
    ts = [t0 + i * _MIN_NS for i in range(6)]
    df = _make_bars_df("MSTR", ts, [(200.0, 200.2, 199.8, 200.0)] * 6)
    sigs = {ts[1] + _MIN_NS: -1}

    borrow_cap = ShortBorrowCtbRecallModule(
        ShortBorrowCtbRecallConfig(locate_cap_shares_by_symbol={"MSTR": 50})
    )
    res_blocked = eng.run_nautilus_signal_backtest(
        df,
        sigs,
        rth_entry_mode="MARKET",
        auto_reverse=False,
        auto_reentry=False,
        fixed_qty=100,  # exceeds 50-share locate cap
        modules=[borrow_cap],
    )
    assert borrow_cap.locate_rejections >= 1
    assert res_blocked.fills_total == 0


@given(
    qty=st.integers(min_value=1, max_value=10_000),
    px=st.decimals(min_value=Decimal("1.00"), max_value=Decimal("500.00"), places=2),
    rate=st.decimals(min_value=Decimal("0.005"), max_value=Decimal("2.00"), places=3),
)
@settings(max_examples=40, deadline=None)
def test_hypothesis_ctb_accrual_nonnegative_and_weekend_triple(
    qty: int, px: Decimal, rate: Decimal
) -> None:
    mod = ShortBorrowCtbRecallModule(
        ShortBorrowCtbRecallConfig(annual_ctb_rate_by_symbol={"HTB": rate})
    )
    thu_fee, d1 = mod.compute_daily_ctb_usd(
        symbol="HTB", short_qty=Decimal(qty), mark_price=px, session_day=date(2026, 10, 8)
    )
    fri_fee, d3 = mod.compute_daily_ctb_usd(
        symbol="HTB", short_qty=Decimal(qty), mark_price=px, session_day=date(2026, 10, 9)
    )
    assert d1 == 1 and d3 == 3
    assert thu_fee >= Decimal("0")
    assert fri_fee >= thu_fee


# ---------------------------------------------------------------------------
# 4. PIT Corporate Actions Module Tests (Splits, Reverse-Splits, Dividends)
# ---------------------------------------------------------------------------


def test_pit_split_adjustment_prevents_phantom_stopout_and_false_ssr() -> None:
    """10-for-1 split adjustment eliminates phantom stop-outs; unadjusted raw bars trigger one."""
    d1 = _et_ns(2026, 10, 13, 15, 50)
    d2 = _et_ns(2026, 10, 14, 9, 35)
    ts = [d1, d1 + _MIN_NS, d1 + 2 * _MIN_NS, d2, d2 + _MIN_NS, d2 + 2 * _MIN_NS]
    # Unadjusted raw bars: $1000 pre-split -> $100 post-split on 2026-10-14 ex-date (10:1 split!)
    raw_df = _make_bars_df(
        "NVDA",
        ts,
        [
            (1000.0, 1002.0, 999.0, 1000.0),
            (1000.0, 1003.0, 999.0, 1001.0),
            (1001.0, 1004.0, 1000.0, 1002.0),
            (100.2, 100.5, 100.0, 100.3),  # Ex-date 10:1 split!
            (100.3, 100.6, 100.1, 100.4),
            (100.4, 100.8, 100.2, 100.5),
        ],
        vol=10_000.0,
    )
    split_ev = CorporateActionEvent(
        symbol="NVDA",
        ex_date_iso="2026-10-14",
        action_type="SPLIT",
        split_ratio=Decimal("10"),
    )

    # Without PIT split adjustment, raw drop 1000 -> 100 triggers catastrophic phantom stop-out!
    raw_res = eng.run_nautilus_signal_backtest(
        raw_df,
        {ts[0] + _MIN_NS: 1},
        rth_entry_mode="MARKET",
        enable_24x5_trailing=False,
        auto_reverse=False,
        auto_reentry=False,
        fixed_qty=10,
    )
    assert raw_res.total_return_pct < -5.0  # phantom stop-out collapse!

    # With PIT split adjustment, series is smooth $100.0 -> $100.5 with ZERO phantom stop-out!
    adj_df = adjust_bars_df_pit(raw_df, [split_ev], as_of_date_iso="2026-10-15")
    adj_res = eng.run_nautilus_signal_backtest(
        adj_df,
        {ts[0] + _MIN_NS: 1},
        rth_entry_mode="MARKET",
        enable_24x5_trailing=False,
        auto_reverse=False,
        auto_reentry=False,
        fixed_qty=10,
    )
    assert adj_res.total_return_pct > 0.0

    # PIT enforcement: future split past as_of_date is NOT applied; post-wall fails closed.
    no_peek = adjust_bars_df_pit(raw_df, [split_ev], as_of_date_iso="2026-10-13")
    assert float(no_peek["c"][0]) == pytest.approx(1000.0)
    with pytest.raises(disc.PreWallViolationError):
        adjust_bars_df_pit(raw_df, [split_ev], as_of_date_iso="2026-10-16")

    # Coordinated PitCorporateActionsModule + RegShoRule201SsrModule: 10:1 split does NOT
    # trigger a false Reg SHO SSR event!
    mods = build_us_equities_sim_modules(
        ssr_config=RegShoRule201SsrConfig(prior_close_by_symbol={"NVDA": Decimal("1000.00")}),
        corp_actions_config=PitCorporateActionsConfig(actions=(split_ev,)),
        enable_luld=False,
        enable_borrow=False,
    )
    corp_mod = next(m for m in mods if isinstance(m, PitCorporateActionsModule))
    ssr_mod = next(m for m in mods if isinstance(m, RegShoRule201SsrModule))
    _, _, nt_bars, _ = disc.df_to_equity_and_bars(raw_df, "NVDA", nm.Currency.from_str("USD"))
    for b in nt_bars:
        for m in mods:
            m.pre_process(b)
    assert len(corp_mod.split_events) == 1
    assert corp_mod.cumulative_split_factor("NVDA") == Decimal("10")
    assert ssr_mod.is_ssr_active("NVDA", nt_bars[-1].ts_event) is False
    assert ssr_mod.triggered_events == []


def test_pit_cash_dividend_credits_long_and_debits_short_in_engine() -> None:
    """Cash dividend on ex-date credits open LONG and debits open SHORT natively in Nautilus."""
    d1 = _et_ns(2026, 10, 13, 15, 50)
    d2 = _et_ns(2026, 10, 14, 9, 35)
    ts = [d1, d1 + _MIN_NS, d2, d2 + _MIN_NS, d2 + 2 * _MIN_NS]
    df = _make_bars_df("AAPL", ts, [(100.0, 100.05, 99.95, 100.0)] * 5)
    div_ev = CorporateActionEvent(
        symbol="AAPL",
        ex_date_iso="2026-10-14",
        action_type="CASH_DIVIDEND",
        cash_dividend_per_share=Decimal("2.50"),
    )

    # Open LONG 100 shares across ex-date -> +$250 credit!
    div_long_mod = PitCorporateActionsModule(PitCorporateActionsConfig(actions=(div_ev,)))
    res_long_nodiv = eng.run_nautilus_signal_backtest(
        df,
        {ts[0] + _MIN_NS: 1, ts[3] + _MIN_NS: 0},
        rth_entry_mode="MARKET",
        enable_24x5_trailing=False,
        auto_reverse=False,
        auto_reentry=False,
        fixed_qty=100,
    )
    res_long_div = eng.run_nautilus_signal_backtest(
        df,
        {ts[0] + _MIN_NS: 1, ts[3] + _MIN_NS: 0},
        rth_entry_mode="MARKET",
        enable_24x5_trailing=False,
        auto_reverse=False,
        auto_reentry=False,
        fixed_qty=100,
        modules=[div_long_mod],
    )
    assert div_long_mod.total_dividend_adjustment_usd == Decimal("250.00")
    assert res_long_div.total_return_pct > res_long_nodiv.total_return_pct

    # Open SHORT 100 shares across ex-date -> -$250 debit!
    div_short_mod = PitCorporateActionsModule(PitCorporateActionsConfig(actions=(div_ev,)))
    res_short_nodiv = eng.run_nautilus_signal_backtest(
        df,
        {ts[0] + _MIN_NS: -1, ts[3] + _MIN_NS: 0},
        rth_entry_mode="MARKET",
        enable_24x5_trailing=False,
        auto_reverse=False,
        auto_reentry=False,
        fixed_qty=100,
    )
    res_short_div = eng.run_nautilus_signal_backtest(
        df,
        {ts[0] + _MIN_NS: -1, ts[3] + _MIN_NS: 0},
        rth_entry_mode="MARKET",
        enable_24x5_trailing=False,
        auto_reverse=False,
        auto_reentry=False,
        fixed_qty=100,
        modules=[div_short_mod],
    )
    assert div_short_mod.total_dividend_adjustment_usd == Decimal("-250.00")
    assert res_short_div.total_return_pct < res_short_nodiv.total_return_pct


@given(
    ratio=st.sampled_from(
        [Decimal("2"), Decimal("4"), Decimal("10"), Decimal("0.2"), Decimal("0.1")]
    ),
    px=st.floats(min_value=10.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    vol=st.floats(min_value=1_000.0, max_value=1_000_000.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=30, deadline=None)
def test_hypothesis_pit_split_preserves_dollar_volume(
    ratio: Decimal, px: float, vol: float
) -> None:
    t_pre = _et_ns(2026, 10, 13, 10, 0)
    t_post = _et_ns(2026, 10, 14, 10, 0)
    raw = _make_bars_df("SPLT", [t_pre, t_post], [(px, px, px, px), (px, px, px, px)], vol=vol)
    act = CorporateActionEvent(
        symbol="SPLT",
        ex_date_iso="2026-10-14",
        action_type="SPLIT" if ratio > 1 else "REVERSE_SPLIT",
        split_ratio=ratio,
    )
    adj = adjust_bars_df_pit(raw, [act], as_of_date_iso="2026-10-15")
    # Dollar volume (close * volume) is strictly conserved on pre-split bars!
    assert float(adj["c"][0]) * float(adj["v"][0]) == pytest.approx(px * vol, rel=1e-6)
    assert float(adj["c"][0]) == pytest.approx(px / float(ratio), rel=1e-6)
    assert float(adj["c"][1]) == pytest.approx(px, rel=1e-6)


def test_microstructure_fill_model_validation_and_determinism() -> None:
    with pytest.raises(ValueError, match="prob_fill_on_limit"):
        UsEquitiesMicrostructureFillModel(prob_fill_on_limit=1.5)
    with pytest.raises(ValueError, match="prob_slippage"):
        UsEquitiesMicrostructureFillModel(prob_slippage=-0.1)

    m1 = UsEquitiesMicrostructureFillModel(prob_fill_on_limit=0.5, prob_slippage=0.5, random_seed=7)
    m2 = UsEquitiesMicrostructureFillModel(prob_fill_on_limit=0.5, prob_slippage=0.5, random_seed=7)
    assert [m1.is_limit_filled() for _ in range(10)] == [m2.is_limit_filled() for _ in range(10)]
    assert [m1.is_slipped() for _ in range(10)] == [m2.is_slipped() for _ in range(10)]
    assert m1.stops_at_market_price is False


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize(
    ("opens", "worst", "loss_usd", "loss_at_market_usd"),
    [
        (100.0, 95.0, 200.94, 500.96),  # jumps past the stop inside the minute
        (100.0, 98.0, 200.94, 200.96),  # passes the stop by a cent
        (100.0, 98.01, 200.94, 199.96),  # only touches the stop
        (95.0, 95.0, 501.94, 500.96),  # opens beyond the stop
    ],
)
def test_a_stop_at_the_market_price_pays_for_a_jump_inside_a_minute(
    side: int, opens: float, worst: float, loss_usd: float, loss_at_market_usd: float
) -> None:
    """100 shares at 100, the stop at 98.01. A minute has 10 shares, so most trade a cent worse.

    With the option, all shares trade at the worst price. A short position is mirrored.
    """
    t0 = _et_ns(2026, 9, 30, 10, 0)
    bars = [(100.0, 100.0)] * 3 + [(opens, worst), (100.0, 100.0)]
    mirror = [(100 + side * (o - 100), 100 + side * (c - 100)) for o, c in bars]
    run = partial(
        eng.run_nautilus_signal_backtest,
        _make_bars_df(
            "NVDA",
            [t0 + i * _MIN_NS for i in range(5)],
            [(o, max(o, c), min(o, c), c) for o, c in mirror],
            vol=10.0,
        ),
        {t0 + _MIN_NS: side},
        starting_cash=100_000,
        cost_bps_per_side=0,
        rth_entry_mode="MARKET",
        fixed_qty=100,
        auto_reverse=False,
        auto_reentry=False,
        prob_slippage=0.0,
    )
    for result, loss in ((run(), loss_usd), (run(stops_at_market_price=True), loss_at_market_usd)):
        assert result.fills_total == 2  # the entry and the stop
        assert result.total_return_pct * 1_000 == pytest.approx(-loss, abs=0.001)


@pytest.mark.parametrize(
    ("side", "price", "worst", "later", "slip", "bps", "qty", "loss_usd"),
    [
        (1, 1.10, 1.05, 1.10, 0.0, 0, 1_000, 50),
        (1, 1.10, 1.05, 1.02, 0.0, 0, 1_000, 50),  # the same with four decimals
        (1, 1.10, 1.05, 1.10, 1.0, 0, 1_000, 70),  # bought at 1.11, sells at 1.04
        (1, 1.10, 1.05, 1.02, 1.0, 0, 1_000, 70),  # the same with four decimals
        (1, 1.10, 1.05, 1.10, 0.0, 50, 1_000, 70),  # both 0.5% worse, in whole cents
        (1, 1.10, 1.05, 1.02, 0.0, 50, 1_000, 70),  # the same with four decimals
        (-1, 1.04, 1.08, 1.04, 0.0, 0, 1_000, 40),
        (-1, 0.97, 0.9999, 0.97, 1.0, 0, 1_000, 30.1),  # sold at 0.9699, bought back at 1.00
        (1, 0.01, 0.0095, 0.01, 0.0, 0, 2_000_000, 1_000),  # sells every share
    ],
)
def test_a_stop_at_the_market_price_follows_one_rule_for_two_and_four_decimals(
    side: int,
    price: float,
    worst: float,
    later: float,
    slip: float,
    bps: int,
    qty: int,
    loss_usd: float,
) -> None:
    """The price reaches `worst` inside a minute and comes back. The stop trades at `worst`.

    A price below 1.03 anywhere in the run gives a stock four decimals. From one dollar on, a price
    has whole cents all the same (Rule 612), also after the random extra tick.
    """
    t0 = _et_ns(2026, 9, 30, 10, 0)
    flat = (price, price, price, price)
    dip = (price, max(price, worst), min(price, worst), price)
    result = eng.run_nautilus_signal_backtest(
        _make_bars_df(
            "PENY",
            [t0 + i * _MIN_NS for i in range(5)],
            [flat] * 3 + [dip, (later, later, later, later)],
            vol=1e8,
        ),
        {t0 + _MIN_NS: side},
        starting_cash=100_000,
        cost_bps_per_side=0,
        rth_entry_mode="MARKET",
        fixed_qty=qty,
        auto_reverse=False,
        auto_reentry=False,
        prob_slippage=slip,
        slippage_bps=bps,
        stops_at_market_price=True,
    )
    assert result.fills_total == 2
    assert result.total_return_pct * 1_000 == pytest.approx(-loss_usd, abs=0.001)


def test_a_stop_at_the_market_price_needs_a_bid_and_an_ask() -> None:
    """If one of them is missing, the model invents none, as `BestPriceFillModel`."""
    model = UsEquitiesMicrostructureFillModel(stops_at_market_price=True)
    px, cent = nm.Price.from_str("95.00"), nm.Price.from_str("0.01")
    stock = SimpleNamespace(
        id=nm.InstrumentId.from_str("NVDA.XNAS"), price_precision=2, price_increment=cent
    )
    for side in (nm.OrderSide.SELL, nm.OrderSide.BUY):
        stop = SimpleNamespace(
            order_type=nm.OrderType.STOP_MARKET, side=side, quantity=nm.Quantity.from_int(100)
        )
        assert model.get_orderbook_for_fill_simulation(stock, stop, px, px) is not None
        assert model.get_orderbook_for_fill_simulation(stock, stop, None, px) is None
        assert model.get_orderbook_for_fill_simulation(stock, stop, px, None) is None


def test_the_option_does_not_change_orders_outside_regular_hours() -> None:
    """Entry by a limit order, exit by a stop limit order: both keep NautilusTrader's rule.

    The minutes of the signal and of the stop have few shares, so both orders fill in parts.
    """
    t0 = _et_ns(2026, 9, 30, 17, 0)
    flat, fallen = (100.0, 100.0, 100.0, 100.0), (98.3, 98.3, 98.3, 98.3)
    rows = [flat, flat, flat, flat, (100.0, 100.0, 98.4, 98.4), fallen]
    shares = pl.Series("v", [200.0, 200.0, 1e6, 1e6, 10.0, 10.0])
    run = partial(
        eng.run_nautilus_signal_backtest,
        _make_bars_df("NVDA", [t0 + i * _MIN_NS for i in range(6)], rows).with_columns(shares),
        {t0 + _MIN_NS: 1},
        starting_cash=100_000,
        cost_bps_per_side=0,
        fixed_qty=100,
        auto_reverse=False,
        auto_reentry=False,
        prob_slippage=0.0,
    )
    before, now = run(), run(stops_at_market_price=True)
    assert before.fills_total == now.fills_total == 2
    assert before.total_return_pct == now.total_return_pct
