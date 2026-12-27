"""Wave 15 regression tests: SEC Reg SHO Rule 201 SSR T->T+1 parity & IBKR post-Dec-6 SMART."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pandas_market_calendars as mcal
import pytest
from alpaca.data.enums import DataFeed
from nautilus_trader import model as nm
from tests.test_ibkr_paper_native_submitter import _du_test_account, _StubIbkrTransport

from tier0_sota import engine as eng
from tier0_sota.conviction import BrokerMarginSnapshot
from tier0_sota.live import ibkr_submitter
from tier0_sota.live.execution import (
    Guard,
    PendingEntryRepeg,
    PendingReverseCandidate,
    _collect_manifest_ssr_active_symbols,
    _lookup_mover_ssr_active,
    _merge_ssr_until_value,
    execute_house_money_pyramid_tranche,
    reconcile_pending_entry_repeg,
    resolve_reverse_candidate_for_session,
)
from tier0_sota.live.ibkr_submitter import (
    IBKR_GATEWAY_TARGET_VERSION,
    build_nautilus_ibkr_order,
    inspect_nautilus_ibkr_capabilities,
    resolve_ibkr_session_order_contract,
)
from tier0_sota.live.paper_farm import (
    AlpacaPaperLane,
    CrossLaneSymbolLock,
    IbkrPaperAdapter,
    evaluate_pretrade_ssr_short_entry,
    is_row_ssr_active,
    select_short_or_inverse_fallback,
)
from tier0_sota.live.scanner import (
    DEFAULT_SSR_STATE_FILENAME,
    ExtremeMoverScanner,
    SsrStateCorruptError,
    _compute_ssr_active,
    evaluate_ssr_rule201_state,
    load_persisted_ssr_active_map,
    next_xnys_trading_day,
    save_persisted_ssr_active_map,
)
from tier0_sota.sim_modules import RegShoRule201SsrConfig, RegShoRule201SsrModule


def _mk_bar(
    ts_utc: datetime, open_px: float, high_px: float, low_px: float, close_px: float
) -> Any:
    return SimpleNamespace(
        timestamp=ts_utc,
        open=open_px,
        high=high_px,
        low=low_px,
        close=close_px,
        volume=100_000,
    )


def _nt_bar(sym: str, ts_utc: datetime, o: str, h: str, lo: str, c: str) -> nm.Bar:
    inst = nm.InstrumentId.from_str(f"{sym}.XNAS")
    bt = nm.BarType.from_str(f"{inst}-1-MINUTE-LAST-EXTERNAL")
    ts_ns = int(ts_utc.timestamp() * 1_000_000_000)
    return nm.Bar(
        bar_type=bt,
        open=nm.Price.from_str(o),
        high=nm.Price.from_str(h),
        low=nm.Price.from_str(lo),
        close=nm.Price.from_str(c),
        volume=nm.Quantity.from_int(10_000),
        ts_event=ts_ns,
        ts_init=ts_ns,
    )


def test_ssr_exact_decimal_10pct_boundary_and_sim_live_xnys_t1_parity() -> None:
    """Exact -10.0% drop (90 vs 100) triggers SSR and matches sim_modules across T -> T+1."""
    # Monday Dec 7, 2026 10:00 ET = 15:00 UTC
    mon_utc = datetime(2026, 12, 7, 15, 0, tzinfo=UTC)
    tue_utc = datetime(2026, 12, 8, 15, 0, tzinfo=UTC)
    wed_utc = datetime(2026, 12, 9, 15, 0, tzinfo=UTC)

    # Exact 90.0 / 100.0 (previously missed by IEEE-754 float -9.999999999999998 > -10.0).
    mon_bar = _mk_bar(mon_utc, 95.0, 96.0, 90.0, 92.0)
    st_mon = evaluate_ssr_rule201_state([mon_bar], "RTH", 100.0, -8.0, now_utc=mon_utc)
    assert st_mon["ssr_active"] is True
    assert st_mon["ssr_triggered_today"] is True
    assert st_mon["ssr_trigger_date"] == "2026-12-07"
    assert st_mon["ssr_active_until_date"] == "2026-12-08"

    # Compare directly against sim_modules.RegShoRule201SsrModule across Mon -> Tue -> Wed.
    sim = RegShoRule201SsrModule(
        RegShoRule201SsrConfig(prior_close_by_symbol={"CRSH": Decimal("100.00")})
    )
    sim.pre_process(_nt_bar("CRSH", mon_utc, "95.00", "96.00", "90.00", "92.00"))

    tue_rebound = _mk_bar(tue_utc, 94.0, 98.0, 93.5, 97.0)
    st_tue = evaluate_ssr_rule201_state(
        [tue_rebound],
        "RTH",
        92.0,
        +5.43,
        now_utc=tue_utc,
        active_until_date=st_mon["ssr_active_until_date"],
    )
    assert sim.is_ssr_active("CRSH", int(tue_utc.timestamp() * 1e9)) is True
    assert st_tue["ssr_active"] is True
    assert st_tue["ssr_triggered_today"] is False
    assert st_tue["ssr_carried_over_t1"] is True
    assert st_tue["ssr_active_until_date"] == "2026-12-08"

    wed_normal = _mk_bar(wed_utc, 97.5, 99.0, 97.0, 98.5)
    st_wed = evaluate_ssr_rule201_state(
        [wed_normal],
        "RTH",
        97.0,
        +1.55,
        now_utc=wed_utc,
        active_until_date=st_mon["ssr_active_until_date"],
    )
    assert sim.is_ssr_active("CRSH", int(wed_utc.timestamp() * 1e9)) is False
    assert st_wed["ssr_active"] is False
    assert st_wed["ssr_carried_over_t1"] is False


def test_ssr_xnys_weekend_and_holiday_carryover_and_multiday_bars() -> None:
    """Weekend (Fri -> Mon) and holiday (Thanksgiving Wed -> Fri) carry-over match XNYS."""
    assert next_xnys_trading_day(date(2026, 12, 4)) == date(2026, 12, 7)  # Fri -> Mon
    assert next_xnys_trading_day(date(2026, 11, 25)) == date(2026, 11, 27)  # Wed -> Fri (skips Thu)
    assert next_xnys_trading_day(date(2026, 12, 24)) == date(2026, 12, 28)  # Thu -> Mon (skips Fri)

    # Multi-day bars spanning T-2 (Thu Dec 3), T-1 (Fri Dec 4 crash), T (Mon Dec 7 rebound).
    thu_close = _mk_bar(datetime(2026, 12, 3, 20, 59, tzinfo=UTC), 100.0, 101.0, 99.5, 100.0)
    fri_crash = _mk_bar(datetime(2026, 12, 4, 15, 30, tzinfo=UTC), 96.0, 96.5, 89.5, 91.0)
    mon_rebound = _mk_bar(datetime(2026, 12, 7, 15, 0, tzinfo=UTC), 93.0, 96.0, 92.5, 95.0)
    st_mon = evaluate_ssr_rule201_state(
        [thu_close, fri_crash, mon_rebound],
        "RTH",
        91.0,
        +4.4,
        now_utc=datetime(2026, 12, 7, 15, 1, tzinfo=UTC),
    )
    assert st_mon["ssr_active"] is True
    assert st_mon["ssr_triggered_today"] is False
    assert st_mon["ssr_carried_over_t1"] is True
    assert st_mon["ssr_trigger_date"] == "2026-12-04"
    assert st_mon["ssr_active_until_date"] == "2026-12-07"
    assert _compute_ssr_active(
        [thu_close, fri_crash, mon_rebound],
        "RTH",
        91.0,
        +4.4,
        now_utc=datetime(2026, 12, 7, 15, 1, tzinfo=UTC),
    )

    # Pre-market on Day T before any Day T bar prints: Day T-1 bars must NOT falsely trigger
    # triggered_today=True against Day T's prior_close (and extend SSR to Day T+1).
    t1_morning_low = _mk_bar(datetime(2026, 12, 7, 14, 35, tzinfo=UTC), 85.0, 92.0, 80.0, 91.0)
    st_t2_pre = evaluate_ssr_rule201_state(
        [t1_morning_low],
        "PRE_MARKET",
        91.0,
        0.0,
        now_utc=datetime(2026, 12, 8, 9, 1, tzinfo=UTC),  # Tue 04:01 ET (no Tue bars yet)
    )
    assert st_t2_pre["ssr_triggered_today"] is False
    assert st_t2_pre["ssr_active"] is False


def test_ssr_persisted_state_survives_scanner_restart_across_t_to_t1_and_expires_t2(
    tmp_path: Path,
) -> None:
    """Persisted ssr_rule201_state.json carries SSR from T -> T+1 across restarts and prunes T+2."""
    state_path = tmp_path / DEFAULT_SSR_STATE_FILENAME
    t0 = date(2026, 12, 7)
    t1 = date(2026, 12, 8)
    t2 = date(2026, 12, 9)

    save_persisted_ssr_active_map(state_path, {"CRSH": t1}, as_of_date=t0)
    loaded_t1 = load_persisted_ssr_active_map(state_path, as_of_date=t1)
    assert loaded_t1 == {"CRSH": t1}
    assert _lookup_mover_ssr_active(
        tmp_path, "CRSH", now_utc=datetime(2026, 12, 8, 15, 0, tzinfo=UTC)
    )

    loaded_t2 = load_persisted_ssr_active_map(state_path, as_of_date=t2)
    assert loaded_t2 == {}
    assert not _lookup_mover_ssr_active(
        tmp_path, "CRSH", now_utc=datetime(2026, 12, 9, 15, 0, tzinfo=UTC)
    )

    # Verify ExtremeMoverScanner accepts ssr_state_path and retains frozen dataclass immutability.
    scanner = ExtremeMoverScanner(ssr_state_path=state_path)
    assert scanner.ssr_state_path == state_path


def test_pretrade_ssr_short_gate_sim_parity_and_inverse_hedge_routing(tmp_path: Path) -> None:
    """SSR blocks aggressive direct shorts, routes to inverse ETF, and NEVER blocks exits/longs."""
    # 1. Exact Rule 201 uptick arithmetic parity with sim_modules.
    sim = RegShoRule201SsrModule(
        RegShoRule201SsrConfig(
            prior_close_by_symbol={"NVDA": Decimal("100.00")},
            enforce_mode="REJECT_AT_OR_BELOW_NBB",
        )
    )
    mon_utc = datetime(2026, 12, 7, 15, 0, tzinfo=UTC)
    sim.pre_process(_nt_bar("NVDA", mon_utc, "95.00", "96.00", "89.00", "90.00"))
    ts_ns = int(mon_utc.timestamp() * 1_000_000_000)

    for px, is_mkt, exp_allowed in [
        (Decimal("90.00"), False, False),  # at NBB -> refused
        (Decimal("89.95"), False, False),  # below NBB -> refused
        (Decimal("90.01"), False, True),  # strictly above NBB (+1 tick) -> allowed
        (None, True, False),  # market short -> refused
    ]:
        sim_res = sim.evaluate_short_order(
            symbol="NVDA",
            ts_ns=ts_ns,
            best_bid=Decimal("90.00"),
            order_price=px,
            tick_size=Decimal("0.01"),
            is_market=is_mkt,
        )
        live_res = evaluate_pretrade_ssr_short_entry(
            symbol="NVDA",
            side="SHORT",
            ssr_active=True,
            order_price=px,
            best_bid=Decimal("90.00"),
            is_market=is_mkt,
        )
        assert live_res.allowed is exp_allowed
        assert live_res.allowed == sim_res.allowed
        assert live_res.reason == sim_res.reason

    # Missing/non-positive NBBO fails closed on SSR short entry.
    assert (
        evaluate_pretrade_ssr_short_entry(
            symbol="NVDA",
            side="SHORT",
            ssr_active=True,
            order_price=Decimal("90.05"),
            best_bid=None,
        ).allowed
        is False
    )

    # Longs, protective exits, and long-closes are NEVER blocked by SSR.
    assert (
        evaluate_pretrade_ssr_short_entry(
            symbol="NVDA",
            side="LONG",
            ssr_active=True,
            order_price=Decimal("90.00"),
            best_bid=Decimal("90.00"),
        ).allowed
        is True
    )
    assert (
        evaluate_pretrade_ssr_short_entry(
            symbol="NVDA",
            side="SHORT",
            ssr_active=True,
            order_price=None,
            best_bid=None,
            is_exit=True,
        ).allowed
        is True
    )
    assert (
        evaluate_pretrade_ssr_short_entry(
            symbol="NVDA",
            side="SHORT",
            ssr_active=True,
            order_price=None,
            best_bid=None,
            is_long_close=True,
        ).allowed
        is True
    )

    # 2. select_short_or_inverse_fallback reroutes ETB SSR shorts to inverse ETF hedge.
    etb_normal = {
        "shortable": True,
        "easy_to_borrow": True,
        "borrow_source": "alpaca_paper_asset",
        "ssr_active": False,
    }
    assert select_short_or_inverse_fallback(
        "NVDA", market_regime=-1, borrow_meta=etb_normal, session="RTH"
    ) == ("NVDA", "SHORT", "DIRECT_SHORT_ETB")

    etb_ssr = {
        "shortable": True,
        "easy_to_borrow": True,
        "borrow_source": "alpaca_paper_asset",
        "ssr_active": True,
    }
    assert select_short_or_inverse_fallback(
        "NVDA", market_regime=-1, borrow_meta=etb_ssr, session="RTH"
    ) == ("NVDS", "LONG", "INVERSE_HEDGE_NVDS")

    # T+1 carry-over date also triggers SSR rerouting even when ssr_active bool is omitted.
    etb_ssr_t1 = {
        "shortable": True,
        "easy_to_borrow": True,
        "borrow_source": "alpaca_paper_asset",
        "ssr_active_until_date": "2099-12-31",
    }
    assert select_short_or_inverse_fallback(
        "NVDA", market_regime=-1, borrow_meta=etb_ssr_t1, session="RTH"
    ) == ("NVDS", "LONG", "INVERSE_HEDGE_NVDS")

    # T+1 carry-over date also triggers SSR rerouting even if ssr_active bool omitted.
    assert is_row_ssr_active(
        {"ssr_active_until_date": "2026-12-08"},
        symbol="NVDA",
        now_utc=datetime(2026, 12, 8, 15, 0, tzinfo=UTC),
    )
    assert not is_row_ssr_active(
        {"ssr_active_until_date": "2026-12-08"},
        symbol="NVDA",
        now_utc=datetime(2026, 12, 9, 15, 0, tzinfo=UTC),
    )

    # 3. resolve_reverse_candidate_for_session reroutes SSR short reverses to inverse ETF,
    # while leaving SHORT -> LONG reversals untouched.
    rev_long_to_short = PendingReverseCandidate(
        source_symbol="NVDA",
        source_side="LONG",
        source_client_id="cid-src-1",
        reverse_symbol="NVDA",
        reverse_side="SHORT",
        reverse_origin="DIRECT_SHORT_ETB",
        fallback_inverse_symbol="NVDS",
        session="RTH",
        natr_pct=Decimal("0.015"),
        spread_bps=Decimal("4"),
        trigger_px=Decimal("90.00"),
        armed_at_utc="2026-12-07T15:00:00+00:00",
        enqueued_at_utc="2026-12-07T15:00:01+00:00",
        preferred_account="ALPACA_PA1",
    )
    assert resolve_reverse_candidate_for_session(
        rev_long_to_short.to_dict(),
        session="RTH",
        venue_profile="ALPACA_PAPER_1000",
        ssr_active=True,
    ) == ("NVDS", "LONG", "INVERSE_HEDGE_NVDS")
    assert resolve_reverse_candidate_for_session(
        {**rev_long_to_short.to_dict(), "source_side": "SHORT"},
        session="RTH",
        venue_profile="ALPACA_PAPER_1000",
        ssr_active=True,
    ) == ("NVDA", "LONG", "DIRECT_LONG_REVERSAL")

    # 4. AlpacaPaperLane.submit_guarded_entry fails closed on SSR aggressive short BEFORE broker.
    class _SpyClient:
        def __init__(self) -> None:
            self.submitted: list[Any] = []

        def submit_order(self, req: Any) -> Any:
            self.submitted.append(req)
            return SimpleNamespace(id="ord-1", status="accepted", legs=[])

    spy = _SpyClient()
    lane = AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=spy,
        symbol_lock=CrossLaneSymbolLock(),
        manifest_dir=tmp_path,
        start_equity=Decimal("100000"),
    )
    blocked = lane.submit_guarded_entry(
        symbol="NVDA",
        side="SHORT",
        ref_price=Decimal("90.00"),
        session="RTH",
        origin="DIRECT_SHORT_ETB",
        ssr_active=True,
        best_bid=Decimal("90.00"),
    )
    assert blocked is None
    assert lane.counters.get("ssr_short_entry_blocks") == 1
    assert len(spy.submitted) == 0
    assert "NVDA" not in lane.symbol_lock.snapshot()

    # Passive short limit strictly above NBB (90.01 > 90.00) is admitted under Rule 201.
    admitted = lane.submit_guarded_entry(
        symbol="NVDA",
        side="SHORT",
        ref_price=Decimal("90.00"),
        session="RTH",
        origin="DIRECT_SHORT_ETB",
        entry_limit_override=Decimal("90.01"),
        ssr_active=True,
        best_bid=Decimal("90.00"),
    )
    assert admitted is not None
    assert Decimal(str(admitted["limit_price"])) == Decimal("90.01")
    assert len(spy.submitted) == 1

    # 5. IbkrPaperAdapter.submit_guarded_entry refuses SSR aggressive short fail-closed.
    ibkr_adapter = IbkrPaperAdapter(tmp_path, port=4002, client_id=101)
    ibkr_adapter.submitter = cast(Any, SimpleNamespace(include_early_supported=False))
    ibkr_refused = ibkr_adapter.submit_guarded_entry(
        symbol="NVDA",
        side="SHORT",
        ref_price=Decimal("90.00"),
        session="RTH",
        origin="DIRECT_SHORT_ETB",
        now_utc=datetime(2026, 12, 7, 15, 0, tzinfo=UTC),
        ssr_active=True,
        best_bid=Decimal("90.00"),
    )
    assert ibkr_refused["admitted"] is False
    assert ibkr_refused["reason"] == "REG_SHO_201_SSR_REJECT_AT_OR_BELOW_NBB"


def test_ibkr_post_dec6_smart_overnight_entries_and_exits_and_1053_1c_docstring() -> None:
    """Post-Dec-6 IBKR OVERNIGHT uses SMART + outsideRth=True for both entries and exits."""
    doc = ibkr_submitter.__doc__ or ""
    assert IBKR_GATEWAY_TARGET_VERSION == "10.53.1c"
    assert "10.53.1c" in doc
    assert "10.53.1b" not in doc

    caps = inspect_nautilus_ibkr_capabilities()
    assert caps.overnight_route_default == "SMART"
    assert caps.overnight_ats_destination == "SMART"

    sun_2105_et = datetime(2026, 12, 7, 2, 5, tzinfo=UTC)
    c_ovn = resolve_ibkr_session_order_contract("OVERNIGHT", now_utc=sun_2105_et)
    assert c_ovn.admitted is True
    assert c_ovn.venue == "SMART"
    assert c_ovn.ats_destination == "SMART"
    assert c_ovn.outside_rth is True
    assert c_ovn.omit_outside_rth is False
    assert c_ovn.include_overnight is False
    assert c_ovn.resting_stop_supported is False

    # Both entry and protective synthetic exit orders route to SMART with outsideRth=True.
    entry_ord = build_nautilus_ibkr_order(
        symbol="NVDA",
        side="SHORT",
        qty=5,
        contract=c_ovn,
        client_order_id="cid-ovn-smart-entry",
        limit_price=Decimal("140.00"),
        is_exit=False,
    )
    exit_ord = build_nautilus_ibkr_order(
        symbol="NVDA",
        side="LONG",
        qty=5,
        contract=c_ovn,
        client_order_id="cid-ovn-smart-exit",
        limit_price=Decimal("141.50"),
        is_exit=True,
    )
    for ord_obj in (entry_ord, exit_ord):
        assert str(ord_obj.instrument_id) == "NVDA.SMART"
        tags = list(ord_obj.tags or ())
        assert "IBKR_VENUE=SMART" in tags
        assert any('"outsideRth":true' in t for t in tags)
        assert not any("include_overnight" in t for t in tags)

    # Deprecated includeOvernight fails closed post-Dec-6.
    c_dep = resolve_ibkr_session_order_contract(
        "OVERNIGHT", now_utc=sun_2105_et, include_overnight_smart=True
    )
    assert c_dep.admitted is False
    assert c_dep.refusal_reason == "IBKR_INCLUDE_OVERNIGHT_DEPRECATED_POST_DEC6"
    with pytest.raises(ValueError, match="IBKR_INCLUDE_OVERNIGHT_DEPRECATED_POST_DEC6"):
        build_nautilus_ibkr_order(
            symbol="NVDA",
            side="SHORT",
            qty=5,
            contract=c_dep,
            client_order_id="cid-ovn-dep",
            limit_price=Decimal("140.00"),
        )

    # EARLY (Sun 20:30 ET) STILL routes directly to EARLY and strictly omits outsideRth.
    sun_2030_et = datetime(2026, 12, 7, 1, 30, tzinfo=UTC)
    c_early = resolve_ibkr_session_order_contract("OVERNIGHT", now_utc=sun_2030_et)
    assert c_early.ibkr_session == "EARLY"
    assert c_early.venue == "EARLY"
    assert c_early.omit_outside_rth is True
    early_ord = build_nautilus_ibkr_order(
        symbol="NVDA",
        side="SHORT",
        qty=5,
        contract=c_early,
        client_order_id="cid-early-ok",
        limit_price=Decimal("140.00"),
    )
    assert str(early_ord.instrument_id) == "NVDA.EARLY"
    assert not any("outsideRth" in t for t in (early_ord.tags or ()))


def test_r2_p1_non_session_xnys_day_and_expired_ssr_date_precedence() -> None:
    """Codex P1 #5: non-session XNYS dates advance once; explicit expired date overrides bool."""
    # Sunday Dec 6, 2026 -> Monday Dec 7, 2026 (NOT Tuesday Dec 8!).
    assert next_xnys_trading_day(date(2026, 12, 6)) == date(2026, 12, 7)
    assert next_xnys_trading_day(date(2026, 12, 5)) == date(2026, 12, 7)
    # Thanksgiving Day (Thu Nov 26, 2026, market holiday) -> Friday Nov 27, 2026.
    assert next_xnys_trading_day(date(2026, 11, 26)) == date(2026, 11, 27)

    # Explicit ssr_active_until_date takes precedence over stale ssr_active=True on T+2.
    stale_row = {"ssr_active": True, "ssr_active_until_date": "2026-12-08"}
    assert is_row_ssr_active(
        stale_row, symbol="NVDA", now_utc=datetime(2026, 12, 8, 15, 0, tzinfo=UTC)
    )
    assert not is_row_ssr_active(
        stale_row, symbol="NVDA", now_utc=datetime(2026, 12, 9, 15, 0, tzinfo=UTC)
    )
    # Bool-only fallback still works when no explicit expiry date is provided.
    assert is_row_ssr_active(
        {"ssr_active": True}, symbol="NVDA", now_utc=datetime(2026, 12, 9, 15, 0, tzinfo=UTC)
    )
    # Malformed explicit date alongside ssr_active=True fails closed.
    assert is_row_ssr_active(
        {"ssr_active": True, "ssr_active_until_date": "invalid-date"},
        symbol="NVDA",
        now_utc=datetime(2026, 12, 9, 15, 0, tzinfo=UTC),
    )


def test_r2_p1_same_day_rth_preserved_in_after_hours_and_ext_hours_no_false_trigger() -> None:
    """P1 #2: RTH -11% breach survives into AFTER_HOURS; AH/PM-only drops do not trigger SSR."""
    # Monday Dec 7, 2026: RTH 11:00 ET = 16:00 UTC, AH 17:00 ET = 22:00 UTC.
    rth_crash = _mk_bar(datetime(2026, 12, 7, 16, 0, tzinfo=UTC), 95.0, 96.0, 89.0, 91.0)
    ah_rebound = _mk_bar(datetime(2026, 12, 7, 22, 0, tzinfo=UTC), 94.0, 95.5, 93.5, 95.0)
    st_ah_after_rth_crash = evaluate_ssr_rule201_state(
        [rth_crash, ah_rebound],
        "AFTER_HOURS",
        100.0,
        -5.0,
        now_utc=datetime(2026, 12, 7, 22, 5, tzinfo=UTC),
    )
    assert st_ah_after_rth_crash["ssr_active"] is True
    assert st_ah_after_rth_crash["ssr_triggered_today"] is True
    assert st_ah_after_rth_crash["ssr_active_until_date"] == "2026-12-08"

    # AH-only -12% drop when RTH never dropped -10% must NOT trigger SEC Rule 201.
    rth_normal = _mk_bar(datetime(2026, 12, 7, 16, 0, tzinfo=UTC), 99.0, 100.0, 96.0, 98.0)
    ah_plunge = _mk_bar(datetime(2026, 12, 7, 22, 0, tzinfo=UTC), 92.0, 92.0, 88.0, 88.0)
    st_ah_only = evaluate_ssr_rule201_state(
        [rth_normal, ah_plunge],
        "AFTER_HOURS",
        100.0,
        -12.0,
        now_utc=datetime(2026, 12, 7, 22, 5, tzinfo=UTC),
    )
    assert st_ah_only["ssr_triggered_today"] is False
    assert st_ah_only["ssr_active"] is False


def test_r2_p1_rule612_dollar_boundary_off_grid_and_untrusted_exempt_ignored() -> None:
    """P1 #6: $0.9999 -> $1.00 allowed; >=$1.00 sub-penny refused; row ssr_uptick_exempt ignored."""
    # Best bid $0.9999 uses sub-dollar $0.0001 tick -> $0.9999 + $0.0001 = $1.00 is legal!
    ok_boundary = evaluate_pretrade_ssr_short_entry(
        symbol="SUB1",
        side="SHORT",
        ssr_active=True,
        order_price=Decimal("1.00"),
        best_bid=Decimal("0.9999"),
    )
    assert ok_boundary.allowed is True
    assert ok_boundary.reason == "REG_SHO_201_PASSIVE_ABOVE_NBB"

    # At NBB ($0.9999) is rejected with repriced minimum $1.00.
    rej_boundary = evaluate_pretrade_ssr_short_entry(
        symbol="SUB1",
        side="SHORT",
        ssr_active=True,
        order_price=Decimal("0.9999"),
        best_bid=Decimal("0.9999"),
    )
    assert rej_boundary.allowed is False
    assert rej_boundary.repriced_price == Decimal("1.00")

    # Off-grid sub-penny price >= $1.00 ($1.011 vs NBB $1.00) is refused fail-closed.
    off_grid = evaluate_pretrade_ssr_short_entry(
        symbol="SUB1",
        side="SHORT",
        ssr_active=True,
        order_price=Decimal("1.011"),
        best_bid=Decimal("1.00"),
    )
    assert off_grid.allowed is False
    assert off_grid.reason == "REG_SHO_201_SSR_OFF_GRID_PRICE"
    assert off_grid.repriced_price == Decimal("1.02")

    # Invalid side fails closed.
    bad_side = evaluate_pretrade_ssr_short_entry(
        symbol="SUB1",
        side=cast(Any, "UNKNOWN"),
        ssr_active=True,
        order_price=Decimal("10.05"),
        best_bid=Decimal("10.00"),
    )
    assert bad_side.allowed is False
    assert bad_side.reason == "REG_SHO_201_SSR_INVALID_SIDE"

    # Untrusted row-dict ssr_uptick_exempt=True must NOT bypass Rule 201 rerouting.
    etb_untrusted_exempt = {
        "shortable": True,
        "easy_to_borrow": True,
        "borrow_source": "alpaca_paper_asset",
        "ssr_active": True,
        "ssr_uptick_exempt": True,
    }
    assert select_short_or_inverse_fallback(
        "NVDA", market_regime=-1, borrow_meta=etb_untrusted_exempt, session="RTH"
    ) == ("NVDS", "LONG", "INVERSE_HEDGE_NVDS")


def test_r2_p1_corrupt_ssr_ledger_fails_closed_merge_preserves_and_manifest_name(
    tmp_path: Path,
) -> None:
    """P1 #1 & #4: movers filename fixed, merge-write keeps peers, corrupt JSON fails closed."""
    # 1. Exact movers manifest filename: live_whole_market_movers_manifest.json
    movers_path = tmp_path / "live_whole_market_movers_manifest.json"
    movers_path.write_text(
        json.dumps({"ssr_active_symbols": {"CRSH": "2026-12-08"}, "entries": []}),
        encoding="utf-8",
    )
    assert _lookup_mover_ssr_active(
        tmp_path, "CRSH", now_utc=datetime(2026, 12, 8, 15, 0, tzinfo=UTC)
    )
    assert not _lookup_mover_ssr_active(
        tmp_path, "CRSH", now_utc=datetime(2026, 12, 9, 15, 0, tzinfo=UTC)
    )

    # 2. Locked read-merge-write preserves sibling T+1 entries across separate writers.
    state_path = tmp_path / DEFAULT_SSR_STATE_FILENAME
    t0 = date(2026, 12, 7)
    t1 = date(2026, 12, 8)
    save_persisted_ssr_active_map(state_path, {"AAA": t1}, as_of_date=t0)
    save_persisted_ssr_active_map(state_path, {"BBB": t1}, as_of_date=t0)
    merged = load_persisted_ssr_active_map(state_path, as_of_date=t1)
    assert merged == {"AAA": t1, "BBB": t1}

    # 3. Corrupt JSON raises SsrStateCorruptError and fails closed in lookup (True).
    state_path.write_text("{corrupt-json", encoding="utf-8")
    with pytest.raises(SsrStateCorruptError):
        load_persisted_ssr_active_map(state_path, as_of_date=t1)
    assert _lookup_mover_ssr_active(
        tmp_path, "ANY_SHORT", now_utc=datetime(2026, 12, 8, 15, 0, tzinfo=UTC)
    )
    with pytest.raises(SsrStateCorruptError):
        save_persisted_ssr_active_map(state_path, {"CCC": t1}, as_of_date=t0)


def test_r2_p1_passive_short_repeg_and_pyramid_addon_blocked_under_ssr(tmp_path: Path) -> None:
    """P1 #3: Passive short repeg & house-money pyramid add-ons refuse aggressive SSR prices."""

    class _RepegSpyClient:
        def __init__(self) -> None:
            self.replaced: list[Any] = []
            self.submitted: list[Any] = []
            self.supports_covered_ioc = True

        def get_order_by_id(self, order_id: str) -> Any:
            return SimpleNamespace(
                id=order_id,
                symbol="NVDA",
                status="new",
                replaced_by=None,
                filled_qty="0",
            )

        def replace_order_by_id(self, order_id: str, req: Any) -> Any:
            self.replaced.append((order_id, req))
            return SimpleNamespace(id=f"{order_id}-rep", client_order_id="cid-rep")

        def get_open_position(self, _sym: str) -> Any:
            return SimpleNamespace(
                symbol="NVDA",
                qty="-10",
                avg_entry_price="100.00",
                current_price="96.00",
            )

        def get_orders(self, _req: Any = None) -> list[Any]:
            return [
                SimpleNamespace(
                    id="stop-1",
                    client_order_id="stop-cid-1",
                    symbol="NVDA",
                    side="buy",
                    order_type="stop",
                    type="stop",
                    status="new",
                    qty="10",
                    filled_qty="0",
                    stop_price="99.00",
                    time_in_force="gtc",
                )
            ]

        def get_asset(self, _sym: str) -> Any:
            return SimpleNamespace(
                symbol="NVDA",
                marginable=True,
                shortable=True,
                easy_to_borrow=True,
                maintenance_margin_requirement=30,
                attributes=[],
            )

        def submit_order(self, req: Any) -> Any:
            self.submitted.append(req)
            return SimpleNamespace(id="pyr-ord-1", status="accepted")

    class _QuoteData:
        def get_stock_latest_quote(self, _req: Any) -> dict[str, Any]:
            return {
                "NVDA": SimpleNamespace(
                    bid_price=96.00,
                    ask_price=96.02,
                    timestamp=datetime(2026, 12, 7, 15, 0, tzinfo=UTC),
                )
            }

    spy = _RepegSpyClient()
    lane = AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=spy,
        symbol_lock=CrossLaneSymbolLock(),
        manifest_dir=tmp_path,
        start_equity=Decimal("100000"),
    )
    lane.margin_snapshot = BrokerMarginSnapshot(
        equity_usd=Decimal("100000"),
        buying_power_usd=Decimal("200000"),
        effective_buying_power_usd=Decimal("200000"),
        regt_buying_power_usd=Decimal("200000"),
        initial_margin_usd=Decimal("1000"),
        maintenance_margin_usd=Decimal("600"),
        multiplier=Decimal("4"),
    )

    # 1. Passive short repeg tries to step down toward hard_limit=95.80 (< NBB=96.00) -> BLOCKED!
    repeg = PendingEntryRepeg(
        lane=lane,
        symbol="NVDA",
        side="SHORT",
        client_order_id="cid-short-1",
        broker_order_id="ord-short-1",
        session="RTH",
        initial_limit_price=Decimal("96.05"),
        current_limit_price=Decimal("96.05"),
        hard_limit_price=Decimal("95.80"),
        max_repegs=1,
        cadence_secs=0.0,
        last_repeg_mono=0.0,
        ssr_active=True,
    )
    outcome = reconcile_pending_entry_repeg(
        repeg,
        data=_QuoteData(),
        feed=DataFeed.SIP,
        now_mono=10.0,
        now_s=datetime(2026, 12, 7, 15, 0, tzinfo=UTC).timestamp(),
    )
    assert outcome == "REG_SHO_201_SSR_REJECT_AT_OR_BELOW_NBB"
    assert len(spy.replaced) == 0
    assert lane.counters.get("ssr_short_entry_blocks") == 1

    # 2. House-money short pyramid add-on (collared IOC below NBB) -> BLOCKED under SSR!
    guard = Guard(
        lane=lane,
        client_id="cid-short-guard",
        symbol="NVDA",
        side="SHORT",
        initial=Decimal("100.00"),
        stop=Decimal("99.00"),
        natr=Decimal("0.015"),
        entered_session="RTH",
        triggered=False,
        parent=SimpleNamespace(id="parent-1", status="filled", filled_qty="10"),
        lock_tier=1,
        peak_favorable_px=Decimal("96.00"),
        macro_regime=-1,
        conviction_score=Decimal("95"),
        realized_vol_annual=Decimal("0.15"),
    )
    res = execute_house_money_pyramid_tranche(
        lane,
        guard,
        session="RTH",
        now_utc=datetime(2026, 12, 7, 15, 0, tzinfo=UTC),
        quote_price=Decimal("96.00"),
        spread_bps=Decimal("2"),
        best_bid=Decimal("96.00"),
        ssr_active=True,
        evidence_dir=tmp_path,
        manifest_dir=tmp_path,
    )
    assert res["allowed"] is False
    assert res["reason"] == "REG_SHO_201_SSR_REJECT_AT_OR_BELOW_NBB"
    assert guard.pyramid_pending_cid is None
    assert len(spy.submitted) == 0


def _wired_ibkr_adapter(work_dir: Path, at: datetime) -> tuple[IbkrPaperAdapter, Any]:
    """IBKR paper adapter on the stub transport, armed and EARLY/OVERNIGHT permitted at ``at``."""
    adapter = IbkrPaperAdapter(work_dir, port=4002, client_id=202)
    transport = _StubIbkrTransport()
    submitter = adapter.attach_native_submitter(
        account_id=_du_test_account("9988776"),
        transport=transport,
        synthetic_supervisor_armed=True,
        early_permission_verified=True,
        overnight_permission_verified=True,
    )
    adapter.write_status(gateway_ready=True, equity=200_000.0, tcp_reachable=True, now_utc=at)
    assert submitter.heartbeat_synthetic_supervisor(now_utc=at) is not None
    return adapter, transport


def _fail_calendar_once(
    mp: pytest.MonkeyPatch, *, on_call: int = 1, at_load: bool = False
) -> list[str]:
    """Raise on one upstream calendar call, then answer normally; returns the growing call log.

    ``at_load`` faults the pandas_market_calendars load underneath the engine, from cold caches.
    Otherwise the fault is raised by the engine's per-day consistency report.
    """
    calls: list[str] = []
    target, name = (mcal, "get_calendar") if at_load else (eng, "session_calendar_consistency")
    fault: Exception = OSError("one-shot load") if at_load else RuntimeError("one-shot report")
    real = getattr(target, name)

    def _flaky(*args: Any, **kwargs: Any) -> Any:
        calls.append(name)
        if len(calls) == on_call:
            raise fault
        return real(*args, **kwargs)

    if at_load:
        eng._session_day.cache_clear()
        eng._nyse_extended_hours_rows.cache_clear()
    mp.setattr(target, name, _flaky)
    return calls


def _check_calendar_fault_refuses_synthetic_exit(work_dir: Path) -> None:
    """A calendar fault refuses the breached stop at that instant and reports it as uncovered."""
    at = datetime(2026, 11, 26, 23, 30, tzinfo=UTC)  # Thanksgiving 18:30 ET -> EARLY
    adapter, transport = _wired_ibkr_adapter(work_dir, at)
    sub = adapter.submitter
    assert sub is not None
    entry = adapter.submit_guarded_entry(
        symbol="NVDA",
        side="SHORT",
        ref_price=Decimal("140.00"),
        session="EARLY",
        now_utc=at,
        client_order_id="cid-tg-short",
    )
    assert (entry["admitted"], entry["session"], entry["venue"]) == (True, "EARLY", "EARLY")
    qty = entry["qty"]
    execution = {
        "exec_id": "EXEC-TG-1",
        "client_order_id": "cid-tg-short",
        "venue_order_id": entry["broker_order_id"],
        "symbol": "NVDA",
        "side": "SHORT",
        "filled_qty": qty,
        "fill_price": 140.0,
        "session": "EARLY",
        "exec_time_utc": at.isoformat(),
    }
    transport.executions.append(execution)
    transport.positions.append({"symbol": "NVDA", "qty": -qty})
    assert adapter.reconcile_broker_state(now_utc=at)["unprotected_shares_count"] == 0

    breach_px = Decimal(str(entry["stop_price"])) + Decimal("0.50")
    rolled = at + timedelta(hours=2, minutes=45)  # 21:15 ET -> OVERNIGHT
    submitted = len(transport.submitted)
    # The Thanksgiving counterexample is the first row: one failed NYSE load, then a healthy one.
    for idx, (fault_at, at_load, on_call) in enumerate(
        (
            (at, True, 1),
            (at + timedelta(minutes=1), False, 1),
            (at + timedelta(minutes=2), False, 2),
            (rolled, True, 1),
            (rolled + timedelta(minutes=1), False, 1),
            (rolled + timedelta(minutes=2), False, 2),
        )
    ):
        with pytest.MonkeyPatch.context() as mp:
            calls = _fail_calendar_once(mp, on_call=on_call, at_load=at_load)
            refused = adapter.trigger_synthetic_protective_exit(
                symbol="NVDA",
                mark_price=breach_px,
                now_utc=fault_at,
                client_order_id=f"cid-tg-fault-{idx}",
            )
            assert (refused["admitted"], refused["triggered"]) == (False, True)
            assert refused["reason"] == "IBKR_SESSION_CALENDAR_UNVERIFIED"
            assert refused["synthetic_exit_route_verified"] is False
            assert refused["enforceable_managed_covered_shares"] == 0
            assert refused["unprotected_shares_count"] == qty
            # The calendars answer again, yet nothing at this instant re-classifies it.
            assert sub.calendar_decision(now_utc=fault_at).session == "CLOSED"
            assert sub.is_ready(now_utc=fault_at) is False
            assert sub.block_reason(now_utc=fault_at) == "IBKR_SESSION_CALENDAR_UNVERIFIED"
            exit_again = adapter.submit_guarded_exit(
                symbol="NVDA", side="LONG", qty=qty, limit_price=breach_px, now_utc=fault_at
            )
            assert exit_again["reason"] == "IBKR_SESSION_CALENDAR_UNVERIFIED"
            snap = sub.telemetry_snapshot(now_utc=fault_at)
            assert (snap["synthetic_exit_route_verified"], snap["worker_active"]) == (False, False)
            assert snap["unprotected_shares_count"] == qty
            assert len(calls) == on_call
            assert len(transport.submitted) == submitted
            # One second later the same position is protected again, with no restart.
            healed = sub.telemetry_snapshot(now_utc=fault_at + timedelta(seconds=1))
            assert healed["synthetic_exit_route_verified"] is True
            assert healed["unprotected_shares_count"] == 0

    # A label that already says CLOSED is final: no chained re-classification into a live session.
    chained = sub.trigger_synthetic_protective_exit(
        symbol="NVDA", mark_price=breach_px, session="CLOSED", now_utc=at + timedelta(minutes=3)
    )
    assert (chained["admitted"], chained["reason"]) == (False, "SESSION_CLOSED_NO_IBKR_ROUTE")
    assert chained["synthetic_exit_route_verified"] is False
    assert len(transport.submitted) == submitted

    # Every telemetry verdict comes from one decision: two day lookups, never a contradiction.
    sub.synthetic_exit_demonstrated = True
    assert sub.heartbeat_synthetic_supervisor(now_utc=rolled + timedelta(minutes=2)) is not None
    for on_call in range(1, 8):
        with pytest.MonkeyPatch.context() as mp:
            calls = _fail_calendar_once(mp, on_call=on_call)
            snap = sub.telemetry_snapshot(now_utc=rolled + timedelta(minutes=2, seconds=on_call))
        healthy = on_call > 2
        assert len(calls) == min(on_call, 2)
        assert snap["first_broker_exercise_qualified"] is healthy
        assert snap["synthetic_exit_route_verified"] is healthy
        assert snap["worker_active"] is healthy
        assert snap["unprotected_shares_count"] == (0 if healthy else qty)

    done = adapter.trigger_synthetic_protective_exit(
        symbol="NVDA",
        mark_price=breach_px,
        now_utc=rolled + timedelta(minutes=3),
        client_order_id="cid-tg-rolled",
    )
    assert (done["admitted"], done["session"], done["venue"]) == (True, "OVERNIGHT", "SMART")
    assert (done["outside_rth"], done["omit_outside_rth"]) == (True, False)
    assert len(transport.submitted) == submitted + 1


def _check_calendar_fault_refuses_entry_beside_native_stop(work_dir: Path) -> None:
    """0 uncovered shares must not hide a calendar fault from entry qualification or routing."""
    at = datetime(2026, 11, 26, 23, 30, tzinfo=UTC)  # Thanksgiving 18:30 ET -> EARLY
    adapter, transport = _wired_ibkr_adapter(work_dir, at)
    sub = adapter.submitter
    assert sub is not None
    held = sub.reconcile_broker_state(
        open_orders=[
            {
                "client_order_id": "cid-native-stop",
                "symbol": "AAPL",
                "side": "BUY",
                "qty": 1,
                "order_type": "STOP_MARKET",
                "status": "ACCEPTED",
                "is_exit": True,
            }
        ],
        executions=[],
        positions=[{"symbol": "AAPL", "qty": -1}],
        now_utc=at,
    )
    assert (held["native_covered_shares"], held["unprotected_shares_count"]) == (1, 0)

    def _enter(
        now: datetime, session: str = "EARLY", symbol: str = "NVDA", **kwargs: Any
    ) -> dict[str, Any]:
        return sub.submit_entry(
            symbol=symbol,
            side="SHORT",
            qty=1,
            limit_price=Decimal("140.00"),
            stop_price=Decimal("142.00"),
            stop_limit_price=Decimal("143.00"),
            session=session,
            now_utc=now,
            **kwargs,
        )

    for idx, (at_load, on_call) in enumerate(((True, 1), (False, 1), (False, 2))):
        fault_at = at + timedelta(minutes=idx)
        for door in ("submit_entry", "block_reason", "is_ready", "adapter"):
            fault_at += timedelta(seconds=1)
            with pytest.MonkeyPatch.context() as mp:
                calls = _fail_calendar_once(mp, on_call=on_call, at_load=at_load)
                if door == "block_reason":
                    assert sub.block_reason(now_utc=fault_at) == "IBKR_SESSION_CALENDAR_UNVERIFIED"
                elif door == "is_ready":
                    assert adapter.is_submitter_ready(now_utc=fault_at) is False
                elif door == "adapter":
                    refused = adapter.submit_guarded_entry(
                        symbol="NVDA",
                        side="SHORT",
                        ref_price=Decimal("140.00"),
                        session="EARLY",
                        now_utc=fault_at,
                    )
                    assert refused["reason"] == "IBKR_SESSION_CALENDAR_UNVERIFIED"
                # Whichever door met the fault, the entry at this instant is refused.
                refused = _enter(fault_at)
                assert (refused["admitted"], refused["status"]) == (False, "REFUSED")
                assert refused["reason"] == "IBKR_SESSION_CALENDAR_UNVERIFIED"
                assert sub.unprotected_shares_count == 0
                assert len(calls) == on_call
                assert (
                    adapter.plan_guarded_order(
                        symbol="NVDA",
                        side="SHORT",
                        ref_price=Decimal("140.00"),
                        session="EARLY",
                        now_utc=fault_at,
                    )
                    is None
                )
    assert transport.submitted == []

    later = at + timedelta(minutes=5)
    # A decision resolved at another instant qualifies nothing, and that is not a calendar fault.
    stale = sub.calendar_decision(now_utc=later)
    moved = _enter(later + timedelta(seconds=1), calendar_decision=stale)
    assert (moved["admitted"], moved["reason"]) == (False, "IBKR_SESSION_CALENDAR_UNVERIFIED")
    closed = _enter(later + timedelta(seconds=1), session="CLOSED")
    assert (closed["admitted"], closed["reason"]) == (False, "SESSION_CLOSED_NO_IBKR_ROUTE")
    assert transport.submitted == []
    assert sub.heartbeat_synthetic_supervisor(now_utc=later) is not None
    # Healthy calendars admit it, and one decision (two day lookups) both qualifies and routes it.
    with pytest.MonkeyPatch.context() as mp:
        calls = _fail_calendar_once(mp, on_call=3)
        admitted = _enter(later + timedelta(seconds=1), client_order_id="cid-tg-late")
    assert (admitted["admitted"], admitted["venue"], len(calls)) == (True, "EARLY", 2)
    assert len(transport.submitted) == 1

    # Late fills on canceled entries are re-armed, or refused, by reconcile's single decision: the
    # healthy pass never reaches a third day lookup, and a fault leaves every share uncovered.
    second = _enter(later + timedelta(seconds=2), symbol="AMD", client_order_id="cid-tg-late-2")
    assert second["admitted"] is True
    for cid in ("cid-tg-late", "cid-tg-late-2"):
        sub.handle_order_event(
            {"client_order_id": cid, "status": "CANCELED", "ts_utc": later.isoformat()}
        )
    assert sub._armed_protections == {}
    positions: list[dict[str, Any]] = []
    for cid, symbol, on_call in (("cid-tg-late", "NVDA", 3), ("cid-tg-late-2", "AMD", 2)):
        positions.append({"symbol": symbol, "qty": -1})
        with pytest.MonkeyPatch.context() as mp:
            calls = _fail_calendar_once(mp, on_call=on_call)
            late = sub.reconcile_broker_state(
                open_orders=[],
                all_orders=[{"client_order_id": cid, "status": "CANCELED", "filled_qty": 1}],
                executions=[],
                positions=positions,
                now_utc=later + timedelta(seconds=on_call),
            )
        healthy = on_call > 2
        assert len(calls) == 2
        assert late["synthetic_exit_route_verified"] is healthy
        assert late["unprotected_shares_count"] == (0 if healthy else len(positions))
        assert (symbol in sub._armed_protections) is healthy
    assert sub.counters["late_fill_protections_rearmed"] == 1
    assert sub._late_fill_faults[-1]["flatten_reason"] == "IBKR_SESSION_CALENDAR_UNVERIFIED"
    assert len(transport.submitted) == 2


def test_r2_p1_ibkr_synthetic_stop_rolls_from_early_into_overnight_smart(tmp_path: Path) -> None:
    """P1 #7: Synthetic stop armed in EARLY (20:30 ET) rolls cleanly into OVERNIGHT (21:05 ET)."""
    mon_2030_et = datetime(2026, 12, 8, 1, 30, tzinfo=UTC)  # Mon 20:30 ET -> EARLY
    mon_2105_et = datetime(2026, 12, 8, 2, 5, tzinfo=UTC)  # Mon 21:05 ET -> OVERNIGHT
    tue_0355_et = datetime(2026, 12, 8, 8, 55, tzinfo=UTC)  # Tue 03:55 ET -> CLOSED pause

    adapter = IbkrPaperAdapter(tmp_path, port=4002, client_id=202)
    transport = _StubIbkrTransport()
    adapter.attach_native_submitter(account_id=_du_test_account("9988776"), transport=transport)
    assert adapter.submitter is not None
    adapter.write_status(
        gateway_ready=True, equity=200_000.0, tcp_reachable=True, now_utc=mon_2030_et
    )
    adapter.submitter.early_permission_verified = True
    adapter.submitter.synthetic_supervisor_armed = True
    assert adapter.submitter.heartbeat_synthetic_supervisor(now_utc=mon_2030_et) is not None

    entry = adapter.submit_guarded_entry(
        symbol="NVDA",
        side="SHORT",
        ref_price=Decimal("140.00"),
        session="EARLY",
        now_utc=mon_2030_et,
        client_order_id="cid-early-entry-roll",
    )
    assert entry["admitted"] is True
    assert entry["session"] == "EARLY"
    assert entry["venue"] == "EARLY"

    # Reconcile filled position so synthetic stop is actively covering the short.
    transport.executions.append(
        {
            "exec_id": "EXEC-ROLL-1",
            "client_order_id": "cid-early-entry-roll",
            "venue_order_id": entry["broker_order_id"],
            "symbol": "NVDA",
            "side": "SHORT",
            "filled_qty": entry["qty"],
            "fill_price": 140.0,
            "session": "EARLY",
            "exec_time_utc": mon_2030_et.isoformat(),
        }
    )
    transport.positions.append({"symbol": "NVDA", "qty": -entry["qty"]})
    adapter.reconcile_broker_state(now_utc=mon_2030_et)

    breach_px = Decimal(str(entry["stop_price"])) + Decimal("0.50")

    # During 03:55 ET daily transition pause, session=None fails closed AND route_ok is False.
    closed_exit = adapter.trigger_synthetic_protective_exit(
        symbol="NVDA",
        mark_price=breach_px,
        session=None,
        now_utc=tue_0355_et,
        client_order_id="cid-closed-pause-exit",
    )
    assert closed_exit["admitted"] is False
    assert closed_exit["triggered"] is True
    assert adapter.submitter.unprotected_shares_count == entry["qty"]

    # At 21:05 ET (OVERNIGHT), session=None rolls seamlessly from EARLY into OVERNIGHT SMART!
    rolled_exit = adapter.trigger_synthetic_protective_exit(
        symbol="NVDA",
        mark_price=breach_px,
        session=None,
        now_utc=mon_2105_et,
        client_order_id="cid-early-to-ovn-exit",
    )
    assert rolled_exit["admitted"] is True
    assert rolled_exit["triggered"] is True
    assert rolled_exit["session"] == "OVERNIGHT"
    assert rolled_exit["venue"] == "SMART"
    assert rolled_exit["outside_rth"] is True
    assert rolled_exit["omit_outside_rth"] is False
    assert any('"outsideRth":true' in t for t in rolled_exit["tags"])
    assert rolled_exit["synthetic_exit_route_verified"] is True
    assert rolled_exit["unprotected_shares_count"] == 0

    # #657 Part B: a transient calendar fault never routes an order or certifies protection.
    _check_calendar_fault_refuses_synthetic_exit(tmp_path / "calendar_fault_exit")
    _check_calendar_fault_refuses_entry_beside_native_stop(tmp_path / "calendar_fault_entry")


def test_r3_p1_strict_ledger_malformed_expiry_cycle_guard_and_repeg_freshness(
    tmp_path: Path,
) -> None:
    """R3 P1 #1–#4: evidence_dir + fresh NBBO, exact Decimal -10%, malformed expiry, strict JSON."""
    now_rth = datetime(2026, 12, 7, 15, 0, tzinfo=UTC)  # Mon 10:00 ET RTH
    t1 = date(2026, 12, 8)

    # 1. Exact Decimal -10.0% check (90.0 / 100.0) without IEEE-754 drift when bars are empty.
    st_exact = evaluate_ssr_rule201_state(
        [], "RTH", 100.0, -9.999999999999998, now_utc=now_rth, current_price=90.0
    )
    assert st_exact["ssr_active"] is True
    assert st_exact["ssr_triggered_today"] is True

    # 2. Malformed expiry fails closed unconditionally even without ssr_active bool;
    #    2-hop _source_row cycle terminates; valid expired outer row skips stale _source_row.
    assert is_row_ssr_active({"ssr_active_until_date": "bad-date"}, symbol="AAPL", now_utc=now_rth)
    assert is_row_ssr_active(
        {"ssr_active_until_date": "2026-12-16GARBAGE"}, symbol="AAPL", now_utc=now_rth
    )
    row_a: dict[str, Any] = {"symbol": "AAPL"}
    row_b: dict[str, Any] = {"symbol": "AAPL", "_source_row": row_a}
    row_a["_source_row"] = row_b
    assert not is_row_ssr_active(row_a, symbol="AAPL", now_utc=now_rth)

    dec9 = datetime(2026, 12, 9, 15, 0, tzinfo=UTC)
    outer_expired = {
        "ssr_active_until_date": "2026-12-08",
        "_source_row": {"ssr_active": True},
    }
    assert not is_row_ssr_active(outer_expired, symbol="AAPL", now_utc=dec9)
    assert is_row_ssr_active(
        outer_expired,
        symbol="AAPL",
        ssr_active_until_by_symbol={"AAPL": "2026-12-10"},
        now_utc=dec9,
    )

    # 3. Strict corrupt-ledger parsing rejects duplicate keys, case duplicates, empty keys, garbage.
    bad_payloads = [
        '{"symbols": {"AAPL": "2026-12-16", "AAPL": "2026-12-01"}}',
        '{"symbols": {"aapl": "2026-12-16", "AAPL": "2026-12-16"}}',
        '{"symbols": {"": "2026-12-16"}}',
        '{"symbols": {"MSFT": "2026-12-16GARBAGE"}}',
        (
            '{"symbols": {"AAPL": "2026-12-16", "AAPL": "2026-12-01", '
            '"": "2026-12-16", "MSFT": "2026-12-16GARBAGE"}}'
        ),
    ]
    for idx, raw_json in enumerate(bad_payloads):
        bad_file = tmp_path / f"bad_ssr_{idx}.json"
        bad_file.write_text(raw_json, encoding="utf-8")
        with pytest.raises(SsrStateCorruptError):
            load_persisted_ssr_active_map(bad_file, as_of_date=t1)

    # 4. reconcile_pending_entry_repeg reads shared evidence_dir (distinct from lane.manifest_dir)
    #    AND fails closed when quote.timestamp is stale (> 5s old).
    live_dir = tmp_path / "live_lane_dir"
    shared_ev_dir = tmp_path / "shared_evidence_dir"
    live_dir.mkdir()
    shared_ev_dir.mkdir()
    save_persisted_ssr_active_map(
        shared_ev_dir / DEFAULT_SSR_STATE_FILENAME, {"NVDA": t1}, as_of_date=date(2026, 12, 7)
    )

    class _MiniBroker:
        def __init__(self) -> None:
            self.replaced: list[Any] = []

        def get_order_by_id(self, order_id: str) -> Any:
            return SimpleNamespace(
                id=order_id, symbol="NVDA", status="new", replaced_by=None, filled_qty="0"
            )

        def replace_order_by_id(self, order_id: str, req: Any) -> Any:
            self.replaced.append((order_id, req))
            return SimpleNamespace(id=f"{order_id}-rep", client_order_id="cid-rep")

    class _StaleQuoteData:
        def get_stock_latest_quote(self, _req: Any) -> dict[str, Any]:
            # Quote price is 95.00 (which would allow target 95.80 > 95.01 if trusted!),
            # but timestamp is 30 seconds stale -> must fail closed!
            return {
                "NVDA": SimpleNamespace(
                    bid_price=95.00,
                    ask_price=95.02,
                    timestamp=now_rth - timedelta(seconds=30),
                )
            }

    broker = _MiniBroker()
    lane = AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=broker,
        symbol_lock=CrossLaneSymbolLock(),
        manifest_dir=live_dir,
        start_equity=Decimal("100000"),
    )
    repeg = PendingEntryRepeg(
        lane=lane,
        symbol="NVDA",
        side="SHORT",
        client_order_id="cid-live-ev-1",
        broker_order_id="ord-live-ev-1",
        session="RTH",
        initial_limit_price=Decimal("96.05"),
        current_limit_price=Decimal("96.05"),
        hard_limit_price=Decimal("95.80"),
        max_repegs=1,
        cadence_secs=0.0,
        last_repeg_mono=0.0,
        ssr_active=False,  # Deliberately False; must be discovered via shared evidence_dir!
    )
    outcome = reconcile_pending_entry_repeg(
        repeg,
        data=_StaleQuoteData(),
        feed=DataFeed.SIP,
        now_mono=10.0,
        now_s=now_rth.timestamp(),
        now_utc=now_rth,
        evidence_dir=shared_ev_dir,
    )
    assert outcome == "REG_SHO_201_SSR_REJECT_AT_OR_BELOW_NBB"
    assert len(broker.replaced) == 0
    assert lane.counters.get("ssr_short_entry_blocks") == 1

    # 5. R4 P1 #1: Missing quote.timestamp under active SSR fails closed (even at $95 bid);
    #    fresh quote.timestamp with passive limit strictly above NBB ($95.80 > $95.01) admits!
    class _MissingTsQuoteData:
        def get_stock_latest_quote(self, _req: Any) -> dict[str, Any]:
            return {"NVDA": SimpleNamespace(bid_price=95.00, ask_price=95.02)}

    class _FreshQuoteData:
        def get_stock_latest_quote(self, _req: Any) -> dict[str, Any]:
            return {
                "NVDA": SimpleNamespace(
                    bid_price=95.00,
                    ask_price=95.02,
                    timestamp=now_rth - timedelta(seconds=1),
                )
            }

    outcome_missing_ts = reconcile_pending_entry_repeg(
        repeg,
        data=_MissingTsQuoteData(),
        feed=DataFeed.SIP,
        now_mono=20.0,
        now_s=now_rth.timestamp(),
        now_utc=now_rth,
        evidence_dir=shared_ev_dir,
    )
    assert outcome_missing_ts == "REG_SHO_201_SSR_REJECT_AT_OR_BELOW_NBB"
    assert len(broker.replaced) == 0

    outcome_fresh_passive = reconcile_pending_entry_repeg(
        repeg,
        data=_FreshQuoteData(),
        feed=DataFeed.SIP,
        now_mono=30.0,
        now_s=now_rth.timestamp(),
        now_utc=now_rth,
        evidence_dir=shared_ev_dir,
    )
    assert outcome_fresh_passive == "REPEGGED"
    assert len(broker.replaced) == 1

    # 6. R4 P1 #2: _merge_ssr_until_value never truncates [:10] or lets valid date overwrite
    #    a malformed fail-closed entry; non-string values escalate to CORRUPT.
    merged_bad = _merge_ssr_until_value(None, "2026-12-01bad", treat_empty_as_corrupt=True)
    assert merged_bad == "2026-12-01bad"
    assert is_row_ssr_active(
        None, symbol="NVDA", ssr_active_until_by_symbol={"NVDA": merged_bad}, now_utc=now_rth
    )
    assert (
        _merge_ssr_until_value(merged_bad, "2026-12-01", treat_empty_as_corrupt=True)
        == "2026-12-01bad"
    )
    assert (
        _merge_ssr_until_value("2026-12-01", "2026-12-01bad", treat_empty_as_corrupt=True)
        == "2026-12-01bad"
    )
    assert _merge_ssr_until_value(None, 12345, treat_empty_as_corrupt=True) == "CORRUPT"
    assert _merge_ssr_until_value(None, "", treat_empty_as_corrupt=True) == "CORRUPT"

    # 7. R5 P1: Explicit "ssr_active_symbols": null / non-mapping fails closed in BOTH
    #    run_execution manifest collection AND _lookup_mover_ssr_active, while absent key stays ok.
    assert _collect_manifest_ssr_active_symbols({"entries": []}, persisted_ssr_map={}) == (
        {},
        False,
    )
    assert _collect_manifest_ssr_active_symbols(
        {"ssr_active_symbols": None}, persisted_ssr_map={}
    ) == ({}, True)
    assert _collect_manifest_ssr_active_symbols(
        {"ssr_active_symbols": ["NVDA"]}, persisted_ssr_map={}
    ) == ({}, True)
    assert _collect_manifest_ssr_active_symbols(
        {"ssr_active_symbols": {"NVDA": "2026-12-01bad"}}, persisted_ssr_map={}
    ) == ({"NVDA": "2026-12-01bad"}, False)

    movers_dir = tmp_path / "r5_movers_check"
    movers_dir.mkdir()
    m_path = movers_dir / "live_whole_market_movers_manifest.json"
    # Absent ssr_active_symbols key -> backward-compatible False.
    m_path.write_text(json.dumps({"entries": []}), encoding="utf-8")
    assert not _lookup_mover_ssr_active(movers_dir, "NVDA", now_utc=now_rth)
    # Explicit null / non-mapping / per-symbol null -> fail closed True.
    for bad_manifest in (
        {"ssr_active_symbols": None, "entries": []},
        {"ssr_active_symbols": ["NVDA"], "entries": []},
        {"ssr_active_symbols": {"NVDA": None}, "entries": []},
        {"ssr_active_symbols": {"": "2026-12-08"}, "entries": []},
    ):
        m_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
        assert _lookup_mover_ssr_active(movers_dir, "NVDA", now_utc=now_rth) is True
