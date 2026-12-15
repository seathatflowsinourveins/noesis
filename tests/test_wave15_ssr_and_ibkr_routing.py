"""Wave 15 regression tests: SEC Reg SHO Rule 201 SSR T->T+1 parity & IBKR post-Dec-6 SMART."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from nautilus_trader import model as nm

from tier0_sota.live import ibkr_submitter
from tier0_sota.live.execution import (
    PendingReverseCandidate,
    _lookup_mover_ssr_active,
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
