"""Tests for ADR-0036 FINRA 4210 margin affordability, RTH pyramiding & 15:50 ET Reg-T trim."""

from __future__ import annotations

import hashlib
import json
import pathlib
import warnings
from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest import mock
from uuid import uuid4

import pytest
from alpaca.data.enums import DataFeed
from alpaca.trading.enums import AccountStatus, AssetExchange
from alpaca.trading.models import Asset, TradeAccount
from tests.alpaca_sim import FaultInjectingAlpacaSim

from tier0_sota import conviction as conv
from tier0_sota import risk as rk
from tier0_sota.engine import LIVE_TIERED_VENUE_ID
from tier0_sota.live import execution, runner
from tier0_sota.live import merit as live_merit
from tier0_sota.live import paper_farm as pf

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"


def _make_trade_account(
    *,
    equity: str = "100000",
    last_equity: str = "100000",
    buying_power: str = "400000",
    effective_buying_power: str = "400000",
    regt_buying_power: str = "200000",
    non_marginable_buying_power: str = "100000",
    multiplier: str = "4",
    daytrading_buying_power: str | None = None,
) -> TradeAccount:
    return TradeAccount(
        id=uuid4(),
        account_number="ALPACA_TEST_001",
        status=AccountStatus.ACTIVE,
        equity=equity,
        last_equity=last_equity,
        buying_power=buying_power,
        effective_buying_power=effective_buying_power,
        regt_buying_power=regt_buying_power,
        non_marginable_buying_power=non_marginable_buying_power,
        multiplier=multiplier,
        initial_margin="0",
        maintenance_margin="0",
        sma=equity,
        daytrading_buying_power=daytrading_buying_power,
        pattern_day_trader=None,
        daytrade_count=None,
    )


def _make_asset(
    symbol: str,
    *,
    marginable: bool = True,
    shortable: bool = True,
    margin_requirement_long: str | None = None,
    margin_requirement_short: str | None = None,
    maintenance_margin_requirement: float | None = None,
    exchange: AssetExchange = AssetExchange.NASDAQ,
) -> Asset:
    return Asset.model_validate(
        {
            "id": str(uuid4()),
            "class": "us_equity",
            "exchange": exchange.value,
            "symbol": symbol,
            "status": "active",
            "tradable": True,
            "marginable": marginable,
            "shortable": shortable,
            "fractionable": True,
            "margin_requirement_long": margin_requirement_long,
            "margin_requirement_short": margin_requirement_short,
            "maintenance_margin_requirement": maintenance_margin_requirement,
        }
    )


def _make_pyramid_input(**overrides: Any) -> conv.HouseMoneyPyramidInput:
    base: dict[str, Any] = {
        "symbol": "SOXX",
        "side": "LONG",
        "session": "RTH",
        "equity_usd": Decimal("100000"),
        "start_equity_usd": Decimal("100000"),
        "existing_qty": 1000,
        "avg_entry_price": Decimal("100.00"),
        "current_price": Decimal("102.00"),
        "current_stop_price": Decimal("100.20"),
        "current_lock_tier": 1,
        "unprotected_shares_count": 0,
        "already_realized_pnl_usd": Decimal("0"),
        "macro_regime": 1,
        "crash_detected": False,
        "stress_vix_level": Decimal("16.0"),
        "research_conviction_score": Decimal("85.00"),
        "target_vol_annual": Decimal("0.20"),
        "realized_vol_annual": Decimal("0.15"),
        "natr_pct": Decimal("0.0120"),
        "spread_bps": Decimal("3.0"),
        "minute_of_day_et": 11 * 60,
        "is_leveraged_or_inverse": False,
        "tranche_risk_per_trade_pct": Decimal("0.0050"),
        "tranche_max_notional_pct": Decimal("1.00"),
        "max_cumulative_notional_mult": conv.DEFAULT_RTH_INTRADAY_MAX_MULT,
    }
    base.update(overrides)
    return conv.HouseMoneyPyramidInput.model_validate(base)


def _leave_exit_tokens_for_the_trim(lane: pf.AlpacaPaperLane, now_ts: float, tokens: int) -> None:
    """Leave the trim exactly ``tokens`` exit tokens to decide with.

    Item 835: the trim's pair of lists is counted. It takes two read slots, so a trim starts
    only on a lane that has them, and a lane filled to its last ``tokens`` slots is not read
    at all. The lane gets a budget whose exit reserve is ``tokens`` slots, used up to its
    last two read slots: the pair takes those two and the trim then decides with ``tokens``
    exit tokens, as these tests had it when the pair took no slot.
    """
    assert 1 <= tokens <= 3
    lane.rate_budget = rk.ProtectiveExitRateBudget(max_rpm=tokens * 10)
    assert lane.rate_budget.exit_reserve_rpm == tokens
    for _ in range(lane.rate_budget.max_rpm - tokens - 2):
        assert lane.rate_budget.try_consume(now_ts, is_exit=False) is True
    assert execution.unused_entry_modify_rpm_headroom(lane, now_s=now_ts) == 2


def _refill_trim_budget(lane: pf.AlpacaPaperLane) -> None:
    """Start a fresh window without refunding a single slot on the spent budget."""
    spent = lane.rate_budget
    before = tuple(spent._timestamps)
    lane.rate_budget = rk.ProtectiveExitRateBudget(spent.max_rpm, spent.exit_reserve_fraction)
    assert before and tuple(spent._timestamps) == before


def test_risk_kernel_sha256_untouched_by_adr0036() -> None:
    """ADR-0036 Option A leaves src/tier0_sota/risk.py byte-identical."""
    risk_path = REPO_ROOT / "src" / "tier0_sota" / "risk.py"
    digest = hashlib.sha256(risk_path.read_bytes()).hexdigest()
    assert digest == EXPECTED_RISK_SHA256
    assert conv.RISK_KERNEL_SHA256 == EXPECTED_RISK_SHA256


def test_finra_4210_and_alpaca_soxl_4x_refused_fail_closed() -> None:
    """FINRA 4210 floors & 2026 Alpaca models refuse 4x SOXL while sizing 1x leaders."""
    # Post-2026-07-06 Alpaca TradeAccount has daytrading_buying_power=None.
    acct = _make_trade_account(daytrading_buying_power=None)
    snap = conv.extract_broker_margin_snapshot(acct)
    assert snap is not None
    assert snap.equity_usd == Decimal("100000")
    assert snap.effective_buying_power_usd == Decimal("400000")
    assert snap.regt_buying_power_usd == Decimal("200000")
    assert snap.multiplier == Decimal("4")
    assert snap.intraday_margin_active is True

    # Minimal unit-test account stub lacking buying-power fields yields None cleanly.
    assert conv.extract_broker_margin_snapshot(SimpleNamespace(equity="100000")) is None

    # SOXL with 75%, 100%, and stale 25% MMR (clamped up to FINRA 75% floor).
    soxl_75 = _make_asset("SOXL", margin_requirement_long="75", exchange=AssetExchange.AMEX)
    pol_75 = conv.extract_asset_margin_policy(soxl_75, side="LONG")
    assert pol_75.is_leveraged_or_inverse is True
    assert pol_75.etf_leverage_factor == Decimal("3.0")
    assert pol_75.finra_floor_mmr == Decimal("0.75")
    assert pol_75.effective_mmr == Decimal("0.75")
    assert pol_75.max_asset_notional_mult == Decimal("1.3333")
    assert pol_75.cash_only is False

    soxl_stale_25 = _make_asset("SOXL", margin_requirement_long="25", exchange=AssetExchange.AMEX)
    pol_stale = conv.extract_asset_margin_policy(soxl_stale_25, side="LONG")
    assert pol_stale.effective_mmr == Decimal("0.75")
    assert pol_stale.max_asset_notional_mult == Decimal("1.3333")

    soxl_100 = _make_asset("SOXL", margin_requirement_long="100", exchange=AssetExchange.AMEX)
    pol_100 = conv.extract_asset_margin_policy(soxl_100, side="LONG")
    assert pol_100.effective_mmr == Decimal("1.00")
    assert pol_100.max_asset_notional_mult == Decimal("1.0000")
    assert pol_100.cash_only is True

    # SOXS short with stale 25% clamped up to FINRA 90% floor (3 * 0.30).
    soxs_stale = _make_asset(
        "SOXS",
        margin_requirement_long="25",
        margin_requirement_short="25",
        exchange=AssetExchange.AMEX,
    )
    pol_soxs_short = conv.extract_asset_margin_policy(soxs_stale, side="SHORT")
    assert pol_soxs_short.is_leveraged_or_inverse is True
    assert pol_soxs_short.finra_floor_mmr == Decimal("0.90")
    assert pol_soxs_short.effective_mmr == Decimal("0.90")
    assert pol_soxs_short.max_asset_notional_mult == Decimal("1.1111")

    # Attempt 4x notional on SOXL ($400k = 8000 shares @ $50) -> strictly refused!
    soxl_price = Decimal("50.00")
    req_4x_qty = 8000

    dec_capped = conv.evaluate_broker_margin_affordability(
        snapshot=snap,
        asset_policy=pol_75,
        session="RTH",
        entry_price=soxl_price,
        requested_qty=req_4x_qty,
        disallow_leveraged_etf_margin=True,
    )
    assert dec_capped.allowed is False
    assert dec_capped.effective_notional_mult_cap == Decimal("1.00")
    assert dec_capped.max_affordable_qty == 2000
    assert dec_capped.capped_qty == 2000
    assert dec_capped.reason == "LEVERAGED_ETF_MARGIN_CAPPED"

    dec_finra = conv.evaluate_broker_margin_affordability(
        snapshot=snap,
        asset_policy=pol_stale,
        session="RTH",
        entry_price=soxl_price,
        requested_qty=req_4x_qty,
        disallow_leveraged_etf_margin=False,
    )
    assert dec_finra.allowed is False
    assert dec_finra.effective_notional_mult_cap == Decimal("1.3333")
    assert dec_finra.max_affordable_qty == 2666
    assert dec_finra.capped_qty == 2666

    dec_cash = conv.evaluate_broker_margin_affordability(
        snapshot=snap,
        asset_policy=pol_100,
        session="RTH",
        entry_price=soxl_price,
        requested_qty=req_4x_qty,
        disallow_leveraged_etf_margin=False,
    )
    assert dec_cash.allowed is False
    assert dec_cash.effective_notional_mult_cap == Decimal("1.00")
    assert dec_cash.max_affordable_qty == 2000
    assert dec_cash.reason == "NON_MARGINABLE_CASH_ONLY_CAP"

    # 1x SOXX/NVDA with 25% MMR permits up to 4.00x in RTH, <= 2.00x off-hours, 0 in CLOSED.
    for sym in ("SOXX", "NVDA"):
        asset_1x = _make_asset(sym, margin_requirement_long="25")
        pol_1x = conv.extract_asset_margin_policy(asset_1x, side="LONG")
        assert pol_1x.is_leveraged_or_inverse is False
        assert pol_1x.effective_mmr == Decimal("0.25")
        assert pol_1x.max_asset_notional_mult == Decimal("4.0000")

        rth_4x = conv.evaluate_broker_margin_affordability(
            snapshot=snap,
            asset_policy=pol_1x,
            session="RTH",
            entry_price=Decimal("100.00"),
            requested_qty=4000,
        )
        assert rth_4x.allowed is True
        assert rth_4x.max_affordable_qty == 4000
        assert rth_4x.reason == "OK"

        for ext_session in ("PRE_MARKET", "AFTER_HOURS", "OVERNIGHT"):
            ext_over = conv.evaluate_broker_margin_affordability(
                snapshot=snap,
                asset_policy=pol_1x,
                session=ext_session,
                entry_price=Decimal("100.00"),
                requested_qty=2500,
            )
            assert ext_over.allowed is False
            assert ext_over.effective_notional_mult_cap <= Decimal("2.00")
            assert ext_over.max_affordable_qty == 2000
            assert ext_over.capped_qty == 2000
            assert ext_over.reason == "EXTENDED_HOURS_REGT_CAP"

        closed_dec = conv.evaluate_broker_margin_affordability(
            snapshot=snap,
            asset_policy=pol_1x,
            session="CLOSED",
            entry_price=Decimal("100.00"),
            requested_qty=100,
        )
        assert closed_dec.allowed is False
        assert closed_dec.max_affordable_qty == 0
        assert closed_dec.capped_qty == 0
        assert closed_dec.reason == "SESSION_CLOSED"


def test_rth_house_money_pyramid_tranches_and_pooled_fuse_proof() -> None:
    """RTH house-money Tranche 2/3 scaling respects -1.50% fuse, BE+fee & EOD trim flags."""
    snap = conv.extract_broker_margin_snapshot(_make_trade_account())
    assert snap is not None
    nvda_policy = conv.extract_asset_margin_policy(
        _make_asset("NVDA", margin_requirement_long="25"), side="LONG"
    )

    # Tranche 2 (+1R / BE+fee locked) on SOXX.
    t2 = conv.evaluate_house_money_pyramid_tranche(
        _make_pyramid_input(
            symbol="SOXX",
            existing_qty=1000,
            avg_entry_price=Decimal("100.00"),
            current_price=Decimal("102.00"),
            current_stop_price=Decimal("100.20"),
            current_lock_tier=1,
        )
    )
    assert t2.allowed is True
    assert t2.add_qty >= 1
    assert t2.total_qty_after == 1000 + t2.add_qty
    assert t2.worst_case_account_drawdown_pct <= rk.DAILY_DRAWDOWN_BREAKER_PCT
    assert t2.unprotected_shares_count == 0
    assert t2.pooled_stop_price >= Decimal("100.20")

    # Tranche 3 (+2R locked) on NVDA pushing cumulative notional > 2.00x triggers EOD trim flag.
    t3 = conv.evaluate_house_money_pyramid_tranche(
        _make_pyramid_input(
            symbol="NVDA",
            existing_qty=2000,
            avg_entry_price=Decimal("100.00"),
            current_price=Decimal("105.00"),
            current_stop_price=Decimal("103.50"),
            current_lock_tier=2,
        ),
        margin_snapshot=snap,
        asset_policy=nvda_policy,
    )
    assert t3.allowed is True
    assert t3.add_qty >= 1
    assert t3.cumulative_notional_mult > Decimal("2.00")
    assert t3.cumulative_notional_mult <= Decimal("4.00")
    assert t3.requires_eod_regt_trim is True
    assert t3.worst_case_account_drawdown_pct <= rk.DAILY_DRAWDOWN_BREAKER_PCT
    assert t3.unprotected_shares_count == 0

    # Pooled fuse bounding: with realized loss consuming part of the 1.50% fuse and tight lock,
    # add_qty is mathematically clamped so total drawdown <= 1.50%.
    bounded = conv.evaluate_house_money_pyramid_tranche(
        _make_pyramid_input(
            symbol="NVDA",
            existing_qty=500,
            avg_entry_price=Decimal("100.00"),
            current_price=Decimal("101.00"),
            current_stop_price=Decimal("100.12"),
            current_lock_tier=1,
            already_realized_pnl_usd=Decimal("-1000.00"),
            tranche_risk_per_trade_pct=Decimal("0.0150"),
        ),
        margin_snapshot=snap,
        asset_policy=nvda_policy,
    )
    assert bounded.worst_case_account_drawdown_pct <= rk.DAILY_DRAWDOWN_BREAKER_PCT
    assert (Decimal("1000.00") + bounded.worst_case_pooled_loss_usd) / Decimal(
        "100000"
    ) <= rk.DAILY_DRAWDOWN_BREAKER_PCT

    # Strict rejections across every fail-closed gate:
    # 1. SOXL (both explicit flag and verified proxy registry detection)
    assert (
        conv.evaluate_house_money_pyramid_tranche(
            _make_pyramid_input(symbol="SOXX", is_leveraged_or_inverse=True)
        ).blocked_reason
        == "LEVERAGED_ETF_PYRAMID_FORBIDDEN"
    )
    assert (
        conv.evaluate_house_money_pyramid_tranche(
            _make_pyramid_input(symbol="SOXL", is_leveraged_or_inverse=False)
        ).blocked_reason
        == "LEVERAGED_ETF_PYRAMID_FORBIDDEN"
    )
    # 2. Non-RTH sessions
    for non_rth in ("PRE_MARKET", "AFTER_HOURS", "OVERNIGHT", "CLOSED"):
        res_sess = conv.evaluate_house_money_pyramid_tranche(_make_pyramid_input(session=non_rth))
        assert res_sess.allowed is False
        assert res_sess.blocked_reason == "RTH_ONLY_FOR_PYRAMID"
    # 3. lock_tier < 1
    assert (
        conv.evaluate_house_money_pyramid_tranche(
            _make_pyramid_input(current_lock_tier=0)
        ).blocked_reason
        == "PROFIT_LOCK_TIER_NOT_EARNED"
    )
    # 4. Existing stop below BE + fee_buffer_pct (100.00 * 1.0010 = 100.10)
    assert (
        conv.evaluate_house_money_pyramid_tranche(
            _make_pyramid_input(current_stop_price=Decimal("100.05"))
        ).blocked_reason
        == "EXISTING_STOP_BELOW_BREAKEVEN_PLUS_FEE"
    )
    # 5. VIX >= 25
    assert (
        conv.evaluate_house_money_pyramid_tranche(
            _make_pyramid_input(stress_vix_level=Decimal("25.0"))
        ).blocked_reason
        == "REGIME_OR_STRESS_VETO"
    )
    # 6. macro_regime != 1 for LONG
    for bad_regime in (0, -1):
        assert (
            conv.evaluate_house_money_pyramid_tranche(
                _make_pyramid_input(macro_regime=bad_regime)
            ).blocked_reason
            == "REGIME_OR_STRESS_VETO"
        )
    # 7. spread_bps > 6
    assert (
        conv.evaluate_house_money_pyramid_tranche(
            _make_pyramid_input(spread_bps=Decimal("6.1"))
        ).blocked_reason
        == "SPREAD_ABOVE_ULTRA_LIQUID_LIMIT"
    )
    # 8. minute_of_day_et >= 950 (15:50 ET)
    assert (
        conv.evaluate_house_money_pyramid_tranche(
            _make_pyramid_input(minute_of_day_et=950)
        ).blocked_reason
        == "EOD_REGT_TRIM_WINDOW_NO_NEW_PYRAMID"
    )
    # 9. Tripped DailyDrawdownBreaker
    breaker = rk.DailyDrawdownBreaker(start_equity=Decimal("100000"))
    breaker.update(realized_pnl=Decimal("-1500"), unrealized_pnl=Decimal("0"))
    assert (
        conv.evaluate_house_money_pyramid_tranche(
            _make_pyramid_input(), drawdown_breaker=breaker
        ).blocked_reason
        == "DAILY_DRAWDOWN_FUSE_TRIPPED"
    )
    # 10. Exhausted ProtectiveExitRateBudget (max_rpm=10, reserve=1 -> 9 allowed, 10th blocked)
    budget = rk.ProtectiveExitRateBudget(max_rpm=10)
    for idx in range(9):
        assert budget.try_consume(float(idx) * 0.1, is_exit=False) is True
    assert (
        conv.evaluate_house_money_pyramid_tranche(
            _make_pyramid_input(), rate_budget=budget, now_s=2.0
        ).blocked_reason
        == "PROTECTIVE_EXIT_RATE_RESERVE_ONLY"
    )


def test_eod_1550_regt_trim_planner_ceiling_precision() -> None:
    """15:50 ET Reg-T trim uses ROUND_CEILING so remaining notional <= overnight cap."""
    snap = conv.extract_broker_margin_snapshot(_make_trade_account(equity="100000"))
    assert snap is not None
    soxx_policy = conv.extract_asset_margin_policy(
        _make_asset("SOXX", margin_requirement_long="25"), side="LONG"
    )
    soxl_policy = conv.extract_asset_margin_policy(
        _make_asset("SOXL", margin_requirement_long="75", exchange=AssetExchange.AMEX), side="LONG"
    )

    # 1. Before 15:50 ET (minute 949) -> no trim even at 3.56x notional.
    before_close = conv.plan_eod_regt_trim(
        symbol="SOXX",
        side="LONG",
        current_qty=2600,
        mark_price=Decimal("137.00"),
        snapshot=snap,
        asset_policy=soxx_policy,
        minute_of_day_et=949,
    )
    assert before_close.trim_required is False
    assert before_close.trim_qty == 0
    assert before_close.remaining_qty == 2600

    # 2. Already <= 2.0x at 15:50 ET -> no trim.
    within_regt = conv.plan_eod_regt_trim(
        symbol="SOXX",
        side="LONG",
        current_qty=1400,
        mark_price=Decimal("137.00"),
        snapshot=snap,
        asset_policy=soxx_policy,
        minute_of_day_et=950,
    )
    assert within_regt.trim_required is False
    assert within_regt.trim_qty == 0

    # 3. 3.562x SOXX at 15:50 ET ($356,200 / $137 -> excess $156,200 / $137 = 1140.1459...)
    #    ROUND_CEILING must trim 1141 shares so remaining_notional_usd ($199,883) <= $200,000!
    trim_35x = conv.plan_eod_regt_trim(
        symbol="SOXX",
        side="LONG",
        current_qty=2600,
        mark_price=Decimal("137.00"),
        snapshot=snap,
        asset_policy=soxx_policy,
        minute_of_day_et=950,
    )
    assert trim_35x.trim_required is True
    assert trim_35x.trim_qty == 1141
    assert trim_35x.remaining_qty == 1459
    assert trim_35x.remaining_notional_usd <= trim_35x.regt_overnight_notional_cap_usd
    assert trim_35x.unprotected_shares_count == 0

    # 4. 4.00x NVDA at 15:50 ET ($400,000 @ $133.33 -> 3000 shares, $399,990) trims <= $200,000.
    nvda_policy = conv.extract_asset_margin_policy(
        _make_asset("NVDA", margin_requirement_long="25"), side="LONG"
    )
    trim_4x = conv.plan_eod_regt_trim(
        symbol="NVDA",
        side="LONG",
        current_qty=3000,
        mark_price=Decimal("133.33"),
        snapshot=snap,
        asset_policy=nvda_policy,
        minute_of_day_et=950,
    )
    assert trim_4x.trim_required is True
    assert trim_4x.remaining_notional_usd <= trim_4x.regt_overnight_notional_cap_usd
    # One fewer trimmed share would breach the overnight cap, proving ceiling precision.
    assert (
        Decimal(trim_4x.remaining_qty + 1) * Decimal("133.33")
        > trim_4x.regt_overnight_notional_cap_usd
    )

    # 5. SOXL enforces 1.00x overnight cap even if broker asset MMR was 75% (1.3333x).
    trim_soxl = conv.plan_eod_regt_trim(
        symbol="SOXL",
        side="LONG",
        current_qty=2400,
        mark_price=Decimal("50.00"),
        snapshot=snap,
        asset_policy=soxl_policy,
        minute_of_day_et=950,
    )
    assert trim_soxl.regt_overnight_notional_cap_usd == Decimal("100000.00")
    assert trim_soxl.trim_required is True
    assert trim_soxl.trim_qty == 400
    assert trim_soxl.remaining_qty == 2000
    assert trim_soxl.remaining_notional_usd == Decimal("100000.00")


def test_live_and_paper_broker_margin_wiring_with_alpaca_sim(tmp_path: pathlib.Path) -> None:
    """Verify runner.refresh_accounts, submit_guarded_entry clamping & live Tier-2 gating."""
    # (a) runner.refresh_accounts populates lane.margin_snapshot cleanly.
    paper_dir = tmp_path / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    paper_sim = FaultInjectingAlpacaSim()
    paper_sim.set_account(
        equity="100000",
        last_equity="100000",
        multiplier="4",
    )
    paper_sim.set_price("NVDA", "100.00")
    paper_sim.set_asset("NVDA", margin_requirement_long="25")
    paper_sim.set_price("SOXL", "50.00")
    paper_sim.set_asset("SOXL", marginable=True, margin_requirement_long="100", exchange="AMEX")

    paper_farm = pf.PaperFarmCoordinator(
        paper_dir,
        alpaca_clients={
            "ALPACA_PA1": paper_sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(),
            "ALPACA_PA3": FaultInjectingAlpacaSim(),
        },
    )
    paper_lane = paper_farm.lanes["ALPACA_PA1"]
    runner.refresh_accounts(paper_farm, paper_sim.now, "RTH", publish=False)
    assert paper_lane.margin_snapshot is not None
    assert paper_lane.margin_snapshot.equity_usd == Decimal("100000")
    assert paper_lane.margin_snapshot.effective_buying_power_usd == Decimal("400000")
    assert paper_lane.margin_snapshot.intraday_margin_active is True

    # (b) submit_guarded_entry clamps qty when tight buying power or 100% MMR applies.
    paper_lane.margin_snapshot = conv.BrokerMarginSnapshot(
        equity_usd=Decimal("100000"),
        last_equity_usd=Decimal("100000"),
        buying_power_usd=Decimal("500"),
        effective_buying_power_usd=Decimal("500"),
        regt_buying_power_usd=Decimal("500"),
        non_marginable_buying_power_usd=Decimal("500"),
        multiplier=Decimal("4"),
        intraday_margin_active=True,
    )
    soxl_100_policy = conv.extract_asset_margin_policy(
        paper_sim.get_asset("SOXL"), side="LONG", symbol="SOXL"
    )
    assert soxl_100_policy.cash_only is True
    # Risk sizing on $100k at 0.90% risk & 2% stop wants ~450 shares, but $500 BP clamps to 10!
    order_res = paper_lane.submit_guarded_entry(
        symbol="SOXL",
        side="LONG",
        ref_price=Decimal("50.00"),
        session="RTH",
        asset_margin_policy=soxl_100_policy,
    )
    assert order_res is not None
    assert int(order_res["qty"]) <= 10
    assert paper_lane.counters["margin_affordability_caps"] == 1

    # (c) Tier-2 submit_confirmed_tv_preset_live exposes margin_affordability in dry_run=True
    #     and refuses unaffordable 4x SOXL --tv-qty fail-closed BEFORE calling broker_submit!
    shared_dir = tmp_path / "shared"
    live_dir = tmp_path / "live"
    shared_dir.mkdir(parents=True)
    live_dir.mkdir(parents=True)
    (shared_dir / "tca_calibration_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.tca-calibration-manifest.v1",
                "paper_only": True,
                "live_execution_enabled": False,
                "duckdb_errors": [],
                "duckdb_tca_rows": 12,
                "parity_within_2x_envelope": True,
            }
        ),
        encoding="utf-8",
    )
    staged_doc = {
        "schema_version": "tier0.staged-tv-presets.v1",
        "presets": [
            {
                "schema_version": "tier0.tv-alert.v1",
                "ts_utc_ms": int(datetime.now(UTC).timestamp() * 1000),
                "bar_confirmed": True,
                "symbol": "SOXL",
                "side": "BUY",
                "session": "RTH",
                "order_type": "STOP_MARKET",
                "trigger_price": 50.0,
                "stop_price": 49.1,
                "limit_collar_bps": 0.0,
                "natr_pct": 0.015,
                "trailing_schedule": "tight_near_lossless",
                "auto_reverse": True,
                "auto_reentry": True,
                "reentry_cooldown_secs": 60,
                "strategy_id": "tier0-tv-v6-live-t2",
                "data_source": "alpaca_sip",
                "venue_profile": LIVE_TIERED_VENUE_ID,
                "qty": 1,
                "semi_auto_confirmed": False,
            }
        ],
    }
    from tier0_sota.tv.bridge import PresetOrigin, staged_contract, validate_tv_alert_payload

    live_sim = FaultInjectingAlpacaSim(paper=False, session="RTH")
    row = validate_tv_alert_payload(staged_doc["presets"][0], venue="ALPACA")
    row["staged_at_utc"] = live_sim.now.isoformat()
    staged_doc["presets"] = [row]
    staged_doc["preset_contracts_by_alert_id"] = {
        row["alert_id"]: staged_contract(row, origin=PresetOrigin.SCAN)
    }
    (shared_dir / "staged_tv_presets.json").write_text(json.dumps(staged_doc), encoding="utf-8")

    live_sim.set_account(
        equity="100000",
        last_equity="100000",
        multiplier="4",
    )
    live_sim.set_price("SOXL", "50.00")
    live_sim.set_asset("SOXL", marginable=True, margin_requirement_long="75", exchange="AMEX")
    live_farm = pf.AlpacaLiveVenueCoordinator(live_dir, trading_client=live_sim)
    live_lane = live_farm.lanes["ALPACA_LIVE1"]
    runner.refresh_accounts(live_farm, live_sim.now, "RTH", publish=False)
    assert live_lane.margin_snapshot is not None

    class _Quotes:
        def get_stock_latest_quote(self, req: Any) -> dict[str, Any]:
            raw = req.symbol_or_symbols
            syms = [raw] if isinstance(raw, str) else list(raw)
            return {
                str(s): SimpleNamespace(bid_price=49.98, ask_price=50.02, timestamp=live_sim.now)
                for s in syms
            }

    live_sim.reset_call_log()
    with mock.patch.object(execution.runner, "verify_live_environment", lambda: False):
        dry_preview = execution.submit_confirmed_tv_preset_live(
            shared_dir,
            alert_id=row["alert_id"],
            live_manifest_dir=live_dir,
            qty=100,
            dry_run=True,
            now_utc=live_sim.now,
            farm=live_farm,
            data_client=_Quotes(),
        )
        assert dry_preview["ok"] is True
        assert dry_preview["dry_run"] is True
        ma = dry_preview["margin_affordability"]
        assert ma["effective_mmr"] == pytest.approx(0.75)
        assert ma["is_leveraged_or_inverse"] is True
        assert ma["cash_only"] is False
        assert ma["max_affordable_qty"] >= 1990
        assert ma["reason"] == "OK"
        assert live_sim.mutating_call_count == 0

        # 4x SOXL (8000 shares @ $50 = $400k) must refuse fail-closed BEFORE any submit_order.
        with pytest.raises(ValueError, match="Broker margin affordability refused SOXL"):
            execution.submit_confirmed_tv_preset_live(
                shared_dir,
                alert_id=row["alert_id"],
                live_manifest_dir=live_dir,
                qty=8000,
                dry_run=False,
                now_utc=live_sim.now,
                farm=live_farm,
                data_client=_Quotes(),
            )
    assert live_sim.mutating_call_count == 0
    assert live_sim.calls("submit_order") == []


def test_asset_mmr_extraction_emits_zero_deprecation_warnings() -> None:
    """extract_asset_margin_policy reads Asset MMR with zero DeprecationWarnings."""
    sim = FaultInjectingAlpacaSim()
    sim_nvda = sim.get_asset("NVDA")
    assert "maintenance_margin_requirement" not in sim_nvda.model_fields_set

    modern_asset = Asset.model_validate(
        {
            "id": str(uuid4()),
            "class": "us_equity",
            "exchange": AssetExchange.NASDAQ.value,
            "symbol": "AVGO",
            "status": "active",
            "tradable": True,
            "marginable": True,
            "shortable": True,
            "fractionable": True,
        }
    )
    assert "maintenance_margin_requirement" not in modern_asset.model_fields_set

    explicit_legacy_asset = Asset.model_validate(
        {
            "id": str(uuid4()),
            "class": "us_equity",
            "exchange": AssetExchange.NASDAQ.value,
            "symbol": "MU",
            "status": "active",
            "tradable": True,
            "marginable": True,
            "shortable": True,
            "fractionable": True,
            "maintenance_margin_requirement": 35.0,
        }
    )
    assert "maintenance_margin_requirement" in explicit_legacy_asset.model_fields_set

    explicit_none_asset = _make_asset("AMD", maintenance_margin_requirement=None)
    assert "maintenance_margin_requirement" in explicit_none_asset.model_fields_set

    plain_stub = SimpleNamespace(
        symbol="SOXX",
        marginable=True,
        maintenance_margin_requirement=40.0,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("error", DeprecationWarning)
        pol_sim = conv.extract_asset_margin_policy(sim_nvda, side="LONG")
        pol_mod = conv.extract_asset_margin_policy(modern_asset, side="LONG")
        pol_leg = conv.extract_asset_margin_policy(explicit_legacy_asset, side="LONG")
        pol_none = conv.extract_asset_margin_policy(explicit_none_asset, side="LONG")
        pol_stub = conv.extract_asset_margin_policy(plain_stub, side="LONG")

    assert caught == []
    assert pol_sim.effective_mmr == Decimal("0.30")
    assert pol_mod.effective_mmr == Decimal("0.30")
    assert pol_leg.effective_mmr == Decimal("0.35")
    assert pol_none.effective_mmr == Decimal("0.30")
    assert pol_stub.effective_mmr == Decimal("0.40")


def test_capital_ladder_enforcement_and_exemptions(tmp_path: pathlib.Path) -> None:
    """CAPITAL_LADDER enforces risk_qty_fraction/max_qty on LIVE AUTONOMOUS, not OWNER_LINEAGE."""
    sim = FaultInjectingAlpacaSim(session="RTH")
    sim.set_price("NVDA", "100.00")
    lane = pf.AlpacaPaperLane(
        "ALPACA_PA1",
        tmp_path / "paper",
        sim,
        pf.CrossLaneSymbolLock(),
    )

    # Validation rejects non-finite / out-of-bounds / bool risk_qty_fraction cleanly.
    for bad_frac in (True, Decimal("0"), Decimal("-0.25"), Decimal("1.01"), Decimal("NaN")):
        bad_arg: Any = bad_frac
        with pytest.raises(ValueError, match="risk_qty_fraction"):
            lane.submit_guarded_entry(
                symbol="NVDA",
                side="LONG",
                ref_price=Decimal("100.00"),
                risk_qty_fraction=bad_arg,
            )

    # Base sizing on $100k, 0.90% risk, 1.5% RTH stop = 600 shares -> 0.25 fraction = 150 shares.
    res_frac = lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("100.00"),
        client_order_id="noesis-ladder-frac",
        risk_qty_fraction=Decimal("0.25"),
    )
    assert res_frac is not None and res_frac["qty"] == 150

    # Tiny fraction (< 1 share after ROUND_FLOOR) returns None cleanly without touching broker/lock.
    calls_before = len(sim.call_log)
    res_zero = lane.submit_guarded_entry(
        symbol="AMD",
        side="LONG",
        ref_price=Decimal("100.00"),
        client_order_id="noesis-ladder-zero",
        risk_qty_fraction=Decimal("0.001"),
    )
    assert res_zero is None
    assert len(sim.call_log) == calls_before
    assert "AMD" not in lane.symbol_lock.snapshot()

    # Supervisor LIVE AUTONOMOUS enforces Step 0 (max_qty=1) & Step 1 (risk_qty_fraction=0.25),
    # while OWNER_LINEAGE bypasses CAPITAL_LADDER and malformed capital_step fails closed.
    from tests.test_live_tiers import (
        _MEASURED_TCA_RECEIPT,
        _FreshQuotes,
        _key_a_here,
        _live_sim,
        _scan_with_one_mover,
        _seed_closed_round_trip,
        _session_classifier,
        _SupervisorDrive,
    )

    def _run_live_ladder_case(
        case_dir: pathlib.Path,
        *,
        step_index: int | None,
        candidate: str = "FIRST",
        malformed_step: bool = False,
    ) -> tuple[list[Any], dict[str, Any]]:
        shared_dir = case_dir / "manifests"
        live_dir = case_dir / "live" / "manifests"
        shared_dir.mkdir(parents=True, exist_ok=True)
        live_dir.mkdir(parents=True, exist_ok=True)
        scan_doc, symbol, route_side = _scan_with_one_mover("RTH", "LONG")
        (shared_dir / "live_whole_market_movers_manifest.json").write_text(
            json.dumps(scan_doc), encoding="utf-8"
        )
        (shared_dir / "tca_calibration_manifest.json").write_text(
            json.dumps(_MEASURED_TCA_RECEIPT), encoding="utf-8"
        )
        lsim = _live_sim(session="RTH")
        lsim.set_price(symbol, "100.00")
        lsim.set_account(equity="100000", last_equity="100000", multiplier="4")
        drive = _SupervisorDrive(DataFeed.SIP, (symbol,))
        step_obj = (
            live_merit.CAPITAL_LADDER[step_index].model_dump(mode="json")
            if step_index is not None and not malformed_step
            else None
        )

        def build_coord(
            manifest_dir: pathlib.Path, *, autonomous_opt_in: bool
        ) -> pf.AlpacaLiveVenueCoordinator:
            farm = pf.AlpacaLiveVenueCoordinator(
                manifest_dir,
                trading_client=lsim,
                data_client=_FreshQuotes(),
                autonomous_opt_in=autonomous_opt_in,
                market_streams=drive.streams,
            )
            if candidate != "FIRST":
                _seed_closed_round_trip(farm.lanes["ALPACA_LIVE1"], symbol, route_side)
                import duckdb

                with duckdb.connect(str(farm.lanes["ALPACA_LIVE1"].duckdb_path)) as db:
                    db.execute(
                        "UPDATE paper_entry_decisions SET entry_authority='OWNER_ADOPTED' "
                        "WHERE symbol=?",
                        [symbol],
                    )
            return farm

        def refresh_accts(
            farm: pf.PaperFarmCoordinator, now: datetime, _sess: str, **_kw: Any
        ) -> dict[str, dict[str, Any]]:
            inv: dict[str, dict[str, Any]] = {}
            for acct, ln in farm.lanes.items():
                ln.start_equity = Decimal("100000")
                ln.equity_verified_at = now.timestamp()
                ln.margin_snapshot = conv.extract_broker_margin_snapshot(
                    ln.trading_client.get_account()
                )
                inv[acct] = {p.symbol: p for p in ln.trading_client.get_all_positions()}
            return inv

        def granted(
            lane: pf.AlpacaPaperLane, _scan_merit: Any, leg: str, _now: datetime
        ) -> tuple[str | None, bool, dict[str, Any]]:
            # As if the scan's one Key A result were there and approved both legs (Item 1643).
            hold = lane.entry_hold_reason("AUTONOMOUS_ENTRY", leg_merit=True)
            return hold, True, {"state": {"legs": {leg: {"capital_step": step_obj}}}}

        with (
            mock.patch.object(execution, "build_live_venue_coordinator", build_coord),
            mock.patch.object(execution, "refresh_accounts", refresh_accts),
            mock.patch.object(execution, "_scan_merit_hold", granted),
            mock.patch.object(execution, "_evaluate_promotion_apart", _key_a_here),
            mock.patch.object(execution, "wait", drive.wait),
            mock.patch.object(execution, "_atomic_write_json", drive.write_json),
            mock.patch.object(
                execution.engine, "classify_us_equity_session_et", _session_classifier("RTH")
            ),
            mock.patch.object(execution, "_measure_broker_clock_skew", lambda _b: None),
            mock.patch.object(
                execution.runner, "verify_live_environment", lambda: True, create=True
            ),
            mock.patch.object(pf, "LIVE_LINEAGE_ENTRIES_ENABLED", True),
        ):
            execution.run_execution(
                live_dir, venue_profile=LIVE_TIERED_VENUE_ID, shared_dir=shared_dir
            )
        status = json.loads((live_dir / "paper_farm_execution_status.json").read_text("utf-8"))
        return lsim.calls("submit_order"), status

    sub_step0, _ = _run_live_ladder_case(tmp_path / "step0", step_index=0)
    assert len(sub_step0) == 1 and int(sub_step0[0].payload["qty"]) == 1

    # ALPACA_LIVE1 uses risk.py defaults (max_notional_pct=0.20 -> 199 shares); step 1 -> 49.
    sub_step1, _ = _run_live_ladder_case(tmp_path / "step1", step_index=1)
    assert len(sub_step1) == 1 and int(sub_step1[0].payload["qty"]) == 49

    # OWNER_LINEAGE re-entry is NOT capped by CAPITAL_LADDER even when step 0 is active.
    sub_lineage, _ = _run_live_ladder_case(tmp_path / "lineage", step_index=0, candidate="REENTRY")
    assert len(sub_lineage) == 1 and int(sub_lineage[0].payload["qty"]) > 1

    # Malformed capital_step on LIVE AUTONOMOUS fails closed with zero orders.
    sub_bad, bad_status = _run_live_ladder_case(
        tmp_path / "malformed", step_index=0, malformed_step=True
    )
    assert sub_bad == []
    assert bad_status["entry_holds"] == {"NVDA": "HOLD_LIVE_CAPITAL_STEP_INVALID"}


def test_rth_house_money_pyramid_e2e_wash_safe_and_live_gated(tmp_path: pathlib.Path) -> None:
    """E2E RTH house-money pyramiding preserves wash-trade safety, monotonic stops & coverage."""
    rth_11am = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)  # 11:00 ET
    sim = FaultInjectingAlpacaSim(
        start=rth_11am,
        session="RTH",
        wash_trade_protection=True,
        wash_trade_model="documented",
        replace_pending="until_time_passes",
    )
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    sim.set_price("NVDA", "100.00")
    sim.open_position("NVDA", 1000, "100.00")

    paper_dir = tmp_path / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    farm = pf.PaperFarmCoordinator(
        paper_dir,
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(start=rth_11am),
            "ALPACA_PA3": FaultInjectingAlpacaSim(start=rth_11am),
        },
    )
    lane = farm.lanes["ALPACA_PA1"]
    runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(
        farm, guards, session="RTH", now_utc=sim.now
    )
    # Lock BE + fee ($100.20) at Tranche 1 -> lock_tier = 1.
    sim.set_price("NVDA", "103.00")
    guard.last_stop_replace_mono = 0.0
    execution.drive_guard_price(guard, Decimal("103.00"), "RTH", trade_ts=sim.now, now_utc=sim.now)
    sim.complete_replace()
    guard.fetch()
    assert guard.lock_tier >= 1 and guard.stop >= Decimal("100.20")
    stop_after_t1 = guard.stop

    # (a) A cancellation already in flight stays reserved and blocks an add.
    sim.defer_cancels(show_pending_cancel=True)
    sim.cancel_order_by_id(guard.child.id)
    guard.last_pyramid_mono = 0.0
    guard.last_stop_replace_mono = 0.0
    deferred = execution.execute_house_money_pyramid_tranche(
        lane,
        guard,
        session="RTH",
        now_utc=sim.now,
        quote_price=Decimal("103.00"),
        spread_bps=Decimal("2.0"),
        macro_regime=1,
        conviction_score=Decimal("85"),
        realized_vol_annual=Decimal("0.15"),
        stress_vix_level=Decimal("16"),
    )
    assert deferred["ok"] is False and deferred["reason"] == "STOP_CANCEL_DEFERRED"
    assert int(Decimal(str(sim.get_open_position("NVDA").qty))) == 1000
    sim.clear_faults()
    sim.complete_cancel()
    execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now)

    # (b) Decline the known conflict locally. The documented venue cannot fill this IOC.
    sim.reset_call_log()
    guard.last_pyramid_mono = 0.0
    guard.last_stop_replace_mono = 0.0
    refused = execution.execute_house_money_pyramid_tranche(
        lane,
        guard,
        session="RTH",
        now_utc=sim.now,
        quote_price=Decimal("103.00"),
        spread_bps=Decimal("2.0"),
        macro_regime=1,
        conviction_score=Decimal("85"),
        realized_vol_annual=Decimal("0.15"),
        stress_vix_level=Decimal("16"),
    )
    assert refused["ok"] is False and refused["reason"] == "PYRAMID_DECLINED_WASH_TRADE"
    assert not sim.calls("submit_order")
    cov_refused = execution.build_lossless_coverage_record(
        farm,
        guards,
        {"ALPACA_PA1": {"NVDA": sim.get_open_position("NVDA")}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        session="RTH",
        now_utc=sim.now,
        last_feed_trade={DataFeed.SIP: sim.now},
    )
    assert cov_refused["unprotected_shares_count"] == 0
    assert cov_refused["natively_protected_shares"] == 1000

    assert not sim.calls("cancel_order_by_id")
    # Only the positive control models a venue allowing an IOC beside a working stop.
    sim.wash_trade_protection = False
    sim.replace_pending = "never"
    guard.last_pyramid_mono = 0.0
    guard.last_stop_replace_mono = 0.0
    t2 = execution.execute_house_money_pyramid_tranche(
        lane,
        guard,
        session="RTH",
        now_utc=sim.now,
        quote_price=Decimal("103.00"),
        spread_bps=Decimal("2.0"),
        macro_regime=1,
        conviction_score=Decimal("85"),
        realized_vol_annual=Decimal("0.15"),
        stress_vix_level=Decimal("16"),
    )
    assert t2["ok"] is True and t2["add_qty"] >= 1
    assert t2["total_qty_after"] == 1000 + t2["add_qty"]
    assert guard.stop >= stop_after_t1
    stop_after_t2 = guard.stop
    assert t2["plan"].worst_case_account_drawdown_pct <= rk.DAILY_DRAWDOWN_BREAKER_PCT

    # Advance to Tranche 3 pushing notional > 2.00x; stop must stay monotonic.
    sim.set_price("NVDA", "106.00")
    guard.last_stop_replace_mono = 0.0
    execution.drive_guard_price(guard, Decimal("106.00"), "RTH", trade_ts=sim.now, now_utc=sim.now)
    sim.complete_replace()
    guard.fetch()
    guard.last_pyramid_mono = 0.0
    guard.last_stop_replace_mono = 0.0
    t3 = execution.execute_house_money_pyramid_tranche(
        lane,
        guard,
        session="RTH",
        now_utc=sim.now,
        quote_price=Decimal("106.00"),
        spread_bps=Decimal("2.0"),
        macro_regime=1,
        conviction_score=Decimal("85"),
        realized_vol_annual=Decimal("0.15"),
        stress_vix_level=Decimal("16"),
    )
    assert t3["ok"] is True and t3["total_qty_after"] > t2["total_qty_after"]
    assert guard.stop >= stop_after_t2
    assert lane.counters["house_money_pyramids"] == 2
    assert t3["plan"].worst_case_account_drawdown_pct <= rk.DAILY_DRAWDOWN_BREAKER_PCT
    cov_t3 = execution.build_lossless_coverage_record(
        farm,
        guards,
        {"ALPACA_PA1": {"NVDA": sim.get_open_position("NVDA")}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        session="RTH",
        now_utc=sim.now,
        last_feed_trade={DataFeed.SIP: sim.now},
    )
    assert cov_t3["unprotected_shares_count"] == 0
    assert cov_t3["natively_protected_shares"] == t3["total_qty_after"]

    # (d) LIVE lane enforces Tier-3 merit + Key B + CAPITAL_LADDER before pyramiding.
    live_sim = FaultInjectingAlpacaSim(
        paper=False, start=rth_11am, session="RTH", wash_trade_model="documented"
    )
    live_sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    live_sim.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    live_sim.set_price("NVDA", "103.00")
    live_sim.open_position("NVDA", 1000, "100.00")
    live_farm = pf.AlpacaLiveVenueCoordinator(
        tmp_path / "live_pyr", trading_client=live_sim, autonomous_opt_in=True
    )
    live_lane = live_farm.lanes["ALPACA_LIVE1"]
    live_lane.start_equity = Decimal("100000")
    live_lane.equity_verified_at = sim.now.timestamp()
    live_lane.margin_snapshot = conv.extract_broker_margin_snapshot(live_sim.get_account())
    live_guards: dict[str, execution.Guard] = {}
    (lguard,) = execution.adopt_unmanaged_broker_positions(
        live_farm, live_guards, session="RTH", now_utc=live_sim.now
    )
    lguard.lock_tier = 1
    lguard.stop = Decimal("100.20")
    lguard.last_stop_replace_mono = 0.0
    from tier0_sota.live.compounding_feedback import COMPOUNDING_FEEDBACK_MANIFEST_FILENAME

    invalid = tmp_path / COMPOUNDING_FEEDBACK_MANIFEST_FILENAME
    invalid.write_text("{")
    writes = live_sim.mutating_call_count
    live_corrupt = execution.execute_house_money_pyramid_tranche(
        live_lane,
        lguard,
        evidence_dir=tmp_path,
        session="RTH",
        now_utc=live_sim.now,
        quote_price=Decimal("103.00"),
        spread_bps=Decimal("2.0"),
        macro_regime=1,
        conviction_score=Decimal("85"),
        realized_vol_annual=Decimal("0.15"),
        stress_vix_level=Decimal("16"),
    )
    assert live_corrupt == {
        "ok": False,
        "allowed": False,
        "reason": "COMPOUNDING_BLEED_QUARANTINE",
        "symbol": "NVDA",
        "plan": None,
    }
    assert live_sim.mutating_call_count == writes
    invalid.unlink()
    lguard.last_pyramid_mono = 0.0
    live_res_no_merit = execution.execute_house_money_pyramid_tranche(
        live_lane,
        lguard,
        scan_merit={"LONG": (False, {}), "SHORT": (False, {})},
        session="RTH",
        now_utc=live_sim.now,
        quote_price=Decimal("103.00"),
        spread_bps=Decimal("2.0"),
        macro_regime=1,
        conviction_score=Decimal("85"),
        realized_vol_annual=Decimal("0.15"),
        stress_vix_level=Decimal("16"),
    )
    assert (
        live_res_no_merit["ok"] is False and live_res_no_merit["reason"] == "HOLD_TIER_NOT_GRANTED"
    )


def test_eod_1550_regt_trim_supervision_e2e_and_flatten(tmp_path: pathlib.Path) -> None:
    """15:50 ET Reg-T trim shrinks stops first, handles pending_replace/422, and flattens 0-cap."""
    pre_trim_utc = datetime(2026, 11, 30, 20, 49, tzinfo=UTC)  # 15:49 ET
    trim_utc = datetime(2026, 11, 30, 20, 50, tzinfo=UTC)  # 15:50 ET
    sim = FaultInjectingAlpacaSim(
        start=pre_trim_utc,
        session="RTH",
        wash_trade_model="documented",
        replace_pending="until_time_passes",
    )
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    sim.set_price("NVDA", "133.33")
    sim.open_position("NVDA", 3000, "133.33")

    paper_dir = tmp_path / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    farm = pf.PaperFarmCoordinator(
        paper_dir,
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(start=pre_trim_utc),
            "ALPACA_PA3": FaultInjectingAlpacaSim(start=pre_trim_utc),
        },
    )
    lane = farm.lanes["ALPACA_PA1"]
    runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(
        farm, guards, session="RTH", now_utc=sim.now
    )
    guard.last_price_mono = 1e12  # fresh price

    # Before 15:50 ET -> zero actions.
    assert (
        execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=pre_trim_utc) == []
    )

    # Advance to 15:50 ET: 422 on broker_replace defers cleanly without crashing.
    sim.set_time(trim_utc)
    sim.fail_next("replace_order_by_id", 422)
    guard.last_stop_replace_mono = 0.0
    res_422 = execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now)
    assert res_422 == ["ALPACA_PA1:NVDA:REGT_TRIM_REPLACE_DEFERRED_422"]

    # Next attempt resizes stop from 3000 -> 1500; replace_pending="until_time_passes" defers trim!
    guard.last_stop_replace_mono = 0.0
    res_pending = execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now)
    assert res_pending == ["ALPACA_PA1:NVDA:REGT_TRIM_STOP_RESIZE_PENDING"]
    assert guard.regt_trim_target_qty == 1500
    # Stop-coverage reconciler must NOT fight or resize back to 3000 while pending or settled!
    assert (
        execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now) == []
    )

    # Complete stop replace to 1500 shares; verify stop stays 1500 even if reconciler runs first.
    sim.advance(1)
    assert (
        execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now) == []
    )
    (resting_stop,) = [
        o for o in sim.inspect_orders("open", "NVDA") if o.client_order_id.startswith("stop-")
    ]
    assert int(Decimal(str(resting_stop.qty))) == 1500

    # Keep auto_fill=False briefly to test in-flight coverage + idempotency.
    sim.auto_fill = False
    res_submit = execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now)
    assert res_submit == ["ALPACA_PA1:NVDA:REGT_TRIM_SUBMITTED"]
    execution.drive_guard_price(guard, Decimal("133.33"), "RTH", trade_ts=sim.now, now_utc=sim.now)
    cov_inflight = execution.build_lossless_coverage_record(
        farm,
        guards,
        {"ALPACA_PA1": {"NVDA": sim.get_open_position("NVDA")}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        session="RTH",
        now_utc=sim.now,
        last_feed_trade={DataFeed.SIP: sim.now},
    )
    assert cov_inflight["unprotected_shares_count"] == 1500
    assert cov_inflight["entry_unprotected_shares_count"] == 0
    assert cov_inflight["natively_protected_shares"] == 1500
    assert cov_inflight["synthetically_supervised_shares"] == 0
    assert cov_inflight["entry_hold_positions"] == []

    def trim_order(
        status: str, qty: int, *, cid: str = "exit-regt-trim-x", oid: str = "x1"
    ) -> SimpleNamespace:
        return SimpleNamespace(
            symbol="NVDA",
            side="sell",
            status=status,
            type="market",
            client_order_id=cid,
            qty=str(qty),
            filled_qty="0",
            id=oid,
            time_in_force="day",
        )

    # 658d1c61 allowed a reverse with a fresh guard even when the trim held entries.
    for status in ("pending_new", "held", "pending_replace", "new", "accepted", "partially_filled"):
        for qty in (2, 3):
            trim = trim_order(status, qty)
            for env in ("LIVE", "PAPER"):
                with mock.patch.object(type(lane), "environment", new=env):
                    (row,), gaps = execution._coverage_rows(
                        farm,
                        guards,
                        {lane.account: {"NVDA": SimpleNamespace(symbol="NVDA", qty="3")}},
                        {lane.account: [trim]},
                        session="RTH",
                        now_utc=sim.now,
                    )
                confirmed = status in {"new", "accepted", "partially_filled"}
                assert gaps == (
                    [] if env == "PAPER" and confirmed and qty == 3 else ["ALPACA_PA1:NVDA"]
                )
                assert row["unprotected_shares_count"] == 3
                assert row["entry_unprotected_shares_count"] == (0 if env == "PAPER" else 3)
    # A second unconfirmed exit cannot erase a confirmed market trim, nor
    # can its quantity complete an undersized one.
    with mock.patch.object(guard, "last_trade_ts", None):
        for status in ("held", "pending_new", "pending_replace"):
            for cid in ("exit-regt-trim-next", "exit-trail-1"):
                pending = trim_order(status, 1, cid=cid, oid="x2")
                for qty in (2, 3):
                    confirmed_trim = trim_order("new", qty)
                    (row,), gaps = execution._coverage_rows(
                        farm,
                        guards,
                        {lane.account: {"NVDA": SimpleNamespace(symbol="NVDA", qty="3")}},
                        {lane.account: [confirmed_trim, pending]},
                        session="RTH",
                        now_utc=sim.now,
                    )
                    assert gaps == ([] if qty == 3 else ["ALPACA_PA1:NVDA"])
                    assert row["unprotected_shares_count"] == 3
                    assert (row["entry_unprotected_shares_count"] == 0) == (qty == 3)
    # Calling again while exit-regt-trim- is working must NEVER emit a duplicate trim!
    assert execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now) == [
        "ALPACA_PA1:NVDA:REGT_TRIM_IN_FLIGHT"
    ]
    (submitted_trim,) = [
        o
        for o in sim.inspect_orders("open", "NVDA")
        if o.client_order_id.startswith("exit-regt-trim-")
    ]
    submissions = len(sim.calls("submit_order"))
    with mock.patch.object(sim._require_order(submitted_trim.id), "status", "held"):
        assert execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now) == [
            "ALPACA_PA1:NVDA:REGT_TRIM_IN_FLIGHT"
        ]
        assert len(sim.calls("submit_order")) == submissions
        exits = sim.inspect_orders("open", "NVDA")
        assert sum(Decimal(str(o.qty)) for o in exits if o.side and o.side.value == "sell") == 3000

    # Settle the trim fill: position drops to 1500 shares ($199,995 <= $200,000 cap).
    sim.auto_fill = True
    sim.advance(1)
    execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now)
    assert guard.regt_trim_target_qty is None
    final_pos = sim.get_open_position("NVDA")
    assert int(Decimal(str(final_pos.qty))) == 1500
    assert Decimal("1500") * Decimal("133.33") <= Decimal("200000.00")
    assert lane.counters["regt_eod_trims"] == 1

    # remaining_qty == 0 (cash-only equity < 1 share): triggers full flatten to 0 without reverse.
    flat_sim = FaultInjectingAlpacaSim(start=trim_utc, session="RTH", wash_trade_model="documented")
    flat_sim.set_account(equity="100", last_equity="100", multiplier="1")
    flat_sim.set_asset("NVDA", marginable=False)
    flat_sim.set_price("NVDA", "150.00")
    flat_sim.open_position("NVDA", 1, "150.00")
    flat_dir = tmp_path / "flat_paper"
    flat_dir.mkdir(parents=True, exist_ok=True)
    flat_farm = pf.PaperFarmCoordinator(
        flat_dir,
        alpaca_clients={
            "ALPACA_PA1": flat_sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(start=trim_utc),
            "ALPACA_PA3": FaultInjectingAlpacaSim(start=trim_utc),
        },
    )
    runner.refresh_accounts(flat_farm, flat_sim.now, "RTH", publish=False)
    fguards: dict[str, execution.Guard] = {}
    (fguard,) = execution.adopt_unmanaged_broker_positions(
        flat_farm, fguards, session="RTH", now_utc=flat_sim.now
    )
    fguard.last_exit_check = 0.0
    assert execution.reconcile_eod_regt_trims(
        flat_farm, fguards, session="RTH", now_utc=flat_sim.now
    ) == ["ALPACA_PA1:NVDA:REGT_TRIM_FULL_FLATTEN"]
    assert fguard.reverse_flatten is True and fguard.regt_trim_target_qty == 0
    assert fguard.reverse_candidate is None
    # Next tick submits exit and flattens position to 0.
    fguard.last_exit_check = 0.0
    execution.reconcile_eod_regt_trims(flat_farm, fguards, session="RTH", now_utc=flat_sim.now)
    flat_sim.advance(1)
    assert flat_sim.inspect_position("NVDA") is None


def test_run_execution_wires_rth_pyramid_and_1550_regt_trim_e2e(tmp_path: pathlib.Path) -> None:
    """run_execution wires RTH house-money pyramid and 15:50 ET Reg-T trim under lock."""
    from tests.test_live_tiers import _run_p3_supervisor

    rth_11am = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)  # 11:00 ET
    trim_et = datetime(2026, 11, 30, 20, 50, tzinfo=UTC)  # 15:50 ET
    sim_pa1 = FaultInjectingAlpacaSim(
        start=rth_11am,
        session="RTH",
        wash_trade_model="documented",
        replace_pending="until_time_passes",
    )
    sim_pa1.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim_pa1.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    sim_pa1.set_price("NVDA", "105.00")
    sim_pa1.open_position("NVDA", 2000, "100.00")
    sims = {
        "ALPACA_PA1": sim_pa1,
        "ALPACA_PA2": FaultInjectingAlpacaSim(start=rth_11am, session="RTH"),
        "ALPACA_PA3": FaultInjectingAlpacaSim(start=rth_11am, session="RTH"),
    }

    now_wall = datetime.now(UTC)
    scan_doc = {
        "schema_version": "tier0.movers.v1",
        "generated_at_utc": now_wall.isoformat(),
        "macro_regime": {
            "regime": 1,
            "crash_detected": False,
            "vix_available": True,
            "stress_vix_level": 16.0,
        },
        "entries": [
            {
                "symbol": "NVDA",
                "side": "BUY",
                "session": "RTH",
                "extreme_mover_eligible": False,
                "last_price": 105.0,
                "natr_pct": 0.012,
                "spread_bps": 2.0,
                "research_conviction_score": 88.0,
                "realized_vol_annual": 0.15,
                "target_vol_annual": 0.20,
            }
        ],
    }

    class _DynQuotes:
        def get_stock_latest_quote(self, request: Any) -> dict[str, Any]:
            raw = request.symbol_or_symbols
            syms = [raw] if isinstance(raw, str) else list(raw)
            return {
                str(s): SimpleNamespace(
                    bid_price=104.99, ask_price=105.01, timestamp=datetime.now(UTC)
                )
                for s in syms
            }

    et_minute = {"val": 11 * 60}

    def tick_1_ratchet_stop(ctx: SimpleNamespace) -> None:
        g = ctx.guards["NVDA"]
        runner.refresh_accounts(ctx.farm, sim_pa1.now, "RTH", publish=False)
        g.last_stop_replace_mono = 0.0
        ctx.sip.deliver("NVDA", "105.00", datetime.now(UTC))
        sim_pa1.advance(1)
        g.fetch()

    def tick_2_pyramid(ctx: SimpleNamespace) -> None:
        g = ctx.guards["NVDA"]
        g.last_stop_replace_mono = 0.0
        g.last_pyramid_mono = 0.0
        with (
            mock.patch.object(sim_pa1, "wash_trade_protection", False),
            mock.patch.object(sim_pa1, "replace_pending", "never"),
        ):
            ctx.sip.deliver("NVDA", "105.00", datetime.now(UTC))

    def tick_3_trim_start(ctx: SimpleNamespace) -> None:
        et_minute["val"] = 950
        sim_pa1.set_time(trim_et)
        g = ctx.guards["NVDA"]
        g.last_stop_replace_mono = 0.0

    def tick_4_trim_settle(ctx: SimpleNamespace) -> None:
        sim_pa1.advance(1)

    with mock.patch.object(execution, "_minute_of_day_et", lambda _dt: et_minute["val"]):
        run_pyr = _run_p3_supervisor(
            tmp_path / "exec_e2e",
            sims,
            session="RTH",
            data_client=_DynQuotes(),
            scan_doc=scan_doc,
            cadence=0.0,
            ticks=6,
            script={
                1: tick_1_ratchet_stop,
                2: tick_2_pyramid,
                3: tick_3_trim_start,
                4: tick_4_trim_settle,
                5: tick_4_trim_settle,
            },
        )
    assert run_pyr.farm.lanes["ALPACA_PA1"].counters.get("house_money_pyramids", 0) == 1
    assert run_pyr.farm.lanes["ALPACA_PA1"].counters.get("regt_eod_trims", 0) == 1
    final_qty = int(Decimal(str(sim_pa1.get_open_position("NVDA").qty)))
    final_equity = Decimal(str(sim_pa1.get_account().equity))
    assert Decimal(final_qty) * Decimal("105.00") <= final_equity * Decimal("2.00")
    assert run_pyr.status["supervision_faults"]["process"] == 0
    assert run_pyr.coverage["unprotected_shares_count"] == 0


def test_oto_pyramid_restore_guards_reconcile_and_restart_preservation(
    tmp_path: pathlib.Path,
) -> None:
    """OTO entry -> pyramid -> restore_guards (live + restart) preserves pooled stop & state."""
    rth_11am = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    sim = FaultInjectingAlpacaSim(
        start=rth_11am,
        session="RTH",
        wash_trade_model="documented",
        replace_pending="until_time_passes",
    )
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    sim.set_price("NVDA", "100.00")

    paper_dir = tmp_path / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    farm = pf.PaperFarmCoordinator(
        paper_dir,
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(start=rth_11am),
            "ALPACA_PA3": FaultInjectingAlpacaSim(start=rth_11am),
        },
    )
    lane = farm.lanes["ALPACA_PA1"]
    runner.refresh_accounts(farm, sim.now, "RTH", publish=False)

    entry_res = lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("100.00"),
        session="RTH",
        client_order_id="noesis-oto-pyr-test",
    )
    assert entry_res is not None
    initial_qty = int(entry_res["qty"])
    assert initial_qty >= 1

    positions = runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    guards = execution.restore_guards(farm, positions)
    guard = guards["NVDA"]
    assert guard._synthetic_parent is False

    # Move price into profit so lock_tier >= 1 and BE+fee is locked.
    sim.set_price("NVDA", "105.00")
    guard.last_stop_replace_mono = 0.0
    execution.drive_guard_price(guard, Decimal("105.00"), "RTH", trade_ts=sim.now, now_utc=sim.now)
    sim.advance(1)
    guard.fetch()
    assert guard.lock_tier >= 1

    generation = sim.now.isoformat()
    execution._sync_guard_pyramid_metadata(
        guard,
        scan_generation=generation,
        macro_regime=1,
        stress_vix_level=Decimal("16"),
        row_meta={
            "symbol": "NVDA",
            "research_conviction_score": "88",
            "realized_vol_annual": "0.15",
            "target_vol_annual": "0.20",
        },
    )
    guard.last_pyramid_mono = 0.0
    guard.last_stop_replace_mono = 0.0

    # Only the positive control models a venue allowing an IOC beside a working stop.
    sim.wash_trade_protection = False
    sim.replace_pending = "never"
    pyr = execution.execute_house_money_pyramid_tranche(
        lane,
        guard,
        session="RTH",
        now_utc=sim.now,
        quote_price=Decimal("105.00"),
        spread_bps=Decimal("2.0"),
    )
    sim.wash_trade_protection = True
    sim.replace_pending = "until_time_passes"
    assert pyr["ok"] is True
    assert guard._synthetic_parent is True
    pooled_qty = int(pyr["total_qty_after"])
    assert pooled_qty > initial_qty
    pooled_child_id = str(guard.child.id)
    assert guard.child.status.value in {"new", "accepted"}

    # Simulate EOD Reg-T trim target + DuckDB ledger_changed reconcile via restore_guards.
    guard.regt_trim_target_qty = 1200
    positions_after = runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    reconciled = execution.restore_guards(
        farm, positions_after, existing_guards=guards, scan_generation=generation
    )
    rec_g = reconciled["NVDA"]
    assert rec_g.pyramid_scan_generation == generation
    assert rec_g._synthetic_parent is True
    assert str(rec_g.child.id) == pooled_child_id
    assert rec_g.child.status.value in {"new", "accepted"}
    assert int(Decimal(str(rec_g.parent.filled_qty))) == pooled_qty
    assert rec_g.regt_trim_target_qty == 1200
    assert rec_g.last_pyramid_mono > 0.0
    assert rec_g.macro_regime == 1
    assert rec_g.conviction_score == Decimal("88")
    assert rec_g.realized_vol_annual == Decimal("0.15")
    assert rec_g.stress_vix_level == Decimal("16")

    # Native ratcheting must still replace the pooled stop upward after restore_guards!
    stop_before_ratchet = rec_g.stop
    sim.set_price("NVDA", "108.00")
    rec_g.last_stop_replace_mono = 0.0
    execution.drive_guard_price(rec_g, Decimal("108.00"), "RTH", trade_ts=sim.now, now_utc=sim.now)
    sim.advance(1)
    rec_g.fetch()
    assert rec_g.stop > stop_before_ratchet
    assert rec_g.child.status.value in {"new", "accepted"}
    ratcheted_child_id = str(rec_g.child.id)

    # Full process restart (existing_guards=None) must also promote pyramided OTO to synthetic.
    restarted = execution.restore_guards(farm, positions_after, existing_guards=None)
    rst_g = restarted["NVDA"]
    assert rst_g.pyramid_scan_generation is rst_g.conviction_score is None
    assert rst_g._synthetic_parent is True
    assert int(Decimal(str(rst_g.parent.filled_qty))) == pooled_qty
    assert rst_g.child is not None and str(rst_g.child.id) == ratcheted_child_id
    assert rst_g.child.status.value in {"new", "accepted"}


def test_blocked_pyramid_throttling_and_zero_rate_budget_leak(
    tmp_path: pathlib.Path,
) -> None:
    """Blocked pyramid evaluations throttle via last_pyramid_mono & burn 0 rate_budget tokens."""
    rth_11am = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    sim = FaultInjectingAlpacaSim(start=rth_11am, session="RTH", wash_trade_model="documented")
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    sim.set_price("NVDA", "100.00")
    # Already at 4.0x notional (4000 shares @ $100 = $400k) -> fused / budget exhausted.
    sim.open_position("NVDA", 4000, "100.00")

    paper_dir = tmp_path / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    farm = pf.PaperFarmCoordinator(
        paper_dir,
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(start=rth_11am),
            "ALPACA_PA3": FaultInjectingAlpacaSim(start=rth_11am),
        },
    )
    lane = farm.lanes["ALPACA_PA1"]
    runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(
        farm, guards, session="RTH", now_utc=sim.now
    )
    guard.lock_tier = 2
    guard.stop = Decimal("100.50")
    guard.macro_regime = 1
    guard.conviction_score = Decimal("88")
    guard.realized_vol_annual = Decimal("0.15")
    guard.stress_vix_level = Decimal("16")

    # 1. Pure conviction gate: add_qty == 0 must consume 0 tokens from rate_budget.
    pure_budget = rk.ProtectiveExitRateBudget(max_rpm=10)
    pure_plan = conv.evaluate_house_money_pyramid_tranche(
        _make_pyramid_input(existing_qty=4000, current_price=Decimal("100.00")),
        rate_budget=pure_budget,
        now_s=1.0,
    )
    assert pure_plan.allowed is False
    assert pure_plan.blocked_reason == "POOLED_FUSE_OR_MARGIN_BUDGET_EXHAUSTED"
    assert len(pure_budget._timestamps) == 0

    # 2. Execution blocked evaluation updates last_pyramid_mono and consumes 0 rate_budget tokens.
    sim.reset_call_log()
    budget_before = len(lane.rate_budget._timestamps)
    guard.last_pyramid_mono = 0.0
    guard.last_stop_replace_mono = 0.0
    res1 = execution.execute_house_money_pyramid_tranche(
        lane,
        guard,
        session="RTH",
        now_utc=sim.now,
        quote_price=Decimal("101.00"),
        spread_bps=Decimal("2.0"),
    )
    assert res1["ok"] is False and res1["reason"] == "POOLED_FUSE_OR_MARGIN_BUDGET_EXHAUSTED"
    assert guard.last_pyramid_mono > 0.0
    assert len(lane.rate_budget._timestamps) == budget_before

    # Immediate subsequent tick hits PYRAMID_COOLDOWN_ACTIVE with 0 broker calls & 0 budget burn.
    calls_after_first = len(sim.call_log)
    res2 = execution.execute_house_money_pyramid_tranche(
        lane,
        guard,
        session="RTH",
        now_utc=sim.now,
        quote_price=Decimal("101.00"),
        spread_bps=Decimal("2.0"),
    )
    assert res2["ok"] is False and res2["reason"] == "PYRAMID_COOLDOWN_ACTIVE"
    assert len(sim.call_log) == calls_after_first
    assert len(lane.rate_budget._timestamps) == budget_before

    # Even if cooldown is bypassed across 5 ticks, 0 budget tokens leak and veto skips REST.
    for _ in range(5):
        guard.last_pyramid_mono = 0.0
        res_blk = execution.execute_house_money_pyramid_tranche(
            lane,
            guard,
            session="RTH",
            now_utc=sim.now,
            quote_price=Decimal("101.00"),
            spread_bps=Decimal("2.0"),
            stress_vix_level=Decimal("28.0"),
        )
        assert res_blk["ok"] is False and res_blk["reason"] == "REGIME_OR_STRESS_VETO"
        assert guard.last_pyramid_mono > 0.0
    assert len(sim.call_log) == calls_after_first
    assert len(lane.rate_budget._timestamps) == budget_before


def test_eod_regt_trim_price_dip_submit_failure_and_quiet_tape_flatten(
    tmp_path: pathlib.Path,
) -> None:
    """EOD Reg-T trim handles price-dip recovery, 403/rejected restore, and 0-cap quiet flatten."""
    from tests.test_live_tiers import _run_p3_supervisor

    trim_utc = datetime(2026, 11, 30, 20, 50, tzinfo=UTC)  # 15:50 ET

    # (a) Bug 1: E2E price dip below $200k after stop shrink clears target & restores 1501.
    dip_sim = FaultInjectingAlpacaSim(
        start=trim_utc,
        session="RTH",
        wash_trade_model="documented",
        replace_pending="until_time_passes",
    )
    dip_sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    dip_sim.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    dip_sim.set_price("NVDA", "133.34")
    dip_sim.open_position("NVDA", 1501, "133.34")
    dip_sims = {
        "ALPACA_PA1": dip_sim,
        "ALPACA_PA2": FaultInjectingAlpacaSim(start=trim_utc, session="RTH"),
        "ALPACA_PA3": FaultInjectingAlpacaSim(start=trim_utc, session="RTH"),
    }

    def dip_tick_2(ctx: SimpleNamespace) -> None:
        dip_sim.advance(1)
        dip_sim.set_price("NVDA", "133.00")

    def dip_tick_3(ctx: SimpleNamespace) -> None:
        dip_sim.advance(1)

    with mock.patch.object(execution, "_minute_of_day_et", lambda _dt: 950):
        run_dip = _run_p3_supervisor(
            tmp_path / "e2e_dip",
            dip_sims,
            session="RTH",
            cadence=0.0,
            ticks=5,
            script={2: dip_tick_2, 3: dip_tick_3, 4: dip_tick_3},
        )
    open_stops = [
        o for o in dip_sim.inspect_orders("open", "NVDA") if o.client_order_id.startswith("stop-")
    ]
    assert len(open_stops) == 1 and int(Decimal(str(open_stops[0].qty))) == 1501
    assert run_dip.coverage["unprotected_shares_count"] == 0
    assert run_dip.coverage["natively_protected_shares"] == 1501
    assert run_dip.status["entry_hold"]["held"] is False

    # (b) Bug 2: 403 & synchronous rejected on trim submit restore stop on quiet tape.
    err_sim = FaultInjectingAlpacaSim(
        start=trim_utc, session="RTH", wash_trade_model="documented", replace_pending="never"
    )
    err_sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    err_sim.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    err_sim.set_price("NVDA", "133.33")
    err_sim.open_position("NVDA", 3000, "133.33")
    err_dir = tmp_path / "err_paper"
    err_dir.mkdir(parents=True, exist_ok=True)
    err_farm = pf.PaperFarmCoordinator(
        err_dir,
        alpaca_clients={
            "ALPACA_PA1": err_sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(start=trim_utc),
            "ALPACA_PA3": FaultInjectingAlpacaSim(start=trim_utc),
        },
    )
    err_lane = err_farm.lanes["ALPACA_PA1"]
    runner.refresh_accounts(err_farm, err_sim.now, "RTH", publish=False)
    err_guards: dict[str, execution.Guard] = {}
    (err_guard,) = execution.adopt_unmanaged_broker_positions(
        err_farm, err_guards, session="RTH", now_utc=err_sim.now
    )
    assert err_guard.last_trade_ts is None  # quiet tape

    err_sim.fail_next("submit_order", 403)
    err_guard.last_stop_replace_mono = 0.0
    res_403 = execution.reconcile_eod_regt_trims(
        err_farm, err_guards, session="RTH", now_utc=err_sim.now
    )
    assert res_403 == ["ALPACA_PA1:NVDA:REGT_TRIM_SUBMIT_HTTP_403"]
    assert err_guard.regt_trim_target_qty is None
    execution.ensure_native_protective_stops(
        err_farm, err_guards, session="RTH", now_utc=err_sim.now
    )
    cov_403 = execution.build_lossless_coverage_record(
        err_farm,
        err_guards,
        {
            "ALPACA_PA1": {"NVDA": err_sim.get_open_position("NVDA")},
            "ALPACA_PA2": {},
            "ALPACA_PA3": {},
        },
        session="RTH",
        now_utc=err_sim.now,
        last_feed_trade={},
    )
    assert cov_403["unprotected_shares_count"] == 0
    assert cov_403["natively_protected_shares"] == 3000

    # Synchronous status == "rejected" on trim submit -> REGT_TRIM_REJECTED, restored stop.
    err_sim.reject_next_order(1)
    # Note: reject_next_order(1) applies to next created order; since broker_replace runs first when
    # stop is 3000, shrink stop to 1500 first, then reject_next_order(1).
    err_sim._reject_next_orders = 0
    (cur_stop,) = [
        o for o in err_sim.inspect_orders("open", "NVDA") if o.client_order_id.startswith("stop-")
    ]
    from alpaca.trading.requests import ReplaceOrderRequest

    err_lane.broker_replace(
        cur_stop.id,
        ReplaceOrderRequest(qty=1500, client_order_id=err_guard._next_stop_client_id()),
    )
    err_sim.reject_next_order(1)
    res_rej = execution.reconcile_eod_regt_trims(
        err_farm, err_guards, session="RTH", now_utc=err_sim.now
    )
    assert res_rej == ["ALPACA_PA1:NVDA:REGT_TRIM_REJECTED"]
    assert err_guard.regt_trim_target_qty is None
    assert err_lane.counters.get("regt_eod_trims", 0) == 0
    execution.ensure_native_protective_stops(
        err_farm, err_guards, session="RTH", now_utc=err_sim.now
    )
    cov_rej = execution.build_lossless_coverage_record(
        err_farm,
        err_guards,
        {
            "ALPACA_PA1": {"NVDA": err_sim.get_open_position("NVDA")},
            "ALPACA_PA2": {},
            "ALPACA_PA3": {},
        },
        session="RTH",
        now_utc=err_sim.now,
        last_feed_trade={},
    )
    assert cov_rej["unprotected_shares_count"] == 0
    assert cov_rej["natively_protected_shares"] == 3000

    # (c) Bug 3: remaining_qty == 0 quiet-tape full flatten (auto_fill=True and False).
    for auto_fill in (True, False):
        flat_sim = FaultInjectingAlpacaSim(
            start=trim_utc, session="RTH", wash_trade_model="documented", auto_fill=auto_fill
        )
        flat_sim.set_account(equity="100", last_equity="100", multiplier="1")
        flat_sim.set_asset("NVDA", marginable=False)
        flat_sim.set_price("NVDA", "150.00")
        flat_sim.open_position("NVDA", 1, "150.00")
        flat_dir = tmp_path / f"flat_qt_{auto_fill}"
        flat_dir.mkdir(parents=True, exist_ok=True)
        flat_farm = pf.PaperFarmCoordinator(
            flat_dir,
            alpaca_clients={
                "ALPACA_PA1": flat_sim,
                "ALPACA_PA2": FaultInjectingAlpacaSim(start=trim_utc),
                "ALPACA_PA3": FaultInjectingAlpacaSim(start=trim_utc),
            },
        )
        runner.refresh_accounts(flat_farm, flat_sim.now, "RTH", publish=False)
        fguards: dict[str, execution.Guard] = {}
        (fg,) = execution.adopt_unmanaged_broker_positions(
            flat_farm, fguards, session="RTH", now_utc=flat_sim.now
        )
        assert fg.last_trade_ts is None
        res_flat = execution.reconcile_eod_regt_trims(
            flat_farm, fguards, session="RTH", now_utc=flat_sim.now
        )
        assert res_flat == ["ALPACA_PA1:NVDA:REGT_TRIM_FULL_FLATTEN"]
        execution.ensure_native_protective_stops(
            flat_farm, fguards, session="RTH", now_utc=flat_sim.now
        )
        pos_map = {p.symbol: p for p in flat_sim.get_all_positions()}
        cov_flat = execution.build_lossless_coverage_record(
            flat_farm,
            fguards,
            {"ALPACA_PA1": pos_map, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
            session="RTH",
            now_utc=flat_sim.now,
            last_feed_trade={},
        )
        assert cov_flat["unprotected_shares_count"] == (0 if auto_fill else 1)
        assert cov_flat["entry_unprotected_shares_count"] == 0
        assert cov_flat["all_shares_protected"] is auto_fill
        assert cov_flat["entry_hold_positions"] == []

    # (d) Reviewer Minor 3: desired_stop_qty == 0 cancels target_stop instead of qty=0 replace.
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import StopOrderRequest

    min3_sim = FaultInjectingAlpacaSim(
        start=trim_utc, session="RTH", wash_trade_model="documented", replace_pending="never"
    )
    min3_sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    min3_sim.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    min3_sim.set_price("NVDA", "133.33")
    min3_sim.open_position("NVDA", 3000, "133.33")
    # External non-harness stop already covers remaining_qty=1500; harness stop covers 1500.
    min3_sim.submit_order(
        StopOrderRequest(
            symbol="NVDA",
            qty=1500,
            side=OrderSide.SELL,
            stop_price=130.0,
            time_in_force=TimeInForce.GTC,
            client_order_id="owner-cover-1500",
        )
    )
    min3_dir = tmp_path / "min3_paper"
    min3_dir.mkdir(parents=True, exist_ok=True)
    min3_farm = pf.PaperFarmCoordinator(
        min3_dir,
        alpaca_clients={
            "ALPACA_PA1": min3_sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(start=trim_utc),
            "ALPACA_PA3": FaultInjectingAlpacaSim(start=trim_utc),
        },
    )
    runner.refresh_accounts(min3_farm, min3_sim.now, "RTH", publish=False)
    m3_guards: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(
        min3_farm, m3_guards, session="RTH", now_utc=min3_sim.now
    )
    m3_guards["NVDA"].last_stop_replace_mono = 0.0
    min3_sim.reset_call_log()
    res_min3 = execution.reconcile_eod_regt_trims(
        min3_farm, m3_guards, session="RTH", now_utc=min3_sim.now
    )
    assert res_min3 == ["ALPACA_PA1:NVDA:REGT_TRIM_SUBMITTED"]
    assert min3_sim.calls("replace_order_by_id") == []
    assert len(min3_sim.calls("cancel_order_by_id")) == 1
    assert int(Decimal(str(min3_sim.get_open_position("NVDA").qty))) == 1500


def test_pyramid_defer_cancels_pending_cancel_coverage_and_stop_attach_reject(
    tmp_path: pathlib.Path,
) -> None:
    """Pending cancels hold shares. A rejected repair exits the unreserved residual."""
    from tests.test_live_tiers import _run_p3_supervisor

    rth_11am = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    sim = FaultInjectingAlpacaSim(
        start=rth_11am, session="RTH", wash_trade_model="documented", replace_pending="never"
    )
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    sim.set_price("NVDA", "105.00")
    sim.open_position("NVDA", 1000, "100.00")
    sims = {
        "ALPACA_PA1": sim,
        "ALPACA_PA2": FaultInjectingAlpacaSim(start=rth_11am, session="RTH"),
        "ALPACA_PA3": FaultInjectingAlpacaSim(start=rth_11am, session="RTH"),
    }

    scan_doc = {
        "schema_version": "tier0.movers.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "macro_regime": {
            "regime": 1,
            "crash_detected": False,
            "vix_available": True,
            "stress_vix_level": 16.0,
        },
        "entries": [
            {
                "symbol": "NVDA",
                "side": "BUY",
                "session": "RTH",
                "extreme_mover_eligible": False,
                "last_price": 105.0,
                "natr_pct": 0.012,
                "spread_bps": 2.0,
                "research_conviction_score": 88.0,
                "realized_vol_annual": 0.15,
                "target_vol_annual": 0.20,
            }
        ],
    }

    class _DynQuotes:
        def get_stock_latest_quote(self, request: Any) -> dict[str, Any]:
            raw = request.symbol_or_symbols
            syms = [raw] if isinstance(raw, str) else list(raw)
            return {
                str(s): SimpleNamespace(
                    bid_price=104.99, ask_price=105.01, timestamp=datetime.now(UTC)
                )
                for s in syms
            }

    def tick_1_ratchet_and_defer(ctx: SimpleNamespace) -> None:
        g = ctx.guards["NVDA"]
        runner.refresh_accounts(ctx.farm, sim.now, "RTH", publish=False)
        g.last_stop_replace_mono = 0.0
        ctx.sip.deliver("NVDA", "105.00", datetime.now(UTC))
        sim.defer_cancels(show_pending_cancel=True)
        sim.cancel_order_by_id(g.child.id)
        g.last_pyramid_mono = 0.0
        g.last_stop_replace_mono = 0.0
        ctx.sip.deliver("NVDA", "105.00", datetime.now(UTC))

    with mock.patch.object(execution, "_minute_of_day_et", lambda _dt: 11 * 60):
        run_def = _run_p3_supervisor(
            tmp_path / "e2e_defer",
            sims,
            session="RTH",
            data_client=_DynQuotes(),
            scan_doc=scan_doc,
            cadence=0.0,
            ticks=3,
            script={1: tick_1_ratchet_and_defer},
        )
    assert run_def.coverage["unprotected_shares_count"] == 0
    assert run_def.coverage["natively_protected_shares"] == 1000
    assert run_def.status["entry_hold"]["held"] is False
    assert all(
        "UNCOVERED_NO_QTY_AVAILABLE" not in act
        for act in run_def.status["stop_coverage"]["last_actions"]
    )

    # Begin a separate quiet-tape lifecycle with a witnessed working stop before the cancel.
    sim.complete_cancel()
    rej_dir = tmp_path / "rej_paper"
    rej_dir.mkdir(parents=True, exist_ok=True)
    farm2 = pf.PaperFarmCoordinator(
        rej_dir,
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(start=rth_11am),
            "ALPACA_PA3": FaultInjectingAlpacaSim(start=rth_11am),
        },
    )
    lane2 = farm2.lanes["ALPACA_PA1"]
    runner.refresh_accounts(farm2, sim.now, "RTH", publish=False)
    guards2: dict[str, execution.Guard] = {}
    (g2,) = execution.adopt_unmanaged_broker_positions(
        farm2, guards2, session="RTH", now_utc=sim.now
    )
    assert g2.last_trade_ts is None
    sim.defer_cancels(show_pending_cancel=True)
    sim.cancel_order_by_id(g2.child.id)
    # Pending-cancel stop covers 1000 shares even with last_trade_ts is None.
    assert (
        execution.ensure_native_protective_stops(farm2, guards2, session="RTH", now_utc=sim.now)
        == []
    )
    cov_pc = execution.build_lossless_coverage_record(
        farm2,
        guards2,
        {"ALPACA_PA1": {"NVDA": sim.get_open_position("NVDA")}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        session="RTH",
        now_utc=sim.now,
        last_feed_trade={},
    )
    assert cov_pc["unprotected_shares_count"] == 0
    assert cov_pc["natively_protected_shares"] == 1000
    assert cov_pc["entry_hold_positions"] == []

    # Reject the resize and the recovery stop after an IOC fill. The old stop stays.
    sim.clear_faults()
    sim.complete_cancel()
    execution.ensure_native_protective_stops(farm2, guards2, session="RTH", now_utc=sim.now)
    g2.lock_tier = 2
    g2.stop = Decimal("103.50")
    g2.last_pyramid_mono = 0.0
    g2.last_stop_replace_mono = 0.0

    orig_submit = lane2.broker_submit

    def reject_pooled_stop(req: Any, **kwargs: Any) -> Any:
        res = orig_submit(req, **kwargs)
        if getattr(req, "stop_price", None) is not None and kwargs.get("intent") == "PROTECTIVE":
            sim.reject_order(res.id)
            return sim.inspect_order(res.id)
        return res

    with (
        mock.patch.object(sim, "wash_trade_protection", False),
        mock.patch.object(lane2, "broker_replace", return_value=SimpleNamespace(status="rejected")),
        mock.patch.object(lane2, "broker_submit", reject_pooled_stop),
    ):
        rej_res = execution.execute_house_money_pyramid_tranche(
            lane2,
            g2,
            session="RTH",
            now_utc=sim.now,
            quote_price=Decimal("105.00"),
            spread_bps=Decimal("2.0"),
            macro_regime=1,
            conviction_score=Decimal("88"),
            realized_vol_annual=Decimal("0.15"),
            stress_vix_level=Decimal("16"),
        )
    assert rej_res["ok"] is False
    assert rej_res["reason"] == "PYRAMID_PROTECTIVE_EXIT"
    assert lane2.counters["pyramid_stop_attach_refused_total"] == 2
    assert g2.protection_fault_code is None  # Record the refusals without a new PAPER gate.
    assert rej_res["protection_pending"] is True
    assert Decimal(str(sim.get_open_position("NVDA").qty)) == 1000
    assert g2.child is not None and Decimal(str(g2.child.qty)) == 1000


@pytest.mark.parametrize("documented", [True, False])
def test_pyramid_realized_drawdown_fuse_veto_without_external_breaker(
    tmp_path: pathlib.Path,
    documented: bool,
) -> None:
    """Unspecified calls keep the fuse. PAPER reports it and protects the combined size."""
    plan = conv.evaluate_house_money_pyramid_tranche(
        _make_pyramid_input(already_realized_pnl_usd=Decimal("-1500.00")),
        drawdown_breaker=None,
    )
    assert plan.allowed is False
    assert plan.blocked_reason == "DAILY_DRAWDOWN_FUSE_TRIPPED"

    rth_11am = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    sim = FaultInjectingAlpacaSim(start=rth_11am, session="RTH", wash_trade_model="documented")
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    sim.set_price("NVDA", "105.00")
    sim.open_position("NVDA", 1000, "100.00")
    paper_dir = tmp_path / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    farm = pf.PaperFarmCoordinator(
        paper_dir,
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(start=rth_11am),
            "ALPACA_PA3": FaultInjectingAlpacaSim(start=rth_11am),
        },
    )
    lane = farm.lanes["ALPACA_PA1"]
    runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    lane._evaluate_daily_fuse(sim.now, Decimal("98400"), Decimal("100000"), None)
    assert lane.breaker.tripped
    from tier0_sota.live.compounding_feedback import COMPOUNDING_FEEDBACK_MANIFEST_FILENAME

    (paper_dir / COMPOUNDING_FEEDBACK_MANIFEST_FILENAME).write_text("{")
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(
        farm, guards, session="RTH", now_utc=sim.now
    )
    guard.lock_tier = 2
    guard.stop = Decimal("103.50")
    # Only the positive control models a venue allowing a covered IOC.
    if not documented:
        sim.wash_trade_protection = False
        sim.replace_pending = "never"
    sim.reset_call_log()
    res = execution.execute_house_money_pyramid_tranche(
        lane,
        guard,
        session="RTH",
        now_utc=sim.now,
        quote_price=Decimal("105.00"),
        spread_bps=Decimal("2.0"),
        macro_regime=1,
        conviction_score=Decimal("88"),
        realized_vol_annual=Decimal("0.15"),
        stress_vix_level=Decimal("16"),
        already_realized_pnl_usd=Decimal("-1500.00"),
    )
    report = res["compounding_feedback_policy_observation"]
    assert "K2_HOUSE_MONEY_ADD" in report["breaches"]
    assert report["breaker"]["would_block"] is True
    assert report["verdict"]["would_block"] is True
    if documented:
        assert res["reason"] == "PYRAMID_DECLINED_WASH_TRADE"
        assert report["effect"]["admitted"] is False
        assert not sim.calls("submit_order") and not sim.calls("cancel_order_by_id")
        assert guard.child is not None and int(guard.child.qty) == 1000
        return
    assert res["ok"] is True and res["total_qty_after"] > 1000
    assert report["effect"]["admitted"] is True
    assert guard.child is not None and int(guard.child.qty) == res["total_qty_after"]
    assert guard.stop >= Decimal("103.50")
    assert res["plan"].worst_case_account_drawdown_pct >= Decimal("0.015")


def test_multi_symbol_eod_1550_regt_trim_account_aggregate_and_concurrent_pyramid(
    tmp_path: pathlib.Path,
) -> None:
    """15:50 ET Reg-T trim enforces <= 2.0x aggregate account notional across all symbols."""
    from tests.test_live_tiers import _run_p3_supervisor

    snap = conv.extract_broker_margin_snapshot(_make_trade_account(equity="100000"))
    assert snap is not None
    nvda_pol = conv.extract_asset_margin_policy(
        _make_asset("NVDA", margin_requirement_long="25"), side="LONG"
    )
    amd_short_pol = conv.extract_asset_margin_policy(
        _make_asset("AMD", margin_requirement_short="30"), side="SHORT"
    )

    # Pure planner: LONG + SHORT + unmanaged fixed position strictly <= $200,000 cap.
    pure_plans = conv.plan_account_eod_regt_trims(
        positions=[
            conv.AccountRegTPositionInput(
                symbol="NVDA",
                side="LONG",
                current_qty=1200,
                mark_price=Decimal("100.00"),
                asset_policy=nvda_pol,
                trimmable=True,
            ),
            conv.AccountRegTPositionInput(
                symbol="AMD",
                side="SHORT",
                current_qty=1000,
                mark_price=Decimal("100.00"),
                asset_policy=amd_short_pol,
                trimmable=True,
            ),
            conv.AccountRegTPositionInput(
                symbol="MSFT",
                side="LONG",
                current_qty=400,
                mark_price=Decimal("100.00"),
                asset_policy=None,
                trimmable=False,
            ),
        ],
        snapshot=snap,
        minute_of_day_et=950,
    )
    assert pure_plans["NVDA"].trim_required is True
    assert pure_plans["AMD"].trim_required is True
    assert pure_plans["MSFT"].trim_required is False
    total_planned = (
        pure_plans["NVDA"].remaining_notional_usd
        + pure_plans["AMD"].remaining_notional_usd
        + pure_plans["MSFT"].remaining_notional_usd
    )
    assert total_planned <= Decimal("200000.00")

    # (a) Challenger Bug 1 (3.5b): $180k NVDA + $180k SOXX = $360k (3.60x) on $100k equity.
    trim_utc = datetime(2026, 11, 30, 20, 50, tzinfo=UTC)  # 15:50 ET
    sim = FaultInjectingAlpacaSim(
        start=trim_utc,
        session="RTH",
        wash_trade_model="documented",
        replace_pending="until_time_passes",
    )
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    sim.set_asset("SOXX", marginable=True, margin_requirement_long="25")
    sim.set_price("NVDA", "100.00")
    sim.set_price("SOXX", "200.00")
    sim.open_position("NVDA", 1800, "100.00")
    sim.open_position("SOXX", 900, "200.00")

    paper_dir = tmp_path / "multi_sym"
    paper_dir.mkdir(parents=True, exist_ok=True)
    farm = pf.PaperFarmCoordinator(
        paper_dir,
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(start=trim_utc),
            "ALPACA_PA3": FaultInjectingAlpacaSim(start=trim_utc),
        },
    )
    runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    guards: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH", now_utc=sim.now)
    for g in guards.values():
        g.last_stop_replace_mono = 0.0
        g.last_price_mono = 1e12

    res_t1 = execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now)
    assert set(res_t1) == {
        "ALPACA_PA1:NVDA:REGT_TRIM_STOP_RESIZE_PENDING",
        "ALPACA_PA1:SOXX:REGT_TRIM_STOP_RESIZE_PENDING",
    }
    assert guards["NVDA"].regt_trim_target_qty == 1000
    assert guards["SOXX"].regt_trim_target_qty == 500
    assert (
        execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now) == []
    )

    # Settle stop resizes, then submit trims with auto_fill=False first to verify zero duplicates.
    sim.advance(1)
    sim.auto_fill = False
    res_t2 = execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now)
    assert set(res_t2) == {
        "ALPACA_PA1:NVDA:REGT_TRIM_SUBMITTED",
        "ALPACA_PA1:SOXX:REGT_TRIM_SUBMITTED",
    }
    res_t3 = execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now)
    assert set(res_t3) == {
        "ALPACA_PA1:NVDA:REGT_TRIM_IN_FLIGHT",
        "ALPACA_PA1:SOXX:REGT_TRIM_IN_FLIGHT",
    }
    cov_inflight = execution.build_lossless_coverage_record(
        farm,
        guards,
        {
            "ALPACA_PA1": {p.symbol: p for p in sim.get_all_positions()},
            "ALPACA_PA2": {},
            "ALPACA_PA3": {},
        },
        session="RTH",
        now_utc=sim.now,
        last_feed_trade={DataFeed.SIP: sim.now},
    )
    assert cov_inflight["unprotected_shares_count"] == 1200
    assert cov_inflight["entry_unprotected_shares_count"] == 0
    for row in cov_inflight["share_protection_table"]:
        assert row["unprotected_shares_count"] == row["exit_in_flight_shares"]
        assert (
            row["unprotected_shares_count"] + row["natively_protected_shares"]
            == row["whole_shares"]
        )

    sim.auto_fill = True
    sim.advance(1)
    execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now)
    nvda_after = int(Decimal(str(sim.get_open_position("NVDA").qty)))
    soxx_after = int(Decimal(str(sim.get_open_position("SOXX").qty)))
    total_after = Decimal(nvda_after) * Decimal("100.00") + Decimal(soxx_after) * Decimal("200.00")
    assert total_after <= Decimal("200000.00")
    assert nvda_after == 1000 and soxx_after == 500

    # (b) Challenger Bug 1 (3.5c): concurrent RTH pyramids on NVDA & SOXX -> 15:50 ET trim <= 2.0x.
    rth_11am = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    sim_e2e = FaultInjectingAlpacaSim(
        start=rth_11am,
        session="RTH",
        wash_trade_model="documented",
        replace_pending="until_time_passes",
    )
    sim_e2e.set_account(equity="190000", last_equity="190000", multiplier="4")
    sim_e2e.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    sim_e2e.set_asset("SOXX", marginable=True, margin_requirement_long="25")
    sim_e2e.set_price("NVDA", "125.00")
    sim_e2e.set_price("SOXX", "250.00")
    sim_e2e.open_position("NVDA", 1500, "120.00")
    sim_e2e.open_position("SOXX", 750, "240.00")
    sims_e2e = {
        "ALPACA_PA1": sim_e2e,
        "ALPACA_PA2": FaultInjectingAlpacaSim(start=rth_11am, session="RTH"),
        "ALPACA_PA3": FaultInjectingAlpacaSim(start=rth_11am, session="RTH"),
    }
    scan_doc = {
        "schema_version": "tier0.movers.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "macro_regime": {
            "regime": 1,
            "crash_detected": False,
            "vix_available": True,
            "stress_vix_level": 16.0,
        },
        "entries": [
            {
                "symbol": "NVDA",
                "side": "BUY",
                "session": "RTH",
                "extreme_mover_eligible": False,
                "last_price": 125.0,
                "natr_pct": 0.012,
                "spread_bps": 2.0,
                "research_conviction_score": 88.0,
                "realized_vol_annual": 0.15,
                "target_vol_annual": 0.20,
            },
            {
                "symbol": "SOXX",
                "side": "BUY",
                "session": "RTH",
                "extreme_mover_eligible": False,
                "last_price": 250.0,
                "natr_pct": 0.012,
                "spread_bps": 2.0,
                "research_conviction_score": 88.0,
                "realized_vol_annual": 0.15,
                "target_vol_annual": 0.20,
            },
        ],
    }

    class _MultiQuotes:
        def get_stock_latest_quote(self, request: Any) -> dict[str, Any]:
            raw = request.symbol_or_symbols
            syms = [raw] if isinstance(raw, str) else list(raw)
            out: dict[str, Any] = {}
            for s in syms:
                px = 125.0 if str(s) == "NVDA" else 250.0
                out[str(s)] = SimpleNamespace(
                    bid_price=px - 0.01, ask_price=px + 0.01, timestamp=datetime.now(UTC)
                )
            return out

    et_min = {"val": 11 * 60}

    def m_tick_1_ratchet(ctx: SimpleNamespace) -> None:
        runner.refresh_accounts(ctx.farm, sim_e2e.now, "RTH", publish=False)
        for sym_k, px_s in (("NVDA", "125.00"), ("SOXX", "250.00")):
            g = ctx.guards[sym_k]
            g.last_stop_replace_mono = 0.0
            ctx.sip.deliver(sym_k, px_s, datetime.now(UTC))
        sim_e2e.advance(1)
        for sym_k in ("NVDA", "SOXX"):
            ctx.guards[sym_k].fetch()

    def m_tick_2_pyramid(ctx: SimpleNamespace) -> None:
        for sym_k, px_s in (("NVDA", "125.00"), ("SOXX", "250.00")):
            g = ctx.guards[sym_k]
            g.last_stop_replace_mono = 0.0
            g.last_pyramid_mono = 0.0
            with (
                mock.patch.object(sim_e2e, "wash_trade_protection", False),
                mock.patch.object(sim_e2e, "replace_pending", "never"),
            ):
                ctx.sip.deliver(sym_k, px_s, datetime.now(UTC))

    def m_tick_3_trim(ctx: SimpleNamespace) -> None:
        et_min["val"] = 950
        sim_e2e.set_time(trim_utc)
        for sym_k in ("NVDA", "SOXX"):
            ctx.guards[sym_k].last_stop_replace_mono = 0.0

    def m_tick_4_settle(ctx: SimpleNamespace) -> None:
        sim_e2e.advance(1)

    with mock.patch.object(execution, "_minute_of_day_et", lambda _dt: et_min["val"]):
        run_multi = _run_p3_supervisor(
            tmp_path / "multi_e2e",
            sims_e2e,
            session="RTH",
            data_client=_MultiQuotes(),
            scan_doc=scan_doc,
            cadence=0.0,
            ticks=6,
            script={
                1: m_tick_1_ratchet,
                2: m_tick_2_pyramid,
                3: m_tick_3_trim,
                4: m_tick_4_settle,
                5: m_tick_4_settle,
            },
        )
    assert run_multi.farm.lanes["ALPACA_PA1"].counters.get("house_money_pyramids", 0) == 2
    assert run_multi.farm.lanes["ALPACA_PA1"].counters.get("regt_eod_trims", 0) >= 1
    nvda_e2e_qty = Decimal(str(sim_e2e.get_open_position("NVDA").qty))
    soxx_e2e_qty = Decimal(str(sim_e2e.get_open_position("SOXX").qty))
    final_e2e_equity = Decimal(str(sim_e2e.get_account().equity))
    final_e2e_notional = nvda_e2e_qty * Decimal("125.00") + soxx_e2e_qty * Decimal("250.00")
    assert final_e2e_notional <= final_e2e_equity * Decimal("2.00")
    assert run_multi.status["supervision_faults"]["process"] == 0
    assert run_multi.coverage["unprotected_shares_count"] == 0


def test_eod_regt_trim_stop_replace_rejected_preserves_working_child_and_ratchet(
    tmp_path: pathlib.Path,
) -> None:
    """Synchronous rejected broker_replace in EOD Reg-T trim preserves child & ratcheting."""
    trim_utc = datetime(2026, 11, 30, 20, 50, tzinfo=UTC)
    sim = FaultInjectingAlpacaSim(
        start=trim_utc, session="RTH", wash_trade_model="documented", replace_pending="never"
    )
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    sim.set_price("NVDA", "133.33")
    sim.open_position("NVDA", 3000, "133.33")

    paper_dir = tmp_path / "rej_replace"
    paper_dir.mkdir(parents=True, exist_ok=True)
    farm = pf.PaperFarmCoordinator(
        paper_dir,
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(start=trim_utc),
            "ALPACA_PA3": FaultInjectingAlpacaSim(start=trim_utc),
        },
    )
    lane = farm.lanes["ALPACA_PA1"]
    runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(
        farm, guards, session="RTH", now_utc=sim.now
    )
    execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now)
    assert guard.child is not None
    orig_child_id = str(guard.child.id)
    orig_child_status = guard.child.status.value
    assert orig_child_status in {"new", "accepted"}
    orig_stop_px = Decimal(str(guard.child.stop_price))

    guard.last_stop_replace_mono = 0.0
    sim.reject_next_order(1)
    res_rej = execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now)
    assert res_rej == ["ALPACA_PA1:NVDA:REGT_TRIM_STOP_RESIZE_REJECTED"]
    assert lane.counters.get("stop_resizes", 0) == 0
    assert lane.counters.get("stop_attach_faults", 0) == 1
    assert guard.stop_attach_fault_count == 1
    assert guard.next_stop_attach_mono > 0.0
    assert guard.regt_trim_target_qty is None
    assert guard.child is not None
    assert str(guard.child.id) == orig_child_id
    assert guard.child.status.value in {"new", "accepted"}

    # Native ratcheting via Guard.on_price must keep working on the intact working stop.
    sim.set_price("NVDA", "145.00")
    execution.drive_guard_price(guard, Decimal("145.00"), "RTH", trade_ts=sim.now, now_utc=sim.now)
    sim.advance(1)
    guard.fetch()
    assert guard.stop > orig_stop_px
    open_stops = [
        o for o in sim.inspect_orders("open", "NVDA") if o.client_order_id.startswith("stop-")
    ]
    assert len(open_stops) == 1
    assert Decimal(str(open_stops[0].stop_price)) > orig_stop_px
    cov = execution.build_lossless_coverage_record(
        farm,
        guards,
        {"ALPACA_PA1": {"NVDA": sim.get_open_position("NVDA")}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        session="RTH",
        now_utc=sim.now,
        last_feed_trade={DataFeed.SIP: sim.now},
    )
    assert cov["unprotected_shares_count"] == 0


def test_eod_regt_trim_zero_cap_tight_rate_budget_preserves_stop_protection(
    tmp_path: pathlib.Path,
) -> None:
    """remaining_qty == 0 with only 1 exit token left preserves resting stop & 0 unprotected."""
    trim_utc = datetime(2026, 11, 30, 20, 50, tzinfo=UTC)
    sim = FaultInjectingAlpacaSim(start=trim_utc, session="RTH", wash_trade_model="documented")
    sim.set_account(equity="100", last_equity="100", multiplier="1")
    sim.set_asset("NVDA", marginable=False)
    sim.set_price("NVDA", "150.00")
    sim.open_position("NVDA", 1, "150.00")

    paper_dir = tmp_path / "tight_budget"
    paper_dir.mkdir(parents=True, exist_ok=True)
    farm = pf.PaperFarmCoordinator(
        paper_dir,
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(start=trim_utc),
            "ALPACA_PA3": FaultInjectingAlpacaSim(start=trim_utc),
        },
    )
    lane = farm.lanes["ALPACA_PA1"]
    runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(
        farm, guards, session="RTH", now_utc=sim.now
    )
    execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now)
    assert len(sim.inspect_orders("open", "NVDA")) == 1

    # Leave exactly 1 exit token in rate_budget (2 needed: cancel stop + submit market flatten).
    now_ts = sim.now.timestamp()
    _leave_exit_tokens_for_the_trim(lane, now_ts, 1)

    res_def = execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now)
    assert res_def == ["ALPACA_PA1:NVDA:REGT_TRIM_DEFERRED_RATE_BUDGET"]
    assert guard.triggered is False
    assert guard.reverse_flatten is False
    assert guard.regt_trim_target_qty is None
    assert len(sim.inspect_orders("open", "NVDA")) == 1

    execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now)
    cov = execution.build_lossless_coverage_record(
        farm,
        guards,
        {"ALPACA_PA1": {"NVDA": sim.get_open_position("NVDA")}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        session="RTH",
        now_utc=sim.now,
        last_feed_trade={},
    )
    assert cov["unprotected_shares_count"] == 0
    assert cov["entry_hold_positions"] == []

    # Once budget refills (>= 2 exit slots), full flatten executes cleanly.
    _refill_trim_budget(lane)
    res_flat = execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now)
    assert res_flat == ["ALPACA_PA1:NVDA:REGT_TRIM_FULL_FLATTEN"]
    sim.advance(1)
    assert sim.inspect_position("NVDA") is None


def test_eod_regt_trim_partial_keep_tight_rate_budget_preserves_stop_protection(
    tmp_path: pathlib.Path,
) -> None:
    """remaining_qty >= 1 with 1 exit token left preserves full stop & 0 unprotected."""
    trim_utc = datetime(2026, 11, 30, 20, 50, tzinfo=UTC)
    sim = FaultInjectingAlpacaSim(
        start=trim_utc, session="RTH", wash_trade_model="documented", replace_pending="never"
    )
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    sim.set_price("NVDA", "133.33")
    sim.open_position("NVDA", 3000, "133.33")

    paper_dir = tmp_path / "tight_budget_partial"
    paper_dir.mkdir(parents=True, exist_ok=True)
    farm = pf.PaperFarmCoordinator(
        paper_dir,
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(start=trim_utc),
            "ALPACA_PA3": FaultInjectingAlpacaSim(start=trim_utc),
        },
    )
    lane = farm.lanes["ALPACA_PA1"]
    runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(
        farm, guards, session="RTH", now_utc=sim.now
    )
    execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now)
    open_before = [
        o for o in sim.inspect_orders("open", "NVDA") if o.client_order_id.startswith("stop-")
    ]
    assert len(open_before) == 1
    assert int(Decimal(str(open_before[0].qty))) == 3000

    # Leave exactly 1 exit token in rate_budget (2 needed: resize stop + submit trim).
    guard.last_stop_replace_mono = 0.0
    now_ts = sim.now.timestamp()
    _leave_exit_tokens_for_the_trim(lane, now_ts, 1)

    pairs: execution._BrokerPairs = {}
    res_def = execution.reconcile_eod_regt_trims(
        farm, guards, session="RTH", now_utc=sim.now, coverage_pairs=pairs
    )
    assert res_def == ["ALPACA_PA1:NVDA:REGT_TRIM_DEFERRED_RATE_BUDGET"]
    assert guard.regt_trim_target_qty is None
    assert lane.counters.get("stop_resizes", 0) == 0
    assert len(lane.rate_budget._timestamps) == lane.rate_budget.max_rpm - 1

    # Resting 3000-share stop must remain untouched and quiet-tape coverage must stay 100%.
    open_mid = [
        o for o in sim.inspect_orders("open", "NVDA") if o.client_order_id.startswith("stop-")
    ]
    assert len(open_mid) == 1
    assert int(Decimal(str(open_mid[0].qty))) == 3000

    # As in the supervisor, reuse the synthetic pair from the non-mutating trim pass.
    assert "ALPACA_PA1" in pairs
    assert (
        execution.ensure_native_protective_stops(
            farm, guards, session="RTH", now_utc=sim.now, snapshots=pairs
        )
        == []
    )
    cov = execution.build_lossless_coverage_record(
        farm,
        guards,
        {"ALPACA_PA1": {"NVDA": sim.get_open_position("NVDA")}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        session="RTH",
        now_utc=sim.now,
        last_feed_trade={},
    )
    assert cov["unprotected_shares_count"] == 0
    assert cov["entry_hold_positions"] == []

    # Once budget refills (>= 2 exit slots), stop resizes and trim submits cleanly to 1500.
    _refill_trim_budget(lane)
    guard.last_stop_replace_mono = 0.0
    res_trim = execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now)
    assert res_trim == ["ALPACA_PA1:NVDA:REGT_TRIM_SUBMITTED"]
    sim.advance(1)
    assert int(Decimal(str(sim.get_open_position("NVDA").qty))) == 1500
    execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now)
    open_after = [
        o for o in sim.inspect_orders("open", "NVDA") if o.client_order_id.startswith("stop-")
    ]
    assert len(open_after) == 1
    assert int(Decimal(str(open_after[0].qty))) == 1500
    cov_after = execution.build_lossless_coverage_record(
        farm,
        guards,
        {"ALPACA_PA1": {"NVDA": sim.get_open_position("NVDA")}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        session="RTH",
        now_utc=sim.now,
        last_feed_trade={},
    )
    assert cov_after["unprotected_shares_count"] == 0


def test_eod_regt_trim_multi_fixed_stops_preserves_zero_unprotected_in_supervisor(
    tmp_path: pathlib.Path,
) -> None:
    """Split fixed stops (ext 2000 + own 1000) shrink ext first so unprotected stays 0."""
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import StopOrderRequest
    from tests.test_live_tiers import _run_p3_supervisor

    trim_utc = datetime(2026, 11, 30, 20, 50, tzinfo=UTC)  # 15:50 ET
    sim = FaultInjectingAlpacaSim(
        start=trim_utc, session="RTH", wash_trade_model="documented", replace_pending="never"
    )
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    sim.set_price("NVDA", "133.33")
    sim.open_position("NVDA", 3000, "133.33")
    sim.submit_order(
        StopOrderRequest(
            symbol="NVDA",
            qty=2000,
            side=OrderSide.SELL,
            stop_price=130.00,
            time_in_force=TimeInForce.GTC,
            client_order_id="ext-stop-nvda-1",
        )
    )

    sims = {
        "ALPACA_PA1": sim,
        "ALPACA_PA2": FaultInjectingAlpacaSim(start=trim_utc, session="RTH"),
        "ALPACA_PA3": FaultInjectingAlpacaSim(start=trim_utc, session="RTH"),
    }

    def tick_settle(_ctx: SimpleNamespace) -> None:
        sim.advance(1)

    with mock.patch.object(execution, "_minute_of_day_et", lambda _dt: 950):
        run = _run_p3_supervisor(
            tmp_path / "split_fixed_sup",
            sims,
            session="RTH",
            cadence=0.0,
            ticks=3,
            script={1: tick_settle, 2: tick_settle, 3: tick_settle},
        )
    assert run.coverage["unprotected_shares_count"] == 0
    assert run.status["entry_hold"]["held"] is False
    assert run.status["entry_hold"]["holds_total"] == 0
    assert int(Decimal(str(sim.get_open_position("NVDA").qty))) == 1500
    open_stops = sim.inspect_orders("open", "NVDA")
    assert sum(int(Decimal(str(o.qty))) for o in open_stops) == 1500


def test_eod_regt_trim_trailing_plus_fixed_stop_replaces_or_cancels_cleanly(
    tmp_path: pathlib.Path,
) -> None:
    """Trailing stop + harness stop never drops own stop to wedge in REGT_TRIM_NO_FIXED_STOP."""
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import TrailingStopOrderRequest

    trim_utc = datetime(2026, 11, 30, 20, 50, tzinfo=UTC)
    sim = FaultInjectingAlpacaSim(
        start=trim_utc,
        session="RTH",
        wash_trade_model="documented",
        replace_pending="until_time_passes",
    )
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    sim.set_price("NVDA", "133.33")
    sim.open_position("NVDA", 3000, "133.33")
    sim.submit_order(
        TrailingStopOrderRequest(
            symbol="NVDA",
            qty=2000,
            side=OrderSide.SELL,
            trail_percent=2.0,
            time_in_force=TimeInForce.GTC,
            client_order_id="ext-trail-nvda-1",
        )
    )

    paper_dir = tmp_path / "trail_plus_fixed"
    paper_dir.mkdir(parents=True, exist_ok=True)
    farm = pf.PaperFarmCoordinator(
        paper_dir,
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(start=trim_utc),
            "ALPACA_PA3": FaultInjectingAlpacaSim(start=trim_utc),
        },
    )
    runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(
        farm, guards, session="RTH", now_utc=sim.now
    )
    execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now)
    guard.last_stop_replace_mono = 0.0

    r1 = execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now)
    assert "ALPACA_PA1:NVDA:REGT_TRIM_NO_FIXED_STOP" not in r1
    assert r1 == ["ALPACA_PA1:NVDA:REGT_TRIM_SUBMITTED"]
    assert (
        execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now) == []
    )

    cov1 = execution.build_lossless_coverage_record(
        farm,
        guards,
        {"ALPACA_PA1": {"NVDA": sim.get_open_position("NVDA")}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        session="RTH",
        now_utc=sim.now,
        last_feed_trade={},
    )
    assert cov1["unprotected_shares_count"] == 0
    assert cov1["entry_hold_positions"] == []

    sim.advance(1)
    assert int(Decimal(str(sim.get_open_position("NVDA").qty))) == 1500
    cov2 = execution.build_lossless_coverage_record(
        farm,
        guards,
        {"ALPACA_PA1": {"NVDA": sim.get_open_position("NVDA")}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        session="RTH",
        now_utc=sim.now,
        last_feed_trade={},
    )
    assert cov2["unprotected_shares_count"] == 0
    assert cov2["natively_protected_shares"] == 1500

    # Also verify direct trailing-stop qty replace succeeds in one mutation when broker supports it.
    sim_sup = FaultInjectingAlpacaSim(
        start=trim_utc, session="RTH", wash_trade_model="documented", replace_pending="never"
    )
    sim_sup.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim_sup.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    sim_sup.set_price("NVDA", "133.33")
    sim_sup.open_position("NVDA", 3000, "133.33")
    trail_ord = sim_sup.submit_order(
        TrailingStopOrderRequest(
            symbol="NVDA",
            qty=2000,
            side=OrderSide.SELL,
            trail_percent=2.0,
            time_in_force=TimeInForce.GTC,
            client_order_id="ext-trail-sup-1",
        )
    )
    sup_dir = tmp_path / "trail_replace_supported"
    sup_dir.mkdir(parents=True, exist_ok=True)
    sup_farm = pf.PaperFarmCoordinator(
        sup_dir,
        alpaca_clients={
            "ALPACA_PA1": sim_sup,
            "ALPACA_PA2": FaultInjectingAlpacaSim(start=trim_utc),
            "ALPACA_PA3": FaultInjectingAlpacaSim(start=trim_utc),
        },
    )
    sup_lane = sup_farm.lanes["ALPACA_PA1"]
    runner.refresh_accounts(sup_farm, sim_sup.now, "RTH", publish=False)
    sup_guards: dict[str, execution.Guard] = {}
    (sup_guard,) = execution.adopt_unmanaged_broker_positions(
        sup_farm, sup_guards, session="RTH", now_utc=sim_sup.now
    )
    execution.ensure_native_protective_stops(
        sup_farm, sup_guards, session="RTH", now_utc=sim_sup.now
    )
    sup_guard.last_stop_replace_mono = 0.0

    orig_broker_replace = sup_lane.broker_replace

    def _replace_with_trail_support(order_id: Any, req: Any) -> Any:
        if str(order_id) == str(trail_ord.id):
            sim_sup.external_cancel(trail_ord.id)
            return sim_sup.submit_order(
                TrailingStopOrderRequest(
                    symbol="NVDA",
                    qty=int(req.qty),
                    side=OrderSide.SELL,
                    trail_percent=2.0,
                    time_in_force=TimeInForce.GTC,
                    client_order_id=str(req.client_order_id or f"ext-trail-rep-{uuid4().hex[:8]}"),
                )
            )
        return orig_broker_replace(order_id, req)

    with mock.patch.object(sup_lane, "broker_replace", side_effect=_replace_with_trail_support):
        r_sup = execution.reconcile_eod_regt_trims(
            sup_farm, sup_guards, session="RTH", now_utc=sim_sup.now
        )
    assert r_sup == ["ALPACA_PA1:NVDA:REGT_TRIM_SUBMITTED"]
    assert sup_lane.counters.get("stop_resizes", 0) == 1
    assert sup_lane.counters.get("stop_releases", 0) == 0
    sim_sup.advance(1)
    assert int(Decimal(str(sim_sup.get_open_position("NVDA").qty))) == 1500
    cov_sup = execution.build_lossless_coverage_record(
        sup_farm,
        sup_guards,
        {
            "ALPACA_PA1": {"NVDA": sim_sup.get_open_position("NVDA")},
            "ALPACA_PA2": {},
            "ALPACA_PA3": {},
        },
        session="RTH",
        now_utc=sim_sup.now,
        last_feed_trade={},
    )
    assert cov_sup["unprotected_shares_count"] == 0
    assert cov_sup["natively_protected_shares"] == 1500


def test_eod_regt_trim_multi_symbol_pending_replace_reserves_followup_exit_budget(
    tmp_path: pathlib.Path,
) -> None:
    """Two symbols with 3 exit tokens under pending_replace reserve NVDA trim & defer SOXX."""
    trim_utc = datetime(2026, 11, 30, 20, 50, tzinfo=UTC)
    sim = FaultInjectingAlpacaSim(
        start=trim_utc,
        session="RTH",
        wash_trade_model="documented",
        replace_pending="until_time_passes",
    )
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    sim.set_asset("SOXX", marginable=True, margin_requirement_long="25")
    sim.set_price("NVDA", "100.00")
    sim.set_price("SOXX", "200.00")
    sim.open_position("NVDA", 1800, "100.00")
    sim.open_position("SOXX", 900, "200.00")

    paper_dir = tmp_path / "pending_2sym_3tok"
    paper_dir.mkdir(parents=True, exist_ok=True)
    farm = pf.PaperFarmCoordinator(
        paper_dir,
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(start=trim_utc),
            "ALPACA_PA3": FaultInjectingAlpacaSim(start=trim_utc),
        },
    )
    lane = farm.lanes["ALPACA_PA1"]
    runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    guards: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH", now_utc=sim.now)
    execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now)
    for g in guards.values():
        g.last_stop_replace_mono = 0.0

    # Three slots cover the fresh by-ID read, stop resize and reserved follow-up trim.
    now_ts = sim.now.timestamp()
    _leave_exit_tokens_for_the_trim(lane, now_ts, 3)

    r1 = execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now)
    assert set(r1) == {
        "ALPACA_PA1:NVDA:REGT_TRIM_STOP_RESIZE_PENDING",
        "ALPACA_PA1:SOXX:REGT_TRIM_DEFERRED_RATE_BUDGET",
    }
    assert guards["NVDA"].regt_trim_reserved_exit_ts is not None
    assert guards["SOXX"].regt_trim_target_qty is None
    assert not lane.rate_budget.try_consume(now_ts, is_exit=True)

    cov1 = execution.build_lossless_coverage_record(
        farm,
        guards,
        {
            "ALPACA_PA1": {p.symbol: p for p in sim.get_all_positions()},
            "ALPACA_PA2": {},
            "ALPACA_PA3": {},
        },
        session="RTH",
        now_utc=sim.now,
        last_feed_trade={},
    )
    assert cov1["unprotected_shares_count"] == 0
    assert cov1["entry_hold_positions"] == []

    # Complete pending_replace; Tick 2 submits NVDA trim using reserved slot while SOXX stays safe.
    sim.complete_replace()
    r2 = execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now)
    assert set(r2) == {
        "ALPACA_PA1:NVDA:REGT_TRIM_SUBMITTED",
        "ALPACA_PA1:SOXX:REGT_TRIM_DEFERRED_RATE_BUDGET",
    }
    assert guards["NVDA"].regt_trim_reserved_exit_ts is None
    assert not lane.rate_budget.try_consume(now_ts, is_exit=True)
    assert execution.ensure_native_protective_stops(
        farm, guards, session="RTH", now_utc=sim.now
    ) == ["ALPACA_PA1:*:READ_DEFERRED"]
    _refill_trim_budget(lane)
    assert (
        execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now) == []
    )

    cov2 = execution.build_lossless_coverage_record(
        farm,
        guards,
        {
            "ALPACA_PA1": {p.symbol: p for p in sim.get_all_positions()},
            "ALPACA_PA2": {},
            "ALPACA_PA3": {},
        },
        session="RTH",
        now_utc=sim.now,
        last_feed_trade={},
    )
    assert cov2["unprotected_shares_count"] == 0
    assert cov2["entry_hold_positions"] == []


def test_eod_regt_trim_single_symbol_pending_replace_two_token_race_protected(
    tmp_path: pathlib.Path,
) -> None:
    """A by-ID check cannot spend the reserved trim token and strand a smaller stop."""
    trim_utc = datetime(2026, 11, 30, 20, 50, tzinfo=UTC)
    sim = FaultInjectingAlpacaSim(
        start=trim_utc,
        session="RTH",
        wash_trade_model="documented",
        replace_pending="until_time_passes",
    )
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    sim.set_price("NVDA", "133.33")
    sim.open_position("NVDA", 3000, "133.33")

    paper_dir = tmp_path / "pending_1sym_2tok"
    paper_dir.mkdir(parents=True, exist_ok=True)
    farm = pf.PaperFarmCoordinator(
        paper_dir,
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(start=trim_utc),
            "ALPACA_PA3": FaultInjectingAlpacaSim(start=trim_utc),
        },
    )
    lane = farm.lanes["ALPACA_PA1"]
    runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(
        farm, guards, session="RTH", now_utc=sim.now
    )
    execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now)
    guard.last_stop_replace_mono = 0.0

    now_ts = sim.now.timestamp()
    _leave_exit_tokens_for_the_trim(lane, now_ts, 2)

    before = sim.mutating_call_count
    assert execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now) == [
        "ALPACA_PA1:NVDA:REGT_TRIM_DEFERRED_RATE_BUDGET"
    ]
    assert sim.mutating_call_count == before
    assert sum(int(Decimal(str(o.qty))) for o in sim.inspect_orders("open", "NVDA")) == 3000
    _leave_exit_tokens_for_the_trim(lane, now_ts, 3)
    r1 = execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now)
    assert r1 == ["ALPACA_PA1:NVDA:REGT_TRIM_STOP_RESIZE_PENDING"]
    assert guard.regt_trim_reserved_exit_ts is not None
    assert len(lane.rate_budget._timestamps) == lane.rate_budget.max_rpm
    # External caller cannot steal NVDA's committed Tick-2 trim slot.
    assert lane.rate_budget.try_consume(now_ts, is_exit=True) is False

    sim.complete_replace()
    r2 = execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now)
    assert r2 == ["ALPACA_PA1:NVDA:REGT_TRIM_SUBMITTED"]
    assert guard.regt_trim_reserved_exit_ts is None
    cov = execution.build_lossless_coverage_record(
        farm,
        guards,
        {"ALPACA_PA1": {"NVDA": sim.get_open_position("NVDA")}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        session="RTH",
        now_utc=sim.now,
        last_feed_trade={},
    )
    assert cov["unprotected_shares_count"] == 0
    sim.advance(1)
    assert int(Decimal(str(sim.get_open_position("NVDA").qty))) == 1500


def test_eod_regt_trim_two_trailing_plus_fixed_stop_preserves_zero_unprotected(
    tmp_path: pathlib.Path,
) -> None:
    """T2G: 2 trailing (1200+1200) + 1 fixed (600) trims incrementally with 0 unprotected/holds."""
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import TrailingStopOrderRequest
    from tests.test_live_tiers import _run_p3_supervisor

    trim_utc = datetime(2026, 11, 30, 20, 50, tzinfo=UTC)  # 15:50 ET
    sim = FaultInjectingAlpacaSim(
        start=trim_utc, session="RTH", wash_trade_model="documented", replace_pending="never"
    )
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    sim.set_price("NVDA", "200.00")
    sim.open_position("NVDA", 3000, "200.00")
    for idx in (1, 2):
        sim.submit_order(
            TrailingStopOrderRequest(
                symbol="NVDA",
                qty=1200,
                side=OrderSide.SELL,
                trail_percent=2.0,
                time_in_force=TimeInForce.GTC,
                client_order_id=f"tr-{idx}",
            )
        )
    sims = {
        "ALPACA_PA1": sim,
        "ALPACA_PA2": FaultInjectingAlpacaSim(start=trim_utc, session="RTH"),
        "ALPACA_PA3": FaultInjectingAlpacaSim(start=trim_utc, session="RTH"),
    }

    def tick_settle(_ctx: SimpleNamespace) -> None:
        sim.advance(1)

    with mock.patch.object(execution, "_minute_of_day_et", lambda _dt: 950):
        run = _run_p3_supervisor(
            tmp_path / "t2g_2trail_1fixed",
            sims,
            session="RTH",
            cadence=0.0,
            ticks=5,
            script={1: tick_settle, 2: tick_settle, 3: tick_settle, 4: tick_settle},
        )
    assert run.coverage["unprotected_shares_count"] == 0
    assert run.status["entry_hold"]["held"] is False
    assert run.status["entry_hold"]["holds_total"] == 0
    assert int(Decimal(str(sim.get_open_position("NVDA").qty))) == 1000
    assert sum(int(Decimal(str(o.qty))) for o in sim.inspect_orders("open", "NVDA")) == 1000


def test_eod_regt_trim_three_trailing_stops_preserves_zero_unprotected(
    tmp_path: pathlib.Path,
) -> None:
    """T2H: 3 trailing stops (1000x3) trim incrementally with 0 unprotected and 0 holds."""
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import TrailingStopOrderRequest
    from tests.test_live_tiers import _run_p3_supervisor

    trim_utc = datetime(2026, 11, 30, 20, 50, tzinfo=UTC)  # 15:50 ET
    sim = FaultInjectingAlpacaSim(
        start=trim_utc, session="RTH", wash_trade_model="documented", replace_pending="never"
    )
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    sim.set_price("NVDA", "133.33")
    sim.open_position("NVDA", 3000, "133.33")
    for idx in (1, 2, 3):
        sim.submit_order(
            TrailingStopOrderRequest(
                symbol="NVDA",
                qty=1000,
                side=OrderSide.SELL,
                trail_percent=2.0,
                time_in_force=TimeInForce.GTC,
                client_order_id=f"tr-{idx}",
            )
        )
    sims = {
        "ALPACA_PA1": sim,
        "ALPACA_PA2": FaultInjectingAlpacaSim(start=trim_utc, session="RTH"),
        "ALPACA_PA3": FaultInjectingAlpacaSim(start=trim_utc, session="RTH"),
    }

    def tick_settle(_ctx: SimpleNamespace) -> None:
        sim.advance(1)

    with mock.patch.object(execution, "_minute_of_day_et", lambda _dt: 950):
        run = _run_p3_supervisor(
            tmp_path / "t2h_3trail",
            sims,
            session="RTH",
            cadence=0.0,
            ticks=5,
            script={1: tick_settle, 2: tick_settle, 3: tick_settle, 4: tick_settle},
        )
    assert run.coverage["unprotected_shares_count"] == 0
    assert run.status["entry_hold"]["held"] is False
    assert run.status["entry_hold"]["holds_total"] == 0
    assert int(Decimal(str(sim.get_open_position("NVDA").qty))) == 1500
    assert sum(int(Decimal(str(o.qty))) for o in sim.inspect_orders("open", "NVDA")) == 1500


def test_eod_regt_trim_422_deferral_on_two_and_three_fixed_stops_preserves_zero_unprotected(
    tmp_path: pathlib.Path,
) -> None:
    """422 on 2-stop replace (2STOPS_422) and 3-stop 2nd cancel (T2J) keep unprotected == 0."""
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import StopOrderRequest
    from tests.test_live_tiers import _run_p3_supervisor

    trim_utc = datetime(2026, 11, 30, 20, 50, tzinfo=UTC)  # 15:50 ET

    # (a) 2STOPS_422 in _run_p3_supervisor: 2 fixed stops (ext 2000 + own 1000) + 422 on replace.
    sim2 = FaultInjectingAlpacaSim(
        start=trim_utc, session="RTH", wash_trade_model="documented", replace_pending="never"
    )
    sim2.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim2.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    sim2.set_price("NVDA", "133.33")
    sim2.open_position("NVDA", 3000, "133.33")
    sim2.submit_order(
        StopOrderRequest(
            symbol="NVDA",
            qty=2000,
            side=OrderSide.SELL,
            stop_price=130.00,
            time_in_force=TimeInForce.GTC,
            client_order_id="ext-stop-nvda-1",
        )
    )
    sim2.fail_next("replace_order_by_id", 422)
    sims2 = {
        "ALPACA_PA1": sim2,
        "ALPACA_PA2": FaultInjectingAlpacaSim(start=trim_utc, session="RTH"),
        "ALPACA_PA3": FaultInjectingAlpacaSim(start=trim_utc, session="RTH"),
    }

    def tick_2_inject_422(_ctx: SimpleNamespace) -> None:
        sim2.advance(1)
        sim2.fail_next("replace_order_by_id", 422)

    def tick_settle_2(_ctx: SimpleNamespace) -> None:
        sim2.advance(1)

    with mock.patch.object(execution, "_minute_of_day_et", lambda _dt: 950):
        run2 = _run_p3_supervisor(
            tmp_path / "2stops_422",
            sims2,
            session="RTH",
            cadence=0.0,
            ticks=5,
            script={1: tick_2_inject_422, 2: tick_settle_2, 3: tick_settle_2, 4: tick_settle_2},
        )
    assert run2.coverage["unprotected_shares_count"] == 0
    assert run2.status["entry_hold"]["held"] is False
    assert run2.status["entry_hold"]["holds_total"] == 0
    assert int(Decimal(str(sim2.get_open_position("NVDA").qty))) == 1500
    assert sum(int(Decimal(str(o.qty))) for o in sim2.inspect_orders("open", "NVDA")) == 1500

    # (b) T2J: 3 fixed stops (1000x3, remaining_qty=500), 422 on 2nd cancel after 1st succeeds.
    sim3 = FaultInjectingAlpacaSim(
        start=trim_utc, session="RTH", wash_trade_model="documented", replace_pending="never"
    )
    sim3.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim3.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    sim3.set_price("NVDA", "400.00")
    sim3.open_position("NVDA", 3000, "400.00")
    for idx in (1, 2):
        sim3.submit_order(
            StopOrderRequest(
                symbol="NVDA",
                qty=1000,
                side=OrderSide.SELL,
                stop_price=390.00,
                time_in_force=TimeInForce.GTC,
                client_order_id=f"ext-{idx}",
            )
        )
    dir3 = tmp_path / "t2j_3fixed_422"
    dir3.mkdir(parents=True, exist_ok=True)
    farm3 = pf.PaperFarmCoordinator(
        dir3,
        alpaca_clients={
            "ALPACA_PA1": sim3,
            "ALPACA_PA2": FaultInjectingAlpacaSim(start=trim_utc),
            "ALPACA_PA3": FaultInjectingAlpacaSim(start=trim_utc),
        },
    )
    lane3 = farm3.lanes["ALPACA_PA1"]
    runner.refresh_accounts(farm3, sim3.now, "RTH", publish=False)
    guards3: dict[str, execution.Guard] = {}
    (guard3,) = execution.adopt_unmanaged_broker_positions(
        farm3, guards3, session="RTH", now_utc=sim3.now
    )
    execution.ensure_native_protective_stops(farm3, guards3, session="RTH", now_utc=sim3.now)
    guard3.last_stop_replace_mono = 0.0

    orig_cancel = lane3.broker_cancel
    cancel_calls = {"n": 0}

    def _cancel_fail_2nd(order_id: Any) -> Any:
        cancel_calls["n"] += 1
        if cancel_calls["n"] == 2:
            from alpaca.common.exceptions import APIError

            raise APIError('{"code":42210000,"message":"mock 422 on 2nd cancel"}', None)
        return orig_cancel(order_id)

    with mock.patch.object(lane3, "broker_cancel", side_effect=_cancel_fail_2nd):
        execution.reconcile_eod_regt_trims(farm3, guards3, session="RTH", now_utc=sim3.now)
    execution.ensure_native_protective_stops(farm3, guards3, session="RTH", now_utc=sim3.now)
    cov1_q = execution.build_lossless_coverage_record(
        farm3,
        guards3,
        {
            "ALPACA_PA1": {"NVDA": sim3.get_open_position("NVDA")},
            "ALPACA_PA2": {},
            "ALPACA_PA3": {},
        },
        session="RTH",
        now_utc=sim3.now,
        last_feed_trade={},
    )
    assert cov1_q["unprotected_shares_count"] == 0
    assert cov1_q["entry_hold_positions"] == []
    cov1_f = execution.build_lossless_coverage_record(
        farm3,
        guards3,
        {
            "ALPACA_PA1": {"NVDA": sim3.get_open_position("NVDA")},
            "ALPACA_PA2": {},
            "ALPACA_PA3": {},
        },
        session="RTH",
        now_utc=sim3.now,
        last_feed_trade={DataFeed.SIP: sim3.now},
    )
    assert cov1_f["unprotected_shares_count"] == 0
    assert cov1_f["entry_hold_positions"] == []

    # Tick 2 without 422 completes trim down to 500 shares.
    guard3.last_stop_replace_mono = 0.0
    execution.reconcile_eod_regt_trims(farm3, guards3, session="RTH", now_utc=sim3.now)
    execution.ensure_native_protective_stops(farm3, guards3, session="RTH", now_utc=sim3.now)
    assert int(Decimal(str(sim3.get_open_position("NVDA").qty))) == 500
    assert sum(int(Decimal(str(o.qty))) for o in sim3.inspect_orders("open", "NVDA")) == 500


def test_eod_regt_trim_three_fixed_stops_pending_replace_and_defer_cancels_zero_unprotected(
    tmp_path: pathlib.Path,
) -> None:
    """T2F: 3 fixed stops with pending_replace + defer_cancels trim avail_whole cleanly."""
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import StopOrderRequest

    trim_utc = datetime(2026, 11, 30, 20, 50, tzinfo=UTC)  # 15:50 ET
    sim = FaultInjectingAlpacaSim(
        start=trim_utc,
        session="RTH",
        wash_trade_model="documented",
        replace_pending="until_time_passes",
    )
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    sim.set_price("NVDA", "400.00")
    sim.open_position("NVDA", 3000, "400.00")
    for idx in (1, 2):
        sim.submit_order(
            StopOrderRequest(
                symbol="NVDA",
                qty=1000,
                side=OrderSide.SELL,
                stop_price=390.00,
                time_in_force=TimeInForce.GTC,
                client_order_id=f"ext-{idx}",
            )
        )
    dir_t2f = tmp_path / "t2f_pending_defer"
    dir_t2f.mkdir(parents=True, exist_ok=True)
    farm = pf.PaperFarmCoordinator(
        dir_t2f,
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(start=trim_utc),
            "ALPACA_PA3": FaultInjectingAlpacaSim(start=trim_utc),
        },
    )
    runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(
        farm, guards, session="RTH", now_utc=sim.now
    )
    execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now)
    guard.last_stop_replace_mono = 0.0
    sim.defer_cancels(show_pending_cancel=True)

    # Tick 1: ext-1 & ext-2 become pending_cancel, own enters pending_replace 1000 -> 500.
    r1 = execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now)
    assert r1 == ["ALPACA_PA1:NVDA:REGT_TRIM_STOP_RESIZE_PENDING"]
    assert (
        execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now) == []
    )
    cov1 = execution.build_lossless_coverage_record(
        farm,
        guards,
        {"ALPACA_PA1": {"NVDA": sim.get_open_position("NVDA")}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        session="RTH",
        now_utc=sim.now,
        last_feed_trade={DataFeed.SIP: sim.now},
    )
    assert cov1["unprotected_shares_count"] == 0
    assert cov1["entry_hold_positions"] == []

    # Tick 2: own settles to 500 while ext-1 & ext-2 stay pending_cancel (2000) -> 500 free!
    sim.complete_replace()
    r2 = execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now)
    assert r2 == ["ALPACA_PA1:NVDA:REGT_TRIM_SUBMITTED"]
    assert (
        execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now) == []
    )
    cov2_q = execution.build_lossless_coverage_record(
        farm,
        guards,
        {"ALPACA_PA1": {"NVDA": sim.get_open_position("NVDA")}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        session="RTH",
        now_utc=sim.now,
        last_feed_trade={},
    )
    assert cov2_q["unprotected_shares_count"] == 0
    assert cov2_q["entry_hold_positions"] == []

    # Tick 3: pending_cancel orders settle; remaining 2000 shares trim cleanly down to 500.
    sim.clear_faults()
    sim.complete_cancel()
    r3 = execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now)
    assert r3 == ["ALPACA_PA1:NVDA:REGT_TRIM_SUBMITTED"]
    assert (
        execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now) == []
    )
    assert int(Decimal(str(sim.get_open_position("NVDA").qty))) == 500
    cov3 = execution.build_lossless_coverage_record(
        farm,
        guards,
        {"ALPACA_PA1": {"NVDA": sim.get_open_position("NVDA")}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        session="RTH",
        now_utc=sim.now,
        last_feed_trade={},
    )
    assert cov3["unprotected_shares_count"] == 0
    assert cov3["entry_hold_positions"] == []


def test_eod_regt_trim_pending_new_not_double_counted_when_cancel_settles_before_replace(
    tmp_path: pathlib.Path,
) -> None:
    """BUG1: pending_new successor excluded from cover_qty when pending_cancel settles first."""
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import StopOrderRequest
    from tests.test_live_tiers import _run_p3_supervisor

    trim_utc = datetime(2026, 11, 30, 20, 50, tzinfo=UTC)  # 15:50 ET
    sim = FaultInjectingAlpacaSim(
        start=trim_utc,
        session="RTH",
        wash_trade_model="documented",
        replace_pending="until_time_passes",
    )
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    sim.set_price("NVDA", "400.00")
    sim.open_position("NVDA", 3000, "400.00")
    for idx in (1, 2):
        sim.submit_order(
            StopOrderRequest(
                symbol="NVDA",
                qty=1000,
                side=OrderSide.SELL,
                stop_price=390.00,
                time_in_force=TimeInForce.GTC,
                client_order_id=f"ext-{idx}",
            )
        )
    sim.defer_cancels(show_pending_cancel=True)
    sims = {
        "ALPACA_PA1": sim,
        "ALPACA_PA2": FaultInjectingAlpacaSim(start=trim_utc, session="RTH"),
        "ALPACA_PA3": FaultInjectingAlpacaSim(start=trim_utc, session="RTH"),
    }

    def tick_2_cancel_settles_first(_ctx: SimpleNamespace) -> None:
        sim.clear_faults()
        sim.complete_cancel()

    def tick_3_replace_settles(_ctx: SimpleNamespace) -> None:
        sim.complete_replace()

    def tick_4_advance(_ctx: SimpleNamespace) -> None:
        sim.advance(1)

    with mock.patch.object(execution, "_minute_of_day_et", lambda _dt: 950):
        run = _run_p3_supervisor(
            tmp_path / "bug1_cancel_before_replace",
            sims,
            session="RTH",
            cadence=0.0,
            ticks=5,
            script={
                2: tick_2_cancel_settles_first,
                3: tick_3_replace_settles,
                4: tick_4_advance,
            },
        )
    cov_docs = run.drive.docs[execution.LOSSLESS_COVERAGE_MANIFEST]
    assert cov_docs and all(doc["unprotected_shares_count"] == 0 for doc in cov_docs)
    assert run.status["entry_hold"]["held"] is False
    assert run.status["entry_hold"]["holds_total"] == 0
    assert int(Decimal(str(sim.get_open_position("NVDA").qty))) == 500
    assert sum(int(Decimal(str(o.qty))) for o in sim.inspect_orders("open", "NVDA")) == 500


def test_eod_regt_trim_price_dip_after_partial_cancel_never_leaves_uncovered_shares(
    tmp_path: pathlib.Path,
) -> None:
    """BUG2: remaining_qty > effective_cover_qty never trims leaving uncovered shares."""
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import StopOrderRequest
    from tests.test_live_tiers import _run_p3_supervisor

    trim_utc = datetime(2026, 11, 30, 20, 50, tzinfo=UTC)  # 15:50 ET

    # (a) Price dip below guard.stop (at-or-through): caps/trims down to protected_qty (1000).
    sim = FaultInjectingAlpacaSim(
        start=trim_utc,
        session="RTH",
        wash_trade_model="documented",
        replace_pending="until_time_passes",
    )
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    sim.set_price("NVDA", "200.00")
    sim.open_position("NVDA", 3000, "200.00")
    for idx in (1, 2):
        sim.submit_order(
            StopOrderRequest(
                symbol="NVDA",
                qty=1000,
                side=OrderSide.SELL,
                stop_price=150.00,
                time_in_force=TimeInForce.GTC,
                client_order_id=f"ext-{idx}",
            )
        )
    sim.defer_cancels(show_pending_cancel=True)
    sims = {
        "ALPACA_PA1": sim,
        "ALPACA_PA2": FaultInjectingAlpacaSim(start=trim_utc, session="RTH"),
        "ALPACA_PA3": FaultInjectingAlpacaSim(start=trim_utc, session="RTH"),
    }

    def tick_1_complete_replace(_ctx: SimpleNamespace) -> None:
        sim.complete_replace()

    def tick_2_cancel_and_dip(_ctx: SimpleNamespace) -> None:
        sim.clear_faults()
        sim.complete_cancel()
        sim.set_price("NVDA", "190.00")

    def tick_advance(_ctx: SimpleNamespace) -> None:
        sim.advance(1)

    with mock.patch.object(execution, "_minute_of_day_et", lambda _dt: 950):
        run = _run_p3_supervisor(
            tmp_path / "bug2_price_dip",
            sims,
            session="RTH",
            cadence=0.0,
            ticks=5,
            script={
                1: tick_1_complete_replace,
                2: tick_2_cancel_and_dip,
                3: tick_advance,
                4: tick_advance,
            },
        )
    cov_docs = run.drive.docs[execution.LOSSLESS_COVERAGE_MANIFEST]
    assert cov_docs and all(doc["unprotected_shares_count"] == 0 for doc in cov_docs)
    assert run.coverage["unprotected_shares_count"] == 0
    assert run.status["entry_hold"]["held"] is False
    assert run.status["entry_hold"]["holds_total"] == 0
    final_qty = int(Decimal(str(sim.get_open_position("NVDA").qty)))
    assert final_qty <= 1052
    assert Decimal(final_qty) * Decimal("190.00") <= Decimal("200000.00")
    assert sum(int(Decimal(str(o.qty))) for o in sim.inspect_orders("open", "NVDA")) == final_qty

    # (b) Valid guard.stop (< curr_px) with remaining_qty > effective_cover_qty attaches shortfall
    #     first and trims exact trim_qty on the same tick with 0 unprotected shares.
    sim_att = FaultInjectingAlpacaSim(
        start=trim_utc,
        session="RTH",
        wash_trade_model="documented",
        replace_pending="until_time_passes",
    )
    sim_att.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim_att.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    sim_att.set_price("NVDA", "190.00")
    sim_att.open_position("NVDA", 3000, "190.00")
    sim_att.submit_order(
        StopOrderRequest(
            symbol="NVDA",
            qty=1000,
            side=OrderSide.SELL,
            stop_price=150.00,
            time_in_force=TimeInForce.GTC,
            client_order_id="ext-1",
        )
    )
    att_dir = tmp_path / "bug2_attach_shortfall"
    att_dir.mkdir(parents=True, exist_ok=True)
    att_farm = pf.PaperFarmCoordinator(
        att_dir,
        alpaca_clients={
            "ALPACA_PA1": sim_att,
            "ALPACA_PA2": FaultInjectingAlpacaSim(start=trim_utc),
            "ALPACA_PA3": FaultInjectingAlpacaSim(start=trim_utc),
        },
    )
    runner.refresh_accounts(att_farm, sim_att.now, "RTH", publish=False)
    att_guards: dict[str, execution.Guard] = {}
    (att_guard,) = execution.adopt_unmanaged_broker_positions(
        att_farm, att_guards, session="RTH", now_utc=sim_att.now
    )
    assert att_guard.stop < Decimal("190.00")
    # Release the 2000-share harness stop so only ext-1(1000) covers the 3000 shares
    # (avail_whole=2000 >= trim_qty=1948, while remaining_qty=1052 > effective_cover_qty=1000).
    for o in sim_att.inspect_orders("open", "NVDA"):
        if o.client_order_id.startswith("stop-"):
            sim_att.external_cancel(o.id)
    res_att = execution.reconcile_eod_regt_trims(
        att_farm, att_guards, session="RTH", now_utc=sim_att.now
    )
    assert res_att == ["ALPACA_PA1:NVDA:REGT_TRIM_SUBMITTED"]
    assert (
        execution.ensure_native_protective_stops(
            att_farm, att_guards, session="RTH", now_utc=sim_att.now
        )
        == []
    )
    assert int(Decimal(str(sim_att.get_open_position("NVDA").qty))) == 1052
    assert sum(int(Decimal(str(o.qty))) for o in sim_att.inspect_orders("open", "NVDA")) == 1052
    cov_att = execution.build_lossless_coverage_record(
        att_farm,
        att_guards,
        {
            "ALPACA_PA1": {"NVDA": sim_att.get_open_position("NVDA")},
            "ALPACA_PA2": {},
            "ALPACA_PA3": {},
        },
        session="RTH",
        now_utc=sim_att.now,
        last_feed_trade={},
    )
    assert cov_att["unprotected_shares_count"] == 0
    assert cov_att["entry_hold_positions"] == []

    # (c) effective_cover_qty == 0 with remaining_qty >= 1: with 1 exit token defers without
    #     flattening or leaving unprotected shares; with >= 2 tokens attaches remaining_qty first.
    sim_zero = FaultInjectingAlpacaSim(
        start=trim_utc,
        session="RTH",
        wash_trade_model="documented",
        replace_pending="until_time_passes",
    )
    sim_zero.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim_zero.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    sim_zero.set_price("NVDA", "190.00")
    sim_zero.open_position("NVDA", 3000, "190.00")
    zero_dir = tmp_path / "bug2_zero_cover"
    zero_dir.mkdir(parents=True, exist_ok=True)
    zero_farm = pf.PaperFarmCoordinator(
        zero_dir,
        alpaca_clients={
            "ALPACA_PA1": sim_zero,
            "ALPACA_PA2": FaultInjectingAlpacaSim(start=trim_utc),
            "ALPACA_PA3": FaultInjectingAlpacaSim(start=trim_utc),
        },
    )
    zero_lane = zero_farm.lanes["ALPACA_PA1"]
    runner.refresh_accounts(zero_farm, sim_zero.now, "RTH", publish=False)
    zero_guards: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(
        zero_farm, zero_guards, session="RTH", now_utc=sim_zero.now
    )
    for o in sim_zero.inspect_orders("open", "NVDA"):
        sim_zero.external_cancel(o.id)
    now_ts = sim_zero.now.timestamp()
    # Confirm the synthetic cancellation before measuring the one-slot attach.
    # A missing row alone still requires a separate, budgeted by-ID check.
    zero_guard = zero_guards["NVDA"]
    zero_guard._fetch_from(execution._LadderReads(zero_guard, protective=True, now_s=now_ts))
    assert zero_guard.child is None
    _leave_exit_tokens_for_the_trim(zero_lane, now_ts, 1)
    pairs: execution._BrokerPairs = {}
    res_z1 = execution.reconcile_eod_regt_trims(
        zero_farm, zero_guards, session="RTH", now_utc=sim_zero.now, coverage_pairs=pairs
    )
    assert res_z1 == ["ALPACA_PA1:NVDA:REGT_TRIM_DEFERRED_RATE_BUDGET"]
    assert int(Decimal(str(sim_zero.get_open_position("NVDA").qty))) == 3000
    # Reuse the non-mutating trim's synthetic reads, leaving one slot for the stop.
    assert "ALPACA_PA1" in pairs
    sim_zero.reset_call_log()
    execution.ensure_native_protective_stops(
        zero_farm, zero_guards, session="RTH", now_utc=sim_zero.now, snapshots=pairs
    )
    assert [call.name for call in sim_zero.calls()] == ["submit_order"]
    assert not zero_lane.rate_budget.try_consume(now_ts, is_exit=True)
    assert sum(int(Decimal(str(o.qty))) for o in sim_zero.inspect_orders("open", "NVDA")) == 3000

    # Now clear stops & refill budget (>= 2 slots): attaches 1052 first and trims 1948 cleanly.
    for o in sim_zero.inspect_orders("open", "NVDA"):
        sim_zero.external_cancel(o.id)
    _refill_trim_budget(zero_lane)
    res_z2 = execution.reconcile_eod_regt_trims(
        zero_farm, zero_guards, session="RTH", now_utc=sim_zero.now
    )
    assert res_z2 == ["ALPACA_PA1:NVDA:REGT_TRIM_SUBMITTED"]
    assert int(Decimal(str(sim_zero.get_open_position("NVDA").qty))) == 1052
    assert sum(int(Decimal(str(o.qty))) for o in sim_zero.inspect_orders("open", "NVDA")) == 1052


def test_eod_regt_trim_multi_symbol_pending_replace_and_defer_cancels_zero_unprotected(
    tmp_path: pathlib.Path,
) -> None:
    """B3: Multi-symbol T2F (NVDA+SOXX) preserves 0 unprotected, 0 holds, and <= $200k gross."""
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import StopOrderRequest
    from tests.test_live_tiers import _run_p3_supervisor

    trim_utc = datetime(2026, 11, 30, 20, 50, tzinfo=UTC)  # 15:50 ET
    sim = FaultInjectingAlpacaSim(
        start=trim_utc,
        session="RTH",
        wash_trade_model="documented",
        replace_pending="until_time_passes",
    )
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    sim.set_asset("SOXX", marginable=True, margin_requirement_long="25")
    sim.set_price("NVDA", "200.00")
    sim.set_price("SOXX", "200.00")
    sim.open_position("NVDA", 1500, "200.00")
    sim.open_position("SOXX", 900, "200.00")
    for idx in (1, 2):
        sim.submit_order(
            StopOrderRequest(
                symbol="NVDA",
                qty=500,
                side=OrderSide.SELL,
                stop_price=190.00,
                time_in_force=TimeInForce.GTC,
                client_order_id=f"ext-nvda-{idx}",
            )
        )
        sim.submit_order(
            StopOrderRequest(
                symbol="SOXX",
                qty=300,
                side=OrderSide.SELL,
                stop_price=190.00,
                time_in_force=TimeInForce.GTC,
                client_order_id=f"ext-soxx-{idx}",
            )
        )
    sim.defer_cancels(show_pending_cancel=True)
    sims = {
        "ALPACA_PA1": sim,
        "ALPACA_PA2": FaultInjectingAlpacaSim(start=trim_utc, session="RTH"),
        "ALPACA_PA3": FaultInjectingAlpacaSim(start=trim_utc, session="RTH"),
    }

    def tick_1_complete_replace(_ctx: SimpleNamespace) -> None:
        sim.complete_replace()

    def tick_2_complete_cancel(_ctx: SimpleNamespace) -> None:
        sim.clear_faults()
        sim.complete_cancel()

    def tick_advance(_ctx: SimpleNamespace) -> None:
        sim.advance(1)

    with mock.patch.object(execution, "_minute_of_day_et", lambda _dt: 950):
        run = _run_p3_supervisor(
            tmp_path / "b3_multi_sym_t2f",
            sims,
            session="RTH",
            cadence=0.0,
            constants={"STOP_REPLACE_MIN_INTERVAL_SECS": 0.0},
            ticks=7,
            script={
                1: tick_1_complete_replace,
                2: tick_2_complete_cancel,
                3: tick_advance,
                4: tick_advance,
                5: tick_advance,
                6: tick_advance,
            },
        )
    cov_docs = run.drive.docs[execution.LOSSLESS_COVERAGE_MANIFEST]
    assert cov_docs and all(doc["unprotected_shares_count"] == 0 for doc in cov_docs)
    assert run.coverage["unprotected_shares_count"] == 0
    assert run.status["entry_hold"]["held"] is False
    assert run.status["entry_hold"]["holds_total"] == 0
    nvda_qty = int(Decimal(str(sim.get_open_position("NVDA").qty)))
    soxx_qty = int(Decimal(str(sim.get_open_position("SOXX").qty)))
    gross = (Decimal(nvda_qty) + Decimal(soxx_qty)) * Decimal("200.00")
    assert gross <= Decimal("200000.00")
    assert sum(int(Decimal(str(o.qty))) for o in sim.inspect_orders("open", "NVDA")) == nvda_qty
    assert sum(int(Decimal(str(o.qty))) for o in sim.inspect_orders("open", "SOXX")) == soxx_qty
