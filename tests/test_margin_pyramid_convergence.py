"""Tests for ADR-0036 FINRA 4210 margin affordability, RTH pyramiding & 15:50 ET Reg-T trim."""

from __future__ import annotations

import hashlib
import json
import pathlib
from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest import mock
from uuid import uuid4

import pytest
from alpaca.trading.enums import AccountStatus, AssetExchange
from alpaca.trading.models import Asset, TradeAccount
from tests.alpaca_sim import FaultInjectingAlpacaSim

from tier0_sota import conviction as conv
from tier0_sota import risk as rk
from tier0_sota.engine import LIVE_TIERED_VENUE_ID
from tier0_sota.live import execution, runner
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
                "alert_id": "aa00000000000099",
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
                "venue_profile": LIVE_TIERED_VENUE_ID,
                "qty": 1,
                "semi_auto_confirmed": False,
            }
        ],
    }
    (shared_dir / "staged_tv_presets.json").write_text(json.dumps(staged_doc), encoding="utf-8")

    live_sim = FaultInjectingAlpacaSim(paper=False, session="RTH")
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
            alert_id="aa00000000000099",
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
                alert_id="aa00000000000099",
                live_manifest_dir=live_dir,
                qty=8000,
                dry_run=False,
                now_utc=live_sim.now,
                farm=live_farm,
                data_client=_Quotes(),
            )
    assert live_sim.mutating_call_count == 0
    assert live_sim.calls("submit_order") == []
