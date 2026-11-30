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

        def fake_merit(
            _ev: pathlib.Path, _mf: pathlib.Path, leg: str, **_kw: Any
        ) -> tuple[bool, dict[str, Any]]:
            return True, {
                "leg": leg,
                "merit": True,
                "state": {"legs": {leg: {"capital_step": step_obj}}},
            }

        with (
            mock.patch.object(execution, "build_live_venue_coordinator", build_coord),
            mock.patch.object(execution, "refresh_accounts", refresh_accts),
            mock.patch.object(execution, "evaluate_live_tier3_leg_merit", fake_merit),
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

    # (a) defer_cancels leaves stop open -> aborts safely with zero unprotected shares.
    sim.defer_cancels(show_pending_cancel=True)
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

    # (b) BUY refusal restores protective stop immediately -> unprotected_shares_count == 0.
    sim.fail_next("submit_order", 403)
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
    assert refused["ok"] is False and refused["reason"] == "PYRAMID_ENTRY_REFUSED_HTTP_403"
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

    # (c) Tranche 2 & Tranche 3 succeed under documented wash-trade model with monotonic stop!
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
    live_res_no_merit = execution.execute_house_money_pyramid_tranche(
        live_lane,
        lguard,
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
    assert cov_inflight["unprotected_shares_count"] == 0
    assert cov_inflight["entry_hold_positions"] == []
    # Calling again while exit-regt-trim- is working must NEVER emit a duplicate trim!
    assert execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now) == [
        "ALPACA_PA1:NVDA:REGT_TRIM_IN_FLIGHT"
    ]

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
