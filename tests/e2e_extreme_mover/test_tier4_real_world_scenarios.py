"""Tier 4 E2E Tests: Real-World End-to-End Application Workload Scenarios.

Exercises 6 full real-world scenarios across F1..F6:
  1. SLGL Extreme-Mover Early-Second Playback Template (2024-07-25, 2024-12-23 Rule-612,
     2025-05-05 1:10 reverse split, lower auto-leverage, PRE_MARKET STOP_LIMIT Guard, climax
     reverse + 60s cooldown, TV ranking).
  2. MRNA-Caliber High-Quality Max Auto-Leverage + RTH House-Money Pyramid + 15:50 ET Reg-T Trim
     + #1 TV & MCP Rank.
  3. Market-Wide US Equities (1,000+ Stocks & ETFs) Spike Wave via 10k RPM REST + Unlimited
     StockDataStream + Crypto Rejection + Watchlist & MCP Advisory.
  4. 24/5 Session Transition & 2026-12-06 21:00 ET SIP 23x5 Cutover with Lossless Trailing.
  5. Degraded Wide-Spread Micro-Cap + S-3/424B5 Dilution + -1.50% Drawdown Fuse Stress Workload.
  6. Full Tier-0 Governance, Immutable risk.py SHA-256, Z3 Formal Proof, MCP Smoke & Living ADR.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from alpaca.data.enums import DataFeed
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.enums import AssetClass, AssetExchange, OrderSide, OrderType, TimeInForce
from alpaca.trading.models import Asset, TradeAccount
from alpaca.trading.requests import GetAssetsRequest, MarketOrderRequest
from tests.alpaca_sim import FaultInjectingAlpacaSim
from tests.e2e_extreme_mover import _helpers
from tests.e2e_extreme_mover.conftest import FakeMarketDataTransport, FakeStockDataStream
from tests.tv_pack_fixtures import refresh_with_payload, scan_json

from tier0_sota import conviction as conv
from tier0_sota import discovery as disc
from tier0_sota import engine as eng
from tier0_sota import research as res
from tier0_sota import risk as rk
from tier0_sota import sim_modules as sm
from tier0_sota.live import execution as exe
from tier0_sota.live import paper_farm as pf
from tier0_sota.live import runner
from tier0_sota.live import scanner as scn

_NY_TZ = ZoneInfo("America/New_York")


def _account_snapshot(equity: str = "100000", multiplier: str = "4") -> conv.BrokerMarginSnapshot:
    eq_d = Decimal(equity)
    mult_d = Decimal(multiplier)
    acct = TradeAccount.model_validate(
        {
            "id": "00000000-0000-4000-8000-000000000301",
            "account_number": "SIM_PAPER_T4",
            "status": "ACTIVE",
            "currency": "USD",
            "equity": equity,
            "last_equity": equity,
            "buying_power": str(eq_d * mult_d),
            "effective_buying_power": str(eq_d * mult_d),
            "regt_buying_power": str(eq_d * Decimal("2")),
            "non_marginable_buying_power": equity,
            "multiplier": multiplier,
            "initial_margin": "0",
            "maintenance_margin": "0",
            "sma": equity,
            "cash": equity,
            "portfolio_value": equity,
        }
    )
    snap = conv.extract_broker_margin_snapshot(acct)
    assert snap is not None
    return snap


def _asset_policy(
    symbol: str,
    *,
    side: rk.Side = "LONG",
    marginable: bool = True,
    shortable: bool = True,
    mmr_long: str = "25",
    mmr_short: str = "30",
) -> conv.AssetMarginPolicy:
    asset = Asset.model_validate(
        {
            "id": "00000000-0000-4000-8000-000000000302",
            "class": "us_equity",
            "exchange": AssetExchange.NASDAQ.value,
            "symbol": symbol,
            "status": "active",
            "tradable": True,
            "marginable": marginable,
            "shortable": shortable,
            "fractionable": True,
            "margin_requirement_long": mmr_long,
            "margin_requirement_short": mmr_short,
        }
    )
    return conv.extract_asset_margin_policy(asset, side=side)


# ---------------------------------------------------------------------------
# Scenario 1: SLGL Extreme-Mover Early-Second Playback Template (F1 -> F5)
# ---------------------------------------------------------------------------
def test_t4_s1_slgl_extreme_mover_early_second_playback_lifecycle(
    tmp_path: Path,
    prewall_extreme_mover_lake: Path,
    optional_real_prewall_lake: Path | None,
) -> None:
    """Scenario 1: Full SLGL pre-wall playback (2024-07-25, 2024-12-23, 2025-05-05) -> Guard."""
    lake_root = optional_real_prewall_lake or prewall_extreme_mover_lake
    build_mtf = _helpers.require_contract(
        "tier0_sota.live.scanner", "build_mtf_sync_frame", owner="M1"
    )
    load_df10 = _helpers.require_contract(
        "tier0_sota.live.scanner", "load_df10_baseline_map", owner="M1"
    )
    build_pit = _helpers.require_contract(
        "tier0_sota.conviction",
        "build_pit_fundamental_and_liquidity_profiles_from_frames",
        owner="M3",
    )
    resolve_auto = _helpers.require_contract(
        "tier0_sota.conviction", "resolve_quality_confidence_auto_leverage", owner="M3"
    )

    df10_path = lake_root / "derived" / "df10_daily_20d_baselines.parquet"
    baselines = load_df10(
        ["SLGL"],
        as_of_date=datetime(2026, 10, 15, tzinfo=UTC).date(),
        parquet_path=df10_path,
    )
    assert "SLGL" in baselines

    # 1. Sub-dollar climax (2024-07-25), Rule-612 crossing (2024-12-23), 1:10 split (2025-05-05).
    slgl_jul = disc.load_minute_bars_day("2024-07-25", symbols=["SLGL"], root=lake_root)
    slgl_dec = _helpers.build_rule612_crossing_bars("SLGL", day="2024-12-23", count=30)
    slgl_may2 = disc.load_minute_bars_day("2025-05-02", symbols=["SLGL"], root=lake_root)
    slgl_may5 = disc.load_minute_bars_day("2025-05-05", symbols=["SLGL"], root=lake_root)
    assert slgl_jul.height > 0 and slgl_dec.height == 30
    assert slgl_may2.height > 0 and slgl_may5.height > 0

    split_evt = sm.CorporateActionEvent(
        symbol="SLGL",
        ex_date_iso="2025-05-05",
        action_type="REVERSE_SPLIT",
        split_ratio=Decimal("0.1"),
    )
    may2_pit_pre = sm.adjust_bars_df_pit(
        slgl_may2, [split_evt], as_of_date_iso="2025-05-02", enforce_prewall=True
    )
    may2_pit_post = sm.adjust_bars_df_pit(
        slgl_may2, [split_evt], as_of_date_iso="2025-05-05", enforce_prewall=True
    )
    assert may2_pit_post["c"][0] == pytest.approx(may2_pit_pre["c"][0] * 10.0, rel=1e-4)

    # 2. Sub-minute 1s/5s/15s early-second ignition & Nautilus v2 Rule-612 playback on 2024-12-23.
    slgl_ticks = _helpers.build_slgl_trade_ticks(
        "2024-12-23", count=120, step_ms=500, cross_rule612=True
    )
    slgl_mtf = build_mtf(
        slgl_ticks,
        symbol="SLGL",
        intervals=("1s", "5s", "15s", "1m"),
        enforce_prewall=True,
    )
    assert set(["1s", "5s", "15s", "1m"]).issubset(set(slgl_mtf["interval"].unique().to_list()))
    assert slgl_mtf.filter(pl.col("t_close_ns") > _helpers.DISCOVERY_WALL_UTC_NS).height == 0

    pb = disc.evaluate_symbol_mtf_volume_playback(slgl_dec, symbol="SLGL")
    assert pb["symbol"] == "SLGL"
    replay = res.replay_mover_with_nautilus_v2(
        slgl_dec, symbol="SLGL", prior_close=0.429, baseline_vol=53_928.35
    )
    assert replay["live_execution_enabled"] is False

    # Rule-612 stop quantization across sub-dollar ($0.406, $0.9999) and >= $1.00 ($1.00, $1.65).
    for px_str, expected_tick in (
        ("0.4060", Decimal("0.0001")),
        ("0.9999", Decimal("0.0001")),
        ("1.0000", Decimal("0.01")),
        ("1.6500", Decimal("0.01")),
    ):
        px = Decimal(px_str)
        stop = rk.compute_capped_stop_price(px, "LONG")
        assert rk.tick_size_for(px) == expected_tick
        assert (px - stop) / px <= rk.MAX_STOP_LOSS_PCT

    # 3. PIT FPI quality & lower auto-leverage tier (SCARCE_OR_LOW_CONFIDENCE).
    as_of_ns = _helpers.et_to_utc_ns("2026-10-15", "15:55:00")
    pub = prewall_extreme_mover_lake / "public-tables"
    slgl_fund, slgl_liq = build_pit(
        symbol="SLGL",
        as_of_ns=as_of_ns,
        as_of_date="2026-10-15",
        enforce_prewall=True,
        sec_symbols_df=pl.read_parquet(pub / "sec_symbols.parquet"),
        sec_float_df=pl.read_parquet(pub / "sec_float.parquet"),
        sec_shares_df=pl.read_parquet(pub / "sec_shares.parquet"),
        sec_filings_df=pl.read_parquet(pub / "sec_filings.parquet"),
        short_interest_df=pl.read_parquet(pub / "short_interest.parquet"),
        daily_baselines_df=pl.read_parquet(
            prewall_extreme_mover_lake / "derived" / "df10_daily_20d_baselines.parquet"
        ),
        ref_price=Decimal("1.65"),
        spread_bps=Decimal("25.0"),
        l1_depth_usd=Decimal("12000"),
    )
    assert slgl_fund.public_float_usd is None
    assert slgl_liq is not None

    slgl_sig = conv.EarlySecondBreakingPointSignal(
        symbol="SLGL",
        side="LONG",
        session="PRE_MARKET",
        trigger_interval="5s",
        breaking_point_stage="CRITICAL_BREAKOUT",
        volume_impulse_ratio=Decimal("7.5"),
        mtf_alignment_count=3,
        intervals_available_count=4,
        n_ignition_events=216,
        n_reconcile_events=10,
        hit_1r_rate=Decimal("0.3981"),
        hit_2r_rate=Decimal("0.2315"),
        stop_survival_rate=Decimal("0.0741"),
        rule612_boundary_crossed=True,
        fundamental_quality=slgl_fund,
        liquidity_quality=slgl_liq,
        natr_pct=Decimal("0.025"),
        research_conviction_score=Decimal("42.0"),
        session_count=699,
        as_of_ns=as_of_ns,
        as_of_date="2026-10-15",
    )
    slgl_conf = conv.evaluate_symbol_opportunity_confidence(
        conv.early_second_signal_to_playback_input(slgl_sig)
    )
    slgl_dec_lev = resolve_auto(
        conv.ConvictionSignalInput(
            symbol="SLGL",
            as_of_ns=as_of_ns,
            sec_accepted_ns=slgl_fund.sec_accepted_ns,
            entry_price=Decimal("0.85"),
            research_conviction_score=Decimal("42.0"),
            realized_vol_annual=Decimal("0.45"),
            target_vol_annual=Decimal("0.30"),
            session="PRE_MARKET",
            natr_pct=Decimal("0.025"),
        ),
        slgl_conf,
        margin_snapshot=_account_snapshot("100000", "4"),
        asset_policy=_asset_policy("SLGL", marginable=False, shortable=False),
        prefer_etf_proxy=False,
    )
    assert slgl_dec_lev.tier == "SCARCE_OR_LOW_CONFIDENCE"
    assert slgl_dec_lev.max_permitted_leverage <= Decimal("0.50")
    assert slgl_dec_lev.protection_order_type == "STOP_LIMIT"
    assert slgl_dec_lev.stop_limit_collar_bps > Decimal("0")

    # 4. PRE_MARKET STOP_LIMIT Guard -> 4-tier lossless trailing -> climax reverse + 60s cooldown.
    pre_t = datetime(2026, 12, 7, 8, 30, tzinfo=_NY_TZ).astimezone(UTC)
    sim = FaultInjectingAlpacaSim(start=pre_t, session="PRE_MARKET")
    sim.set_asset("SLGL", marginable=False, shortable=False, fractionable=False)
    sim.set_price("SLGL", "0.85")
    sim.open_position("SLGL", 200, "0.85")
    slgl_paper = tmp_path / "slgl_paper"
    slgl_paper.mkdir(parents=True, exist_ok=True)
    farm = pf.PaperFarmCoordinator(
        slgl_paper,
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(start=pre_t),
            "ALPACA_PA3": FaultInjectingAlpacaSim(start=pre_t),
        },
    )
    runner.refresh_accounts(farm, sim.now, "PRE_MARKET", publish=False)
    guards: dict[str, exe.Guard] = {}
    (guard,) = exe.adopt_unmanaged_broker_positions(
        farm, guards, session="PRE_MARKET", now_utc=sim.now
    )
    exe.ensure_native_protective_stops(farm, guards, session="PRE_MARKET", now_utc=sim.now)
    exe.drive_guard_price(guard, Decimal("0.85"), "PRE_MARKET", trade_ts=sim.now, now_utc=sim.now)
    orders_pre = [
        o
        for o in sim.inspect_orders("open", "SLGL")
        if o.type in {OrderType.STOP, OrderType.STOP_LIMIT}
    ]
    assert len(orders_pre) == 1
    pre_prof = eng.get_session_protection_profile("PRE_MARKET")
    assert pre_prof.order_mode == "STOP_LIMIT" and pre_prof.limit_collar_pct > Decimal("0")

    # Advance into RTH across $1.00 -> 4-tier lossless trailing tightens monotonically.
    rth_t = datetime(2026, 12, 7, 10, 0, tzinfo=_NY_TZ).astimezone(UTC)
    sim.set_time(rth_t)
    sim.set_price("SLGL", "1.65")
    guard.last_stop_replace_mono = 0.0
    exe.drive_guard_price(guard, Decimal("1.65"), "RTH", trade_ts=sim.now, now_utc=sim.now)
    sim.complete_replace()
    guard.fetch()
    assert guard.lock_tier >= 1 and guard.stop > Decimal("0.85")

    # Climax reverse evaluation + 60s reentry cooldown.
    climax = conv.evaluate_extreme_volume_reconcile_reverse(
        conv.ExtremeVolumeReconcileInput(
            symbol="SLGL",
            position_side="LONG",
            session="RTH",
            current_price=Decimal("1.52"),
            vwap_price=Decimal("1.20"),
            reconcile_level_px=Decimal("1.55"),
            natr_pct=Decimal("0.025"),
            favorable_r_multiple=Decimal("6.0"),
            vwap_extension_natr=Decimal("3.2"),
            climax_bar_vol_ratio=Decimal("5.5"),
            tod_rvol=Decimal("12.0"),
            climax_vol_zscore=Decimal("4.2"),
            rejection_wick_ratio=Decimal("0.55"),
            failed_continuation=True,
            at_session_extreme=True,
            n_reconcile_events=25,
            reconcile_reversal_hit_rate=Decimal("0.68"),
            etb_available=False,
            as_of_ns=as_of_ns,
        )
    )
    assert climax.flatten_first is True
    cd = exe.RapidReentryCooldown(
        symbol="SLGL",
        closed_side="LONG",
        reentry_eligible_after_utc=(sim.now + timedelta(seconds=60)).isoformat(),
        closed_at_utc=sim.now.isoformat(),
        source_client_id=guard.client_id,
        account="ALPACA_PA1",
        exit_in_profit=True,
        closed_qty=200,
    )
    ready_now, _ = exe.is_rapid_reentry_ready_for_lane(
        farm.lanes["ALPACA_PA1"], cd, side="LONG", now_utc=sim.now + timedelta(seconds=10)
    )
    ready_after, _ = exe.is_rapid_reentry_ready_for_lane(
        farm.lanes["ALPACA_PA1"], cd, side="LONG", now_utc=sim.now + timedelta(seconds=65)
    )
    assert ready_now is False and ready_after is True


# ---------------------------------------------------------------------------
# Scenario 2: MRNA-Caliber Max Auto-Leverage + RTH Pyramid + Reg-T Trim + #1 TV
# ---------------------------------------------------------------------------
def test_t4_s2_mrna_caliber_max_auto_leverage_rth_pyramid_regt_trim_and_tv_rank(
    tmp_path: Path,
    prewall_extreme_mover_lake: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenario 2: MRNA max auto-leverage -> <=1x -> BE+fee -> <=4x RTH -> <=2x 15:50 -> #1 TV."""
    from scripts import nautilus_mcp_server as mcp_srv

    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    as_of_ns = _helpers.et_to_utc_ns("2026-10-15", "15:55:00")
    pub = prewall_extreme_mover_lake / "public-tables"
    drv = prewall_extreme_mover_lake / "derived"

    mrna_fund, mrna_liq = conv.build_pit_fundamental_and_liquidity_profiles_from_frames(
        symbol="MRNA",
        as_of_ns=as_of_ns,
        as_of_date="2026-10-15",
        enforce_prewall=True,
        sec_symbols_df=pl.read_parquet(pub / "sec_symbols.parquet"),
        sec_float_df=pl.read_parquet(pub / "sec_float.parquet"),
        sec_shares_df=pl.read_parquet(pub / "sec_shares.parquet"),
        sec_filings_df=pl.read_parquet(pub / "sec_filings.parquet"),
        short_interest_df=pl.read_parquet(pub / "short_interest.parquet"),
        daily_baselines_df=pl.read_parquet(drv / "df10_daily_20d_baselines.parquet"),
        ref_price=Decimal("152.50"),
        spread_bps=Decimal("5.0"),
        l1_depth_usd=Decimal("250000"),
    )
    assert mrna_liq is not None
    assert mrna_fund.public_float_usd == Decimal("9900000000.0")
    assert mrna_fund.shares_outstanding == Decimal("399235889.0")

    mrna_sig = conv.EarlySecondBreakingPointSignal(
        symbol="MRNA",
        side="LONG",
        session="RTH",
        trigger_interval="1s",
        breaking_point_stage="EARLY_IGNITION",
        volume_impulse_ratio=Decimal("9.2"),
        mtf_alignment_count=5,
        intervals_available_count=5,
        n_ignition_events=1350,
        n_reconcile_events=24,
        hit_1r_rate=Decimal("0.64"),
        hit_2r_rate=Decimal("0.44"),
        stop_survival_rate=Decimal("0.58"),
        fundamental_quality=mrna_fund,
        liquidity_quality=mrna_liq,
        natr_pct=Decimal("0.015"),
        research_conviction_score=Decimal("90.0"),
        session_count=700,
        as_of_ns=as_of_ns,
        as_of_date="2026-10-15",
    )
    mrna_conf = conv.evaluate_symbol_opportunity_confidence(
        conv.early_second_signal_to_playback_input(mrna_sig)
    )
    dec = conv.resolve_quality_confidence_auto_leverage(
        conv.ConvictionSignalInput(
            symbol="MRNA",
            as_of_ns=as_of_ns,
            sec_accepted_ns=mrna_fund.sec_accepted_ns,
            entry_price=Decimal("116.02"),
            research_conviction_score=Decimal("90.0"),
            realized_vol_annual=Decimal("0.20"),
            target_vol_annual=Decimal("0.30"),
            session="RTH",
            natr_pct=Decimal("0.015"),
        ),
        mrna_conf,
        margin_snapshot=_account_snapshot("100000", "4"),
        asset_policy=_asset_policy("MRNA"),
        prefer_etf_proxy=False,
    )
    assert dec.tier == "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"
    assert Decimal("0") < dec.initial_tranche_leverage <= Decimal("1.00")
    assert dec.max_permitted_leverage == Decimal("4.0000")
    assert dec.arm_house_money_pyramid is True

    # Execution lifecycle inside FaultInjectingAlpacaSim.
    rth_t = datetime(2026, 12, 7, 10, 0, tzinfo=_NY_TZ).astimezone(UTC)
    sim = FaultInjectingAlpacaSim(
        start=rth_t,
        session="RTH",
        wash_trade_protection=True,
        wash_trade_model="documented",
        replace_pending="until_time_passes",
    )
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset(
        "MRNA", marginable=True, margin_requirement_long="25", margin_requirement_short="30"
    )
    sim.set_price("MRNA", "116.02")
    # Initial tranche <= 1.00x ($100k): 860 * 116.02 = $99,777.20
    sim.open_position("MRNA", 860, "116.02")

    mrna_paper = tmp_path / "mrna_paper"
    mrna_paper.mkdir(parents=True, exist_ok=True)
    farm = pf.PaperFarmCoordinator(
        mrna_paper,
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(start=rth_t),
            "ALPACA_PA3": FaultInjectingAlpacaSim(start=rth_t),
        },
    )
    lane = farm.lanes["ALPACA_PA1"]
    runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    guards: dict[str, exe.Guard] = {}
    (guard,) = exe.adopt_unmanaged_broker_positions(farm, guards, session="RTH", now_utc=sim.now)

    # Move up -> lock BE+fee -> pyramid inside RTH <= 4.00x.
    sim.set_price("MRNA", "124.00")
    guard.last_stop_replace_mono = 0.0
    exe.drive_guard_price(guard, Decimal("124.00"), "RTH", trade_ts=sim.now, now_utc=sim.now)
    sim.complete_replace()
    guard.fetch()
    assert guard.lock_tier >= 1

    # Only the positive control models a venue allowing an IOC beside a working stop.
    sim.wash_trade_protection = False
    sim.replace_pending = "never"
    for _ in range(2):
        guard.last_pyramid_mono = 0.0
        guard.last_stop_replace_mono = 0.0
        pyr = exe.execute_house_money_pyramid_tranche(
            lane,
            guard,
            session="RTH",
            now_utc=sim.now,
            quote_price=Decimal("124.00"),
            spread_bps=Decimal("5.0"),
            macro_regime=1,
            conviction_score=Decimal("90"),
            realized_vol_annual=Decimal("0.18"),
            target_vol_annual=Decimal("0.30"),
            stress_vix_level=Decimal("15"),
            already_realized_pnl_usd=Decimal("5000"),
            entry_authority="OWNER_LINEAGE",
        )
        assert pyr["ok"] is True
        sim.complete_replace()
    sim.wash_trade_protection = True
    sim.replace_pending = "until_time_passes"

    # 15:50 ET Reg-T trim <= 2.00x.
    trim_t = datetime(2026, 12, 7, 15, 50, tzinfo=_NY_TZ).astimezone(UTC)
    sim.set_time(trim_t)
    guard.last_stop_replace_mono = 0.0
    exe.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now)
    sim.advance(1)
    exe.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now)
    exe.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now)
    sim.get_all_positions()

    pos_eod = sim.get_open_position("MRNA")
    assert pos_eod is not None
    assert Decimal(str(pos_eod.qty)) * Decimal("124.00") <= Decimal("248000")

    # Watchlist & MCP #1 ranking verification (including M4 surfacing fields).
    out_dir = tmp_path / "manifests" / "tv_sota_pack"
    movers_path = tmp_path / "manifests" / "live_whole_market_movers_manifest.json"
    movers_path.parent.mkdir(parents=True, exist_ok=True)
    movers_path.write_text(
        scan_json(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": "2026-10-15T15:50:05Z",
                "macro_regime": {"regime": 1},
                "entries": [
                    {
                        "symbol": "MRNA",
                        "exchange": "NASDAQ",
                        "last_price": 174.38,
                        "prior_close": 116.02,
                        "score": 96.0,
                        "extreme_mover_eligible": True,
                        "early_second_stage": "EARLY_IGNITION",
                        "mtf_sync_score": 96.0,
                        "symbol_quality_score": float(mrna_conf.symbol_quality_score),
                        "confidence_score": float(mrna_conf.confidence_score),
                        "auto_leverage_tier": dec.tier,
                        "max_permitted_leverage": float(dec.max_permitted_leverage),
                        "lossless_trailing_profile": "4_TIER_LOSSLESS_PROGRESSIVE",
                        "bar_close_utc": "2026-10-15T15:50:00Z",
                    },
                    {
                        "symbol": "SLGL",
                        "exchange": "NASDAQ",
                        "last_price": 12.50,
                        "prior_close": 4.40,
                        "score": 60.0,
                        "extreme_mover_eligible": True,
                        "early_second_stage": "POST_CRITICAL_CONTINUATION",
                        "mtf_sync_score": 70.0,
                        "symbol_quality_score": 43.42,
                        "confidence_score": 0.379,
                        "auto_leverage_tier": "SCARCE_OR_LOW_CONFIDENCE",
                        "max_permitted_leverage": 0.5,
                        "lossless_trailing_profile": "4_TIER_LOSSLESS_PROGRESSIVE",
                        "bar_close_utc": "2026-10-15T15:50:00Z",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    doc, sync_payload = refresh_with_payload(
        movers_path=movers_path,
        out_dir=out_dir,
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        now_utc=datetime(2026, 10, 15, 15, 50, 10, tzinfo=UTC),
    )
    assert sync_payload["qty"] == 1 and sync_payload["semi_auto_confirmed"] is False

    from functools import partial

    monkeypatch.setattr(
        mcp_srv,
        "read_ticket_pack",
        partial(mcp_srv.read_ticket_pack, now_utc=datetime(2026, 10, 15, 15, 50, 10, tzinfo=UTC)),
    )
    mcp_adv = mcp_srv.rank_symbols_advisory(
        day="2026-08-19",
        top_k=5,
        min_dollar_volume=1_000_000.0,
        root=str(prewall_extreme_mover_lake),
    )
    assert mcp_adv["ok"] is True and mcp_adv["entries"][0]["symbol"] == "MRNA"

    assert len(doc["tickets"]) >= 1
    assert doc["tickets"][0]["symbol"] == "MRNA"
    for req_key in (
        "early_second_stage",
        "mtf_sync_score",
        "symbol_quality_score",
        "confidence_score",
        "auto_leverage_tier",
        "max_permitted_leverage",
        "lossless_trailing_profile",
    ):
        assert req_key in doc["tickets"][0], f"Missing M4 ranking key {req_key!r}"


# ---------------------------------------------------------------------------
# Scenario 3: Market-Wide US Equities (Stocks + ETFs) Spike Wave
# ---------------------------------------------------------------------------
def test_t4_s3_market_wide_us_equities_stocks_and_etfs_spike_wave(
    tmp_path: Path,
    fake_market_data_transport: FakeMarketDataTransport,
    fake_stock_data_stream_factory: Callable[..., FakeStockDataStream],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenario 3: 1,000+ US stocks+ETFs synced via 10k RPM REST + SIP stream -> TV/MCP."""
    from scripts import build_persymbol_e2e_manifest as ps_manifest
    from scripts import nautilus_mcp_server as mcp_srv

    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    budgeter_cls = _helpers.require_contract(
        "tier0_sota.live.scanner", "AlgoTraderPlusBudgeter", owner="M1"
    )
    fetch_bars = _helpers.require_contract(
        "tier0_sota.live.scanner", "fetch_stock_bars_paginated", owner="M1"
    )
    sync_streams = _helpers.require_contract(
        "tier0_sota.live.execution", "sync_market_data_streams", owner="M1"
    )
    mtf_buf_cls = _helpers.require_contract(
        "tier0_sota.live.execution", "LiveMTFSyncBuffer", owner="M1"
    )

    # 1. Verify crypto pairs rejected via production US-equity guard & ExtremeMoverScanner
    #    while legitimate US tickers ("USD", "SOL", "MSTR") pass.
    raw_universe = [f"EQ{i:04d}" for i in range(1000)] + [
        "MRNA",
        "SLGL",
        "SPY",
        "TQQQ",
        "SOXL",
        "USD",
        "SOL",
        "MSTR",
        "BTC/USD",
        "ETH-USD",
        "SOLUSD",
    ]
    for crypto in ("BTC/USD", "ETH-USD", "SOLUSD"):
        assert ps_manifest.is_crypto_symbol(crypto) is True
        with pytest.raises(ValueError, match="Crypto symbol refused"):
            ps_manifest.assert_non_crypto_symbol(crypto)
    for equity in ("USD", "SOL", "MSTR", "MRNA", "SLGL", "SPY", "TQQQ", "SOXL"):
        assert ps_manifest.is_crypto_symbol(equity) is False
        assert ps_manifest.assert_non_crypto_symbol(equity) == equity

    seen_asset_reqs: list[GetAssetsRequest] = []

    class _FakeUsEquityTradingClient:
        def get_all_assets(self, req: GetAssetsRequest) -> list[SimpleNamespace]:
            seen_asset_reqs.append(req)
            return [
                SimpleNamespace(
                    symbol=sym,
                    tradable=True,
                    exchange=(
                        AssetExchange.CRYPTO
                        if sym in ("BTC/USD", "ETH-USD", "SOLUSD")
                        else AssetExchange.NASDAQ
                    ),
                    asset_class=(
                        AssetClass.CRYPTO
                        if sym in ("BTC/USD", "ETH-USD", "SOLUSD")
                        else AssetClass.US_EQUITY
                    ),
                )
                for sym in ("USD", "SOL", "MSTR", "BTC/USD", "ETH-USD", "SOLUSD")
            ]

    scanner = scn.ExtremeMoverScanner(
        trading_client=_FakeUsEquityTradingClient(),
        universe_cache_path=tmp_path / "nms_cache.json",
    )
    nms_map = scanner._load_nms_universe(datetime(2026, 10, 15, 14, 30, tzinfo=UTC))
    assert len(seen_asset_reqs) == 1
    assert seen_asset_reqs[0].asset_class == AssetClass.US_EQUITY
    assert set(nms_map.keys()) == {"USD", "SOL", "MSTR"}

    us_equities = [
        ps_manifest.assert_non_crypto_symbol(s)
        for s in raw_universe
        if not ps_manifest.is_crypto_symbol(s)
    ]
    assert len(us_equities) == 1008
    assert {"USD", "SOL", "MSTR", "MRNA", "SLGL", "SPY", "TQQQ", "SOXL"}.issubset(set(us_equities))
    assert all(crypto not in us_equities for crypto in ("BTC/USD", "ETH-USD", "SOLUSD"))

    # 2. 10,000 RPM REST backfill + unlimited SIP StockDataStream spike wave.
    budgeter = budgeter_cls(limit_rpm=10_000)
    req = StockBarsRequest(
        symbol_or_symbols=["MRNA", "SLGL", "SPY", "TQQQ", "SOXL"],
        timeframe=TimeFrame(1, TimeFrameUnit.Minute),
        start=datetime(2026, 8, 19, 13, 30, tzinfo=UTC),
        end=datetime(2026, 8, 19, 14, 0, tzinfo=UTC),
        feed=DataFeed.SIP,
    )
    rest_bars = fetch_bars(fake_market_data_transport.stock_client, req, budgeter=budgeter)
    assert {"MRNA", "SPY", "TQQQ", "SOXL"}.issubset(set(rest_bars.keys()))

    stream = fake_stock_data_stream_factory(feed=DataFeed.SIP)
    buf = mtf_buf_cls(max_bars_per_interval=120)
    watching: set[str] = set()
    sync_streams(
        {DataFeed.SIP: stream},
        desired=set(us_equities),
        watching=watching,
        trade_callbacks={DataFeed.SIP: lambda tr: buf.on_trade(tr, feed=DataFeed.SIP)},
        chunk_size=300,
    )
    assert len(stream.subscribed_trades) == 1008
    assert stream.subscribed_trades == set(us_equities)
    assert all(not ps_manifest.is_crypto_symbol(sym) for sym in stream.subscribed_trades)

    for df in (
        _helpers.build_mrna_trade_ticks("2026-08-19", count=24, step_ms=500),
        _helpers.build_slgl_trade_ticks("2024-12-23", count=24, step_ms=500),
    ):
        for row in df.to_dicts():
            stream.emit_trade(
                str(row["symbol"]),
                float(row["p"]),
                int(row["s"]),
                timestamp=datetime.fromtimestamp(int(row["t_ns"]) / 1_000_000_000, tz=UTC),
            )
    mtf = buf.get_mtf_frame(symbols=["MRNA", "SLGL"], intervals=("1s", "5s", "1m"))
    assert mtf.height > 0

    # 3. Prioritize concurrent early-second detections into TV pack & MCP manifest.
    out_dir = tmp_path / "manifests" / "tv_sota_pack"
    movers_path = tmp_path / "manifests" / "live_whole_market_movers_manifest.json"
    movers_path.parent.mkdir(parents=True, exist_ok=True)
    bar_ts = "2026-10-15T14:30:00Z"
    movers_path.write_text(
        scan_json(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": "2026-10-15T14:30:05Z",
                "macro_regime": {"regime": 1},
                "entries": [
                    {
                        "symbol": "MRNA",
                        "exchange": "NASDAQ",
                        "last_price": 174.38,
                        "prior_close": 116.02,
                        "score": 95.0,
                        "extreme_mover_eligible": True,
                        "early_second_stage": "EARLY_IGNITION",
                        "mtf_sync_score": 95.0,
                        "symbol_quality_score": 84.0,
                        "confidence_score": 0.88,
                        "auto_leverage_tier": "MAX_AUTO_LEVERAGE_EXTREME_VOLUME",
                        "max_permitted_leverage": 4.0,
                        "lossless_trailing_profile": "4_TIER_LOSSLESS_PROGRESSIVE",
                        "bar_close_utc": bar_ts,
                    },
                    {
                        "symbol": "SOXL",
                        "exchange": "AMEX",
                        "last_price": 38.00,
                        "prior_close": 36.00,
                        "score": 82.0,
                        "extreme_mover_eligible": True,
                        "early_second_stage": "CRITICAL_BREAKOUT",
                        "mtf_sync_score": 85.0,
                        "symbol_quality_score": 71.0,
                        "confidence_score": 0.72,
                        "auto_leverage_tier": "STANDARD_CONVICTION",
                        "max_permitted_leverage": 2.0,
                        "lossless_trailing_profile": "4_TIER_LOSSLESS_PROGRESSIVE",
                        "bar_close_utc": bar_ts,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    doc, sync_payload = refresh_with_payload(
        movers_path=movers_path,
        out_dir=out_dir,
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        now_utc=datetime(2026, 10, 15, 14, 30, 8, tzinfo=UTC),
    )
    assert sync_payload["qty"] == 1 and sync_payload["semi_auto_confirmed"] is False
    assert sync_payload["zero_cdp"] is True
    from functools import partial

    monkeypatch.setattr(
        mcp_srv,
        "read_ticket_pack",
        partial(mcp_srv.read_ticket_pack, now_utc=datetime(2026, 10, 15, 14, 30, 8, tzinfo=UTC)),
    )
    mcp_res = mcp_srv.get_live_watchlist_manifest(str(movers_path))
    assert mcp_res["ok"] is True
    assert mcp_res["tv_sync"]["tickets_count"] >= 1
    assert len(doc["tickets"]) >= 1
    assert "early_second_stage" in doc["tickets"][0]


# ---------------------------------------------------------------------------
# Scenario 4: 24/5 Session Transition & 2026-12-06 21:00 ET SIP Cutover
# ---------------------------------------------------------------------------
def test_t4_s4_24x5_session_transition_and_2026_12_06_sip_cutover(
    tmp_path: Path,
    fake_stock_data_stream_factory: Callable[..., FakeStockDataStream],
) -> None:
    """Scenario 4: Continuous 24/5 Guard lifecycle across 2026-12-06 20:00..21:00 ET SIP cutover."""
    resolve_feed = _helpers.require_contract(
        "tier0_sota.live.execution", "resolve_session_market_feed", owner="M1"
    )

    # 1. Virtual clock across BOATS pause (20:00..21:00 ET) -> SIP 23x5 -> PRE -> RTH -> AH.
    t_pre_cutover = datetime(2026, 12, 6, 20, 15, tzinfo=_NY_TZ).astimezone(UTC)
    t_sip_launch = datetime(2026, 12, 6, 21, 5, tzinfo=_NY_TZ).astimezone(UTC)
    t_premarket = datetime(2026, 12, 7, 7, 30, tzinfo=_NY_TZ).astimezone(UTC)
    t_rth = datetime(2026, 12, 7, 10, 0, tzinfo=_NY_TZ).astimezone(UTC)
    t_after = datetime(2026, 12, 7, 17, 15, tzinfo=_NY_TZ).astimezone(UTC)

    def _to_ns(dt: datetime) -> int:
        return int(dt.timestamp()) * 1_000_000_000

    assert eng.is_sip_dark_boats_overnight_window_et(_to_ns(t_pre_cutover)) is True
    assert resolve_feed("OVERNIGHT", _to_ns(t_pre_cutover)) == DataFeed.BOATS
    assert eng.is_sip_dark_boats_overnight_window_et(_to_ns(t_sip_launch)) is False
    assert resolve_feed("OVERNIGHT", _to_ns(t_sip_launch)) == DataFeed.SIP

    stream = fake_stock_data_stream_factory(feed=DataFeed.BOATS, initial_now_utc=t_pre_cutover)
    assert stream.active_overnight_feed() == DataFeed.BOATS
    stream.set_clock(t_sip_launch)
    assert stream.active_overnight_feed() == DataFeed.SIP

    # 2. OVERNIGHT short refusal routes to INVERSE_HEDGE_* fallback.
    ov_fallback = pf.select_short_or_inverse_fallback(
        "MRNA",
        market_regime=-1,
        borrow_meta={"shortable": True, "easy_to_borrow": True},
        session="OVERNIGHT",
        sector_hint="SEMI",
    )
    assert ov_fallback is not None
    assert ov_fallback[1] == "LONG"
    assert "INVERSE_HEDGE" in ov_fallback[2]

    # 3. Continuous position protection across OVERNIGHT -> PRE_MARKET -> RTH -> AFTER_HOURS.
    sim = FaultInjectingAlpacaSim(start=t_pre_cutover, session="OVERNIGHT")
    sim.set_asset(
        "MRNA",
        marginable=True,
        shortable=True,
        easy_to_borrow=True,
        attributes=("overnight_tradable",),
    )
    sim.set_price("MRNA", "150.00")
    sim.open_position("MRNA", 100, "150.00")
    farm = pf.PaperFarmCoordinator(
        tmp_path / "sip_24x5",
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(start=t_pre_cutover),
            "ALPACA_PA3": FaultInjectingAlpacaSim(start=t_pre_cutover),
        },
    )
    guards: dict[str, exe.Guard] = {}
    (guard,) = exe.adopt_unmanaged_broker_positions(
        farm, guards, session="OVERNIGHT", now_utc=sim.now
    )

    for dt_utc, expected_sess, expected_mode in (
        (t_pre_cutover, "OVERNIGHT", "STOP_LIMIT"),
        (t_sip_launch, "OVERNIGHT", "STOP_LIMIT"),
        (t_premarket, "PRE_MARKET", "STOP_LIMIT"),
        (t_rth, "RTH", "STOP_MARKET"),
        (t_after, "AFTER_HOURS", "STOP_LIMIT"),
    ):
        sim.set_time(dt_utc)
        assert eng.classify_us_equity_session_et(_to_ns(dt_utc)) == expected_sess
        prof = eng.get_session_protection_profile(expected_sess)
        assert prof.order_mode == expected_mode
        if expected_mode == "STOP_LIMIT":
            assert prof.limit_collar_pct > Decimal("0")
        exe.ensure_native_protective_stops(farm, guards, session=expected_sess, now_utc=sim.now)
        guard.last_exit_check = 0.0
        exe.drive_guard_price(
            guard, Decimal("150.00"), expected_sess, trade_ts=sim.now, now_utc=sim.now
        )
        open_stops = [
            o
            for o in sim.inspect_orders("open", "MRNA")
            if o.type in {OrderType.STOP, OrderType.STOP_LIMIT}
        ]
        assert len(open_stops) == 1
        cov = exe.build_lossless_coverage_record(
            farm,
            guards,
            {
                "ALPACA_PA1": {"MRNA": sim.get_open_position("MRNA")},
                "ALPACA_PA2": {},
                "ALPACA_PA3": {},
            },
            session=expected_sess,
            now_utc=sim.now,
            last_feed_trade={DataFeed.SIP: sim.now, DataFeed.BOATS: sim.now},
        )
        assert cov["unprotected_shares_count"] == 0
        assert guard.stop > Decimal("0")


# ---------------------------------------------------------------------------
# Scenario 5: Degraded Wide-Spread Micro-Cap + Dilution + Drawdown Fuse Stress
# ---------------------------------------------------------------------------
def test_t4_s5_degraded_microcap_dilution_and_drawdown_fuse_stress_workload(
    tmp_path: Path,
) -> None:
    """Scenario 5: S-3/424B5 dilution + 250 bps junk + -1.50% fuse in FaultInjectingAlpacaSim."""
    as_of_ns = _helpers.et_to_utc_ns("2026-10-15", "15:00:00")

    # 1. S-3 / 424B5 dilution-flagged small-cap vs clean MRNA quality.
    diluted_fund = conv.compute_fundamental_quality_profile(
        filer_category="Non-accelerated filer",
        entity_type="operating",
        public_float_usd=Decimal("18000000"),
        shares_outstanding=Decimal("25000000"),
        market_cap_usd=Decimal("45000000"),
        sec_pit_filings_count=6,
        recent_filing_forms=["8-K", "S-3", "424B5"],
        sec_accepted_ns=as_of_ns - 3600_000_000_000,
        known_from_date="2026-10-12",
        as_of_ns=as_of_ns,
        as_of_date="2026-10-15",
    )
    assert diluted_fund.dilution_risk_flag is True

    # Wide-spread dead micro-cap (250 bps, $50k 20d dvol) -> liquidity crushed & pyramid refused.
    junk_liq = conv.compute_liquidity_quality_profile(
        dollar_vol_20d_usd=Decimal("50000"),
        spread_bps=Decimal("250.0"),
        l1_depth_usd=Decimal("1500"),
        session="RTH",
    )
    junk_sig = conv.EarlySecondBreakingPointSignal(
        symbol="JUNK",
        side="LONG",
        session="RTH",
        trigger_interval="1m",
        breaking_point_stage="POST_CRITICAL_CONTINUATION",
        volume_impulse_ratio=Decimal("1.2"),
        mtf_alignment_count=1,
        intervals_available_count=2,
        n_ignition_events=4,
        hit_1r_rate=Decimal("0.20"),
        hit_2r_rate=Decimal("0.05"),
        stop_survival_rate=Decimal("0.10"),
        fundamental_quality=diluted_fund,
        liquidity_quality=junk_liq,
        natr_pct=Decimal("0.04"),
        tod_rvol=Decimal("1.1"),
        bar_vol_ratio=Decimal("1.1"),
        research_conviction_score=Decimal("30.0"),
        session_count=12,
        as_of_ns=as_of_ns,
        as_of_date="2026-10-15",
    )
    junk_conf = conv.evaluate_symbol_opportunity_confidence(
        conv.early_second_signal_to_playback_input(junk_sig)
    )
    assert junk_conf.leverage_tier == "SCARCE_OR_LOW_CONFIDENCE"

    # 2. (a) Verify tripped -1.50% DailyDrawdownBreaker blocks AutoLeverage EVEN with a fresh
    #        non-exhausted ProtectiveExitRateBudget (never masked by rate_budget exhaustion).
    breaker = rk.DailyDrawdownBreaker(Decimal("100000"))
    assert breaker.update(realized_pnl=Decimal("-1500")) is False
    assert breaker.tripped is True
    # Partial recovery keeps breaker latched.
    assert breaker.update(realized_pnl=Decimal("-1500"), unrealized_pnl=Decimal("1100")) is False

    fresh_budget = rk.ProtectiveExitRateBudget(max_rpm=200)
    assert fresh_budget.try_consume(500.0, is_exit=False) is True
    junk_signal = conv.ConvictionSignalInput(
        symbol="JUNK",
        as_of_ns=as_of_ns,
        sec_accepted_ns=diluted_fund.sec_accepted_ns,
        entry_price=Decimal("1.80"),
        research_conviction_score=Decimal("30.0"),
        session="RTH",
    )
    dec = conv.resolve_quality_confidence_auto_leverage(
        junk_signal,
        junk_conf,
        drawdown_breaker=breaker,
        rate_budget=fresh_budget,
        now_s=501.0,
    )
    assert dec.tier == "DISARMED"
    assert dec.entry_allowed is False
    assert dec.sized_shares == 0
    assert dec.blocked_reason is not None
    assert "drawdown" in dec.blocked_reason.lower() or "fuse" in dec.blocked_reason.lower()

    #    (b) Separately exhaust entry slots on ProtectiveExitRateBudget and verify entry blocking
    #        plus 100% availability of the 10% exit reserve.
    rate_budget = rk.ProtectiveExitRateBudget(max_rpm=200)
    for idx in range(180):
        assert rate_budget.try_consume(500.0 + idx * 0.01, is_exit=False) is True
    assert rate_budget.try_consume(505.0, is_exit=False) is False

    healthy_breaker = rk.DailyDrawdownBreaker(Decimal("100000"))
    dec_budget = conv.resolve_quality_confidence_auto_leverage(
        junk_signal,
        junk_conf,
        drawdown_breaker=healthy_breaker,
        rate_budget=rate_budget,
        now_s=505.5,
    )
    assert dec_budget.tier == "DISARMED"
    assert dec_budget.entry_allowed is False
    assert dec_budget.sized_shares == 0
    assert dec_budget.blocked_reason == "PROTECTIVE_EXIT_RATE_RESERVE_ONLY"
    for j in range(20):
        assert rate_budget.try_consume(506.0 + j * 0.01, is_exit=True) is True

    # 3. Active Guard stops survive fault injection via ProtectiveExitRateBudget exit reserve.
    rth_t = datetime(2026, 12, 7, 11, 0, tzinfo=_NY_TZ).astimezone(UTC)
    sim = FaultInjectingAlpacaSim(start=rth_t, session="RTH")
    sim.set_asset("MRNA", marginable=True)
    sim.set_price("MRNA", "150.00")
    sim.submit_order(
        MarketOrderRequest(symbol="MRNA", qty=50, side=OrderSide.BUY, time_in_force=TimeInForce.DAY)
    )
    sim.get_all_positions()
    farm = pf.PaperFarmCoordinator(
        tmp_path / "stress_guard",
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(start=rth_t),
            "ALPACA_PA3": FaultInjectingAlpacaSim(start=rth_t),
        },
        alpaca_rate_budget_max_rpm=200,
    )
    # Simulate 180 entry slots consumed on lane budget -> only 20 exit reserve slots left.
    lane_budget = farm.lanes["ALPACA_PA1"].rate_budget
    for idx in range(lane_budget.max_rpm - lane_budget.exit_reserve_rpm):
        assert lane_budget.try_consume(10.0 + idx * 0.001, is_exit=False) is True
    assert lane_budget.try_consume(12.0, is_exit=False) is False

    guards: dict[str, exe.Guard] = {}
    exe.adopt_unmanaged_broker_positions(farm, guards, session="RTH", now_utc=sim.now)
    exe.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now)
    cov = exe.build_lossless_coverage_record(
        farm,
        guards,
        {
            "ALPACA_PA1": {"MRNA": sim.get_open_position("MRNA")},
            "ALPACA_PA2": {},
            "ALPACA_PA3": {},
        },
        session="RTH",
        now_utc=sim.now,
        last_feed_trade={DataFeed.SIP: sim.now},
    )
    assert cov["unprotected_shares_count"] == 0
    assert cov["all_shares_protected"] is True


# ---------------------------------------------------------------------------
# Scenario 6: Full Tier-0 Governance, Formal Risk, & Living ADR Verification
# ---------------------------------------------------------------------------
def _banned_text_imports(path: Path, source: str) -> bool:
    if path == _helpers.REPO_ROOT / "src/tier0_sota/live/scanner.py":
        allowed = (
            "from requests import Response",
            "from requests.adapters import HTTPAdapter",
            "from requests.exceptions import RequestException, Timeout",
        )
        source = "\n".join(line for line in source.splitlines() if line not in allowed)
    banned_imports_re = re.compile(
        r"^\s*(?:import|from)\s+(?:yfinance|backtrader|backtesting|mlfinlab|requests|httpx|aiohttp|ib_async|ccxt|freqtrade)\b",
        re.MULTILINE,
    )
    return banned_imports_re.search(source) is not None


def test_t4_s6_full_tier0_governance_formal_risk_and_living_adr_verification() -> None:
    """Scenario 6: risk.py SHA-256, Z3 proofs, MCP smoke, zero banned libs, ADR-0041+ & manifest."""
    from evals import formal_risk_z3
    from scripts import nautilus_mcp_server, sync_manifest

    # 1. Immutable risk.py SHA-256.
    risk_path = _helpers.REPO_ROOT / "src" / "tier0_sota" / "risk.py"
    assert hashlib.sha256(risk_path.read_bytes()).hexdigest() == _helpers.RISK_KERNEL_SHA256

    # 2. Z3 SMT counterexample-refutation proofs pass cleanly (no subprocess pytest/just).
    z3_res = formal_risk_z3.prove_all_risk_invariants()
    assert z3_res["all_unsat"] is True
    assert z3_res["proofs_count"] == 5

    # 3. FastMCP offline smoke check passes with live_execution_enabled=False.
    mcp_smoke = nautilus_mcp_server.run_smoke_check()
    assert mcp_smoke["ok"] is True
    assert mcp_smoke["live_execution_enabled"] is False
    assert mcp_smoke["tools_count"] >= 10

    # 4. Zero banned libraries & zero live broker endpoints across src/ & tests/e2e_extreme_mover/.
    forbidden_live_host = "api." + "alpaca.markets"
    scan_dirs = [
        _helpers.REPO_ROOT / "src" / "tier0_sota",
        _helpers.REPO_ROOT / "tests" / "e2e_extreme_mover",
    ]
    for scan_dir in scan_dirs:
        for py_file in scan_dir.rglob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            assert not _banned_text_imports(py_file, content), f"Banned import in {py_file}"
            if py_file.name != "paper_farm.py":
                assert forbidden_live_host not in content, f"Live host leak in {py_file}"

    # 5. M4 Living MADR 4.0 ADR-0041+ & research doc & CATALOG.md & ARCHITECTURE_MANIFEST.json.
    adr_dir = _helpers.REPO_ROOT / "docs" / "adr"
    adr_0041_plus = sorted(p for p in adr_dir.glob("ADR-00*.md") if int(p.stem.split("-")[1]) >= 41)
    assert len(adr_0041_plus) >= 1, "Missing M4 living MADR 4.0 ADR-0041+"
    latest_adr = adr_0041_plus[-1]
    adr_text = latest_adr.read_text(encoding="utf-8")
    assert "schema-version: tier0.adr.v1" in adr_text
    catalog_text = (adr_dir / "CATALOG.md").read_text(encoding="utf-8")
    assert latest_adr.stem in catalog_text, f"{latest_adr.stem} missing from docs/adr/CATALOG.md"

    rc_manifest = sync_manifest.main(["--check"])
    assert rc_manifest == 0, "ARCHITECTURE_MANIFEST.json out of sync; run sync_manifest.py --write"


def test_observer_text_import_controls() -> None:
    scanner = _helpers.REPO_ROOT / "src/tier0_sota/live/scanner.py"
    forms = (
        "from requests import Response",
        "from requests.adapters import HTTPAdapter",
        "from requests.exceptions import RequestException, Timeout",
    )
    for line in forms:
        assert not _banned_text_imports(scanner, line)
        for other in ("src/tier0_sota/live/other.py", "tests/e2e_extreme_mover/scanner.py"):
            assert _banned_text_imports(_helpers.REPO_ROOT / other, line)
    for line in (
        "import requests",
        "from requests import Response, Session",
        "from requests.adapters import HTTPAdapter as Adapter",
        "import httpx",
    ):
        assert _banned_text_imports(scanner, line)
