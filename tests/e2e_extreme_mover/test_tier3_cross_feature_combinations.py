"""Tier 3 E2E Tests: Pairwise Cross-Feature Combinatorial Pipelines (F1-F6).

The eight pipelines below connect pairs of features from F1..F6 end-to-end
without mocks that bypass business logic.
  1. F1 <-> F2: Paginated 10k RPM backfill + PIT split -> Market-wide Stream & Polars MTF sync.
  2. F1 <-> F3: Pre-wall lake & df10 -> Nautilus v2 + hftbacktest + 6-gate falsification.
  3. F2 <-> F3: Unlimited StockDataStream (1s/5s/15s) -> EarlySecondBreakingPointSignal + LULD/SSR.
  4. F3 <-> F4: Playback signals + PIT SEC/FINRA tables -> AutoLeverageDecision (MRNA vs SLGL).
  5. F4 <-> F5: AutoLeverageDecision (Stage-1/2/Reg-T) -> Guard in FaultInjectingAlpacaSim.
  6. F3 <-> F5: Early-second candidates -> TradingView watchlists/presets & FastMCP advisory.
  7. F1 <-> F4: Concurrent 10k RPM Market Data sweep + ProtectiveExitRateBudget + -1.50% breaker.
  8. F5 <-> F6: End-to-end watchlist/lossless artifacts -> schema_v1, risk SHA-256, & ADR/manifest.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from alpaca.common.exceptions import APIError
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.requests import CorporateActionsRequest, StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.enums import AssetExchange, OrderSide, TimeInForce
from alpaca.trading.models import Asset, TradeAccount
from alpaca.trading.requests import MarketOrderRequest
from nautilus_trader import model as nm
from tests.alpaca_sim import FaultInjectingAlpacaSim
from tests.e2e_extreme_mover import _helpers
from tests.e2e_extreme_mover.conftest import FakeMarketDataTransport, FakeStockDataStream

from tier0_sota import conviction as conv
from tier0_sota import discovery as disc
from tier0_sota import research as res
from tier0_sota import risk as rk
from tier0_sota import sim_modules as sm
from tier0_sota.live import execution as exe
from tier0_sota.live import paper_farm as pf
from tier0_sota.live import runner
from tier0_sota.tv import TvAlertV1, tickets

_NY_TZ = ZoneInfo("America/New_York")


def _make_account_snapshot(
    equity: str = "100000", multiplier: str = "4"
) -> conv.BrokerMarginSnapshot:
    eq_d = Decimal(equity)
    mult_d = Decimal(multiplier)
    acct = TradeAccount.model_validate(
        {
            "id": "00000000-0000-4000-8000-000000000101",
            "account_number": "SIM_PAPER_T3",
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


def _make_asset_policy(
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
            "id": "00000000-0000-4000-8000-000000000202",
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


def _mrna_and_slgl_pit_inputs(
    lake_root: Path,
) -> tuple[
    conv.FundamentalQualityProfile,
    conv.LiquidityQualityProfile,
    conv.FundamentalQualityProfile,
    conv.LiquidityQualityProfile,
    int,
]:
    as_of_ns = _helpers.et_to_utc_ns("2026-10-15", "15:55:00")
    pub = lake_root / "public-tables"
    drv = lake_root / "derived"
    sec_symbols_df = pl.read_parquet(pub / "sec_symbols.parquet")
    sec_float_df = pl.read_parquet(pub / "sec_float.parquet")
    sec_shares_df = pl.read_parquet(pub / "sec_shares.parquet")
    sec_filings_df = pl.read_parquet(pub / "sec_filings.parquet")
    short_interest_df = pl.read_parquet(pub / "short_interest.parquet")
    df10_df = pl.read_parquet(drv / "df10_daily_20d_baselines.parquet")

    build_pit = _helpers.require_contract(
        "tier0_sota.conviction",
        "build_pit_fundamental_and_liquidity_profiles_from_frames",
        owner="M3",
    )
    mrna_fund, mrna_liq = build_pit(
        symbol="MRNA",
        as_of_ns=as_of_ns,
        as_of_date="2026-10-15",
        enforce_prewall=True,
        sec_symbols_df=sec_symbols_df,
        sec_float_df=sec_float_df,
        sec_shares_df=sec_shares_df,
        sec_filings_df=sec_filings_df,
        short_interest_df=short_interest_df,
        daily_baselines_df=df10_df,
        ref_price=Decimal("152.50"),
        spread_bps=Decimal("5.0"),
        l1_depth_usd=Decimal("250000"),
    )
    slgl_fund, slgl_liq = build_pit(
        symbol="SLGL",
        as_of_ns=as_of_ns,
        as_of_date="2026-10-15",
        enforce_prewall=True,
        sec_symbols_df=sec_symbols_df,
        sec_float_df=sec_float_df,
        sec_shares_df=sec_shares_df,
        sec_filings_df=sec_filings_df,
        short_interest_df=short_interest_df,
        daily_baselines_df=df10_df,
        ref_price=Decimal("4.40"),
        spread_bps=Decimal("25.0"),
        l1_depth_usd=Decimal("12000"),
    )
    assert mrna_liq is not None and slgl_liq is not None
    return mrna_fund, mrna_liq, slgl_fund, slgl_liq, as_of_ns


# ---------------------------------------------------------------------------
# 1. F1 <-> F2: Paginated Algo Trader Plus Backfill -> Stream & MTF Polars Sync
# ---------------------------------------------------------------------------
def test_t3_01_f1_f2_paginated_backfill_into_mtf_stream_and_polars_sync(
    fake_market_data_transport: FakeMarketDataTransport,
    fake_stock_data_stream_factory: Callable[..., FakeStockDataStream],
) -> None:
    """F1<->F2: Paginated 10k RPM backfill + SLGL split -> StockDataStream & Polars MTF sync."""
    budgeter_cls = _helpers.require_contract(
        "tier0_sota.live.scanner", "AlgoTraderPlusBudgeter", owner="M1"
    )
    fetch_bars = _helpers.require_contract(
        "tier0_sota.live.scanner", "fetch_stock_bars_paginated", owner="M1"
    )
    fetch_actions = _helpers.require_contract(
        "tier0_sota.live.scanner", "fetch_corporate_actions_paginated", owner="M1"
    )
    build_mtf = _helpers.require_contract(
        "tier0_sota.live.scanner", "build_mtf_sync_frame", owner="M1"
    )
    sync_streams = _helpers.require_contract(
        "tier0_sota.live.execution", "sync_market_data_streams", owner="M1"
    )
    mtf_buf_cls = _helpers.require_contract(
        "tier0_sota.live.execution", "LiveMTFSyncBuffer", owner="M1"
    )

    budgeter = budgeter_cls(limit_rpm=10_000)
    stock_client = fake_market_data_transport.stock_client
    stock_client.max_points_per_page = 12  # Force multi-page next_page_token across symbols

    req = StockBarsRequest(
        symbol_or_symbols=["SPY", "TQQQ", "SOXL", "MRNA", "SLGL"],
        timeframe=TimeFrame(1, TimeFrameUnit.Minute),
        start=datetime(2024, 12, 23, 14, 30, tzinfo=UTC),
        end=datetime(2026, 8, 20, 0, 0, tzinfo=UTC),
        feed=DataFeed.SIP,
        adjustment=Adjustment.RAW,
    )
    paged_bars = fetch_bars(stock_client, req, budgeter=budgeter, page_limit=12)
    assert set(paged_bars.keys()) == {"SPY", "TQQQ", "SOXL", "MRNA", "SLGL"}
    # Multi-page requests must have happened without truncating trailing SLGL.
    assert len(stock_client.request_log) >= 5
    assert len(paged_bars["SLGL"]) >= 30

    corp_req = CorporateActionsRequest(
        start=date(2025, 5, 1),
        end=date(2025, 5, 10),
    )
    actions_map = fetch_actions(
        fake_market_data_transport.corporate_actions_client, corp_req, budgeter=budgeter
    )
    assert "reverse_splits" in actions_map
    first_split = actions_map["reverse_splits"][0]
    assert first_split.symbol == "SLGL" and first_split.old_rate == 10.0

    # PIT split adjustment on SLGL bars around 2025-05-05 1:10 reverse split.
    slgl_raw_df = pl.DataFrame(
        [
            {
                "symbol": "SLGL",
                "t_ns": int(b.timestamp.timestamp() * 1_000_000_000),
                "o": float(b.open),
                "h": float(b.high),
                "l": float(b.low),
                "c": float(b.close),
                "v": float(b.volume),
                "n": int(b.trade_count or 1),
                "vw": float(b.vwap or b.close),
            }
            for b in paged_bars["SLGL"]
        ]
    )
    slgl_event = sm.CorporateActionEvent(
        symbol="SLGL",
        ex_date_iso="2025-05-05",
        action_type="REVERSE_SPLIT",
        split_ratio=Decimal("0.1"),
    )
    pre_split_view = sm.adjust_bars_df_pit(
        slgl_raw_df, [slgl_event], as_of_date_iso="2025-05-02", enforce_prewall=True
    )
    post_split_view = sm.adjust_bars_df_pit(
        slgl_raw_df, [slgl_event], as_of_date_iso="2025-05-05", enforce_prewall=True
    )
    t_may2 = _helpers.et_to_utc_ns("2025-05-02", "09:30:00")
    may2_pre = pre_split_view.filter(pl.col("t_ns") == t_may2)["c"].item()
    may2_post = post_split_view.filter(pl.col("t_ns") == t_may2)["c"].item()
    assert may2_post == pytest.approx(may2_pre * 10.0, rel=1e-4)

    # Resample MRNA trade ticks & synced bars across 1s..1D with zero lookahead.
    mrna_ticks = _helpers.build_mrna_trade_ticks("2026-08-19", count=120, step_ms=500)
    mtf_df = build_mtf(
        mrna_ticks,
        symbol="MRNA",
        intervals=("1s", "5s", "15s", "1m", "5m", "15m", "1h", "1D"),
        enforce_prewall=True,
        pit_split_adjusted=True,
    )
    assert mtf_df.height > 0
    assert set(["1s", "5s", "15s", "1m"]).issubset(set(mtf_df["interval"].unique().to_list()))
    assert mtf_df.filter(pl.col("t_close_ns") > _helpers.DISCOVERY_WALL_UTC_NS).height == 0
    dupes = mtf_df.group_by(["symbol", "interval", "timestamp_ns"]).len().filter(pl.col("len") > 1)
    assert dupes.height == 0

    # Feed into market-wide StockDataStream (SIP + BOATS) and LiveMTFSyncBuffer.
    sip_stream = fake_stock_data_stream_factory(feed=DataFeed.SIP)
    boats_stream = fake_stock_data_stream_factory(feed=DataFeed.BOATS)
    buf = mtf_buf_cls(max_bars_per_interval=120)
    watching: set[str] = set()
    desired = {"SLGL", "MRNA", "SPY", "TQQQ", "SOXL"}
    sync_streams(
        {DataFeed.SIP: sip_stream, DataFeed.BOATS: boats_stream},
        desired=desired,
        watching=watching,
        trade_callbacks={
            DataFeed.SIP: lambda tr: buf.on_trade(tr, feed=DataFeed.SIP),
            DataFeed.BOATS: lambda tr: buf.on_trade(tr, feed=DataFeed.BOATS),
        },
        bar_callbacks={
            DataFeed.SIP: lambda br: buf.on_bar(br, interval="1m", feed=DataFeed.SIP),
            DataFeed.BOATS: lambda br: buf.on_bar(br, interval="1m", feed=DataFeed.BOATS),
        },
    )
    assert desired.issubset(sip_stream.subscribed_trades)
    assert desired.issubset(boats_stream.subscribed_trades)
    for row in mrna_ticks.head(12).to_dicts():
        sip_stream.emit_trade(
            "MRNA",
            float(row["p"]),
            int(row["s"]),
            timestamp=datetime.fromtimestamp(int(row["t_ns"]) / 1_000_000_000, tz=UTC),
        )
    stream_mtf = buf.get_mtf_frame(symbols=["MRNA"], enforce_prewall=True, pit_split_adjusted=True)
    assert stream_mtf.height > 0
    assert stream_mtf.filter(pl.col("t_close_ns") > _helpers.DISCOVERY_WALL_UTC_NS).height == 0


# ---------------------------------------------------------------------------
# 2. F1 <-> F3: Pre-Wall Backfill & df10 -> Nautilus v2 + hftbacktest + 6-Gate
# ---------------------------------------------------------------------------
def test_t3_02_f1_f3_prewall_backfill_nautilus_hftbacktest_six_gate_falsification(
    prewall_extreme_mover_lake: Path,
) -> None:
    """F1<->F3: Pre-wall lake + df10 -> Nautilus v2 + hftbacktest + 6-gate falsification."""
    load_df10 = _helpers.require_contract(
        "tier0_sota.live.scanner", "load_df10_baseline_map", owner="M1"
    )
    baselines = load_df10(
        ["SLGL", "MRNA"],
        as_of_date=date(2026, 10, 15),
        parquet_path=prewall_extreme_mover_lake / "derived" / "df10_daily_20d_baselines.parquet",
    )
    assert "SLGL" in baselines and "MRNA" in baselines

    slgl_bars = _helpers.build_rule612_crossing_bars("SLGL", day="2024-12-23", count=30)
    mrna_bars = disc.load_minute_bars_day(
        "2026-08-19", symbols=["MRNA"], root=prewall_extreme_mover_lake
    )
    assert slgl_bars.height == 30 and mrna_bars.height == 30

    slgl_pb = disc.evaluate_symbol_mtf_volume_playback(slgl_bars, symbol="SLGL")
    mrna_pb = disc.evaluate_symbol_mtf_volume_playback(mrna_bars, symbol="MRNA")
    assert slgl_pb["symbol"] == "SLGL" and mrna_pb["symbol"] == "MRNA"

    slgl_replay = res.replay_mover_with_nautilus_v2(
        slgl_bars, symbol="SLGL", prior_close=0.429, baseline_vol=53_928.35
    )
    mrna_replay = res.replay_mover_with_nautilus_v2(
        mrna_bars, symbol="MRNA", prior_close=62.96, baseline_vol=5_369_030.15
    )
    assert slgl_replay["live_execution_enabled"] is False
    assert mrna_replay["paper_only"] is True
    assert slgl_replay["excluded_from_calibration"] is False
    assert mrna_replay["excluded_from_calibration"] is False

    # hftbacktest RiskAdverseQueueModel L1 queue markout on both SLGL & MRNA slices.
    for sym, day in (("SLGL", "2024-12-23"), ("MRNA", "2026-08-19")):
        q_df, t_df = _helpers.build_l1_queue_slice(sym, day=day, n_quotes=120, n_trades=60)
        l1 = res.evaluate_hftbacktest_queue_markout(
            q_df,
            t_df,
            symbol=sym,
            side="BUY",
            qty=10.0,
            queue_model="risk_adverse",
        )
        assert l1["queue_model"] == "RiskAdverseQueueModel"
        assert float(l1["fill_price"]) > 0.0
        assert float(l1["fill_ratio"]) > 0.0

    # 6-gate statistical falsification across LONG, SHORT, COMBINED (>= 48 trades/leg).
    assert res.cpcv_min_samples() == 48
    rets = _helpers.build_synthetic_trade_returns(n_per_leg=60, mean_bps=65.0, std_bps=25.0)
    for leg in ("LONG", "SHORT", "COMBINED"):
        verdict = res.falsify_trade_returns(rets[leg], n_trials_total=10, pbo=0.05)
        assert verdict["n_trades"] >= 48
        assert verdict["cpcv_oos_paths"] == 21
        assert verdict["promoted"] is True
        assert all(bool(v) for v in verdict["gate_checks"].values())

    # Sub-floor (< 48) MUST fail falsification loudly.
    under_floor = res.falsify_trade_returns(rets["SHORT"][:47], n_trials_total=10, pbo=0.05)
    assert under_floor["cpcv_oos_paths"] == 0
    assert under_floor["promoted"] is False


# ---------------------------------------------------------------------------
# 3. F2 <-> F3: Unlimited StockDataStream -> EarlySecond Signal + LULD/SSR
# ---------------------------------------------------------------------------
def test_t3_03_f2_f3_unlimited_stream_mtf_resampling_drives_early_second_signal_with_luld_ssr(
    fake_stock_data_stream_factory: Callable[..., FakeStockDataStream],
) -> None:
    """F2<->F3: Unlimited US StockDataStream (1s/5s/15s) -> EarlySecondSignal under LULD/SSR."""
    sync_streams = _helpers.require_contract(
        "tier0_sota.live.execution", "sync_market_data_streams", owner="M1"
    )
    mtf_buf_cls = _helpers.require_contract(
        "tier0_sota.live.execution", "LiveMTFSyncBuffer", owner="M1"
    )
    detect_bp = _helpers.require_contract(
        "tier0_sota.discovery", "detect_early_second_breaking_points", owner="M2"
    )
    sig_cls = _helpers.require_contract(
        "tier0_sota.conviction", "EarlySecondBreakingPointSignal", owner="M3"
    )
    eval_conf = _helpers.require_contract(
        "tier0_sota.conviction", "evaluate_symbol_opportunity_confidence", owner="M3"
    )
    to_pb = _helpers.require_contract(
        "tier0_sota.conviction", "early_second_signal_to_playback_input", owner="M3"
    )

    stream = fake_stock_data_stream_factory(feed=DataFeed.SIP)
    buf = mtf_buf_cls(max_bars_per_interval=240)
    universe = {f"EQ{i:04d}" for i in range(1050)} | {"MRNA", "SLGL", "SPY", "TQQQ", "SOXL"}
    watching: set[str] = set()
    added, removed = sync_streams(
        {DataFeed.SIP: stream},
        desired=universe,
        watching=watching,
        trade_callbacks={DataFeed.SIP: lambda tr: buf.on_trade(tr, feed=DataFeed.SIP)},
        chunk_size=250,
    )
    assert len(added) == len(universe) and removed == set()
    assert len(stream.subscribed_trades) >= 1055

    # Stream sub-second MRNA & SLGL trades into 1s/5s/15s/1m left-closed Polars buckets.
    mrna_ticks = _helpers.build_mrna_trade_ticks(
        "2026-08-19", count=120, step_ms=500, spike_at_idx=20
    )
    slgl_ticks = _helpers.build_slgl_trade_ticks(
        "2024-12-23", count=180, step_ms=500, spike_at_idx=30
    )
    for df in (mrna_ticks, slgl_ticks):
        for row in df.to_dicts():
            stream.emit_trade(
                str(row["symbol"]),
                float(row["p"]),
                int(row["s"]),
                timestamp=datetime.fromtimestamp(int(row["t_ns"]) / 1_000_000_000, tz=UTC),
            )

    mtf = buf.get_mtf_frame(
        symbols=["MRNA", "SLGL"], intervals=("1s", "5s", "15s", "1m"), enforce_prewall=True
    )
    assert mtf.filter(pl.col("interval") == "1s").height >= 20
    assert mtf.filter(pl.col("interval") == "5s").height >= 4
    assert mtf.filter(pl.col("interval") == "15s").height >= 2
    assert mtf.filter(pl.col("interval") == "1m").height >= 1

    # Verify LULD halt & RegSHO Rule 201 SSR enforcement alongside M2 -> M3 detection.
    halt_start = _helpers.et_to_utc_ns("2024-12-23", "09:31:00")
    halt_end = _helpers.et_to_utc_ns("2024-12-23", "09:36:00")
    luld = sm.LuldHaltReopenModule(
        sm.LuldHaltReopenConfig(explicit_halt_windows={"SLGL": ((halt_start, halt_end),)})
    )
    assert luld.is_halted("SLGL", halt_start + 1_000_000) is True
    assert luld.is_halted("SLGL", halt_end + 1_000_000) is False

    ssr = sm.RegShoRule201SsrModule(
        sm.RegShoRule201SsrConfig(prior_close_by_symbol={"SLGL": Decimal("0.80")})
    )
    slgl_drop_tick = nm.TradeTick(
        instrument_id=nm.InstrumentId.from_str("SLGL.XNAS"),
        price=nm.Price.from_str("0.7000"),
        size=nm.Quantity.from_int(100),
        aggressor_side=nm.AggressorSide.SELL,
        trade_id=nm.TradeId("SSR-1"),
        ts_event=halt_start - 1_000_000,
        ts_init=halt_start - 1_000_000,
    )
    ssr.pre_process(slgl_drop_tick)
    assert ssr.is_ssr_active("SLGL", halt_start) is True
    ssr_eval = ssr.evaluate_short_order(
        symbol="SLGL",
        ts_ns=halt_start,
        best_bid=Decimal("0.70"),
        order_price=Decimal("0.69"),
        tick_size=Decimal("0.0001"),
    )
    assert ssr_eval.repriced_price == Decimal("0.7001")

    # Invoke M2 breaking-point detector directly on LiveMTFSyncBuffer 1s/5s/15s/1m frames.
    mrna_signals = detect_bp(mtf.filter(pl.col("symbol") == "MRNA"), symbol="MRNA")
    slgl_signals = detect_bp(
        mtf.filter(pl.col("symbol") == "SLGL"), symbol="SLGL", prior_20d_high=0.90
    )
    assert len(mrna_signals) >= 1
    assert len(slgl_signals) >= 1

    all_signals = [*mrna_signals, *slgl_signals]
    detected_stages = {sig.breaking_point_stage for sig in all_signals}
    assert "EARLY_IGNITION" in detected_stages
    assert detected_stages & {"CRITICAL_BREAKOUT", "POST_CRITICAL_CONTINUATION"}

    for sig in all_signals:
        assert isinstance(sig, sig_cls)
        assert sig.trigger_interval in ("1s", "5s", "15s", "1m")
        assert sig.volume_impulse_ratio >= Decimal("3.0")
        conf = eval_conf(to_pb(sig))
        # Early-mover M2 signals feed cleanly into M3 confidence without false disarming.
        assert conf.disarmed is False
        assert conf.confidence_score > Decimal("0")
        assert conf.early_extreme_volume_confirmed is True


# ---------------------------------------------------------------------------
# 4. F3 <-> F4: Causal Playback + PIT SEC/FINRA -> AutoLeverageDecision
# ---------------------------------------------------------------------------
def test_t3_04_f3_f4_causal_playback_and_pit_sec_finra_feed_auto_leverage_decision(
    prewall_extreme_mover_lake: Path,
) -> None:
    """F3<->F4: Playback + PIT SEC/FINRA tables -> MRNA max leverage vs SLGL strictly lower."""
    mrna_fund, mrna_liq, slgl_fund, slgl_liq, as_of_ns = _mrna_and_slgl_pit_inputs(
        prewall_extreme_mover_lake
    )
    # Post-wall short_interest (known_from=2026-10-27) & sec_filings (2026-10-20) must be excluded.
    assert mrna_fund.known_from_date == "2026-10-12"
    assert mrna_fund.sec_accepted_ns is not None and mrna_fund.sec_accepted_ns <= as_of_ns
    assert mrna_fund.public_float_usd == Decimal("9900000000.0")
    assert mrna_fund.shares_outstanding == Decimal("399235889.0")
    # FPI SLGL has no sec_float row -> safely handled with None without crashing.
    assert slgl_fund.public_float_usd is None
    assert mrna_fund.fundamental_quality_score > slgl_fund.fundamental_quality_score

    sig_cls = _helpers.require_contract(
        "tier0_sota.conviction", "EarlySecondBreakingPointSignal", owner="M3"
    )
    resolve_auto = _helpers.require_contract(
        "tier0_sota.conviction", "resolve_quality_confidence_auto_leverage", owner="M3"
    )
    auto_dec_cls = _helpers.require_contract(
        "tier0_sota.conviction", "AutoLeverageDecision", owner="M3"
    )

    mrna_sig = sig_cls(
        symbol="MRNA",
        side="LONG",
        session="RTH",
        trigger_interval="1s",
        breaking_point_stage="EARLY_IGNITION",
        volume_impulse_ratio=Decimal("8.0"),
        mtf_alignment_count=5,
        intervals_available_count=5,
        n_ignition_events=1350,
        n_reconcile_events=24,
        hit_1r_rate=Decimal("0.62"),
        hit_2r_rate=Decimal("0.42"),
        stop_survival_rate=Decimal("0.55"),
        fundamental_quality=mrna_fund,
        liquidity_quality=mrna_liq,
        natr_pct=Decimal("0.015"),
        research_conviction_score=Decimal("88.0"),
        session_count=700,
        as_of_ns=as_of_ns,
        as_of_date="2026-10-15",
    )
    slgl_sig = sig_cls(
        symbol="SLGL",
        side="LONG",
        session="RTH",
        trigger_interval="5s",
        breaking_point_stage="CRITICAL_BREAKOUT",
        volume_impulse_ratio=Decimal("4.2"),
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
        research_conviction_score=Decimal("40.0"),
        session_count=699,
        as_of_ns=as_of_ns,
        as_of_date="2026-10-15",
    )

    mrna_conf = conv.evaluate_symbol_opportunity_confidence(
        conv.early_second_signal_to_playback_input(mrna_sig)
    )
    slgl_conf = conv.evaluate_symbol_opportunity_confidence(
        conv.early_second_signal_to_playback_input(slgl_sig)
    )
    snap = _make_account_snapshot("100000", "4")

    mrna_dec = resolve_auto(
        conv.ConvictionSignalInput(
            symbol="MRNA",
            as_of_ns=as_of_ns,
            sec_accepted_ns=mrna_fund.sec_accepted_ns,
            entry_price=Decimal("174.38"),
            research_conviction_score=Decimal("88.0"),
            realized_vol_annual=Decimal("0.22"),
            target_vol_annual=Decimal("0.30"),
            session="RTH",
            natr_pct=Decimal("0.015"),
        ),
        mrna_conf,
        margin_snapshot=snap,
        asset_policy=_make_asset_policy("MRNA"),
        prefer_etf_proxy=False,
    )
    slgl_dec = resolve_auto(
        conv.ConvictionSignalInput(
            symbol="SLGL",
            as_of_ns=as_of_ns,
            sec_accepted_ns=slgl_fund.sec_accepted_ns,
            entry_price=Decimal("1.65"),
            research_conviction_score=Decimal("40.0"),
            realized_vol_annual=Decimal("0.45"),
            target_vol_annual=Decimal("0.30"),
            session="RTH",
            natr_pct=Decimal("0.025"),
        ),
        slgl_conf,
        margin_snapshot=snap,
        asset_policy=_make_asset_policy("SLGL", marginable=False, shortable=False),
        prefer_etf_proxy=False,
    )
    assert isinstance(mrna_dec, auto_dec_cls) and isinstance(slgl_dec, auto_dec_cls)
    assert mrna_dec.tier == "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"
    assert Decimal("0") < mrna_dec.initial_tranche_leverage <= Decimal("1.00")
    assert mrna_dec.max_permitted_leverage == Decimal("4.0000")
    assert slgl_dec.tier == "SCARCE_OR_LOW_CONFIDENCE"
    assert slgl_dec.max_permitted_leverage <= Decimal("0.50")
    assert slgl_dec.initial_tranche_leverage < mrna_dec.initial_tranche_leverage


# ---------------------------------------------------------------------------
# 5. F4 <-> F5: AutoLeverageDecision -> Guard + House-Money Pyramid + Reg-T Trim
# ---------------------------------------------------------------------------
def _early_ignition_opportunity(
    symbol: str,
    as_of_ns: int,
    *,
    fundamental_quality: conv.FundamentalQualityProfile | None = None,
    liquidity_quality: conv.LiquidityQualityProfile | None = None,
) -> conv.SymbolOpportunityConfidence:
    signal = conv.EarlySecondBreakingPointSignal(
        symbol=symbol,
        side="LONG",
        session="RTH",
        trigger_interval="1s",
        breaking_point_stage="EARLY_IGNITION",
        volume_impulse_ratio=Decimal("8.5"),
        mtf_alignment_count=5,
        intervals_available_count=5,
        n_ignition_events=1350,
        hit_1r_rate=Decimal("0.64"),
        hit_2r_rate=Decimal("0.44"),
        stop_survival_rate=Decimal("0.58"),
        fundamental_quality=fundamental_quality,
        liquidity_quality=liquidity_quality,
        natr_pct=Decimal("0.015"),
        research_conviction_score=Decimal("88.0"),
        session_count=700,
        as_of_ns=as_of_ns,
        as_of_date="2026-10-15",
    )
    return conv.evaluate_symbol_opportunity_confidence(
        conv.early_second_signal_to_playback_input(signal)
    )


def _nvda_conviction_signal(as_of_ns: int) -> conv.ConvictionSignalInput:
    return conv.ConvictionSignalInput(
        symbol="NVDA",
        as_of_ns=as_of_ns,
        entry_price=Decimal("37.50"),
        research_conviction_score=Decimal("88.0"),
        session="RTH",
        natr_pct=Decimal("0.015"),
    )


def test_t3_05_f4_f5_auto_leverage_integrates_with_lossless_guard_in_alpaca_sim(
    tmp_path: Path,
    prewall_extreme_mover_lake: Path,
) -> None:
    """F4<->F5: AutoLeverageDecision + Stage-1/2 pyramid + 15:50 ET Reg-T trim in Guard."""
    mrna_fund, mrna_liq, _, _, as_of_ns = _mrna_and_slgl_pit_inputs(prewall_extreme_mover_lake)
    nvda_conf = _early_ignition_opportunity("NVDA", as_of_ns)
    mrna_conf = _early_ignition_opportunity(
        "MRNA", as_of_ns, fundamental_quality=mrna_fund, liquidity_quality=mrna_liq
    )

    rth_open_t = datetime(2026, 12, 7, 15, 0, tzinfo=UTC)  # 10:00 ET
    sim = FaultInjectingAlpacaSim(
        start=rth_open_t,
        session="RTH",
        wash_trade_protection=True,
        wash_trade_model="documented",
        replace_pending="until_time_passes",
    )
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset(
        "MRNA", marginable=True, margin_requirement_long="25", margin_requirement_short="30"
    )
    sim.set_asset(
        "NVDL",
        marginable=True,
        margin_requirement_long="50",
        margin_requirement_short="60",
    )
    sim.set_price("MRNA", "100.00")

    snap = conv.extract_broker_margin_snapshot(sim.get_account())
    assert snap is not None
    # Stage-1 leveraged ETF proxy option vs Stage-2 RTH direct pyramid decision.
    stage1_dec = conv.resolve_quality_confidence_auto_leverage(
        _nvda_conviction_signal(as_of_ns),
        nvda_conf,
        margin_snapshot=snap,
        asset_policy=conv.extract_asset_margin_policy(sim.get_asset("NVDL"), side="LONG"),
        prefer_etf_proxy=True,
    )
    assert stage1_dec.entry_allowed
    assert stage1_dec.symbol == nvda_conf.symbol == "NVDA"
    assert stage1_dec.leverage_stage == "STAGE1_ETF_PROXY"
    assert stage1_dec.resolved_symbol == "NVDL"
    stage2_dec = conv.resolve_quality_confidence_auto_leverage(
        conv.ConvictionSignalInput(
            symbol="MRNA",
            as_of_ns=as_of_ns,
            sec_accepted_ns=mrna_fund.sec_accepted_ns,
            entry_price=Decimal("100.00"),
            research_conviction_score=Decimal("88.0"),
            realized_vol_annual=Decimal("0.20"),
            target_vol_annual=Decimal("0.30"),
            session="RTH",
            natr_pct=Decimal("0.015"),
        ),
        mrna_conf,
        margin_snapshot=snap,
        asset_policy=_make_asset_policy("MRNA"),
        prefer_etf_proxy=False,
    )
    assert stage2_dec.initial_tranche_leverage <= Decimal("1.00")
    assert stage2_dec.arm_house_money_pyramid is True

    # Open initial <= 1.00x position in FaultInjectingAlpacaSim (1000 shares @ $100 = 1.00x).
    sim.open_position("MRNA", 1000, "100.00")
    paper_dir = tmp_path / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    farm = pf.PaperFarmCoordinator(
        paper_dir,
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(start=rth_open_t),
            "ALPACA_PA3": FaultInjectingAlpacaSim(start=rth_open_t),
        },
    )
    lane = farm.lanes["ALPACA_PA1"]
    runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    guards: dict[str, exe.Guard] = {}
    (guard,) = exe.adopt_unmanaged_broker_positions(farm, guards, session="RTH", now_utc=sim.now)

    # Lock BE+fee (lock_tier >= 1) by advancing price to $104.00.
    sim.set_price("MRNA", "104.00")
    guard.last_stop_replace_mono = 0.0
    exe.drive_guard_price(guard, Decimal("104.00"), "RTH", trade_ts=sim.now, now_utc=sim.now)
    sim.complete_replace()
    guard.fetch()
    assert guard.lock_tier >= 1 and guard.stop >= Decimal("100.20")

    # Stage-2 house-money pyramid tranches inside RTH (<= 4.00x cumulative).
    for _ in range(2):
        guard.last_pyramid_mono = 0.0
        guard.last_stop_replace_mono = 0.0
        res_pyr = exe.execute_house_money_pyramid_tranche(
            lane,
            guard,
            session="RTH",
            now_utc=sim.now,
            quote_price=Decimal("104.00"),
            spread_bps=Decimal("3.0"),
            macro_regime=1,
            conviction_score=Decimal("88"),
            realized_vol_annual=Decimal("0.18"),
            target_vol_annual=Decimal("0.30"),
            stress_vix_level=Decimal("16"),
            already_realized_pnl_usd=Decimal("4000"),
            entry_authority="OWNER_LINEAGE",
        )
        assert res_pyr["ok"] is True
        sim.complete_replace()

    pos_after_pyr = sim.get_open_position("MRNA")
    assert pos_after_pyr is not None
    qty_after_pyr = int(Decimal(str(pos_after_pyr.qty)))
    assert qty_after_pyr > 1000
    assert Decimal(qty_after_pyr) * Decimal("104.00") <= Decimal("400000")

    # Advance to 15:50 ET -> Reg-T overnight trim down to <= 2.00x.
    trim_utc = datetime(2026, 12, 7, 15, 50, tzinfo=_NY_TZ).astimezone(UTC)
    sim.set_time(trim_utc)
    guard.last_stop_replace_mono = 0.0
    exe.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now)
    sim.advance(1)
    exe.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now)
    exe.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now)
    sim.get_all_positions()
    pos_eod = sim.get_open_position("MRNA")
    assert pos_eod is not None
    assert Decimal(str(pos_eod.qty)) * Decimal("104.00") <= Decimal("208000")

    cov = exe.build_lossless_coverage_record(
        farm,
        guards,
        {
            "ALPACA_PA1": {"MRNA": pos_eod},
            "ALPACA_PA2": {},
            "ALPACA_PA3": {},
        },
        session="RTH",
        now_utc=sim.now,
        last_feed_trade={DataFeed.SIP: sim.now},
    )
    assert cov["unprotected_shares_count"] == 0
    assert cov["all_shares_protected"] is True


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="ADR-0046 PR-D0 must refuse an NVDA signal paired with an MRNA opportunity",
)
def test_t3_05_mixed_identity_is_refused(prewall_extreme_mover_lake: Path) -> None:
    try:
        mrna_fund, mrna_liq, _, _, as_of_ns = _mrna_and_slgl_pit_inputs(prewall_extreme_mover_lake)
        mrna_conf = _early_ignition_opportunity(
            "MRNA", as_of_ns, fundamental_quality=mrna_fund, liquidity_quality=mrna_liq
        )
        decision = conv.resolve_quality_confidence_auto_leverage(
            _nvda_conviction_signal(as_of_ns),
            mrna_conf,
            margin_snapshot=_make_account_snapshot(),
            prefer_etf_proxy=True,
        )
    except AssertionError as exc:
        pytest.fail(f"Unexpected assertion while evaluating the mixed pair: {exc}")

    if not decision.entry_allowed and decision.blocked_reason != "HOLD_IDENTITY_MISMATCH":
        pytest.fail(f"Mixed pair refused for an unexpected reason: {decision.blocked_reason}")
    assert not decision.entry_allowed, "NVDA was admitted using MRNA's opportunity"


# ---------------------------------------------------------------------------
# 6. F3 <-> F5: Early-Second Candidates -> TV Watchlists & FastMCP Advisory
# ---------------------------------------------------------------------------
def test_t3_06_f3_f5_early_second_candidates_rank_into_tv_watchlist_and_mcp(
    tmp_path: Path,
    prewall_extreme_mover_lake: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F3<->F5: MRNA/SLGL/SOXL breaking-point candidates -> TV watchlists + MCP advisory."""
    from scripts import nautilus_mcp_server as mcp_srv

    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    out_dir = tmp_path / "manifests" / "tv_sota_pack"
    movers_path = tmp_path / "manifests" / "live_whole_market_movers_manifest.json"
    movers_path.parent.mkdir(parents=True, exist_ok=True)
    now_utc = datetime(2026, 10, 15, 14, 30, 10, tzinfo=UTC)
    bar_close = "2026-10-15T14:30:00Z"

    movers_payload = {
        "schema_version": "tier0.whole-market-movers.v2",
        "generated_at_utc": "2026-10-15T14:30:05Z",
        "macro_regime": {"regime": 1},
        "entries": [
            {
                "symbol": "MRNA",
                "exchange": "NASDAQ",
                "last_price": 174.38,
                "prior_close": 116.02,
                "score": 94.0,
                "rvol": 37.12,
                "natr_pct": 0.015,
                "spread_bps": 5.0,
                "extreme_mover_eligible": True,
                "early_second_stage": "EARLY_IGNITION",
                "mtf_sync_score": 95.0,
                "symbol_quality_score": 82.0,
                "confidence_score": 0.86,
                "auto_leverage_tier": "MAX_AUTO_LEVERAGE_EXTREME_VOLUME",
                "max_permitted_leverage": 4.0,
                "lossless_trailing_profile": "4_TIER_LOSSLESS_PROGRESSIVE",
                "bar_close_utc": bar_close,
            },
            {
                "symbol": "SOXL",
                "exchange": "AMEX",
                "last_price": 38.00,
                "prior_close": 36.90,
                "score": 78.0,
                "rvol": 6.5,
                "natr_pct": 0.02,
                "spread_bps": 4.0,
                "extreme_mover_eligible": True,
                "early_second_stage": "CRITICAL_BREAKOUT",
                "mtf_sync_score": 82.0,
                "symbol_quality_score": 68.0,
                "confidence_score": 0.68,
                "auto_leverage_tier": "STANDARD_CONVICTION",
                "max_permitted_leverage": 2.0,
                "lossless_trailing_profile": "4_TIER_LOSSLESS_PROGRESSIVE",
                "bar_close_utc": bar_close,
            },
            {
                "symbol": "SLGL",
                "exchange": "NASDAQ",
                "last_price": 12.50,
                "prior_close": 4.40,
                "score": 61.0,
                "rvol": 340.75,
                "natr_pct": 0.03,
                "spread_bps": 25.0,
                "extreme_mover_eligible": True,
                "early_second_stage": "POST_CRITICAL_CONTINUATION",
                "mtf_sync_score": 71.0,
                "symbol_quality_score": 43.42,
                "confidence_score": 0.379,
                "auto_leverage_tier": "SCARCE_OR_LOW_CONFIDENCE",
                "max_permitted_leverage": 0.5,
                "lossless_trailing_profile": "4_TIER_LOSSLESS_PROGRESSIVE",
                "bar_close_utc": bar_close,
            },
        ],
    }
    movers_path.write_text(json.dumps(movers_payload, indent=2), encoding="utf-8")

    doc = tickets.refresh_tickets_from_paths(
        movers_path=movers_path,
        out_dir=out_dir,
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        now_utc=now_utc,
    )
    assert doc["charter_guards"]["qty"] == 1
    assert doc["charter_guards"]["semi_auto_confirmed"] is False
    assert doc["charter_guards"]["live_execution_enabled"] is False

    wl_text = (out_dir / "tier0_sota_tv_movers_first_live.txt").read_text(encoding="utf-8")
    assert "MRNA" in wl_text and "SOXL" in wl_text and "SLGL" in wl_text
    assert wl_text.index("MRNA") < wl_text.index("SLGL")

    sync_payload = json.loads(
        (out_dir / "tv_watchlist_sync_payload.json").read_text(encoding="utf-8")
    )
    assert sync_payload["schema_version"] == "tier0.tv-watchlist-sync-payload.v1"
    assert sync_payload["zero_cdp"] is True
    assert sync_payload["qty"] == 1
    assert sync_payload["semi_auto_confirmed"] is False
    assert sync_payload["live_execution_enabled"] is False

    mcp_wl = mcp_srv.get_live_watchlist_manifest(str(movers_path))
    assert mcp_wl["ok"] is True
    assert mcp_wl["tv_sync"]["tickets_count"] >= 1
    mcp_adv = mcp_srv.rank_symbols_advisory(
        day="2026-10-15", top_k=5, min_dollar_volume=100_000.0, root=str(prewall_extreme_mover_lake)
    )
    assert mcp_adv["ok"] is True and mcp_adv["advisory_only"] is True
    assert len(mcp_adv["entries"]) >= 1

    # M4 contract from PROJECT.md §3: Watchlist Ranking Record MUST surface these fields!
    required_m4_fields = {
        "early_second_stage",
        "mtf_sync_score",
        "symbol_quality_score",
        "confidence_score",
        "auto_leverage_tier",
        "max_permitted_leverage",
        "lossless_trailing_profile",
    }
    assert len(doc["tickets"]) >= 1
    first_ticket = doc["tickets"][0]
    missing_m4 = sorted(required_m4_fields - set(first_ticket.keys()))
    assert not missing_m4, f"Missing M4 watchlist ranking fields: {missing_m4}"


# ---------------------------------------------------------------------------
# 7. F1 <-> F4: 10,000 RPM Sweep + Exit Reserve + -1.50% Drawdown Breaker
# ---------------------------------------------------------------------------
def test_t3_07_f1_f4_10k_rpm_sweep_exit_reserve_and_drawdown_breaker_coexistence(
    tmp_path: Path,
    fake_market_data_transport: FakeMarketDataTransport,
) -> None:
    """F1<->F4: 10k RPM sweep + 429 backoff never starves exit reserve or unlatches -1.50% fuse."""
    budgeter_cls = _helpers.require_contract(
        "tier0_sota.live.scanner", "AlgoTraderPlusBudgeter", owner="M1"
    )
    fetch_bars = _helpers.require_contract(
        "tier0_sota.live.scanner", "fetch_stock_bars_paginated", owner="M1"
    )

    data_budgeter = budgeter_cls(limit_rpm=10_000, wait_fn=lambda _s: None)
    trade_budget = rk.ProtectiveExitRateBudget(max_rpm=1000)

    # Consume 900 trading entry slots -> entry slots exhausted, 100 exit reserve slots remain.
    for i in range(900):
        assert trade_budget.try_consume(1000.0 + i * 0.01, is_exit=False) is True
    assert trade_budget.try_consume(1010.0, is_exit=False) is False

    # Inject HTTP 429 on Market Data REST transport and run paginated sweep.
    fake_market_data_transport.inject_429(count=1, retry_after_s=1)
    # AlgoTraderPlusBudgeter catches/paces independently; verify 429 is cleanly surfaced or retried.
    req = StockBarsRequest(
        symbol_or_symbols=["MRNA", "SLGL"],
        timeframe=TimeFrame(1, TimeFrameUnit.Minute),
        start=datetime(2024, 12, 23, 14, 30, tzinfo=UTC),
        end=datetime(2026, 8, 20, 0, 0, tzinfo=UTC),
        feed=DataFeed.SIP,
    )
    with pytest.raises(APIError) as exc_429:
        fetch_bars(fake_market_data_transport.stock_client, req, budgeter=data_budgeter)
    assert exc_429.value.status_code == 429
    bars_after = fetch_bars(fake_market_data_transport.stock_client, req, budgeter=data_budgeter)
    assert "MRNA" in bars_after and "SLGL" in bars_after

    # Trading exit reserve MUST remain 100% available across all 100 reserved exit slots!
    for j in range(100):
        assert trade_budget.try_consume(1011.0 + j * 0.01, is_exit=True) is True

    # Trip -1.50% DailyDrawdownBreaker while keeping active Guard stops alive.
    breaker = rk.DailyDrawdownBreaker(Decimal("100000"))
    assert breaker.update(realized_pnl=Decimal("-1500")) is False
    assert breaker.tripped is True and breaker.allow_entry() is False

    # Even if unrealized PnL rebounds to -0.30%, breaker stays latched & blocks AutoLeverage.
    assert breaker.update(realized_pnl=Decimal("-1500"), unrealized_pnl=Decimal("1200")) is False
    mrna_conf = conv.evaluate_symbol_opportunity_confidence(
        conv.SymbolPlaybackQualityInput(
            symbol="MRNA",
            spread_bps=Decimal("5.0"),
            dollar_vol_usd=Decimal("3560000000"),
            mtf_alignment_score=Decimal("90.0"),
            n_ignition_events=1350,
            ignition_1r_hit_rate=Decimal("0.60"),
            ignition_stop_survival_rate=Decimal("0.55"),
            research_conviction_score=Decimal("88.0"),
            as_of_ns=_helpers.et_to_utc_ns("2026-10-15", "15:00:00"),
        )
    )
    # (a) Verify tripped DailyDrawdownBreaker blocks AutoLeverage EVEN with a fresh non-exhausted
    #     ProtectiveExitRateBudget (never masked behind rate_budget exhaustion).
    fresh_budget = rk.ProtectiveExitRateBudget(max_rpm=1000)
    assert fresh_budget.try_consume(1014.0, is_exit=False) is True
    mrna_signal = conv.ConvictionSignalInput(
        symbol="MRNA",
        as_of_ns=_helpers.et_to_utc_ns("2026-10-15", "15:00:00"),
        entry_price=Decimal("174.38"),
        research_conviction_score=Decimal("88.0"),
        session="RTH",
    )
    dec = conv.resolve_quality_confidence_auto_leverage(
        mrna_signal,
        mrna_conf,
        drawdown_breaker=breaker,
        rate_budget=fresh_budget,
        now_s=1015.0,
    )
    assert dec.tier == "DISARMED"
    assert dec.entry_allowed is False
    assert dec.sized_shares == 0
    assert dec.blocked_reason is not None
    assert "drawdown" in dec.blocked_reason.lower() or "fuse" in dec.blocked_reason.lower()

    # (b) Separately verify entry-exhausted ProtectiveExitRateBudget blocks new entries while
    #     preserving 100% of the 10% protective-exit reserve for active Guard stops.
    healthy_breaker = rk.DailyDrawdownBreaker(Decimal("100000"))
    exhausted_budget = rk.ProtectiveExitRateBudget(max_rpm=200)
    for k in range(180):
        assert exhausted_budget.try_consume(1016.0 + k * 0.001, is_exit=False) is True
    assert exhausted_budget.try_consume(1017.0, is_exit=False) is False

    dec_budget = conv.resolve_quality_confidence_auto_leverage(
        mrna_signal,
        mrna_conf,
        drawdown_breaker=healthy_breaker,
        rate_budget=exhausted_budget,
        now_s=1017.5,
    )
    assert dec_budget.tier == "DISARMED"
    assert dec_budget.entry_allowed is False
    assert dec_budget.sized_shares == 0
    assert dec_budget.blocked_reason == "PROTECTIVE_EXIT_RATE_RESERVE_ONLY"
    for j in range(20):
        assert exhausted_budget.try_consume(1018.0 + j * 0.01, is_exit=True) is True

    # Active Guard exit protection stays alive despite tripped drawdown breaker.
    rth_t = datetime(2026, 12, 7, 15, 0, tzinfo=UTC)
    sim = FaultInjectingAlpacaSim(start=rth_t, session="RTH")
    sim.set_asset("MRNA", marginable=True)
    sim.set_price("MRNA", "174.38")
    sim.submit_order(
        MarketOrderRequest(symbol="MRNA", qty=10, side=OrderSide.BUY, time_in_force=TimeInForce.DAY)
    )
    sim.get_all_positions()
    farm = pf.PaperFarmCoordinator(
        tmp_path / "breaker_guard",
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(start=rth_t),
            "ALPACA_PA3": FaultInjectingAlpacaSim(start=rth_t),
        },
    )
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
# 8. F5 <-> F6: Watchlist/Lossless Artifacts -> schema_v1, risk SHA-256, ADR/Manifest
# ---------------------------------------------------------------------------
def test_t3_08_f5_f6_watchlist_lossless_artifacts_comply_with_schema_risk_sha_and_adr_manifest(
    tmp_path: Path,
) -> None:
    """F5<->F6: TV presets/schema_v1, risk.py SHA-256, live_execution_enabled=False, ADR-0041+."""
    from scripts import sync_manifest

    # 1. Immutable risk.py SHA-256 & safety constants.
    risk_bytes = (_helpers.REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    assert hashlib.sha256(risk_bytes).hexdigest() == _helpers.RISK_KERNEL_SHA256

    # 2. TvAlertV1 & tv/schema_v1.json parity + safety pinning.
    schema_v1 = json.loads(
        (_helpers.REPO_ROOT / "src" / "tier0_sota" / "tv" / "schema_v1.json").read_text(
            encoding="utf-8"
        )
    )
    pyd_schema = TvAlertV1.model_json_schema()
    assert schema_v1["additionalProperties"] is False
    assert set(schema_v1["required"]) == set(pyd_schema["required"])
    assert schema_v1["properties"]["qty"]["const"] == 1
    assert schema_v1["properties"]["semi_auto_confirmed"]["const"] is False

    # 3. Real ticket generation keeps live_execution_enabled=False & qty=1.
    movers_path = tmp_path / "movers.json"
    out_dir = tmp_path / "tv_sota_pack"
    movers_path.write_text(
        json.dumps(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": "2026-10-15T15:00:02Z",
                "macro_regime": {"regime": 1},
                "entries": [
                    {
                        "symbol": "MRNA",
                        "exchange": "NASDAQ",
                        "last_price": 174.38,
                        "prior_close": 116.02,
                        "score": 95.0,
                        "extreme_mover_eligible": True,
                        "bar_close_utc": "2026-10-15T15:00:00Z",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    doc = tickets.refresh_tickets_from_paths(
        movers_path=movers_path,
        out_dir=out_dir,
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        now_utc=datetime(2026, 10, 15, 15, 0, 5, tzinfo=UTC),
    )
    assert doc["charter_guards"]["live_execution_enabled"] is False
    assert doc["charter_guards"]["qty"] == 1
    assert doc["charter_guards"]["semi_auto_confirmed"] is False

    # 4. M4 traceability: ADR-0041+ exists and ARCHITECTURE_MANIFEST.json has zero drift.
    adr_dir = _helpers.REPO_ROOT / "docs" / "adr"
    adr_0041_plus = sorted(p for p in adr_dir.glob("ADR-00*.md") if int(p.stem.split("-")[1]) >= 41)
    assert len(adr_0041_plus) >= 1, "Missing M4 living MADR 4.0 ADR-0041+ document"
    adr_text = adr_0041_plus[-1].read_text(encoding="utf-8")
    assert "schema-version: tier0.adr.v1" in adr_text

    rc_manifest = sync_manifest.main(["--check"])
    assert rc_manifest == 0, (
        "ARCHITECTURE_MANIFEST.json drifted; run scripts/sync_manifest.py --write"
    )
