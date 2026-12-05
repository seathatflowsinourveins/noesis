"""Tier 1 E2E Feature Coverage Tests (33 opaque-box tests across F1-F6)."""

from __future__ import annotations

import ast
import hashlib
import json
import tomllib
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pytest
from alpaca.data.enums import DataFeed
from alpaca.data.requests import CorporateActionsRequest, StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from evals import formal_risk_z3
from scripts import nautilus_mcp_server as mcp_srv
from scripts import sync_manifest
from tests.alpaca_sim import FaultInjectingAlpacaSim
from tests.e2e_extreme_mover import _helpers
from tests.fixed_horizon_l1_fixtures import fixed_horizon_l1_receipt

from tier0_sota import conviction as conv
from tier0_sota import discovery as disc
from tier0_sota import engine as eng
from tier0_sota import research as res
from tier0_sota import risk as rk
from tier0_sota import sim_modules as sm
from tier0_sota.live import execution as exe
from tier0_sota.live import paper_farm as pf
from tier0_sota.live import scanner as scn
from tier0_sota.tv import tickets as tv_tix

_NY_TZ = ZoneInfo("America/New_York")


def _make_mrna_signal_profile(as_of_ns: int) -> conv.EarlySecondBreakingPointSignal:
    fund = conv.compute_fundamental_quality_profile(
        filer_category="Large accelerated filer",
        entity_type="operating",
        public_float_usd=Decimal("9900000000"),
        shares_outstanding=Decimal("399235889"),
        market_cap_usd=Decimal("94420000000"),
        short_interest_ratio=Decimal("0.0773"),
        short_exempt_ratio=Decimal("0.0037"),
        sec_pit_filings_count=56,
        recent_filing_forms=["8-K"] * 40 + ["10-Q"] * 11 + ["10-K"] * 4 + ["S-3ASR"],
        sec_accepted_ns=as_of_ns - 86_400_000_000_000,
        known_from_date="2026-10-12",
        as_of_ns=as_of_ns,
        as_of_date=_helpers.DISCOVERY_WALL_ISO,
    )
    liq = conv.compute_liquidity_quality_profile(
        dollar_vol_20d_usd=Decimal("3562973525.82"),
        spread_bps=Decimal("5.0"),
        l1_depth_usd=Decimal("250000"),
        session="RTH",
    )
    return conv.EarlySecondBreakingPointSignal(
        symbol="MRNA",
        side="LONG",
        session="RTH",
        trigger_interval="1s",
        breaking_point_stage="EARLY_IGNITION",
        volume_impulse_ratio=Decimal("6.5"),
        mtf_alignment_count=5,
        intervals_available_count=5,
        n_ignition_events=1350,
        n_reconcile_events=24,
        hit_1r_rate=Decimal("0.3874"),
        hit_2r_rate=Decimal("0.2452"),
        stop_survival_rate=Decimal("0.1948"),
        rule612_boundary_crossed=False,
        fundamental_quality=fund,
        liquidity_quality=liq,
        natr_pct=Decimal("0.015"),
        tod_rvol=Decimal("3.2"),
        bar_vol_ratio=Decimal("4.2"),
        vol_zscore=Decimal("3.5"),
        move_from_open_pct=Decimal("2.8"),
        session_count=700,
        macro_regime=1,
        stress_vix_level=Decimal("16.0"),
        research_conviction_score=Decimal("80.0"),
        as_of_ns=as_of_ns,
        as_of_date=_helpers.DISCOVERY_WALL_ISO,
    )


def _make_slgl_signal_profile(as_of_ns: int) -> conv.EarlySecondBreakingPointSignal:
    fund = conv.compute_fundamental_quality_profile(
        filer_category="Non-accelerated filer",
        entity_type="other",
        public_float_usd=None,
        shares_outstanding=Decimal("2786158"),
        market_cap_usd=Decimal("191400000"),
        short_interest_ratio=Decimal("0.0523"),
        short_exempt_ratio=Decimal("0.0193"),
        sec_pit_filings_count=79,
        recent_filing_forms=["6-K", "20-F", "424B5", "F-3"],
        sec_accepted_ns=as_of_ns - 86_400_000_000_000,
        known_from_date="2026-10-12",
        as_of_ns=as_of_ns,
        as_of_date=_helpers.DISCOVERY_WALL_ISO,
    )
    liq = conv.compute_liquidity_quality_profile(
        dollar_vol_20d_usd=Decimal("2284412.42"),
        spread_bps=Decimal("25.0"),
        l1_depth_usd=Decimal("8000"),
        session="RTH",
    )
    return conv.EarlySecondBreakingPointSignal(
        symbol="SLGL",
        side="LONG",
        session="RTH",
        trigger_interval="1m",
        breaking_point_stage="POST_CRITICAL_CONTINUATION",
        volume_impulse_ratio=Decimal("4.0"),
        mtf_alignment_count=3,
        intervals_available_count=4,
        n_ignition_events=216,
        n_reconcile_events=10,
        hit_1r_rate=Decimal("0.3981"),
        hit_2r_rate=Decimal("0.2315"),
        stop_survival_rate=Decimal("0.0741"),
        rule612_boundary_crossed=True,
        fundamental_quality=fund,
        liquidity_quality=liq,
        natr_pct=Decimal("0.0135"),
        tod_rvol=Decimal("3.0"),
        bar_vol_ratio=Decimal("3.8"),
        vol_zscore=Decimal("3.0"),
        move_from_open_pct=Decimal("4.0"),
        session_count=699,
        macro_regime=1,
        stress_vix_level=Decimal("16.0"),
        research_conviction_score=Decimal("40.0"),
        as_of_ns=as_of_ns,
        as_of_date=_helpers.DISCOVERY_WALL_ISO,
    )


def _make_paper_lane(sim: FaultInjectingAlpacaSim, tmp_path: Path) -> pf.AlpacaPaperLane:
    lane_dir = tmp_path / "paper_lane"
    lane_dir.mkdir(parents=True, exist_ok=True)
    return pf.AlpacaPaperLane(
        account="ALPACA_PA1",
        manifest_dir=lane_dir,
        trading_client=sim,
        symbol_lock=pf.CrossLaneSymbolLock(),
    )


# ---------------------------------------------------------------------------
# Feature F1 — Algo Trader Plus 10k RPM & 9+ Yr Backfill (6 tests)
# ---------------------------------------------------------------------------


def test_t1_f1_01_algotrader_plus_budgeter_decoupled_from_exit_reserve() -> None:
    """10k rpm AlgoTraderPlusBudgeter stays strictly decoupled from ProtectiveExitRateBudget."""
    budgeter_cls = _helpers.require_contract(
        "tier0_sota.live.scanner", "AlgoTraderPlusBudgeter", owner="M1"
    )
    clock = [1_000.0]
    waits: list[float] = []
    data_budget = budgeter_cls(
        limit_rpm=10_000,
        safety_floor=0,
        mono_fn=lambda: clock[0],
        wall_fn=lambda: 1_760_500_000.0,
        wait_fn=waits.append,
    )
    exit_budget = rk.ProtectiveExitRateBudget(max_rpm=1_000)

    # Exhaust all 900 trading entry slots, leaving the 100-slot exit reserve untouched.
    for idx in range(900):
        assert exit_budget.try_consume(100.0 + idx * 0.001, is_exit=False) is True
    assert exit_budget.try_consume(101.0, is_exit=False) is False

    # Heavy 9,999 + 1 Market Data REST burst proceeds with zero wait & zero impact on exits.
    assert data_budget.acquire(cost=9_999) == 0.0
    assert data_budget.acquire(cost=1) == 0.0
    assert waits == []
    snap = data_budget.snapshot()
    assert snap["limit_rpm"] == 10_000
    assert snap["window_used"] == 10_000
    assert snap["decoupled_from_trading_budget"] is True

    # All 100 trading exit reserve slots remain immediately available.
    for idx in range(100):
        assert exit_budget.try_consume(101.5 + idx * 0.001, is_exit=True) is True


def test_t1_f1_02_x_ratelimit_header_pacing_and_client_hook(
    fake_market_data_transport: Any,
) -> None:
    """AlgoTraderPlusBudgeter adapts dynamically to X-RateLimit-* headers and paces cleanly."""
    budgeter_cls = _helpers.require_contract(
        "tier0_sota.live.scanner", "AlgoTraderPlusBudgeter", owner="M1"
    )
    wall_now = [1_760_500_000.0]
    mono_now = [500.0]
    waits: list[float] = []

    def _wait(sec: float) -> None:
        waits.append(sec)
        wall_now[0] += sec
        mono_now[0] += sec

    budgeter = budgeter_cls(
        limit_rpm=10_000,
        safety_floor=25,
        mono_fn=lambda: mono_now[0],
        wall_fn=lambda: wall_now[0],
        wait_fn=_wait,
    )

    client = fake_market_data_transport.stock_client
    client.set_rate_limit_state(limit=10_000, remaining=10, reset_epoch=int(wall_now[0]) + 2)
    budgeter.update_from_headers(client.last_headers, status_code=200, now_wall_s=wall_now[0])

    assert budgeter.limit_rpm == 10_000
    assert budgeter.remaining == 10
    assert budgeter.reset_epoch_s == float(int(wall_now[0]) + 2)

    waited = budgeter.acquire(cost=1)
    assert waited >= 1.9
    assert len(waits) == 1
    assert budgeter.snapshot()["throttle_waits"] == 1

    # Also verify attach_to_client hooks _session.hooks['response'] idempotently.
    hook_target = SimpleNamespace(_session=SimpleNamespace(hooks={"response": []}))
    budgeter.attach_to_client(hook_target)
    budgeter.attach_to_client(hook_target)
    assert len(hook_target._session.hooks["response"]) == 1
    hook_target._session.hooks["response"][0](
        SimpleNamespace(
            status_code=200,
            headers={
                "X-RateLimit-Limit": "10000",
                "X-RateLimit-Remaining": "9500",
                "X-RateLimit-Reset": str(int(wall_now[0]) + 60),
            },
        )
    )
    assert budgeter.remaining == 9_500


def test_t1_f1_03_multi_symbol_next_page_token_pagination(
    fake_market_data_transport: Any,
) -> None:
    """Pagination iterates next_page_token across <=10k-pt pages without truncating SLGL."""
    fetch_bars = _helpers.require_contract(
        "tier0_sota.live.scanner", "fetch_stock_bars_paginated", owner="M1"
    )
    budgeter_cls = _helpers.require_contract(
        "tier0_sota.live.scanner", "AlgoTraderPlusBudgeter", owner="M1"
    )

    client = fake_market_data_transport.stock_client
    base_ns = _helpers.et_to_utc_ns("2024-12-23", "09:30:00")

    def _raw_series(n: int, px0: float) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx in range(n):
            ts_dt = datetime.fromtimestamp((base_ns + idx * 1_000_000_000) / 1e9, tz=UTC)
            out.append(
                {
                    "t": ts_dt.isoformat().replace("+00:00", "Z"),
                    "o": px0,
                    "h": px0 + 0.05,
                    "l": max(0.01, px0 - 0.05),
                    "c": px0 + 0.02,
                    "v": 1_000,
                    "n": 10,
                    "vw": px0 + 0.01,
                }
            )
        return out

    client.seed_bars("AAPL", _raw_series(10_000, 250.0))
    client.seed_bars("MRNA", _raw_series(10_000, 120.0))
    client.seed_bars("SLGL", _raw_series(42, 0.85))
    client.request_log.clear()

    req = StockBarsRequest(
        symbol_or_symbols=["AAPL", "MRNA", "SLGL"],
        timeframe=TimeFrame(1, TimeFrameUnit.Minute),
        start=datetime(2024, 12, 23, 14, 30, tzinfo=UTC),
        end=datetime(2024, 12, 23, 21, 0, tzinfo=UTC),
        feed=DataFeed.SIP,
    )
    res_map = fetch_bars(client, req, budgeter=budgeter_cls(limit_rpm=10_000))

    assert sorted(res_map.keys()) == ["AAPL", "MRNA", "SLGL"]
    assert len(res_map["AAPL"]) == 10_000
    assert len(res_map["MRNA"]) == 10_000
    assert len(res_map["SLGL"]) == 42
    assert len(client.request_log) == 3
    for sym, bars in res_map.items():
        ts_vals = [b.timestamp for b in bars]
        assert len(ts_vals) == len(set(ts_vals)), sym


def test_t1_f1_04_pit_corporate_actions_slgl_reverse_split(
    fake_market_data_transport: Any,
) -> None:
    """PIT CorporateActionsClient applies SLGL 1:10 reverse split iff ex_date <= as_of."""
    fetch_ca = _helpers.require_contract(
        "tier0_sota.live.scanner", "fetch_corporate_actions_paginated", owner="M1"
    )
    budgeter_cls = _helpers.require_contract(
        "tier0_sota.live.scanner", "AlgoTraderPlusBudgeter", owner="M1"
    )
    corp_client = fake_market_data_transport.corporate_actions_client

    actions_map = fetch_ca(
        corp_client,
        CorporateActionsRequest(
            symbols=["SLGL"],
            start=date(2025, 5, 1),
            end=date(2025, 5, 10),
        ),
        budgeter=budgeter_cls(limit_rpm=10_000),
    )
    rev_splits = actions_map.get("reverse_splits", [])
    assert len(rev_splits) == 1
    rs = rev_splits[0]
    assert rs.symbol == "SLGL"
    assert float(rs.old_rate) == 10.0 and float(rs.new_rate) == 1.0
    assert str(rs.ex_date) == "2025-05-05"

    # In sim_modules.adjust_bars_df_pit, split_ratio = new / old = 0.1 for 1:10 reverse:
    # pre-split price / 0.1 = 10x price, volume * 0.1 = 0.1x volume.
    event = sm.CorporateActionEvent(
        symbol="SLGL",
        ex_date_iso=str(rs.ex_date),
        action_type="REVERSE_SPLIT",
        split_ratio=Decimal(str(rs.new_rate)) / Decimal(str(rs.old_rate)),
    )
    bars_df = pl.DataFrame(
        {
            "symbol": ["SLGL", "SLGL"],
            "t_ns": [
                _helpers.et_to_utc_ns("2025-05-02", "15:59:00"),
                _helpers.et_to_utc_ns("2025-05-05", "09:30:00"),
            ],
            "o": [0.48, 4.80],
            "h": [0.50, 4.90],
            "l": [0.46, 4.70],
            "c": [0.48, 4.80],
            "v": [100_000.0, 10_000.0],
        }
    )

    pit_before = sm.adjust_bars_df_pit(
        bars_df.head(1), [event], as_of_date_iso="2025-05-02", enforce_prewall=True
    )
    assert pit_before["c"][0] == pytest.approx(0.48)
    assert pit_before["v"][0] == pytest.approx(100_000.0)

    pit_after = sm.adjust_bars_df_pit(
        bars_df, [event], as_of_date_iso="2025-05-05", enforce_prewall=True
    )
    assert pit_after["c"][0] == pytest.approx(4.80)
    assert pit_after["v"][0] == pytest.approx(10_000.0)
    assert pit_after["c"][1] == pytest.approx(4.80)
    assert pit_after["v"][1] == pytest.approx(10_000.0)


def test_t1_f1_05_prewall_vs_postwall_partition_segregation() -> None:
    """Pre-wall <= 2026-10-15 passes enforce_prewall=True; post-wall routes only when segregated."""
    build_mtf = _helpers.require_contract(
        "tier0_sota.live.scanner", "build_mtf_sync_frame", owner="M1"
    )
    pre_ns = _helpers.et_to_utc_ns("2026-10-15", "15:55:00")
    post_ns = int(datetime(2026, 10, 16, 13, 30, tzinfo=UTC).timestamp()) * 1_000_000_000

    pre_bars = pl.DataFrame(
        {
            "symbol": ["MRNA"],
            "t_ns": [pre_ns],
            "o": [150.0],
            "h": [151.0],
            "l": [149.5],
            "c": [150.5],
            "v": [50_000.0],
            "n": [250],
            "vw": [150.25],
        }
    )
    post_bars = pl.DataFrame(
        {
            "symbol": ["MRNA"],
            "t_ns": [post_ns],
            "o": [152.0],
            "h": [153.0],
            "l": [151.5],
            "c": [152.5],
            "v": [60_000.0],
            "n": [300],
            "vw": [152.25],
        }
    )

    pre_frame = build_mtf(pre_bars, intervals=("1m", "5m"), enforce_prewall=True)
    assert pre_frame.height > 0
    assert int(pre_frame["t_close_ns"].max()) <= _helpers.DISCOVERY_WALL_UTC_NS  # type: ignore[arg-type]

    with pytest.raises(disc.PreWallViolationError):
        build_mtf(pl.concat([pre_bars, post_bars]), intervals=("1m",), enforce_prewall=True)

    post_segregated = build_mtf(post_bars, intervals=("1m",), enforce_prewall=False)
    assert post_segregated.height == 1
    assert int(post_segregated["t_close_ns"][0]) > _helpers.DISCOVERY_WALL_UTC_NS


def test_t1_f1_06_ci_parquet_schema_parity_with_prewall_lake(
    prewall_extreme_mover_lake: Path,
) -> None:
    """CI Parquet fixtures match bars-1min and df10 schemas with exact t_close_ns parity."""
    build_mtf = _helpers.require_contract(
        "tier0_sota.live.scanner", "build_mtf_sync_frame", owner="M1"
    )
    bars_file = (
        prewall_extreme_mover_lake
        / "alpaca-sip"
        / "raw"
        / "bars-1min"
        / "2024-12-23"
        / "chunk-000.parquet"
    )
    bars_df = pl.read_parquet(bars_file)
    assert bars_df.schema == {
        "symbol": pl.String(),
        "t_ns": pl.Int64(),
        "o": pl.Float64(),
        "h": pl.Float64(),
        "l": pl.Float64(),
        "c": pl.Float64(),
        "v": pl.Float64(),
        "n": pl.Int64(),
        "vw": pl.Float64(),
    }

    df10 = pl.read_parquet(
        prewall_extreme_mover_lake / "derived" / "df10_daily_20d_baselines.parquet"
    )
    assert len(df10.columns) == 38
    assert df10.schema["prior_sessions_count"] == pl.Int32()
    slgl_df10 = df10.filter((pl.col("symbol") == "SLGL") & (pl.col("trade_date") == "2024-12-23"))
    assert slgl_df10.height == 1
    assert slgl_df10["raw_open"][0] == pytest.approx(0.406)
    assert slgl_df10["raw_close"][0] == pytest.approx(1.65)

    synced = build_mtf(
        bars_df.filter(pl.col("symbol") == "SLGL"),
        intervals=("1m", "5m", "15m", "1h", "1D"),
        enforce_prewall=True,
        pit_split_adjusted=True,
    )
    assert synced.height > 0
    one_min = synced.filter(pl.col("interval") == "1m")
    assert (one_min["t_close_ns"] - one_min["timestamp_ns"]).unique().to_list() == [60_000_000_000]
    assert int(synced["t_close_ns"].max()) <= _helpers.DISCOVERY_WALL_UTC_NS  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Feature F2 — Market-Wide Unlimited WebSocket & MTF Sync (5 tests)
# ---------------------------------------------------------------------------


def test_t1_f2_01_explicit_sip_boats_feed_selection(
    fake_stock_data_stream_factory: Any,
) -> None:
    """Stream and session feed resolver explicitly select SIP/BOATS, never silent IEX."""
    resolve_feed = _helpers.require_contract(
        "tier0_sota.live.scanner", "resolve_session_market_feed", owner="M1"
    )
    rth_ns = _helpers.et_to_utc_ns("2026-10-15", "10:00:00")
    pre_cutover_ovn_ns = int(
        datetime(2026, 12, 1, 22, 0, tzinfo=_NY_TZ).astimezone(UTC).timestamp() * 1e9
    )

    assert resolve_feed("RTH", rth_ns) == DataFeed.SIP
    assert resolve_feed("PRE_MARKET", rth_ns) == DataFeed.SIP
    assert resolve_feed("AFTER_HOURS", rth_ns) == DataFeed.SIP
    assert resolve_feed("OVERNIGHT", pre_cutover_ovn_ns) == DataFeed.BOATS

    sip_stream = fake_stock_data_stream_factory(feed=DataFeed.SIP)
    boats_stream = fake_stock_data_stream_factory(feed=DataFeed.BOATS)
    assert sip_stream.feed == DataFeed.SIP
    assert boats_stream.feed == DataFeed.BOATS


def test_t1_f2_02_unlimited_us_equities_and_etfs_zero_30_cap(
    fake_stock_data_stream_factory: Any,
) -> None:
    """sync_market_data_streams + LiveMTFSyncBuffer handle >1,000 US stocks & ETFs (no 30-cap)."""
    sync_streams = _helpers.require_contract(
        "tier0_sota.live.execution", "sync_market_data_streams", owner="M1"
    )
    mtf_buf_cls = _helpers.require_contract(
        "tier0_sota.live.execution", "LiveMTFSyncBuffer", owner="M1"
    )

    prewall_now = datetime(2026, 8, 19, 14, 0, tzinfo=UTC)
    stream = fake_stock_data_stream_factory(feed=DataFeed.SIP, initial_now_utc=prewall_now)
    buf = mtf_buf_cls(max_bars_per_interval=240)
    core_equities_and_etfs = ["MRNA", "SLGL", "SPY", "TQQQ", "SOXL", "USD", "SOL", "MSTR"]
    universe = [*core_equities_and_etfs, *[f"EQ{i:04d}" for i in range(1_192)]]
    assert len(universe) == len(set(universe)) == 1_200

    watching: set[str] = set()
    added, removed = sync_streams(
        {DataFeed.SIP: stream},
        desired=set(universe),
        watching=watching,
        trade_callbacks={DataFeed.SIP: lambda tr: buf.on_trade(tr, feed=DataFeed.SIP)},
        chunk_size=250,
    )
    assert len(added) == 1_200
    assert removed == set()
    assert watching == set(universe)
    assert len(stream.subscribed_trades) == 1_200
    assert len(stream.trade_handlers) == 5  # 1,200 / 250 chunk_size -> 5 batches, zero 30-sym cap
    for sym in ("SLGL", "TQQQ", "USD", "SOL", "MSTR", "EQ1191"):
        assert sym in stream.subscribed_trades

    stream.emit_trade("EQ1191", 42.15, size=250, timestamp=prewall_now)
    stream.emit_trade("SOXL", 37.50, size=500, timestamp=prewall_now)
    stream.emit_trade("USD", 88.10, size=150, timestamp=prewall_now)
    stream.emit_trade("SOL", 21.40, size=300, timestamp=prewall_now)
    stream.emit_trade("MSTR", 310.25, size=100, timestamp=prewall_now)
    stream.emit_trade("SLGL", 0.85, size=1_200, timestamp=prewall_now)

    summary = buf.snapshot_summary()
    assert summary["symbols_count"] == 6
    mtf = buf.get_mtf_frame(
        symbols=["EQ1191", "SOXL", "USD", "SOL", "MSTR", "SLGL"],
        intervals=("1s", "1m"),
        enforce_prewall=True,
    )
    assert set(mtf["symbol"].unique().to_list()) == {"EQ1191", "SOXL", "USD", "SOL", "MSTR", "SLGL"}
    soxl_1s = mtf.filter((pl.col("symbol") == "SOXL") & (pl.col("interval") == "1s"))
    assert soxl_1s.height == 1
    assert soxl_1s["close"][0] == pytest.approx(37.50)
    assert soxl_1s["volume"][0] >= 500


def test_t1_f2_03_sip_23x5_cutover_2026_12_06_2100_et_handoff(
    fake_stock_data_stream_factory: Any,
) -> None:
    """2026-12-06 21:00 ET SIP 23x5 launch & 20:00-20:59 ET BOATS maintenance handoff."""
    resolve_feed = _helpers.require_contract(
        "tier0_sota.live.scanner", "resolve_session_market_feed", owner="M1"
    )
    stream = fake_stock_data_stream_factory(feed=DataFeed.BOATS)

    cases = [
        (datetime(2026, 12, 5, 20, 30, tzinfo=_NY_TZ), False, DataFeed.BOATS),
        (datetime(2026, 12, 6, 20, 0, tzinfo=_NY_TZ), True, DataFeed.BOATS),
        (datetime(2026, 12, 6, 20, 59, tzinfo=_NY_TZ), True, DataFeed.BOATS),
        (datetime(2026, 12, 6, 21, 0, tzinfo=_NY_TZ), False, DataFeed.SIP),
        (datetime(2026, 12, 7, 20, 30, tzinfo=_NY_TZ), True, DataFeed.BOATS),
        (datetime(2026, 12, 7, 21, 0, tzinfo=_NY_TZ), False, DataFeed.SIP),
    ]
    for dt_ny, expected_dark, expected_feed in cases:
        ts_ns = int(dt_ny.astimezone(UTC).timestamp()) * 1_000_000_000
        assert eng.is_sip_dark_boats_overnight_window_et(ts_ns) is expected_dark
        assert resolve_feed("OVERNIGHT", ts_ns) == expected_feed
        stream.set_clock(dt_ny.astimezone(UTC))
        assert stream.active_overnight_feed() == expected_feed


def test_t1_f2_04_left_closed_polars_trade_tick_resampling() -> None:
    """Polars resamples trade ticks into left-closed 1s/5s/15s bars (TimeFrameUnit lacks Second)."""
    assert "Second" not in {unit.name for unit in TimeFrameUnit}
    build_mtf = _helpers.require_contract(
        "tier0_sota.live.scanner", "build_mtf_sync_frame", owner="M1"
    )

    base_ns = _helpers.et_to_utc_ns("2024-12-23", "09:30:00")
    ticks_df = pl.DataFrame(
        {
            "symbol": ["SLGL"] * 5,
            "t_ns": [
                base_ns + 100_000_000,  # 09:30:00.100 -> [00, 01) & [00, 05)
                base_ns + 900_000_000,  # 09:30:00.900 -> [00, 01) & [00, 05)
                base_ns + 1_000_000_000,  # 09:30:01.000 -> [01, 02) (left-closed)
                base_ns + 4_500_000_000,  # 09:30:04.500 -> [04, 05) & [00, 05)
                base_ns + 5_000_000_000,  # 09:30:05.000 -> [05, 06) & [05, 10)
            ],
            "p": [0.41, 0.43, 0.48, 0.52, 0.60],
            "s": [100.0, 200.0, 300.0, 400.0, 500.0],
        }
    )

    mtf = build_mtf(
        ticks_df, intervals=("1s", "5s", "15s"), source_kind="trades", enforce_prewall=True
    )
    bars_1s = mtf.filter(pl.col("interval") == "1s").sort("timestamp_ns")
    bars_5s = mtf.filter(pl.col("interval") == "5s").sort("timestamp_ns")
    bars_15s = mtf.filter(pl.col("interval") == "15s").sort("timestamp_ns")

    assert bars_1s["timestamp_ns"].to_list() == [
        base_ns,
        base_ns + 1_000_000_000,
        base_ns + 4_000_000_000,
        base_ns + 5_000_000_000,
    ]
    assert bars_1s["t_close_ns"][0] == base_ns + 1_000_000_000
    assert bars_1s["volume"][0] == 300  # excludes 09:30:01.000 tick

    assert bars_5s["timestamp_ns"].to_list() == [base_ns, base_ns + 5_000_000_000]
    assert bars_5s["t_close_ns"][0] == base_ns + 5_000_000_000
    assert bars_5s["volume"][0] == 1_000  # excludes 09:30:05.000 tick
    assert bars_15s["t_close_ns"][0] == base_ns + 15_000_000_000


def test_t1_f2_05_ws_to_rest_gap_reconciliation_causal(
    fake_market_data_transport: Any,
    fake_stock_data_stream_factory: Any,
) -> None:
    """WS gap is reconciled via REST bars with strict t_close_ns <= as_of_ns causality."""
    fetch_bars = _helpers.require_contract(
        "tier0_sota.live.scanner", "fetch_stock_bars_paginated", owner="M1"
    )
    budgeter_cls = _helpers.require_contract(
        "tier0_sota.live.scanner", "AlgoTraderPlusBudgeter", owner="M1"
    )
    build_mtf = _helpers.require_contract(
        "tier0_sota.live.scanner", "build_mtf_sync_frame", owner="M1"
    )

    stream = fake_stock_data_stream_factory(feed=DataFeed.SIP)
    ws_bars: list[Any] = []
    stream.subscribe_bars(ws_bars.append, "MRNA")

    t_0930 = datetime(2026, 8, 19, 9, 30, tzinfo=_NY_TZ).astimezone(UTC)
    t_0931 = datetime(2026, 8, 19, 9, 31, tzinfo=_NY_TZ).astimezone(UTC)
    t_0932 = datetime(2026, 8, 19, 9, 32, tzinfo=_NY_TZ).astimezone(UTC)
    t_0934 = datetime(2026, 8, 19, 9, 34, tzinfo=_NY_TZ).astimezone(UTC)
    as_of_ns = _helpers.et_to_utc_ns("2026-08-19", "09:33:30")

    stream.emit_bar(
        "MRNA",
        open_px=116.0,
        high_px=117.0,
        low_px=115.8,
        close_px=116.8,
        volume=10_000,
        timestamp=t_0930,
    )
    stream.emit_bar(
        "MRNA",
        open_px=116.8,
        high_px=118.2,
        low_px=116.7,
        close_px=118.0,
        volume=15_000,
        timestamp=t_0931,
    )
    # 09:32 dropped on WS; REST has 09:30..09:34 (with 09:34 exceeding as_of_ns=09:33:30)
    client = fake_market_data_transport.stock_client
    client.seed_bars(
        "MRNA",
        [
            {
                "t": t_0930.isoformat().replace("+00:00", "Z"),
                "o": 116.0,
                "h": 117.0,
                "l": 115.8,
                "c": 116.8,
                "v": 10_000,
                "n": 50,
                "vw": 116.4,
            },
            {
                "t": t_0931.isoformat().replace("+00:00", "Z"),
                "o": 116.8,
                "h": 118.2,
                "l": 116.7,
                "c": 118.0,
                "v": 15_000,
                "n": 75,
                "vw": 117.5,
            },
            {
                "t": t_0932.isoformat().replace("+00:00", "Z"),
                "o": 118.0,
                "h": 121.0,
                "l": 117.9,
                "c": 120.5,
                "v": 40_000,
                "n": 200,
                "vw": 119.5,
            },
            {
                "t": t_0934.isoformat().replace("+00:00", "Z"),
                "o": 120.5,
                "h": 125.0,
                "l": 120.2,
                "c": 124.0,
                "v": 50_000,
                "n": 250,
                "vw": 122.5,
            },
        ],
    )
    rest_map = fetch_bars(
        client,
        StockBarsRequest(
            symbol_or_symbols="MRNA",
            timeframe=TimeFrame(1, TimeFrameUnit.Minute),
            start=t_0930,
            end=t_0934,
            feed=DataFeed.SIP,
        ),
        budgeter=budgeter_cls(limit_rpm=10_000),
    )
    merged_by_ts = {b.timestamp: b for b in ws_bars}
    for bar in rest_map["MRNA"]:
        merged_by_ts.setdefault(bar.timestamp, bar)

    mtf = build_mtf(
        list(merged_by_ts.values()), symbol="MRNA", intervals=("1m",), enforce_prewall=True
    )
    causal = mtf.filter(pl.col("t_close_ns") <= as_of_ns).sort("timestamp_ns")
    assert causal.height == 3  # 09:30, 09:31, 09:32 recovered; 09:34 excluded!
    assert causal["timestamp_ns"].is_unique().all()


# ---------------------------------------------------------------------------
# Feature F3 — MTF Early-Second Breaking-Point Detection & Causal Playback (6 tests)
# ---------------------------------------------------------------------------


def test_t1_f3_01_early_second_ignition_detection() -> None:
    """Early-second 1s/5s/15s/1m detector emits EARLY_IGNITION on sudden extreme volume spike."""
    detector = _helpers.require_contract(
        "tier0_sota.discovery", "detect_early_second_breaking_points", owner="M2"
    )
    ticks_df = _helpers.build_mrna_trade_ticks(day="2026-08-19", count=120, spike_at_idx=20)
    mtf_df = scn.build_mtf_sync_frame(
        ticks_df, symbol="MRNA", intervals=("1s", "5s", "15s", "1m"), source_kind="trades"
    )
    signals = detector(mtf_df, symbol="MRNA")
    assert len(signals) >= 1
    first = signals[0]
    assert first.symbol == "MRNA"
    assert first.trigger_interval in ("1s", "5s", "15s", "1m")
    assert first.breaking_point_stage == "EARLY_IGNITION"
    assert first.volume_impulse_ratio >= Decimal("3.0")


def test_t1_f3_02_critical_breakout_and_post_critical_continuation_triggers() -> None:
    """Detector classifies CRITICAL_BREAKOUT & POST_CRITICAL_CONTINUATION without 1D close wait."""
    detector = _helpers.require_contract(
        "tier0_sota.discovery", "detect_early_second_breaking_points", owner="M2"
    )
    ticks_df = _helpers.build_slgl_trade_ticks(day="2024-12-23", count=180, spike_at_idx=30)
    mtf_df = scn.build_mtf_sync_frame(
        ticks_df, symbol="SLGL", intervals=("1s", "5s", "15s", "1m"), source_kind="trades"
    )
    signals = detector(mtf_df, symbol="SLGL", prior_20d_high=0.90)
    stages = {sig.breaking_point_stage for sig in signals}
    assert "CRITICAL_BREAKOUT" in stages
    assert "POST_CRITICAL_CONTINUATION" in stages


def test_t1_f3_03_slgl_early_mover_not_falsely_disarmed_vs_dead_junk() -> None:
    """SLGL-template early mover is NOT falsely disarmed while dead wide-spread junk is rejected."""
    detector = _helpers.require_contract(
        "tier0_sota.discovery", "detect_early_second_breaking_points", owner="M2"
    )
    as_of_ns = _helpers.et_to_utc_ns("2026-10-15", "10:00:00")

    slgl_sig = _make_slgl_signal_profile(as_of_ns)
    slgl_conf = conv.evaluate_symbol_opportunity_confidence(
        conv.early_second_signal_to_playback_input(slgl_sig)
    )
    assert slgl_conf.disarmed is False
    assert slgl_conf.early_extreme_volume_confirmed is True

    junk_fund = conv.compute_fundamental_quality_profile(
        filer_category="Non-accelerated filer",
        entity_type="other",
        public_float_usd=None,
        shares_outstanding=Decimal("1000000"),
        sec_pit_filings_count=1,
        recent_filing_forms=["424B5"],
        as_of_ns=as_of_ns,
        as_of_date=_helpers.DISCOVERY_WALL_ISO,
    )
    junk_liq = conv.compute_liquidity_quality_profile(
        dollar_vol_20d_usd=Decimal("50000"),
        spread_bps=Decimal("250.0"),
        l1_depth_usd=Decimal("500"),
        session="RTH",
    )
    junk_sig = conv.EarlySecondBreakingPointSignal(
        symbol="JUNK",
        side="LONG",
        session="RTH",
        trigger_interval="1m",
        breaking_point_stage="POST_CRITICAL_CONTINUATION",
        volume_impulse_ratio=Decimal("1.1"),
        mtf_alignment_count=1,
        intervals_available_count=2,
        n_ignition_events=1,
        hit_1r_rate=Decimal("0.20"),
        hit_2r_rate=Decimal("0.05"),
        stop_survival_rate=Decimal("0.05"),
        fundamental_quality=junk_fund,
        liquidity_quality=junk_liq,
        tod_rvol=Decimal("1.1"),
        bar_vol_ratio=Decimal("1.1"),
        vol_zscore=Decimal("0.5"),
        move_from_open_pct=Decimal("0.3"),
        session_count=10,
        as_of_ns=as_of_ns,
        as_of_date=_helpers.DISCOVERY_WALL_ISO,
    )
    junk_conf = conv.evaluate_symbol_opportunity_confidence(
        conv.early_second_signal_to_playback_input(junk_sig)
    )
    assert junk_conf.early_extreme_volume_confirmed is False
    assert junk_conf.leverage_tier == "SCARCE_OR_LOW_CONFIDENCE"
    assert slgl_conf.symbol_quality_score > junk_conf.symbol_quality_score

    # Ensure detector itself honors SLGL ticks without false disarming.
    slgl_ticks = _helpers.build_slgl_trade_ticks(day="2024-12-23", count=120, spike_at_idx=20)
    slgl_mtf = scn.build_mtf_sync_frame(
        slgl_ticks, symbol="SLGL", intervals=("1s", "5s", "15s", "1m"), source_kind="trades"
    )
    assert len(detector(slgl_mtf, symbol="SLGL")) >= 1


def test_t1_f3_04_slgl_rule612_stop_quantization_across_dollar_boundary() -> None:
    """SLGL $0.406 -> $1.65 Rule-612 stop quantization uses $0.0001 vs $0.01 and <= 2.00% loss."""
    bars = _helpers.build_rule612_crossing_bars("SLGL", day="2024-12-23", count=30)
    assert float(str(bars["c"].min())) < 1.00 < float(str(bars["c"].max()))

    for px_str, expected_tick in (
        ("0.4060", Decimal("0.0001")),
        ("0.9999", Decimal("0.0001")),
        ("1.0000", Decimal("0.01")),
        ("1.65", Decimal("0.01")),
    ):
        entry = Decimal(px_str)
        assert rk.tick_size_for(entry) == expected_tick
        for side in ("LONG", "SHORT"):
            stop = rk.compute_capped_stop_price(entry, side)
            stop_tick = rk.tick_size_for(stop)
            assert (stop / stop_tick) == int(stop / stop_tick)
            assert abs(entry - stop) / entry <= rk.MAX_STOP_LOSS_PCT
            if side == "LONG":
                assert stop < entry
            else:
                assert stop > entry


def test_t1_f3_05_nautilus_v2_and_hftbacktest_causal_playback() -> None:
    """NautilusTrader v2 playback and hftbacktest RiskAdverseQueueModel produce causal fills."""
    bars = _helpers.build_rule612_crossing_bars("SLGL", day="2024-12-23", count=30).select(
        ["symbol", "t_ns", "o", "h", "l", "c", "v"]
    )
    sigs = {int(bars["t_ns"][5]): 1, int(bars["t_ns"][25]): 0}
    bt_res = eng.run_nautilus_signal_backtest(bars, sigs)
    assert bt_res.fills_total >= 1
    assert np.isfinite(bt_res.total_return_pct)

    quotes_df, trades_df = _helpers.build_l1_queue_slice("MRNA", day="2026-08-19")
    l1_res = res.evaluate_hftbacktest_queue_markout(
        quotes_df,
        trades_df,
        symbol="MRNA",
        side="BUY",
        queue_model="risk_adverse",
    )
    assert l1_res["passive_order_submitted"] is True
    assert l1_res["queue_model"] == "RiskAdverseQueueModel"
    assert np.isfinite(float(l1_res["markout_bps"]))


def test_t1_f3_06_six_gate_falsification_long_short_combined() -> None:
    """6-gate falsification validates LONG/SHORT/COMBINED (>=48 trades, CPCV, DSR/PBO/SPA/HAC)."""
    rets_by_leg = _helpers.build_synthetic_trade_returns(n_per_leg=60, mean_bps=45.0, std_bps=35.0)
    for leg in ("LONG", "SHORT", "COMBINED"):
        rep = res.falsify_trade_returns(rets_by_leg[leg], n_trials_total=10, pbo=0.10)
        assert rep["n_trades"] >= 48
        assert rep["cpcv_oos_paths"] == 21
        assert rep["dsr"] >= 0.95
        assert rep["pbo"] is not None and rep["pbo"] < 0.50
        assert rep["spa_p"] < 0.05
        assert rep["gate_checks"]["6_hac_t_stat_significant"] is True
        assert rep["promoted"] is True

    # Verify full 6-gate orchestrator (including 1x/2x cost & L1 markout) passes cleanly.
    bars = _helpers.build_rule612_crossing_bars("MRNA", day="2026-08-19", count=30).select(
        ["symbol", "t_ns", "o", "h", "l", "c", "v"]
    )
    bt_1x = SimpleNamespace(
        trade_returns=rets_by_leg["COMBINED"],
        total_return_pct=12.5,
        trades_count=len(rets_by_leg["COMBINED"]),
    )
    bt_2x = SimpleNamespace(
        trade_returns=rets_by_leg["COMBINED"] - 0.0004,
        total_return_pct=8.5,
        trades_count=len(rets_by_leg["COMBINED"]),
    )
    l1_pass = fixed_horizon_l1_receipt("BUY", fills=24, markout_bps=1.8)
    six = res.evaluate_six_gate_falsification(
        bars_df=bars,
        signals_by_ts=None,
        n_trials_total=10,
        pbo=0.10,
        precomputed_bt_1x=bt_1x,
        precomputed_bt_2x=bt_2x,
        precomputed_l1_markout=l1_pass,
    )
    assert six["promoted"] is True
    assert six["verdict"] == "PROMOTE"
    assert all(six["gates"].values())


# ---------------------------------------------------------------------------
# Feature F4 — Confidence & Symbol-Quality Auto-Leverage (6 tests)
# ---------------------------------------------------------------------------


def test_t1_f4_01_pit_sec_filings_and_short_interest_filtering(
    prewall_extreme_mover_lake: Path,
) -> None:
    """PIT builder filters sec_filings (accepted<=as_of) & short_interest (known_from<=as_of)."""
    as_of_ns = _helpers.et_to_utc_ns("2026-10-15", "15:00:00")
    pub = prewall_extreme_mover_lake / "public-tables"
    der = prewall_extreme_mover_lake / "derived"

    fund, _ = conv.build_pit_fundamental_and_liquidity_profiles_from_frames(
        symbol="MRNA",
        as_of_ns=as_of_ns,
        as_of_date=_helpers.DISCOVERY_WALL_ISO,
        sec_symbols_df=pl.read_parquet(pub / "sec_symbols.parquet"),
        sec_float_df=pl.read_parquet(pub / "sec_float.parquet"),
        sec_shares_df=pl.read_parquet(pub / "sec_shares.parquet"),
        sec_filings_df=pl.read_parquet(pub / "sec_filings.parquet"),
        short_interest_df=pl.read_parquet(pub / "short_interest.parquet"),
        daily_baselines_df=pl.read_parquet(der / "df10_daily_20d_baselines.parquet"),
    )
    assert fund.sec_pit_filings_count == 2  # excludes 2026-10-20 filing
    assert fund.known_from_date == "2026-10-12"  # excludes 2026-10-27 short_interest
    assert fund.sec_accepted_ns is not None and fund.sec_accepted_ns <= as_of_ns


def test_t1_f4_02_mrna_usd_sec_float_vs_slgl_fpi_missing_float(
    prewall_extreme_mover_lake: Path,
) -> None:
    """MRNA USD sec_float ($9.9B) vs SLGL FPI missing sec_float (None) score cleanly."""
    as_of_ns = _helpers.et_to_utc_ns("2026-10-15", "15:00:00")
    pub = prewall_extreme_mover_lake / "public-tables"
    der = prewall_extreme_mover_lake / "derived"

    sec_symbols_df = pl.read_parquet(pub / "sec_symbols.parquet")
    sec_float_df = pl.read_parquet(pub / "sec_float.parquet")
    sec_shares_df = pl.read_parquet(pub / "sec_shares.parquet")
    sec_filings_df = pl.read_parquet(pub / "sec_filings.parquet")
    short_interest_df = pl.read_parquet(pub / "short_interest.parquet")
    daily_baselines_df = pl.read_parquet(der / "df10_daily_20d_baselines.parquet")

    mrna_fund, _ = conv.build_pit_fundamental_and_liquidity_profiles_from_frames(
        symbol="MRNA",
        as_of_ns=as_of_ns,
        as_of_date=_helpers.DISCOVERY_WALL_ISO,
        sec_symbols_df=sec_symbols_df,
        sec_float_df=sec_float_df,
        sec_shares_df=sec_shares_df,
        sec_filings_df=sec_filings_df,
        short_interest_df=short_interest_df,
        daily_baselines_df=daily_baselines_df,
    )
    slgl_fund, _ = conv.build_pit_fundamental_and_liquidity_profiles_from_frames(
        symbol="SLGL",
        as_of_ns=as_of_ns,
        as_of_date=_helpers.DISCOVERY_WALL_ISO,
        sec_symbols_df=sec_symbols_df,
        sec_float_df=sec_float_df,
        sec_shares_df=sec_shares_df,
        sec_filings_df=sec_filings_df,
        short_interest_df=short_interest_df,
        daily_baselines_df=daily_baselines_df,
    )

    assert mrna_fund.public_float_usd == Decimal("9900000000")
    assert mrna_fund.shares_outstanding == Decimal("399235889")
    assert slgl_fund.public_float_usd is None
    assert slgl_fund.shares_outstanding == Decimal("2786158")
    assert mrna_fund.fundamental_quality_score > slgl_fund.fundamental_quality_score


def test_t1_f4_03_mrna_caliber_max_auto_leverage_vs_slgl_lower() -> None:
    """MRNA-caliber earns MAX_AUTO_LEVERAGE_EXTREME_VOLUME while SLGL gets lower leverage."""
    as_of_ns = _helpers.et_to_utc_ns("2026-10-15", "10:00:00")
    mrna_sig = _make_mrna_signal_profile(as_of_ns)
    slgl_sig = _make_slgl_signal_profile(as_of_ns)

    mrna_conf = conv.evaluate_symbol_opportunity_confidence(
        conv.early_second_signal_to_playback_input(mrna_sig)
    )
    slgl_conf = conv.evaluate_symbol_opportunity_confidence(
        conv.early_second_signal_to_playback_input(slgl_sig)
    )
    assert mrna_conf.leverage_tier == "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"
    assert slgl_conf.leverage_tier == "SCARCE_OR_LOW_CONFIDENCE"

    snap = conv.BrokerMarginSnapshot(
        equity_usd=Decimal("100000"),
        buying_power_usd=Decimal("400000"),
        effective_buying_power_usd=Decimal("400000"),
        regt_buying_power_usd=Decimal("200000"),
        non_marginable_buying_power_usd=Decimal("100000"),
        multiplier=Decimal("4"),
    )
    mrna_dec = conv.resolve_quality_confidence_auto_leverage(
        conv.ConvictionSignalInput(
            symbol="MRNA",
            as_of_ns=as_of_ns,
            entry_price=Decimal("174.38"),
            research_conviction_score=Decimal("85.0"),
            realized_vol_annual=Decimal("0.22"),
            target_vol_annual=Decimal("0.30"),
            session="RTH",
        ),
        mrna_conf,
        margin_snapshot=snap,
        prefer_etf_proxy=False,
    )
    slgl_dec = conv.resolve_quality_confidence_auto_leverage(
        conv.ConvictionSignalInput(
            symbol="SLGL",
            as_of_ns=as_of_ns,
            entry_price=Decimal("4.40"),
            research_conviction_score=Decimal("40.0"),
            realized_vol_annual=Decimal("0.45"),
            target_vol_annual=Decimal("0.30"),
            session="RTH",
        ),
        slgl_conf,
        margin_snapshot=snap,
        prefer_etf_proxy=False,
    )
    assert mrna_dec.tier == "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"
    assert Decimal("2.00") < mrna_dec.max_permitted_leverage <= Decimal("4.00")
    assert slgl_dec.tier == "SCARCE_OR_LOW_CONFIDENCE"
    assert slgl_dec.max_permitted_leverage <= Decimal("0.50")
    assert mrna_dec.max_permitted_leverage > slgl_dec.max_permitted_leverage


def test_t1_f4_04_initial_tranche_le_1x_via_unmodified_risk_kernel() -> None:
    """Initial tranche stays <= 1.00x and delegates exact sizing to unmodified risk.py."""
    as_of_ns = _helpers.et_to_utc_ns("2026-10-15", "10:00:00")
    mrna_conf = conv.evaluate_symbol_opportunity_confidence(
        conv.early_second_signal_to_playback_input(_make_mrna_signal_profile(as_of_ns))
    )
    equity = Decimal("100000")
    entry_px = Decimal("174.38")
    dec = conv.resolve_quality_confidence_auto_leverage(
        conv.ConvictionSignalInput(
            symbol="MRNA",
            as_of_ns=as_of_ns,
            entry_price=entry_px,
            research_conviction_score=Decimal("85.0"),
            realized_vol_annual=Decimal("0.22"),
            target_vol_annual=Decimal("0.30"),
            session="RTH",
            natr_pct=Decimal("0.015"),
        ),
        mrna_conf,
        prefer_etf_proxy=False,
    )
    assert Decimal("0") < dec.initial_tranche_leverage <= Decimal("1.00")
    assert dec.single_tranche_notional_pct <= Decimal("1.00")
    assert dec.rule_612_stop_distance_pct <= rk.MAX_STOP_LOSS_PCT
    expected_shares = rk.size_position_by_risk(
        equity=equity,
        entry_price=entry_px,
        stop_price=dec.rule_612_stop_price,
        risk_per_trade_pct=dec.risk_per_trade_pct,
        max_notional_pct=dec.single_tranche_notional_pct,
    )
    assert dec.sized_shares == expected_shares
    assert dec.unprotected_shares_count == 0


def test_t1_f4_05_rth_house_money_pyramid_up_to_4x_after_be_fee() -> None:
    """RTH house-money pyramid up to 4.00x unlocks only after BE+fee lock with tight spread."""
    snap = conv.BrokerMarginSnapshot(
        equity_usd=Decimal("100000"),
        buying_power_usd=Decimal("400000"),
        effective_buying_power_usd=Decimal("400000"),
        regt_buying_power_usd=Decimal("200000"),
        non_marginable_buying_power_usd=Decimal("100000"),
        multiplier=Decimal("4"),
    )
    pol = conv.AssetMarginPolicy(
        symbol="MRNA",
        side="LONG",
        marginable=True,
        is_leveraged_or_inverse=False,
        etf_leverage_factor=Decimal("1"),
        broker_mmr=Decimal("0.25"),
        finra_floor_mmr=Decimal("0.25"),
        effective_mmr=Decimal("0.25"),
        max_asset_notional_mult=Decimal("4.00"),
        cash_only=False,
    )

    unproven = conv.evaluate_house_money_pyramid_tranche(
        conv.HouseMoneyPyramidInput(
            symbol="MRNA",
            side="LONG",
            session="RTH",
            equity_usd=Decimal("100000"),
            start_equity_usd=Decimal("100000"),
            existing_qty=500,
            avg_entry_price=Decimal("116.02"),
            current_price=Decimal("116.50"),
            current_stop_price=Decimal("113.70"),  # NOT yet BE+fee locked
            current_lock_tier=0,
            spread_bps=Decimal("5.0"),
            macro_regime=1,
            research_conviction_score=Decimal("88.0"),
        ),
        margin_snapshot=snap,
        asset_policy=pol,
    )
    assert unproven.allowed is False

    locked = conv.evaluate_house_money_pyramid_tranche(
        conv.HouseMoneyPyramidInput(
            symbol="MRNA",
            side="LONG",
            session="RTH",
            equity_usd=Decimal("100000"),
            start_equity_usd=Decimal("100000"),
            existing_qty=700,
            avg_entry_price=Decimal("116.02"),
            current_price=Decimal("130.00"),
            current_stop_price=Decimal("122.00"),  # BE+fee locked well above entry
            current_lock_tier=2,
            spread_bps=Decimal("5.0"),
            macro_regime=1,
            research_conviction_score=Decimal("90.0"),
        ),
        margin_snapshot=snap,
        asset_policy=pol,
    )
    assert locked.allowed is True
    assert locked.cumulative_notional_mult <= Decimal("4.00")
    assert locked.add_qty > 0


def test_t1_f4_06_eod_1550_et_regt_trim_and_finra_4210_etf_floors(
    fault_injecting_paper_sim: FaultInjectingAlpacaSim,
) -> None:
    """15:50 ET trims RTH pyramid <= 2.00x Reg-T and enforces FINRA 4210 0.75/0.90 ETF floors."""
    snap = conv.extract_broker_margin_snapshot(fault_injecting_paper_sim.get_account())
    assert snap is not None
    mrna_pol = conv.extract_asset_margin_policy(
        fault_injecting_paper_sim.get_asset("MRNA"), side="LONG"
    )
    trim = conv.plan_eod_regt_trim(
        symbol="MRNA",
        side="LONG",
        current_qty=2_200,
        mark_price=Decimal("174.00"),  # ~3.83x on $100k equity
        snapshot=snap,
        asset_policy=mrna_pol,
        minute_of_day_et=950,  # 15:50 ET
    )
    assert trim.trim_required is True
    assert trim.trim_qty > 0
    assert trim.remaining_notional_usd <= Decimal("100000") * Decimal("2.00")

    tqqq_asset = fault_injecting_paper_sim.get_asset("TQQQ")
    tqqq_long = conv.extract_asset_margin_policy(tqqq_asset, side="LONG")
    tqqq_short = conv.extract_asset_margin_policy(tqqq_asset, side="SHORT")
    assert tqqq_long.is_leveraged_or_inverse is True
    assert tqqq_long.finra_floor_mmr >= Decimal("0.75")
    assert tqqq_short.finra_floor_mmr >= Decimal("0.90")


# ---------------------------------------------------------------------------
# Feature F5 — Lossless Trailing & TradingView Watchlist Ranking (5 tests)
# ---------------------------------------------------------------------------


def test_t1_f5_01_guard_4_tier_lossless_progressive_monotonic_be_lock(
    fault_injecting_paper_sim: FaultInjectingAlpacaSim,
    tmp_path: Path,
) -> None:
    """Guard 4-tier progressive trailing ratchets monotonically and locks BE+fee."""
    fault_injecting_paper_sim.set_session("RTH")
    parent = fault_injecting_paper_sim.open_position("MRNA", 10, "116.02")
    lane = _make_paper_lane(fault_injecting_paper_sim, tmp_path)
    init_stop = rk.compute_capped_stop_price(Decimal("116.02"), "LONG")
    guard = exe.Guard(
        lane=lane,
        client_id="cid-mrna-1",
        symbol="MRNA",
        side="LONG",
        initial=Decimal("116.02"),
        stop=init_stop,
        natr=Decimal("0.015"),
        entered_session="RTH",
        triggered=False,
        parent=parent,
    )

    stops = [guard.stop]
    for px_str in ("117.50", "122.00", "135.00", "176.66", "174.00"):
        guard.on_price(Decimal(px_str), "RTH")
        stops.append(guard.stop)

    assert all(stops[i + 1] >= stops[i] for i in range(len(stops) - 1))
    assert guard.stop > Decimal("116.02")  # BE+fee locked above entry
    assert guard.lock_tier >= 1


def test_t1_f5_02_four_session_stop_profiles_rth_vs_extended_overnight(
    fault_injecting_paper_sim: FaultInjectingAlpacaSim,
) -> None:
    """RTH allows STOP_MARKET while extended/overnight sessions mandate collared STOP_LIMIT."""
    rth_prof = eng.get_session_protection_profile("RTH")
    assert rth_prof.order_mode == "STOP_MARKET"
    assert rth_prof.outside_rth is False

    for ext_sess in ("PRE_MARKET", "AFTER_HOURS", "OVERNIGHT"):
        prof = eng.get_session_protection_profile(ext_sess)
        assert prof.order_mode == "STOP_LIMIT"
        assert prof.outside_rth is True
        assert Decimal("0") < prof.limit_collar_bps <= Decimal("100")

    # Verify fault_injecting_paper_sim reports overnight_tradable for MRNA.
    assert "overnight_tradable" in (fault_injecting_paper_sim.get_asset("MRNA").attributes or ())


def test_t1_f5_03_flatten_first_climax_reverse_and_60s_reentry_cooldown(
    fault_injecting_paper_sim: FaultInjectingAlpacaSim,
    tmp_path: Path,
) -> None:
    """Guard executes flatten_first_climax_reverse and enforces 60s rapid re-entry cooldown."""
    fault_injecting_paper_sim.set_session("RTH")
    parent = fault_injecting_paper_sim.open_position("MRNA", 10, "116.02")
    lane = _make_paper_lane(fault_injecting_paper_sim, tmp_path)
    init_stop = rk.compute_capped_stop_price(Decimal("116.02"), "LONG")
    guard = exe.Guard(
        lane=lane,
        client_id="cid-mrna-rev",
        symbol="MRNA",
        side="LONG",
        initial=Decimal("116.02"),
        stop=init_stop,
        natr=Decimal("0.015"),
        entered_session="RTH",
        triggered=False,
        parent=parent,
    )
    t_now = datetime(2026, 8, 19, 14, 0, 0, tzinfo=UTC)
    cand = guard.flatten_first_climax_reverse(Decimal("176.50"), "RTH", now_utc=t_now)

    assert guard.reverse_flatten is True
    assert guard.peak_reverse_armed is True
    assert cand["reverse_side"] == "SHORT"
    assert guard.reentry_eligible_after_utc is not None

    cooldown = exe.RapidReentryCooldown(
        symbol="MRNA",
        closed_side="LONG",
        reentry_eligible_after_utc=(t_now + timedelta(seconds=60)).isoformat(),
        closed_at_utc=t_now.isoformat(),
        source_client_id="cid-mrna-rev",
        account="ALPACA_PA1",
        exit_in_profit=False,
        closed_qty=10,
    )
    ready_early, _ = exe.is_rapid_reentry_ready_for_lane(
        lane,
        cooldown,
        side="LONG",
        now_utc=datetime(2026, 8, 19, 14, 0, 30, tzinfo=UTC),
    )
    assert ready_early is False
    ready_after, _ = exe.is_rapid_reentry_ready_for_lane(
        lane,
        cooldown,
        side="LONG",
        now_utc=datetime(2026, 8, 19, 14, 1, 5, tzinfo=UTC),
    )
    assert ready_after is True


def test_t1_f5_04_tv_movers_first_watchlist_and_sync_payload_safety() -> None:
    """TV watchlist text & sync payload surface M4 early-mover ranking with zero_cdp & qty=1."""
    now_utc = datetime(2026, 10, 15, 14, 30, tzinfo=UTC)
    movers = {
        "schema_version": "tier0.whole-market-movers.v1",
        "generated_at_utc": now_utc.isoformat(),
        "regime_int": 1,
        "entries": [
            {
                "symbol": "MRNA",
                "exchange": "NASDAQ",
                "last_price": 174.38,
                "daily_change_pct": 12.5,
                "rvol": 37.12,
                "natr_pct": 0.015,
                "score": 0.92,
                "early_second_stage": "EARLY_IGNITION",
                "mtf_sync_score": 96.0,
                "symbol_quality_score": 88.5,
                "confidence_score": 0.91,
                "auto_leverage_tier": "MAX_AUTO_LEVERAGE_EXTREME_VOLUME",
                "max_permitted_leverage": "4.0000",
                "lossless_trailing_profile": "4_TIER_LOSSLESS_PROGRESSIVE",
                "setup_archetype": "EARLY_EP_MOMENTUM_BURST",
            },
            {
                "symbol": "SLGL",
                "exchange": "NASDAQ",
                "last_price": 4.40,
                "daily_change_pct": 8.0,
                "rvol": 14.0,
                "natr_pct": 0.025,
                "score": 0.55,
                "early_second_stage": "POST_CRITICAL_CONTINUATION",
                "mtf_sync_score": 68.0,
                "symbol_quality_score": 43.4,
                "confidence_score": 0.38,
                "auto_leverage_tier": "SCARCE_OR_LOW_CONFIDENCE",
                "max_permitted_leverage": "0.5000",
                "lossless_trailing_profile": "4_TIER_LOSSLESS_PROGRESSIVE",
                "setup_archetype": "EARLY_EP_MOMENTUM_BURST",
            },
        ],
    }
    doc = tv_tix.build_half_auto_tickets(movers, now_utc=now_utc, venue="ALPACA")
    watchlist_txt = tv_tix.render_tv_movers_first_watchlist(
        doc.get("tickets", []),
        ranked_entries=movers["entries"],
    )
    assert "MRNA" in watchlist_txt
    assert "SLGL" in watchlist_txt
    assert watchlist_txt.index("MRNA") < watchlist_txt.index("SLGL")

    payload = tv_tix.build_tv_watchlist_sync_payload(doc, movers=movers)
    assert payload["schema_version"] == "tier0.tv-watchlist-sync-payload.v1"
    assert payload["zero_cdp"] is True
    assert payload["qty"] == 1
    assert payload["semi_auto_confirmed"] is False
    assert payload["live_execution_enabled"] is False
    # M4 contract: early-mover metadata surfaced in watchlist sync payload entries/records.
    serialized = json.dumps(payload)
    assert "early_second_stage" in serialized
    assert "auto_leverage_tier" in serialized
    assert "lossless_trailing_profile" in serialized


def test_t1_f5_05_nautilus_mcp_server_advisory_and_watchlist_surfacing(
    prewall_extreme_mover_lake: Path,
    tmp_path: Path,
) -> None:
    """nautilus_mcp_server surfaces watchlist manifest, advisory rank, and qty=1 staged preset."""
    wl_path = tmp_path / "live_watchlist_manifest.json"
    wl_path.write_text(
        json.dumps(
            {
                "schema_version": "tier0.watchlist-manifest.v1",
                "entries": [
                    {"symbol": "MRNA", "auto_leverage_tier": "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"},
                    {"symbol": "SLGL", "auto_leverage_tier": "SCARCE_OR_LOW_CONFIDENCE"},
                ],
            }
        ),
        encoding="utf-8",
    )
    wl_res = mcp_srv.get_live_watchlist_manifest(str(wl_path))
    assert wl_res["ok"] is True

    adv = mcp_srv.rank_symbols_advisory(
        day="2026-10-15",
        min_dollar_volume=100_000.0,
        root=str(prewall_extreme_mover_lake),
    )
    assert adv["ok"] is True
    ranked_syms = [e["symbol"] for e in adv["entries"]]
    assert "MRNA" in ranked_syms

    staged = mcp_srv.stage_semi_auto_order_preset(
        symbol="MRNA",
        side="BUY",
        session="RTH",
        staged_path=str(tmp_path / "staged.json"),
    )
    assert staged["ok"] is True
    assert staged["qty"] == 1
    assert staged["semi_auto_confirmed"] is False


# ---------------------------------------------------------------------------
# Feature F6 — Living MADR 4.0 ADR, Research Docs & Tier-0 Gates (5 tests)
# ---------------------------------------------------------------------------


def test_t1_f6_01_risk_kernel_sha256_and_zero_float_cast_ast() -> None:
    """risk.py SHA-256 matches immutable digest and AST contains zero float() calls."""
    risk_path = _helpers.REPO_ROOT / "src" / "tier0_sota" / "risk.py"
    digest = hashlib.sha256(risk_path.read_bytes()).hexdigest()
    assert digest == _helpers.RISK_KERNEL_SHA256

    tree = ast.parse(risk_path.read_text(encoding="utf-8"))
    float_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "float"
    ]
    assert float_calls == []


def test_t1_f6_02_live_safety_defaults_and_zero_live_ibkr_ports() -> None:
    """Default execution/manifest/MCP states stay paper-only with zero live IBKR ports."""
    manifest = json.loads(
        (_helpers.REPO_ROOT / "ARCHITECTURE_MANIFEST.json").read_text(encoding="utf-8")
    )
    safety = manifest["safety_invariants"]
    assert safety["live_execution_enabled"] is False
    assert safety["paper_only"] is True
    assert safety["forbidden_live_ports"] == [4001, 7496, 8798, 8796]

    status = mcp_srv.get_engine_backbone_status("ALPACA_PAPER_200")
    assert status["live_execution_enabled"] is False
    assert status["paper_live_deployed"] is False
    assert status["broker_ports_open"] == 0

    with pytest.raises(PermissionError):
        mcp_srv.get_engine_backbone_status("IBKR_LIVE_3000")


def test_t1_f6_03_madr4_adr0042_frontmatter_and_7col_evidence_table() -> None:
    """M4 living MADR 4.0 ADR-0042 exists with valid frontmatter and 7-col evidence table."""
    adrs = sync_manifest.validate_adr_frontmatter_and_sections(_helpers.REPO_ROOT)
    assert "ADR-0042" in adrs, "Missing M4 MADR 4.0 ADR-0042 for extreme-mover early-entry"
    fm, _body = adrs["ADR-0042"]
    assert fm.status == "accepted"

    canonical_header = (
        "| Upstream | Pinned version | Pinned where | Native entry point "
        "| Code anchor | Fitness check | Verified |"
    )
    adr_text = (_helpers.REPO_ROOT / "docs" / "adr" / "ADR-0042.md").read_text(encoding="utf-8")
    assert canonical_header in adr_text


def test_t1_f6_04_manifest_catalog_zensical_upstream_map_parity() -> None:
    """CATALOG.md, zensical.toml, upstream-map.toml, and ARCHITECTURE_MANIFEST stay in parity."""
    adrs = sync_manifest.validate_adr_frontmatter_and_sections(_helpers.REPO_ROOT)
    sync_rep = sync_manifest.validate_adr_catalog_and_zensical_sync(_helpers.REPO_ROOT, adrs)
    assert sync_rep["catalog_and_zensical_in_sync"] is True
    assert sync_rep["catalog_count"] == len(adrs)
    assert sync_rep["zensical_nav_count"] == len(adrs)

    upstream = tomllib.loads((_helpers.REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    manifest = json.loads(
        (_helpers.REPO_ROOT / "ARCHITECTURE_MANIFEST.json").read_text(encoding="utf-8")
    )
    assert list(manifest["layers"].keys()) == [f"L{i}" for i in range(11)]
    for key in manifest["layers"]:
        assert manifest["layers"][key]["winners"] == upstream["layers"][key]["winners"]
    assert manifest.get("adr_graph") == sync_manifest.parse_and_validate_adrs(_helpers.REPO_ROOT)


def test_t1_f6_05_z3_formal_risk_proof_and_mcp_server_smoke(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Z3 formal risk invariants prove UNSAT and FastMCP server --smoke exits 0 cleanly."""
    z3_res = formal_risk_z3.prove_all_risk_invariants()
    assert z3_res["all_unsat"] is True
    assert z3_res["proofs_count"] >= 5

    rc = mcp_srv.main(["--smoke"])
    assert rc == 0
    smoke = json.loads(capsys.readouterr().out)
    assert smoke["ok"] is True
    assert smoke["tools_count"] >= 10
