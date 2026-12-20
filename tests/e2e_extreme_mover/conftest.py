"""Shared E2E fixtures, market-data transport fakes, and stream harness for extreme-mover tests."""

from __future__ import annotations

import asyncio
import calendar
import inspect
import json
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from uuid import uuid4
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from alpaca.common.exceptions import APIError
from alpaca.data.enums import DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.historical.corporate_actions import CorporateActionsClient
from alpaca.data.models import Bar, Quote, Trade
from tests.alpaca_sim import FaultInjectingAlpacaSim
from tests.e2e_extreme_mover._helpers import (
    DISCOVERY_WALL_ISO,
    DISCOVERY_WALL_UTC_NS,
    REAL_PREWALL_LAKE_DIR,
    build_mrna_trade_ticks,
    build_rule612_crossing_bars,
    build_slgl_trade_ticks,
    et_to_utc_ns,
)

if TYPE_CHECKING:
    from tests.conftest import LiveBrokerAccessGuard

_NY_TZ = ZoneInfo("America/New_York")
_SIP_23X5_LAUNCH_NY = datetime(2026, 12, 6, 21, 0, tzinfo=_NY_TZ)
_ALLOWED_EXPLICIT_FEEDS = frozenset({DataFeed.SIP, DataFeed.BOATS, DataFeed.OVERNIGHT})
_SIM_CREDENTIAL = "SIM_PAPER_DATA"

_DF10_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String(),
    "trade_date": pl.String(),
    "raw_open": pl.Float64(),
    "raw_high": pl.Float64(),
    "raw_low": pl.Float64(),
    "raw_close": pl.Float64(),
    "raw_volume": pl.Float64(),
    "raw_dvol": pl.Float64(),
    "split_open": pl.Float64(),
    "split_high": pl.Float64(),
    "split_low": pl.Float64(),
    "split_close": pl.Float64(),
    "bar_range_pct": pl.Float64(),
    "prior_sessions_count": pl.Int32(),
    "mean_20d_vol": pl.Float64(),
    "std_20d_vol": pl.Float64(),
    "mean_20d_dvol": pl.Float64(),
    "mean_5d_vol_prior": pl.Float64(),
    "mean_20d_range_pct": pl.Float64(),
    "mean_5d_range_pct_prior": pl.Float64(),
    "high_20d_prior": pl.Float64(),
    "low_20d_prior": pl.Float64(),
    "prev_split_close": pl.Float64(),
    "prev_raw_close": pl.Float64(),
    "rvol_20d": pl.Float64(),
    "vol_z_20d": pl.Float64(),
    "vdu_5d_20d_ratio": pl.Float64(),
    "coil_5d_20d_range_ratio": pl.Float64(),
    "prev_close_to_20d_high": pl.Float64(),
    "ret_1d": pl.Float64(),
    "prior_ret_5d": pl.Float64(),
    "prior_ret_20d": pl.Float64(),
    "next1_split_open": pl.Float64(),
    "next1_split_close": pl.Float64(),
    "next3_split_close": pl.Float64(),
    "next5_split_close": pl.Float64(),
    "next1_split_low": pl.Float64(),
    "next1_split_high": pl.Float64(),
}


def _ns_to_iso(ts_ns: int) -> str:
    sec, rem_ns = divmod(ts_ns, 1_000_000_000)
    dt = datetime.fromtimestamp(sec, tz=UTC)
    us = rem_ns // 1_000
    if us:
        return dt.replace(microsecond=us).isoformat().replace("+00:00", "Z")
    return dt.isoformat().replace("+00:00", "Z")


def _make_api_error(
    status_code: int,
    message: str,
    *,
    headers: Mapping[str, str] | None = None,
    code: int | None = None,
) -> APIError:
    resolved_code = code if code is not None else status_code * 100_000 + 10_000
    text = json.dumps({"code": resolved_code, "message": message})
    http_error = SimpleNamespace(
        response=SimpleNamespace(
            status_code=status_code,
            text=text,
            headers=dict(headers or {}),
        ),
        request=SimpleNamespace(method="GET", url="sim://alpaca-market-data"),
    )
    return APIError(text, http_error)


def _df10_row(
    *,
    symbol: str,
    trade_date: str,
    raw_open: float,
    raw_high: float,
    raw_low: float,
    raw_close: float,
    raw_volume: float,
    split_mult: float,
    mean_20d_vol: float,
    std_20d_vol: float,
    mean_20d_dvol: float,
    high_20d_prior: float,
    low_20d_prior: float,
    prev_raw_close: float,
    next1_split_close: float,
    next3_split_close: float,
    next5_split_close: float,
) -> dict[str, Any]:
    s_open = raw_open * split_mult
    s_high = raw_high * split_mult
    s_low = raw_low * split_mult
    s_close = raw_close * split_mult
    prev_s_close = prev_raw_close * split_mult
    rvol_20d = raw_volume / max(1.0, mean_20d_vol)
    vol_z_20d = (raw_volume - mean_20d_vol) / max(1.0, std_20d_vol)
    ret_1d = (raw_close / max(1e-6, prev_raw_close)) - 1.0
    return {
        "symbol": symbol,
        "trade_date": trade_date,
        "raw_open": float(raw_open),
        "raw_high": float(raw_high),
        "raw_low": float(raw_low),
        "raw_close": float(raw_close),
        "raw_volume": float(raw_volume),
        "raw_dvol": float(raw_volume * raw_close),
        "split_open": float(s_open),
        "split_high": float(s_high),
        "split_low": float(s_low),
        "split_close": float(s_close),
        "bar_range_pct": float((raw_high - raw_low) / max(1e-6, raw_close)),
        "prior_sessions_count": 20,
        "mean_20d_vol": float(mean_20d_vol),
        "std_20d_vol": float(std_20d_vol),
        "mean_20d_dvol": float(mean_20d_dvol),
        "mean_5d_vol_prior": float(mean_20d_vol * 0.75),
        "mean_20d_range_pct": 0.08,
        "mean_5d_range_pct_prior": 0.07,
        "high_20d_prior": float(high_20d_prior),
        "low_20d_prior": float(low_20d_prior),
        "prev_split_close": float(prev_s_close),
        "prev_raw_close": float(prev_raw_close),
        "rvol_20d": float(rvol_20d),
        "vol_z_20d": float(vol_z_20d),
        "vdu_5d_20d_ratio": 0.75,
        "coil_5d_20d_range_ratio": 0.875,
        "prev_close_to_20d_high": float(prev_s_close / max(1e-6, high_20d_prior)),
        "ret_1d": float(ret_1d),
        "prior_ret_5d": 0.02,
        "prior_ret_20d": 0.05,
        "next1_split_open": float(s_close * 1.01),
        "next1_split_close": float(next1_split_close),
        "next3_split_close": float(next3_split_close),
        "next5_split_close": float(next5_split_close),
        "next1_split_low": float(min(s_close, next1_split_close) * 0.96),
        "next1_split_high": float(max(s_close, next1_split_close) * 1.04),
    }


def _session_minute_bars(
    symbol: str,
    day: str,
    *,
    open_px: float,
    close_px: float,
    total_vol: float,
    n_bars: int = 30,
) -> pl.DataFrame:
    base_ns = et_to_utc_ns(day, "09:30:00")
    step_ns = 60_000_000_000
    rows: list[dict[str, Any]] = []
    prev_c = open_px
    per_bar_vol = total_vol / float(n_bars)
    for i in range(n_bars):
        t0 = base_ns + i * step_ns
        if t0 + step_ns > DISCOVERY_WALL_UTC_NS:
            raise ValueError(f"Minute bar exceeds pre-wall cutoff for {symbol} on {day}")
        frac = (i + 1) / float(n_bars)
        c_val = open_px + (close_px - open_px) * frac
        o_val = prev_c
        h_val = max(o_val, c_val) * 1.01
        l_val = max(0.0001, min(o_val, c_val) * 0.99)
        vw_val = 0.5 * (o_val + c_val)
        vol = per_bar_vol * (2.5 if i == 5 else 1.0)
        rows.append(
            {
                "symbol": symbol,
                "t_ns": t0,
                "o": float(o_val),
                "h": float(h_val),
                "l": float(l_val),
                "c": float(c_val),
                "v": float(vol),
                "n": max(1, int(vol // 200)),
                "vw": float(vw_val),
            }
        )
        prev_c = c_val
    return pl.DataFrame(
        rows,
        schema={
            "symbol": pl.String(),
            "t_ns": pl.Int64(),
            "o": pl.Float64(),
            "h": pl.Float64(),
            "l": pl.Float64(),
            "c": pl.Float64(),
            "v": pl.Float64(),
            "n": pl.Int64(),
            "vw": pl.Float64(),
        },
    )


@pytest.fixture(autouse=True)
def _enforce_no_live_broker_access(
    no_live_broker_access: LiveBrokerAccessGuard,
) -> LiveBrokerAccessGuard:
    """Enforce opt-in ``no_live_broker_access`` across all tests in ``tests/e2e_extreme_mover/``."""
    return no_live_broker_access


@pytest.fixture
def optional_real_prewall_lake() -> Path | None:
    """Return real Disk-Z pre-wall lake only when explicitly enabled AND present on disk."""
    if os.environ.get("TIER0_E2E_LIVE", "").strip() == "1" and REAL_PREWALL_LAKE_DIR.is_dir():
        return REAL_PREWALL_LAKE_DIR
    return None


@pytest.fixture
def prewall_extreme_mover_lake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Build an isolated deterministic pre-wall Parquet lake mirroring Disk-Z schemas."""
    lake = tmp_path / "prewall-lake"
    bars_root = lake / "alpaca-sip" / "raw" / "bars-1min"
    public_dir = lake / "public-tables"
    derived_dir = lake / "derived"
    public_dir.mkdir(parents=True, exist_ok=True)
    derived_dir.mkdir(parents=True, exist_ok=True)

    # 1. Minute bars across SLGL & MRNA key regimes + SPY/TQQQ/SOXL benchmarks.
    slgl_2024_12_23 = build_rule612_crossing_bars("SLGL", day="2024-12-23", count=30).select(
        ["symbol", "t_ns", "o", "h", "l", "c", "v", "n", "vw"]
    )
    day_frames: dict[str, list[pl.DataFrame]] = {
        "2024-07-25": [
            _session_minute_bars(
                "SLGL", "2024-07-25", open_px=0.60, close_px=0.4499, total_vol=15_033_429.0
            ),
            _session_minute_bars(
                "SPY", "2024-07-25", open_px=540.0, close_px=542.0, total_vol=50_000_000.0
            ),
            _session_minute_bars(
                "TQQQ", "2024-07-25", open_px=64.0, close_px=65.2, total_vol=35_000_000.0
            ),
            _session_minute_bars(
                "SOXL", "2024-07-25", open_px=38.0, close_px=39.1, total_vol=28_000_000.0
            ),
        ],
        "2024-12-23": [
            slgl_2024_12_23,
            _session_minute_bars(
                "SPY", "2024-12-23", open_px=590.0, close_px=593.5, total_vol=45_000_000.0
            ),
            _session_minute_bars(
                "TQQQ", "2024-12-23", open_px=80.0, close_px=82.5, total_vol=40_000_000.0
            ),
            _session_minute_bars(
                "SOXL", "2024-12-23", open_px=30.0, close_px=31.4, total_vol=32_000_000.0
            ),
        ],
        "2025-05-02": [
            _session_minute_bars(
                "SLGL", "2025-05-02", open_px=0.7748, close_px=0.73, total_vol=145_030.0
            ),
            _session_minute_bars(
                "SPY", "2025-05-02", open_px=565.0, close_px=568.0, total_vol=42_000_000.0
            ),
            _session_minute_bars(
                "TQQQ", "2025-05-02", open_px=60.0, close_px=61.0, total_vol=33_000_000.0
            ),
            _session_minute_bars(
                "SOXL", "2025-05-02", open_px=18.0, close_px=18.8, total_vol=25_000_000.0
            ),
        ],
        "2025-05-05": [
            _session_minute_bars(
                "SLGL", "2025-05-05", open_px=7.1067, close_px=4.42, total_vol=187_319.0
            ),
            _session_minute_bars(
                "SPY", "2025-05-05", open_px=567.0, close_px=564.5, total_vol=44_000_000.0
            ),
            _session_minute_bars(
                "TQQQ", "2025-05-05", open_px=60.8, close_px=59.9, total_vol=31_000_000.0
            ),
            _session_minute_bars(
                "SOXL", "2025-05-05", open_px=18.7, close_px=18.1, total_vol=24_000_000.0
            ),
        ],
        "2026-08-19": [
            _session_minute_bars(
                "MRNA", "2026-08-19", open_px=116.02, close_px=174.38, total_vol=199_282_748.0
            ),
            _session_minute_bars(
                "SPY", "2026-08-19", open_px=580.0, close_px=583.0, total_vol=48_000_000.0
            ),
            _session_minute_bars(
                "TQQQ", "2026-08-19", open_px=75.0, close_px=76.8, total_vol=41_000_000.0
            ),
            _session_minute_bars(
                "SOXL", "2026-08-19", open_px=36.0, close_px=37.5, total_vol=34_000_000.0
            ),
        ],
        "2026-10-15": [
            _session_minute_bars(
                "SLGL", "2026-10-15", open_px=4.25, close_px=4.40, total_vol=85_000.0
            ),
            _session_minute_bars(
                "MRNA", "2026-10-15", open_px=148.0, close_px=152.5, total_vol=18_500_000.0
            ),
            _session_minute_bars(
                "SPY", "2026-10-15", open_px=584.0, close_px=585.5, total_vol=46_000_000.0
            ),
            _session_minute_bars(
                "TQQQ", "2026-10-15", open_px=76.5, close_px=77.4, total_vol=39_000_000.0
            ),
            _session_minute_bars(
                "SOXL", "2026-10-15", open_px=37.0, close_px=38.0, total_vol=31_000_000.0
            ),
        ],
    }
    for day_str, frames in day_frames.items():
        day_dir = bars_root / day_str
        day_dir.mkdir(parents=True, exist_ok=True)
        pl.concat(frames).write_parquet(day_dir / "chunk-000.parquet")

    # 2. df10_daily_20d_baselines.parquet (exact 38-col schema).
    df10_rows = [
        _df10_row(
            symbol="SLGL",
            trade_date="2024-07-25",
            raw_open=0.60,
            raw_high=0.6351,
            raw_low=0.417,
            raw_close=0.4499,
            raw_volume=15_033_429.0,
            split_mult=10.0,
            mean_20d_vol=39_706.35,
            std_20d_vol=43_099.74,
            mean_20d_dvol=34_995.42,
            high_20d_prior=9.70,
            low_20d_prior=6.60,
            prev_raw_close=0.67,
            next1_split_close=5.01,
            next3_split_close=4.30,
            next5_split_close=4.172,
        ),
        _df10_row(
            symbol="SLGL",
            trade_date="2024-12-23",
            raw_open=0.406,
            raw_high=1.65,
            raw_low=0.405,
            raw_close=1.65,
            raw_volume=18_376_178.0,
            split_mult=10.0,
            mean_20d_vol=53_928.35,
            std_20d_vol=59_090.53,
            mean_20d_dvol=27_769.46,
            high_20d_prior=6.769,
            low_20d_prior=4.11,
            prev_raw_close=0.429,
            next1_split_close=9.798,
            next3_split_close=11.20,
            next5_split_close=9.301,
        ),
        _df10_row(
            symbol="SLGL",
            trade_date="2025-05-02",
            raw_open=0.7748,
            raw_high=0.82,
            raw_low=0.711,
            raw_close=0.73,
            raw_volume=145_030.0,
            split_mult=10.0,
            mean_20d_vol=408_328.75,
            std_20d_vol=1_282_678.0,
            mean_20d_dvol=232_512.83,
            high_20d_prior=9.00,
            low_20d_prior=4.018,
            prev_raw_close=0.774,
            next1_split_close=4.42,
            next3_split_close=7.72,
            next5_split_close=7.85,
        ),
        _df10_row(
            symbol="SLGL",
            trade_date="2025-05-05",
            raw_open=7.1067,
            raw_high=7.755,
            raw_low=4.11,
            raw_close=4.42,
            raw_volume=187_319.0,
            split_mult=1.0,
            mean_20d_vol=414_373.95,
            std_20d_vol=1_281_055.85,
            mean_20d_dvol=237_203.27,
            high_20d_prior=9.00,
            low_20d_prior=4.018,
            prev_raw_close=0.73,
            next1_split_close=7.66,
            next3_split_close=7.73,
            next5_split_close=7.50,
        ),
        _df10_row(
            symbol="MRNA",
            trade_date="2026-08-19",
            raw_open=116.02,
            raw_high=176.66,
            raw_low=114.46,
            raw_close=174.38,
            raw_volume=199_282_748.0,
            split_mult=1.0,
            mean_20d_vol=5_369_030.15,
            std_20d_vol=1_268_853.64,
            mean_20d_dvol=314_114_389.90,
            high_20d_prior=65.525,
            low_20d_prior=52.6601,
            prev_raw_close=62.96,
            next1_split_close=133.32,
            next3_split_close=138.89,
            next5_split_close=149.66,
        ),
        _df10_row(
            symbol="MRNA",
            trade_date="2026-10-15",
            raw_open=148.0,
            raw_high=153.2,
            raw_low=147.2,
            raw_close=152.5,
            raw_volume=18_500_000.0,
            split_mult=1.0,
            mean_20d_vol=16_889_344.0,
            std_20d_vol=3_200_000.0,
            mean_20d_dvol=3_562_973_525.82,
            high_20d_prior=160.0,
            low_20d_prior=132.0,
            prev_raw_close=147.5,
            next1_split_close=152.5,
            next3_split_close=152.5,
            next5_split_close=152.5,
        ),
        _df10_row(
            symbol="SLGL",
            trade_date="2026-10-15",
            raw_open=4.25,
            raw_high=4.48,
            raw_low=4.18,
            raw_close=4.40,
            raw_volume=85_000.0,
            split_mult=1.0,
            mean_20d_vol=49_248.0,
            std_20d_vol=18_000.0,
            mean_20d_dvol=2_284_412.42,
            high_20d_prior=4.80,
            low_20d_prior=3.95,
            prev_raw_close=4.20,
            next1_split_close=4.40,
            next3_split_close=4.40,
            next5_split_close=4.40,
        ),
        _df10_row(
            symbol="SPY",
            trade_date="2026-10-15",
            raw_open=584.0,
            raw_high=586.0,
            raw_low=583.0,
            raw_close=585.5,
            raw_volume=46_000_000.0,
            split_mult=1.0,
            mean_20d_vol=44_000_000.0,
            std_20d_vol=5_000_000.0,
            mean_20d_dvol=25_700_000_000.0,
            high_20d_prior=588.0,
            low_20d_prior=570.0,
            prev_raw_close=583.8,
            next1_split_close=585.5,
            next3_split_close=585.5,
            next5_split_close=585.5,
        ),
        _df10_row(
            symbol="TQQQ",
            trade_date="2026-10-15",
            raw_open=76.5,
            raw_high=77.8,
            raw_low=76.0,
            raw_close=77.4,
            raw_volume=39_000_000.0,
            split_mult=1.0,
            mean_20d_vol=36_000_000.0,
            std_20d_vol=4_500_000.0,
            mean_20d_dvol=2_780_000_000.0,
            high_20d_prior=79.0,
            low_20d_prior=71.0,
            prev_raw_close=76.2,
            next1_split_close=77.4,
            next3_split_close=77.4,
            next5_split_close=77.4,
        ),
        _df10_row(
            symbol="SOXL",
            trade_date="2026-10-15",
            raw_open=37.0,
            raw_high=38.4,
            raw_low=36.6,
            raw_close=38.0,
            raw_volume=31_000_000.0,
            split_mult=1.0,
            mean_20d_vol=29_000_000.0,
            std_20d_vol=4_000_000.0,
            mean_20d_dvol=1_100_000_000.0,
            high_20d_prior=40.0,
            low_20d_prior=33.0,
            prev_raw_close=36.9,
            next1_split_close=38.0,
            next3_split_close=38.0,
            next5_split_close=38.0,
        ),
    ]
    pl.DataFrame(df10_rows, schema=_DF10_SCHEMA).write_parquet(
        derived_dir / "df10_daily_20d_baselines.parquet"
    )

    # 3. sec_symbols.parquet
    pl.DataFrame(
        {
            "cik": [1682852, 1684693, 884394, 1424958, 1424959],
            "symbol": ["MRNA", "SLGL", "SPY", "TQQQ", "SOXL"],
            "exchange": ["Nasdaq", "Nasdaq", "NYSE Arca", "Nasdaq", "NYSE Arca"],
            "name": [
                "Moderna, Inc.",
                "Sol-Gel Technologies Ltd.",
                "SPDR S&P 500 ETF Trust",
                "ProShares UltraPro QQQ",
                "Direxion Daily Semiconductor Bull 3X",
            ],
            "sic": ["2836", "2834", "6726", "6726", "6726"],
            "category": [
                "Large accelerated filer",
                "Non-accelerated filer",
                "ETF",
                "Leveraged ETF",
                "Leveraged ETF",
            ],
            "entity_type": ["operating", "other", "etf", "etf", "etf"],
        },
        schema={
            "cik": pl.Int64(),
            "symbol": pl.String(),
            "exchange": pl.String(),
            "name": pl.String(),
            "sic": pl.String(),
            "category": pl.String(),
            "entity_type": pl.String(),
        },
    ).write_parquet(public_dir / "sec_symbols.parquet")

    # 4. sec_float.parquet (EntityPublicFloat in USD for MRNA; 0 rows for FPI SLGL).
    pl.DataFrame(
        {
            "cik": [1682852],
            "end": ["2025-06-30"],
            "value": [9_900_000_000.0],
            "filed": ["2026-02-20"],
            "form": ["10-K"],
            "accn": ["0001682852-26-000011"],
        },
        schema={
            "cik": pl.Int64(),
            "end": pl.String(),
            "value": pl.Float64(),
            "filed": pl.String(),
            "form": pl.String(),
            "accn": pl.String(),
        },
    ).write_parquet(public_dir / "sec_float.parquet")

    # 5. sec_shares.parquet (MRNA 399,235,889; SLGL 27,857,620 pre-split -> 2,786,158 post-split).
    pl.DataFrame(
        {
            "cik": [1682852, 1684693, 1684693],
            "end": ["2026-06-30", "2024-12-31", "2025-06-30"],
            "value": [399_235_889.0, 27_857_620.0, 2_786_158.0],
            "filed": ["2026-08-05", "2025-03-27", "2025-08-14"],
            "form": ["10-Q", "20-F", "6-K"],
            "accn": [
                "0001682852-26-000045",
                "0001178913-25-001020",
                "0001178913-25-002811",
            ],
        },
        schema={
            "cik": pl.Int64(),
            "end": pl.String(),
            "value": pl.Float64(),
            "filed": pl.String(),
            "form": pl.String(),
            "accn": pl.String(),
        },
    ).write_parquet(public_dir / "sec_shares.parquet")

    # 6. sec_filings.parquet (accepted UTC timestamps, plus post-wall trap row for PIT tests).
    pl.DataFrame(
        {
            "cik": [1682852, 1682852, 1684693, 1684693, 1682852],
            "filed": ["2026-08-05", "2026-08-19", "2025-05-05", "2026-10-06", "2026-10-20"],
            "accepted": [
                "2026-08-05T11:30:00.000Z",
                "2026-08-19T12:05:10.000Z",
                "2025-05-05T11:00:00.000Z",
                "2026-10-06T11:24:46.000Z",
                "2026-10-20T13:15:00.000Z",
            ],
            "form": ["10-Q", "8-K", "6-K", "6-K", "8-K"],
            "items": ["", "2.02,8.01", "", "", "8.01"],
        },
        schema={
            "cik": pl.Int64(),
            "filed": pl.String(),
            "accepted": pl.String(),
            "form": pl.String(),
            "items": pl.String(),
        },
    ).write_parquet(public_dir / "sec_filings.parquet")

    # 7. short_interest.parquet (pre-wall 2026-10-12 AND post-wall 2026-10-27 trap row).
    si_schema = {
        "settlement": pl.String(),
        "symbol": pl.String(),
        "market": pl.String(),
        "short_shares": pl.Float64(),
        "short_shares_before": pl.Float64(),
        "mean_daily_volume": pl.Float64(),
        "days_to_cover": pl.Float64(),
        "split_flag": pl.String(),
        "revision_flag": pl.String(),
        "known_from": pl.String(),
    }
    si_df = pl.DataFrame(
        {
            "settlement": ["2026-09-30", "2026-09-30", "2026-10-15", "2026-10-15"],
            "symbol": ["MRNA", "SLGL", "MRNA", "SLGL"],
            "market": ["NNM", "SC", "NNM", "SC"],
            "short_shares": [30_863_202.0, 145_819.0, 32_603_398.0, 136_264.0],
            "short_shares_before": [32_872_787.0, 122_206.0, 30_863_202.0, 145_819.0],
            "mean_daily_volume": [16_889_344.0, 49_248.0, 18_289_385.0, 34_890.0],
            "days_to_cover": [1.83, 2.96, 1.78, 3.91],
            "split_flag": [None, None, None, None],
            "revision_flag": [None, None, None, None],
            "known_from": ["2026-10-12", "2026-10-12", "2026-10-27", "2026-10-27"],
        },
        schema=si_schema,
    )
    si_df.write_parquet(public_dir / "short_interest.parquet")

    # 8. derived/df8_short_interest_clean_prewall.parquet (strictly known_from <= 2026-10-15).
    si_df.filter(pl.col("known_from") <= DISCOVERY_WALL_ISO).write_parquet(
        derived_dir / "df8_short_interest_clean_prewall.parquet"
    )

    (lake / "PREWALL_LAKE_MANIFEST.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.prewall-lake-manifest.v2",
                "wall_date": DISCOVERY_WALL_ISO,
                "synthetic_ci_fixture": True,
                "symbols": ["SLGL", "MRNA", "SPY", "TQQQ", "SOXL"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("TIER0_MARKET_DATA_ROOT", str(lake))
    return lake


@pytest.fixture
def fault_injecting_paper_sim() -> FaultInjectingAlpacaSim:
    """Return an isolated offline paper ``FaultInjectingAlpacaSim`` with extreme-mover assets."""
    sim = FaultInjectingAlpacaSim(paper=True, equity=Decimal("100000"))
    sim.set_asset(
        "MRNA",
        exchange="NASDAQ",
        shortable=True,
        easy_to_borrow=True,
        marginable=True,
        attributes=("overnight_tradable",),
        margin_requirement_long="25",
        margin_requirement_short="30",
    )
    sim.set_asset(
        "SLGL",
        exchange="NASDAQ",
        shortable=False,
        easy_to_borrow=False,
        marginable=False,
        fractionable=False,
    )
    sim.set_asset(
        "SPY",
        exchange="ARCA",
        shortable=True,
        easy_to_borrow=True,
        marginable=True,
        attributes=("overnight_tradable",),
        margin_requirement_long="25",
        margin_requirement_short="30",
    )
    sim.set_asset(
        "TQQQ",
        exchange="NASDAQ",
        shortable=True,
        easy_to_borrow=True,
        marginable=True,
        attributes=("overnight_tradable",),
        margin_requirement_long="75",
        margin_requirement_short="90",
    )
    sim.set_asset(
        "SOXL",
        exchange="ARCA",
        shortable=True,
        easy_to_borrow=True,
        marginable=True,
        attributes=("overnight_tradable",),
        margin_requirement_long="75",
        margin_requirement_short="90",
    )
    sim.set_price("MRNA", "116.02")
    sim.set_price("SLGL", "0.45")
    sim.set_price("SPY", "580.00")
    sim.set_price("TQQQ", "75.50")
    sim.set_price("SOXL", "36.50")
    sim.reset_call_log()
    return sim


class FakeStockHistoricalDataClient(StockHistoricalDataClient):
    """In-memory ``StockHistoricalDataClient`` with pagination, headers, and 429 injection."""

    def __init__(self, *, max_points_per_page: int = 10_000, rate_limit: int = 10_000) -> None:
        super().__init__(
            api_key=_SIM_CREDENTIAL,
            secret_key=_SIM_CREDENTIAL[::-1],
            raw_data=False,
        )
        self._session.adapters.clear()
        self._session.close()

        self.max_points_per_page = min(10_000, max(1, int(max_points_per_page)))
        self.rate_limit = int(rate_limit)
        self.rate_remaining = int(rate_limit)
        self.rate_reset_epoch = int(datetime(2026, 10, 15, 13, 31, tzinfo=UTC).timestamp())
        self.last_headers: dict[str, str] = self._build_headers()
        self.last_response: SimpleNamespace = SimpleNamespace(
            status_code=200, headers=dict(self.last_headers)
        )
        self.request_log: list[dict[str, Any]] = []
        self._bars: dict[str, list[dict[str, Any]]] = {}
        self._trades: dict[str, list[dict[str, Any]]] = {}
        self._quotes: dict[str, list[dict[str, Any]]] = {}
        self._snapshots: dict[str, dict[str, Any]] = {}
        self._fault_429_queue: list[int] = []

    def _build_headers(self) -> dict[str, str]:
        return {
            "X-RateLimit-Limit": str(self.rate_limit),
            "X-RateLimit-Remaining": str(max(0, self.rate_remaining)),
            "X-RateLimit-Reset": str(self.rate_reset_epoch),
        }

    def inject_429(self, *, count: int = 1, retry_after_s: int = 1) -> None:
        """Queue ``count`` simulated HTTP 429 rate-limit responses."""
        for _ in range(max(1, int(count))):
            self._fault_429_queue.append(max(1, int(retry_after_s)))

    def set_rate_limit_state(
        self,
        *,
        limit: int | None = None,
        remaining: int | None = None,
        reset_epoch: int | None = None,
    ) -> None:
        if limit is not None:
            self.rate_limit = int(limit)
        if remaining is not None:
            self.rate_remaining = max(0, int(remaining))
        if reset_epoch is not None:
            self.rate_reset_epoch = int(reset_epoch)
        self.last_headers = self._build_headers()
        self.last_response = SimpleNamespace(status_code=200, headers=dict(self.last_headers))

    def seed_bars(self, symbol: str, raw_bars: Sequence[Mapping[str, Any]]) -> None:
        self._bars[symbol.strip().upper()] = [dict(row) for row in raw_bars]

    def seed_trades(self, symbol: str, raw_trades: Sequence[Mapping[str, Any]]) -> None:
        self._trades[symbol.strip().upper()] = [dict(row) for row in raw_trades]

    def seed_quotes(self, symbol: str, raw_quotes: Sequence[Mapping[str, Any]]) -> None:
        self._quotes[symbol.strip().upper()] = [dict(row) for row in raw_quotes]

    def seed_snapshot(self, symbol: str, raw_snapshot: Mapping[str, Any]) -> None:
        self._snapshots[symbol.strip().upper()] = dict(raw_snapshot)

    def _one_request(
        self, method: str, url: str, opts: dict[str, Any], retry: int
    ) -> dict[str, Any]:
        raise RuntimeError("FakeStockHistoricalDataClient never performs HTTP requests")

    def _request(
        self,
        method: Any,
        path: str,
        data: dict[str, Any] | str | None = None,
        base_url: Any = None,
        api_version: str | None = None,
    ) -> Any:
        del base_url, api_version
        params: dict[str, Any] = dict(data) if isinstance(data, Mapping) else {}
        self.request_log.append(
            {"method": str(method).upper(), "path": path, "params": dict(params)}
        )

        if self._fault_429_queue:
            retry_after = self._fault_429_queue.pop(0)
            self.rate_remaining = 0
            headers = {
                **self._build_headers(),
                "X-RateLimit-Remaining": "0",
                "Retry-After": str(retry_after),
            }
            self.last_headers = headers
            self.last_response = SimpleNamespace(status_code=429, headers=dict(headers))
            raise _make_api_error(429, "too many requests", headers=headers)

        self.rate_remaining = max(0, self.rate_remaining - 1)
        self.last_headers = self._build_headers()
        self.last_response = SimpleNamespace(status_code=200, headers=dict(self.last_headers))

        if path == "/stocks/bars":
            return self._paginate_map(self._bars, "bars", params)
        if path == "/stocks/trades":
            return self._paginate_map(self._trades, "trades", params)
        if path == "/stocks/quotes":
            return self._paginate_map(self._quotes, "quotes", params)
        if path == "/stocks/snapshots":
            syms = self._parse_symbols(params.get("symbols"))
            return {sym: self._snapshots[sym] for sym in syms if sym in self._snapshots}
        if path == "/stocks/bars/latest":
            syms = self._parse_symbols(params.get("symbols"))
            return {
                "bars": {
                    sym: self._bars[sym][-1]
                    for sym in syms
                    if sym in self._bars and self._bars[sym]
                }
            }
        if path == "/stocks/trades/latest":
            syms = self._parse_symbols(params.get("symbols"))
            return {
                "trades": {
                    sym: self._trades[sym][-1]
                    for sym in syms
                    if sym in self._trades and self._trades[sym]
                }
            }
        if path == "/stocks/quotes/latest":
            syms = self._parse_symbols(params.get("symbols"))
            return {
                "quotes": {
                    sym: self._quotes[sym][-1]
                    for sym in syms
                    if sym in self._quotes and self._quotes[sym]
                }
            }
        raise NotImplementedError(f"FakeStockHistoricalDataClient does not model {method} {path}")

    @staticmethod
    def _parse_symbols(raw: Any) -> list[str]:
        if raw is None:
            return []
        if isinstance(raw, str):
            return [part.strip().upper() for part in raw.split(",") if part.strip()]
        return [str(item).strip().upper() for item in raw if str(item).strip()]

    def _paginate_map(
        self, store: Mapping[str, list[dict[str, Any]]], key: str, params: Mapping[str, Any]
    ) -> dict[str, Any]:
        syms = self._parse_symbols(params.get("symbols"))
        req_limit = params.get("limit")
        page_cap = self.max_points_per_page
        if req_limit is not None:
            page_cap = min(page_cap, max(1, int(req_limit)))

        flat: list[tuple[str, dict[str, Any]]] = []
        for sym in syms:
            for item in store.get(sym, ()):
                flat.append((sym, item))

        raw_token = params.get("page_token")
        offset = int(raw_token) if raw_token is not None else 0
        chunk = flat[offset : offset + page_cap]
        next_offset = offset + len(chunk)
        next_token = str(next_offset) if next_offset < len(flat) else None

        grouped: dict[str, list[dict[str, Any]]] = {}
        for sym, item in chunk:
            grouped.setdefault(sym, []).append(dict(item))
        return {key: grouped, "next_page_token": next_token}


class FakeCorporateActionsClient(CorporateActionsClient):
    """In-memory ``CorporateActionsClient`` serving PIT corporate actions (SLGL 1:10 split)."""

    def __init__(self) -> None:
        super().__init__(
            api_key=_SIM_CREDENTIAL,
            secret_key=_SIM_CREDENTIAL[::-1],
            raw_data=False,
        )
        self._session.adapters.clear()
        self._session.close()
        self._actions: dict[str, list[dict[str, Any]]] = {
            "reverse_splits": [
                {
                    "id": str(uuid4()),
                    "symbol": "SLGL",
                    "old_cusip": "M8215N105",
                    "new_cusip": "M8215N113",
                    "old_rate": 10.0,
                    "new_rate": 1.0,
                    "process_date": "2025-05-05",
                    "ex_date": "2025-05-05",
                }
            ]
        }
        self.request_log: list[dict[str, Any]] = []

    def seed_actions(self, action_type: str, entries: Sequence[Mapping[str, Any]]) -> None:
        self._actions[action_type] = [dict(row) for row in entries]

    def _one_request(
        self, method: str, url: str, opts: dict[str, Any], retry: int
    ) -> dict[str, Any]:
        raise RuntimeError("FakeCorporateActionsClient never performs HTTP requests")

    def _request(
        self,
        method: Any,
        path: str,
        data: dict[str, Any] | str | None = None,
        base_url: Any = None,
        api_version: str | None = None,
    ) -> Any:
        del base_url, api_version
        params: dict[str, Any] = dict(data) if isinstance(data, Mapping) else {}
        self.request_log.append(
            {"method": str(method).upper(), "path": path, "params": dict(params)}
        )
        if path != "/corporate-actions":
            raise NotImplementedError(f"FakeCorporateActionsClient does not model {method} {path}")

        syms_raw = params.get("symbols")
        if isinstance(syms_raw, list | tuple):
            raise ValueError(
                "Alpaca /corporate-actions expects comma-joined 'symbols' str, "
                f"got non-str sequence {type(syms_raw).__name__}: {syms_raw!r}"
            )
        if syms_raw is not None and not isinstance(syms_raw, str):
            raise ValueError(
                "Alpaca /corporate-actions expects comma-joined 'symbols' str, "
                f"got {type(syms_raw).__name__}: {syms_raw!r}"
            )
        sym_filter = (
            {s.strip().upper() for s in syms_raw.split(",") if s.strip()} if syms_raw else None
        )
        start_s = str(params.get("start") or "")
        end_s = str(params.get("end") or "")

        out: dict[str, list[dict[str, Any]]] = {}
        for action_type, items in self._actions.items():
            matched: list[dict[str, Any]] = []
            for item in items:
                sym = str(item.get("symbol", "")).upper()
                if sym_filter is not None and sym not in sym_filter:
                    continue
                ex_d = str(item.get("ex_date", ""))
                if start_s and ex_d and ex_d < start_s[:10]:
                    continue
                if end_s and ex_d and ex_d > end_s[:10]:
                    continue
                matched.append(dict(item))
            if matched:
                out[action_type] = matched
        return {"corporate_actions": out, "next_page_token": None}


@dataclass
class FakeMarketDataTransport:
    """Bundled offline Alpaca Market Data REST + Corporate Actions clients."""

    stock_client: FakeStockHistoricalDataClient
    corporate_actions_client: FakeCorporateActionsClient

    def inject_429(self, *, count: int = 1, retry_after_s: int = 1) -> None:
        self.stock_client.inject_429(count=count, retry_after_s=retry_after_s)

    @property
    def last_headers(self) -> dict[str, str]:
        return dict(self.stock_client.last_headers)


def _bars_df_to_raw(df: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in df.to_dicts():
        rows.append(
            {
                "t": _ns_to_iso(int(row["t_ns"])),
                "o": float(row["o"]),
                "h": float(row["h"]),
                "l": float(row["l"]),
                "c": float(row["c"]),
                "v": int(round(float(row["v"]))),
                "n": int(row["n"]),
                "vw": float(row["vw"]),
            }
        )
    return rows


def _trades_df_to_raw(df: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, row in enumerate(df.to_dicts(), start=1):
        rows.append(
            {
                "t": _ns_to_iso(int(row["t_ns"])),
                "x": str(row.get("exchange", "Q")),
                "p": float(row["p"]),
                "s": int(round(float(row["s"]))),
                "i": idx,
                "c": list(row.get("conditions") or ["@"]),
                "z": str(row.get("tape", "C")),
            }
        )
    return rows


@pytest.fixture
def fake_market_data_transport() -> FakeMarketDataTransport:
    """Provide deterministic ``StockHistoricalDataClient`` & ``CorporateActionsClient`` fakes."""
    stock_client = FakeStockHistoricalDataClient(max_points_per_page=10_000, rate_limit=10_000)
    corp_client = FakeCorporateActionsClient()

    slgl_bars_df = build_rule612_crossing_bars("SLGL", day="2024-12-23", count=30)
    slgl_pre_split = _session_minute_bars(
        "SLGL", "2025-05-02", open_px=0.7748, close_px=0.73, total_vol=145_030.0, n_bars=10
    )
    slgl_post_split = _session_minute_bars(
        "SLGL", "2025-05-05", open_px=7.1067, close_px=4.42, total_vol=187_319.0, n_bars=10
    )
    mrna_bars_df = _session_minute_bars(
        "MRNA", "2026-08-19", open_px=116.02, close_px=174.38, total_vol=199_282_748.0, n_bars=30
    )
    spy_bars_df = _session_minute_bars(
        "SPY", "2026-08-19", open_px=580.0, close_px=583.0, total_vol=48_000_000.0, n_bars=20
    )
    tqqq_bars_df = _session_minute_bars(
        "TQQQ", "2026-08-19", open_px=75.0, close_px=76.8, total_vol=41_000_000.0, n_bars=20
    )
    soxl_bars_df = _session_minute_bars(
        "SOXL", "2026-08-19", open_px=36.0, close_px=37.5, total_vol=34_000_000.0, n_bars=20
    )

    stock_client.seed_bars(
        "SLGL",
        _bars_df_to_raw(slgl_bars_df)
        + _bars_df_to_raw(slgl_pre_split)
        + _bars_df_to_raw(slgl_post_split),
    )
    stock_client.seed_bars("MRNA", _bars_df_to_raw(mrna_bars_df))
    stock_client.seed_bars("SPY", _bars_df_to_raw(spy_bars_df))
    stock_client.seed_bars("TQQQ", _bars_df_to_raw(tqqq_bars_df))
    stock_client.seed_bars("SOXL", _bars_df_to_raw(soxl_bars_df))

    slgl_trades_raw = _trades_df_to_raw(build_slgl_trade_ticks("2024-12-23", count=40))
    mrna_trades_raw = _trades_df_to_raw(build_mrna_trade_ticks("2026-08-19", count=40))
    stock_client.seed_trades("SLGL", slgl_trades_raw)
    stock_client.seed_trades("MRNA", mrna_trades_raw)

    for sym, px, spread_half, last_bar, last_trade in (
        ("SLGL", 1.65, 0.002, _bars_df_to_raw(slgl_bars_df)[-1], slgl_trades_raw[-1]),
        ("MRNA", 174.38, 0.04, _bars_df_to_raw(mrna_bars_df)[-1], mrna_trades_raw[-1]),
        (
            "SPY",
            583.0,
            0.02,
            _bars_df_to_raw(spy_bars_df)[-1],
            {
                "t": _ns_to_iso(et_to_utc_ns("2026-08-19", "09:49:00")),
                "x": "P",
                "p": 583.0,
                "s": 500,
                "i": 1,
                "c": ["@"],
                "z": "B",
            },
        ),
        (
            "TQQQ",
            76.8,
            0.01,
            _bars_df_to_raw(tqqq_bars_df)[-1],
            {
                "t": _ns_to_iso(et_to_utc_ns("2026-08-19", "09:49:00")),
                "x": "Q",
                "p": 76.8,
                "s": 1_000,
                "i": 1,
                "c": ["@"],
                "z": "C",
            },
        ),
        (
            "SOXL",
            37.5,
            0.01,
            _bars_df_to_raw(soxl_bars_df)[-1],
            {
                "t": _ns_to_iso(et_to_utc_ns("2026-08-19", "09:49:00")),
                "x": "P",
                "p": 37.5,
                "s": 800,
                "i": 1,
                "c": ["@"],
                "z": "B",
            },
        ),
    ):
        quote_raw = {
            "t": last_trade["t"],
            "bp": round(px - spread_half, 4),
            "bs": 20,
            "bx": "Q",
            "ap": round(px + spread_half, 4),
            "as": 20,
            "ax": "Q",
            "c": ["R"],
            "z": "C",
        }
        stock_client.seed_quotes(sym, [quote_raw])
        stock_client.seed_snapshot(
            sym,
            {
                "latestTrade": last_trade,
                "latestQuote": quote_raw,
                "minuteBar": last_bar,
                "dailyBar": last_bar,
                "prevDailyBar": last_bar,
            },
        )

    return FakeMarketDataTransport(
        stock_client=stock_client,
        corporate_actions_client=corp_client,
    )


@dataclass
class FakeStockDataStream:
    """In-memory ``StockDataStream`` enforcing explicit SIP/BOATS/OVERNIGHT feed selection."""

    api_key: str
    secret_key: str
    feed: DataFeed
    raw_data: bool = False
    now_utc: datetime = field(
        default_factory=lambda: datetime(2026, 12, 6, 19, 55, tzinfo=_NY_TZ).astimezone(UTC)
    )
    trade_handlers: list[Callable[[Any], Any]] = field(default_factory=list)
    bar_handlers: list[Callable[[Any], Any]] = field(default_factory=list)
    quote_handlers: list[Callable[[Any], Any]] = field(default_factory=list)
    status_handlers: list[Callable[[Any], Any]] = field(default_factory=list)
    trade_cancel_handlers: list[Callable[[Any], Any]] = field(default_factory=list)
    trade_correction_handlers: list[Callable[[Any], Any]] = field(default_factory=list)
    subscribed_trades: set[str] = field(default_factory=set)
    subscribed_bars: set[str] = field(default_factory=set)
    subscribed_quotes: set[str] = field(default_factory=set)
    subscribed_statuses: set[str] = field(default_factory=set)
    running: bool = False
    closed: bool = False

    def subscribe_trades(self, handler: Callable[[Any], Any], *symbols: str) -> None:
        self.trade_handlers.append(handler)
        self.subscribed_trades.update(s.strip().upper() for s in symbols if s.strip())

    def subscribe_bars(self, handler: Callable[[Any], Any], *symbols: str) -> None:
        self.bar_handlers.append(handler)
        self.subscribed_bars.update(s.strip().upper() for s in symbols if s.strip())

    def subscribe_quotes(self, handler: Callable[[Any], Any], *symbols: str) -> None:
        self.quote_handlers.append(handler)
        self.subscribed_quotes.update(s.strip().upper() for s in symbols if s.strip())

    def subscribe_trading_statuses(self, handler: Callable[[Any], Any], *symbols: str) -> None:
        self.status_handlers.append(handler)
        self.subscribed_statuses.update(s.strip().upper() for s in symbols if s.strip())

    def register_trade_cancels(self, handler: Callable[[Any], Any], *symbols: str) -> None:
        self.trade_cancel_handlers.append(handler)
        self.subscribed_trades.update(s.strip().upper() for s in symbols if s.strip())

    def register_trade_corrections(self, handler: Callable[[Any], Any], *symbols: str) -> None:
        self.trade_correction_handlers.append(handler)
        self.subscribed_trades.update(s.strip().upper() for s in symbols if s.strip())

    def unsubscribe_trades(self, *symbols: str) -> None:
        for sym in symbols:
            self.subscribed_trades.discard(sym.strip().upper())

    def unsubscribe_bars(self, *symbols: str) -> None:
        for sym in symbols:
            self.subscribed_bars.discard(sym.strip().upper())

    def unsubscribe_quotes(self, *symbols: str) -> None:
        for sym in symbols:
            self.subscribed_quotes.discard(sym.strip().upper())

    def unsubscribe_trading_statuses(self, *symbols: str) -> None:
        for sym in symbols:
            self.subscribed_statuses.discard(sym.strip().upper())

    def set_clock(self, moment_utc: datetime) -> None:
        if moment_utc.tzinfo is None:
            raise ValueError("FakeStockDataStream.set_clock requires an aware datetime")
        self.now_utc = moment_utc.astimezone(UTC)

    def advance_clock(self, seconds: float) -> datetime:
        self.now_utc = self.now_utc + timedelta(seconds=seconds)
        return self.now_utc

    @property
    def now_ns(self) -> int:
        sec = calendar.timegm(self.now_utc.utctimetuple())
        return sec * 1_000_000_000 + self.now_utc.microsecond * 1_000

    def active_overnight_feed(self) -> DataFeed:
        """Return expected overnight feed across the ``2026-12-06 20:00..21:00 ET`` handoff."""
        ny = self.now_utc.astimezone(_NY_TZ)
        if ny < _SIP_23X5_LAUNCH_NY:
            return DataFeed.BOATS
        if ny.hour == 20:
            return DataFeed.BOATS
        return DataFeed.SIP

    @staticmethod
    def _invoke(handlers: Iterable[Callable[[Any], Any]], event: Any) -> None:
        for handler in handlers:
            if inspect.iscoroutinefunction(handler):
                asyncio.run(handler(event))
            else:
                res = handler(event)
                if inspect.isawaitable(res):
                    asyncio.run(res)

    def emit_trade(
        self,
        symbol: str,
        price: float,
        size: int = 100,
        *,
        timestamp: datetime | None = None,
        exchange: str = "Q",
        conditions: Sequence[str] = ("@",),
    ) -> Trade:
        sym = symbol.strip().upper()
        ts = (timestamp or self.now_utc).astimezone(UTC)
        model = Trade(
            sym,
            {
                "t": ts.isoformat().replace("+00:00", "Z"),
                "x": exchange,
                "p": float(price),
                "s": int(size),
                "i": 1,
                "c": list(conditions),
                "z": "C",
            },
        )
        if sym in self.subscribed_trades or "*" in self.subscribed_trades:
            self._invoke(self.trade_handlers, model)
        return model

    def emit_bar(
        self,
        symbol: str,
        *,
        open_px: float,
        high_px: float,
        low_px: float,
        close_px: float,
        volume: int,
        timestamp: datetime | None = None,
    ) -> Bar:
        sym = symbol.strip().upper()
        ts = (timestamp or self.now_utc).astimezone(UTC)
        model = Bar(
            sym,
            {
                "t": ts.isoformat().replace("+00:00", "Z"),
                "o": float(open_px),
                "h": float(high_px),
                "l": float(low_px),
                "c": float(close_px),
                "v": int(volume),
                "n": max(1, int(volume // 100)),
                "vw": float(0.5 * (open_px + close_px)),
            },
        )
        if sym in self.subscribed_bars or "*" in self.subscribed_bars:
            self._invoke(self.bar_handlers, model)
        return model

    def emit_quote(
        self,
        symbol: str,
        bid_price: float,
        ask_price: float,
        *,
        bid_size: int = 10,
        ask_size: int = 10,
        timestamp: datetime | None = None,
    ) -> Quote:
        sym = symbol.strip().upper()
        ts = (timestamp or self.now_utc).astimezone(UTC)
        model = Quote(
            sym,
            {
                "t": ts.isoformat().replace("+00:00", "Z"),
                "bp": float(bid_price),
                "bs": int(bid_size),
                "bx": "Q",
                "ap": float(ask_price),
                "as": int(ask_size),
                "ax": "Q",
                "c": ["R"],
                "z": "C",
            },
        )
        if sym in self.subscribed_quotes or "*" in self.subscribed_quotes:
            self._invoke(self.quote_handlers, model)
        return model

    def emit_trade_cancel(
        self, symbol: str, price: float, size: int, *, timestamp: datetime | None = None
    ) -> SimpleNamespace:
        ts = (timestamp or self.now_utc).astimezone(UTC)
        evt = SimpleNamespace(
            symbol=symbol.strip().upper(),
            price=float(price),
            size=int(size),
            timestamp=ts,
            tape="C",
            cancel_error_action="C",
        )
        self._invoke(self.trade_cancel_handlers, evt)
        return evt

    def emit_trade_correction(
        self,
        symbol: str,
        original_price: float,
        corrected_price: float,
        size: int,
        *,
        timestamp: datetime | None = None,
    ) -> SimpleNamespace:
        ts = (timestamp or self.now_utc).astimezone(UTC)
        evt = SimpleNamespace(
            symbol=symbol.strip().upper(),
            original_price=float(original_price),
            corrected_price=float(corrected_price),
            size=int(size),
            timestamp=ts,
            tape="C",
        )
        self._invoke(self.trade_correction_handlers, evt)
        return evt

    def run(self) -> None:
        self.running = True

    def stop(self) -> None:
        self.running = False

    def stop_ws(self) -> None:
        self.running = False

    def close(self) -> None:
        self.running = False
        self.closed = True


@pytest.fixture
def fake_stock_data_stream_factory() -> Callable[..., FakeStockDataStream]:
    """Return a ``StockDataStream`` factory rejecting silent ``DataFeed.IEX`` defaults."""

    def _factory(
        api_key: str = "",
        secret_key: str = "",
        raw_data: bool = False,
        feed: DataFeed | None = None,
        *,
        allow_iex: bool = False,
        initial_now_utc: datetime | None = None,
        **kwargs: Any,
    ) -> FakeStockDataStream:
        del kwargs
        if feed is None:
            raise ValueError(
                "Explicit DataFeed.SIP / DataFeed.BOATS / DataFeed.OVERNIGHT is required; "
                "silent DataFeed.IEX default is forbidden"
            )
        if not allow_iex and feed not in _ALLOWED_EXPLICIT_FEEDS:
            allowed = sorted(f.value for f in _ALLOWED_EXPLICIT_FEEDS)
            raise ValueError(f"Feed {feed!r} rejected; expected one of {allowed}")
        return FakeStockDataStream(
            api_key=api_key or _SIM_CREDENTIAL,
            secret_key=secret_key or _SIM_CREDENTIAL[::-1],
            feed=feed,
            raw_data=raw_data,
            now_utc=(
                initial_now_utc.astimezone(UTC)
                if initial_now_utc is not None
                else datetime(2026, 12, 6, 19, 55, tzinfo=_NY_TZ).astimezone(UTC)
            ),
        )

    return _factory
