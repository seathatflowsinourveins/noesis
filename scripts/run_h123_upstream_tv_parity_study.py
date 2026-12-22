"""Frozen H123 Upstream TradingView / Nautilus Strategy Parity Falsification.

Evaluates Wave 12 pre-wall (<= 2026-10-15, zero post-wall data) parity across BOTH
LONG and SHORT legs independently at 1x and 2x TCA costs inside NautilusTrader v2
+ Rust hftbacktest L1 queue markout + skfolio 8/3 CPCV (21 OOS paths, min 48 trades)
+ ml4t-diagnostic (DSR/PBO at true cumulative K) + arch Hansen SPA + statsmodels HAC:

- Primary (`tv_upstream_consensus_vwap_reconcile`): strictly upstream-grounded entries
  requiring TradingView/TechnicalRating consensus (`ml4t-engineer` oscillator + MA
  rating), causal ATR(10) Supertrend alignment, causal RVOL@Time (`TradingView/ta/10`
  time-of-day baseline), causal `STD;VWAP` stdev band structure, MTF (`1m/5m/15m/1h/1D`)
  decisive-moment gate (`dec_gate_ok >= threshold`), macro alignment, and active
  VWAP-reconcile + Rule-612 stop/R-lock/15:54-ET EOD-flat exits.
- Control (`legacy_self_invented_tight_scalp_eod`): legacy un-disarmed tight-scalp
  trigger (cosmetic-only rating/no Supertrend/no decisive entry gate) holding
  passively until Rule-612 stop / R-lock / 15:54-ET EOD flatten.

Single-pass protocol: register -> evaluate --workers 4 -> finalize -> upload-host.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import http.client
import io
import json
import math
import multiprocessing
import os
import sys
import tempfile
import urllib.parse
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime, timedelta
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from nautilus_trader import model as nm
from nautilus_trader.analysis.tearsheet import create_tearsheet
from nautilus_trader.backtest import (
    BacktestDataConfig,
    BacktestEngineConfig,
    BacktestNode,
    BacktestRunConfig,
)
from nautilus_trader.common import LoggerConfig
from nautilus_trader.persistence import DataCatalogConfig, ParquetDataCatalog

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts import run_h117_prewall_study as opening  # noqa: E402
from scripts import run_h119_prewall_study as h119  # noqa: E402
from scripts import run_h122_prewall_study as h122  # noqa: E402
from scripts.resolve_tailnet_host import (  # noqa: E402
    resolve_mlflow_tracking_uri,
    resolve_xerj_url,
)
from scripts.run_h118_prewall_study import positive_paths  # noqa: E402

from tier0_sota import discovery as disc  # noqa: E402
from tier0_sota import engine as eng  # noqa: E402
from tier0_sota import research, sim_modules  # noqa: E402

HID = "H123_UPSTREAM_TV_NAUTILUS_PARITY_FALSIFICATION_V1"
PRIMARY = "tv_upstream_consensus_vwap_reconcile"
CONTROL = "legacy_self_invented_tight_scalp_eod"
RULES = (PRIMARY, CONTROL)
BOOKS = ("LONG", "SHORT")
COSTS = (1, 2)
SYMBOLS = h119.SYMBOLS
BMS = h119.BMS
DATA = opening.DATA
MAN = opening.MAN
DOSSIER_DIR = MAN / "dossiers"
PREREG = MAN / "prewall_h123_prereg.json"
DOSSIER = DOSSIER_DIR / "h123_prewall_dossier.json"
LEDGER = opening.LEDGER
STAGE = MAN / "h123_host_upload"
SHEETS = MAN / "tearsheets/h123"
DEFAULT_MLFLOW_URI = resolve_mlflow_tracking_uri()
DEFAULT_XERJ_URL = resolve_xerj_url()
MINUTE = opening.MINUTE
RTH_EOD_CUTOFF_MINUTE = 954  # 15:54 ET hard EOD flatten
ROUNDTRIP_1X_COST = float(eng.TCA_CALIBRATED_COST_BPS_1X) * 2.0 / 10_000.0
EXPECTED_TEARSHEETS = (
    "ml4t_LONG.html",
    "ml4t_SHORT.html",
    f"nautilus_{PRIMARY}_LONG_1x.html",
    f"nautilus_{PRIMARY}_SHORT_1x.html",
    "skfolio_cpcv.html",
)
BASE = opening.BASE | {
    "hypothesis_id": HID,
    "parent_reflection_run": h119.REFLECTION,
    "predecessor": "H122_MTF_PASSIVE_MIDPOINT_MARKOUT_ASYMMETRIC_TRAIL_V1",
}
sha, read, encoded, save_once = opening.sha, opening.read, opening.encoded, opening.save_once
causal_corporate_actions = h119.causal_corporate_actions
distinct_cpcv_split_positives = h119.distinct_cpcv_split_positives


def ledger_k(path: Path) -> int:
    """Return latest cumulative K from prewall_trial_ledger.jsonl without inventing priors."""
    rows = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
    if not rows or any(r.get("hypothesis_id") == HID for r in rows):
        raise ValueError("ledger empty or H123 already counted")
    return opening.read_prior_ledger_cumulative_k(
        path, max(int(r.get("cumulative_K_after") or 0) for r in rows)
    )


def verify_lock() -> str:
    """Verify preregistration JSON matches SHA-256 lock and strictly pre-wall cutoff."""
    if not PREREG.is_file() or not (STAGE / "prereg_lock.json").is_file():
        raise FileNotFoundError("missing H123 preregistration or lock")
    digest = sha(PREREG)
    lock = read(STAGE / "prereg_lock.json")
    doc = read(PREREG)
    if lock.get("prereg_sha256") != digest or doc.get("hypothesis_id") != HID:
        raise ValueError("H123 preregistration drift")
    disc.assert_pre_wall_date(doc["prewall_cutoff_iso"])
    return digest


def _causal_supertrend_by_day(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    atr: np.ndarray,
    day_ids: np.ndarray,
    *,
    mult: float = 3.0,
) -> np.ndarray:
    """Compute causal per-(symbol, day) ATR(10) Supertrend direction (+1 bull, -1 bear)."""
    n = int(close.size)
    dirs = np.ones(n, dtype=np.int8)
    prev_day = None
    final_upper = 0.0
    final_lower = 0.0
    prev_dir = 1
    prev_close = 0.0
    for i in range(n):
        d = day_ids[i]
        hl2 = 0.5 * (high[i] + low[i])
        a = atr[i] if math.isfinite(atr[i]) and atr[i] > 0.0 else max(1e-4, high[i] - low[i])
        basic_u = hl2 + mult * a
        basic_l = hl2 - mult * a
        if d != prev_day:
            final_upper = basic_u
            final_lower = basic_l
            cur_dir = 1 if close[i] >= hl2 else -1
        else:
            final_upper = (
                basic_u if (basic_u < final_upper or prev_close > final_upper) else final_upper
            )
            final_lower = (
                basic_l if (basic_l > final_lower or prev_close < final_lower) else final_lower
            )
            if close[i] > final_upper:
                cur_dir = 1
            elif close[i] < final_lower:
                cur_dir = -1
            else:
                cur_dir = prev_dir
        dirs[i] = cur_dir
        prev_dir = cur_dir
        prev_close = close[i]
        prev_day = d
    return dirs


def _compute_ml4t_tv_consensus(sub: pl.DataFrame) -> pl.DataFrame:
    """Compute causal TradingView/TechnicalRating-equivalent consensus via ml4t-engineer."""
    from ml4t.engineer import compute_features
    from ml4t.engineer.features.trend import ema, sma
    from ml4t.engineer.features.volatility import atr_polars

    c = pl.col
    ohlcv = sub.select(
        pl.from_epoch("ts", time_unit="ns").alias("timestamp"),
        c("o").alias("open"),
        c("h").alias("high"),
        c("l").alias("low"),
        c("c").alias("close"),
        c("v").alias("volume"),
    )
    eng_df = compute_features(
        ohlcv,
        ["rsi", "stochastic", "cci", "adx", "mom", "macd", "willr", "ultosc", "natr"],
        timestamp_col="timestamp",
        assume_sorted=True,
        calendar=None,
    )
    if not isinstance(eng_df, pl.DataFrame):
        raise TypeError(f"Expected Polars DataFrame from ml4t-engineer, got {type(eng_df)!r}")

    atr_df = sub.select(atr_polars("h", "l", "c", period=10).cast(pl.Float64).alias("_atr10"))
    close_arr = sub["c"].to_numpy().astype(np.float64, copy=False)
    ma_cols = {
        f"_ema{p}": pl.Series(f"_ema{p}", np.asarray(ema(close_arr, period=p), dtype=np.float64))
        for p in (10, 20, 50)
    } | {
        f"_sma{p}": pl.Series(f"_sma{p}", np.asarray(sma(close_arr, period=p), dtype=np.float64))
        for p in (10, 20, 50)
    }

    same_day_10 = sub["day"] == sub["day"].shift(10).fill_null("__none__")
    same_day_20 = sub["day"] == sub["day"].shift(20).fill_null("__none__")
    joined = sub.with_columns(*ma_cols.values()).with_columns(
        eng_df["rsi"].cast(pl.Float64).fill_nan(50.0).fill_null(50.0).alias("_rsi"),
        eng_df["stochastic"].cast(pl.Float64).fill_nan(50.0).fill_null(50.0).alias("_stoch"),
        eng_df["cci"].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).alias("_cci"),
        eng_df["adx"].cast(pl.Float64).fill_nan(20.0).fill_null(20.0).alias("_adx"),
        pl.when(same_day_10)
        .then(eng_df["mom"].cast(pl.Float64))
        .otherwise(0.0)
        .fill_nan(0.0)
        .fill_null(0.0)
        .alias("_mom"),
        eng_df["macd"].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).alias("_macd"),
        eng_df["willr"].cast(pl.Float64).fill_nan(-50.0).fill_null(-50.0).alias("_willr"),
        eng_df["ultosc"].cast(pl.Float64).fill_nan(50.0).fill_null(50.0).alias("_ult"),
        eng_df["natr"].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).alias("ml4t_natr"),
        atr_df["_atr10"].fill_nan(0.0).fill_null(0.0).alias("_atr10"),
        *(c(name).fill_nan(c("c")).fill_null(c("c")).alias(name) for name in ma_cols),
    )

    osc_votes = [
        pl.when(c("_rsi") < 35.0).then(1.0).when(c("_rsi") > 65.0).then(-1.0).otherwise(0.0),
        pl.when(c("_stoch") < 25.0).then(1.0).when(c("_stoch") > 75.0).then(-1.0).otherwise(0.0),
        pl.when(c("_cci") < -100.0).then(1.0).when(c("_cci") > 100.0).then(-1.0).otherwise(0.0),
        pl.when(c("_willr") < -80.0).then(1.0).when(c("_willr") > -20.0).then(-1.0).otherwise(0.0),
        pl.when(c("_ult") > 55.0).then(1.0).when(c("_ult") < 45.0).then(-1.0).otherwise(0.0),
        pl.when(c("_mom") > 0.0).then(1.0).when(c("_mom") < 0.0).then(-1.0).otherwise(0.0),
        pl.when(c("_macd") > 0.0).then(1.0).when(c("_macd") < 0.0).then(-1.0).otherwise(0.0),
    ]
    ma_votes = [
        pl.when(same_day_10 & (c("c") > c(col)))
        .then(1.0)
        .when(same_day_10 & (c("c") < c(col)))
        .then(-1.0)
        .otherwise(0.0)
        for col in ("_ema10", "_sma10")
    ] + [
        pl.when(same_day_20 & (c("c") > c(col)))
        .then(1.0)
        .when(same_day_20 & (c("c") < c(col)))
        .then(-1.0)
        .otherwise(0.0)
        for col in ("_ema20", "_sma20", "_ema50", "_sma50")
    ]
    st_dir = _causal_supertrend_by_day(
        joined["h"].to_numpy(),
        joined["l"].to_numpy(),
        joined["c"].to_numpy(),
        joined["_atr10"].to_numpy(),
        joined["day"].to_numpy(),
    )
    return (
        joined.with_columns(
            pl.mean_horizontal(*osc_votes).alias("tv_rating_osc"),
            pl.mean_horizontal(*ma_votes).alias("tv_rating_ma"),
            pl.Series("supertrend_dir", st_dir, dtype=pl.Int8),
        )
        .with_columns(
            (0.5 * (c("tv_rating_osc") + c("tv_rating_ma"))).alias("tv_rating_all"),
            (c("c") > c("_ema10")).alias("above_ema_fast"),
            (c("_ema10") > c("_ema20")).alias("ema_bull_stack"),
        )
        .drop(
            "_rsi",
            "_stoch",
            "_cci",
            "_adx",
            "_mom",
            "_macd",
            "_willr",
            "_ult",
            "_atr10",
            "_ema10",
            "_ema20",
            "_ema50",
            "_sma10",
            "_sma20",
            "_sma50",
        )
    )


def features(raw: pl.DataFrame, *, daily_ctx: pl.DataFrame | None = None) -> pl.DataFrame:
    """Compute strictly causal full-RTH upstream TV/Nautilus parity indicators."""
    c = pl.col
    grp = ["symbol", "day"]
    ctx = daily_ctx if daily_ctx is not None else h122._compute_prior_daily_context(raw)
    base = h119.features(raw).sort(["symbol", "day", "ts"]).join(ctx, on=grp, how="left")

    base = base.with_columns(
        c("o").first().over(grp).alias("_day_open"),
        c("prev_1d_ret").fill_null(0.0),
        c("prev_1h_ret").fill_null(0.0),
        c("bm_1d_ret").fill_null(0.0),
        c("v").cum_sum().over(grp).alias("_cum_vol"),
        (((c("h") + c("l") + c("c")) / 3.0) ** 2 * c("v")).cum_sum().over(grp).alias("_pv2"),
        c("v").rolling_mean(3, min_samples=1).over(grp).alias("_v3"),
        c("v").shift(3).rolling_mean(12, min_samples=1).over(grp).alias("_v12"),
    )

    # Causal RVOL@Time: compare cum_vol vs strictly prior 20 sessions at same ET minute
    base = (
        base.sort(["symbol", "minute", "day"])
        .with_columns(
            c("_cum_vol")
            .shift(1)
            .rolling_mean(20, min_samples=3)
            .over(["symbol", "minute"])
            .alias("_tod_base_vol")
        )
        .sort(["symbol", "day", "ts"])
        .with_columns(
            pl.when(c("_tod_base_vol").is_not_null() & (c("_tod_base_vol") > 0.0))
            .then(c("_cum_vol") / c("_tod_base_vol"))
            .otherwise(c("rvol").fill_null(1.0))
            .clip(0.0, 25.0)
            .alias("rvol_at_time"),
            pl.when(c("_v12").is_not_null() & (c("_v12") > 0.0))
            .then(c("_v3") / c("_v12"))
            .otherwise(1.0)
            .clip(0.0, 25.0)
            .alias("vbr_3_12"),
            (c("pv") / pl.max_horizontal(c("_cum_vol"), pl.lit(1e-6))).alias("vwap"),
        )
        .with_columns(
            ((c("_pv2") / pl.max_horizontal(c("_cum_vol"), pl.lit(1e-6))) - (c("vwap") ** 2))
            .clip(lower_bound=0.0)
            .sqrt()
            .alias("vwap_stdev"),
            pl.when(c("ts") - c("ts").shift(5).over(grp) == 5 * MINUTE)
            .then(c("c") / c("c").shift(5).over(grp) - 1.0)
            .otherwise(c("c") / c("_day_open") - 1.0)
            .fill_nan(0.0)
            .fill_null(0.0)
            .alias("ret_5m"),
            pl.when(c("ts") - c("ts").shift(15).over(grp) == 15 * MINUTE)
            .then(c("c") / c("c").shift(15).over(grp) - 1.0)
            .otherwise(c("c") / c("_day_open") - 1.0)
            .fill_nan(0.0)
            .fill_null(0.0)
            .alias("ret_15m"),
            (
                pl.when(c("ts") - c("ts").shift(60).over(grp) == 60 * MINUTE)
                .then(c("c") / c("c").shift(60).over(grp) - 1.0)
                .when(c("prev_1d_close").is_not_null() & (c("prev_1d_close") > 0))
                .then(c("c") / c("prev_1d_close") - 1.0)
                .otherwise(c("c") / c("_day_open") - 1.0)
                + 0.25 * c("prev_1h_ret")
            )
            .fill_nan(0.0)
            .fill_null(0.0)
            .alias("ret_1h_eff"),
        )
        .with_columns(
            (
                (c("c") - c("vwap"))
                / pl.max_horizontal(c("vwap_stdev"), c("c") * 0.001, pl.lit(1e-6))
            ).alias("vwap_z"),
            ((c("c") > c("vwap")) & (c("c").shift(1).over(grp) <= c("vwap").shift(1).over(grp)))
            .fill_null(False)
            .alias("vwap_cross_up"),
            ((c("c") < c("vwap")) & (c("c").shift(1).over(grp) >= c("vwap").shift(1).over(grp)))
            .fill_null(False)
            .alias("vwap_cross_dn"),
        )
    )

    # Causal benchmark MTF aggregation (1m, 5m, 15m) over full RTH bars
    bm_raw = (
        raw.filter(c("symbol").is_in(BMS))
        .sort(["symbol", "day", "ts"])
        .with_columns(c("o").first().over(grp).alias("_bm_open"))
        .with_columns(
            pl.when(c("ts") - c("ts").shift(3).over(grp) == 3 * MINUTE)
            .then(c("c") / c("c").shift(3).over(grp) - 1.0)
            .otherwise(None)
            .alias("_bm_1m"),
            pl.when(c("ts") - c("ts").shift(5).over(grp) == 5 * MINUTE)
            .then(c("c") / c("c").shift(5).over(grp) - 1.0)
            .otherwise(c("c") / c("_bm_open") - 1.0)
            .alias("_bm_5m"),
            pl.when(c("ts") - c("ts").shift(15).over(grp) == 15 * MINUTE)
            .then(c("c") / c("c").shift(15).over(grp) - 1.0)
            .otherwise(c("c") / c("_bm_open") - 1.0)
            .alias("_bm_15m"),
        )
    )
    x = base.sort(["day", "ts", "symbol"])
    bm_1m_cols: list[str] = []
    bm_5m_cols: list[str] = []
    bm_15m_cols: list[str] = []
    for b in BMS:
        c1, c5, c15 = f"bm1m_{b}", f"bm5m_{b}", f"bm15m_{b}"
        bm_1m_cols.append(c1)
        bm_5m_cols.append(c5)
        bm_15m_cols.append(c15)
        feed = (
            bm_raw.filter((c("symbol") == b) & c("_bm_1m").is_finite())
            .select(
                "day",
                c("ts").alias(f"_ts_mtf_{b}"),
                c("_bm_1m").alias(c1),
                c("_bm_5m").fill_nan(0.0).fill_null(0.0).alias(c5),
                c("_bm_15m").fill_nan(0.0).fill_null(0.0).alias(c15),
            )
            .sort(["day", f"_ts_mtf_{b}"])
        )
        x = (
            x.join_asof(
                feed,
                left_on="ts",
                right_on=f"_ts_mtf_{b}",
                by="day",
                strategy="backward",
                check_sortedness=False,
            )
            .with_columns(
                *(
                    pl.when((c("ts") - c(f"_ts_mtf_{b}") <= 2 * MINUTE) & c(col).is_finite())
                    .then(c(col))
                    .otherwise(0.0)
                    .alias(col)
                    for col in (c1, c5, c15)
                )
            )
            .drop(f"_ts_mtf_{b}")
        )

    sym_frames = [
        _compute_ml4t_tv_consensus(x.filter(c("symbol") == sym).sort(["day", "ts"]))
        for sym in sorted(x["symbol"].unique().to_list())
    ]
    enriched = pl.concat(sym_frames).sort(["symbol", "day", "ts"])

    long_votes = [
        (pl.mean_horizontal(*(c(col) for col in bm_1m_cols)) > 0).cast(pl.Float64),
        (pl.mean_horizontal(*(c(col) for col in bm_5m_cols)) > 0).cast(pl.Float64),
        (pl.mean_horizontal(*(c(col) for col in bm_15m_cols)) > 0).cast(pl.Float64),
        (c("ret_1h_eff") > 0).cast(pl.Float64),
        (c("bm_1d_ret") >= 0).cast(pl.Float64),
    ]
    short_votes = [
        (pl.mean_horizontal(*(c(col) for col in bm_1m_cols)) < 0).cast(pl.Float64),
        (pl.mean_horizontal(*(c(col) for col in bm_5m_cols)) < 0).cast(pl.Float64),
        (pl.mean_horizontal(*(c(col) for col in bm_15m_cols)) < 0).cast(pl.Float64),
        (c("ret_1h_eff") < 0).cast(pl.Float64),
        (c("bm_1d_ret") <= 0).cast(pl.Float64),
    ]
    return enriched.with_columns(
        pl.mean_horizontal(*long_votes).alias("mtf_long_sync"),
        pl.mean_horizontal(*short_votes).alias("mtf_short_sync"),
    )


def _compute_decisive_scores(df: pl.DataFrame) -> pl.DataFrame:
    """Compute causal directional decisive_score (0..100) without mega-cap rank bias."""
    c = pl.col
    rvol_pts = (c("rvol_at_time").clip(1.0, 25.0).log1p() * 7.5).clip(0.0, 15.0)
    vbr_pts = ((c("vbr_3_12") - 1.1) * 5.0).clip(0.0, 10.0)
    vol_pts = rvol_pts + vbr_pts

    long_mtf = (
        pl.when(c("move") >= 0.003).then(7.0).otherwise(0.0)
        + pl.when(c("ret_5m") > 0.0).then(7.0).otherwise(0.0)
        + pl.when(c("ret_15m") > 0.0).then(7.0).otherwise(0.0)
        + pl.when(c("ret_1h_eff") > 0.0).then(7.0).otherwise(0.0)
        + pl.when(c("bm_1d_ret") >= 0.0).then(7.0).otherwise(0.0)
    )
    short_mtf = (
        pl.when(c("move") <= -0.003).then(7.0).otherwise(0.0)
        + pl.when(c("ret_5m") < 0.0).then(7.0).otherwise(0.0)
        + pl.when(c("ret_15m") < 0.0).then(7.0).otherwise(0.0)
        + pl.when(c("ret_1h_eff") < 0.0).then(7.0).otherwise(0.0)
        + pl.when(c("bm_1d_ret") <= 0.0).then(7.0).otherwise(0.0)
    )
    long_tech = (
        pl.when(c("tv_rating_all") >= 0.10).then(10.0).otherwise(0.0)
        + pl.when(c("supertrend_dir") == 1).then(8.0).otherwise(0.0)
        + pl.when(c("vwap_z") > 0.0).then(7.0).otherwise(0.0)
    )
    short_tech = (
        pl.when(c("tv_rating_all") <= -0.10).then(10.0).otherwise(0.0)
        + pl.when(c("supertrend_dir") == -1).then(8.0).otherwise(0.0)
        + pl.when(c("vwap_z") < 0.0).then(7.0).otherwise(0.0)
    )
    return df.with_columns(
        (long_mtf + vol_pts + long_tech + c("mtf_long_sync") * 15.0).alias("dec_score_long"),
        (short_mtf + vol_pts + short_tech + c("mtf_short_sync") * 15.0).alias("dec_score_short"),
    )


def _evaluate_tuning_objective(
    scored_df: pl.DataFrame,
    *,
    rvol_min: float,
    tv_rating_min: float,
    decisive_min: float,
    vwap_reconcile_z: float,
) -> float:
    """Fast causal RTH proxy on tuning (<= 2025-11-10 ONLY) for pre-Holdout calibration."""
    c = pl.col
    sub = scored_df.filter(c("minute").is_between(576, 945))
    if sub.is_empty():
        return -1.0
    grp = ["symbol", "day"]
    sub = sub.with_columns(
        (c("c").shift(-10).over(grp) / c("c") - 1.0).fill_null(0.0).alias("_fwd10"),
        (c("c").shift(-20).over(grp) / c("c") - 1.0).fill_null(0.0).alias("_fwd20"),
    )
    long_c = sub.filter(
        (c("rvol_at_time") >= rvol_min)
        & (c("tv_rating_all") >= tv_rating_min)
        & (c("supertrend_dir") == 1)
        & (c("dec_score_long") >= decisive_min)
        & (c("vwap_z").is_between(0.0, vwap_reconcile_z))
        & (c("quality") == "fresh")
        & (c("regime") >= 0)
    )
    short_c = sub.filter(
        (c("rvol_at_time") >= rvol_min)
        & (c("tv_rating_all") <= -tv_rating_min)
        & (c("supertrend_dir") == -1)
        & (c("dec_score_short") >= decisive_min)
        & (c("vwap_z").is_between(-vwap_reconcile_z, 0.0))
        & (c("quality") == "fresh")
        & (c("regime") <= 0)
    )
    lr = (long_c["_fwd10"].to_numpy() - ROUNDTRIP_1X_COST) if long_c.height else np.array([])
    sr = (-short_c["_fwd10"].to_numpy() - ROUNDTRIP_1X_COST) if short_c.height else np.array([])
    both = np.r_[lr, sr]
    if both.size < 120:
        return -0.5
    mean_bps = float(np.mean(both) * 1e4)
    std_bps = float(np.std(both, ddof=1) * 1e4)
    return mean_bps / max(std_bps, 1.0) * math.sqrt(min(both.size, 1000))


def calibrate_preholdout(tuning_df: pl.DataFrame) -> dict[str, Any]:
    """Run strictly pre-Holdout Optuna TPE calibration on tuning <= 2025-11-10."""
    import optuna

    scored = _compute_decisive_scores(tuning_df)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=123))

    def _obj(trial: optuna.Trial) -> float:
        rvol_min = trial.suggest_categorical("rvol_min", [1.3, 1.5, 1.8, 2.0, 2.5])
        tv_rating_min = trial.suggest_categorical("tv_rating_min", [0.10, 0.20, 0.30])
        dec_min = trial.suggest_categorical("decisive_score_min", [70.0, 75.0, 80.0])
        vwap_z_exit = trial.suggest_categorical("vwap_reconcile_z_exit", [1.5, 2.0, 2.5])
        return _evaluate_tuning_objective(
            scored,
            rvol_min=float(rvol_min),
            tv_rating_min=float(tv_rating_min),
            decisive_min=float(dec_min),
            vwap_reconcile_z=float(vwap_z_exit),
        )

    study.optimize(_obj, n_trials=24)
    best = dict(study.best_params)
    return {
        "rvol_min": float(best["rvol_min"]),
        "tv_rating_min": float(best["tv_rating_min"]),
        "decisive_score_min": float(best["decisive_score_min"]),
        "vwap_reconcile_z_exit": float(best["vwap_reconcile_z_exit"]),
        "optuna_tuning": {
            "seed": 123,
            "n_trials": len(study.trials),
            "best_value": float(study.best_value),
            "best_params": best,
            "tuning_end_iso": opening.WINDOWS["tuning"][1],
        },
    }


def decisions(
    panel_df: pl.DataFrame, *, cfg: dict[str, Any]
) -> tuple[dict[tuple[str, str], dict], dict[str, dict[str, int]]]:
    """Build causal full-RTH A/B tapes for Primary (TV parity + VWAP reconcile) vs Control."""
    scored = _compute_decisive_scores(panel_df)
    rvol_min = float(cfg["rvol_min"])
    tv_min = float(cfg["tv_rating_min"])
    dec_min = float(cfg["decisive_score_min"])
    vwap_z_exit = float(cfg["vwap_reconcile_z_exit"])

    tapes: dict[tuple[str, str], dict] = {
        (rule, book): {sym: {} for sym in SYMBOLS} for rule in RULES for book in BOOKS
    }
    stats: dict[str, dict[str, int]] = {
        book: {
            "primary_entries": 0,
            "primary_vwap_reconcile_flattens": 0,
            "control_entries": 0,
            "disarmed_by_decisive": 0,
            "disarmed_by_rating_or_supertrend": 0,
        }
        for book in BOOKS
    }

    c = pl.col
    rows = (
        scored.filter(c("minute").is_between(576, 950) & c("natr").is_finite() & (c("natr") > 0.0))
        .sort(["symbol", "day", "ts"])
        .select(
            "symbol",
            "day",
            "ts",
            "minute",
            "move",
            "rvol",
            "rvol_at_time",
            "natr",
            "regime",
            "quality",
            "tv_rating_all",
            "supertrend_dir",
            "vwap_z",
            "vwap_cross_up",
            "vwap_cross_dn",
            "dec_score_long",
            "dec_score_short",
            "above_ema_fast",
            "ema_bull_stack",
        )
    )

    last_ctrl_key: tuple[str, str, str] | None = None
    last_prim_min: dict[tuple[str, str, str], int] = {}
    for r in rows.iter_rows(named=True):
        sym = str(r["symbol"])
        day = str(r["day"])
        ts = int(r["ts"])
        minute = int(r["minute"])
        mv = float(r["move"] or 0.0)
        rvol_base = float(r["rvol"] or 0.0)
        rvol_tod = float(r["rvol_at_time"] or 0.0)
        natr = float(r["natr"])
        reg = int(r["regime"])
        qual = str(r["quality"])
        rating = float(r["tv_rating_all"])
        st_dir = int(r["supertrend_dir"])
        vz = float(r["vwap_z"] or 0.0)
        vw_up = bool(r["vwap_cross_up"])
        vw_dn = bool(r["vwap_cross_dn"])
        d_long = float(r["dec_score_long"])
        d_short = float(r["dec_score_short"])
        above_ema = bool(r["above_ema_fast"])
        ema_stack = bool(r["ema_bull_stack"])

        # Control: legacy LOSSLESS_TIGHT_SCALP-style unfiltered entry without TV/decisive gates
        if (
            mv >= 0.003
            and rvol_base >= 1.2
            and vz > 0.0
            and above_ema
            and ema_stack
            and not (qual == "fresh" and reg == -1)
            and last_ctrl_key != (sym, day, "LONG")
        ):
            tapes[CONTROL, "LONG"][sym][ts] = (1, 0, reg if qual == "fresh" else 0, natr)
            stats["LONG"]["control_entries"] += 1
            last_ctrl_key = (sym, day, "LONG")
        elif (
            mv <= -0.003
            and rvol_base >= 1.2
            and vz < 0.0
            and not above_ema
            and not ema_stack
            and not (qual == "fresh" and reg == 1)
            and last_ctrl_key != (sym, day, "SHORT")
        ):
            tapes[CONTROL, "SHORT"][sym][ts] = (-1, 0, reg if qual == "fresh" else 0, natr)
            stats["SHORT"]["control_entries"] += 1
            last_ctrl_key = (sym, day, "SHORT")

        # Primary: strictly gated by tv_rating_all + supertrend_dir + rvol_at_time + dec_gate_ok
        cooldown_l = minute - last_prim_min.get((sym, day, "LONG"), -999) >= 5
        if rvol_tod >= rvol_min and 0.0 <= vz <= vwap_z_exit and mv >= 0.002 and cooldown_l:
            if rating < tv_min or st_dir != 1:
                stats["LONG"]["disarmed_by_rating_or_supertrend"] += 1
            elif d_long < dec_min:
                stats["LONG"]["disarmed_by_decisive"] += 1
            elif qual == "fresh" and reg >= 0:
                tapes[PRIMARY, "LONG"][sym][ts] = (1, 0, reg, natr)
                stats["LONG"]["primary_entries"] += 1
                last_prim_min[(sym, day, "LONG")] = minute

        cooldown_s = minute - last_prim_min.get((sym, day, "SHORT"), -999) >= 5
        if rvol_tod >= rvol_min and -vwap_z_exit <= vz <= 0.0 and mv <= -0.002 and cooldown_s:
            if rating > -tv_min or st_dir != -1:
                stats["SHORT"]["disarmed_by_rating_or_supertrend"] += 1
            elif d_short < dec_min:
                stats["SHORT"]["disarmed_by_decisive"] += 1
            elif qual == "fresh" and reg <= 0:
                tapes[PRIMARY, "SHORT"][sym][ts] = (-1, 0, reg, natr)
                stats["SHORT"]["primary_entries"] += 1
                last_prim_min[(sym, day, "SHORT")] = minute

        # Primary VWAP-reconcile / Supertrend fade exit signal (flattens existing positions)
        if (vw_dn or (st_dir == -1 and rating <= 0.0 and vz <= 0.15)) and ts not in tapes[
            PRIMARY, "LONG"
        ][sym]:
            tapes[PRIMARY, "LONG"][sym][ts] = (0, -1, 0, natr)
            stats["LONG"]["primary_vwap_reconcile_flattens"] += 1
        if (vw_up or (st_dir == 1 and rating >= 0.0 and vz >= -0.15)) and ts not in tapes[
            PRIMARY, "SHORT"
        ][sym]:
            tapes[PRIMARY, "SHORT"][sym][ts] = (0, 1, 0, natr)
            stats["SHORT"]["primary_vwap_reconcile_flattens"] += 1

    return tapes, stats


class H123Strategy(eng.SignalExecutionStrategy):
    """Native NautilusTrader v2 RTH strategy enforcing Rule-612 + EOD 15:54 ET flatten."""

    def bind(
        self,
        sym: str,
        book: str,
        k: float,
        tape: dict,
        *,
        use_vwap_reconcile_exit: bool,
        coordinator: opening.BookDrawdownCoordinator | None = None,
    ) -> None:
        self.sym = sym
        self.book = book
        self.k = k
        self.tape = tape
        self.use_vwap_reconcile_exit = bool(use_vwap_reconcile_exit)
        self.coordinator = coordinator
        if coordinator is not None:
            coordinator.register(self)
        self.entries: list[tuple[str, int, int]] = []
        self.trades: list[tuple[int, float, float, bool]] = []
        self.max_uncovered = 0
        self.gap_exposures = 0
        self.max_without_stop = 0
        self.vwap_reconcile_exits = 0
        self.eod_flattens = 0
        self._cutoff_day: str | None = None
        self._last_close_bar: Any = None
        self._just_submitted_flatten_cid: str | None = None

    def _flatten(self, iid, sess, ack=None):
        before = {str(o.client_order_id) for o in self._active_orders(iid)}
        res = super()._flatten(iid, sess, ack)
        for o in self._active_orders(iid):
            cid = str(o.client_order_id)
            if (
                cid not in before
                and eng.EXIT_TAG in (o.tags or ())
                and getattr(o, "order_type", None) == nm.OrderType.MARKET
            ):
                self._just_submitted_flatten_cid = cid
        return res

    def _cancel_resting_entries(self, iid: nm.InstrumentId) -> None:
        for o in self._active_orders(iid):
            if eng.EXIT_TAG not in (o.tags or ()):
                self.cancel_order(o.client_order_id)

    def _apply_signal(self, iid, sig, cl, ts, sess, pos):
        dt = eng._et_dt(ts)
        day = dt.date().isoformat()
        if dt.hour * 60 + dt.minute >= RTH_EOD_CUTOFF_MINUTE:
            self._cutoff_day = day
            self._pending_side = None
            self._reversing = False
            self._cancel_resting_entries(iid)
            if pos is not None:
                self.eod_flattens += 1
                self._flatten(iid, sess)
            return True
        if ts not in self.tape:
            return super()._apply_signal(iid, sig, cl, ts, sess, pos)
        ignition, turn, _reg, natr = self.tape[ts]
        self.current_natr = natr
        book_sign = 1 if self.book == "LONG" else -1
        desired: int | None = None
        if pos is not None:
            cur = 1 if pos.is_long else -1
            if self.use_vwap_reconcile_exit and turn == -cur:
                self.vwap_reconcile_exits += 1
                desired = 0
            return super()._apply_signal(iid, desired, cl, ts, sess, pos)
        if ignition == book_sign:
            desired = book_sign
        return super()._apply_signal(iid, desired, cl, ts, sess, pos)

    def _submit_entry(self, iid, side, ref, ts_ns, *, re: bool = False):
        dt = eng._et_dt(ts_ns)
        day = dt.date().isoformat()
        if self._cutoff_day == day or dt.hour * 60 + dt.minute >= RTH_EOD_CUTOFF_MINUTE:
            return False
        if self.coordinator is not None and not self.coordinator.check_and_latch(ts_ns):
            return False
        self.session_protection["RTH"] = opening.profile(self.current_natr, self.k)
        submitted = super()._submit_entry(iid, side, ref, ts_ns, re=re)
        if submitted:
            self.entries.append((self.sym, ts_ns, 1 if side == "LONG" else -1))
        return submitted

    def on_bar(self, bar):
        self._just_submitted_flatten_cid = None
        self._last_close_bar = bar.close
        ts_bar = int(bar.ts_event)
        dt_bar = eng._et_dt(ts_bar)
        day_bar = dt_bar.date().isoformat()
        iid = self.bar_type.instrument_id
        if dt_bar.hour * 60 + dt_bar.minute >= RTH_EOD_CUTOFF_MINUTE:
            self._cutoff_day = day_bar
            self._pending_side = None
            self._reversing = False
            self._cancel_resting_entries(iid)
        if self.coordinator is not None and not self.coordinator.check_and_latch(ts_bar):
            self._halt_triggered = True
            self._cancel_resting_entries(iid)
            if self._open_pos(iid) is not None:
                self._flatten(iid, self._sess_prof(ts_bar)[0])
        super().on_bar(bar)
        pos = self._open_pos(iid)
        if pos:
            pos_qty = float(pos.quantity.as_double())
            stop_qty = sum(
                max(0.0, float(o.quantity.as_double()) - float(o.filled_qty.as_double()))
                for o in self._active_stops(iid)
                if o.order_type in (nm.OrderType.STOP_MARKET, nm.OrderType.STOP_LIMIT)
                and o.status in opening._WORKING_EXIT_STATUSES
            )
            self.max_without_stop = max(self.max_without_stop, max(0, int(pos_qty - stop_qty)))
            exit_qty = opening._working_exit_qty(self, iid, pos)
            self.max_uncovered = max(self.max_uncovered, max(0, int(pos_qty - exit_qty)))
            if dt_bar.hour * 60 + dt_bar.minute >= RTH_EOD_CUTOFF_MINUTE + 1:
                self.gap_exposures += 1

    def on_position_closed(self, event):
        dt_ev = eng._et_dt(int(event.ts_event))
        if dt_ev.hour * 60 + dt_ev.minute >= 959:
            self.gap_exposures += 1
        super().on_position_closed(event)
        if self.coordinator is not None:
            self.coordinator.check_and_latch(int(event.ts_event))
        self.trades.append(
            (
                int(event.ts_event),
                event.realized_pnl.as_double(),
                float(event.avg_px_open) * event.peak_quantity.as_double(),
                event.entry == nm.OrderSide.SELL,
            )
        )


def replay(
    panel: opening.Panel,
    tape: dict,
    book: str,
    multiple: int,
    *,
    primary_arm: bool,
    actions: tuple = (),
    sheet: Path | None = None,
) -> dict:
    """Execute one NautilusTrader v2 full-RTH replay for an H123 arm, leg, and cost multiple."""
    cost = eng.TCA_CALIBRATED_COST_BPS_1X * multiple
    venue = "ALPACA_PAPER_1000"
    modules = sim_modules.build_us_equities_sim_modules(
        corp_actions_config=sim_modules.PitCorporateActionsConfig(
            actions=actions, as_of_date_iso=panel.days[-1]
        )
    )
    fill, lat, fee, fidelity = eng.build_sota_fill_and_latency_models(
        venue_profile=venue, cost_bps_per_side=cost, modules=modules, random_seed=123
    )
    types = {s: f"{s}.XNAS-1-MINUTE-LAST-EXTERNAL" for s in tape}
    run_id = "h123"
    cfg = BacktestRunConfig(
        id=run_id,
        venues=[
            eng.build_sota_venue_config(
                venue_profile=venue,
                cost_bps_per_side=cost,
                fill_model=fill,
                latency_model=lat,
                fee_model=fee,
                modules=modules,
            )
        ],
        data=[
            BacktestDataConfig(
                data_type=nm.NautilusDataType.Bar,
                catalog=DataCatalogConfig(path=str(panel.path), read_only=True),
                bar_types=list(types.values()),
            )
        ],
        engine=BacktestEngineConfig(
            logging=LoggerConfig(bypass_logging=True),
            run_analysis=True,
            risk_engine=eng.build_venue_risk_engine_config(venue),
        ),
        chunk_size=50_000,
        raise_exception=True,
        dispose_on_completion=False,
    )
    node = BacktestNode([cfg])
    try:
        node.build()
        strats: list[H123Strategy] = []
        coordinator = opening.BookDrawdownCoordinator()
        for ix, (sym, bt) in enumerate(types.items()):
            st = H123Strategy(
                eng.SignalExecutionConfig(
                    nm.BarType.from_str(bt),
                    strategy_id=nm.StrategyId(f"H123-{sym}"),
                    order_id_tag=f"{ix:03d}",
                    cost_bps_per_side=cost,
                    venue_profile=venue,
                    enable_native_5m_bars=False,
                    rth_entry_mode="COLLARED_LIMIT_OTO",
                    emulate_oto_stop=True,
                    enable_half_r_micro_lock=False,
                    r_lock_preset="breathing_compound",
                    enable_non_noise_fast_sell=primary_arm,
                    semi_auto_confirmed=True,
                    auto_reverse=False,
                    auto_reentry=False,
                    shortable=sym != "SOXS",
                )
            )
            st.bind(
                sym,
                book,
                1.5,
                tape[sym],
                use_vwap_reconcile_exit=primary_arm,
                coordinator=coordinator,
            )
            node.add_strategy(run_id, st)
            strats.append(st)
        (result,) = node.run()
        if sheet:
            sheet.parent.mkdir(parents=True, exist_ok=True)
            create_tearsheet(
                result,
                output_path=str(sheet),
                node=node,
                run_config_id=run_id,
                title=f"H123 {sheet.stem}",
                currency=nm.Currency.from_str("USD"),
            )
        cache = node.get_engine_cache(run_id)
        positions = list(cache.positions_open())
        borrow = next(m for m in modules if isinstance(m, sim_modules.ShortBorrowCtbRecallModule))
        fees = {(r["symbol"], r["session_date"]): float(r["fee_usd"]) for r in borrow.ctb_accruals}
        trades = []
        for st in strats:
            for ts, pnl, notional, is_short in st.trades:
                day = datetime.fromtimestamp(ts / 1e9, UTC).date().isoformat()
                net = pnl - (fees.pop((st.sym, day), 0.0) if is_short else 0.0)
                trades.append((ts, net / notional, net))
        reconciled_leftover = sum(fees.values())
        trades.sort(key=lambda r: r[0])
        by_day = dict.fromkeys(panel.days, 0.0)
        for ts, _, net in trades:
            by_day[datetime.fromtimestamp(ts / 1e9, UTC).date().isoformat()] += net
        usd = [r[2] for r in trades]
        wins = [u for u in usd if u > 0]
        losses = [u for u in usd if u < 0]
        aw = float(np.mean(wins)) if wins else None
        al = float(np.mean(losses)) if losses else None
        eof = 0
        for p in positions:
            pos_qty = int(abs(p.quantity.as_double()))
            working_qty = sum(
                int(opening._working_exit_qty(st, p.instrument_id, p))
                for st in strats
                if st.sym == str(p.instrument_id.symbol)
            )
            eof += max(0, pos_qty - working_qty)
        return {
            "trades": trades,
            "daily_pnl": by_day,
            "entries": sorted(e for st in strats for e in st.entries),
            "n_trades": len(trades),
            "bars_processed": sum(st.bars_processed for st in strats),
            "avg_winner_usd": aw,
            "avg_loser_usd": al,
            "payoff_ratio": aw / abs(al) if aw and al else None,
            "vwap_reconcile_exits": sum(st.vwap_reconcile_exits for st in strats),
            "eod_flattens": sum(st.eod_flattens for st in strats),
            "unprotected_shares_count": max(eof, *(st.max_uncovered for st in strats)),
            "max_shares_without_working_stop": max(st.max_without_stop for st in strats),
            "eof_unprotected_shares": eof,
            "open_positions_at_eof": len(positions),
            "outside_window_exposures": sum(st.gap_exposures for st in strats),
            "reconciled_carry_borrow_usd": reconciled_leftover,
            "modules": opening._extract_sim_modules_diagnostics(modules),
            "net_pnl_usd": sum(usd) - reconciled_leftover,
            "cost_bps_per_side": float(cost),
            "fidelity": fidelity,
            "max_lock_tier": max(st.max_lock_tier for st in strats),
        }
    finally:
        node.dispose()


def load_panel(split: str, dst: Path | None) -> opening.Panel:
    """Load split catalog bars across full RTH with strictly causal upstream TV parity features."""
    start, end = opening.WINDOWS[split]
    disc.assert_pre_wall_date(end)
    src = DATA / "nautilus-catalog-full-prewall"
    cal = disc.get_xnys_calendar()
    sessions = cal.sessions_in_range(start, end)
    closes = [int(cal.session_close(d).value) for d in sessions]
    days = [d.date().isoformat() for d in sessions]
    if split == "holdout" and len(days) != 233:
        raise ValueError("holdout window must cover 233 XNYS sessions")
    instruments = {str(i.id.symbol): i for i in ParquetDataCatalog(str(src)).instruments()}
    dest = ParquetDataCatalog(str(dst)) if dst is not None else None
    full_frames: list[pl.DataFrame] = []
    n_bars = 0
    close_map = pl.DataFrame({"day": days, "close_ts": closes})
    c = pl.col
    for sym in (*BMS, *SYMBOLS):
        inst = instruments[sym]
        bt = f"{inst.id}-1-MINUTE-LAST-EXTERNAL"
        df = (
            pl.scan_parquet(src / "data/bars" / bt / "*.parquet")
            .filter(
                c("ts_event").is_between(
                    datetime.fromisoformat(start).replace(tzinfo=UTC),
                    datetime.fromisoformat(end).replace(tzinfo=UTC) + timedelta(days=1),
                    closed="left",
                )
            )
            .with_columns(
                c("ts_event").cast(pl.Int64).alias("ts"),
                c("ts_event").dt.convert_time_zone("America/New_York").alias("et"),
            )
            .with_columns(
                c("et").dt.strftime("%Y-%m-%d").alias("day"),
                (c("et").dt.hour().cast(pl.Int32) * 60 + c("et").dt.minute()).alias("minute"),
            )
            .join(close_map.lazy(), on="day", how="inner")
            .filter(c("minute").is_between(571, 960) & (c("ts") <= c("close_ts")))
            .drop("close_ts")
            .sort("ts")
            .collect()
        )
        if (
            df.is_empty()
            or df["ts"].n_unique() != df.height
            or (df["ts_init"] != df["ts_event"]).any()
        ):
            raise ValueError(f"invalid close-time tape: {sym}")
        disc.assert_pre_wall_ns(int(df["ts"].max()))  # ty: ignore[invalid-argument-type]
        full_frames.append(
            df.select(
                pl.lit(sym).alias("symbol"),
                "ts",
                "minute",
                "day",
                *[
                    c(a).cast(pl.Float64).alias(b)
                    for a, b in zip(
                        ("open", "high", "low", "close", "volume"), "ohlcv", strict=True
                    )
                ],
            )
        )
        if sym in SYMBOLS and dest is not None:
            buf = io.BytesIO()
            df.select(
                "open",
                "high",
                "low",
                "close",
                "volume",
                c("ts_event").cast(pl.UInt64),
                c("ts_init").cast(pl.UInt64),
            ).write_ipc_stream(buf)
            rows = disc.BarDataWrangler(
                bt, int(inst.price_precision), 0
            ).process_record_batch_bytes(buf.getvalue())
            dest.write_instruments([inst])
            dest.write_bars(rows)
            n_bars += len(rows)
    raw_all = pl.concat(full_frames)
    daily_ctx = h122._compute_prior_daily_context(raw_all)
    return opening.Panel(dst or src, features(raw_all, daily_ctx=daily_ctx), days, n_bars)


def register():
    """Fit & freeze all pre-Holdout Optuna thresholds on tuning <= 2025-11-10."""
    tuning = load_panel("tuning", None)
    cal = calibrate_preholdout(tuning.x)
    k = ledger_k(LEDGER)
    doc = BASE | {
        "schema_version": "tier0.h123.preregistration.v1",
        "registered_at_utc": opening.now(),
        "prior_cumulative_K": k,
        "trials_planned": 4,
        "cumulative_K_if_run": k + 4,
        "universe": list(SYMBOLS),
        "benchmarks": list(BMS),
        "window_holdout": list(opening.WINDOWS["holdout"]),
        "window_tuning": list(opening.WINDOWS["tuning"]),
        **cal,
        "arms": {
            PRIMARY: {
                "upstream_tv_rating": True,
                "causal_supertrend_atr10": True,
                "causal_rvol_at_time_20d": True,
                "causal_vwap_stdev_bands": True,
                "dec_gate_ok_enforced_at_entry": True,
                "vwap_reconcile_exit": True,
                "rth_eod_cutoff_et": "15:54",
            },
            CONTROL: {
                "upstream_tv_rating": False,
                "causal_supertrend_atr10": False,
                "dec_gate_ok_enforced_at_entry": False,
                "vwap_reconcile_exit": False,
                "rth_eod_cutoff_et": "15:54",
            },
        },
        "versions": {
            pkg: version(pkg)
            for pkg in (
                "nautilus_trader",
                "hftbacktest",
                "skfolio",
                "ml4t-diagnostic",
                "ml4t-engineer",
                "optuna",
                "mlflow",
            )
        },
    }
    save_once(PREREG, doc)
    save_once(STAGE / "prereg_lock.json", {"hypothesis_id": HID, "prereg_sha256": sha(PREREG)})


def _native_job(rule, book, mult, path, days, total, tape, actions, digest):
    key = f"{rule}_{book}_{mult}x"
    print("Starting H123 native", key, flush=True)
    report = replay(
        opening.Panel(path, pl.DataFrame(), days, total),
        tape,
        book,
        mult,
        primary_arm=(rule == PRIMARY),
        actions=actions,
        sheet=SHEETS / f"nautilus_{key}.html" if rule == PRIMARY and mult == 1 else None,
    )
    if report["bars_processed"] != total or any(
        s != (1 if book == "LONG" else -1) for _sym, _ts, s in report["entries"]
    ):
        raise ValueError("incomplete native tape or wrong-book submission")
    report["prereg_sha256"] = digest
    out_path = STAGE / f"{key}.json"
    save_once(out_path, report)
    print("H123 native complete", key, report["n_trades"], flush=True)
    return out_path.name, sha(out_path)


def evaluate(workers: int):
    """Open Holdout once and seal native NautilusTrader v2 replays and hftbacktest L1 receipts."""
    digest = verify_lock()
    if workers < 1:
        raise ValueError("workers must be positive")
    prereg_doc = read(PREREG)
    save_once(STAGE / "holdout_started.json", {"prereg_sha256": digest, "utc": opening.now()})
    with tempfile.TemporaryDirectory(prefix="h123-") as tmp:
        panel = load_panel("holdout", Path(tmp))
        if set(panel.days) != set(panel.x["day"].unique()):
            raise ValueError("missing entire XNYS session")
        tapes, stats = decisions(panel.x, cfg=prereg_doc)
        raw_actions = opening.load_pit_corporate_actions(
            DATA / "prewall-lake", symbols=SYMBOLS, as_of_date_iso=opening.WALL
        )
        actions = causal_corporate_actions(raw_actions, allow_eod_close_inferred=False)
        audit = {
            "sessions": len(panel.days),
            "bars": panel.bars,
            "first": panel.days[0],
            "last": panel.days[-1],
            "gate_counts": stats,
            "eod_close_inferred_actions_filtered": len(raw_actions),
            "prereg_sha256": digest,
        }
        save_once(STAGE / "admission.json", audit)
        with (
            research.study_pool_environment(),
            ProcessPoolExecutor(
                max_workers=min(workers, 8),
                mp_context=multiprocessing.get_context("spawn"),
                initializer=research.configure_worker_thread_limits,
            ) as pool,
        ):
            jobs = [
                pool.submit(
                    _native_job,
                    r,
                    b,
                    m,
                    panel.path,
                    panel.days,
                    panel.bars,
                    tapes[r, b],
                    actions,
                    digest,
                )
                for r in RULES
                for b in BOOKS
                for m in COSTS
            ]
            hashes = dict(j.result() for j in jobs)
    for r in RULES:
        for b in BOOKS:
            for m in COSTS:
                key = f"{r}_{b}_{m}x"
                rep = read(STAGE / f"{key}.json")
                l1_rep = h119.l1(rep["entries"], m) | {"prereg_sha256": digest}
                l1_path = STAGE / f"{key}_l1.json"
                save_once(l1_path, l1_rep)
                hashes[l1_path.name] = sha(l1_path)
    save_once(
        STAGE / "native_complete.json",
        {
            "prereg_sha256": digest,
            "sha256": hashes | {"admission.json": sha(STAGE / "admission.json")},
        },
    )


def score(run, other, queue, k):
    """Score one arm/leg/cost cell via skfolio 8/3 CPCV, ml4t-diagnostic, arch SPA, and HAC."""
    if list(run["daily_pnl"]) != list(other["daily_pnl"]):
        raise ValueError("unaligned A/B sessions")
    native = [np.array([x[1] for x in r["trades"]]) for r in (run, other)]
    daily = [np.array(list(r["daily_pnl"].values())) for r in (run, other)]
    if not all(np.isfinite(x).all() for x in (*native, *daily)):
        raise ValueError("nonfinite native results")
    var = research._compute_empirical_trial_sr_variance(native)
    pbo = research._compute_cpcv_pbo(daily)
    f = research.falsify_trade_returns(native[0], n_trials_total=k, variance_trials=var, pbo=pbo)
    split_pos, n_splits = distinct_cpcv_split_positives(native[0])
    pos, n = positive_paths(native[0])
    gates = {"1_hftbacktest_l1_markout": queue["gate_1_passed"], **f["gate_checks"]}
    gates["3_cpcv_oos_positive"] &= n == 21 and n_splits == 56 and split_pos * 21 >= 16 * n_splits
    gates["4_dsr_pbo_credible"] &= var is not None
    safe = not any(
        run[key]
        for key in ("unprotected_shares_count", "open_positions_at_eof", "outside_window_exposures")
    )
    return {
        key: value for key, value in run.items() if key not in ("entries", "trades", "daily_pnl")
    } | {
        "n_trials_total": k,
        "positive_oos_paths": pos,
        "oos_paths": n,
        "positive_cpcv_splits": split_pos,
        "cpcv_splits": n_splits,
        "six_gates": gates,
        "gates_passed_count": sum(gates.values()),
        "native_trial_sr_variance": var,
        "safe": safe,
        "mean_daily_net_usd": float(daily[0].mean()),
        "beats_other": bool(daily[0].mean() > daily[1].mean()),
        "l1_markout": {k_q: v_q for k_q, v_q in queue.items() if k_q != "receipts"},
        "falsification": f,
        "submissions": len(run["entries"]),
    }


def attribution():
    """Render unmodified ml4t-diagnostic & skfolio CPCV HTML tearsheets."""
    from ml4t.diagnostic.visualization.backtest import generate_backtest_tearsheet

    SHEETS.mkdir(parents=True, exist_ok=True)
    for b in BOOKS:
        pnl = read(STAGE / f"{PRIMARY}_{b}_1x.json")["daily_pnl"]
        equity = 100000 + np.cumsum(list(pnl.values()))
        ret = np.diff(np.r_[100000.0, equity]) / np.r_[100000.0, equity[:-1]]
        generate_backtest_tearsheet(
            returns=pl.Series("return", ret),
            equity_curve=pl.DataFrame(
                {"timestamp": pl.Series(list(pnl)).str.to_date(), "equity": equity}
            ),
            template="full",
            interactive=True,
            include_statistical=False,
            title=f"H123 {b} primary daily realized equity",
            output_path=SHEETS / f"ml4t_{b}.html",
        )
    research._cpcv().plot_train_test_folds().write_html(str(SHEETS / "skfolio_cpcv.html"))


def finalize():
    """Verify sealed Holdout receipts, compute 6-gate metrics, render sheets, publish dossier."""
    lock = verify_lock()
    DOSSIER_DIR.mkdir(parents=True, exist_ok=True)
    if DOSSIER.exists() or DOSSIER.with_suffix(".json.pending").exists():
        raise FileExistsError("final or pending dossier exists")
    receipt = read(STAGE / "native_complete.json")
    expected = (
        {"admission.json"}
        | {f"{r}_{b}_{m}x.json" for r in RULES for b in BOOKS for m in COSTS}
        | {f"{r}_{b}_{m}x_l1.json" for r in RULES for b in BOOKS for m in COSTS}
    )
    if (
        receipt["prereg_sha256"] != lock
        or set(receipt["sha256"]) != expected
        or any(sha(STAGE / p) != h for p, h in receipt["sha256"].items())
    ):
        raise ValueError("unsealed H123 receipts")
    runs = {
        (r, b, m): read(STAGE / f"{r}_{b}_{m}x.json") for r in RULES for b in BOOKS for m in COSTS
    }
    queues = {
        (r, b, m): read(STAGE / f"{r}_{b}_{m}x_l1.json")
        for r in RULES
        for b in BOOKS
        for m in COSTS
    }
    attribution()
    if [p.name for p in sorted(SHEETS.iterdir())] != list(EXPECTED_TEARSHEETS):
        raise ValueError("unexpected or missing H123 tearsheets")
    prereg_doc = read(PREREG)
    with LEDGER.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        prior = ledger_k(LEDGER)
        k = prior + 4
        results = {
            r: {
                b: {
                    f"{m}x": score(runs[r, b, m], runs[other, b, m], queues[r, b, m], k)
                    for m in COSTS
                }
                for b in BOOKS
            }
            for r, other in ((PRIMARY, CONTROL), (CONTROL, PRIMARY))
        }
        legs = {
            b: "PROMOTE"
            if all(
                v["safe"] and v["gates_passed_count"] == 6 and v["beats_other"]
                for v in results[PRIMARY][b].values()
            )
            else "DISCARD"
            for b in BOOKS
        }
        verdict = "PROMOTE" if all(v == "PROMOTE" for v in legs.values()) else "DISCARD"
        accounting = {"prior_cumulative_K": prior, "trials_evaluated": 4, "cumulative_K_after": k}
        d = BASE | {
            "schema_version": "tier0.h123.dossier.v1",
            "generated_at_utc": opening.now(),
            "prereg_sha256": lock,
            "verdict": verdict,
            "per_leg_verdict": legs,
            "trial_accounting": accounting,
            "tuning_calibrations": prereg_doc["optuna_tuning"],
            "calibrated_thresholds": {
                "rvol_min": prereg_doc["rvol_min"],
                "tv_rating_min": prereg_doc["tv_rating_min"],
                "decisive_score_min": prereg_doc["decisive_score_min"],
                "vwap_reconcile_z_exit": prereg_doc["vwap_reconcile_z_exit"],
            },
            "arms": results,
            "historical_short_locates_verified": False,
            "coverage": read(STAGE / "admission.json"),
            "unprotected_shares_count": max(r["unprotected_shares_count"] for r in runs.values()),
            "tearsheets": {p.name: sha(p) for p in sorted(SHEETS.iterdir())},
            "native_receipts": receipt["sha256"],
            "limitations": [
                "Full RTH replay; historical short locates are simulated, not live-confirmed.",
                "Earlier pre-wall hypotheses used these Holdout dates; not a prospective sample.",
            ],
        }
        row = (
            BASE
            | accounting
            | {
                "study_id": HID,
                "row_type": "TRIAL",
                "is_trial": True,
                "counted_in_K": True,
                "registered_hypothesis": True,
                "objective_kind": "RETURN",
                "headline_arm": PRIMARY,
                "prereg_sha256": lock,
                "prereg_path": PREREG.name,
                "per_leg_verdict": legs,
                "verdict": verdict,
                "recorded_at_utc": opening.now(),
            }
        )
        if ledger_k(LEDGER) != prior:
            raise ValueError("K drift during H123 scoring")
        stream.seek(0, os.SEEK_END)
        h122.publish(d, row, stream, DOSSIER)


def _push_xerj_h123_lesson(
    xerj_url: str, dossier: dict[str, Any], dossier_sha: str
) -> dict[str, Any]:
    """Push verified H123 lesson into XERJ tier0-compounding-lessons."""
    parsed = urllib.parse.urlparse(xerj_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Unsupported XERJ URL: {xerj_url}")
    doc_id = f"h123-{dossier['verdict'].lower()}-{dossier_sha[:12]}"
    endpoint_path = f"{parsed.path.rstrip('/')}/tier0-compounding-lessons/_doc/{doc_id}"
    payload = {
        "hypothesis_id": HID,
        "verdict": dossier["verdict"],
        "per_leg_verdict": dossier["per_leg_verdict"],
        "trial_accounting": dossier["trial_accounting"],
        "dossier_sha256": dossier_sha,
        "prereg_sha256": dossier["prereg_sha256"],
        "calibrated_thresholds": dossier["calibrated_thresholds"],
        "recorded_at_utc": dossier["generated_at_utc"],
        "summary_metrics": {
            f"{b}_{c}": {
                "n_trades": dossier["arms"][PRIMARY][b][c]["n_trades"],
                "net_pnl_usd": dossier["arms"][PRIMARY][b][c]["net_pnl_usd"],
                "gates_passed_count": dossier["arms"][PRIMARY][b][c]["gates_passed_count"],
                "unprotected_shares_count": dossier["arms"][PRIMARY][b][c][
                    "unprotected_shares_count"
                ],
            }
            for b in BOOKS
            for c in ("1x", "2x")
        },
    }
    conn_cls = (
        http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    )
    conn = conn_cls(parsed.netloc, timeout=5.0)
    try:
        conn.request(
            "PUT",
            endpoint_path,
            body=json.dumps(payload, sort_keys=True).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        raw = resp.read()
        if not (200 <= resp.status < 300):
            raise RuntimeError(f"XERJ PUT failed: {resp.status} {raw.decode('utf-8', 'replace')}")
        res = json.loads(raw.decode("utf-8"))
        return {"pushed": True, "index": "tier0-compounding-lessons", "id": res.get("_id", doc_id)}
    finally:
        conn.close()


def recover(ledger_path: Path, dest: Path) -> None:
    """Quarantine orphan .pending dossiers or finish publishing authenticated H123 dossier."""
    with ledger_path.open("r") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        rows = [r for line in stream if (r := json.loads(line)).get("hypothesis_id") == HID]
        pending = dest.with_suffix(".json.pending")
        if not rows:
            if pending.exists() and not dest.exists():
                pending.rename(dest.with_name(f"{pending.name}.orphan.{os.getpid()}"))
            raise ValueError("ledger does not authenticate H123 dossier")
        source = dest if dest.exists() else pending
        if len(rows) != 1 or rows[0].get("dossier_sha256") != sha(source):
            raise ValueError("ledger does not authenticate H123 dossier")
        if not dest.exists():
            os.link(pending, dest)
        if pending.exists():
            if sha(pending) != sha(dest):
                raise ValueError("conflicting pending H123 dossier")
            pending.unlink()


def upload_host(
    *,
    optuna_db_path: Path | None = None,
    mlflow_tracking_uri: str | None = None,
    experiment_id: str = "17",
    xerj_url: str | None = None,
) -> dict[str, Any]:
    """Idempotently record sealed H123 Optuna trials, MLflow Exp 17 run, and XERJ lesson."""
    import optuna
    from mlflow.tracking import MlflowClient

    recover(LEDGER, DOSSIER)
    lock = verify_lock()
    d = read(DOSSIER)
    digest = sha(DOSSIER)
    if d["prereg_sha256"] != lock:
        raise ValueError("unbound H123 dossier")
    forbidden_prefix = "/" + "home/sota/"
    if set(d["tearsheets"]) != set(EXPECTED_TEARSHEETS):
        raise ValueError("tearsheet manifest drift")
    for fname, exp_sha in d["tearsheets"].items():
        raw = (SHEETS / fname).read_bytes()
        if hashlib.sha256(raw).hexdigest() != exp_sha:
            raise ValueError(f"tearsheet hash drift: {fname}")
        if forbidden_prefix.encode() in raw:
            raise ValueError(f"home path leak in tearsheet: {fname}")
    for path in (DOSSIER, PREREG):
        if forbidden_prefix in path.read_text(encoding="utf-8"):
            raise ValueError(f"home path leak in manifest: {path.name}")

    db = optuna_db_path or (Path.home() / "tier0-sota-state/mlflow/optuna.db")
    if not db.is_file():
        raise FileNotFoundError(f"Optuna DB missing: {db}")
    STAGE.mkdir(parents=True, exist_ok=True)
    with (STAGE / "upload.lock").open("a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        storage = optuna.storages.RDBStorage(f"sqlite:///{db}")
        study = optuna.create_study(
            study_name=HID, storage=storage, direction="maximize", load_if_exists=True
        )
        study.set_user_attr("dossier_sha256", digest)
        study.set_user_attr("prereg_sha256", lock)
        for r in RULES:
            for b in BOOKS:
                key = f"H123.{r}.{b}"
                attrs = {
                    "h123_key": key,
                    "arm": r,
                    "leg": b,
                    "dossier_sha256": digest,
                    "prereg_sha256": lock,
                }
                value = d["arms"][r][b]["1x"]["mean_daily_net_usd"]
                existing = [t for t in study.trials if t.user_attrs.get("h123_key") == key]
                if not existing:
                    study.add_trial(optuna.trial.create_trial(value=value, user_attrs=attrs))

        resolved_mlflow_uri = resolve_mlflow_tracking_uri(explicit=mlflow_tracking_uri)
        resolved_xerj_url = resolve_xerj_url(explicit=xerj_url)
        client = MlflowClient(tracking_uri=resolved_mlflow_uri)
        if client.get_experiment(experiment_id).lifecycle_stage != "active":
            raise ValueError(f"MLflow experiment {experiment_id} unavailable")
        hits = client.search_runs([experiment_id], filter_string=f"tags.h123_digest = '{digest}'")
        run = (
            hits[0]
            if hits
            else client.create_run(
                experiment_id, tags={"h123_digest": digest, "mlflow.runName": HID}
            )
        )
        rid = run.info.run_id
        if run.data.tags.get("h123_complete") != digest:
            client.log_param(rid, "verdict", d["verdict"])
            client.log_param(rid, "prior_cumulative_K", d["trial_accounting"]["prior_cumulative_K"])
            client.log_param(rid, "cumulative_K_after", d["trial_accounting"]["cumulative_K_after"])
            for arm, books in d["arms"].items():
                for book, costs in books.items():
                    for cost, r_doc in costs.items():
                        for m_key in (
                            "n_trades",
                            "net_pnl_usd",
                            "gates_passed_count",
                            "positive_oos_paths",
                            "positive_cpcv_splits",
                            "unprotected_shares_count",
                            "vwap_reconcile_exits",
                            "eod_flattens",
                        ):
                            client.log_metric(rid, f"{arm}.{book}.{cost}.{m_key}", r_doc[m_key])
            for artifact in (DOSSIER, PREREG):
                client.log_artifact(rid, str(artifact))
            for fname in sorted(EXPECTED_TEARSHEETS):
                client.log_artifact(rid, str(SHEETS / fname), artifact_path="tearsheets")
            client.set_terminated(rid)
            client.set_tag(rid, "h123_complete", digest)

        xerj_res = _push_xerj_h123_lesson(resolved_xerj_url, d, digest)
        return {
            "optuna_study_id": study._study_id,
            "optuna_study_name": HID,
            "optuna_trials": len(study.trials),
            "mlflow_experiment_id": experiment_id,
            "mlflow_run_id": rid,
            "dossier_sha256": digest,
            "xerj": xerj_res,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["register", "evaluate", "finalize", "recover", "upload-host"]
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out = {
        "register": register,
        "evaluate": lambda: evaluate(args.workers),
        "finalize": finalize,
        "recover": lambda: recover(LEDGER, DOSSIER),
        "upload-host": upload_host,
    }[args.stage]()
    if out is not None:
        print(json.dumps(out, indent=2, sort_keys=True))
