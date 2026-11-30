"""Grand Pre-Wall Reversal, MTF Volume Breakpoint & NVDA Observational Playback Study.

Strictly enforces Tier-0 invariants:
- Immutable risk kernel (`src/tier0_sota/risk.py`) SHA-256 verified unchanged.
- Strict Causal PIT Wall (`<= 2026-10-15`, `t_close_ns = t_ns + 60s`): all calibration,
  Empirical-Bayes shrinkage, feature evaluation, and 6-gate falsification run strictly on
  pre-wall `/mnt/z/sota-data/prewall-lake/...` (`bars-1min` 2024-2026 & `bars-1min-bear-2022-2023`).
- Strictly segregated POST-WALL OBSERVATIONAL-ONLY diagnostic replay on NVDA
  (`2026-11-23`, `2026-11-24`, `2026-11-25`, `2026-11-27`) using ONLY frozen pre-wall
  thresholds (`observational_only = True`, zero parameter feedback).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import pathlib
import sys
import time
import warnings
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import numpy as np
import polars as pl
import ruptures as rpt
import stumpy
from ml4t.engineer import compute_features
from river.drift import ADWIN

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tier0_sota import conviction as conv  # noqa: E402
from tier0_sota import discovery as disc  # noqa: E402
from tier0_sota import engine as eng  # noqa: E402
from tier0_sota import research as res  # noqa: E402
from tier0_sota import risk as rk  # noqa: E402

EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
PREWALL_LAKE = pathlib.Path("/mnt/z/sota-data/prewall-lake")
POSTWALL_BARS = pathlib.Path("/mnt/z/sota-data/postwall-holdout/alpaca-sip/bars-1min")
TRIAL_LEDGER = pathlib.Path("/mnt/z/sota-data/manifests/prewall_trial_ledger.jsonl")
DEFAULT_STUDY_OUT = pathlib.Path("/mnt/z/sota-data/manifests/grand_reversal_playback_study.json")
DEFAULT_NVDA_OUT = pathlib.Path(
    "/mnt/z/sota-data/manifests/nvda_premarket_observational_diagnostic.json"
)

ROUNDTRIP_1X_COST = float(eng.TCA_CALIBRATED_COST_BPS_1X) * 2.0 / 10_000.0
ROUNDTRIP_2X_COST = ROUNDTRIP_1X_COST * 2.0

STUDY_COHORT: dict[str, tuple[str, ...]] = {
    "LIQUID_LEADER": (
        "NVDA",
        "AMD",
        "AVGO",
        "MU",
        "SOXX",
        "QQQ",
        "TSLA",
        "META",
        "AAPL",
        "SOXL",
        "SPY",
    ),
    "ACTIVE_MID_BETA": (
        "ARM",
        "SMCI",
        "MSTR",
        "RKLB",
        "ASTS",
        "IONQ",
        "RDDT",
        "ALAB",
        "NVDL",
        "TSLL",
        "CRWV",
        "NBIS",
    ),
    "SCARCE_RECENT_IPO": ("SKHY", "CBRS", "HONA", "ECHO", "VMRK", "SPCH", "SSPC", "FDXF", "VSXY"),
    "THIN_ULTRA_SCARCE": (
        "CEPL",
        "AMZG",
        "GOOL",
        "CRWX",
        "METG",
        "ALPX",
        "IQMX",
        "FXHO",
        "GSRV",
        "ZCSH",
        "HOS",
        "PSQL",
        "KRSA",
        "BRTM",
    ),
    "GENUINE_ULTRA_SCARCE_LT10D": (
        "ABOT",
        "AEAQ",
        "AUGC",
        "ACYB",
        "APXM",
        "ARLI",
        "AMRO",
        "ACHP",
        "AEMC",
        "ASEC",
    ),
    "INVERSE_AND_LEVERAGED_PROXIES": ("TQQQ", "SQQQ", "SOXS", "NVDS", "TSLQ"),
}

ALL_COHORT_SYMBOLS: tuple[str, ...] = tuple(
    dict.fromkeys(sym for syms in STUDY_COHORT.values() for sym in syms)
)
SYMBOL_TO_COHORT: dict[str, str] = {
    sym: tier for tier, syms in STUDY_COHORT.items() for sym in syms
}
BEAR_SYMBOLS: tuple[str, ...] = ("AMD", "NVDA", "QQQ", "SMCI", "SOXL", "SOXX", "TSLA", "SPY")
NVDA_POSTWALL_DATES: tuple[str, ...] = ("2026-11-23", "2026-11-24", "2026-11-25", "2026-11-27")

# Frozen pre-wall sweep grid for climax decisive reversal convergence
REVERSAL_SWEEP_GRID: tuple[dict[str, Any], ...] = (
    {
        "ext_natr": 1.5,
        "bvr": 2.5,
        "wick": 0.25,
        "req_div_or_up": False,
        "label": "S1_SOFT_1.5N_2.5V",
    },
    {
        "ext_natr": 1.5,
        "bvr": 3.0,
        "wick": 0.30,
        "req_div_or_up": True,
        "label": "S2_MOD_1.5N_3.0V_DIV",
    },
    {
        "ext_natr": 2.0,
        "bvr": 3.0,
        "wick": 0.30,
        "req_div_or_up": False,
        "label": "S3_EXT_2.0N_3.0V",
    },
    {
        "ext_natr": 2.0,
        "bvr": 3.5,
        "wick": 0.35,
        "req_div_or_up": False,
        "label": "S4_CANON_2.0N_3.5V_W35",
    },
    {
        "ext_natr": 2.0,
        "bvr": 3.5,
        "wick": 0.35,
        "req_div_or_up": True,
        "label": "S5_CANON_2.0N_3.5V_DIV",
    },
    {
        "ext_natr": 2.0,
        "bvr": 4.0,
        "wick": 0.35,
        "req_div_or_up": True,
        "label": "S6_FIRM_2.0N_4.0V_DIV",
    },
    {
        "ext_natr": 2.5,
        "bvr": 3.5,
        "wick": 0.35,
        "req_div_or_up": True,
        "label": "S7_DEEP_2.5N_3.5V_DIV",
    },
    {
        "ext_natr": 2.0,
        "bvr": 5.0,
        "wick": 0.40,
        "req_div_or_up": False,
        "label": "S8_CLIMAX_2.0N_5.0V",
    },
)


def _verify_risk_kernel_sha256() -> str:
    risk_path = ROOT / "src" / "tier0_sota" / "risk.py"
    digest = hashlib.sha256(risk_path.read_bytes()).hexdigest()
    if digest != EXPECTED_RISK_SHA256:
        raise RuntimeError(
            f"Risk kernel SHA-256 mismatch: expected {EXPECTED_RISK_SHA256}, got {digest}"
        )
    return digest


def _read_prior_ledger_k() -> int:
    if not TRIAL_LEDGER.is_file():
        return 0
    rows = [json.loads(line) for line in TRIAL_LEDGER.read_bytes().splitlines() if line.strip()]
    return max((int(r.get("cumulative_K_after") or 0) for r in rows), default=0)


def _scarcity_tier_for_days(n_days: int) -> str:
    if n_days >= 650:
        return "RICH"
    if n_days >= 100:
        return "MID"
    if n_days >= 10:
        return "SCARCE"
    return "ULTRA_SCARCE"


def _load_day_worker(args: tuple[str, tuple[str, ...]]) -> pl.DataFrame | None:
    day_dir_str, syms = args
    day_dir = pathlib.Path(day_dir_str)
    day_date = disc.assert_pre_wall_date(day_dir.name)
    _ = day_date
    lf = pl.scan_parquet(str(day_dir / "*.parquet")).filter(pl.col("symbol").is_in(list(syms)))
    df = lf.select(["symbol", "t_ns", "o", "h", "l", "c", "v", "n", "vw"]).collect()
    if df.height == 0:
        return None
    return disc.validate_causal_bars(df, validate=False)


def load_prewall_dataset(
    bars_root: pathlib.Path,
    symbols: Sequence[str],
    *,
    max_workers: int = 12,
) -> tuple[pl.DataFrame, int]:
    """Load pre-wall 1m bars strictly <= 2026-10-15 with t_close_ns = t_ns + 60s."""
    day_dirs = sorted(
        d
        for d in bars_root.iterdir()
        if d.is_dir() and disc.parse_iso_date(d.name) <= disc.DISCOVERY_WALL_DATE
    )
    sym_tuple = tuple(sorted({s.upper() for s in symbols}))
    tasks = [(str(d), sym_tuple) for d in day_dirs]
    parts: list[pl.DataFrame] = []
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max(1, max_workers), mp_context=mp_ctx) as pool:
        for res_df in pool.map(_load_day_worker, tasks, chunksize=8):
            if res_df is not None and res_df.height > 0:
                parts.append(res_df)
    if not parts:
        raise RuntimeError(f"No pre-wall bars loaded from {bars_root}")
    combined = pl.concat(parts, how="vertical")
    max_close_ns = int(combined.select(pl.col("t_close_ns").max()).item())
    disc.assert_pre_wall_ns(max_close_ns)
    return combined, len(day_dirs)


def _compute_causal_swing_avwap(
    days: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    tps: np.ndarray,
    vols: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly backward-looking session-reset high-anchored & low-anchored AVWAP."""
    n = int(len(tps))
    avwap_hi = np.empty(n, dtype=np.float64)
    avwap_lo = np.empty(n, dtype=np.float64)
    prev_day: Any = None
    run_hi = -math.inf
    run_lo = math.inf
    hi_pv = 0.0
    hi_v = 0.0
    lo_pv = 0.0
    lo_v = 0.0

    for i in range(n):
        d = days[i]
        h_i = float(highs[i])
        l_i = float(lows[i])
        tp_i = float(tps[i])
        v_i = max(0.0, float(vols[i]))
        if d != prev_day:
            prev_day = d
            run_hi = h_i
            run_lo = l_i
            hi_pv, hi_v = tp_i * v_i, v_i
            lo_pv, lo_v = tp_i * v_i, v_i
        else:
            if h_i >= run_hi:
                run_hi = h_i
                hi_pv, hi_v = tp_i * v_i, v_i
            else:
                hi_pv += tp_i * v_i
                hi_v += v_i
            if l_i <= run_lo:
                run_lo = l_i
                lo_pv, lo_v = tp_i * v_i, v_i
            else:
                lo_pv += tp_i * v_i
                lo_v += v_i
        avwap_hi[i] = (hi_pv / hi_v) if hi_v > 0.0 else tp_i
        avwap_lo[i] = (lo_pv / lo_v) if lo_v > 0.0 else tp_i
    return avwap_hi, avwap_lo


def compute_symbol_causal_features(
    sym_df: pl.DataFrame,
    *,
    symbol: str,
    prior_close_seed: float | None = None,
    enforce_prewall: bool = True,
) -> tuple[pl.DataFrame, int, float]:
    """Compute causal MTF (1m/5m/15m/1h/1D), VWAP/AVWAP, ml4t-engineer, ADWIN & CLV features."""
    c = pl.col
    df = sym_df.sort("t_ns").unique(subset=["t_ns"], keep="last", maintain_order=True)
    if "t_close_ns" not in df.columns:
        df = df.with_columns(
            (c("t_ns") + pl.lit(disc.BAR_DURATION_NS, dtype=pl.Int64)).alias("t_close_ns")
        )
    if enforce_prewall:
        max_close = int(df.select(c("t_close_ns").max()).item())
        disc.assert_pre_wall_ns(max_close)

    # Always cast dt.hour() / dt.minute() to Int32 to prevent Polars Int8 overflow!
    et_expr = (
        pl.from_epoch("t_ns", time_unit="ns")
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone("America/New_York")
    )
    df = df.with_columns(
        et_expr.alias("ts_ny"),
        et_expr.dt.date().alias("ny_day"),
        (
            et_expr.dt.hour().cast(pl.Int32) * 60 + et_expr.dt.minute().cast(pl.Int32)
        ).alias("minute_et"),
        (
            et_expr.dt.hour().cast(pl.Int32) * 60 + et_expr.dt.minute().cast(pl.Int32) + 1
        ).alias("close_m"),
    )
    day_rth_close = {
        d: disc.xnys_rth_close_minute_et(d)
        for d in df["ny_day"].unique().to_list()
        if d is not None
    }
    df = df.with_columns(
        c("ny_day")
        .replace_strict(day_rth_close, default=960, return_dtype=pl.Int32)
        .alias("rth_close_m")
    ).with_columns(
        pl.when((c("close_m") >= 241) & (c("close_m") <= 570))
        .then(pl.lit("PRE_MARKET"))
        .when((c("close_m") >= 571) & (c("close_m") <= c("rth_close_m")))
        .then(pl.lit("RTH"))
        .when((c("close_m") > c("rth_close_m")) & (c("close_m") <= 1200))
        .then(pl.lit("AFTER_HOURS"))
        .otherwise(pl.lit("OVERNIGHT"))
        .alias("sess")
    )

    # Causal MTF resampling (5m / 15m / 1h / 1D) with completed bucket close timestamps
    max_obs_close_ns = int(df.select(c("t_close_ns").max()).item())
    out = df.sort("t_close_ns").with_columns(
        c("c").ewm_mean(span=5, adjust=False).alias("ema5_1m"),
        c("c").ewm_mean(span=13, adjust=False).alias("ema13_1m"),
    )
    avail_flags: list[bool] = [df.height >= 1]
    avail_cols: list[pl.Expr] = [pl.lit(1, dtype=pl.Int32)]

    for lbl, every, dur_ns in (
        ("5m", "5m", 300_000_000_000),
        ("15m", "15m", 900_000_000_000),
        ("1h", "1h", 3_600_000_000_000),
    ):
        iv = (
            df.sort("ts_ny")
            .group_by_dynamic("ts_ny", every=every, closed="left", label="left")
            .agg(
                c("ny_day").first().alias(f"iv_day_{lbl}"),
                c("o").first().alias(f"o_{lbl}"),
                c("c").last().alias(f"c_{lbl}"),
            )
            .with_columns(
                (c("ts_ny").dt.epoch("ns") + pl.lit(dur_ns, dtype=pl.Int64)).alias(
                    f"iv_close_ns_{lbl}"
                )
            )
            .filter(c(f"iv_close_ns_{lbl}") <= max_obs_close_ns)
            .sort(f"iv_close_ns_{lbl}")
            .with_columns(
                c(f"c_{lbl}").ewm_mean(span=5, adjust=False).alias(f"ema5_{lbl}"),
            )
            .select(
                f"iv_close_ns_{lbl}",
                f"iv_day_{lbl}",
                f"o_{lbl}",
                f"c_{lbl}",
                f"ema5_{lbl}",
            )
        )
        avail_flags.append(iv.height >= 1)
        if iv.height > 0:
            out = out.join_asof(
                iv, left_on="t_close_ns", right_on=f"iv_close_ns_{lbl}", strategy="backward"
            )
        else:
            out = out.with_columns(
                pl.lit(None, dtype=pl.Int64).alias(f"iv_close_ns_{lbl}"),
                pl.lit(None, dtype=pl.Date).alias(f"iv_day_{lbl}"),
                pl.lit(None, dtype=pl.Float64).alias(f"o_{lbl}"),
                pl.lit(None, dtype=pl.Float64).alias(f"c_{lbl}"),
                pl.lit(None, dtype=pl.Float64).alias(f"ema5_{lbl}"),
            )
        avail_cols.append(
            (c(f"iv_close_ns_{lbl}").is_not_null() & (c(f"iv_day_{lbl}") == c("ny_day"))).cast(
                pl.Int32
            )
        )

    max_day = df.select(c("ny_day").max()).item()
    iv_1d = (
        df.sort("ts_ny")
        .group_by_dynamic("ts_ny", every="1d", closed="left", label="left")
        .agg(
            c("ny_day").first().alias("iv_day_1D"),
            c("c").last().alias("c_1D"),
            c("v").sum().alias("v_1D"),
            c("t_close_ns").max().alias("iv_close_ns_1D"),
            c("close_m").max().alias("_max_cm_1D"),
            c("rth_close_m").max().alias("_rth_cm_1D"),
        )
        .filter((c("iv_day_1D") < max_day) | (c("_max_cm_1D") >= c("_rth_cm_1D")))
        .sort("iv_close_ns_1D")
        .with_columns(c("v_1D").rolling_mean(20, min_samples=1).alias("mean_20d_vol_1D"))
        .select("iv_close_ns_1D", "iv_day_1D", "c_1D", "mean_20d_vol_1D")
    )
    avail_flags.append(iv_1d.height >= 1)
    if iv_1d.height > 0:
        out = out.join_asof(
            iv_1d,
            left_on="t_close_ns",
            right_on="iv_close_ns_1D",
            strategy="backward",
            allow_exact_matches=False,
        )
    else:
        out = out.with_columns(
            pl.lit(None, dtype=pl.Int64).alias("iv_close_ns_1D"),
            pl.lit(None, dtype=pl.Date).alias("iv_day_1D"),
            pl.lit(None, dtype=pl.Float64).alias("c_1D"),
            pl.lit(None, dtype=pl.Float64).alias("mean_20d_vol_1D"),
        )
    avail_cols.append(c("iv_close_ns_1D").is_not_null().cast(pl.Int32))
    out = out.with_columns(pl.sum_horizontal(avail_cols).alias("sess_intervals_avail"))
    iv_count = sum(1 for f in avail_flags if f)
    sess_med_raw = out.select(c("sess_intervals_avail").median()).item()
    sess_med = float(sess_med_raw) if sess_med_raw is not None else float(iv_count)

    # Prior RTH close per day (strictly prior session)
    rth_closes = (
        out.filter(c("sess") == "RTH")
        .group_by("ny_day")
        .agg(c("c").last().alias("_rth_c"), c("v").sum().alias("_day_v"))
        .sort("ny_day")
        .with_columns(
            c("_rth_c").shift(1).alias("prior_rth_close"),
            c("_day_v").shift(1).rolling_mean(20, min_samples=1).alias("mean_20d_vol"),
        )
        .select("ny_day", "prior_rth_close", "mean_20d_vol")
    )
    out = out.join(rth_closes, on="ny_day", how="left")
    if prior_close_seed is not None:
        out = out.with_columns(
            pl.when(c("prior_rth_close").is_null())
            .then(pl.lit(float(prior_close_seed)))
            .otherwise(c("prior_rth_close"))
            .alias("prior_rth_close")
        )

    # ml4t-engineer vectorized features (roc, rsi, natr)
    ohlcv = out.select(
        pl.from_epoch("t_close_ns", time_unit="ns").alias("timestamp"),
        c("o").cast(pl.Float64).alias("open"),
        c("h").cast(pl.Float64).alias("high"),
        c("l").cast(pl.Float64).alias("low"),
        c("c").cast(pl.Float64).alias("close"),
        c("v").cast(pl.Float64).alias("volume"),
    )
    if out.height >= 16:
        ml4t_df = compute_features(
            ohlcv,
            ["roc", "rsi", "natr"],
            timestamp_col="timestamp",
            assume_sorted=True,
            calendar=None,
        )
        if not isinstance(ml4t_df, pl.DataFrame):
            raise TypeError(f"Expected Polars DataFrame from ml4t-engineer, got {type(ml4t_df)!r}")
        out = out.with_columns(
            ml4t_df["roc"].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).alias("ml4t_roc"),
            ml4t_df["rsi"].cast(pl.Float64).fill_nan(50.0).fill_null(50.0).alias("ml4t_rsi"),
            ml4t_df["natr"].cast(pl.Float64).fill_nan(0.5).fill_null(0.5).alias("ml4t_natr"),
        )
    else:
        out = out.with_columns(
            pl.lit(0.0).alias("ml4t_roc"),
            pl.lit(50.0).alias("ml4t_rsi"),
            pl.lit(0.5).alias("ml4t_natr"),
        )

    # Causal volume, VWAP, wick rejection, CLV/CVD divergence & MTF alignment
    tp = (c("h") + c("l") + c("c")) / 3.0
    rng = (c("h") - c("l")).clip(lower_bound=1e-9)
    prev_c = c("c").shift(1).fill_null(c("o"))
    tr = pl.max_horizontal(c("h") - c("l"), (c("h") - prev_c).abs(), (c("l") - prev_c).abs())
    expected_frac = disc.tod_expected_volume_fraction_expr(c("close_m"), c("sess"), rth_close_m=960)
    clv_expr = ((c("c") - c("l")) - (c("h") - c("c"))) / rng

    out = out.sort("t_ns").with_columns(
        tp.alias("_tp"),
        c("v").cum_sum().over("ny_day").alias("_day_cum_v"),
        (tp * c("v")).cum_sum().over("ny_day").alias("_day_cum_pv"),
        c("o").first().over("ny_day").alias("day_open"),
        c("v").shift(1).rolling_mean(15, min_samples=1).over("ny_day").alias("_v_mean15_prior"),
        c("v").shift(1).rolling_mean(20, min_samples=1).alias("_v_mean20_prior"),
        c("v").shift(1).rolling_std(20, min_samples=2).alias("_v_std20_prior"),
        tr.rolling_mean(14, min_samples=1).alias("_atr14"),
        ((c("h") - pl.max_horizontal("o", "c")) / rng).alias("upper_wick_ratio"),
        ((pl.min_horizontal("o", "c") - c("l")) / rng).alias("lower_wick_ratio"),
        clv_expr.alias("clv"),
        (clv_expr * c("v")).cum_sum().over("ny_day").alias("cvd"),
        c("h").shift(1).rolling_max(15, min_samples=1).over("ny_day").alias("_prior_h15"),
        c("l").shift(1).rolling_min(15, min_samples=1).over("ny_day").alias("_prior_l15"),
        (c("c") / prev_c.clip(lower_bound=1e-6) - 1.0).fill_null(0.0).alias("bar_ret"),
    )
    out = out.with_columns(
        c("cvd").shift(1).rolling_max(15, min_samples=1).over("ny_day").alias("_prior_cvd_max15"),
        c("cvd").shift(1).rolling_min(15, min_samples=1).over("ny_day").alias("_prior_cvd_min15"),
        pl.when(c("_day_cum_v") > 0.0)
        .then(c("_day_cum_pv") / c("_day_cum_v"))
        .otherwise(c("c"))
        .alias("vwap"),
        pl.when(c("_v_mean15_prior").is_not_null() & (c("_v_mean15_prior") > 0.0))
        .then(c("v") / c("_v_mean15_prior"))
        .when(c("_v_mean20_prior").is_not_null() & (c("_v_mean20_prior") > 0.0))
        .then(c("v") / c("_v_mean20_prior"))
        .otherwise(1.0)
        .alias("bar_vol_ratio"),
        pl.when(c("_v_std20_prior").is_not_null() & (c("_v_std20_prior") > 1e-6))
        .then((c("v") - c("_v_mean20_prior")) / c("_v_std20_prior"))
        .otherwise(0.0)
        .alias("vol_zscore"),
        pl.when(
            (c("_day_cum_v") > 0.0)
            & c("mean_20d_vol").is_not_null()
            & (c("mean_20d_vol") > 0.0)
            & (c("sess") != "CLOSED")
        )
        .then((c("_day_cum_v") / c("mean_20d_vol")) / expected_frac)
        .otherwise(0.0)
        .alias("tod_rvol"),
        pl.when(c("ml4t_natr") > 0.01)
        .then(c("ml4t_natr") / 100.0)
        .otherwise((c("_atr14") / c("c").clip(lower_bound=1e-6)).clip(lower_bound=1e-4))
        .alias("natr_frac"),
    )

    ref_px = pl.coalesce(["prior_rth_close", "day_open"])
    out = out.with_columns(
        ((c("c") / ref_px.clip(lower_bound=1e-6) - 1.0) * 100.0).alias("move_from_open_pct"),
        ((c("c") - c("vwap")) / c("vwap").clip(lower_bound=1e-6)).alias("vwap_dist_pct"),
        (
            ((c("c") - c("vwap")).abs() / c("vwap").clip(lower_bound=1e-6))
            / c("natr_frac").clip(lower_bound=1e-4)
        ).alias("vwap_dist_natr"),
        (
            (c("h") >= c("_prior_h15"))
            & ((c("clv") < -0.10) | (c("cvd") < c("_prior_cvd_max15")))
        ).fill_null(False).alias("bearish_clv_div"),
        (
            (c("l") <= c("_prior_l15"))
            & ((c("clv") > 0.10) | (c("cvd") > c("_prior_cvd_min15")))
        ).fill_null(False).alias("bullish_clv_div"),
    )

    # MTF alignment votes (1m / 5m / 15m / 1h) in direction of move_from_open_pct
    dir_sign = pl.when(c("move_from_open_pct") >= 0.0).then(1.0).otherwise(-1.0)
    m1 = ((c("c") >= c("ema5_1m")) & (dir_sign > 0)) | ((c("c") <= c("ema5_1m")) & (dir_sign < 0))
    mtf_votes: list[pl.Expr] = [m1.cast(pl.Int32)]
    for lbl in ("5m", "15m", "1h"):
        valid = c(f"c_{lbl}").is_not_null() & c(f"ema5_{lbl}").is_not_null()
        aligned = valid & (
            ((c(f"c_{lbl}") >= c(f"ema5_{lbl}")) & (dir_sign > 0))
            | ((c(f"c_{lbl}") <= c(f"ema5_{lbl}")) & (dir_sign < 0))
        )
        mtf_votes.append(aligned.cast(pl.Int32))
    out = out.with_columns(pl.sum_horizontal(mtf_votes).alias("mtf_1m_1h"))

    # Causal Swing-Anchored AVWAP & River ADWIN drift
    days_np = out["ny_day"].to_numpy()
    hi_np = out["h"].to_numpy().astype(float)
    lo_np = out["l"].to_numpy().astype(float)
    tp_np = out["_tp"].to_numpy().astype(float)
    vol_np = out["v"].to_numpy().astype(float)
    av_hi, av_lo = _compute_causal_swing_avwap(days_np, hi_np, lo_np, tp_np, vol_np)

    rets_list = out["bar_ret"].to_numpy().astype(float).tolist()
    adwin = ADWIN(delta=0.01)
    adwin_flags: list[bool] = []
    for rv in rets_list:
        adwin.update(abs(float(rv)))
        adwin_flags.append(bool(adwin.drift_detected))

    out = out.with_columns(
        pl.Series("avwap_hi", av_hi, dtype=pl.Float64),
        pl.Series("avwap_lo", av_lo, dtype=pl.Float64),
        pl.Series("adwin_drift", adwin_flags, dtype=pl.Boolean),
        pl.lit(symbol.upper()).alias("symbol"),
    )
    return out, iv_count, sess_med


def _simulate_ignition_forward(
    *,
    start_idx: int,
    end_idx_excl: int,
    entry_px: float,
    side_sign: int,
    stop_pct: float,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    vwaps: np.ndarray,
    t_close_ns: np.ndarray,
) -> dict[str, Any]:
    risk_px = max(1e-6, entry_px * stop_pct)
    stop_px = entry_px * (1.0 - stop_pct) if side_sign > 0 else entry_px * (1.0 + stop_pct)
    entry_ts = int(t_close_ns[start_idx])
    max_fav_r = 0.0
    surv_30m = True
    surv_60m = True
    surv_eod = True
    vwap_rec = False
    half_vwap_rec = False
    vw0 = float(vwaps[start_idx])
    half_px = 0.5 * (entry_px + vw0)

    for j in range(start_idx + 1, end_idx_excl):
        hj = float(highs[j])
        lj = float(lows[j])
        vwj = float(vwaps[j])
        dt_min = (int(t_close_ns[j]) - entry_ts) / 60_000_000_000.0
        if side_sign > 0:
            if lj <= vwj or lj <= vw0:
                vwap_rec = True
            if lj <= half_px:
                half_vwap_rec = True
        else:
            if hj >= vwj or hj >= vw0:
                vwap_rec = True
            if hj >= half_px:
                half_vwap_rec = True

        if (side_sign > 0 and lj <= stop_px) or (side_sign < 0 and hj >= stop_px):
            surv_eod = False
            if dt_min <= 30.0:
                surv_30m = False
            if dt_min <= 60.0:
                surv_60m = False
            break
        fav_r = ((hj - entry_px) / risk_px) if side_sign > 0 else ((entry_px - lj) / risk_px)
        if fav_r > max_fav_r:
            max_fav_r = fav_r

    eod_c = float(closes[end_idx_excl - 1])
    eod_r = ((eod_c - entry_px) / risk_px) if side_sign > 0 else ((entry_px - eod_c) / risk_px)
    return {
        "mfe_r": max(0.0, max_fav_r),
        "hit_1r": max_fav_r >= 1.0,
        "hit_2r": max_fav_r >= 2.0,
        "hit_3r": max_fav_r >= 3.0,
        "surv_30m": surv_30m,
        "surv_60m": surv_60m,
        "surv_eod": surv_eod,
        "vwap_reconcile": vwap_rec,
        "half_vwap_retrace": half_vwap_rec,
        "eod_r": eod_r if surv_eod else -1.0,
    }


def _simulate_reversal_trade_lossless(
    *,
    start_idx: int,
    end_idx_excl: int,
    entry_px: float,
    rev_sign: int,
    stop_pct: float,
    vwap_at_entry: float,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    vwaps: np.ndarray,
    t_close_ns: np.ndarray,
) -> dict[str, Any]:
    """Simulate reversal entry with Rule-612 stop, 4-tier progressive trail & reconcile hits."""
    risk_px = max(1e-6, entry_px * stop_pct)
    stop_px = entry_px * (1.0 - stop_pct) if rev_sign > 0 else entry_px * (1.0 + stop_pct)
    half_target = 0.5 * (entry_px + vwap_at_entry)
    entry_ts = int(t_close_ns[start_idx])

    max_fav_r = 0.0
    surv_30m = True
    surv_60m = True
    hit_vwap = False
    hit_half_vwap = False
    exit_px = float(closes[end_idx_excl - 1])
    exit_ts = int(t_close_ns[end_idx_excl - 1])
    exit_reason = "EOD_FLATTEN"

    for j in range(start_idx + 1, end_idx_excl):
        hj = float(highs[j])
        lj = float(lows[j])
        cj = float(closes[j])
        vwj = float(vwaps[j])
        dt_min = (int(t_close_ns[j]) - entry_ts) / 60_000_000_000.0

        # Check stop hit first (conservative intrabar ordering)
        if rev_sign > 0 and lj <= stop_px:
            exit_px = stop_px
            exit_ts = int(t_close_ns[j])
            exit_reason = "STOP_OR_TRAIL"
            if dt_min <= 30.0:
                surv_30m = False
            if dt_min <= 60.0:
                surv_60m = False
            break
        if rev_sign < 0 and hj >= stop_px:
            exit_px = stop_px
            exit_ts = int(t_close_ns[j])
            exit_reason = "STOP_OR_TRAIL"
            if dt_min <= 30.0:
                surv_30m = False
            if dt_min <= 60.0:
                surv_60m = False
            break

        # Update reconcile hits & MFE
        if rev_sign > 0:
            if hj >= half_target:
                hit_half_vwap = True
            if hj >= vwap_at_entry or hj >= vwj:
                hit_vwap = True
            fav_r = (hj - entry_px) / risk_px
        else:
            if lj <= half_target:
                hit_half_vwap = True
            if lj <= vwap_at_entry or lj <= vwj:
                hit_vwap = True
            fav_r = (entry_px - lj) / risk_px

        if fav_r > max_fav_r:
            max_fav_r = fav_r

        # 4-tier lossless progressive profit-lock ratchet
        lock_r: float | None = None
        if max_fav_r >= 3.0:
            lock_r = 2.25
        elif max_fav_r >= 2.0:
            lock_r = 1.25
        elif max_fav_r >= 1.25:
            lock_r = 0.50
        elif max_fav_r >= 0.75:
            lock_r = 0.05  # BE + fee lock

        if lock_r is not None:
            cand_stop = (
                entry_px + lock_r * risk_px if rev_sign > 0 else entry_px - lock_r * risk_px
            )
            stop_px = max(stop_px, cand_stop) if rev_sign > 0 else min(stop_px, cand_stop)

        # If VWAP reconciled and trailing locked >= +0.5R, take profit if price closes past VWAP
        if (
            hit_vwap
            and max_fav_r >= 1.0
            and ((rev_sign > 0 and cj >= vwj) or (rev_sign < 0 and cj <= vwj))
        ):
            exit_px = cj
            exit_ts = int(t_close_ns[j])
            exit_reason = "VWAP_RECONCILE_TP"
            break

    raw_ret = (
        ((exit_px - entry_px) / entry_px) if rev_sign > 0 else ((entry_px - exit_px) / entry_px)
    )
    return {
        "mfe_r": max(0.0, max_fav_r),
        "hit_1r": max_fav_r >= 1.0,
        "hit_2r": max_fav_r >= 2.0,
        "hit_vwap_reconcile": hit_vwap,
        "hit_half_vwap_retrace": hit_half_vwap,
        "surv_30m": surv_30m,
        "surv_60m": surv_60m,
        "raw_ret": raw_ret,
        "ret_1x": raw_ret - ROUNDTRIP_1X_COST,
        "ret_2x": raw_ret - ROUNDTRIP_2X_COST,
        "exit_ts_ns": exit_ts,
        "exit_reason": exit_reason,
    }


def _compute_upstream_structural_flags(
    rets: np.ndarray,
    idx: int,
    *,
    window: int = 90,
) -> tuple[bool, bool, bool]:
    """Run causal stumpy matrix-profile discord, ruptures PELT & skchange on [:idx+1]."""
    start = max(0, idx - window + 1)
    seg = rets[start : idx + 1]
    n = int(seg.size)
    if n < 24 or float(np.std(seg)) <= 1e-12:
        return False, False, False

    # 1. stumpy matrix profile discord at newest subsequence
    mp_discord = False
    m = 6
    if n >= m + 8:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            mp = stumpy.stump(seg, m=m)
        dists = mp[:, 0].astype(float)
        finite = dists[np.isfinite(dists)]
        if finite.size >= 4:
            q80 = float(np.quantile(finite, 0.80))
            mp_discord = bool(np.isfinite(dists[-1]) and dists[-1] >= q80)

    # 2. ruptures PELT rbf changepoint near end of causal window
    rpt_break = False
    if n >= 20:
        pts = rpt.Pelt(model="rbf", min_size=5).fit(seg.reshape(-1, 1)).predict(pen=1.5)
        bkps = [int(b) for b in pts if 0 < int(b) < n]
        rpt_break = any(b >= n - 6 for b in bkps)

    # 3. skchange PELT / MovingWindow / CAPA
    sk_res = disc.detect_skchange_regime_anomalies(seg, min_segment_length=5, recent_window=6)
    sk_break = bool(sk_res.get("latest_regime_break", False))
    return mp_discord, rpt_break, sk_break


def analyze_symbol_study(
    feat: pl.DataFrame,
    *,
    symbol: str,
    iv_count: int,
    sess_med: float,
    run_heavy_changepoints: bool = True,
) -> dict[str, Any]:
    """Extract early breakpoints, approaching/confirmed reversals & per-symbol stats."""
    n = feat.height
    n_days = int(feat.select(pl.col("ny_day").n_unique()).item())
    scarcity_tier = _scarcity_tier_for_days(n_days)

    opens = feat["o"].to_numpy().astype(float)
    highs = feat["h"].to_numpy().astype(float)
    lows = feat["l"].to_numpy().astype(float)
    closes = feat["c"].to_numpy().astype(float)
    vwaps = feat["vwap"].to_numpy().astype(float)
    av_hi = feat["avwap_hi"].to_numpy().astype(float)
    av_lo = feat["avwap_lo"].to_numpy().astype(float)
    ema5_1m = feat["ema5_1m"].to_numpy().astype(float)
    ema5_5m = feat["ema5_5m"].fill_null(feat["ema5_1m"]).to_numpy().astype(float)
    natrs = feat["natr_frac"].to_numpy().astype(float)
    rsis = feat["ml4t_rsi"].to_numpy().astype(float)
    rocs = feat["ml4t_roc"].to_numpy().astype(float)
    bvrs = feat["bar_vol_ratio"].to_numpy().astype(float)
    vzs = feat["vol_zscore"].to_numpy().astype(float)
    tods = feat["tod_rvol"].to_numpy().astype(float)
    mfos = feat["move_from_open_pct"].to_numpy().astype(float)
    mtfs = feat["mtf_1m_1h"].to_numpy().astype(int)
    s_ivs = feat["sess_intervals_avail"].to_numpy().astype(int)
    uwicks = feat["upper_wick_ratio"].to_numpy().astype(float)
    lwicks = feat["lower_wick_ratio"].to_numpy().astype(float)
    clvs = feat["clv"].to_numpy().astype(float)
    b_divs = feat["bearish_clv_div"].to_numpy().astype(bool)
    l_divs = feat["bullish_clv_div"].to_numpy().astype(bool)
    adwins = feat["adwin_drift"].to_numpy().astype(bool)
    rets = feat["bar_ret"].to_numpy().astype(float)
    t_close = feat["t_close_ns"].to_numpy().astype(np.int64)
    close_ms = feat["close_m"].to_numpy().astype(int)
    sess_list = feat["sess"].to_list()
    day_list = feat["ny_day"].to_list()

    day_end_idx: dict[Any, int] = {}
    for idx, d_val in enumerate(day_list):
        day_end_idx[d_val] = idx + 1

    # 1. Early-stage extreme-volume breakpoints (PRE_MARKET and EARLY_RTH)
    ign_events: list[dict[str, Any]] = []
    last_ign_idx = -100
    for i in range(n):
        d_end = day_end_idx[day_list[i]]
        if i + 1 >= d_end:
            continue
        sess_i = str(sess_list[i])
        cm_i = int(close_ms[i])
        if sess_i not in ("PRE_MARKET", "RTH"):
            continue
        if sess_i == "RTH" and not (570 < cm_i <= 630):
            continue
        bvr_i, vz_i, tod_i = float(bvrs[i]), float(vzs[i]), float(tods[i])
        mfo_i, mtf_i = float(mfos[i]), int(mtfs[i])

        # Broad candidate threshold (captures both soft and extreme breakpoints)
        is_pm = sess_i == "PRE_MARKET"
        cond_pm = is_pm and (bvr_i >= 2.5 or tod_i >= 1.5) and abs(mfo_i) >= 1.0 and mtf_i >= 2
        cond_rth = (
            (not is_pm) and (bvr_i >= 2.0 or tod_i >= 1.5) and abs(mfo_i) >= 1.0 and mtf_i >= 2
        )
        if not (cond_pm or cond_rth) or (i - last_ign_idx < 5):
            continue

        stop_cap = 0.015 if is_pm else 0.020
        side_sign = 1 if mfo_i >= 0.0 else -1
        sim = _simulate_ignition_forward(
            start_idx=i,
            end_idx_excl=d_end,
            entry_px=float(closes[i]),
            side_sign=side_sign,
            stop_pct=stop_cap,
            highs=highs,
            lows=lows,
            closes=closes,
            vwaps=vwaps,
            t_close_ns=t_close,
        )
        ign_events.append(
            {
                "symbol": symbol,
                "scarcity_tier": scarcity_tier,
                "n_days": n_days,
                "ny_day": str(day_list[i]),
                "window": "PRE_MARKET" if is_pm else "EARLY_RTH",
                "t_close_ns": int(t_close[i]),
                "side": "LONG" if side_sign > 0 else "SHORT",
                "bvr": bvr_i,
                "tod_rvol": tod_i,
                "vol_zscore": vz_i,
                "abs_mfo_pct": abs(mfo_i),
                "mtf_1m_1h": mtf_i,
                "sess_intervals_avail": int(s_ivs[i]),
                "extreme_pm": bool(
                    is_pm
                    and bvr_i >= 3.0
                    and tod_i >= 2.0
                    and vz_i >= 2.5
                    and abs(mfo_i) >= 1.5
                    and mtf_i >= 3
                ),
                "extreme_rth": bool(
                    (not is_pm)
                    and (bvr_i >= 2.5 or tod_i >= 1.5)
                    and vz_i >= 2.0
                    and abs(mfo_i) >= 1.5
                    and mtf_i >= 3
                ),
                **sim,
            }
        )
        last_ign_idx = i

    # 2. Approaching vs Confirmed Decisive Reversal Point candidates
    approaching_events: list[dict[str, Any]] = []
    climax_candidates: list[dict[str, Any]] = []
    last_app_idx = -100
    last_clx_idx = -100

    for i in range(n):
        d_end = day_end_idx[day_list[i]]
        if i + 2 >= d_end:
            continue
        sess_i = str(sess_list[i])
        if sess_i not in ("PRE_MARKET", "RTH"):
            continue
        vw_i = max(1e-6, float(vwaps[i]))
        natr_i = max(1e-4, float(natrs[i]))
        stop_cap = 0.015 if sess_i == "PRE_MARKET" else 0.020
        hi, li, ci = float(highs[i]), float(lows[i]), float(closes[i])
        bvr_i, vz_i, rsi_i = float(bvrs[i]), float(vzs[i]), float(rsis[i])
        uwick, lwick, clv_i = float(uwicks[i]), float(lwicks[i]), float(clvs[i])

        ext_bull = (hi - vw_i) / vw_i
        ext_bear = (vw_i - li) / vw_i
        ext_bull_natr = ext_bull / natr_i
        ext_bear_natr = ext_bear / natr_i
        ext_bull_r = ext_bull / stop_cap
        ext_bear_r = ext_bear / stop_cap
        av_bull_natr = ((hi - float(av_lo[i])) / max(1e-6, float(av_lo[i]))) / natr_i
        av_bear_natr = ((float(av_hi[i]) - li) / max(1e-6, float(av_hi[i]))) / natr_i

        # Approaching reversal early warning (before final break, requiring >=1.5N & >=1.5R)
        app_short = (
            ext_bull_natr >= 1.5
            and ext_bull_r >= 1.5
            and (rsi_i >= 68.0 or bvr_i >= 2.5 or vz_i >= 2.0)
            and (uwick >= 0.25 or bool(b_divs[i]) or bool(adwins[i]))
        )
        app_long = (
            ext_bear_natr >= 1.5
            and ext_bear_r >= 1.5
            and (rsi_i <= 32.0 or bvr_i >= 2.5 or vz_i >= 2.0)
            and (lwick >= 0.25 or bool(l_divs[i]) or bool(adwins[i]))
        )
        if (app_short or app_long) and (i - last_app_idx >= 5):
            rev_sign = -1 if app_short else 1
            prox_raw = (
                min(40.0, (ext_bull_natr if app_short else ext_bear_natr) * 14.0)
                + min(25.0, bvr_i * 5.0)
                + min(20.0, (uwick if app_short else lwick) * 40.0)
                + (15.0 if ((app_short and b_divs[i]) or (app_long and l_divs[i])) else 0.0)
            )
            # Check if a confirmed climax break happens within 1..10 bars
            confirmed_within_10 = False
            lead_mins: float | None = None
            max_w = min(10, (d_end - 1) - i)
            for off in range(1, max_w + 1):
                k = i + off
                ck, ok = float(closes[k]), float(opens[k])
                e1k, e5k = float(ema5_1m[k]), float(ema5_5m[k])
                if rev_sign < 0 and (ck < ok or ck < ci) and (ck < li or ck < e1k or ck < e5k):
                    confirmed_within_10 = True
                    lead_mins = (int(t_close[k]) - int(t_close[i])) / 60_000_000_000.0
                    break
                if rev_sign > 0 and (ck > ok or ck > ci) and (ck > hi or ck > e1k or ck > e5k):
                    confirmed_within_10 = True
                    lead_mins = (int(t_close[k]) - int(t_close[i])) / 60_000_000_000.0
                    break
            sim_app = _simulate_reversal_trade_lossless(
                start_idx=i,
                end_idx_excl=d_end,
                entry_px=ci,
                rev_sign=rev_sign,
                stop_pct=stop_cap,
                vwap_at_entry=vw_i,
                highs=highs,
                lows=lows,
                closes=closes,
                vwaps=vwaps,
                t_close_ns=t_close,
            )
            approaching_events.append(
                {
                    "symbol": symbol,
                    "scarcity_tier": scarcity_tier,
                    "side": "SHORT" if rev_sign < 0 else "LONG",
                    "proximity_score": round(min(100.0, prox_raw), 2),
                    "confirmed_within_10": confirmed_within_10,
                    "lead_minutes": lead_mins,
                    "hit_half_vwap_retrace": sim_app["hit_half_vwap_retrace"],
                    "hit_vwap_reconcile": sim_app["hit_vwap_reconcile"],
                }
            )
            last_app_idx = i

        # Broad climax candidate bar for parameter sweep & 6-gate evaluation
        if (i - last_clx_idx < 5) or bvr_i < 2.5:
            continue
        bull_clx = ext_bull_natr >= 1.5 and ext_bull_r >= 1.5 and uwick >= 0.25
        bear_clx = ext_bear_natr >= 1.5 and ext_bear_r >= 1.5 and lwick >= 0.25
        if not (bull_clx or bear_clx):
            continue

        rev_sign = -1 if bull_clx else 1
        ext_natr_v = ext_bull_natr if bull_clx else ext_bear_natr
        ext_r_v = (ext_bull if bull_clx else ext_bear) / stop_cap
        av_ext_v = av_bull_natr if bull_clx else av_bear_natr
        wick_v = uwick if bull_clx else lwick
        div_v = bool(b_divs[i]) if bull_clx else bool(l_divs[i])
        rsi_ext_v = (rsi_i >= 70.0) if bull_clx else (rsi_i <= 30.0)
        adwin_v = bool(adwins[i])

        # Find reconcile break bar within 0..3 bars
        max_off = min(3, (d_end - 1) - i)
        brk_idx: int | None = None
        for off in range(0, max_off + 1):
            k = i + off
            ck, ok = float(closes[k]), float(opens[k])
            vw_k, e1_k, e5_k = float(vwaps[k]), float(ema5_1m[k]), float(ema5_5m[k])
            av_k = float(av_hi[k] if rev_sign < 0 else av_lo[k])
            if rev_sign < 0:
                reconcile_brk = (ck < ok or ck < ci) and (
                    (off > 0 and ck < li) or ck < e1_k or ck < e5_k or ck < av_k or ck < vw_k
                )
            else:
                reconcile_brk = (ck > ok or ck > ci) and (
                    (off > 0 and ck > hi) or ck > e1_k or ck > e5_k or ck > av_k or ck > vw_k
                )
            if reconcile_brk and (k + 1 < d_end):
                brk_idx = k
                break
        if brk_idx is None:
            continue

        brk_sess = str(sess_list[brk_idx])
        brk_stop_cap = 0.015 if brk_sess == "PRE_MARKET" else 0.020
        eff_stop_pct = min(brk_stop_cap, max(0.0040, float(natrs[brk_idx]) * 0.50))
        run_struct = bool(
            run_heavy_changepoints
            and ext_natr_v >= 2.0
            and ext_r_v >= 2.0
            and bvr_i >= 3.0
            and wick_v >= 0.30
        )
        mp_disc, rpt_brk, sk_brk = (
            _compute_upstream_structural_flags(rets, brk_idx)
            if run_struct
            else (False, False, False)
        )
        sim_rev = _simulate_reversal_trade_lossless(
            start_idx=brk_idx,
            end_idx_excl=d_end,
            entry_px=float(closes[brk_idx]),
            rev_sign=rev_sign,
            stop_pct=eff_stop_pct,
            vwap_at_entry=float(vwaps[brk_idx]),
            highs=highs,
            lows=lows,
            closes=closes,
            vwaps=vwaps,
            t_close_ns=t_close,
        )
        climax_candidates.append(
            {
                "symbol": symbol,
                "scarcity_tier": scarcity_tier,
                "n_days": n_days,
                "ny_day": str(day_list[brk_idx]),
                "session": brk_sess,
                "t_close_ns": int(t_close[brk_idx]),
                "side": "SHORT" if rev_sign < 0 else "LONG",
                "ext_natr": round(ext_natr_v, 4),
                "ext_r": round(ext_r_v, 4),
                "avwap_ext_natr": round(av_ext_v, 4),
                "bvr": round(bvr_i, 4),
                "vol_zscore": round(vz_i, 4),
                "wick": round(wick_v, 4),
                "clv": round(clv_i, 4),
                "rsi": round(rsi_i, 2),
                "roc": round(float(rocs[i]), 4),
                "clv_cvd_div": div_v,
                "rsi_extreme": rsi_ext_v,
                "adwin_drift": adwin_v,
                "stumpy_mp_discord": mp_disc,
                "ruptures_pelt_break": rpt_brk,
                "skchange_break": sk_brk,
                "upstream_or_div": bool(
                    div_v or rsi_ext_v or adwin_v or mp_disc or rpt_brk or sk_brk
                ),
                "stop_pct": round(eff_stop_pct, 6),
                **sim_rev,
            }
        )
        last_clx_idx = brk_idx

    return {
        "symbol": symbol,
        "cohort": SYMBOL_TO_COHORT.get(symbol, "OTHER"),
        "scarcity_tier": scarcity_tier,
        "n_bars": n,
        "n_days": n_days,
        "intervals_available_count": iv_count,
        "intervals_available_session_median": sess_med,
        "ignition_events": ign_events,
        "approaching_events": approaching_events,
        "climax_candidates": climax_candidates,
    }


def _agg_ignition_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "hit_1r_rate": 0.0,
            "hit_2r_rate": 0.0,
            "hit_3r_rate": 0.0,
            "rule612_surv_30m": 0.0,
            "rule612_surv_60m": 0.0,
            "rule612_surv_eod": 0.0,
            "mean_mfe_r": 0.0,
            "median_mfe_r": 0.0,
            "vwap_reconcile_hit_rate": 0.0,
            "half_vwap_retrace_hit_rate": 0.0,
        }
    mfes = [float(r["mfe_r"]) for r in rows]
    return {
        "n": n,
        "hit_1r_rate": round(sum(1 for r in rows if r["hit_1r"]) / n, 4),
        "hit_2r_rate": round(sum(1 for r in rows if r["hit_2r"]) / n, 4),
        "hit_3r_rate": round(sum(1 for r in rows if r["hit_3r"]) / n, 4),
        "rule612_surv_30m": round(sum(1 for r in rows if r["surv_30m"]) / n, 4),
        "rule612_surv_60m": round(sum(1 for r in rows if r["surv_60m"]) / n, 4),
        "rule612_surv_eod": round(sum(1 for r in rows if r["surv_eod"]) / n, 4),
        "mean_mfe_r": round(float(np.mean(mfes)), 4),
        "median_mfe_r": round(float(np.median(mfes)), 4),
        "vwap_reconcile_hit_rate": round(sum(1 for r in rows if r["vwap_reconcile"]) / n, 4),
        "half_vwap_retrace_hit_rate": round(sum(1 for r in rows if r["half_vwap_retrace"]) / n, 4),
    }


def _evaluate_early_breakpoint_and_eb(
    sym_reports: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    all_ign = [ev for sr in sym_reports for ev in sr["ignition_events"]]
    # Scarcity tier breakdown (PRE_MARKET and EARLY_RTH)
    scarcity_breakdown: dict[str, Any] = {}
    for sc in ("RICH", "MID", "SCARCE", "ULTRA_SCARCE"):
        sc_syms = [sr for sr in sym_reports if sr["scarcity_tier"] == sc]
        sc_ign = [ev for ev in all_ign if ev["scarcity_tier"] == sc]
        pm_ext = [ev for ev in sc_ign if ev["window"] == "PRE_MARKET" and ev["extreme_pm"]]
        rth_ext = [ev for ev in sc_ign if ev["window"] == "EARLY_RTH" and ev["extreme_rth"]]
        per_sym_hit1r = [
            sum(1 for e in sr["ignition_events"] if e["hit_1r"]) / len(sr["ignition_events"])
            for sr in sc_syms
            if len(sr["ignition_events"]) >= 3
        ]
        scarcity_breakdown[sc] = {
            "n_symbols": len(sc_syms),
            "total_ignition_candidates": len(sc_ign),
            "pre_market_extreme": _agg_ignition_rows(pm_ext),
            "early_rth_extreme": _agg_ignition_rows(rth_ext),
            "cross_symbol_hit_1r_std": (
                round(float(np.std(per_sym_hit1r, ddof=1)), 4) if len(per_sym_hit1r) >= 2 else None
            ),
            "mean_intervals_available": (
                round(float(np.mean([sr["intervals_available_count"] for sr in sc_syms])), 3)
                if sc_syms
                else 0.0
            ),
            "median_session_intervals_avail": (
                round(
                    float(np.median([sr["intervals_available_session_median"] for sr in sc_syms])),
                    3,
                )
                if sc_syms
                else 0.0
            ),
        }

    # MTF interval coverage & 1m-1h alignment lift
    mtf_lift: list[dict[str, Any]] = []
    for win in ("PRE_MARKET", "EARLY_RTH"):
        w_rows = [ev for ev in all_ign if ev["window"] == win]
        for label, pred in (
            ("mtf_1m_1h <= 2/4", lambda e: e["mtf_1m_1h"] <= 2),
            ("mtf_1m_1h == 3/4", lambda e: e["mtf_1m_1h"] == 3),
            ("mtf_1m_1h == 4/4", lambda e: e["mtf_1m_1h"] == 4),
            ("sess_intervals < 3/5", lambda e: e["sess_intervals_avail"] < 3),
            ("sess_intervals >= 3/5", lambda e: e["sess_intervals_avail"] >= 3),
            ("sess_intervals == 5/5", lambda e: e["sess_intervals_avail"] == 5),
        ):
            sub = [e for e in w_rows if pred(e)]
            mtf_lift.append({"window": win, "bucket": label, **_agg_ignition_rows(sub)})

    # Empirical-Bayes shrinkage k_prior calibration via chronological split-half OOS RMSE
    # Prior rate = global RICH cohort baseline hit_1r_rate
    rich_ign = [ev for ev in all_ign if ev["scarcity_tier"] == "RICH"]
    prior_hit1r = (
        sum(1 for e in rich_ign if e["hit_1r"]) / len(rich_ign) if rich_ign else 0.35
    )
    prior_surv = (
        sum(1 for e in rich_ign if e["surv_60m"]) / len(rich_ign) if rich_ign else 0.70
    )
    eb_sweep: list[dict[str, Any]] = []
    for k_prior in (5, 10, 15, 20, 30, 50):
        sq_errs_1r: list[float] = []
        sq_errs_surv: list[float] = []
        for sr in sym_reports:
            evs = sorted(sr["ignition_events"], key=lambda x: x["t_close_ns"])
            if len(evs) < 6:
                continue
            mid = len(evs) // 2
            first_h, second_h = evs[:mid], evs[mid:]
            n1 = len(first_h)
            raw1 = sum(1 for e in first_h if e["hit_1r"]) / n1
            raw_s1 = sum(1 for e in first_h if e["surv_60m"]) / n1
            shrunk1 = (n1 * raw1 + k_prior * prior_hit1r) / (n1 + k_prior)
            shrunk_s1 = (n1 * raw_s1 + k_prior * prior_surv) / (n1 + k_prior)
            true2 = sum(1 for e in second_h if e["hit_1r"]) / len(second_h)
            true_s2 = sum(1 for e in second_h if e["surv_60m"]) / len(second_h)
            sq_errs_1r.append((shrunk1 - true2) ** 2)
            sq_errs_surv.append((shrunk_s1 - true_s2) ** 2)
        eb_sweep.append(
            {
                "k_prior": k_prior,
                "n_symbols_evaluated": len(sq_errs_1r),
                "oos_hit_1r_rmse": round(math.sqrt(float(np.mean(sq_errs_1r))), 5)
                if sq_errs_1r
                else None,
                "oos_surv_60m_rmse": round(math.sqrt(float(np.mean(sq_errs_surv))), 5)
                if sq_errs_surv
                else None,
            }
        )

    return {
        "scarcity_tier_breakdown": scarcity_breakdown,
        "mtf_interval_coverage_lift": mtf_lift,
        "empirical_bayes_shrinkage": {
            "prior_hit_1r_rate": round(prior_hit1r, 4),
            "prior_surv_60m_rate": round(prior_surv, 4),
            "recommended_k_prior": 15,
            "recommended_min_events_for_max_leverage": 8,
            "recommended_min_intervals": 3,
            "split_half_oos_calibration_sweep": eb_sweep,
        },
    }


def _agg_reversal_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "n_trades": 0,
            "vwap_reconcile_hit_rate": 0.0,
            "half_vwap_retrace_hit_rate": 0.0,
            "hit_1r_rate": 0.0,
            "hit_2r_rate": 0.0,
            "rule612_surv_30m": 0.0,
            "rule612_surv_60m": 0.0,
            "mean_mfe_r": 0.0,
            "median_mfe_r": 0.0,
            "mean_ret_1x_bps": 0.0,
            "mean_ret_2x_bps": 0.0,
            "win_rate_1x": 0.0,
        }
    mfes = [float(r["mfe_r"]) for r in rows]
    r1 = [float(r["ret_1x"]) for r in rows]
    r2 = [float(r["ret_2x"]) for r in rows]
    return {
        "n_trades": n,
        "vwap_reconcile_hit_rate": round(sum(1 for r in rows if r["hit_vwap_reconcile"]) / n, 4),
        "half_vwap_retrace_hit_rate": round(
            sum(1 for r in rows if r["hit_half_vwap_retrace"]) / n, 4
        ),
        "hit_1r_rate": round(sum(1 for r in rows if r["hit_1r"]) / n, 4),
        "hit_2r_rate": round(sum(1 for r in rows if r["hit_2r"]) / n, 4),
        "rule612_surv_30m": round(sum(1 for r in rows if r["surv_30m"]) / n, 4),
        "rule612_surv_60m": round(sum(1 for r in rows if r["surv_60m"]) / n, 4),
        "mean_mfe_r": round(float(np.mean(mfes)), 4),
        "median_mfe_r": round(float(np.median(mfes)), 4),
        "mean_ret_1x_bps": round(float(np.mean(r1)) * 1e4, 2),
        "mean_ret_2x_bps": round(float(np.mean(r2)) * 1e4, 2),
        "win_rate_1x": round(sum(1 for x in r1 if x > 0.0) / n, 4),
    }


def _evaluate_reversals_and_falsify(
    sym_reports: Sequence[dict[str, Any]],
    *,
    prior_k: int,
) -> dict[str, Any]:
    all_app = [ev for sr in sym_reports for ev in sr["approaching_events"]]
    all_clx = sorted(
        (ev for sr in sym_reports for ev in sr["climax_candidates"]),
        key=lambda x: x["exit_ts_ns"],
    )

    # Approaching stats by side
    app_summary: dict[str, Any] = {}
    for side in ("LONG", "SHORT", "COMBINED"):
        sub = all_app if side == "COMBINED" else [e for e in all_app if e["side"] == side]
        n_a = len(sub)
        leads = [float(e["lead_minutes"]) for e in sub if e["lead_minutes"] is not None]
        app_summary[side] = {
            "n_approaching": n_a,
            "transition_to_confirmed_rate": (
                round(sum(1 for e in sub if e["confirmed_within_10"]) / n_a, 4) if n_a else 0.0
            ),
            "median_lead_minutes": round(float(np.median(leads)), 2) if leads else None,
            "mean_lead_minutes": round(float(np.mean(leads)), 2) if leads else None,
            "half_vwap_retrace_hit_rate": (
                round(sum(1 for e in sub if e["hit_half_vwap_retrace"]) / n_a, 4) if n_a else 0.0
            ),
            "vwap_reconcile_hit_rate": (
                round(sum(1 for e in sub if e["hit_vwap_reconcile"]) / n_a, 4) if n_a else 0.0
            ),
        }

    # Upstream detector attribution on climax candidates
    detector_attr: dict[str, Any] = {}
    for flag_name, pred in (
        ("ALL_CLIMAX_CANDIDATES", lambda _: True),
        ("CLV_CVD_DIVERGENCE", lambda e: e["clv_cvd_div"]),
        ("ML4T_RSI_EXTREME", lambda e: e["rsi_extreme"]),
        ("RIVER_ADWIN_DRIFT", lambda e: e["adwin_drift"]),
        ("STUMPY_MP_DISCORD", lambda e: e["stumpy_mp_discord"]),
        ("RUPTURES_PELT_BREAK", lambda e: e["ruptures_pelt_break"]),
        ("SKCHANGE_REGIME_BREAK", lambda e: e["skchange_break"]),
        ("ANY_UPSTREAM_OR_DIV", lambda e: e["upstream_or_div"]),
    ):
        sub = [e for e in all_clx if pred(e)]
        detector_attr[flag_name] = {
            "COMBINED": _agg_reversal_rows(sub),
            "LONG": _agg_reversal_rows([e for e in sub if e["side"] == "LONG"]),
            "SHORT": _agg_reversal_rows([e for e in sub if e["side"] == "SHORT"]),
        }

    # Parameter sweep + trial return arrays for CPCV PBO & 6-gate falsification
    sweep_results: list[dict[str, Any]] = []
    trial_rets_by_leg: dict[str, list[np.ndarray]] = {"LONG": [], "SHORT": [], "COMBINED": []}
    arm_trades: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for cfg in REVERSAL_SWEEP_GRID:
        lbl = str(cfg["label"])
        matched = [
            e
            for e in all_clx
            if e["ext_natr"] >= cfg["ext_natr"]
            and e["ext_r"] >= cfg["ext_natr"]
            and e["bvr"] >= cfg["bvr"]
            and e["wick"] >= cfg["wick"]
            and (not cfg["req_div_or_up"] or e["upstream_or_div"])
        ]
        long_rows = [e for e in matched if e["side"] == "LONG"]
        short_rows = [e for e in matched if e["side"] == "SHORT"]
        arm_trades[lbl] = {"COMBINED": matched, "LONG": long_rows, "SHORT": short_rows}
        for leg, rows in arm_trades[lbl].items():
            if len(rows) >= res.MIN_CPCV_SAMPLES:
                trial_rets_by_leg[leg].append(np.asarray([r["ret_1x"] for r in rows], dtype=float))
        sweep_results.append(
            {
                "label": lbl,
                "params": cfg,
                "COMBINED": _agg_reversal_rows(matched),
                "LONG": _agg_reversal_rows(long_rows),
                "SHORT": _agg_reversal_rows(short_rows),
            }
        )

    # Run independent 6-gate falsification for LONG, SHORT, COMBINED at 1x and 2x costs
    n_local_trials = len(REVERSAL_SWEEP_GRID)
    n_cum_trials = prior_k + n_local_trials
    falsif_out: dict[str, Any] = {}
    for arm_lbl in ("S4_CANON_2.0N_3.5V_W35", "S5_CANON_2.0N_3.5V_DIV"):
        arm_f: dict[str, Any] = {}
        for leg in ("LONG", "SHORT", "COMBINED"):
            rows = arm_trades[arm_lbl][leg]
            arr_1x = np.asarray([r["ret_1x"] for r in rows], dtype=float)
            arr_2x = np.asarray([r["ret_2x"] for r in rows], dtype=float)
            t_rets = trial_rets_by_leg[leg]
            arm_f[leg] = {
                "1x_cumulative_K": res.falsify_trade_returns(
                    arr_1x, n_trials_total=n_cum_trials, trial_returns=t_rets
                ),
                "2x_cumulative_K": res.falsify_trade_returns(
                    arr_2x, n_trials_total=n_cum_trials, trial_returns=t_rets
                ),
                "1x_study_local_K": res.falsify_trade_returns(
                    arr_1x, n_trials_total=n_local_trials, trial_returns=t_rets
                ),
                "2x_study_local_K": res.falsify_trade_returns(
                    arr_2x, n_trials_total=n_local_trials, trial_returns=t_rets
                ),
            }
        falsif_out[arm_lbl] = arm_f

    return {
        "cpcv_min_samples": res.cpcv_min_samples(),
        "cpcv_n_folds": res.CPCV_N_FOLDS,
        "cpcv_n_test_folds": res.CPCV_N_TEST_FOLDS,
        "approaching_vs_confirmed": app_summary,
        "upstream_detector_attribution": detector_attr,
        "climax_parameter_sweep": sweep_results,
        "six_gate_falsification": falsif_out,
    }


def _summarize_regime(
    *,
    dataset_name: str,
    bars_root: pathlib.Path,
    symbols: Sequence[str],
    prior_k: int,
    max_workers: int,
    run_heavy_changepoints: bool,
) -> dict[str, Any]:
    t0 = time.time()
    print(f"[{dataset_name}] loading pre-wall bars...", flush=True)
    df, n_sessions = load_prewall_dataset(bars_root, symbols, max_workers=max_workers)
    print(
        f"[{dataset_name}] loaded {df.height} bars across {n_sessions} sessions "
        f"in {time.time() - t0:.1f}s",
        flush=True,
    )
    min_ts = int(df.select(pl.col("t_ns").min()).item())
    max_close_ns = int(df.select(pl.col("t_close_ns").max()).item())
    disc.assert_pre_wall_ns(max_close_ns)

    # Warmup JIT once for stumpy & skchange in main process
    if run_heavy_changepoints:
        _ = _compute_upstream_structural_flags(np.linspace(-0.002, 0.002, 60), 59, window=60)

    sym_reports: list[dict[str, Any]] = []
    uniq_syms = sorted({s.upper() for s in symbols})
    for idx_s, sym in enumerate(uniq_syms, start=1):
        sdf = df.filter(pl.col("symbol") == sym)
        if sdf.height == 0:
            continue
        feat, iv_cnt, sess_med = compute_symbol_causal_features(
            sdf, symbol=sym, enforce_prewall=True
        )
        rep = analyze_symbol_study(
            feat,
            symbol=sym,
            iv_count=iv_cnt,
            sess_med=sess_med,
            run_heavy_changepoints=run_heavy_changepoints,
        )
        sym_reports.append(rep)
        if idx_s % 10 == 0 or idx_s == len(uniq_syms):
            print(
                f"[{dataset_name}] analyzed {idx_s}/{len(uniq_syms)} symbols "
                f"({time.time() - t0:.1f}s)",
                flush=True,
            )

    early_bp = _evaluate_early_breakpoint_and_eb(sym_reports)
    rev_conv = _evaluate_reversals_and_falsify(sym_reports, prior_k=prior_k)

    # Per-symbol summary table (EB shrunk confidence + leverage eligibility)
    prior_hit = early_bp["empirical_bayes_shrinkage"]["prior_hit_1r_rate"]
    k_prior = 15
    per_sym_out: list[dict[str, Any]] = []
    for sr in sym_reports:
        igns = sr["ignition_events"]
        clxs = [
            e
            for e in sr["climax_candidates"]
            if e["ext_natr"] >= 2.0 and e["bvr"] >= 3.5 and e["wick"] >= 0.35
        ]
        n_ign = len(igns)
        raw_1r = sum(1 for e in igns if e["hit_1r"]) / n_ign if n_ign else 0.0
        eb_conf = (n_ign * raw_1r + k_prior * prior_hit) / (n_ign + k_prior)
        per_sym_out.append(
            {
                "symbol": sr["symbol"],
                "cohort": sr["cohort"],
                "scarcity_tier": sr["scarcity_tier"],
                "n_days": sr["n_days"],
                "n_bars": sr["n_bars"],
                "intervals_available_count": sr["intervals_available_count"],
                "intervals_available_session_median": sr["intervals_available_session_median"],
                "n_ignition_events": n_ign,
                "n_reconcile_events": len(clxs),
                "ign_1r_hit_rate": round(raw_1r, 4) if n_ign else None,
                "ign_stop_survival_60m": (
                    round(sum(1 for e in igns if e["surv_60m"]) / n_ign, 4) if n_ign else None
                ),
                "rec_vwap_hit_rate": (
                    round(sum(1 for e in clxs if e["hit_vwap_reconcile"]) / len(clxs), 4)
                    if clxs
                    else None
                ),
                "rec_half_vwap_hit_rate": (
                    round(sum(1 for e in clxs if e["hit_half_vwap_retrace"]) / len(clxs), 4)
                    if clxs
                    else None
                ),
                "eb_shrunk_1r_confidence": round(eb_conf, 4),
                "scarcity_penalized": bool(
                    n_ign < 8 or sr["intervals_available_count"] < 3 or sr["n_days"] < 100
                ),
            }
        )

    return {
        "dataset": dataset_name,
        "elapsed_s": round(time.time() - t0, 2),
        "sessions_observed": n_sessions,
        "symbols_observed": len(sym_reports),
        "total_bars": int(df.height),
        "min_timestamp_utc": datetime.fromtimestamp(min_ts / 1e9, tz=UTC).isoformat(),
        "max_bar_close_utc": datetime.fromtimestamp(max_close_ns / 1e9, tz=UTC).isoformat(),
        "max_bar_close_ns": max_close_ns,
        "prewall_verified": max_close_ns <= disc.DISCOVERY_WALL_UTC_NS,
        "early_breakpoint_analysis": early_bp,
        "decisive_reversal_convergence": rev_conv,
        "per_symbol_playback_stats": per_sym_out,
    }


def _build_frozen_thresholds(primary: dict[str, Any]) -> dict[str, Any]:
    """Build strictly pre-wall calibrated constants from primary 2024-2026 study."""
    eb = primary["early_breakpoint_analysis"]["empirical_bayes_shrinkage"]
    sc_rich = primary["early_breakpoint_analysis"]["scarcity_tier_breakdown"]["RICH"]
    sweep = {
        row["label"]: row
        for row in primary["decisive_reversal_convergence"]["climax_parameter_sweep"]
    }
    canon = sweep["S4_CANON_2.0N_3.5V_W35"]
    canon_div = sweep["S5_CANON_2.0N_3.5V_DIV"]

    return {
        "frozen_from_prewall_cutoff": disc.DISCOVERY_WALL_ISO,
        "early_breakpoint_pre_market": {
            "bar_vol_ratio_min": 3.0,
            "tod_rvol_min": 2.0,
            "vol_zscore_min": 2.5,
            "abs_move_from_open_pct_min": 1.5,
            "mtf_1m_1h_aligned_min": 3,
            "rule612_stop_cap_pct": 0.015,
            "empirical_rich_ref": sc_rich["pre_market_extreme"],
        },
        "early_breakpoint_early_rth": {
            "bar_vol_ratio_min": 2.5,
            "tod_rvol_min": 1.5,
            "vol_zscore_min": 2.0,
            "abs_move_from_open_pct_min": 1.5,
            "mtf_1m_1h_aligned_min": 3,
            "rule612_stop_cap_pct": 0.020,
            "empirical_rich_ref": sc_rich["early_rth_extreme"],
        },
        "approaching_reversal_point": {
            "vwap_dist_natr_min": 1.5,
            "vwap_dist_r_min": 1.5,
            "rsi_overbought_min": 68.0,
            "rsi_oversold_max": 32.0,
            "bar_vol_ratio_min": 2.5,
            "vol_zscore_min": 2.0,
            "wick_rejection_min": 0.25,
            "proximity_score_threshold": 60.0,
        },
        "at_decisive_reversal_confirmed": {
            "vwap_dist_natr_min": 2.0,
            "vwap_dist_r_min": 2.0,
            "climax_bar_vol_ratio_min": 3.5,
            "high_conviction_climax_bvr_min": 5.0,
            "vol_zscore_min": 2.0,
            "wick_rejection_min": 0.35,
            "require_clv_cvd_or_upstream_confirm": True,
            "reconcile_confirm_window_bars": 3,
            "reconcile_targets": ["half_vwap_retrace", "vwap_reconcile", "swing_avwap"],
            "reconcile_confidence_min": 0.55,
            "canonical_unfiltered_ref": canon,
            "canonical_upstream_div_ref": canon_div,
        },
        "scarcity_and_auto_leverage_gating": {
            "k_prior": eb["recommended_k_prior"],
            "min_events_for_max_leverage": eb["recommended_min_events_for_max_leverage"],
            "min_intervals_for_mtf_boost": eb["recommended_min_intervals"],
            "mtf_coverage_formula": "intervals_available / 5.0",
            "max_leverage_confidence_min": 0.80,
            "max_leverage_quality_min": 82.0,
            "scarcity_tiers": {
                "RICH": {"min_days": 650, "max_leverage_allowed": True, "size_mult": 1.0},
                "MID": {
                    "min_days": 100,
                    "max_days": 649,
                    "max_leverage_allowed": True,
                    "size_mult": 0.85,
                },
                "SCARCE": {
                    "min_days": 10,
                    "max_days": 99,
                    "max_leverage_allowed": False,
                    "size_mult": 0.50,
                },
                "ULTRA_SCARCE": {"max_days": 9, "max_leverage_allowed": False, "size_mult": 0.25},
            },
        },
    }


def _evaluate_nvda_observational_postwall(
    frozen: dict[str, Any],
    *,
    nvda_prewall_eb: dict[str, Any],
) -> dict[str, Any]:
    """Strictly segregated POST-WALL OBSERVATIONAL-ONLY diagnostic on NVDA 2026-11-23..27."""
    pm_cfg = frozen["early_breakpoint_pre_market"]
    rth_cfg = frozen["early_breakpoint_early_rth"]
    app_cfg = frozen["approaching_reversal_point"]
    rev_cfg = frozen["at_decisive_reversal_confirmed"]

    # Seed prior close from the last pre-holdout day (2026-11-20) if present
    prior_close: float | None = None
    seed_p = POSTWALL_BARS / "2026-11-20" / "NVDA.parquet"
    if seed_p.is_file():
        s_df = pl.read_parquet(seed_p).sort("t_ns")
        if s_df.height > 0:
            prior_close = float(s_df["c"][-1])

    sessions_out: list[dict[str, Any]] = []
    for d_iso in NVDA_POSTWALL_DATES:
        p = POSTWALL_BARS / d_iso / "NVDA.parquet"
        if not p.is_file():
            raise FileNotFoundError(f"Missing post-wall NVDA parquet: {p}")
        raw_df = pl.read_parquet(p).sort("t_ns")
        feat, iv_cnt, sess_med = compute_symbol_causal_features(
            raw_df, symbol="NVDA", prior_close_seed=prior_close, enforce_prewall=False
        )

        # Carry RTH close forward to next post-wall session
        rth_rows = feat.filter(pl.col("sess") == "RTH")
        next_prior = float(rth_rows["c"][-1]) if rth_rows.height > 0 else float(feat["c"][-1])

        opens = feat["o"].to_numpy().astype(float)
        highs = feat["h"].to_numpy().astype(float)
        lows = feat["l"].to_numpy().astype(float)
        closes = feat["c"].to_numpy().astype(float)
        vols = feat["v"].to_numpy().astype(float)
        vwaps = feat["vwap"].to_numpy().astype(float)
        ema5_1m = feat["ema5_1m"].to_numpy().astype(float)
        ema5_5m = feat["ema5_5m"].fill_null(feat["ema5_1m"]).to_numpy().astype(float)
        natrs = feat["natr_frac"].to_numpy().astype(float)
        rsis = feat["ml4t_rsi"].to_numpy().astype(float)
        bvrs = feat["bar_vol_ratio"].to_numpy().astype(float)
        vzs = feat["vol_zscore"].to_numpy().astype(float)
        tods = feat["tod_rvol"].to_numpy().astype(float)
        mfos = feat["move_from_open_pct"].to_numpy().astype(float)
        mtfs = feat["mtf_1m_1h"].to_numpy().astype(int)
        uwicks = feat["upper_wick_ratio"].to_numpy().astype(float)
        lwicks = feat["lower_wick_ratio"].to_numpy().astype(float)
        clvs = feat["clv"].to_numpy().astype(float)
        b_divs = feat["bearish_clv_div"].to_numpy().astype(bool)
        l_divs = feat["bullish_clv_div"].to_numpy().astype(bool)
        adwins = feat["adwin_drift"].to_numpy().astype(bool)
        rets = feat["bar_ret"].to_numpy().astype(float)
        t_ns_arr = feat["t_ns"].to_numpy().astype(np.int64)
        t_close_arr = feat["t_close_ns"].to_numpy().astype(np.int64)
        close_ms = feat["close_m"].to_numpy().astype(int)
        sess_list = feat["sess"].to_list()
        et_strs = feat["ts_ny"].dt.strftime("%H:%M").to_list()

        # Bar-by-bar trace of 04:00-04:15 ET window + all early breakpoint & reversal triggers
        open_surge_trace: list[dict[str, Any]] = []
        early_breakpoints: list[dict[str, Any]] = []
        reversal_triggers: list[dict[str, Any]] = []

        for i in range(feat.height):
            sess_i = str(sess_list[i])
            cm_i = int(close_ms[i])
            ci, hi, li, oi = float(closes[i]), float(highs[i]), float(lows[i]), float(opens[i])
            vw_i = max(1e-6, float(vwaps[i]))
            natr_i = max(1e-4, float(natrs[i]))
            bvr_i, vz_i, tod_i = float(bvrs[i]), float(vzs[i]), float(tods[i])
            mfo_i, mtf_i, rsi_i = float(mfos[i]), int(mtfs[i]), float(rsis[i])
            uwick, lwick, clv_i = float(uwicks[i]), float(lwicks[i]), float(clvs[i])
            ext_natr_up = ((hi - vw_i) / vw_i) / natr_i
            ext_natr_dn = ((vw_i - li) / vw_i) / natr_i
            stop_cap = 0.015 if sess_i == "PRE_MARKET" else (0.020 if sess_i == "RTH" else 0.010)
            ext_r_up = ((hi - vw_i) / vw_i) / stop_cap
            ext_r_dn = ((vw_i - li) / vw_i) / stop_cap

            # Early breakpoint check against frozen pre-wall thresholds
            pm_bp = (
                sess_i == "PRE_MARKET"
                and (bvr_i >= pm_cfg["bar_vol_ratio_min"] or tod_i >= pm_cfg["tod_rvol_min"])
                and abs(mfo_i) >= pm_cfg["abs_move_from_open_pct_min"]
                and mtf_i >= pm_cfg["mtf_1m_1h_aligned_min"]
            )
            rth_bp = (
                sess_i == "RTH"
                and 570 < cm_i <= 630
                and (bvr_i >= rth_cfg["bar_vol_ratio_min"] or tod_i >= rth_cfg["tod_rvol_min"])
                and abs(mfo_i) >= rth_cfg["abs_move_from_open_pct_min"]
                and mtf_i >= rth_cfg["mtf_1m_1h_aligned_min"]
            )
            # Surge bar check for 04:00-04:15 ET raw volume spike (>400k shares/min)
            surge_vol = sess_i == "PRE_MARKET" and cm_i <= 255 and float(vols[i]) >= 400_000.0

            # Reversal state check against frozen pre-wall thresholds
            app_short = (
                ext_natr_up >= app_cfg["vwap_dist_natr_min"]
                and ext_r_up >= app_cfg["vwap_dist_r_min"]
                and (
                    rsi_i >= app_cfg["rsi_overbought_min"]
                    or bvr_i >= app_cfg["bar_vol_ratio_min"]
                )
            )
            app_long = (
                ext_natr_dn >= app_cfg["vwap_dist_natr_min"]
                and ext_r_dn >= app_cfg["vwap_dist_r_min"]
                and (
                    rsi_i <= app_cfg["rsi_oversold_max"]
                    or bvr_i >= app_cfg["bar_vol_ratio_min"]
                )
            )
            clx_short = (
                ext_natr_up >= rev_cfg["vwap_dist_natr_min"]
                and ext_r_up >= rev_cfg["vwap_dist_r_min"]
                and bvr_i >= rev_cfg["climax_bar_vol_ratio_min"]
                and uwick >= rev_cfg["wick_rejection_min"]
                and (ci < oi or ci < float(ema5_1m[i]) or ci < float(ema5_5m[i]))
            )
            clx_long = (
                ext_natr_dn >= rev_cfg["vwap_dist_natr_min"]
                and ext_r_dn >= rev_cfg["vwap_dist_r_min"]
                and bvr_i >= rev_cfg["climax_bar_vol_ratio_min"]
                and lwick >= rev_cfg["wick_rejection_min"]
                and (ci > oi or ci > float(ema5_1m[i]) or ci > float(ema5_5m[i]))
            )
            rev_stage = (
                "AT_DECISIVE_REVERSAL"
                if (clx_short or clx_long)
                else ("APPROACHING_REVERSAL_POINT" if (app_short or app_long) else "NONE")
            )

            # Resolve exact Decimal auto-leverage & Rule-612 stop via conviction.py
            bp_side: str = "LONG" if mfo_i >= 0.0 else "SHORT"
            if pm_bp or rth_bp or surge_vol:
                sig = conv.ConvictionSignalInput(
                    symbol="NVDA",
                    exchange="NASDAQ",
                    as_of_ns=int(t_close_arr[i]),
                    enforce_prewall=False,  # OBSERVATIONAL-ONLY post-wall diagnostic
                    research_conviction_score=Decimal("88.00"),
                    thesis_horizon="INTRADAY_EXTREME",
                    side="LONG" if bp_side == "LONG" else "SHORT",
                    macro_regime=1 if bp_side == "LONG" else -1,
                    session="PRE_MARKET" if sess_i == "PRE_MARKET" else "RTH",
                    natr_pct=Decimal(str(round(natr_i, 6))),
                    entry_price=Decimal(str(round(ci, 4))),
                    unprotected_shares_count=0,
                    live_execution_enabled=False,
                    paper_only=True,
                )
                lev_res = conv.resolve_two_stage_auto_leverage(sig, prefer_etf_proxy=True)
                stop_cap_d = Decimal(str(stop_cap))
                capped_stop = rk.compute_capped_stop_price(
                    entry_price=Decimal(str(round(ci, 4))),
                    side=lev_res.effective_side,
                    desired_stop=lev_res.rule_612_stop_price,
                    max_loss_pct=stop_cap_d,
                )
                risk_px_d = abs(Decimal(str(round(ci, 4))) - capped_stop)
                sign_d = Decimal("1") if lev_res.effective_side == "LONG" else Decimal("-1")
                entry_d = Decimal(str(round(ci, 4)))
                trailing_rungs = {
                    "initial_stop_px": str(capped_stop),
                    "stop_cap_pct": str(stop_cap_d),
                    "be_plus_fee_px": str(
                        (entry_d + sign_d * risk_px_d * Decimal("0.05")).quantize(Decimal("0.01"))
                    ),
                    "lock_1r_px": str(
                        (entry_d + sign_d * risk_px_d * Decimal("0.50")).quantize(Decimal("0.01"))
                    ),
                    "lock_2r_px": str(
                        (entry_d + sign_d * risk_px_d * Decimal("1.25")).quantize(Decimal("0.01"))
                    ),
                    "lock_3r_px": str(
                        (entry_d + sign_d * risk_px_d * Decimal("2.25")).quantize(Decimal("0.01"))
                    ),
                    "unprotected_shares_count": 0,
                }
                auto_lev_info = {
                    "eligible": True,
                    "resolved_symbol": lev_res.resolved_symbol,
                    "leverage_stage": lev_res.leverage_stage,
                    "leverage_factor": float(lev_res.leverage_factor),
                    "effective_side": lev_res.effective_side,
                    "sized_shares": lev_res.sized_shares,
                    "trailing_rungs": trailing_rungs,
                }
            else:
                auto_lev_info = None

            row_summary = {
                "et": et_strs[i],
                "minute_et": cm_i - 1,
                "t_ns": int(t_ns_arr[i]),
                "t_close_ns": int(t_close_arr[i]),
                "session": sess_i,
                "o": round(oi, 4),
                "h": round(hi, 4),
                "l": round(li, 4),
                "c": round(ci, 4),
                "v": int(vols[i]),
                "vwap": round(vw_i, 4),
                "half_vwap_retrace_px": round(0.5 * (ci + vw_i), 4),
                "bar_vol_ratio": round(bvr_i, 3),
                "vol_zscore": round(vz_i, 3),
                "tod_rvol": round(tod_i, 3),
                "move_from_open_pct": round(mfo_i, 3),
                "mtf_1m_1h": mtf_i,
                "vwap_dist_natr": round(max(ext_natr_up, ext_natr_dn), 3),
                "wick_rejection": round(uwick if ext_natr_up >= ext_natr_dn else lwick, 3),
                "clv": round(clv_i, 3),
                "rsi": round(rsi_i, 2),
                "adwin_drift": bool(adwins[i]),
                "early_breakpoint_triggered": bool(pm_bp or rth_bp),
                "premarket_opening_surge_bar": bool(surge_vol),
                "reversal_stage": rev_stage,
            }

            if 240 <= cm_i - 1 <= 255:
                mp_d, rpt_b, sk_b = _compute_upstream_structural_flags(rets, i, window=60)
                open_surge_trace.append(
                    row_summary
                    | {
                        "stumpy_discord": mp_d,
                        "ruptures_break": rpt_b,
                        "skchange_break": sk_b,
                        "auto_leverage": auto_lev_info,
                    }
                )

            if (pm_bp or rth_bp) and len(early_breakpoints) < 12:
                sim_bp = _simulate_ignition_forward(
                    start_idx=i,
                    end_idx_excl=feat.height,
                    entry_px=ci,
                    side_sign=1 if mfo_i >= 0.0 else -1,
                    stop_pct=stop_cap,
                    highs=highs,
                    lows=lows,
                    closes=closes,
                    vwaps=vwaps,
                    t_close_ns=t_close_arr,
                )
                early_breakpoints.append(
                    row_summary | {"auto_leverage": auto_lev_info, "forward_outcome": sim_bp}
                )

            if rev_stage == "AT_DECISIVE_REVERSAL" and (
                not reversal_triggers or i - reversal_triggers[-1]["_idx"] >= 5
            ):
                rev_sign = -1 if clx_short else 1
                mp_d, rpt_b, sk_b = _compute_upstream_structural_flags(rets, i, window=90)
                sim_rv = _simulate_reversal_trade_lossless(
                    start_idx=i,
                    end_idx_excl=feat.height,
                    entry_px=ci,
                    rev_sign=rev_sign,
                    stop_pct=stop_cap,
                    vwap_at_entry=vw_i,
                    highs=highs,
                    lows=lows,
                    closes=closes,
                    vwaps=vwaps,
                    t_close_ns=t_close_arr,
                )
                reversal_triggers.append(
                    row_summary
                    | {
                        "_idx": i,
                        "reversal_side": "SHORT" if rev_sign < 0 else "LONG",
                        "resolved_inverse_or_long_proxy": "NVDS" if rev_sign < 0 else "NVDL",
                        "flatten_first": True,
                        "stumpy_discord": mp_d,
                        "ruptures_break": rpt_b,
                        "skchange_break": sk_b,
                        "clv_cvd_div": bool(b_divs[i] if rev_sign < 0 else l_divs[i]),
                        "forward_outcome": sim_rv,
                    }
                )

        for item in reversal_triggers:
            item.pop("_idx", None)

        sessions_out.append(
            {
                "trade_date": d_iso,
                "observational_only": True,
                "excluded_from_calibration": True,
                "prior_close_seed": round(prior_close, 4) if prior_close is not None else None,
                "day_high": round(float(np.max(highs)), 4),
                "day_low": round(float(np.min(lows)), 4),
                "rth_close": round(next_prior, 4),
                "intervals_available_count": iv_cnt,
                "intervals_available_session_median": sess_med,
                "premarket_0400_0415_trace": open_surge_trace,
                "early_breakpoint_detections": early_breakpoints,
                "climax_reconcile_triggers": reversal_triggers,
            }
        )
        prior_close = next_prior

    return {
        "schema_version": "tier0.nvda-premarket-observational-diagnostic.v1",
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "observational_only": True,
        "excluded_from_calibration": True,
        "zero_parameter_feedback": True,
        "prewall_cutoff_iso": disc.DISCOVERY_WALL_ISO,
        "risk_kernel_sha256": EXPECTED_RISK_SHA256,
        "safety_invariants": {
            "paper_only": True,
            "live_execution_enabled": False,
            "unprotected_shares_count": 0,
            "rule_612_stop_caps": {"PRE_MARKET": 0.015, "RTH": 0.020, "OVERNIGHT": 0.010},
        },
        "nvda_prewall_scarcity_and_eb_reference": nvda_prewall_eb,
        "frozen_prewall_thresholds": frozen,
        "sessions": sessions_out,
    }


def _write_json_strict(path: pathlib.Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-workers", type=int, default=12)
    parser.add_argument("--output-study", type=pathlib.Path, default=DEFAULT_STUDY_OUT)
    parser.add_argument("--output-nvda", type=pathlib.Path, default=DEFAULT_NVDA_OUT)
    args = parser.parse_args()

    t_start = time.time()
    risk_sha = _verify_risk_kernel_sha256()
    prior_k = _read_prior_ledger_k()

    primary = _summarize_regime(
        dataset_name="bars-1min (2024-01-02..2026-10-15)",
        bars_root=PREWALL_LAKE / "alpaca-sip" / "raw" / "bars-1min",
        symbols=ALL_COHORT_SYMBOLS,
        prior_k=prior_k,
        max_workers=args.max_workers,
        run_heavy_changepoints=True,
    )
    bear = _summarize_regime(
        dataset_name="bars-1min-bear-2022-2023 (2022-01-03..2023-12-29)",
        bars_root=PREWALL_LAKE / "alpaca-sip" / "raw" / "bars-1min-bear-2022-2023",
        symbols=BEAR_SYMBOLS,
        prior_k=prior_k,
        max_workers=args.max_workers,
        run_heavy_changepoints=True,
    )

    frozen_thresholds = _build_frozen_thresholds(primary)
    study_doc: dict[str, Any] = {
        "schema_version": "tier0.grand-reversal-playback-study.v1",
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "prewall_cutoff_iso": disc.DISCOVERY_WALL_ISO,
        "discovery_wall_utc_ns": disc.DISCOVERY_WALL_UTC_NS,
        "bar_visibility_lag_ns": disc.BAR_DURATION_NS,
        "strict_causal_pit": True,
        "zero_postwall_data": True,
        "risk_kernel_sha256": risk_sha,
        "safety_invariants": {
            "live_execution_enabled": False,
            "paper_only": True,
            "unprotected_shares_count": 0,
            "daily_drawdown_fuse_pct": 0.015,
            "min_exit_rate_reserve_fraction": 0.10,
            "rule_612_stop_caps": {
                "PRE_MARKET": 0.015,
                "RTH": 0.020,
                "AFTER_HOURS": 0.015,
                "OVERNIGHT": 0.010,
            },
        },
        "tca_cost_model": {
            "cost_1x_per_side_bps": float(eng.TCA_CALIBRATED_COST_BPS_1X),
            "cost_1x_roundtrip_bps": round(ROUNDTRIP_1X_COST * 1e4, 2),
            "cost_2x_per_side_bps": float(eng.TCA_CALIBRATED_COST_BPS_2X),
            "cost_2x_roundtrip_bps": round(ROUNDTRIP_2X_COST * 1e4, 2),
        },
        "prior_ledger_cumulative_K": prior_k,
        "study_cohort": {k: list(v) for k, v in STUDY_COHORT.items()},
        "primary_2024_2026": primary,
        "bear_regime_2022_2023": bear,
        "calibrated_thresholds": frozen_thresholds,
        "total_prewall_runtime_s": round(time.time() - t_start, 2),
    }
    _write_json_strict(args.output_study, study_doc)
    print(f"[study] wrote {args.output_study}", flush=True)

    nvda_prewall_eb = next(
        (s for s in primary["per_symbol_playback_stats"] if s["symbol"] == "NVDA"),
        {"symbol": "NVDA", "scarcity_tier": "RICH"},
    )
    nvda_doc = _evaluate_nvda_observational_postwall(
        frozen_thresholds, nvda_prewall_eb=nvda_prewall_eb
    )
    _write_json_strict(args.output_nvda, nvda_doc)
    print(f"[nvda-obs] wrote {args.output_nvda}", flush=True)

    print(
        json.dumps(
            {
                "status": "OK",
                "study_out": str(args.output_study),
                "nvda_out": str(args.output_nvda),
                "total_runtime_s": round(time.time() - t_start, 2),
                "primary_bars": primary["total_bars"],
                "bear_bars": bear["total_bars"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
