"""Frozen H122 MTF-sync + passive-midpoint collar + markout/AVWAP + asymmetric trail study.

Evaluates Wave 10 pre-wall (<= 2026-10-15) hypothesis across BOTH LONG and SHORT
legs independently at 1x and 2x TCA costs:
- Multi-interval (1m/5m/15m/1h/1D) causal market indicator Long/Short sync.
- Passive-midpoint smart entry collar (5 bps around bar midpoint OTO) vs aggressive
  baseline collar (35 bps off close OTO).
- Pre-Holdout calibrated LightGBM markout + MAPIE conformal + causal AVWAP/lagging
  anti-adverse-selection filter (Optuna-tuned strictly on tuning <= 2025-11-10).
- Asymmetric winner-fast lossless trailing (profit-lock fast cooldown re-entry vs
  strict loser-reentry block + ADR-0037 below-entry adverse cut).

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
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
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
from nautilus_trader.core import UUID4
from nautilus_trader.persistence import DataCatalogConfig, ParquetDataCatalog

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts import run_h117_prewall_study as opening  # noqa: E402
from scripts import run_h119_prewall_study as h119  # noqa: E402
from scripts.resolve_tailnet_host import (  # noqa: E402
    resolve_mlflow_tracking_uri,
    resolve_xerj_url,
)
from scripts.run_h118_prewall_study import positive_paths  # noqa: E402

from tier0_sota import discovery as disc  # noqa: E402
from tier0_sota import engine as eng  # noqa: E402
from tier0_sota import research, risk, sim_modules  # noqa: E402

HID = "H122_MTF_PASSIVE_MIDPOINT_MARKOUT_ASYMMETRIC_TRAIL_V1"
PRIMARY = "mtf_passive_markout_asymmetric_trail"
CONTROL = "baseline_aggressive_collar_unfiltered"
RULES = (PRIMARY, CONTROL)
BOOKS = ("LONG", "SHORT")
COSTS = (1, 2)
SYMBOLS = h119.SYMBOLS
BMS = h119.BMS
DATA = opening.DATA
MAN = opening.MAN
PREREG = MAN / "prewall_h122_prereg.json"
DOSSIER = MAN / "h122_prewall_dossier.json"
LEDGER = opening.LEDGER
STAGE = MAN / "h122_host_upload"
DEFAULT_MLFLOW_URI = resolve_mlflow_tracking_uri()
DEFAULT_XERJ_URL = resolve_xerj_url()
SHEETS = MAN / "tearsheets/h122"
MINUTE = opening.MINUTE
TUNING_END_ISO = "2025-11-10"
ROUNDTRIP_1X_COST = float(eng.TCA_CALIBRATED_COST_BPS_1X) * 2.0 / 10_000.0
PASSIVE_COLLAR_PCT = Decimal("0.0005")

META_FEATURES = (
    "move",
    "ret_5m",
    "ret_15m",
    "ret_1h_eff",
    "prev_1d_ret",
    "rvol",
    "extension",
    "natr",
    "regime",
    "mtf_long_sync",
    "mtf_short_sync",
    "bm_dispersion",
    "rel_strength_spy",
    "ml4t_roc",
    "ml4t_rsi",
    "ml4t_natr",
    "avwap_dist_pct",
    "wick_reclaim_ratio",
)
EXPECTED_TEARSHEETS = (
    "ml4t_LONG.html",
    "ml4t_SHORT.html",
    f"nautilus_{PRIMARY}_LONG_1x.html",
    f"nautilus_{PRIMARY}_SHORT_1x.html",
    "shap_tuning_force.html",
    "skfolio_cpcv.html",
)
BASE = opening.BASE | {
    "hypothesis_id": HID,
    "parent_reflection_run": h119.REFLECTION,
    "predecessor": "H121_MULTIFEED_META_CONFORMAL_ADVERSE_CUT_V1",
}
sha, read, encoded, save_once = opening.sha, opening.read, opening.encoded, opening.save_once
causal_corporate_actions = h119.causal_corporate_actions
distinct_cpcv_split_positives = h119.distinct_cpcv_split_positives


def ledger_k(path: Path) -> int:
    """Return latest cumulative K from prewall_trial_ledger.jsonl without inventing priors."""
    rows = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
    if not rows or any(r.get("hypothesis_id") == HID for r in rows):
        raise ValueError("ledger empty or H122 already counted")
    return opening.read_prior_ledger_cumulative_k(
        path, max(int(r.get("cumulative_K_after") or 0) for r in rows)
    )


def verify_lock() -> str:
    """Verify preregistration JSON & frozen pre-Holdout meta model match SHA-256 locks."""
    if not PREREG.is_file() or not (STAGE / "prereg_lock.json").is_file():
        raise FileNotFoundError("missing H122 preregistration or lock")
    digest = sha(PREREG)
    lock = read(STAGE / "prereg_lock.json")
    doc = read(PREREG)
    if lock.get("prereg_sha256") != digest or doc.get("hypothesis_id") != HID:
        raise ValueError("H122 preregistration drift")
    disc.assert_pre_wall_date(doc["prewall_cutoff_iso"])
    for fname, exp_sha in doc.get("frozen_model_sha256", {}).items():
        model_path = STAGE / fname
        if not model_path.is_file() or sha(model_path) != exp_sha:
            raise ValueError(f"frozen model hash drift: {fname}")
    return digest


def _causal_avwap_stats(df: pl.DataFrame) -> tuple[list[float], list[bool]]:
    """Compute strictly backward-looking per-(symbol, day) swing-anchored AVWAP features."""
    avwap_dist: list[float] = []
    avwap_reclaim: list[bool] = []
    ordered = df.sort(["symbol", "day", "ts"])
    prev_key: tuple[str, str] | None = None
    pv_sum = 0.0
    v_sum = 0.0
    anchor_pv = 0.0
    anchor_v = 0.0
    best_lo = math.inf
    best_hi = -math.inf
    lo_hist: list[float] = []
    hi_hist: list[float] = []
    cl_hist: list[float] = []

    for sym, day, op_v, hi_v, lo_v, cl_v, vol_v in ordered.select(
        "symbol", "day", "o", "h", "l", "c", "v"
    ).iter_rows():
        key = (str(sym), str(day))
        if key != prev_key:
            prev_key = key
            pv_sum = 0.0
            v_sum = 0.0
            anchor_pv = 0.0
            anchor_v = 0.0
            best_lo = math.inf
            best_hi = -math.inf
            lo_hist = []
            hi_hist = []
            cl_hist = []
        hi_f, lo_f, cl_f = float(hi_v), float(lo_v), float(cl_v)
        vol_f = max(0.0, float(vol_v))
        tp = (hi_f + lo_f + cl_f) / 3.0
        pv = tp * vol_f
        pv_sum += pv
        v_sum += vol_f
        lo_hist.append(lo_f)
        hi_hist.append(hi_f)
        cl_hist.append(cl_f)

        is_bull = cl_f >= (cl_hist[0] if cl_hist else float(op_v))
        if (is_bull and lo_f <= best_lo) or ((not is_bull) and hi_f >= best_hi):
            best_lo = min(best_lo, lo_f)
            best_hi = max(best_hi, hi_f)
            anchor_pv = pv
            anchor_v = vol_f
        else:
            anchor_pv += pv
            anchor_v += vol_f

        vwap = pv_sum / v_sum if v_sum > 0.0 else cl_f
        avwap = anchor_pv / anchor_v if anchor_v > 0.0 else vwap
        dist_pct = ((cl_f / avwap) - 1.0) * 100.0 if avwap > 0.0 else 0.0
        avwap_dist.append(float(dist_pct) if math.isfinite(dist_pct) else 0.0)

        n = len(cl_hist)
        look_lo = min(lo_hist[max(0, n - 5) :])
        look_hi = max(hi_hist[max(0, n - 5) :])
        anchor_ref = max(vwap, avwap) if is_bull else min(vwap, avwap)
        reclaimed = bool(
            n >= 3
            and (
                (is_bull and cl_f >= avwap and cl_f >= vwap and look_lo <= anchor_ref * 1.003)
                or (
                    (not is_bull)
                    and cl_f <= avwap
                    and cl_f <= vwap
                    and look_hi >= anchor_ref * 0.997
                )
            )
        )
        avwap_reclaim.append(reclaimed)
    return avwap_dist, avwap_reclaim


def _compute_prior_daily_context(raw: pl.DataFrame) -> pl.DataFrame:
    """Build strictly completed prior-session (1D and final-1h) returns without current-day leak."""
    c = pl.col
    daily = (
        raw.sort(["symbol", "day", "ts"])
        .group_by(["symbol", "day"], maintain_order=True)
        .agg(
            c("c").last().alias("_day_close"),
            pl.when(pl.len() >= 60)
            .then(c("c").slice(pl.len() - 60, 1).first())
            .otherwise(c("c").first())
            .alias("_day_h_ref"),
        )
        .sort(["symbol", "day"])
        .with_columns(
            (c("_day_close").shift(1).over("symbol")).alias("prev_1d_close"),
            (c("_day_close").shift(1).over("symbol") / c("_day_close").shift(2).over("symbol") - 1)
            .fill_nan(0.0)
            .fill_null(0.0)
            .alias("prev_1d_ret"),
            (c("_day_close").shift(1).over("symbol") / c("_day_h_ref").shift(1).over("symbol") - 1)
            .fill_nan(0.0)
            .fill_null(0.0)
            .alias("prev_1h_ret"),
        )
        .select("symbol", "day", "prev_1d_close", "prev_1d_ret", "prev_1h_ret")
    )
    bm_1d = (
        daily.filter(c("symbol").is_in(BMS))
        .group_by("day", maintain_order=True)
        .agg(c("prev_1d_ret").mean().fill_null(0.0).alias("bm_1d_ret"))
    )
    return daily.join(bm_1d, on="day", how="left").with_columns(
        c("bm_1d_ret").fill_null(0.0),
        c("prev_1d_ret").fill_null(0.0),
        c("prev_1h_ret").fill_null(0.0),
    )


def features(raw: pl.DataFrame, *, daily_ctx: pl.DataFrame | None = None) -> pl.DataFrame:
    """Compute strictly backward causal MTF (1m/5m/15m/1h/1D), ml4t-engineer & AVWAP features."""
    from ml4t.engineer import compute_features

    c = pl.col
    ctx = daily_ctx if daily_ctx is not None else _compute_prior_daily_context(raw)
    morning_raw = raw.filter(c("minute") <= 600)
    base = h119.features(morning_raw)

    # Multi-interval causal symbol returns inside current day
    base = base.sort(["symbol", "day", "ts"]).join(ctx, on=["symbol", "day"], how="left")
    grp = ["symbol", "day"]
    base = base.with_columns(
        c("o").first().over(grp).alias("_day_open"),
        c("prev_1d_ret").fill_null(0.0),
        c("prev_1h_ret").fill_null(0.0),
        c("bm_1d_ret").fill_null(0.0),
    ).with_columns(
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
            pl.when(c("prev_1d_close").is_not_null() & (c("prev_1d_close") > 0))
            .then(c("c") / c("prev_1d_close") - 1.0)
            .otherwise(c("c") / c("_day_open") - 1.0)
            + 0.5 * c("prev_1h_ret")
        )
        .fill_nan(0.0)
        .fill_null(0.0)
        .alias("ret_1h_eff"),
    )

    # Causal benchmark MTF aggregation (1m, 5m, 15m) joined as-of backward strictly <= 2m stale
    bm_raw = (
        morning_raw.filter(c("symbol").is_in(BMS))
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

    # ml4t-engineer indicators strictly per symbol (no cross-symbol or overnight ROC bridge)
    fkw: dict[str, Any] = {"timestamp_col": "timestamp", "assume_sorted": True, "calendar": None}
    sym_frames: list[pl.DataFrame] = []
    for sym in sorted(x["symbol"].unique().to_list()):
        sub = x.filter(c("symbol") == sym).sort("ts")
        ohlcv = sub.select(
            pl.from_epoch("ts", time_unit="ns").alias("timestamp"),
            c("o").alias("open"),
            c("h").alias("high"),
            c("l").alias("low"),
            c("c").alias("close"),
            c("v").alias("volume"),
        )
        eng_df = compute_features(ohlcv, ["roc", "rsi", "natr"], **fkw)
        if not isinstance(eng_df, pl.DataFrame):
            raise TypeError(f"Expected Polars DataFrame from ml4t-engineer, got {type(eng_df)!r}")
        same_day_10 = sub["day"] == sub["day"].shift(10).fill_null("__none__")
        sym_frames.append(
            sub.with_columns(
                pl.when(same_day_10)
                .then(eng_df["roc"].cast(pl.Float64))
                .otherwise(0.0)
                .fill_nan(0.0)
                .fill_null(0.0)
                .alias("ml4t_roc"),
                eng_df["rsi"].cast(pl.Float64).fill_nan(50.0).fill_null(50.0).alias("ml4t_rsi"),
                eng_df["natr"].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).alias("ml4t_natr"),
            )
        )
    enriched = pl.concat(sym_frames).sort(["symbol", "day", "ts"])
    avwap_dist, avwap_rec = _causal_avwap_stats(enriched)

    bm_1m_mean = pl.mean_horizontal(*(c(col) for col in bm_1m_cols))
    bm_var = pl.mean_horizontal(*(((c(col) - bm_1m_mean) ** 2) for col in bm_1m_cols))
    # Multi-interval consensus votes in [0.0, 1.0] across (1m, 5m, 15m, 1h_eff, 1D)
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
        pl.Series("avwap_dist_pct", avwap_dist, dtype=pl.Float64),
        pl.Series("avwap_reclaim", avwap_rec, dtype=pl.Boolean),
        pl.mean_horizontal(*long_votes).alias("mtf_long_sync"),
        pl.mean_horizontal(*short_votes).alias("mtf_short_sync"),
        bm_var.sqrt().alias("bm_dispersion"),
        (c("move").fill_null(0.0) - c("bm1m_SPY")).alias("rel_strength_spy"),
        (
            ((c("c") - c("l")) - (c("h") - c("c")))
            / pl.max_horizontal(c("h") - c("l"), pl.lit(1e-6))
        ).alias("wick_reclaim_ratio"),
    )


def extract_candidate_rows(
    panel_df: pl.DataFrame, *, with_tuning_targets: bool = False
) -> pl.DataFrame:
    """Extract causal opening-window ignition/climax trigger rows cleanly without lookahead."""
    c = pl.col
    ordered = panel_df.sort(["symbol", "day", "ts"])
    if with_tuning_targets:
        grp = ["symbol", "day"]
        fwd_high = pl.max_horizontal(
            *(c("h").shift(-step).over(grp).fill_null(c("c")) for step in range(1, 11))
        )
        fwd_low = pl.min_horizontal(
            *(c("l").shift(-step).over(grp).fill_null(c("c")) for step in range(1, 11))
        )
        ordered = ordered.with_columns(
            (c("c").shift(-10).over(grp) / c("c") - 1.0).alias("_fwd_10m_ret"),
            (fwd_high / c("c") - 1.0).alias("_fwd_mfe_long"),
            (1.0 - fwd_low / c("c")).alias("_fwd_mae_long"),
        )

    rows: list[dict[str, Any]] = []
    seen_first: set[tuple[str, str, int]] = set()
    for row in ordered.iter_rows(named=True):
        m = int(row["minute"])
        if not 573 <= m <= 593:
            continue
        sym, day, ts = str(row["symbol"]), str(row["day"]), int(row["ts"])
        if sym not in SYMBOLS:
            continue
        move, rvol, ext, natr = row["move"], row["rvol"], row["extension"], row["natr"]
        hi, lo, op, cl = row["h"], row["l"], row["o"], row["c"]
        if any(v is None or not np.isfinite(float(v)) for v in (move, rvol, ext, natr)):
            continue
        move_f, rvol_f, ext_f, natr_f = float(move), float(rvol), float(ext), float(natr)
        hi_f, lo_f, op_f, cl_f = float(hi), float(lo), float(op), float(cl)

        early_sign = 0
        if abs(move_f) >= 0.003 and rvol_f >= 1.25:
            if (
                move_f > 0
                and row["prior_high"] is not None
                and cl_f > float(row["prior_high"])
                and ext_f >= 0.0
            ):
                early_sign = 1
            elif (
                move_f < 0
                and row["prior_low"] is not None
                and cl_f < float(row["prior_low"])
                and ext_f <= 0.0
            ):
                early_sign = -1

        climax_sign = 0
        if rvol_f >= 1.4 and hi_f > lo_f:
            stretch = max(0.004, 1.5 * natr_f)
            if (
                ext_f >= stretch
                and (hi_f - cl_f) / (hi_f - lo_f) >= 0.35
                and (cl_f <= op_f or cl_f < (hi_f + lo_f) / 2.0)
            ):
                climax_sign = -1
            elif (
                ext_f <= -stretch
                and (cl_f - lo_f) / (hi_f - lo_f) >= 0.35
                and (cl_f >= op_f or cl_f > (hi_f + lo_f) / 2.0)
            ):
                climax_sign = 1

        if early_sign == 0 and climax_sign == 0:
            continue

        is_first_early = False
        if early_sign != 0 and (sym, day, early_sign) not in seen_first:
            seen_first.add((sym, day, early_sign))
            is_first_early = True

        cand_dir = early_sign if early_sign != 0 else climax_sign
        rec: dict[str, Any] = {
            "symbol": sym,
            "day": day,
            "t_close_ns": ts,
            "minute": m,
            "early_sign": early_sign,
            "climax_sign": climax_sign,
            "is_first_early": is_first_early,
            "cand_direction": cand_dir,
            "quality": str(row["quality"] or "missing"),
            "avwap_reclaim": bool(row["avwap_reclaim"]),
        }
        for feat in META_FEATURES:
            val = float(row[feat]) if row[feat] is not None else 0.0
            rec[feat] = val if math.isfinite(val) else 0.0
        if with_tuning_targets:
            raw_ret = row.get("_fwd_10m_ret")
            if raw_ret is None or not math.isfinite(float(raw_ret)):
                continue
            signed_ret = float(cand_dir) * float(raw_ret) - ROUNDTRIP_1X_COST
            adv = (
                max(1e-4, float(row.get("_fwd_mae_long") or 0.0))
                if cand_dir == 1
                else max(1e-4, float(row.get("_fwd_mfe_long") or 0.0))
            )
            rec["signed_fwd_10m_net"] = float(signed_ret)
            rec["max_adverse_excursion"] = min(float(risk.MAX_STOP_LOSS_PCT), adv)
        rows.append(rec)

    if not rows:
        return pl.DataFrame()
    return pl.DataFrame(rows).sort(["t_close_ns", "symbol"])


def calibrate_preholdout(tuning_df: pl.DataFrame, *, stage_dir: Path = STAGE) -> dict[str, Any]:
    """Fit MTF sync, anti-adverse-selection markout filter & conformal trails on tuning."""
    import lightgbm as lgb
    import optuna

    max_day = str(tuning_df["day"].max())
    if max_day > TUNING_END_ISO:
        raise ValueError(f"Pre-Holdout tuning contaminated by future day {max_day}")
    disc.assert_pre_wall_ns(int(tuning_df.select(pl.col("ts").cast(pl.Int64).max()).item()))

    cands = extract_candidate_rows(tuning_df, with_tuning_targets=True)
    if cands.height < 60:
        raise ValueError(f"Insufficient pre-Holdout candidate rows: {cands.height}")

    gbdt_shap = disc.fit_causal_gbdt_ranker_with_shap(
        cands,
        feature_cols=META_FEATURES,
        target_col="signed_fwd_10m_net",
        ts_col="t_close_ns",
        train_fraction=0.70,
        purge_rows=5,
        random_state=122,
    )

    # Identify lagging adverse-selection watch symbols strictly from tuning <= 2025-11-10
    sym_markout = (
        cands.group_by("symbol", maintain_order=True)
        .agg(
            pl.len().alias("n"),
            (pl.col("signed_fwd_10m_net").mean() * 10_000.0).alias("mean_10m_net_bps"),
        )
        .sort("symbol")
    )
    adverse_watch_symbols = sorted(
        str(r["symbol"])
        for r in sym_markout.iter_rows(named=True)
        if int(r["n"]) >= 10 and float(r["mean_10m_net_bps"]) < -8.0
    )

    x_all = cands.select(META_FEATURES).to_numpy().astype(float)
    y_ret = cands["signed_fwd_10m_net"].to_numpy().astype(float)
    y_adv = cands["max_adverse_excursion"].to_numpy().astype(float)
    cands_dir = cands["cand_direction"].to_numpy().astype(int)
    sync_for_dir = np.where(
        cands_dir == 1,
        cands["mtf_long_sync"].to_numpy().astype(float),
        cands["mtf_short_sync"].to_numpy().astype(float),
    )

    n = cands.height
    i_tr = max(25, int(n * 0.55))
    i_cal = max(i_tr + 15, int(n * 0.78))
    if i_cal >= n - 10:
        i_tr = max(15, n // 2)
        i_cal = max(i_tr + 10, int(n * 0.75))

    lgb_tr = lgb.LGBMRegressor(
        n_estimators=48,
        max_depth=3,
        learning_rate=0.05,
        num_leaves=7,
        min_child_samples=10,
        n_jobs=2,
        random_state=122,
        verbosity=-1,
    )
    lgb_tr.fit(x_all[:i_tr], y_ret[:i_tr])
    val_score = np.asarray(lgb_tr.predict(x_all[i_cal:]), dtype=float)
    val_ret = y_ret[i_cal:]
    val_sync = sync_for_dir[i_cal:]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    opt_study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=122)
    )

    def _objective(trial: optuna.Trial) -> float:
        mtf_min = trial.suggest_categorical("mtf_sync_min", [0.20, 0.40, 0.60])
        q = trial.suggest_categorical("meta_quantile", [0.25, 0.35, 0.50])
        win_cd = trial.suggest_categorical("winner_cooldown_secs", [10, 15, 20])
        adv_mult = trial.suggest_categorical("adverse_cut_mult", [0.35, 0.45, 0.55])
        thr = float(np.quantile(val_score, q))
        mask = (val_score >= thr) & (val_sync >= mtf_min)
        if int(np.sum(mask)) < max(8, int(0.15 * val_ret.size)):
            return -1.0
        return (
            float(np.mean(val_ret[mask])) * 1e4
            - 0.005 * abs(adv_mult - 0.45)
            - 0.001 * abs(win_cd - 15)
        )

    opt_study.optimize(_objective, n_trials=12)
    best = dict(opt_study.best_params)

    conformal_bounds = research.fit_conformal_excursion_intervals(
        x_train=x_all[:i_tr],
        y_train=y_adv[:i_tr],
        x_cal=x_all[i_tr:i_cal],
        y_cal=y_adv[i_tr:i_cal],
        x_eval=x_all[i_cal:],
        y_eval=y_adv[i_cal:],
        alpha=0.10,
        max_hard_cap_pct=float(risk.MAX_STOP_LOSS_PCT),
        min_trail_floor_pct=0.00175,
        random_state=122,
    )

    lgb_full = lgb.LGBMRegressor(
        n_estimators=48,
        max_depth=3,
        learning_rate=0.05,
        num_leaves=7,
        min_child_samples=10,
        n_jobs=2,
        random_state=122,
        verbosity=-1,
    )
    lgb_full.fit(x_all, y_ret)
    stage_dir.mkdir(parents=True, exist_ok=True)
    lgb_path = stage_dir / "meta_lgbm.txt"
    lgb_full.booster_.save_model(str(lgb_path))

    meta_thr = float(np.quantile(val_score, float(best["meta_quantile"])))
    conformal_mean_trail = Decimal(str(conformal_bounds["mean_conformal_trailing_pct"]))
    per_symbol_cal: dict[str, dict[str, Any]] = {}
    for sym in SYMBOLS:
        sub = tuning_df.filter(pl.col("symbol") == sym)
        if sub.is_empty():
            raise ValueError(f"missing tuning bars for {sym}")
        med_close_raw = sub.select(pl.col("c").cast(pl.Float64).median()).item()
        med_natr_raw = sub.select(pl.col("natr").cast(pl.Float64).drop_nulls().median()).item()
        med_close = float(med_close_raw) if med_close_raw is not None else 20.0
        med_natr = max(0.002, min(0.02, float(med_natr_raw) if med_natr_raw is not None else 0.015))
        spec = eng.compute_non_noise_min_trail_spec(
            symbol=sym,
            entry_price=Decimal(f"{max(1.0, med_close):.4f}"),
            side="LONG",
            session="RTH",
            natr_pct=Decimal(f"{med_natr:.6f}"),
            spread_bps=Decimal("5.0"),
            archetype="EARLY_EP_MOMENTUM_BURST",
            venue_profile="ALPACA_PAPER_1000",
            cost_bps_per_side=eng.TCA_CALIBRATED_COST_BPS_1X,
        )
        base_mt = Decimal(str(spec["non_noise_min_trail_pct"]))
        blended = min(
            risk.MAX_STOP_LOSS_PCT,
            max(base_mt, Decimal("0.5") * (base_mt + conformal_mean_trail)),
        )
        per_symbol_cal[sym] = {
            "median_close_tuning": round(med_close, 4),
            "median_1m_natr_tuning": round(med_natr, 6),
            "base_min_trailing_pct": str(base_mt),
            "conformal_mean_trailing_pct": str(conformal_mean_trail),
            "min_trailing_pct": str(blended.quantize(Decimal("0.000001"))),
            "ultra_liquid_tier": bool(spec["ultra_liquid_tier"]),
            "adaptive_breakeven_trigger_pct": str(spec["adaptive_breakeven_trigger_pct"]),
        }

    return {
        "tuning_candidates_count": int(cands.height),
        "tuning_max_day": max_day,
        "gbdt_shap_tuning": {
            "lgbm_oos_corr": gbdt_shap["lgbm_oos_corr"],
            "catboost_oos_corr": gbdt_shap["catboost_oos_corr"],
            "ensemble_oos_corr": gbdt_shap["ensemble_oos_corr"],
            "top_feature": gbdt_shap["top_feature"],
            "shap_mean_abs_importance": gbdt_shap["shap_mean_abs_importance"],
        },
        "optuna_tuning": {
            "n_trials": len(opt_study.trials),
            "best_value_bps": round(float(opt_study.best_value), 4),
            "best_params": best,
        },
        "conformal_summary": {
            "method": conformal_bounds["method"],
            "alpha": conformal_bounds["alpha"],
            "cal_empirical_coverage": conformal_bounds["cal_empirical_coverage"],
            "eval_empirical_coverage": conformal_bounds["eval_empirical_coverage"],
            "mean_interval_width": conformal_bounds["mean_interval_width"],
            "mean_conformal_trailing_pct": conformal_bounds["mean_conformal_trailing_pct"],
            "mapie_version": conformal_bounds["mapie_version"],
        },
        "adverse_selection_watch_symbols": adverse_watch_symbols,
        "meta_threshold": round(meta_thr, 8),
        "mtf_sync_min": float(best["mtf_sync_min"]),
        "winner_cooldown_secs": int(best["winner_cooldown_secs"]),
        "adverse_cut_mult": float(best["adverse_cut_mult"]),
        "per_symbol_min_trailing_calibration": per_symbol_cal,
        "frozen_model_sha256": {"meta_lgbm.txt": sha(lgb_path)},
    }


def decisions(
    panel_df: pl.DataFrame, *, meta_cfg: dict[str, Any], stage_dir: Path = STAGE
) -> tuple[dict[tuple[str, str], dict], dict[str, dict[str, int]]]:
    """Build causal A/B decision tapes combining MTF sync, AVWAP, and frozen markout filter."""
    import lightgbm as lgb

    tapes: dict[tuple[str, str], dict] = {
        (rule, book): {sym: {} for sym in SYMBOLS} for rule in RULES for book in BOOKS
    }
    stats: dict[str, dict[str, int]] = {
        book: {
            "raw_early_triggers": 0,
            "raw_climax_turns": 0,
            "blocked_regime": 0,
            "blocked_mtf_sync": 0,
            "blocked_adverse_watch": 0,
            "blocked_meta_markout": 0,
            "primary_admitted": 0,
            "control_admitted": 0,
        }
        for book in BOOKS
    }
    cands = extract_candidate_rows(panel_df, with_tuning_targets=False)
    if cands.is_empty():
        return tapes, stats

    x_mat = cands.select(META_FEATURES).to_numpy().astype(float)
    booster = lgb.Booster(model_file=str(stage_dir / "meta_lgbm.txt"))
    lgb_threads = disc._env_positive_int("TIER0_LGBM_THREADS", 2, max_val=2)
    scores = np.asarray(booster.predict(x_mat, num_threads=lgb_threads), dtype=float).reshape(-1)
    meta_thr = float(meta_cfg["meta_threshold"])
    mtf_min = float(meta_cfg["mtf_sync_min"])
    watch_syms = set(meta_cfg.get("adverse_selection_watch_symbols") or ())

    for idx, row in enumerate(cands.iter_rows(named=True)):
        sym, ts = str(row["symbol"]), int(row["t_close_ns"])
        early_sign = int(row["early_sign"])
        climax_sign = int(row["climax_sign"])
        is_first_early = bool(row["is_first_early"])
        reg = int(row["regime"])
        quality = str(row["quality"])
        natr_f = float(row["natr"])
        avwap_rec = bool(row["avwap_reclaim"])
        wick = float(row["wick_reclaim_ratio"])
        meta_s = float(scores[idx])

        # Control: baseline aggressive collar unfiltered (blocks only explicit opposite regime)
        if early_sign != 0 and is_first_early:
            ctrl_book = "LONG" if early_sign == 1 else "SHORT"
            if not (reg == -early_sign and quality == "fresh"):
                tapes[CONTROL, ctrl_book][sym][ts] = (
                    early_sign,
                    0,
                    reg if quality == "fresh" else 0,
                    natr_f,
                )
                stats[ctrl_book]["control_admitted"] += 1

        # Primary: regime + MTF sync + anti-adverse-selection structural watch + frozen markout
        if early_sign != 0 and is_first_early:
            book = "LONG" if early_sign == 1 else "SHORT"
            mtf_sync = float(row["mtf_long_sync"] if early_sign == 1 else row["mtf_short_sync"])
            stats[book]["raw_early_triggers"] += 1
            if not (quality == "fresh" and reg == early_sign):
                stats[book]["blocked_regime"] += 1
            elif mtf_sync < mtf_min:
                stats[book]["blocked_mtf_sync"] += 1
            elif sym in watch_syms and not (avwap_rec or wick * float(early_sign) > 0.0):
                stats[book]["blocked_adverse_watch"] += 1
            elif meta_s < meta_thr:
                stats[book]["blocked_meta_markout"] += 1
            else:
                tapes[PRIMARY, book][sym][ts] = (early_sign, 0, reg, natr_f)
                stats[book]["primary_admitted"] += 1

        if climax_sign != 0:
            turn_book = "LONG" if climax_sign == 1 else "SHORT"
            opp_book = "SHORT" if climax_sign == 1 else "LONG"
            mtf_turn = float(row["mtf_long_sync"] if climax_sign == 1 else row["mtf_short_sync"])
            stats[turn_book]["raw_climax_turns"] += 1
            if (
                ts not in tapes[PRIMARY, turn_book][sym]
                and quality == "fresh"
                and reg != -climax_sign
                and mtf_turn >= mtf_min
                and meta_s >= meta_thr
            ):
                tapes[PRIMARY, turn_book][sym][ts] = (0, climax_sign, reg, natr_f)
            if ts not in tapes[PRIMARY, opp_book][sym]:
                tapes[PRIMARY, opp_book][sym][ts] = (
                    0,
                    climax_sign,
                    reg if quality == "fresh" else 0,
                    natr_f,
                )

    return tapes, stats


class H122Strategy(opening.OpeningStrategy):
    """H122 strategy: passive-midpoint OTO collar, winner-fast re-entry & adverse cut."""

    def configure_h122(
        self,
        *,
        use_passive_collar: bool,
        use_adverse_cut: bool,
        use_climax_flatten: bool,
        calibrated_min_trail: Decimal | None,
        adverse_cut_mult: float = 0.45,
    ) -> None:
        self._use_passive_collar = bool(use_passive_collar)
        self._use_adverse_cut = bool(use_adverse_cut)
        self._use_climax_flatten = bool(use_climax_flatten)
        self._calibrated_min_trail = calibrated_min_trail
        self._adverse_cut_mult = Decimal(str(adverse_cut_mult))
        self._entry_bar_ts: int | None = None
        self._last_bar_mid: Decimal | None = None
        self.adverse_cut_exits = 0
        self.climax_flatten_exits = 0
        self.passive_collar_entries = 0

    def _apply_signal(self, iid, sig, cl, ts, sess, pos):
        dt = eng._et_dt(ts)
        day = dt.date().isoformat()
        if dt.hour * 60 + dt.minute >= 594:
            self._cutoff_day = day
            self._pending_side = None
            self._reversing = False
            self._cancel_resting_entries(iid)
            if pos is not None:
                self._flatten(iid, sess)
            return True
        if ts not in self.tape:
            return eng.SignalExecutionStrategy._apply_signal(self, iid, sig, cl, ts, sess, pos)
        ignition, turn, _reg, natr = self.tape[ts]
        self.current_natr = natr
        book_sign = 1 if self.book == "LONG" else -1
        desired: int | None = None
        if pos is not None:
            cur = 1 if pos.is_long else -1
            if self._use_climax_flatten and turn == -cur:
                self.climax_flatten_exits += 1
                desired = 0
            return eng.SignalExecutionStrategy._apply_signal(self, iid, desired, cl, ts, sess, pos)
        if ignition == book_sign or (self._use_climax_flatten and turn == book_sign):
            desired = book_sign
        return eng.SignalExecutionStrategy._apply_signal(self, iid, desired, cl, ts, sess, pos)

    def _submit_passive_oto_entry(
        self, iid: nm.InstrumentId, side: eng.Side, ref: Decimal, ts_ns: int, *, re: bool = False
    ) -> bool:
        """Submit tight 5 bps passive-midpoint OTO entry while keeping hard OTO stop protection."""
        if re and (self._halt_triggered or not self.breaker.allow_entry()):
            return False
        if re and self._last_closed_side == side:
            if self.cfg.min_reentry_lock_tier > 0 and not self._last_closed_profit_lock_eligible:
                self.reentry_loser_blocks += 1
                return False
            cd_ns = self.cfg.reentry_cooldown_secs * 1_000_000_000
            no_cd = self._last_closed_ts_ns >= 0 and ts_ns - self._last_closed_ts_ns < cd_ns
            mx = self.cfg.max_reentries
            at_max = mx is not None and self._reentry_count >= mx
            if not self.cfg.auto_reentry or no_cd or at_max:
                return False
        if not self.cfg.semi_auto_confirmed:
            return False
        sess, prof = self._sess_prof(ts_ns)
        if sess != "RTH" or (side == "SHORT" and not self.cfg.shortable):
            return False
        _, spx = eng._hard_stop(ref, side, prof)
        qty = risk.size_position_by_risk(
            equity=max(Decimal("0.01"), self._equity()),
            entry_price=ref,
            stop_price=spx,
            max_notional_pct=Decimal("0.20") * prof.max_notional_scale,
        )
        if qty <= 0 or not self.rate_budget.try_consume(float(ts_ns) / 1e9, is_exit=False):
            return False
        self._pending_side = None
        mid = self._last_bar_mid if self._last_bar_mid is not None else ref
        mid_ref = min(ref, mid) if side == "LONG" else max(ref, mid)
        lim_raw = eng.compute_collared_entry_limit_price(mid_ref, side, PASSIVE_COLLAR_PCT)
        lim_px = eng._to_increment(lim_raw, self.price_increment, up=(side == "SHORT"))
        _, hard_sl = eng._hard_stop(lim_px, side, prof)
        sl_px = eng._to_increment(hard_sl, self.price_increment, up=(side == "LONG"))
        olid = self.order_factory.generate_order_list_id()
        e_cid = self.order_factory.generate_client_order_id()
        s_cid = self.order_factory.generate_client_order_id()
        tid = self.trader_id or nm.TraderId("BACKTESTER-001")
        tags = [f"SESSION={sess}", "ENTRY_OTO", "PASSIVE_MID_COLLAR"]
        os_side = nm.OrderSide.BUY if side == "LONG" else nm.OrderSide.SELL
        exit_side = nm.OrderSide.SELL if side == "LONG" else nm.OrderSide.BUY
        entry_ord = nm.LimitOrder(
            trader_id=tid,
            strategy_id=self.strategy_id,
            instrument_id=iid,
            client_order_id=e_cid,
            order_side=os_side,
            quantity=nm.Quantity.from_int(qty),
            price=self._fmt(lim_px),
            time_in_force=nm.TimeInForce.DAY,
            post_only=False,
            reduce_only=False,
            quote_quantity=False,
            init_id=UUID4(),
            ts_init=ts_ns,
            order_list_id=olid,
            contingency_type=nm.ContingencyType.OTO,
            linked_order_ids=[s_cid],
            tags=tags,
        )
        emu_trig = (
            nm.TriggerType.DEFAULT if self.cfg.emulate_oto_stop else nm.TriggerType.NO_TRIGGER
        )
        stop_ord = nm.StopMarketOrder(
            trader_id=tid,
            strategy_id=self.strategy_id,
            instrument_id=iid,
            client_order_id=s_cid,
            order_side=exit_side,
            quantity=nm.Quantity.from_int(qty),
            trigger_price=self._fmt(sl_px),
            trigger_type=nm.TriggerType.LAST_PRICE,
            time_in_force=nm.TimeInForce.GTC,
            reduce_only=False,
            quote_quantity=False,
            init_id=UUID4(),
            ts_init=ts_ns,
            order_list_id=olid,
            parent_order_id=e_cid,
            emulation_trigger=emu_trig,
            tags=[f"SESSION={sess}", eng.EXIT_TAG],
        )
        self.rth_limit_oto_entries += 1
        self.passive_collar_entries += 1
        self.stops_attached += 1
        self._stop_session = sess
        self.submit_order_list([entry_ord, stop_ord])
        if re:
            if self._last_closed_side == side:
                self.auto_reentries += 1
                self._reentry_count += 1
            self._last_closed_side = None
        return True

    def _submit_entry(self, iid, side, ref, ts_ns, *, re: bool = False):
        if self.coordinator is None:
            raise RuntimeError("missing shared daily fuse")
        dt = eng._et_dt(ts_ns)
        day = dt.date().isoformat()
        if self._cutoff_day == day or dt.hour * 60 + dt.minute >= 594:
            return False
        if (not re and ts_ns not in self.tape) or not self.coordinator.check_and_latch(ts_ns):
            return False
        r = min(risk.MAX_STOP_LOSS_PCT, Decimal("1.5") * Decimal(str(self.current_natr)))
        self.session_protection["RTH"] = replace(
            eng.SESSION_PROTECTION_24X5["RTH"],
            initial_max_loss_pct=r,
            breakeven_trigger_pct=r,
            natr_trail_mult=Decimal("1.5"),
        )
        submitted = (
            self._submit_passive_oto_entry(iid, side, ref, ts_ns, re=re)
            if self._use_passive_collar
            else eng.SignalExecutionStrategy._submit_entry(self, iid, side, ref, ts_ns, re=re)
        )
        if submitted:
            self.entries.append((self.sym, ts_ns, 1 if side == "LONG" else -1))
        return submitted

    def on_position_opened(self, event):
        super().on_position_opened(event)
        self._entry_bar_ts = int(event.ts_event)

    def on_bar(self, bar):
        self._just_submitted_flatten_cid = None
        self._last_bar_mid = (Decimal(str(bar.high)) + Decimal(str(bar.low))) / Decimal("2")
        ts = int(bar.ts_event)
        if ts <= getattr(self, "_idle_until", 0):
            self.bars_processed += 1
            self._last_close_bar = bar.close
            return
        super().on_bar(bar)
        iid = self.bar_type.instrument_id
        pos = self._open_pos(iid)
        if (
            self._use_adverse_cut
            and pos is not None
            and not self._closing
            and self._cur_trade_lock_tier == 0
            and self._entry_bar_ts is not None
            and ts > self._entry_bar_ts
        ):
            entry = Decimal(str(pos.avg_px_open))
            cl = Decimal(str(bar.close))
            if entry > Decimal("0"):
                r_stop = min(
                    risk.MAX_STOP_LOSS_PCT, Decimal("1.5") * Decimal(str(self.current_natr))
                )
                floor = self._calibrated_min_trail or Decimal("0.00175")
                adverse_thr = min(r_stop, max(floor, self._adverse_cut_mult * r_stop))
                adverse_move = ((entry - cl) / entry) if pos.is_long else ((cl - entry) / entry)
                if adverse_move >= adverse_thr:
                    self.adverse_cut_exits += 1
                    sess = self._sess_prof(ts)[0]
                    self._flatten(iid, sess)
                    pos = self._open_pos(iid)
        dt = eng._et_dt(ts)
        if dt.hour * 60 + dt.minute >= 594 and pos is None and not self._active_orders(iid):
            self._idle_until = (
                int(dt.replace(hour=16, minute=0, second=0, microsecond=0).timestamp())
                * 1_000_000_000
            )


def replay(
    panel: opening.Panel,
    tape: dict,
    book: str,
    multiple: int,
    *,
    primary_arm: bool,
    per_symbol_min_trail: dict[str, dict[str, Any]] | None = None,
    adverse_cut_mult: float = 0.45,
    winner_cooldown_secs: int = 15,
    actions: tuple = (),
    sheet: Path | None = None,
) -> dict:
    """Execute one NautilusTrader v2 replay for an H122 arm, leg, and cost multiple."""
    cost = eng.TCA_CALIBRATED_COST_BPS_1X * multiple
    venue = "ALPACA_PAPER_1000"
    modules = sim_modules.build_us_equities_sim_modules(
        corp_actions_config=sim_modules.PitCorporateActionsConfig(
            actions=actions, as_of_date_iso=panel.days[-1]
        )
    )
    fill, lat, fee, fidelity = eng.build_sota_fill_and_latency_models(
        venue_profile=venue, cost_bps_per_side=cost, modules=modules, random_seed=122
    )
    types = {s: f"{s}.XNAS-1-MINUTE-LAST-EXTERNAL" for s in tape}
    run_id = "h122"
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
        strats = []
        coordinator = opening.BookDrawdownCoordinator()
        for ix, (sym, bt) in enumerate(types.items()):
            cal_mt = (
                Decimal(str(per_symbol_min_trail[sym]["min_trailing_pct"]))
                if primary_arm and per_symbol_min_trail and sym in per_symbol_min_trail
                else None
            )
            st = H122Strategy(
                eng.SignalExecutionConfig(
                    nm.BarType.from_str(bt),
                    strategy_id=nm.StrategyId(f"H122-{sym}"),
                    order_id_tag=f"{ix:03d}",
                    cost_bps_per_side=cost,
                    venue_profile=venue,
                    enable_native_5m_bars=False,
                    rth_entry_mode="COLLARED_LIMIT_OTO",
                    emulate_oto_stop=True,
                    enable_half_r_micro_lock=False,
                    r_lock_preset="breathing_compound",
                    min_trailing_pct_override=cal_mt,
                    enable_non_noise_fast_sell=primary_arm,
                    semi_auto_confirmed=True,
                    auto_reverse=False,
                    auto_reentry=primary_arm,
                    reentry_cooldown_secs=winner_cooldown_secs if primary_arm else 60,
                    min_reentry_lock_tier=1,
                    shortable=sym != "SOXS",
                )
            )
            st.configure_h122(
                use_passive_collar=primary_arm,
                use_adverse_cut=primary_arm,
                use_climax_flatten=primary_arm,
                calibrated_min_trail=cal_mt,
                adverse_cut_mult=adverse_cut_mult,
            )
            st.bind(sym, book, 1.5, tape[sym], coordinator=coordinator)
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
                title=f"H122 {sheet.stem}",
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
            "adverse_cut_exits": sum(st.adverse_cut_exits for st in strats),
            "climax_flatten_exits": sum(st.climax_flatten_exits for st in strats),
            "passive_collar_entries": sum(st.passive_collar_entries for st in strats),
            "auto_reentries_total": sum(st.auto_reentries for st in strats),
            "reentry_loser_blocks": sum(st.reentry_loser_blocks for st in strats),
            "fast_sell_exits": sum(st.fast_sell_exits for st in strats),
            "unprotected_shares_count": max(eof, *(st.max_uncovered for st in strats)),
            "max_shares_without_working_stop": max(st.max_without_stop for st in strats),
            "eof_unprotected_shares": eof,
            "open_positions_at_eof": len(positions),
            "outside_window_exposures": sum(st.gap_exposures for st in strats),
            "unallocated_borrow_usd": 0.0,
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
    """Load split catalog bars with completed prior-1D context + causal H122 MTF features."""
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
        if sym in SYMBOLS and not df.filter(c("minute") <= 600).height:
            raise ValueError(f"{split}: incomplete opening session coverage {sym}")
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
    daily_ctx = _compute_prior_daily_context(raw_all)
    return opening.Panel(dst or src, features(raw_all, daily_ctx=daily_ctx), days, n_bars)


def register():
    """Fit & freeze all pre-Holdout H122 MTF/markout/conformal calibrations on tuning."""
    tuning = load_panel("tuning", None)
    cal = calibrate_preholdout(tuning.x, stage_dir=STAGE)
    k = ledger_k(LEDGER)
    doc = BASE | {
        "schema_version": "tier0.h122.preregistration.v1",
        "registered_at_utc": opening.now(),
        "prior_cumulative_K": k,
        "trials_planned": 4,
        "cumulative_K_if_run": k + 4,
        "universe": list(SYMBOLS),
        "benchmarks": list(BMS),
        "meta_features": list(META_FEATURES),
        "window_holdout": list(opening.WINDOWS["holdout"]),
        "window_tuning": list(opening.WINDOWS["tuning"]),
        **cal,
        "arms": {
            PRIMARY: {
                "early_window_et": "09:33..09:53",
                "mtf_intervals": ["1m", "5m", "15m", "1h", "1D"],
                "passive_midpoint_collar_bps": 5.0,
                "anti_adverse_selection_watch": True,
                "conformal_min_trail_calibration": True,
                "below_entry_adverse_cut": True,
                "asymmetric_winner_reentry": True,
                "min_reentry_lock_tier": 1,
            },
            CONTROL: {
                "early_window_et": "09:33..09:53",
                "mtf_intervals": ["1m"],
                "passive_midpoint_collar_bps": 35.0,
                "anti_adverse_selection_watch": False,
                "conformal_min_trail_calibration": False,
                "below_entry_adverse_cut": False,
                "asymmetric_winner_reentry": False,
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
                "lightgbm",
                "mapie",
                "shap",
                "optuna",
                "mlflow",
            )
        },
    }
    save_once(PREREG, doc)
    save_once(
        STAGE / "prereg_lock.json",
        {
            "hypothesis_id": HID,
            "prereg_sha256": sha(PREREG),
            "frozen_model_sha256": cal["frozen_model_sha256"],
        },
    )


def _native_job(rule, book, mult, path, days, total, tape, cal, adv_mult, win_cd, actions, digest):
    key = f"{rule}_{book}_{mult}x"
    print("Starting H122 native", key, flush=True)
    report = replay(
        opening.Panel(path, pl.DataFrame(), days, total),
        tape,
        book,
        mult,
        primary_arm=(rule == PRIMARY),
        per_symbol_min_trail=cal,
        adverse_cut_mult=adv_mult,
        winner_cooldown_secs=win_cd,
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
    print("H122 native complete", key, report["n_trades"], flush=True)
    return out_path.name, sha(out_path)


def evaluate(workers: int):
    """Open Holdout once and seal native NautilusTrader v2 replays and hftbacktest L1 receipts."""
    digest = verify_lock()
    if workers < 1:
        raise ValueError("workers must be positive")
    prereg_doc = read(PREREG)
    cal = prereg_doc["per_symbol_min_trailing_calibration"]
    adv_mult = float(prereg_doc["adverse_cut_mult"])
    win_cd = int(prereg_doc["winner_cooldown_secs"])
    save_once(STAGE / "holdout_started.json", {"prereg_sha256": digest, "utc": opening.now()})
    with tempfile.TemporaryDirectory(prefix="h122-") as tmp:
        panel = load_panel("holdout", Path(tmp))
        if set(panel.days) != set(panel.x["day"].unique()):
            raise ValueError("missing entire XNYS session")
        tapes, stats = decisions(panel.x, meta_cfg=prereg_doc, stage_dir=STAGE)
        raw_actions = opening.load_pit_corporate_actions(
            DATA / "prewall-lake", symbols=SYMBOLS, as_of_date_iso=opening.WALL
        )
        actions = causal_corporate_actions(raw_actions, allow_eod_close_inferred=False)
        audit = {
            "sessions": len(panel.days),
            "bars": panel.bars,
            "first": panel.days[0],
            "last": panel.days[-1],
            "opening_sessions_by_symbol": dict(
                panel.x.group_by("symbol").agg(pl.col("day").n_unique()).iter_rows()
            ),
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
                    cal,
                    adv_mult,
                    win_cd,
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
        "l1_markout": queue,
        "falsification": f,
        "submissions": len(run["entries"]),
    }


def attribution():
    """Render unmodified ml4t-diagnostic, skfolio CPCV, and tuning-only SHAP HTML tearsheets."""
    import lightgbm as lgb
    import shap
    from ml4t.diagnostic.visualization.backtest import generate_backtest_tearsheet

    tuning = load_panel("tuning", None)
    cands = extract_candidate_rows(tuning.x, with_tuning_targets=True)
    x_mat = cands.select(META_FEATURES).to_numpy().astype(float)
    y_mat = cands["signed_fwd_10m_net"].to_numpy().astype(float)
    lgbm_threads = research.study_thread_count(os.environ.get("TIER0_LGBM_THREADS", "2"))
    model = lgb.LGBMRegressor(
        n_estimators=32,
        max_depth=3,
        num_leaves=7,
        n_jobs=lgbm_threads,
        verbosity=-1,
        random_state=122,
    )
    model.fit(x_mat, y_mat)
    sample = x_mat[:: max(1, x_mat.shape[0] // 180)]
    contrib = research.lgbm_shap_contributions(model, sample, lgbm_threads)
    sv = shap.Explanation(
        values=contrib[:, :-1],
        base_values=contrib[:, -1],
        data=sample,
        feature_names=list(META_FEATURES),
    )
    SHEETS.mkdir(parents=True, exist_ok=True)
    shap.save_html(str(SHEETS / "shap_tuning_force.html"), shap.plots.force(sv[0]))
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
            title=f"H122 {b} primary daily realized equity",
            output_path=SHEETS / f"ml4t_{b}.html",
        )
    research._cpcv().plot_train_test_folds().write_html(str(SHEETS / "skfolio_cpcv.html"))


def publish(dossier, row, ledger, dest):
    """Fsync staged dossier, append & fsync ledger row, then hard-link canonical dossier."""
    if dest.exists():
        raise FileExistsError("final H122 dossier already exists")
    tmp = dest.with_suffix(".json.pending")
    save_once(tmp, dossier)
    ledger.write(
        json.dumps(row | {"dossier_sha256": sha(tmp)}, sort_keys=True, allow_nan=False) + "\n"
    )
    ledger.flush()
    os.fsync(ledger.fileno())
    os.link(tmp, dest)
    tmp.unlink()


def recover(ledger_path: Path, dest: Path):
    """Quarantine unauthenticated orphan .pending files or finish publishing authenticated ones."""
    with ledger_path.open("r") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        rows = [r for line in stream if (r := json.loads(line)).get("hypothesis_id") == HID]
        pending = dest.with_suffix(".json.pending")
        if not rows:
            if pending.exists() and not dest.exists():
                pending.rename(dest.with_name(f"{pending.name}.orphan.{os.getpid()}"))
            raise ValueError("ledger does not authenticate dossier")
        source = dest if dest.exists() else pending
        if len(rows) != 1 or rows[0].get("dossier_sha256") != sha(source):
            raise ValueError("ledger does not authenticate dossier")
        if not dest.exists():
            os.link(pending, dest)
        if pending.exists():
            if sha(pending) != sha(dest):
                raise ValueError("conflicting pending dossier")
            pending.unlink()


def finalize():
    """Verify sealed Holdout receipts, compute 6-gate metrics, render sheets, publish dossier."""
    lock = verify_lock()
    if DOSSIER.exists() or DOSSIER.with_suffix(".json.pending").exists():
        raise FileExistsError("final or pending dossier: verify/recover instead")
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
        raise ValueError("unsealed H122 receipts")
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
        raise ValueError("unexpected or missing H122 tearsheets")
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
            b: "KEEP"
            if all(
                v["safe"] and v["gates_passed_count"] == 6 and v["beats_other"]
                for v in results[PRIMARY][b].values()
            )
            else "DISCARD"
            for b in BOOKS
        }
        verdict = "KEEP" if all(v == "KEEP" for v in legs.values()) else "DISCARD"
        accounting = {"prior_cumulative_K": prior, "trials_evaluated": 4, "cumulative_K_after": k}
        d = BASE | {
            "schema_version": "tier0.h122.dossier.v1",
            "generated_at_utc": opening.now(),
            "prereg_sha256": lock,
            "verdict": verdict,
            "per_leg_verdict": legs,
            "trial_accounting": accounting,
            "tuning_calibrations": {
                "gbdt_shap_tuning": prereg_doc["gbdt_shap_tuning"],
                "optuna_tuning": prereg_doc["optuna_tuning"],
                "conformal_summary": prereg_doc["conformal_summary"],
                "adverse_selection_watch_symbols": prereg_doc["adverse_selection_watch_symbols"],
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
            raise ValueError("K drift during H122 scoring")
        stream.seek(0, os.SEEK_END)
        publish(d, row, stream, DOSSIER)


def _push_xerj_h122_lesson(
    xerj_url: str, dossier: dict[str, Any], dossier_sha: str
) -> dict[str, Any]:
    """Push verified H122 lesson into XERJ tier0-compounding-lessons via stdlib http.client."""
    parsed = urllib.parse.urlparse(xerj_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Unsupported XERJ URL: {xerj_url}")
    doc_id = f"h122-{dossier['verdict'].lower()}-{dossier_sha[:12]}"
    safe_id = urllib.parse.quote(doc_id, safe="-_.")
    endpoint_path = f"{parsed.path.rstrip('/')}/tier0-compounding-lessons/_doc/{safe_id}"
    payload = {
        "hypothesis_id": HID,
        "verdict": dossier["verdict"],
        "per_leg_verdict": dossier["per_leg_verdict"],
        "trial_accounting": dossier["trial_accounting"],
        "dossier_sha256": dossier_sha,
        "prereg_sha256": dossier["prereg_sha256"],
        "tuning_calibrations": dossier["tuning_calibrations"],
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


def upload_host(
    *,
    optuna_db_path: Path | None = None,
    mlflow_tracking_uri: str | None = None,
    experiment_id: str = "17",
    xerj_url: str | None = None,
) -> dict[str, Any]:
    """Idempotently record sealed H122 Optuna trials, MLflow Exp 17 run, and XERJ lesson."""
    import optuna
    from mlflow.tracking import MlflowClient

    recover(LEDGER, DOSSIER)
    lock = verify_lock()
    d = read(DOSSIER)
    digest = sha(DOSSIER)
    if d["prereg_sha256"] != lock:
        raise ValueError("unbound H122 dossier")
    forbidden_prefix = "/" + "home/sota/"
    if set(d["tearsheets"]) != set(EXPECTED_TEARSHEETS) or {
        p.name for p in SHEETS.iterdir()
    } != set(EXPECTED_TEARSHEETS):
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
        if study.user_attrs.get("dossier_sha256", digest) != digest:
            raise ValueError("existing Optuna study conflicts with dossier SHA")
        study.set_user_attr("dossier_sha256", digest)
        study.set_user_attr("prereg_sha256", lock)
        for r in RULES:
            for b in BOOKS:
                key = f"H122.{r}.{b}"
                attrs = {
                    "h122_key": key,
                    "arm": r,
                    "leg": b,
                    "dossier_sha256": digest,
                    "prereg_sha256": lock,
                }
                value = d["arms"][r][b]["1x"]["mean_daily_net_usd"]
                existing = [t for t in study.trials if t.user_attrs.get("h122_key") == key]
                if existing and (
                    len(existing) != 1
                    or existing[0].user_attrs != attrs
                    or existing[0].value != value
                ):
                    raise ValueError(f"Optuna trial conflict: {key}")
                if not existing:
                    study.add_trial(optuna.trial.create_trial(value=value, user_attrs=attrs))

        resolved_mlflow_uri = resolve_mlflow_tracking_uri(explicit=mlflow_tracking_uri)
        resolved_xerj_url = resolve_xerj_url(explicit=xerj_url)
        client = MlflowClient(tracking_uri=resolved_mlflow_uri)
        if client.get_experiment(experiment_id).lifecycle_stage != "active":
            raise ValueError(f"MLflow experiment {experiment_id} unavailable")
        hits = client.search_runs([experiment_id], filter_string=f"tags.h122_digest = '{digest}'")
        if len(hits) > 1:
            raise ValueError("ambiguous MLflow run")
        run = (
            hits[0]
            if hits
            else client.create_run(
                experiment_id, tags={"h122_digest": digest, "mlflow.runName": HID}
            )
        )
        rid = run.info.run_id
        if run.data.tags.get("h122_complete") != digest:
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
                            "adverse_cut_exits",
                            "climax_flatten_exits",
                            "passive_collar_entries",
                            "auto_reentries_total",
                        ):
                            client.log_metric(rid, f"{arm}.{book}.{cost}.{m_key}", r_doc[m_key])
            for artifact in (DOSSIER, PREREG):
                client.log_artifact(rid, str(artifact))
            for fname in sorted(EXPECTED_TEARSHEETS):
                client.log_artifact(rid, str(SHEETS / fname), artifact_path="tearsheets")
            client.set_terminated(rid)
            client.set_tag(rid, "h122_complete", digest)

        xerj_res = _push_xerj_h122_lesson(resolved_xerj_url, d, digest)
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
