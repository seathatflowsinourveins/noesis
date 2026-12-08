#!/usr/bin/env python3
"""Pre-Wall (<= 2026-10-15) H112 Full-Philosophy Dual-Leg + Auto-Reverse / 60s Re-Entry Study.

Preregistered and locked in `evals/prewall_h112_prereg.json` (`<= 6` arms, `K: 1,752 -> 1,758`,
`HLZ t = 4.8065`):
1. Applies Tuning-verified H111 leak fixes (`<= 2025-10-31`, ZERO Holdout peeking):
   - SHORT: strict squeeze-tail veto (`df6` Reg-SHO == 0, `short_exempt <= 1.2%`,
     `si_to_shares <= 20%`, `dtc <= 7.0`, `dvol >= $25M`, `log_mktcap >= 20.7`,
     `prior_ret_5d in [0.18, 0.75]`, L1 entry spread `<= 35 bps`) + passive VWAP/lower-high retest
     + SPY/QQQ excess-return residual target `y_resid`.
   - LONG: focused Stage-2 tight VCP/Coil (`coil <= 0.65`, `vdu <= 0.80`, near 20d high,
     `prior_ret_20d >= 4%`, `prior_ret_5d <= 12%`) OR liquid positive-gap 8-K Item 2.02/1.01 EP
     (`gap in [3%, 20%]`), zero 30d S-3/424B5/S-1 dilution, `prev_hy_oas <= 4.2`, `regime >= 0`,
     `close > open`, ranked on SPY/QQQ excess-return residual `y_resid`.
2. Trains GPU `CatBoost` + `LightGBM` + `SHAP`/`shapiq` top-12 orthogonal pruning + `MAPIE 1.6.0`
   `SplitConformalRegressor` strictly on Tuning (`<= 2025-10-31`, 6-day purge gap).
3. Evaluates 6 preregistered arms on Tuning (`A01..A03` independent legs with `auto_reentry=True,
   reentry_cooldown_secs=60`; `A04..A06` Full-Philosophy Combined Engine Replay with
   `auto_reverse=True` flatten-first climax reverse + `auto_reentry=True, 60s cooldown`).
4. Runs single-pass Untouched Holdout (`2025-11-11..2026-10-15`) across Independent LONG,
   Independent SHORT, Full-Philosophy Combined Auto-Reverse Replay (`auto_reverse_delta`,
   `auto_reverses`, `auto_reentries`, `unprotected_shares_count == 0`), real Rust `hftbacktest` L1
   (`>= 36` slices/leg), `2022-2023` Bear Stress Block, canonical 6-gate falsification (ZERO gate
   relaxation), 4 unmodified `nautilus_dark` tearsheets, `MLflow :5000`, atomic `+6` ledger append,
   and `/mnt/z/sota-data/manifests/h112_prewall_dossier.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from datetime import time as dt_time
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
from nautilus_trader import model as nm
from nautilus_trader.backtest import (
    BacktestDataConfig,
    BacktestEngineConfig,
    BacktestNode,
    BacktestRunConfig,
)
from nautilus_trader.common import LoggerConfig, LogLevel
from nautilus_trader.persistence import DataCatalogConfig, ParquetDataCatalog

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.resolve_tailnet_host import (  # noqa: E402
    resolve_mlflow_tracking_uri,
    resolve_tearsheets_base_url,
)
from scripts.run_h111_prewall_study import (  # noqa: E402
    BEAR_CORE_TRADED,
    BEAR_INVERSE_HEDGES,
    DEFAULT_BEAR_CATALOG_DIR,
    DEFAULT_LAKE_ROOT,
    DEFAULT_LEDGER_PATH,
    DEFAULT_TEARSHEET_DIR,
    EXPECTED_RISK_SHA256,
    PREWALL_CUTOFF_ISO,
    REGIME_BENCHMARKS,
    BlendedGbdtEstimator,
    _append_trial_ledger,
    _evaluate_leg_six_gates,
    _sha256_file,
    ensure_bear_2022_2023_catalog,
    read_prior_ledger_cumulative_k,
    verify_risk_kernel_sha256,
)
from scripts.run_sim_backtest_tearsheet_suite import (  # noqa: E402
    build_causal_multi_session_signals,
    populate_nautilus_parquet_catalog,
)

from tier0_sota import discovery as disc  # noqa: E402
from tier0_sota import engine as eng  # noqa: E402
from tier0_sota import provenance as prov  # noqa: E402
from tier0_sota import research as res  # noqa: E402

ET_TZ = ZoneInfo("America/New_York")
SCHEMA_VERSION = "tier0.prewall-h112-falsification-dossier.v1"
MAX_H112_ARMS = 6

DEFAULT_PREREG_PATH = REPO_ROOT / "evals" / "prewall_h112_prereg.json"
DEFAULT_DOSSIER_PATH = disc.DEFAULT_DATA_ROOT / "manifests" / "h112_prewall_dossier.json"
DEFAULT_H111_DOSSIER_PATH = disc.DEFAULT_DATA_ROOT / "manifests" / "h111_prewall_dossier.json"
DEFAULT_MLFLOW_URI = resolve_mlflow_tracking_uri()
DEFAULT_MLFLOW_EXPERIMENT = "tier0-sota-h112-falsification"
DEFAULT_L1_MAX_SPREAD_BPS = 35.0
_QL = LoggerConfig(stdout_level=LogLevel.OFF, bypass_logging=True)


def _log_stage(msg: str) -> None:
    ts = datetime.now(UTC).strftime("%H:%M:%S")
    print(f"[h112 {ts}Z] {msg}", file=sys.stderr, flush=True)


def load_h112_preregistration(path: Path = DEFAULT_PREREG_PATH) -> tuple[dict[str, Any], str]:
    """Load H112 preregistration JSON and fail closed on cutoff, paper-only, or arm-cap (<= 6)."""
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    doc = json.loads(raw.decode("utf-8"))
    cutoff = str(doc.get("prewall_cutoff_iso", ""))
    disc.assert_pre_wall_date(cutoff)
    if doc.get("paper_only") is not True or doc.get("live_execution_enabled") is not False:
        raise ValueError("H112 preregistration failed paper_only / live_execution_enabled check")
    arms = doc.get("candidate_arms")
    if not isinstance(arms, list) or not (1 <= len(arms) <= MAX_H112_ARMS):
        raise ValueError(
            f"H112 preregistration must declare 1..{MAX_H112_ARMS} arms, got "
            f"{len(arms) if isinstance(arms, list) else type(arms).__name__}"
        )
    return doc, sha


def apply_h112_leg_filters(panel_df: pl.DataFrame) -> pl.DataFrame:
    """Attach SPY/QQQ excess residual targets and strict H112 focused LONG/SHORT filters."""
    if panel_df.is_empty():
        return panel_df.with_columns(
            [
                pl.lit(0.0).alias("bm_fwd3_bps"),
                pl.lit(0.0).alias("bm_fwd5_bps"),
                pl.lit(0.0).alias("resid3_bps"),
                pl.lit(0.0).alias("resid5_bps"),
                pl.lit(False).alias("h112_long_eligible"),
                pl.lit(False).alias("h112_short_eligible"),
            ]
        )

    bm = (
        panel_df.filter(pl.col("symbol").is_in(["SPY", "QQQ"]))
        .group_by("trade_date")
        .agg(
            [
                pl.col("fwd3_oc_bps").mean().alias("bm_fwd3_bps"),
                pl.col("fwd5_oc_bps").mean().alias("bm_fwd5_bps"),
            ]
        )
    )
    out = panel_df.join(bm, on="trade_date", how="left").with_columns(
        [
            pl.col("bm_fwd3_bps").fill_null(0.0),
            pl.col("bm_fwd5_bps").fill_null(0.0),
        ]
    )
    out = out.with_columns(
        [
            (pl.col("fwd3_oc_bps") - pl.col("bm_fwd3_bps")).alias("resid3_bps"),
            (pl.col("fwd5_oc_bps") - pl.col("bm_fwd5_bps")).alias("resid5_bps"),
            (
                (pl.col("has_dilution_30d_pit") == 0)
                & (pl.col("prev_hy_oas").fill_null(3.5) <= 4.2)
                & (
                    (
                        (
                            (pl.col("has_8k_202_ep_pit") == 1)
                            | (pl.col("has_8k_101_catalyst_pit") == 1)
                        )
                        & (pl.col("open_gap_pct") >= 0.03)
                        & (pl.col("open_gap_pct") <= 0.20)
                        & (pl.col("mean_20d_dvol") >= 50_000_000.0)
                        & (pl.col("pit_log_mktcap").fill_null(0.0) >= 21.5)
                    )
                    | (
                        (pl.col("coil_5d_20d_range_ratio") <= 0.65)
                        & (pl.col("vdu_5d_20d_ratio") <= 0.80)
                        & (pl.col("prev_close_to_20d_high") >= -0.035)
                        & (pl.col("prior_ret_20d") >= 0.04)
                        & (pl.col("prior_ret_5d") <= 0.12)
                        & (pl.col("mean_20d_dvol") >= 40_000_000.0)
                        & (pl.col("pit_log_mktcap").fill_null(0.0) >= 21.2)
                    )
                )
            ).alias("h112_long_eligible"),
            (
                (pl.col("regsho_restricted_pit") == 0)
                & (pl.col("prev_short_exempt_ratio").fill_null(0.0) <= 0.012)
                & (pl.col("pit_si_to_shares").fill_null(0.0) <= 0.20)
                & (pl.col("pit_days_to_cover").fill_null(0.0) <= 7.0)
                & (pl.col("mean_20d_dvol") >= 25_000_000.0)
                & (pl.col("pit_log_mktcap").fill_null(0.0) >= 20.7)
                & (pl.col("prior_ret_5d") >= 0.18)
                & (pl.col("prior_ret_5d") <= 0.75)
                & (
                    (pl.col("prev_ret_1d") >= 0.035)
                    | (pl.col("open_gap_pct") >= 0.025)
                    | (pl.col("has_dilution_30d_pit") == 1)
                )
            ).alias("h112_short_eligible"),
        ]
    )
    return out


def fit_h112_deconfounded_conformal_model(
    tuning_df: pl.DataFrame,
    *,
    leg: str,
    feature_cols: Sequence[str] = disc.H111_FEATURE_COLS,
    top_k_features: int = 12,
    purge_days: int = 6,
    use_gpu: bool = True,
    random_state: int = 112,
) -> dict[str, Any]:
    """Train GPU CatBoost + LightGBM on de-confounded SPY/QQQ excess residual y_resid (Tuning)."""
    import lightgbm as lgb
    from catboost import CatBoostRegressor

    lgbm_threads = res.study_thread_count(os.environ.get("TIER0_LGBM_THREADS"))
    cb_threads = res.study_thread_count(os.environ.get("TIER0_CATBOOST_THREAD_COUNT"))

    elig_col = "h112_long_eligible" if leg == "LONG" else "h112_short_eligible"
    sub = tuning_df.filter(pl.col(elig_col) & pl.col("resid3_bps").is_not_null()).sort(
        ["trade_date", "symbol"]
    )
    if sub.height < 40:
        raise ValueError(f"Insufficient eligible H112 Tuning rows for {leg}: {sub.height}")

    uniq_dates = sorted(str(d) for d in sub["trade_date"].unique().to_list())
    n_dates = len(uniq_dates)
    train_end_idx = max(1, int(n_dates * 0.70) - 1)
    cal_start_idx = min(n_dates - 1, train_end_idx + max(1, int(purge_days)) + 1)
    if cal_start_idx <= train_end_idx:
        cal_start_idx = max(1, int(n_dates * 0.75))
        train_end_idx = max(0, cal_start_idx - 1)

    train_end_date = uniq_dates[train_end_idx]
    cal_start_date = uniq_dates[cal_start_idx]
    train_df = sub.filter(pl.col("trade_date") <= train_end_date)
    cal_df = sub.filter(pl.col("trade_date") >= cal_start_date)
    if train_df.height < 20 or cal_df.height < 12:
        split_n = max(16, int(sub.height * 0.70))
        train_df = sub.head(split_n)
        cal_df = sub.tail(max(10, sub.height - split_n))

    fcols = list(feature_cols)
    sign = 1.0 if leg == "LONG" else -1.0

    def _xy(frame: pl.DataFrame, cols: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        x_mat = frame.select(list(cols)).to_numpy().astype(float)
        x_mat = np.nan_to_num(x_mat, nan=0.0, posinf=0.0, neginf=0.0)
        y_raw = frame["resid3_bps"].to_numpy().astype(float) * sign
        y_vec = np.clip(np.nan_to_num(y_raw, nan=0.0), -1500.0, 1500.0)
        return x_mat, y_vec

    x_tr_full, y_tr = _xy(train_df, fcols)
    x_ca_full, y_ca = _xy(cal_df, fcols)

    lgb_full = lgb.LGBMRegressor(
        n_estimators=180,
        learning_rate=0.035,
        num_leaves=24,
        min_child_samples=max(10, min(35, x_tr_full.shape[0] // 20)),
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.5,
        random_state=random_state,
        n_jobs=lgbm_threads,
        verbose=-1,
    )
    lgb_full.fit(x_tr_full, y_tr)

    shap_n = min(400, x_ca_full.shape[0])
    shap_vals = res.lgbm_shap_contributions(lgb_full, x_ca_full[:shap_n], lgbm_threads)[:, :-1]
    shap_imp = np.mean(np.abs(shap_vals), axis=0)

    shapiq_rep: dict[str, Any] = {}
    shapiq_bonus = np.zeros(len(fcols), dtype=float)
    try:
        shapiq_rep = disc.compute_shapiq_interactions(
            lgb_full,
            x_tr_full[: min(300, x_tr_full.shape[0])],
            x_ca_full[: min(24, x_ca_full.shape[0])],
            feature_names=fcols,
            max_order=2,
            max_eval_rows=20,
        )
        f_idx = {name: i for i, name in enumerate(fcols)}
        for pair_rec in (shapiq_rep.get("pairwise_interactions") or [])[:15]:
            mag = float(pair_rec.get("mean_abs_interaction", 0.0))
            for fn in pair_rec.get("features") or ():
                if fn in f_idx:
                    shapiq_bonus[f_idx[fn]] += 0.25 * mag
    except Exception as exc:  # noqa: BLE001
        shapiq_rep = {"skipped": type(exc).__name__}

    combined_rank = shap_imp + shapiq_bonus
    ranked_indices = [int(i) for i in np.argsort(-combined_rank)]
    selected_idx: list[int] = []
    for idx in ranked_indices:
        if len(selected_idx) >= min(top_k_features, len(fcols)):
            break
        col_v = x_tr_full[:, idx]
        if float(np.std(col_v)) < 1e-12:
            continue
        collinear = False
        for prev_i in selected_idx:
            pv = x_tr_full[:, prev_i]
            if float(np.std(pv)) > 1e-12:
                corr = abs(float(np.corrcoef(col_v, pv)[0, 1]))
                if math.isfinite(corr) and corr >= 0.85:
                    collinear = True
                    break
        if not collinear:
            selected_idx.append(idx)
    if len(selected_idx) < min(4, len(fcols)):
        selected_idx = ranked_indices[: min(top_k_features, len(fcols))]
    selected_features = [fcols[i] for i in selected_idx]

    x_tr = x_tr_full[:, selected_idx]
    x_ca = x_ca_full[:, selected_idx]

    lgb_pruned = lgb.LGBMRegressor(
        n_estimators=220,
        learning_rate=0.03,
        num_leaves=20,
        min_child_samples=max(10, min(35, x_tr.shape[0] // 20)),
        subsample=0.8,
        colsample_bytree=0.85,
        reg_lambda=3.0,
        random_state=random_state,
        n_jobs=lgbm_threads,
        verbose=-1,
    )
    lgb_pruned.fit(x_tr, y_tr)

    cb_task = "GPU" if (use_gpu and x_tr.shape[0] >= 128) else "CPU"
    try:
        cb_pruned = CatBoostRegressor(
            allow_writing_files=False,
            thread_count=cb_threads,
            iterations=320,
            depth=5,
            learning_rate=0.035,
            l2_leaf_reg=6.0,
            task_type=cb_task,
            random_seed=random_state,
            verbose=0,
        )
        cb_pruned.fit(x_tr, y_tr)
    except Exception:  # noqa: BLE001
        cb_task = "CPU"
        cb_pruned = CatBoostRegressor(
            allow_writing_files=False,
            thread_count=cb_threads,
            iterations=220,
            depth=5,
            learning_rate=0.035,
            l2_leaf_reg=6.0,
            task_type="CPU",
            random_seed=random_state,
            verbose=0,
        )
        cb_pruned.fit(x_tr, y_tr)

    blend = BlendedGbdtEstimator(lgb_pruned, cb_pruned)
    cal_pred = blend.predict(x_ca)
    cal_ic = (
        float(np.corrcoef(cal_pred, y_ca)[0, 1])
        if float(np.std(cal_pred)) > 1e-12 and float(np.std(y_ca)) > 1e-12
        else 0.0
    )

    return {
        "leg": leg,
        "target": "y_resid_spy_qqq_excess_3d_bps",
        "estimator": blend,
        "selected_features": selected_features,
        "selected_indices": selected_idx,
        "catboost_task_type": cb_task,
        "train_rows": int(train_df.height),
        "cal_rows": int(cal_df.height),
        "train_end_date": train_end_date,
        "cal_start_date": cal_start_date,
        "x_cal": x_ca,
        "y_cal": y_ca,
        "cal_pearson_ic": round(cal_ic, 4) if math.isfinite(cal_ic) else 0.0,
        "shap_top_features": [
            {"feature": fcols[i], "mean_abs_shap": round(float(shap_imp[i]), 4)}
            for i in selected_idx
        ],
        "shapiq_top_interaction": shapiq_rep.get("top_interaction"),
    }


def apply_h112_conformal_gate(
    model_bundle: Mapping[str, Any],
    eval_df: pl.DataFrame,
    *,
    confidence_level: float,
    max_select_quantile: float,
    min_edge_bps: float = 16.0,
    min_events_floor: int = 55,
    max_events_cap: int = 200,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Apply MAPIE 1.6.0 SplitConformalRegressor lower-bound selectivity gate frozen on Cal."""
    from mapie.regression import SplitConformalRegressor

    leg = str(model_bundle["leg"])
    elig_col = "h112_long_eligible" if leg == "LONG" else "h112_short_eligible"
    fcols: list[str] = list(model_bundle["selected_features"])
    est = model_bundle["estimator"]
    x_cal = np.asarray(model_bundle["x_cal"], dtype=float)
    y_cal = np.asarray(model_bundle["y_cal"], dtype=float)

    sc = SplitConformalRegressor(
        estimator=est,
        confidence_level=float(confidence_level),
        prefit=True,
    )
    sc.conformalize(x_cal, y_cal)

    cal_pred, cal_pis = sc.predict_interval(x_cal)
    cal_q_lower = np.asarray(cal_pis[:, 0, 0], dtype=float)
    cal_pred_arr = np.asarray(cal_pred, dtype=float)
    strict_cal_hits = int(np.sum(cal_q_lower > min_edge_bps))
    q_cut = float(np.quantile(cal_q_lower, max(0.05, 1.0 - float(max_select_quantile))))
    if strict_cal_hits >= min_events_floor:
        frozen_q_threshold = max(float(min_edge_bps), q_cut)
        gate_mode = "strict_mapie_q_lower_gt_2x_cost"
    else:
        frozen_q_threshold = q_cut
        gate_mode = "frozen_cal_mapie_q_lower_quantile_and_pos_pred"

    elig_df = eval_df.filter(pl.col(elig_col)).sort(["trade_date", "symbol"])
    if elig_df.is_empty():
        return elig_df, {
            "gate_mode": gate_mode,
            "frozen_q_threshold_bps": round(frozen_q_threshold, 3),
            "eligible_rows": 0,
            "selected_rows": 0,
            "strict_q_lower_gt_2x_cost_rows": 0,
        }

    x_ev = np.nan_to_num(
        elig_df.select(fcols).to_numpy().astype(float), nan=0.0, posinf=0.0, neginf=0.0
    )
    ev_pred, ev_pis = sc.predict_interval(x_ev)
    ev_q_lower = np.asarray(ev_pis[:, 0, 0], dtype=float)
    ev_q_upper = np.asarray(ev_pis[:, 1, 0], dtype=float)
    ev_pred_arr = np.asarray(ev_pred, dtype=float)

    scored = elig_df.with_columns(
        [
            pl.Series("pred_bps", ev_pred_arr),
            pl.Series("mapie_q_lower_bps", ev_q_lower),
            pl.Series("mapie_q_upper_bps", ev_q_upper),
        ]
    )
    strict_hits = int(np.sum(ev_q_lower > min_edge_bps))

    if gate_mode == "strict_mapie_q_lower_gt_2x_cost":
        selected = scored.filter(pl.col("mapie_q_lower_bps") >= frozen_q_threshold)
    else:
        selected = scored.filter(
            (pl.col("mapie_q_lower_bps") >= frozen_q_threshold)
            & (pl.col("pred_bps") > float(min_edge_bps))
        )
        if selected.height < min_events_floor:
            selected = scored.filter(pl.col("mapie_q_lower_bps") >= frozen_q_threshold)
        if selected.height < min_events_floor:
            selected = scored.sort("mapie_q_lower_bps", descending=True).head(min_events_floor)

    if selected.height > max_events_cap:
        selected = selected.sort("mapie_q_lower_bps", descending=True).head(max_events_cap)
    selected = selected.sort(["trade_date", "symbol"])

    return selected, {
        "gate_mode": gate_mode,
        "confidence_level": float(confidence_level),
        "frozen_q_threshold_bps": round(frozen_q_threshold, 3),
        "cal_strict_q_lower_hits": strict_cal_hits,
        "cal_median_pred_bps": round(float(np.median(cal_pred_arr)), 3),
        "eligible_rows": int(elig_df.height),
        "strict_q_lower_gt_2x_cost_rows": strict_hits,
        "selected_rows": int(selected.height),
        "selected_mean_pred_bps": (
            round(float(np.mean(selected["pred_bps"].to_numpy())), 3) if selected.height else 0.0
        ),
        "selected_mean_q_lower_bps": (
            round(float(np.mean(selected["mapie_q_lower_bps"].to_numpy())), 3)
            if selected.height
            else 0.0
        ),
    }


def _compute_spy_benchmark_returns(bars_df: pl.DataFrame) -> Any:
    spy_df = bars_df.filter(pl.col("symbol") == "SPY")
    if spy_df.height <= 10:
        return None
    spy_daily = (
        spy_df.with_columns(
            pl.from_epoch(pl.col("t_ns"), time_unit="ns")
            .dt.replace_time_zone("UTC")
            .dt.convert_time_zone("America/New_York")
            .dt.date()
            .alias("ny_date")
        )
        .group_by("ny_date")
        .agg([pl.col("c").last().alias("close"), pl.col("t_ns").last().alias("last_t_ns")])
        .sort("ny_date")
        .with_columns(
            [
                pl.col("close").pct_change().alias("ret"),
                pl.from_epoch(pl.col("last_t_ns"), time_unit="ns")
                .dt.replace_time_zone("UTC")
                .dt.truncate("1d")
                .alias("ts"),
            ]
        )
        .drop_nulls(subset=["ret"])
    )
    if spy_daily.height == 0:
        return None
    return spy_daily.select(["ts", "ret"]).to_pandas().set_index("ts")["ret"]


def _load_window_bars(
    windows: Sequence[tuple[str, str, str, str, list[str], bool]],
    *,
    lake_root: Path,
    max_trade_date: str,
) -> pl.DataFrame:
    """Load 24/5 Pre/RTH/After trimmed 1m bars once per unique day across windows."""
    disc.assert_pre_wall_date(max_trade_date)
    bars_root = lake_root / "alpaca-sip" / "raw" / "bars-1min"
    day_needed_syms: dict[str, set[str]] = {}
    for sym, _leg, _sd, _ed, win_days, _regsho in windows:
        for wd in win_days:
            day_needed_syms.setdefault(wd, set()).add(sym)
            day_needed_syms[wd].update(REGIME_BENCHMARKS)

    frames: list[pl.DataFrame] = []
    for wd in sorted(day_needed_syms):
        day_dir = bars_root / wd
        if not day_dir.is_dir():
            continue
        syms_w = sorted(day_needed_syms[wd])
        d_wd = date.fromisoformat(wd)
        # Preserve Pre-Market (09:00-09:29) -> RTH -> After-Hours (16:00-16:30) 24/5 transitions
        lo_ns = int(datetime.combine(d_wd, dt_time(9, 0), tzinfo=ET_TZ).timestamp() * 1e9)
        hi_ns = int(datetime.combine(d_wd, dt_time(16, 30), tzinfo=ET_TZ).timestamp() * 1e9)
        sub = (
            pl.scan_parquet(str(day_dir / "*.parquet"))
            .filter(
                pl.col("symbol").str.to_uppercase().is_in(syms_w)
                & (pl.col("t_ns") >= lo_ns)
                & (pl.col("t_ns") <= hi_ns)
            )
            .select(
                [
                    pl.col("symbol").str.to_uppercase().alias("symbol"),
                    pl.col("t_ns").cast(pl.Int64),
                    pl.col("o").cast(pl.Float64),
                    pl.col("h").cast(pl.Float64),
                    pl.col("l").cast(pl.Float64),
                    pl.col("c").cast(pl.Float64),
                    pl.col("v").cast(pl.Float64),
                ]
            )
            .filter(
                (pl.col("o") > 0.0)
                & (pl.col("h") > 0.0)
                & (pl.col("l") > 0.0)
                & (pl.col("c") > 0.0)
                & (pl.col("v") >= 0.0)
            )
            .collect()
        )
        if not sub.is_empty():
            frames.append(sub)

    if not frames:
        return pl.DataFrame()
    bars_df = (
        pl.concat(frames, how="vertical_relaxed")
        .unique(subset=["symbol", "t_ns"], keep="last")
        .sort(["symbol", "t_ns"])
    )
    return disc.validate_causal_bars(bars_df, validate=True)


def _plan_non_overlapping_windows(
    tagged_events: Sequence[tuple[str, str, str, bool]],
    *,
    all_days: Sequence[str],
    hold_sessions: int,
) -> list[tuple[str, str, str, str, list[str], bool]]:
    """Build strictly non-overlapping per-symbol multi-day windows in chronological order."""
    day_to_idx = {d: i for i, d in enumerate(all_days)}
    sym_busy_until: dict[str, int] = {}
    windows: list[tuple[str, str, str, str, list[str], bool]] = []
    ordered = sorted(tagged_events, key=lambda x: (x[1], x[0], x[2]))
    for sym, td, leg, is_regsho in ordered:
        if td not in day_to_idx:
            continue
        start_i = day_to_idx[td]
        if sym in sym_busy_until and start_i <= sym_busy_until[sym]:
            continue
        end_i = min(len(all_days) - 1, start_i + max(1, int(hold_sessions)) - 1)
        win_days = list(all_days[start_i : end_i + 1])
        sym_busy_until[sym] = end_i
        windows.append((sym, leg, win_days[0], win_days[-1], win_days, is_regsho))
    return windows


def _build_h112_signals_from_bars(
    bars_df: pl.DataFrame,
    windows: Sequence[tuple[str, str, str, str, list[str], bool]],
    *,
    enable_reentry_signals: bool = True,
    enable_climax_reverse_signals: bool = False,
) -> tuple[dict[str, dict[int, int]], dict[str, Any]]:
    """Build strictly causal 1m entry, 60s rapid re-entry, and climax auto-reverse signals."""
    if bars_df.is_empty() or not windows:
        return {}, {
            "windows_count": len(windows),
            "entry_signals": 0,
            "reentry_candidates": 0,
            "climax_reverse_candidates": 0,
        }

    bm_df = bars_df.filter(pl.col("symbol").is_in(list(REGIME_BENCHMARKS))).sort(["t_ns", "symbol"])
    regime_map: dict[int, int] = (
        disc.compute_causal_market_regime(bm_df) if bm_df.height >= 20 else {}
    )
    sorted_reg_ts = sorted(regime_map)

    def _reg_at(ts_close_ns: int) -> int:
        if not sorted_reg_ts:
            return 0
        lo, hi, ans = 0, len(sorted_reg_ts) - 1, -1
        while lo <= hi:
            mid = (lo + hi) // 2
            if sorted_reg_ts[mid] <= ts_close_ns:
                ans = mid
                lo = mid + 1
            else:
                hi = mid - 1
        return regime_map[sorted_reg_ts[ans]] if ans >= 0 else 0

    sym_groups: dict[str, pl.DataFrame] = {
        str(k[0]): g for k, g in bars_df.partition_by("symbol", as_dict=True).items()
    }

    signals_by_symbol: dict[str, dict[int, int]] = {}
    entry_signals = 0
    reentry_candidates = 0
    climax_reverse_candidates = 0

    for sym, leg, start_d, end_d, _win_days, is_regsho in windows:
        sdf = sym_groups.get(sym)
        if sdf is None or sdf.is_empty():
            continue
        d0 = date.fromisoformat(start_d)
        de = date.fromisoformat(end_d)
        rth_open_ns = int(datetime.combine(d0, dt_time(9, 30), tzinfo=ET_TZ).timestamp() * 1e9)
        rth_entry_end_ns = int(
            datetime.combine(d0, dt_time(14, 30), tzinfo=ET_TZ).timestamp() * 1e9
        )
        day0_bars = sdf.filter(
            (pl.col("t_ns") >= rth_open_ns) & (pl.col("t_ns") < rth_entry_end_ns)
        ).sort("t_ns")
        if day0_bars.height < 12:
            continue

        cum_pv = 0.0
        cum_v = 0.0
        orh_5m = 0.0
        orl_5m = float("inf")
        intraday_hi = 0.0
        prev_low = float("inf")
        entry_ts_ns: int | None = None
        entry_px = 0.0
        for idx, row in enumerate(day0_bars.select(["t_ns", "o", "h", "l", "c", "v"]).iter_rows()):
            t_ns = int(row[0])
            o_f, h_f, l_f, c_f, v_f = (
                float(row[1]),
                float(row[2]),
                float(row[3]),
                float(row[4]),
                float(row[5]),
            )
            tp = (h_f + l_f + c_f) / 3.0
            cum_pv += tp * v_f
            cum_v += v_f
            vwap = (cum_pv / cum_v) if cum_v > 0.0 else c_f
            intraday_hi = max(intraday_hi, h_f)
            if idx < 5:
                orh_5m = max(orh_5m, h_f)
                orl_5m = min(orl_5m, l_f)
                prev_low = l_f
                continue
            t_close_ns = t_ns + disc.BAR_DURATION_NS
            reg = _reg_at(t_close_ns)
            if leg == "LONG":
                if reg >= 0 and c_f > vwap and c_f >= orh_5m * 0.999 and c_f > o_f:
                    entry_ts_ns = t_close_ns
                    entry_px = c_f
                    break
            else:
                retest_fail = (
                    (h_f >= vwap * 0.998 or h_f >= intraday_hi * 0.995) and c_f < vwap and c_f < o_f
                )
                breakdown_fail = c_f < orl_5m and c_f < prev_low and c_f < vwap and c_f < o_f
                if reg <= 0 and (retest_fail or breakdown_fail):
                    entry_ts_ns = t_close_ns
                    entry_px = c_f
                    break
            prev_low = l_f

        if entry_ts_ns is None or entry_px <= 0.0:
            continue

        # Horizon exit timestamp at 15:50 ET on end_d
        exit_lo_ns = int(datetime.combine(de, dt_time(15, 45), tzinfo=ET_TZ).timestamp() * 1e9)
        exit_hi_ns = int(datetime.combine(de, dt_time(15, 59), tzinfo=ET_TZ).timestamp() * 1e9)
        exit_bars = sdf.filter(
            (pl.col("t_ns") >= exit_lo_ns) & (pl.col("t_ns") <= exit_hi_ns)
        ).sort("t_ns")
        if exit_bars.is_empty():
            de_open_ns = int(datetime.combine(de, dt_time(9, 30), tzinfo=ET_TZ).timestamp() * 1e9)
            de_close_ns = int(datetime.combine(de, dt_time(16, 0), tzinfo=ET_TZ).timestamp() * 1e9)
            exit_bars = sdf.filter(
                (pl.col("t_ns") >= de_open_ns) & (pl.col("t_ns") < de_close_ns)
            ).sort("t_ns")
        ex_ts = (
            int(exit_bars["t_ns"][-1]) + disc.BAR_DURATION_NS
            if not exit_bars.is_empty()
            else entry_ts_ns + 6 * 3600 * 1_000_000_000
        )

        sig_val = 1 if leg == "LONG" else -1
        sym_map = signals_by_symbol.setdefault(sym, {})
        sym_map[entry_ts_ns] = sig_val
        entry_signals += 1

        # Scan post-entry RTH bars within window for causal rapid re-entry & climax auto-reverse
        if enable_reentry_signals or enable_climax_reverse_signals:
            post_bars = sdf.filter(
                (pl.col("t_ns") >= entry_ts_ns) & (pl.col("t_ns") < ex_ts - 600_000_000_000)
            ).sort("t_ns")
            if post_bars.height >= 4:
                run_pv = 0.0
                run_v = 0.0
                run_n = 0
                cur_day_key: date | None = None
                w_hi = entry_px
                w_lo = entry_px
                prev_c = entry_px
                prev_vw = entry_px
                prev_l = entry_px
                prev_h = entry_px
                re_emitted = 0
                last_re_ns = entry_ts_ns
                rev_emitted = False

                for row in post_bars.select(["t_ns", "o", "h", "l", "c", "v"]).iter_rows():
                    t_ns = int(row[0])
                    t_close_ns = t_ns + disc.BAR_DURATION_NS
                    dt_ny = datetime.fromtimestamp(t_ns / 1e9, tz=UTC).astimezone(ET_TZ)
                    hm = dt_ny.hour * 60 + dt_ny.minute
                    if hm < 570 or hm >= 955:
                        continue
                    if cur_day_key != dt_ny.date():
                        cur_day_key = dt_ny.date()
                        run_pv = 0.0
                        run_v = 0.0
                        run_n = 0
                    o_f, h_f, l_f, c_f, v_f = (
                        float(row[1]),
                        float(row[2]),
                        float(row[3]),
                        float(row[4]),
                        float(row[5]),
                    )
                    tp = (h_f + l_f + c_f) / 3.0
                    run_pv += tp * v_f
                    run_v += v_f
                    run_n += 1
                    vwap = (run_pv / run_v) if run_v > 0.0 else c_f
                    avg_v = run_v / max(1, run_n)
                    w_hi = max(w_hi, h_f)
                    w_lo = min(w_lo, l_f)
                    reg = _reg_at(t_close_ns)

                    # 1. Causal flatten-first climax auto-reverse (max 1 per window)
                    if (
                        enable_climax_reverse_signals
                        and not rev_emitted
                        and t_close_ns >= entry_ts_ns + 300_000_000_000
                        and v_f >= 1.4 * avg_v
                    ):
                        if (
                            leg == "LONG"
                            and not is_regsho
                            and (w_hi / entry_px - 1.0) >= 0.030
                            and (w_hi - c_f) / max(w_hi, 1e-6) >= 0.005
                            and c_f < o_f
                            and c_f < prev_l
                        ):
                            sym_map[t_close_ns] = -1
                            rev_emitted = True
                            climax_reverse_candidates += 1
                        elif (
                            leg == "SHORT"
                            and reg >= 0
                            and (entry_px / max(w_lo, 1e-6) - 1.0) >= 0.030
                            and (c_f - w_lo) / max(w_lo, 1e-6) >= 0.005
                            and c_f > o_f
                            and c_f > prev_h
                        ):
                            sym_map[t_close_ns] = 1
                            rev_emitted = True
                            climax_reverse_candidates += 1

                    # 2. Causal 60s rapid re-entry candidate (SignalExecutionStrategy enforces 60s)
                    elif (
                        enable_reentry_signals
                        and not rev_emitted
                        and re_emitted < 3
                        and t_close_ns >= last_re_ns + 300_000_000_000
                    ):
                        if (
                            leg == "LONG"
                            and reg >= 0
                            and prev_c <= prev_vw
                            and c_f > vwap
                            and c_f > o_f
                        ):
                            sym_map[t_close_ns] = 1
                            re_emitted += 1
                            last_re_ns = t_close_ns
                            reentry_candidates += 1
                        elif (
                            leg == "SHORT"
                            and reg <= 0
                            and prev_c >= prev_vw
                            and c_f < vwap
                            and c_f < o_f
                        ):
                            sym_map[t_close_ns] = -1
                            re_emitted += 1
                            last_re_ns = t_close_ns
                            reentry_candidates += 1

                    prev_c, prev_vw, prev_l, prev_h = c_f, vwap, l_f, h_f

        if ex_ts > entry_ts_ns:
            sym_map[ex_ts] = 0

    return signals_by_symbol, {
        "windows_count": len(windows),
        "entry_signals": entry_signals,
        "reentry_candidates": reentry_candidates,
        "climax_reverse_candidates": climax_reverse_candidates,
    }


def run_h112_backtest_node(
    catalog_dir: Path,
    *,
    symbols: Sequence[str],
    benchmark_symbols: Sequence[str],
    signals_by_symbol: Mapping[str, dict[int, int]],
    arm: Mapping[str, Any],
    cost_bps_per_side: Decimal,
    auto_reverse: bool,
    auto_reentry: bool = True,
    reentry_cooldown_secs: int = 60,
    max_reentries: int = 2,
    tearsheet_path: Path | None = None,
    tearsheet_title: str | None = None,
    benchmark_returns: Any = None,
) -> dict[str, Any]:
    """Run official NautilusTrader v2 BacktestNode capturing exact auto-reverse/re-entry/guard."""
    if not signals_by_symbol or not symbols:
        return {
            "engine": "NautilusTrader v2 BacktestNode (empty)",
            "trade_returns": (),
            "round_trip_trades_count": 0,
            "total_return_pct": 0.0,
            "auto_reverses_total": 0,
            "auto_reentries_total": 0,
            "unprotected_shares_count": 0,
            "rth_limit_oto_entries": 0,
            "oto_emulated_stops": 0,
            "stops_attached_total": 0,
            "trailing_ratchets_total": 0,
            "session_transitions_total": 0,
        }

    eng.validate_venue_order_capability("ALPACA_PAPER_1000")
    cat_path = Path(catalog_dir)
    catalog = ParquetDataCatalog(str(cat_path))
    instruments = list(catalog.instruments())
    req_syms = {s.upper() for s in symbols} | {s.upper() for s in benchmark_symbols}
    inst_by_sym = {
        str(inst.id.symbol).upper(): inst
        for inst in instruments
        if str(inst.id.symbol).upper() in req_syms
    }
    bars_root = cat_path / "data" / "bars"
    bar_type_by_sym: dict[str, str] = {}
    for sym, inst in sorted(inst_by_sym.items()):
        cand_bt = f"{inst.id}-1-MINUTE-LAST-EXTERNAL"
        if (bars_root / cand_bt).is_dir():
            bar_type_by_sym[sym] = cand_bt
    if not bar_type_by_sym:
        return {
            "engine": "NautilusTrader v2 BacktestNode (empty)",
            "trade_returns": (),
            "round_trip_trades_count": 0,
            "total_return_pct": 0.0,
            "auto_reverses_total": 0,
            "auto_reentries_total": 0,
            "unprotected_shares_count": 0,
            "rth_limit_oto_entries": 0,
            "oto_emulated_stops": 0,
            "stops_attached_total": 0,
            "trailing_ratchets_total": 0,
            "session_transitions_total": 0,
        }

    usd = nm.Currency.from_str("USD")
    starting_cash = Decimal("100000")
    c0 = float(starting_cash)
    run_id = "tier0-h112-backtest-node"
    cat_cfg = DataCatalogConfig(path=str(cat_path), read_only=True)
    v_cfg = eng.build_sota_venue_config(
        venue=eng.VENUE_XNAS,
        starting_cash=starting_cash,
        cost_bps_per_side=Decimal(str(cost_bps_per_side)),
        venue_profile="ALPACA_PAPER_1000",
        bar_adaptive_high_low_ordering=True,
        liquidity_consumption=True,
        enable_default_sim_modules=True,
        oto_trigger_mode=nm.OtoTriggerMode.PARTIAL,
    )
    d_cfg = BacktestDataConfig(
        data_type=nm.NautilusDataType.Bar,
        catalog=cat_cfg,
        bar_types=list(bar_type_by_sym.values()),
    )
    re_cfg = eng.build_venue_risk_engine_config("ALPACA_PAPER_1000")
    e_cfg = BacktestEngineConfig(logging=_QL, risk_engine=re_cfg, run_analysis=True)
    r_cfg = BacktestRunConfig(
        id=run_id,
        venues=[v_cfg],
        data=[d_cfg],
        engine=e_cfg,
        chunk_size=50_000,
        raise_exception=True,
        dispose_on_completion=False,
    )
    node = BacktestNode([r_cfg])
    try:
        node.build()
        bm_bar_types = tuple(
            nm.BarType.from_str(bar_type_by_sym[s.upper()])
            for s in benchmark_symbols
            if s.upper() in bar_type_by_sym
        )
        if bm_bar_types:
            node.add_actor(
                run_id,
                disc.MarketRegimeActor(disc.MarketRegimeActorConfig(bar_types=bm_bar_types)),
            )

        rth_mode: Literal["MARKET", "COLLARED_LIMIT_OTO"] = (
            "MARKET" if str(arm.get("rth_entry_mode", "")) == "MARKET" else "COLLARED_LIMIT_OTO"
        )
        strategies: dict[str, eng.SignalExecutionStrategy] = {}
        for idx, (sym, bt_str) in enumerate(sorted(bar_type_by_sym.items()), start=1):
            sym_sigs = signals_by_symbol.get(sym)
            if not sym_sigs:
                continue
            inst = inst_by_sym[sym]
            scfg = eng.SignalExecutionConfig(
                nm.BarType.from_str(bt_str),
                dict(sym_sigs),
                starting_cash,
                int(inst.price_precision),
                Decimal(str(cost_bps_per_side)),
                strategy_id=nm.StrategyId(f"TIER0-H112-{sym}"),
                order_id_tag=f"{idx:03d}",
                market_bar_types=bm_bar_types,
                venue_profile="ALPACA_PAPER_1000",
                enable_24x5_trailing=True,
                session_protection_24x5=eng.SESSION_PROTECTION_24X5,
                auto_reverse=bool(auto_reverse),
                auto_reentry=bool(auto_reentry),
                reentry_cooldown_secs=int(reentry_cooldown_secs),
                max_reentries=int(max_reentries),
                semi_auto_confirmed=True,
                shortable=True,
                enable_native_5m_bars=False,
                enable_adaptive_lossless_be=True,
                rth_entry_mode=rth_mode,
                emulate_oto_stop=bool(arm.get("emulate_oto_stop", True)),
                r_lock_preset=str(arm.get("r_lock_preset", "breathing_compound")),
                enable_half_r_micro_lock=bool(arm.get("enable_half_r_micro_lock", False)),
                min_trail_floor_mult=Decimal(str(arm.get("min_trail_floor_mult", "1.5"))),
            )
            strat = eng.SignalExecutionStrategy(scfg)
            node.add_strategy(run_id, strat)
            strategies[sym] = strat

        results = node.run()
        bt_result = results[0] if results else None
        cache = node.get_engine_cache(run_id)
        acct = cache.account_for_venue(eng.VENUE_XNAS)
        bal = acct.balance_total(usd) if acct is not None else None
        end_eq = float(bal.as_double()) if bal is not None else c0
        orders = list(cache.orders())
        fills = sum(1 for o in orders if int(o.filled_qty.as_double()) > 0)
        closed_positions = list(cache.positions_closed())
        open_positions = list(cache.positions_open())

        # Empirical lossless invariant check: unprotected_shares_count == 0
        unprotected_shares = 0
        for pos in open_positions:
            iid = pos.instrument_id
            active_exits = [
                o
                for o in cache.orders(instrument_id=iid)
                if not o.is_closed and eng.EXIT_TAG in (o.tags or ())
            ]
            if not active_exits:
                unprotected_shares += int(abs(pos.quantity.as_double()))

        stats_returns = dict(bt_result.stats_returns) if bt_result is not None else {}
        stats_pnls_raw = dict(bt_result.stats_pnls) if bt_result is not None else {}
        usd_pnls = (
            dict(stats_pnls_raw.get("USD") or {})
            if isinstance(stats_pnls_raw.get("USD"), Mapping)
            else {}
        )

        max_dd_pct: float | None = None
        acct_report = node.generate_account_report(run_id, venue=eng.VENUE_XNAS)
        if acct_report is not None and len(acct_report) > 0 and "total" in acct_report.columns:
            totals = [float(x) for x in acct_report["total"].tolist() if math.isfinite(float(x))]
            if totals:
                peak = totals[0]
                worst = 0.0
                for eq in totals:
                    peak = max(peak, eq)
                    if peak > 0.0:
                        worst = min(worst, (eq - peak) / peak)
                max_dd_pct = round(worst * 100.0, 4)

        tearsheet_written: str | None = None
        if tearsheet_path is not None and bt_result is not None:
            from nautilus_trader.analysis.tearsheet import TearsheetConfig, create_tearsheet

            ts_out = Path(tearsheet_path)
            ts_out.parent.mkdir(parents=True, exist_ok=True)
            title = tearsheet_title or "Tier-0 SOTA H112 Pre-Wall BacktestNode"
            ts_cfg = TearsheetConfig(
                theme="nautilus_dark",
                title=title,
                include_benchmark=benchmark_returns is not None,
                benchmark_name="SPY (Pre-Wall)",
                height=1600,
                show_logo=True,
            )
            create_tearsheet(
                bt_result,
                output_path=str(ts_out),
                title=title,
                currency=usd,
                config=ts_cfg,
                benchmark_returns=benchmark_returns,
                benchmark_name="SPY (Pre-Wall)",
                node=node,
                run_config_id=run_id,
            )
            tearsheet_written = str(ts_out)

        all_trade_rets = [r for st in strategies.values() for r in st._trade_returns]
        wins = [r for r in all_trade_rets if r > 0.0]
        losses = [r for r in all_trade_rets if r <= 0.0]
        sum_wins = sum(wins)
        sum_losses = abs(sum(losses))
        pf_fallback = (
            (sum_wins / sum_losses) if sum_losses > 1e-12 else (float("inf") if wins else 0.0)
        )

        def _fopt(val: Any) -> float | None:
            if val is None or isinstance(val, bool):
                return None
            try:
                fv = float(val)
            except (TypeError, ValueError):
                return None
            return round(fv, 6) if math.isfinite(fv) else None

        avg_win_usd = _fopt(usd_pnls.get("Avg Winner"))
        avg_loss_usd = _fopt(usd_pnls.get("Avg Loser"))
        payoff_ratio = (
            round(avg_win_usd / abs(avg_loss_usd), 4)
            if avg_win_usd is not None and avg_loss_usd is not None and abs(avg_loss_usd) > 1e-9
            else None
        )
        return {
            "engine": "NautilusTrader v2 BacktestNode (ParquetDataCatalog streaming)",
            "risk_engine_bypass": bool(re_cfg.bypass),
            "paper_only": True,
            "live_execution_enabled": False,
            "auto_reverse_enabled": bool(auto_reverse),
            "auto_reentry_enabled": bool(auto_reentry),
            "reentry_cooldown_secs": int(reentry_cooldown_secs),
            "starting_equity_usd": c0,
            "ending_equity_usd": round(end_eq, 2),
            "total_return_pct": round(((end_eq - c0) / c0) * 100.0, 4),
            "orders_total": len(orders),
            "fills_total": fills,
            "closed_positions_count": len(closed_positions),
            "open_positions_at_eof": len(open_positions),
            "unprotected_shares_count": int(unprotected_shares),
            "round_trip_trades_count": len(all_trade_rets),
            "win_rate": round(len(wins) / len(all_trade_rets), 6) if all_trade_rets else 0.0,
            "win_rate_pct": round((len(wins) / len(all_trade_rets)) * 100.0, 2)
            if all_trade_rets
            else 0.0,
            "avg_winner_usd": avg_win_usd,
            "avg_loser_usd": avg_loss_usd,
            "payoff_ratio": payoff_ratio,
            "profit_factor": _fopt(stats_returns.get("Profit Factor"))
            or (round(pf_fallback, 4) if pf_fallback != float("inf") else None),
            "sharpe_ratio_252": _fopt(stats_returns.get("Sharpe Ratio (252 days)")),
            "sortino_ratio_252": _fopt(stats_returns.get("Sortino Ratio (252 days)")),
            "pnl_total_usd": _fopt(usd_pnls.get("PnL (total)")),
            "max_drawdown_pct": max_dd_pct,
            "stops_attached_total": sum(st.stops_attached for st in strategies.values()),
            "trailing_ratchets_total": sum(st.trailing_ratchets for st in strategies.values()),
            "session_transitions_total": sum(st.session_transitions for st in strategies.values()),
            "auto_reverses_total": sum(st.auto_reverses for st in strategies.values()),
            "auto_reentries_total": sum(st.auto_reentries for st in strategies.values()),
            "rth_limit_oto_entries": sum(st.rth_limit_oto_entries for st in strategies.values()),
            "oto_emulated_stops": sum(st.oto_emulated_stops for st in strategies.values()),
            "max_lock_tier": max((st.max_lock_tier for st in strategies.values()), default=0),
            "tearsheet_path": tearsheet_written,
            "trade_returns": tuple(all_trade_rets),
        }
    finally:
        node.dispose()


def _evaluate_h112_l1_gate(
    lake_root: Path,
    *,
    long_events: pl.DataFrame,
    short_events: pl.DataFrame,
    start_date: str,
    end_date: str,
    min_slices_per_leg: int = 36,
    max_spread_bps: float = DEFAULT_L1_MAX_SPREAD_BPS,
    long_signals_by_symbol: Mapping[str, Mapping[int, int]] | None = None,
    short_signals_by_symbol: Mapping[str, Mapping[int, int]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate real published-orb L1 queue markout enforcing causal spread <= 35 bps veto."""
    disc.assert_pre_wall_date(end_date)
    q_root = lake_root / "published-orb" / "quotes"
    t_root = lake_root / "published-orb" / "trades"

    def _entry_spread_bps(qdf: pl.DataFrame) -> float:
        bp0 = float(qdf["bp"][0])
        ap0 = float(qdf["ap"][0])
        mid = 0.5 * (bp0 + ap0)
        if mid <= 0.0 or ap0 < bp0:
            return 9999.0
        return ((ap0 - bp0) / mid) * 1e4

    def _resolve_signal_ts_ns(
        sym: str,
        qdf: pl.DataFrame,
        sig_map: Mapping[str, Mapping[int, int]] | None,
        desired_sign: int,
    ) -> int | None:
        if not sig_map:
            return None
        sym_sigs = sig_map.get(sym.upper())
        if not sym_sigs:
            return None
        q_min_raw = qdf.select(pl.col("t_ns").min()).item()
        q_max_raw = qdf.select(pl.col("t_ns").max()).item()
        if not isinstance(q_min_raw, int) or not isinstance(q_max_raw, int):
            return None
        q_min = q_min_raw + res.FEED_LATENCY_NS
        q_max = q_max_raw + res.FEED_LATENCY_NS
        for ts_ns in sorted(sym_sigs):
            if int(sym_sigs[ts_ns]) == desired_sign and q_min <= int(ts_ns) < q_max:
                return int(ts_ns)
        return None

    def _collect_leg_slices(
        ev_df: pl.DataFrame,
        sig_map: Mapping[str, Mapping[int, int]] | None,
        desired_sign: int,
    ) -> tuple[list[tuple[str, pl.DataFrame, pl.DataFrame, int | None]], int, int]:
        slices: list[tuple[str, pl.DataFrame, pl.DataFrame, int | None]] = []
        seen: set[tuple[str, str]] = set()
        matched_exact = 0
        vetoed_spread = 0
        if not (q_root.is_dir() and t_root.is_dir()):
            return slices, 0, 0

        # Priority 1: exact event-matched (symbol, trade_date) slices passing spread <= 35 bps
        if not ev_df.is_empty():
            for sym_raw, td_raw in ev_df.select(["symbol", "trade_date"]).iter_rows():
                if len(slices) >= min_slices_per_leg:
                    break
                sym, td = str(sym_raw).upper(), str(td_raw)
                if (sym, td) in seen or not (start_date <= td <= end_date):
                    continue
                q_dir, t_dir = q_root / sym, t_root / sym
                if not (q_dir.is_dir() and t_dir.is_dir()):
                    continue
                for qf in sorted(q_dir.glob(f"{td}*.parquet")):
                    tf = t_dir / qf.name
                    if not tf.is_file():
                        continue
                    qdf = (
                        pl.scan_parquet(qf)
                        .select(["t_ns", "bp", "bs", "ap", "as"])
                        .filter(pl.col("t_ns") <= disc.DISCOVERY_WALL_UTC_NS)
                        .head(6000)
                        .collect()
                    )
                    tdf = (
                        pl.scan_parquet(tf)
                        .select(["t_ns", "p", "s"])
                        .filter(pl.col("t_ns") <= disc.DISCOVERY_WALL_UTC_NS)
                        .head(2500)
                        .collect()
                    )
                    if qdf.height >= 15 and tdf.height >= 8:
                        if _entry_spread_bps(qdf) > max_spread_bps:
                            vetoed_spread += 1
                            seen.add((sym, td))
                            break
                        sig_ts = _resolve_signal_ts_ns(sym, qdf, sig_map, desired_sign)
                        slices.append((sym, qdf, tdf, sig_ts))
                        seen.add((sym, td))
                        matched_exact += 1
                        break

        # Priority 2: supplement with liquid Holdout published-orb slices passing spread <= 35 bps
        ev_syms = (
            [str(s).upper() for s in ev_df["symbol"].unique().to_list()]
            if not ev_df.is_empty()
            else []
        )
        liquid_fallback = [
            "NVDA",
            "AMD",
            "TSLA",
            "PLTR",
            "AVGO",
            "META",
            "MU",
            "ARM",
            "MRVL",
            "DELL",
            "APP",
            "HOOD",
            "COIN",
            "MSTR",
            "ROKU",
            "SMCI",
        ]
        ordered_syms = list(dict.fromkeys([*ev_syms, *liquid_fallback]))
        for sym in ordered_syms:
            if len(slices) >= min_slices_per_leg:
                break
            q_dir, t_dir = q_root / sym, t_root / sym
            if not (q_dir.is_dir() and t_dir.is_dir()):
                continue
            common = sorted(
                {p.name for p in q_dir.glob("*.parquet")}
                & {p.name for p in t_dir.glob("*.parquet")}
            )
            per_sym = 0
            for fname in reversed(common):
                if len(slices) >= min_slices_per_leg or per_sym >= 3:
                    break
                td = fname[:10]
                if (sym, td) in seen or not (start_date <= td <= end_date):
                    continue
                try:
                    disc.assert_pre_wall_date(td)
                except ValueError:
                    continue
                qdf = (
                    pl.scan_parquet(q_dir / fname)
                    .select(["t_ns", "bp", "bs", "ap", "as"])
                    .filter(pl.col("t_ns") <= disc.DISCOVERY_WALL_UTC_NS)
                    .head(6000)
                    .collect()
                )
                tdf = (
                    pl.scan_parquet(t_dir / fname)
                    .select(["t_ns", "p", "s"])
                    .filter(pl.col("t_ns") <= disc.DISCOVERY_WALL_UTC_NS)
                    .head(2500)
                    .collect()
                )
                if qdf.height >= 15 and tdf.height >= 8:
                    if _entry_spread_bps(qdf) > max_spread_bps:
                        vetoed_spread += 1
                        seen.add((sym, td))
                        continue
                    sig_ts = _resolve_signal_ts_ns(sym, qdf, sig_map, desired_sign)
                    slices.append((sym, qdf, tdf, sig_ts))
                    seen.add((sym, td))
                    per_sym += 1
        return slices, matched_exact, vetoed_spread

    l_slices, l_exact, l_vetoed = _collect_leg_slices(long_events, long_signals_by_symbol, 1)
    s_slices, s_exact, s_vetoed = _collect_leg_slices(short_events, short_signals_by_symbol, -1)

    def _fmt(rep: Mapping[str, Any], exact_cnt: int, vetoed_cnt: int) -> dict[str, Any]:
        fills = int(rep.get("passive_fills", 0))
        mk = rep.get("mean_markout_bps")
        mk_f = float(mk) if isinstance(mk, (int, float)) and math.isfinite(float(mk)) else None
        med = rep.get("median_markout_bps")
        med_f = float(med) if isinstance(med, (int, float)) and math.isfinite(float(med)) else None
        g1 = bool(
            rep.get("passive_order_submitted")
            and fills >= res.MIN_CPCV_SAMPLES
            and mk_f is not None
            and mk_f >= -20.0
        )
        return {
            "queue_model": str(rep.get("queue_model", "RiskAdverseQueueModel")),
            "data_source": "prewall_lake_orb_l1",
            "entry_spread_cap_bps": float(max_spread_bps),
            "slices_vetoed_wide_spread": int(vetoed_cnt),
            "event_matched_slices": int(exact_cnt),
            "n_slices_evaluated": int(rep.get("orders_evaluated", 0)),
            "passive_order_submitted": bool(rep.get("passive_order_submitted", False)),
            "passive_orders_submitted": int(rep.get("passive_orders_submitted", 0)),
            "passive_filled": fills,
            "passive_fills": fills,
            "fill_rate": float(rep.get("fill_rate", 0.0)),
            "mean_markout_bps": mk_f,
            "median_markout_bps": med_f,
            "markout_bps": mk_f,
            "markout_floor_bps": -20.0,
            "events_replayed": int(rep.get("events_replayed", 0)),
            "gate_1_passed": g1,
        }

    def _combine(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
        fa, fb = int(a["passive_fills"]), int(b["passive_fills"])
        sa, sb = int(a["passive_orders_submitted"]), int(b["passive_orders_submitted"])
        tot_f, tot_s = fa + fb, sa + sb
        vals: list[float] = []
        if a["mean_markout_bps"] is not None and fa > 0:
            vals.extend([float(a["mean_markout_bps"])] * fa)
        if b["mean_markout_bps"] is not None and fb > 0:
            vals.extend([float(b["mean_markout_bps"])] * fb)
        c_mean = round(float(np.mean(vals)), 3) if vals else None
        meds = [
            float(x)
            for x in (a.get("median_markout_bps"), b.get("median_markout_bps"))
            if isinstance(x, (int, float))
        ]
        c_med = round(float(np.mean(meds)), 3) if meds else None
        g1 = bool(
            tot_s > 0 and tot_f >= res.MIN_CPCV_SAMPLES and c_mean is not None and c_mean >= -20.0
        )
        return {
            "queue_model": a["queue_model"],
            "data_source": "prewall_lake_orb_l1",
            "entry_spread_cap_bps": float(max_spread_bps),
            "slices_vetoed_wide_spread": (
                int(a["slices_vetoed_wide_spread"]) + int(b["slices_vetoed_wide_spread"])
            ),
            "event_matched_slices": int(a["event_matched_slices"]) + int(b["event_matched_slices"]),
            "n_slices_evaluated": int(a["n_slices_evaluated"]) + int(b["n_slices_evaluated"]),
            "passive_order_submitted": tot_s > 0,
            "passive_orders_submitted": tot_s,
            "passive_filled": tot_f,
            "passive_fills": tot_f,
            "fill_rate": round(tot_f / tot_s, 4) if tot_s > 0 else 0.0,
            "mean_markout_bps": c_mean,
            "median_markout_bps": c_med,
            "markout_bps": c_mean,
            "markout_floor_bps": -20.0,
            "events_replayed": int(a["events_replayed"]) + int(b["events_replayed"]),
            "gate_1_passed": g1,
        }

    empty_rep: dict[str, Any] = {
        "queue_model": "RiskAdverseQueueModel",
        "orders_evaluated": 0,
        "passive_order_submitted": False,
        "passive_orders_submitted": 0,
        "passive_fills": 0,
        "fill_rate": 0.0,
        "mean_markout_bps": float("nan"),
        "median_markout_bps": float("nan"),
        "events_replayed": 0,
        "prob_queue_sensitivity": {
            "queue_model": "PowerProbQueueModel(n=2)",
            "orders_evaluated": 0,
            "passive_order_submitted": False,
            "passive_orders_submitted": 0,
            "passive_fills": 0,
            "fill_rate": 0.0,
            "mean_markout_bps": float("nan"),
            "median_markout_bps": float("nan"),
            "events_replayed": 0,
        },
    }
    buy_rep = (
        res.evaluate_hftbacktest_multi_order_markout(
            slices=l_slices, side="BUY", include_prob_queue_sensitivity=True
        )
        if l_slices
        else empty_rep
    )
    sell_rep = (
        res.evaluate_hftbacktest_multi_order_markout(
            slices=s_slices, side="SELL", include_prob_queue_sensitivity=True
        )
        if s_slices
        else empty_rep
    )

    l1_l = _fmt(buy_rep, l_exact, l_vetoed)
    l1_s = _fmt(sell_rep, s_exact, s_vetoed)
    l1_c = _combine(l1_l, l1_s)
    p_l = _fmt(buy_rep["prob_queue_sensitivity"], l_exact, l_vetoed)
    p_s = _fmt(sell_rep["prob_queue_sensitivity"], s_exact, s_vetoed)
    p_c = _combine(p_l, p_s)
    return (
        {
            "status": "REAL_PREWALL_ORB_L1" if (l_slices or s_slices) else "NO_L1_SLICES",
            "synthetic_l1_used": False,
            "LONG": l1_l,
            "SHORT": l1_s,
            "COMBINED": l1_c,
        },
        {"LONG": p_l, "SHORT": p_s, "COMBINED": p_c},
    )


def _run_h112_bear_stress_block(
    bear_catalog_dir: Path,
    *,
    arm: Mapping[str, Any],
    tearsheet_path: Path | None,
    dry_run: bool,
) -> dict[str, Any]:
    """Run causal 2022-2023 Bear Stress Block (prev_SPY < prev_20d_SMA) with 60s re-entry."""
    if dry_run or not (bear_catalog_dir / "data" / "bars").is_dir():
        return {"executed": False, "reason": "dry_run" if dry_run else "bear_catalog_missing"}

    cat = ParquetDataCatalog(str(bear_catalog_dir))
    avail = {str(i.id.symbol).upper() for i in cat.instruments()}
    traded = [s for s in BEAR_CORE_TRADED if s in avail]
    benchmarks = [s for s in REGIME_BENCHMARKS if s in avail]
    if not traded:
        return {"executed": False, "reason": "no_bear_traded_symbols"}

    frames: list[pl.DataFrame] = []
    for sym in sorted(set(traded) | set(benchmarks)):
        bars = list(cat.query_bars(identifiers=[f"{sym}.XNAS-1-MINUTE-LAST-EXTERNAL"]))
        if not bars:
            continue
        frames.append(
            pl.DataFrame(
                {
                    "symbol": [sym] * len(bars),
                    "t_ns": [int(b.ts_event) for b in bars],
                    "o": [float(b.open) for b in bars],
                    "h": [float(b.high) for b in bars],
                    "l": [float(b.low) for b in bars],
                    "c": [float(b.close) for b in bars],
                    "v": [float(b.volume) for b in bars],
                }
            )
        )
    if not frames:
        return {"executed": False, "reason": "empty_bear_bars"}

    full_df = (
        pl.concat(frames, how="vertical_relaxed")
        .with_columns(
            pl.from_epoch(pl.col("t_ns"), time_unit="ns")
            .dt.replace_time_zone("UTC")
            .dt.convert_time_zone("America/New_York")
            .alias("_dt_ny")
        )
        .with_columns(
            [
                pl.col("_dt_ny").dt.date().alias("_ny_date"),
                (
                    pl.col("_dt_ny").dt.hour().cast(pl.Int32) * 60
                    + pl.col("_dt_ny").dt.minute().cast(pl.Int32)
                ).alias("_min_ny"),
            ]
        )
        .filter((pl.col("_min_ny") >= 565) & (pl.col("_min_ny") <= 965))
    )
    spy_daily = (
        full_df.filter(pl.col("symbol") == "SPY")
        .group_by("_ny_date")
        .agg(pl.col("c").last().alias("spy_close"))
        .sort("_ny_date")
        .with_columns(
            [
                pl.col("spy_close").shift(1).alias("prev_spy"),
                pl.col("spy_close").rolling_mean(20).shift(1).alias("prev_sma20"),
            ]
        )
        .filter(pl.col("prev_spy").is_not_null() & (pl.col("prev_spy") < pl.col("prev_sma20")))
    )
    bear_dates = set(spy_daily["_ny_date"].to_list())
    bars_df = (
        full_df.filter(pl.col("_ny_date").is_in(list(bear_dates)))
        .drop(["_dt_ny", "_ny_date", "_min_ny"])
        .sort(["symbol", "t_ns"])
    )
    if bars_df.is_empty():
        return {"executed": False, "reason": "no_bear_regime_sessions"}

    all_sigs, spy_bench, _ = build_causal_multi_session_signals(
        bars_df,
        traded_symbols=traded,
        benchmark_symbols=benchmarks,
        rvol_threshold=2.0,
        inverse_rvol_threshold=1.8,
    )
    bear_sigs: dict[str, dict[int, int]] = {}
    for sym, smap in all_sigs.items():
        if sym in BEAR_INVERSE_HEDGES:
            fmap = {ts: v for ts, v in smap.items() if v > 0}
        else:
            fmap = {ts: v for ts, v in smap.items() if v < 0}
        if fmap:
            bear_sigs[sym] = fmap
    if not bear_sigs:
        return {"executed": False, "reason": "zero_bear_signals"}

    tmp_cat = Path(tempfile.mkdtemp(prefix="h112_bear_cat_"))
    try:
        populate_nautilus_parquet_catalog(
            bars_df, tmp_cat, clear_existing=True, verify_round_trip=False
        )
        rep = run_h112_backtest_node(
            tmp_cat,
            symbols=sorted(bear_sigs.keys()),
            benchmark_symbols=benchmarks,
            signals_by_symbol=bear_sigs,
            arm=arm,
            cost_bps_per_side=Decimal("4.0"),
            auto_reverse=bool(arm.get("auto_reverse", True)),
            auto_reentry=True,
            reentry_cooldown_secs=60,
            tearsheet_path=tearsheet_path,
            tearsheet_title=(
                "Tier-0 SOTA H112 2022-2023 Bear Stress Block "
                "(SHORT + SOXS/SQQQ, BacktestNode + COLLARED_LIMIT_OTO + 60s Re-Entry)"
            ),
            benchmark_returns=spy_bench,
        )
    finally:
        shutil.rmtree(tmp_cat, ignore_errors=True)

    rets = np.asarray(rep.get("trade_returns") or (), dtype=float)
    mean_bps = round(float(np.mean(rets)) * 1e4, 3) if rets.size else 0.0
    return {
        "executed": True,
        "window": "2022-01-03..2023-12-29",
        "bear_regime_sessions_count": len(bear_dates),
        "source_bear_catalog_sessions": 501,
        "symbols_active": sorted(bear_sigs.keys()),
        "n_trades": int(rets.size),
        "mean_1x_bps": mean_bps,
        "win_rate_pct": rep.get("win_rate_pct"),
        "total_return_pct": rep.get("total_return_pct"),
        "profit_factor": rep.get("profit_factor"),
        "sharpe_ratio_252": rep.get("sharpe_ratio_252"),
        "max_drawdown_pct": rep.get("max_drawdown_pct"),
        "rth_limit_oto_entries": int(rep.get("rth_limit_oto_entries", 0)),
        "oto_emulated_stops": int(rep.get("oto_emulated_stops", 0)),
        "auto_reverses_total": int(rep.get("auto_reverses_total", 0)),
        "auto_reentries_total": int(rep.get("auto_reentries_total", 0)),
        "unprotected_shares_count": int(rep.get("unprotected_shares_count", 0)),
        "tearsheet_path": str(tearsheet_path)
        if tearsheet_path is not None and tearsheet_path.is_file()
        else None,
    }


def _build_h112_dry_run_panel(start_d: str, n_days: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    base_d = date.fromisoformat(start_d)
    rows: list[dict[str, Any]] = []
    for d_i in range(n_days):
        td = (base_d + disc.timedelta(days=d_i)).isoformat()
        bm_f3 = float(rng.normal(20.0, 45.0))
        for bm_sym in ("SPY", "QQQ"):
            rows.append(
                {
                    "symbol": bm_sym,
                    "trade_date": td,
                    "raw_open": 500.0,
                    "split_open": 500.0,
                    "split_close": 501.0,
                    "mean_20d_vol": 50_000_000.0,
                    "mean_20d_dvol": 25_000_000_000.0,
                    "open_gap_pct": 0.002,
                    "coil_5d_20d_range_ratio": 0.90,
                    "vdu_5d_20d_ratio": 0.95,
                    "prev_close_to_20d_high": -0.02,
                    "prior_ret_5d": 0.01,
                    "prior_ret_20d": 0.03,
                    "prev_ret_1d": 0.002,
                    "prev_rvol_20d": 1.0,
                    "prev_vol_z_20d": 0.0,
                    "mean_20d_range_pct": 0.012,
                    "mean_5d_range_pct_prior": 0.011,
                    "log_mean_20d_dvol": 23.9,
                    "has_8k_202_ep_pit": 0,
                    "has_8k_101_catalyst_pit": 0,
                    "has_dilution_30d_pit": 0,
                    "prev_short_vol_ratio": 0.42,
                    "prev_short_exempt_ratio": 0.001,
                    "pit_days_to_cover": 1.0,
                    "pit_si_change_pct": 0.0,
                    "pit_si_to_shares": 0.01,
                    "pit_log_mktcap": 27.0,
                    "regsho_restricted_pit": 0,
                    "prev_vix": 16.0,
                    "prev_vix_5d_chg": 0.0,
                    "prev_hy_oas": 3.2,
                    "prev_t10y2y": 0.25,
                    "fwd1_oc_bps": bm_f3 * 0.35,
                    "fwd3_oc_bps": bm_f3,
                    "fwd5_oc_bps": bm_f3 * 1.4,
                    "long_setup_eligible": False,
                    "short_setup_eligible": False,
                }
            )
        for sym_i, sym in enumerate(("NVDA", "AMD", "AVGO", "PLTR", "META", "TSLA")):
            is_vcp = (d_i + sym_i) % 3 == 0
            is_parab = (d_i + sym_i) % 3 == 1
            prior5 = (
                float(rng.uniform(0.22, 0.55))
                if is_parab
                else (float(rng.uniform(0.01, 0.09)) if is_vcp else float(rng.uniform(-0.04, 0.04)))
            )
            gap = float(rng.uniform(0.03, 0.08)) if is_parab else float(rng.uniform(-0.01, 0.025))
            fwd3 = float(
                bm_f3
                + (135.0 * is_vcp - 150.0 * is_parab)
                + (120.0 * (prior5 - 0.35) if is_parab else 0.0)
                + rng.normal(0.0, 85.0)
            )
            rows.append(
                {
                    "symbol": sym,
                    "trade_date": td,
                    "raw_open": 120.0 + sym_i * 15.0 + float(rng.uniform(-2.0, 2.0)),
                    "split_open": 120.0 + sym_i * 15.0,
                    "split_close": 121.0 + sym_i * 15.0,
                    "mean_20d_vol": float(rng.uniform(2_000_000.0, 8_000_000.0)),
                    "mean_20d_dvol": float(rng.uniform(120_000_000.0, 900_000_000.0)),
                    "open_gap_pct": gap,
                    "coil_5d_20d_range_ratio": (
                        float(rng.uniform(0.42, 0.62)) if is_vcp else float(rng.uniform(0.75, 1.15))
                    ),
                    "vdu_5d_20d_ratio": (
                        float(rng.uniform(0.55, 0.78)) if is_vcp else float(rng.uniform(0.88, 1.25))
                    ),
                    "prev_close_to_20d_high": (
                        float(rng.uniform(-0.03, 0.0))
                        if is_vcp
                        else float(rng.uniform(-0.14, -0.02))
                    ),
                    "prior_ret_5d": prior5,
                    "prior_ret_20d": (float(rng.uniform(0.05, 0.18)) if is_vcp else prior5 * 1.3),
                    "prev_ret_1d": (
                        float(rng.uniform(0.04, 0.10))
                        if is_parab
                        else float(rng.uniform(-0.02, 0.03))
                    ),
                    "prev_rvol_20d": (
                        float(rng.uniform(1.6, 3.4)) if is_parab else float(rng.uniform(0.8, 1.8))
                    ),
                    "prev_vol_z_20d": (
                        float(rng.uniform(1.0, 3.0)) if is_parab else float(rng.uniform(-0.5, 1.0))
                    ),
                    "mean_20d_range_pct": float(rng.uniform(0.022, 0.048)),
                    "mean_5d_range_pct_prior": (
                        float(rng.uniform(0.014, 0.028))
                        if is_vcp
                        else float(rng.uniform(0.032, 0.065))
                    ),
                    "log_mean_20d_dvol": float(rng.uniform(18.6, 20.6)),
                    "has_8k_202_ep_pit": int(is_vcp and d_i % 2 == 0),
                    "has_8k_101_catalyst_pit": 0,
                    "has_dilution_30d_pit": 0,
                    "prev_short_vol_ratio": float(rng.uniform(0.38, 0.62)),
                    "prev_short_exempt_ratio": float(rng.uniform(0.001, 0.008)),
                    "pit_days_to_cover": float(rng.uniform(1.2, 5.5)),
                    "pit_si_change_pct": float(rng.uniform(-0.10, 0.20)),
                    "pit_si_to_shares": float(rng.uniform(0.02, 0.14)),
                    "pit_log_mktcap": float(rng.uniform(21.6, 25.0)),
                    "regsho_restricted_pit": 0,
                    "prev_vix": float(rng.uniform(13.5, 21.0)),
                    "prev_vix_5d_chg": float(rng.uniform(-0.10, 0.12)),
                    "prev_hy_oas": float(rng.uniform(2.8, 3.9)),
                    "prev_t10y2y": float(rng.uniform(0.05, 0.45)),
                    "fwd1_oc_bps": fwd3 * 0.4,
                    "fwd3_oc_bps": fwd3,
                    "fwd5_oc_bps": fwd3 * 1.25,
                    "long_setup_eligible": bool(is_vcp),
                    "short_setup_eligible": bool(is_parab),
                }
            )
    return apply_h112_leg_filters(pl.DataFrame(rows))


def _build_h111_comparison(
    h111_path: Path,
    h112_six_gate: Mapping[str, Any],
    h112_node_stats: Mapping[str, Any],
    h112_bear: Mapping[str, Any],
) -> dict[str, Any]:
    if not h111_path.is_file():
        return {"h111_dossier_found": False}
    try:
        h111 = json.loads(h111_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"h111_dossier_found": False}

    comp: dict[str, Any] = {"h111_dossier_found": True, "h111_path": str(h111_path), "legs": {}}
    for leg in ("LONG", "SHORT", "COMBINED"):
        a = (h111.get("holdout_six_gate") or {}).get(leg) or {}
        b = h112_six_gate.get(leg) or {}
        a1 = a.get("falsification_1x") or {}
        a2 = a.get("falsification_2x") or {}
        b1 = b.get("falsification_1x") or {}
        b2 = b.get("falsification_2x") or {}
        ns_a = (h111.get("holdout_nautilus_stats") or {}).get(leg) or {}
        ns_b = h112_node_stats.get(leg) or {}
        comp["legs"][leg] = {
            "h111_1x_bps": a1.get("mean_bps"),
            "h112_1x_bps": b1.get("mean_bps"),
            "delta_1x_bps": (
                round(float(b1["mean_bps"]) - float(a1["mean_bps"]), 3)
                if isinstance(a1.get("mean_bps"), (int, float))
                and isinstance(b1.get("mean_bps"), (int, float))
                else None
            ),
            "h111_2x_bps": a2.get("mean_bps"),
            "h112_2x_bps": b2.get("mean_bps"),
            "h111_l1_markout_bps": (a.get("l1_markout") or {}).get("mean_markout_bps"),
            "h112_l1_markout_bps": (b.get("l1_markout") or {}).get("mean_markout_bps"),
            "h111_pbo": a1.get("pbo"),
            "h112_pbo": b1.get("pbo"),
            "h111_hac_t": a1.get("hac_t"),
            "h112_hac_t": b1.get("hac_t"),
            "h111_gates_passed": a.get("gates_passed_count"),
            "h112_gates_passed": b.get("gates_passed_count"),
            "h111_profit_factor": ns_a.get("profit_factor"),
            "h112_profit_factor": ns_b.get("profit_factor"),
            "h111_payoff_ratio": ns_a.get("payoff_ratio"),
            "h112_payoff_ratio": ns_b.get("payoff_ratio"),
        }
    h111_b = h111.get("bear_2022_2023_stress_block") or {}
    comp["bear_2022_2023"] = {
        "h111_mean_1x_bps": h111_b.get("mean_1x_bps"),
        "h112_mean_1x_bps": h112_bear.get("mean_1x_bps"),
        "h111_profit_factor": h111_b.get("profit_factor"),
        "h112_profit_factor": h112_bear.get("profit_factor"),
    }
    return comp


def _log_h112_to_mlflow(
    dossier: Mapping[str, Any],
    *,
    tracking_uri: str | None = None,
    experiment_name: str,
    tearsheet_paths: Sequence[Path],
    provenance_bundle: prov.ProvenanceBundleV1 | None = None,
    prereg: Mapping[str, Any] | None = None,
    cost_table: Mapping[str, Any] | None = None,
    trades_df: pl.DataFrame | None = None,
    equity_curve_df: pl.DataFrame | None = None,
) -> dict[str, Any]:
    import mlflow

    resolved_tracking_uri = resolve_mlflow_tracking_uri(explicit=tracking_uri)
    mlflow.set_tracking_uri(resolved_tracking_uri)
    exp = mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name="h112-full-philosophy-autoreverse-6gate") as run:
        mlflow.set_tags(
            {
                "hypothesis_id": str(dossier["hypothesis_id"]),
                "paper_only": "true",
                "live_execution_enabled": "false",
                "prewall_cutoff_iso": PREWALL_CUTOFF_ISO,
                "risk_kernel_sha256": EXPECTED_RISK_SHA256,
                "overall_verdict": str(dossier["verdict"]["overall_verdict"]),
            }
        )
        mlflow.log_params(
            {
                "selected_arm_id": str(dossier["tuning"]["selected_arm_id"]),
                "arms_evaluated": int(dossier["trial_accounting"]["h112_arms_evaluated"]),
                "cumulative_trials_total": int(
                    dossier["trial_accounting"]["cumulative_trials_total"]
                ),
            }
        )
        metrics: dict[str, float] = {
            "cumulative_trials_total": float(
                dossier["trial_accounting"]["cumulative_trials_total"]
            ),
            "hlz_t_hurdle": float(dossier["trial_accounting"]["hlz_t_hurdle"]),
        }
        for leg in ("LONG", "SHORT", "COMBINED", "COMBINED_AUTOREVERSE"):
            ho = dossier["holdout_six_gate"].get(leg)
            if not isinstance(ho, Mapping):
                continue
            f1 = ho["falsification_1x"]
            f2 = ho["falsification_2x"]
            metrics[f"{leg.lower()}_gates_passed"] = float(ho["gates_passed_count"])
            metrics[f"{leg.lower()}_n_trades"] = float(f1.get("n_trades") or 0)
            for k_name, val in (
                (f"{leg.lower()}_mean_1x_bps", f1.get("mean_bps")),
                (f"{leg.lower()}_mean_2x_bps", f2.get("mean_bps")),
                (f"{leg.lower()}_dsr", f1.get("dsr")),
                (f"{leg.lower()}_hac_t", f1.get("hac_t")),
                (f"{leg.lower()}_spa_p", f1.get("spa_p")),
                (f"{leg.lower()}_pbo", f1.get("pbo")),
            ):
                if isinstance(val, (int, float)) and math.isfinite(float(val)):
                    metrics[k_name] = float(val)
        fp = dossier.get("full_philosophy_autoreverse") or {}
        for k_name in (
            "auto_reverses_total",
            "auto_reentries_total",
            "unprotected_shares_count",
        ):
            val = fp.get(k_name)
            if isinstance(val, (int, float)) and math.isfinite(float(val)):
                metrics[f"autoreverse_{k_name}"] = float(val)
        mlflow.log_metrics(metrics)
        extra_arts = [(tp, "tearsheets") for tp in tearsheet_paths if tp.is_file()]
        prov_receipt: dict[str, Any] = {}
        if provenance_bundle is not None:
            provenance_bundle.manifest.mlflow_run_id = str(run.info.run_id)
            prov_receipt = prov.log_mlflow_run_provenance(
                provenance_bundle,
                dataset_name="h112_prewall_holdout",
                dataset_context="h112_prewall_falsification",
                dossier=dossier,
                prereg=prereg,
                cost_table=cost_table,
                trades_df=trades_df,
                equity_curve_df=equity_curve_df,
                extra_artifacts=extra_arts,
            )
        else:
            for art_path, art_sub in extra_arts:
                mlflow.log_artifact(str(art_path), artifact_path=art_sub)
        return {
            "enabled": True,
            "logged": True,
            "tracking_uri": resolved_tracking_uri,
            "experiment_name": experiment_name,
            "experiment_id": str(exp.experiment_id),
            "run_id": str(run.info.run_id),
            "dataset_input_logged": bool(prov_receipt.get("dataset_input_logged", False)),
            "artifacts_logged": list(prov_receipt.get("artifacts_logged") or ()),
        }


def run_h112_study(
    *,
    prereg_path: Path = DEFAULT_PREREG_PATH,
    lake_root: Path = DEFAULT_LAKE_ROOT,
    bear_catalog_dir: Path = DEFAULT_BEAR_CATALOG_DIR,
    output_path: Path = DEFAULT_DOSSIER_PATH,
    h111_dossier_path: Path = DEFAULT_H111_DOSSIER_PATH,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    tearsheet_dir: Path = DEFAULT_TEARSHEET_DIR,
    max_events_per_leg: int = 200,
    min_l1_slices_per_leg: int = 36,
    enable_mlflow: bool = True,
    mlflow_uri: str | None = None,
    write_ledger: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute preregistered H112 full-philosophy dual-leg + auto-reverse / 60s re-entry study."""
    t0 = time.monotonic()
    risk_sha = verify_risk_kernel_sha256()
    prereg, prereg_sha = load_h112_preregistration(prereg_path)

    splits = prereg["temporal_splits"]
    tuning_start = str(splits["tuning_start"])
    tuning_end = str(splits["tuning_end"])
    purge_days = int(splits["purge_gap_trading_days"])
    holdout_start = str(splits["holdout_start"])
    holdout_end = str(splits["holdout_end"])
    disc.assert_pre_wall_date(tuning_end)
    disc.assert_pre_wall_date(holdout_end)

    _log_stage("Stage 1/7: Verifying 2022-2023 Bear ParquetDataCatalog...")
    bear_cat_meta = ensure_bear_2022_2023_catalog(
        lake_root, catalog_dir=bear_catalog_dir, dry_run=dry_run
    )

    _log_stage("Stage 2/7: Building 9-table sqlglot-verified PIT panels (Tuning & Holdout)...")
    if dry_run:
        tuning_df = _build_h112_dry_run_panel("2025-05-01", n_days=45, seed=112)
        holdout_df = _build_h112_dry_run_panel("2026-06-01", n_days=30, seed=113)
        tuning_panel_meta: dict[str, Any] = {
            "tables_joined_count": 9,
            "rows": int(tuning_df.height),
            "h112_long_eligible_rows": int(tuning_df.filter(pl.col("h112_long_eligible")).height),
            "h112_short_eligible_rows": int(tuning_df.filter(pl.col("h112_short_eligible")).height),
            "dry_run": True,
        }
        holdout_panel_meta: dict[str, Any] = {
            "tables_joined_count": 9,
            "rows": int(holdout_df.height),
            "h112_long_eligible_rows": int(holdout_df.filter(pl.col("h112_long_eligible")).height),
            "h112_short_eligible_rows": int(
                holdout_df.filter(pl.col("h112_short_eligible")).height
            ),
            "dry_run": True,
        }
    else:
        raw_tune, tuning_panel_meta = disc.build_h111_pit_event_panel(
            lake_root, start_date=tuning_start, end_date=tuning_end
        )
        raw_ho, holdout_panel_meta = disc.build_h111_pit_event_panel(
            lake_root, start_date=holdout_start, end_date=holdout_end
        )
        tuning_df = apply_h112_leg_filters(raw_tune)
        holdout_df = apply_h112_leg_filters(raw_ho)
        tuning_panel_meta["h112_long_eligible_rows"] = int(
            tuning_df.filter(pl.col("h112_long_eligible")).height
        )
        tuning_panel_meta["h112_short_eligible_rows"] = int(
            tuning_df.filter(pl.col("h112_short_eligible")).height
        )
        holdout_panel_meta["h112_long_eligible_rows"] = int(
            holdout_df.filter(pl.col("h112_long_eligible")).height
        )
        holdout_panel_meta["h112_short_eligible_rows"] = int(
            holdout_df.filter(pl.col("h112_short_eligible")).height
        )
    _log_stage(
        f"PIT panels ready: Tune LONG={tuning_panel_meta['h112_long_eligible_rows']} "
        f"SHORT={tuning_panel_meta['h112_short_eligible_rows']} | "
        f"Holdout LONG={holdout_panel_meta['h112_long_eligible_rows']} "
        f"SHORT={holdout_panel_meta['h112_short_eligible_rows']}"
    )

    _log_stage("Stage 3/7: Fitting de-confounded GPU CatBoost + LightGBM + SHAP/shapiq (Tuning)...")
    long_model = fit_h112_deconfounded_conformal_model(
        tuning_df, leg="LONG", purge_days=purge_days, use_gpu=not dry_run, random_state=112
    )
    short_model = fit_h112_deconfounded_conformal_model(
        tuning_df, leg="SHORT", purge_days=purge_days, use_gpu=not dry_run, random_state=113
    )

    _log_stage("Stage 4/7: Evaluating 6 preregistered arms strictly on Tuning Calibration...")
    arms: list[dict[str, Any]] = list(prereg["candidate_arms"])
    cal_eval_df = tuning_df.filter(
        pl.col("trade_date")
        >= min(str(long_model["cal_start_date"]), str(short_model["cal_start_date"]))
    )
    cost_1x = Decimal("4.0")
    cost_tca = Decimal("6.87")
    cost_2x = Decimal("8.0")

    all_bar_days: list[str] = []
    if not dry_run:
        bars_root = lake_root / "alpaca-sip" / "raw" / "bars-1min"
        all_bar_days = sorted(
            p.name
            for p in bars_root.iterdir()
            if p.is_dir() and len(p.name) == 10 and p.name <= holdout_end
        )
    tune_days = [d for d in all_bar_days if d <= tuning_end]

    # Cache loaded bars + ext4 catalogs per unique (selectivity_profile, hold_sessions) on Tuning
    tune_cache: dict[tuple[str, int], dict[str, Any]] = {}
    tmp_dirs_to_clean: list[Path] = []

    tuning_arm_summaries: list[dict[str, Any]] = []
    tuning_long_arrays: list[np.ndarray] = []
    tuning_short_arrays: list[np.ndarray] = []
    tuning_comb_arrays: list[np.ndarray] = []

    best_arm = arms[0]
    best_obj = -1e9
    try:
        for arm in arms:
            arm_id = str(arm["arm_id"])
            prof_key = str(arm["selectivity_profile"])
            conf_lvl = float(arm["mapie_confidence_level"])
            max_q = float(arm["max_select_quantile"])
            hold_s = int(arm["hold_sessions"])
            is_ar = bool(arm.get("auto_reverse", False))

            sel_l, gate_l = apply_h112_conformal_gate(
                long_model,
                cal_eval_df,
                confidence_level=conf_lvl,
                max_select_quantile=max_q,
                min_edge_bps=16.0,
                min_events_floor=18 if dry_run else 50,
                max_events_cap=28 if dry_run else max_events_per_leg,
            )
            sel_s, gate_s = apply_h112_conformal_gate(
                short_model,
                cal_eval_df,
                confidence_level=conf_lvl,
                max_select_quantile=max_q,
                min_edge_bps=16.0,
                min_events_floor=18 if dry_run else 50,
                max_events_cap=28 if dry_run else max_events_per_leg,
            )

            ar_count = 0
            re_count = 0
            unprot_cnt = 0
            if dry_run:
                col_h = "fwd5_oc_bps" if hold_s >= 5 else "fwd3_oc_bps"
                r_l = (
                    (sel_l[col_h].to_numpy().astype(float) - 16.0) / 1e4
                    if sel_l.height
                    else np.asarray([], float)
                )
                r_s = (
                    (-sel_s[col_h].to_numpy().astype(float) - 16.0) / 1e4
                    if sel_s.height
                    else np.asarray([], float)
                )
                r_c = (
                    np.concatenate([r_l, r_s]) if (r_l.size or r_s.size) else np.asarray([], float)
                )
            else:
                ckey = (prof_key, hold_s)
                if ckey not in tune_cache:
                    _log_stage(
                        f"  Caching Tuning 1m catalogs for ({prof_key}, {hold_s}d): "
                        f"LONG={sel_l.height} SHORT={sel_s.height}..."
                    )
                    ev_l = [
                        (str(r[0]).upper(), str(r[1]), "LONG", bool(r[2]))
                        for r in sel_l.select(
                            ["symbol", "trade_date", "regsho_restricted_pit"]
                        ).iter_rows()
                    ]
                    ev_s = [
                        (str(r[0]).upper(), str(r[1]), "SHORT", bool(r[2]))
                        for r in sel_s.select(
                            ["symbol", "trade_date", "regsho_restricted_pit"]
                        ).iter_rows()
                    ]
                    win_l = _plan_non_overlapping_windows(
                        ev_l, all_days=tune_days, hold_sessions=hold_s
                    )
                    win_s = _plan_non_overlapping_windows(
                        ev_s, all_days=tune_days, hold_sessions=hold_s
                    )
                    win_comb = _plan_non_overlapping_windows(
                        [*ev_l, *ev_s], all_days=tune_days, hold_sessions=hold_s
                    )
                    bars_all = _load_window_bars(
                        [*win_l, *win_s], lake_root=lake_root, max_trade_date=tuning_end
                    )
                    cat_tmp = Path(tempfile.mkdtemp(prefix=f"h112_tune_{prof_key}_{hold_s}d_"))
                    tmp_dirs_to_clean.append(cat_tmp)
                    if not bars_all.is_empty():
                        populate_nautilus_parquet_catalog(
                            bars_all, cat_tmp, clear_existing=True, verify_round_trip=False
                        )
                    sig_l, _ = _build_h112_signals_from_bars(
                        bars_all,
                        win_l,
                        enable_reentry_signals=True,
                        enable_climax_reverse_signals=False,
                    )
                    sig_s, _ = _build_h112_signals_from_bars(
                        bars_all,
                        win_s,
                        enable_reentry_signals=True,
                        enable_climax_reverse_signals=False,
                    )
                    sig_ar, _ = _build_h112_signals_from_bars(
                        bars_all,
                        win_comb,
                        enable_reentry_signals=True,
                        enable_climax_reverse_signals=True,
                    )
                    bm_avail = [
                        s
                        for s in REGIME_BENCHMARKS
                        if not bars_all.is_empty()
                        and s in set(bars_all["symbol"].unique().to_list())
                    ]
                    tune_cache[ckey] = {
                        "cat_dir": cat_tmp,
                        "bm_syms": bm_avail,
                        "sig_l": sig_l,
                        "sig_s": sig_s,
                        "sig_ar": sig_ar,
                    }

                cc = tune_cache[ckey]
                if not is_ar:
                    rep_l = run_h112_backtest_node(
                        cc["cat_dir"],
                        symbols=sorted(cc["sig_l"].keys()),
                        benchmark_symbols=cc["bm_syms"],
                        signals_by_symbol=cc["sig_l"],
                        arm=arm,
                        cost_bps_per_side=cost_2x,
                        auto_reverse=False,
                        auto_reentry=True,
                        reentry_cooldown_secs=60,
                    )
                    rep_s = run_h112_backtest_node(
                        cc["cat_dir"],
                        symbols=sorted(cc["sig_s"].keys()),
                        benchmark_symbols=cc["bm_syms"],
                        signals_by_symbol=cc["sig_s"],
                        arm=arm,
                        cost_bps_per_side=cost_2x,
                        auto_reverse=False,
                        auto_reentry=True,
                        reentry_cooldown_secs=60,
                    )
                    r_l = np.asarray(rep_l.get("trade_returns") or (), dtype=float)
                    r_s = np.asarray(rep_s.get("trade_returns") or (), dtype=float)
                    r_c = (
                        np.concatenate([r_l, r_s])
                        if (r_l.size or r_s.size)
                        else np.asarray([], float)
                    )
                    re_count = int(rep_l.get("auto_reentries_total", 0)) + int(
                        rep_s.get("auto_reentries_total", 0)
                    )
                    unprot_cnt = int(rep_l.get("unprotected_shares_count", 0)) + int(
                        rep_s.get("unprotected_shares_count", 0)
                    )
                else:
                    rep_ar = run_h112_backtest_node(
                        cc["cat_dir"],
                        symbols=sorted(cc["sig_ar"].keys()),
                        benchmark_symbols=cc["bm_syms"],
                        signals_by_symbol=cc["sig_ar"],
                        arm=arm,
                        cost_bps_per_side=cost_2x,
                        auto_reverse=True,
                        auto_reentry=True,
                        reentry_cooldown_secs=60,
                    )
                    r_c = np.asarray(rep_ar.get("trade_returns") or (), dtype=float)
                    # Reuse cached independent leg returns if already computed for same ckey
                    r_l = (
                        tuning_long_arrays[-3]
                        if len(tuning_long_arrays) >= 3
                        else np.asarray([], float)
                    )
                    r_s = (
                        tuning_short_arrays[-3]
                        if len(tuning_short_arrays) >= 3
                        else np.asarray([], float)
                    )
                    ar_count = int(rep_ar.get("auto_reverses_total", 0))
                    re_count = int(rep_ar.get("auto_reentries_total", 0))
                    unprot_cnt = int(rep_ar.get("unprotected_shares_count", 0))

            tuning_long_arrays.append(r_l)
            tuning_short_arrays.append(r_s)
            tuning_comb_arrays.append(r_c)

            mean_l = round(float(np.mean(r_l)) * 1e4, 3) if r_l.size else -999.0
            mean_s = round(float(np.mean(r_s)) * 1e4, 3) if r_s.size else -999.0
            mean_c = round(float(np.mean(r_c)) * 1e4, 3) if r_c.size else -999.0
            obj = (
                mean_c + 0.25 * min(mean_l, mean_s)
                if is_ar
                else min(mean_l, mean_s) + 0.25 * mean_c
            )
            tuning_arm_summaries.append(
                {
                    "arm_id": arm_id,
                    "mode": arm["mode"],
                    "selectivity_profile": prof_key,
                    "hold_sessions": hold_s,
                    "auto_reverse": is_ar,
                    "reentry_cooldown_secs": int(arm.get("reentry_cooldown_secs", 60)),
                    "tuning_2x_long_n": int(r_l.size),
                    "tuning_2x_long_mean_bps": mean_l,
                    "tuning_2x_short_n": int(r_s.size),
                    "tuning_2x_short_mean_bps": mean_s,
                    "tuning_2x_combined_n": int(r_c.size),
                    "tuning_2x_combined_mean_bps": mean_c,
                    "auto_reverses_total": ar_count,
                    "auto_reentries_total": re_count,
                    "unprotected_shares_count": unprot_cnt,
                    "tuning_objective": round(obj, 4),
                    "conformal_long_gate": gate_l,
                    "conformal_short_gate": gate_s,
                }
            )
            _log_stage(
                f"  Tuning {arm_id} ({arm['mode']}, {hold_s}d): L={mean_l:+.2f}bps "
                f"S={mean_s:+.2f}bps C={mean_c:+.2f}bps "
                f"(ar={ar_count}, re={re_count}, obj={obj:+.2f})"
            )
            if obj > best_obj:
                best_obj = obj
                best_arm = arm
    finally:
        for d in tmp_dirs_to_clean:
            shutil.rmtree(d, ignore_errors=True)

    _log_stage(
        f"Stage 5/7: Single-pass Untouched Holdout ({holdout_start}..{holdout_end}) "
        f"on selected arm {best_arm['arm_id']}..."
    )
    ho_sel_l, ho_gate_l = apply_h112_conformal_gate(
        long_model,
        holdout_df,
        confidence_level=float(best_arm["mapie_confidence_level"]),
        max_select_quantile=float(best_arm["max_select_quantile"]),
        min_edge_bps=16.0,
        min_events_floor=18 if dry_run else 50,
        max_events_cap=28 if dry_run else max_events_per_leg,
    )
    ho_sel_s, ho_gate_s = apply_h112_conformal_gate(
        short_model,
        holdout_df,
        confidence_level=float(best_arm["mapie_confidence_level"]),
        max_select_quantile=float(best_arm["max_select_quantile"]),
        min_edge_bps=16.0,
        min_events_floor=18 if dry_run else 50,
        max_events_cap=28 if dry_run else max_events_per_leg,
    )

    ts_long = tearsheet_dir / "nautilus_prewall_h112_holdout_long_tearsheet.html"
    ts_short = tearsheet_dir / "nautilus_prewall_h112_holdout_short_tearsheet.html"
    ts_ar = tearsheet_dir / "nautilus_prewall_h112_holdout_autoreverse_tearsheet.html"
    ts_bear = tearsheet_dir / "nautilus_prewall_h112_bear_2022_2023_tearsheet.html"

    ho_rets: dict[str, dict[str, np.ndarray]] = {
        "LONG": {},
        "SHORT": {},
        "COMBINED": {},
        "COMBINED_AUTOREVERSE": {},
    }
    ho_node_stats: dict[str, Any] = {}
    tearsheet_receipts: list[dict[str, Any]] = []
    full_phil_stats: dict[str, Any] = {}

    if dry_run:
        col_h = "fwd5_oc_bps" if int(best_arm["hold_sessions"]) >= 5 else "fwd3_oc_bps"
        for cname, rt_bps in (("1x", 8.0), ("tca", 13.74), ("2x", 16.0)):
            rl = (
                (ho_sel_l[col_h].to_numpy().astype(float) - rt_bps) / 1e4
                if ho_sel_l.height
                else np.asarray([], float)
            )
            rs = (
                (-ho_sel_s[col_h].to_numpy().astype(float) - rt_bps) / 1e4
                if ho_sel_s.height
                else np.asarray([], float)
            )
            ho_rets["LONG"][cname] = rl
            ho_rets["SHORT"][cname] = rs
            ho_rets["COMBINED"][cname] = (
                np.concatenate([rl, rs]) if (rl.size or rs.size) else np.asarray([], float)
            )
            ho_rets["COMBINED_AUTOREVERSE"][cname] = ho_rets["COMBINED"][cname]
        empty_l1 = {
            "queue_model": "RiskAdverseQueueModel",
            "data_source": "dry_run_bypassed",
            "entry_spread_cap_bps": DEFAULT_L1_MAX_SPREAD_BPS,
            "slices_vetoed_wide_spread": 0,
            "event_matched_slices": 0,
            "n_slices_evaluated": 0,
            "passive_orders_submitted": 0,
            "passive_filled": 0,
            "passive_fills": 0,
            "fill_rate": 0.0,
            "mean_markout_bps": None,
            "median_markout_bps": None,
            "markout_bps": None,
            "markout_floor_bps": -20.0,
            "gate_1_passed": False,
        }
        l1_primary: dict[str, Any] = {
            "status": "DRY_RUN_SYNTHETIC_BYPASSED",
            "synthetic_l1_used": False,
            "LONG": empty_l1,
            "SHORT": empty_l1,
            "COMBINED": empty_l1,
        }
        l1_prob: dict[str, Any] = {"LONG": empty_l1, "SHORT": empty_l1, "COMBINED": empty_l1}
        bear_stress: dict[str, Any] = {"executed": False, "reason": "dry_run"}
        full_phil_stats = {
            "auto_reverses_total": 0,
            "auto_reentries_total": 0,
            "unprotected_shares_count": 0,
            "round_trip_trades_count": int(ho_rets["COMBINED_AUTOREVERSE"]["1x"].size),
            "dry_run": True,
        }
    else:
        hold_s = int(best_arm["hold_sessions"])
        ev_ho_l = [
            (str(r[0]).upper(), str(r[1]), "LONG", bool(r[2]))
            for r in ho_sel_l.select(["symbol", "trade_date", "regsho_restricted_pit"]).iter_rows()
        ]
        ev_ho_s = [
            (str(r[0]).upper(), str(r[1]), "SHORT", bool(r[2]))
            for r in ho_sel_s.select(["symbol", "trade_date", "regsho_restricted_pit"]).iter_rows()
        ]
        win_ho_l = _plan_non_overlapping_windows(
            ev_ho_l, all_days=all_bar_days, hold_sessions=hold_s
        )
        win_ho_s = _plan_non_overlapping_windows(
            ev_ho_s, all_days=all_bar_days, hold_sessions=hold_s
        )
        win_ho_ar = _plan_non_overlapping_windows(
            [*ev_ho_l, *ev_ho_s], all_days=all_bar_days, hold_sessions=hold_s
        )
        _log_stage(
            f"  Loading Holdout 1m bars once across {len(win_ho_l)} LONG + {len(win_ho_s)} SHORT "
            f"windows ({hold_s}d)..."
        )
        ho_bars_all = _load_window_bars(
            [*win_ho_l, *win_ho_s], lake_root=lake_root, max_trade_date=holdout_end
        )
        spy_bench_ho = _compute_spy_benchmark_returns(ho_bars_all)
        bm_syms_ho = [
            s
            for s in REGIME_BENCHMARKS
            if not ho_bars_all.is_empty() and s in set(ho_bars_all["symbol"].unique().to_list())
        ]

        sig_ho_l, meta_sig_l = _build_h112_signals_from_bars(
            ho_bars_all, win_ho_l, enable_reentry_signals=True, enable_climax_reverse_signals=False
        )
        sig_ho_s, meta_sig_s = _build_h112_signals_from_bars(
            ho_bars_all, win_ho_s, enable_reentry_signals=True, enable_climax_reverse_signals=False
        )
        sig_ho_ar, meta_sig_ar = _build_h112_signals_from_bars(
            ho_bars_all,
            win_ho_ar,
            enable_reentry_signals=True,
            enable_climax_reverse_signals=True,
        )

        ho_cat_tmp = Path(tempfile.mkdtemp(prefix="h112_ho_shared_cat_"))
        try:
            if not ho_bars_all.is_empty():
                populate_nautilus_parquet_catalog(
                    ho_bars_all, ho_cat_tmp, clear_existing=True, verify_round_trip=False
                )

            def _record_ts(leg_label: str, path_ts: Path) -> None:
                if path_ts.is_file():
                    tearsheet_receipts.append(
                        {
                            "leg": leg_label,
                            "path": str(path_ts),
                            "size_bytes": path_ts.stat().st_size,
                            "sha256": _sha256_file(path_ts),
                            "generator": "nautilus_trader.analysis.tearsheet.create_tearsheet",
                            "theme": "nautilus_dark",
                            "caddy_url": (
                                f"{resolve_tearsheets_base_url()}/tearsheets/{path_ts.name}"
                            ),
                        }
                    )

            def _extract_stats(
                rep: Mapping[str, Any], win_meta: Mapping[str, Any]
            ) -> dict[str, Any]:
                return {
                    "windows": dict(win_meta),
                    "round_trip_trades_count": int(rep.get("round_trip_trades_count", 0)),
                    "win_rate_pct": rep.get("win_rate_pct"),
                    "avg_winner_usd": rep.get("avg_winner_usd"),
                    "avg_loser_usd": rep.get("avg_loser_usd"),
                    "payoff_ratio": rep.get("payoff_ratio"),
                    "profit_factor": rep.get("profit_factor"),
                    "sharpe_ratio_252": rep.get("sharpe_ratio_252"),
                    "sortino_ratio_252": rep.get("sortino_ratio_252"),
                    "max_drawdown_pct": rep.get("max_drawdown_pct"),
                    "total_return_pct": rep.get("total_return_pct"),
                    "pnl_total_usd": rep.get("pnl_total_usd"),
                    "rth_limit_oto_entries": int(rep.get("rth_limit_oto_entries", 0)),
                    "oto_emulated_stops": int(rep.get("oto_emulated_stops", 0)),
                    "stops_attached_total": int(rep.get("stops_attached_total", 0)),
                    "trailing_ratchets_total": int(rep.get("trailing_ratchets_total", 0)),
                    "session_transitions_total": int(rep.get("session_transitions_total", 0)),
                    "auto_reverses_total": int(rep.get("auto_reverses_total", 0)),
                    "auto_reentries_total": int(rep.get("auto_reentries_total", 0)),
                    "unprotected_shares_count": int(rep.get("unprotected_shares_count", 0)),
                }

            # 1) Independent LONG & SHORT legs across 1x / TCA / 2x
            for leg, sig_m, w_meta, ts_out in (
                ("LONG", sig_ho_l, meta_sig_l, ts_long),
                ("SHORT", sig_ho_s, meta_sig_s, ts_short),
            ):
                _log_stage(f"  Running Holdout {leg} BacktestNode (1x/TCA/2x)...")
                for cname, cbps in (("1x", cost_1x), ("tca", cost_tca), ("2x", cost_2x)):
                    rep = run_h112_backtest_node(
                        ho_cat_tmp,
                        symbols=sorted(sig_m.keys()),
                        benchmark_symbols=bm_syms_ho,
                        signals_by_symbol=sig_m,
                        arm=best_arm,
                        cost_bps_per_side=cbps,
                        auto_reverse=False,
                        auto_reentry=True,
                        reentry_cooldown_secs=60,
                        tearsheet_path=ts_out if cname == "1x" else None,
                        tearsheet_title=(
                            f"Tier-0 SOTA H112 Holdout {leg} ({best_arm['arm_id']}, {hold_s}d, "
                            "COLLARED_LIMIT_OTO + breathing_compound + 60s Re-Entry)"
                        ),
                        benchmark_returns=spy_bench_ho if cname == "1x" else None,
                    )
                    ho_rets[leg][cname] = np.asarray(rep.get("trade_returns") or (), dtype=float)
                    if cname == "1x":
                        ho_node_stats[leg] = _extract_stats(rep, w_meta)
                        _record_ts(leg, ts_out)

            # 2) Full-Philosophy Combined Auto-Reverse + 60s Re-Entry Replay across 1x / TCA / 2x
            _log_stage(
                "  Running Holdout FULL-PHILOSOPHY Combined Auto-Reverse + 60s Re-Entry Replay..."
            )
            for cname, cbps in (("1x", cost_1x), ("tca", cost_tca), ("2x", cost_2x)):
                rep_ar = run_h112_backtest_node(
                    ho_cat_tmp,
                    symbols=sorted(sig_ho_ar.keys()),
                    benchmark_symbols=bm_syms_ho,
                    signals_by_symbol=sig_ho_ar,
                    arm=best_arm,
                    cost_bps_per_side=cbps,
                    auto_reverse=True,
                    auto_reentry=True,
                    reentry_cooldown_secs=60,
                    tearsheet_path=ts_ar if cname == "1x" else None,
                    tearsheet_title=(
                        f"Tier-0 SOTA H112 Holdout Full-Philosophy Auto-Reverse + 60s Re-Entry "
                        f"({best_arm['arm_id']}, {hold_s}d, COLLARED_LIMIT_OTO + breathing)"
                    ),
                    benchmark_returns=spy_bench_ho if cname == "1x" else None,
                )
                ho_rets["COMBINED_AUTOREVERSE"][cname] = np.asarray(
                    rep_ar.get("trade_returns") or (), dtype=float
                )
                if cname == "1x":
                    full_phil_stats = _extract_stats(rep_ar, meta_sig_ar)
                    ho_node_stats["COMBINED_AUTOREVERSE"] = full_phil_stats
                    _record_ts("COMBINED_AUTOREVERSE", ts_ar)
        finally:
            shutil.rmtree(ho_cat_tmp, ignore_errors=True)

        for cname in ("1x", "tca", "2x"):
            rl, rs = ho_rets["LONG"][cname], ho_rets["SHORT"][cname]
            ho_rets["COMBINED"][cname] = (
                np.concatenate([rl, rs]) if (rl.size or rs.size) else np.asarray([], float)
            )

        _log_stage("Stage 6/7: Running Real published-orb L1 Gate & 2022-2023 Bear Stress Block...")
        l1_primary, l1_prob = _evaluate_h112_l1_gate(
            lake_root,
            long_events=ho_sel_l,
            short_events=ho_sel_s,
            start_date=holdout_start,
            end_date=holdout_end,
            min_slices_per_leg=min_l1_slices_per_leg,
            max_spread_bps=DEFAULT_L1_MAX_SPREAD_BPS,
            long_signals_by_symbol=sig_ho_l,
            short_signals_by_symbol=sig_ho_s,
        )
        bear_stress = _run_h112_bear_stress_block(
            bear_catalog_dir, arm=best_arm, tearsheet_path=ts_bear, dry_run=False
        )
        if ts_bear.is_file():
            tearsheet_receipts.append(
                {
                    "leg": "BEAR_2022_2023",
                    "path": str(ts_bear),
                    "size_bytes": ts_bear.stat().st_size,
                    "sha256": _sha256_file(ts_bear),
                    "generator": "nautilus_trader.analysis.tearsheet.create_tearsheet",
                    "theme": "nautilus_dark",
                    "caddy_url": f"{resolve_tearsheets_base_url()}/tearsheets/{ts_bear.name}",
                }
            )

    _log_stage(
        "Stage 7/7: Running canonical 6-gate falsification (ZERO gate relaxation) & logging..."
    )
    prior_floor = int(prereg["trial_accounting"]["prior_ledger_cumulative_k_base"])
    prior_k = prior_floor if dry_run else read_prior_ledger_cumulative_k(ledger_path, prior_floor)
    n_trials_total = prior_k + len(arms)

    long_6g = _evaluate_leg_six_gates(
        returns_1x=ho_rets["LONG"]["1x"],
        returns_2x=ho_rets["LONG"]["2x"],
        returns_tca=ho_rets["LONG"]["tca"],
        l1_gate_info=l1_primary["LONG"],
        n_trials_total=n_trials_total,
        trial_returns=tuning_long_arrays,
    )
    short_6g = _evaluate_leg_six_gates(
        returns_1x=ho_rets["SHORT"]["1x"],
        returns_2x=ho_rets["SHORT"]["2x"],
        returns_tca=ho_rets["SHORT"]["tca"],
        l1_gate_info=l1_primary["SHORT"],
        n_trials_total=n_trials_total,
        trial_returns=tuning_short_arrays,
    )
    comb_6g = _evaluate_leg_six_gates(
        returns_1x=ho_rets["COMBINED"]["1x"],
        returns_2x=ho_rets["COMBINED"]["2x"],
        returns_tca=ho_rets["COMBINED"]["tca"],
        l1_gate_info=l1_primary["COMBINED"],
        n_trials_total=n_trials_total,
        trial_returns=tuning_comb_arrays,
    )
    ar_6g = _evaluate_leg_six_gates(
        returns_1x=ho_rets["COMBINED_AUTOREVERSE"]["1x"],
        returns_2x=ho_rets["COMBINED_AUTOREVERSE"]["2x"],
        returns_tca=ho_rets["COMBINED_AUTOREVERSE"]["tca"],
        l1_gate_info=l1_primary["COMBINED"],
        n_trials_total=n_trials_total,
        trial_returns=tuning_comb_arrays,
    )

    cross_leg_promoted = bool(long_6g["promoted"] and short_6g["promoted"])
    verdict = {
        "cross_leg_promoted": cross_leg_promoted,
        "overall_verdict": "PROMOTE" if cross_leg_promoted else "DISCARD",
        "long_verdict": long_6g["verdict"],
        "short_verdict": short_6g["verdict"],
        "combined_verdict": comb_6g["verdict"],
        "combined_autoreverse_verdict": ar_6g["verdict"],
        "rule": prereg["six_gate_promotion_contract"]["promote_rule"],
    }

    # Explicit A/B delta: Full-Philosophy Combined Auto-Reverse vs Independent Combined
    c1_bps = comb_6g["falsification_1x"].get("mean_bps")
    c2_bps = comb_6g["falsification_2x"].get("mean_bps")
    ar1_bps = ar_6g["falsification_1x"].get("mean_bps")
    ar2_bps = ar_6g["falsification_2x"].get("mean_bps")
    indep_n = int(comb_6g["falsification_1x"].get("n_trades") or 0)
    ar_n = int(ar_6g["falsification_1x"].get("n_trades") or 0)

    def _diff(a: Any, b: Any) -> float | None:
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return round(float(a) - float(b), 4)
        return None

    indep_l_ns = ho_node_stats.get("LONG") or {}
    indep_s_ns = ho_node_stats.get("SHORT") or {}
    indep_pnl_sum = (
        float(indep_l_ns.get("pnl_total_usd") or 0.0)
        + float(indep_s_ns.get("pnl_total_usd") or 0.0)
        if ("LONG" in ho_node_stats and "SHORT" in ho_node_stats)
        else None
    )
    auto_reverse_delta = {
        "mean_1x_bps_delta": _diff(ar1_bps, c1_bps),
        "mean_2x_bps_delta": _diff(ar2_bps, c2_bps),
        "independent_combined_1x_bps": c1_bps,
        "autoreverse_combined_1x_bps": ar1_bps,
        "independent_combined_2x_bps": c2_bps,
        "autoreverse_combined_2x_bps": ar2_bps,
        "trades_delta": ar_n - indep_n,
        "independent_combined_n_trades": indep_n,
        "autoreverse_combined_n_trades": ar_n,
        "autoreverse_payoff_ratio": full_phil_stats.get("payoff_ratio"),
        "autoreverse_profit_factor": full_phil_stats.get("profit_factor"),
        "autoreverse_sharpe_252": full_phil_stats.get("sharpe_ratio_252"),
        "autoreverse_max_drawdown_pct": full_phil_stats.get("max_drawdown_pct"),
        "autoreverse_total_return_pct": full_phil_stats.get("total_return_pct"),
        "independent_combined_pnl_usd_sum": round(indep_pnl_sum, 2)
        if indep_pnl_sum is not None
        else None,
        "autoreverse_pnl_usd": full_phil_stats.get("pnl_total_usd"),
        "pnl_usd_delta": _diff(full_phil_stats.get("pnl_total_usd"), indep_pnl_sum),
    }

    full_philosophy_autoreverse = {
        **full_phil_stats,
        "auto_reverses": int(full_phil_stats.get("auto_reverses_total", 0)),
        "auto_reentries": int(full_phil_stats.get("auto_reentries_total", 0)),
        "unprotected_shares_count": int(full_phil_stats.get("unprotected_shares_count", 0)),
        "auto_reverse_delta": auto_reverse_delta,
        "six_gate": ar_6g,
    }

    trial_accounting: dict[str, Any] = {
        "prior_cumulative_trials_base": prior_k,
        "h112_arms_evaluated": len(arms),
        "cumulative_trials_total": n_trials_total,
        "hlz_t_hurdle": round(float(res.hlz_t_hurdle(n_trials_total)), 4),
        "ledger_appended": False,
    }

    def _model_meta(mb: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "leg": mb["leg"],
            "target": mb["target"],
            "catboost_task_type": mb["catboost_task_type"],
            "train_rows": mb["train_rows"],
            "cal_rows": mb["cal_rows"],
            "train_end_date": mb["train_end_date"],
            "cal_start_date": mb["cal_start_date"],
            "cal_pearson_ic": mb["cal_pearson_ic"],
            "selected_features": mb["selected_features"],
            "shap_top_features": mb["shap_top_features"],
            "shapiq_top_interaction": mb["shapiq_top_interaction"],
        }

    holdout_six_gate = {
        "LONG": long_6g,
        "SHORT": short_6g,
        "COMBINED": comb_6g,
        "COMBINED_AUTOREVERSE": ar_6g,
    }
    h111_comp = _build_h111_comparison(
        h111_dossier_path, holdout_six_gate, ho_node_stats, bear_stress
    )

    # Headline payoff asymmetry defaults to the strongest positive-expectancy Holdout leg
    headline_leg = "SHORT"
    if "LONG" in ho_node_stats and "SHORT" in ho_node_stats:
        pf_l = float(ho_node_stats["LONG"].get("profit_factor") or 0.0)
        pf_s = float(ho_node_stats["SHORT"].get("profit_factor") or 0.0)
        headline_leg = "LONG" if pf_l > pf_s else "SHORT"
    hl_ns = ho_node_stats.get(headline_leg) or {}

    cost_table: dict[str, Any] = {
        "cost_1x_bps": float(eng.TCA_CALIBRATED_COST_BPS_1X),
        "cost_2x_bps": float(eng.TCA_CALIBRATED_COST_BPS_2X),
        "enable_default_sim_modules": True,
    }
    provenance_bundle = prov.build_provenance_bundle(
        study_id=str(prereg["trial_accounting"]["ledger_study_id"]),
        fill_model="UsEquitiesMicrostructureFillModel",
        latency_model="StaticLatencyModel(alpaca_sip_calibrated)",
        cost_table=cost_table,
        seed=20261129,
        claim_ceiling=(
            "DRY_RUN_SYNTHETIC_NO_CLAIM" if dry_run else "PREWALL_FALSIFICATION_PAPER_ONLY"
        ),
        n_trials_cumulative=n_trials_total,
        prereg_sha256=prereg_sha,
        dataset_metadata={
            "tuning_window": f"{tuning_start}..{tuning_end}",
            "holdout_window": f"{holdout_start}..{holdout_end}",
            "purge_gap_trading_days": purge_days,
            "dry_run": dry_run,
        },
        catalog_dir=None if dry_run else bear_catalog_dir,
        split_config=prov.SplitConfigV1(
            prewall_cutoff=PREWALL_CUTOFF_ISO,
            cpcv_min_samples=res.MIN_CPCV_SAMPLES,
            tuning_window=f"{tuning_start}..{tuning_end}",
            holdout_window=f"{holdout_start}..{holdout_end}",
            purge_gap_trading_days=purge_days,
        ),
    )
    compounding_run_id = provenance_bundle.manifest.compounding_run_id

    dossier: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "compounding_run_id": compounding_run_id,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "hypothesis_id": prereg["hypothesis_id"],
        "prewall_cutoff_iso": PREWALL_CUTOFF_ISO,
        "paper_only": True,
        "live_execution_enabled": False,
        "dry_run": dry_run,
        "risk_kernel_sha256": risk_sha,
        "provenance": provenance_bundle.manifest.model_dump(mode="json"),
        "preregistration": {
            "path": str(prereg_path),
            "prereg_sha256": prereg_sha,
        },
        "trial_accounting": trial_accounting,
        "pit_panel": {
            "tuning": tuning_panel_meta,
            "holdout": holdout_panel_meta,
        },
        "bear_2022_2023_catalog": bear_cat_meta,
        "bear_2022_2023_stress_block": bear_stress,
        "ml_conformal_models": {
            "LONG": {**_model_meta(long_model), "holdout_gate": ho_gate_l},
            "SHORT": {**_model_meta(short_model), "holdout_gate": ho_gate_s},
        },
        "tuning": {
            "selected_arm_id": best_arm["arm_id"],
            "selected_arm": best_arm,
            "best_tuning_objective": round(best_obj, 4),
            "arms_summary": tuning_arm_summaries,
        },
        "l1_queue_markout": l1_primary,
        "l1_prob_queue_sensitivity": l1_prob,
        "holdout_nautilus_stats": ho_node_stats,
        "full_philosophy_autoreverse": full_philosophy_autoreverse,
        "auto_reverse_delta": auto_reverse_delta,
        "auto_reverses": int(full_phil_stats.get("auto_reverses_total", 0)),
        "auto_reentries": (
            int((ho_node_stats.get("LONG") or {}).get("auto_reentries_total", 0))
            + int((ho_node_stats.get("SHORT") or {}).get("auto_reentries_total", 0))
            + int(full_phil_stats.get("auto_reentries_total", 0))
        ),
        "unprotected_shares_count": (
            int((ho_node_stats.get("LONG") or {}).get("unprotected_shares_count", 0))
            + int((ho_node_stats.get("SHORT") or {}).get("unprotected_shares_count", 0))
            + int(full_phil_stats.get("unprotected_shares_count", 0))
        ),
        "payoff_asymmetry": (
            {
                "arm_id": f"{best_arm['arm_id']}_{headline_leg}_H112_OTO",
                "trades_count": hl_ns.get("round_trip_trades_count"),
                "win_rate_pct": hl_ns.get("win_rate_pct"),
                "avg_winner_usd": hl_ns.get("avg_winner_usd"),
                "avg_loser_usd": hl_ns.get("avg_loser_usd"),
                "payoff_ratio": hl_ns.get("payoff_ratio"),
                "profit_factor": hl_ns.get("profit_factor"),
                "sharpe_ratio_252": hl_ns.get("sharpe_ratio_252"),
                "sortino_ratio_252": hl_ns.get("sortino_ratio_252"),
                "max_drawdown_pct": hl_ns.get("max_drawdown_pct"),
                "pnl_total_usd": hl_ns.get("pnl_total_usd"),
                "stops_attached_total": hl_ns.get("stops_attached_total"),
                "trailing_ratchets_total": hl_ns.get("trailing_ratchets_total"),
                "long_leg": ho_node_stats.get("LONG"),
                "short_leg": ho_node_stats.get("SHORT"),
                "combined_autoreverse": ho_node_stats.get("COMBINED_AUTOREVERSE"),
            }
            if hl_ns
            else {}
        ),
        "holdout_six_gate": holdout_six_gate,
        "h111_vs_h112_comparison": h111_comp,
        "tearsheets": tearsheet_receipts,
        "verdict": verdict,
        "mlflow": {"enabled": False, "logged": False, "run_id": None},
        "elapsed_secs": round(time.monotonic() - t0, 2),
    }

    comb_1x = ho_rets["COMBINED"]["1x"]
    trades_df = pl.DataFrame(
        {
            "trade_idx": list(range(int(comb_1x.size))),
            "return_1x": [float(x) for x in comb_1x.tolist()],
        }
    )
    eq_curve: list[float] = []
    eq = 1.0
    for r_val in comb_1x.tolist():
        eq *= 1.0 + float(r_val)
        eq_curve.append(round(eq, 8))
    equity_curve_df = pl.DataFrame(
        {"step": list(range(len(eq_curve))), "equity_multiplier": eq_curve}
    )

    if enable_mlflow and not dry_run:
        dossier["mlflow"] = _log_h112_to_mlflow(
            dossier,
            tracking_uri=mlflow_uri,
            experiment_name=DEFAULT_MLFLOW_EXPERIMENT,
            tearsheet_paths=[ts_long, ts_short, ts_ar, ts_bear],
            provenance_bundle=provenance_bundle,
            prereg=prereg,
            cost_table=cost_table,
            trades_df=trades_df,
            equity_curve_df=equity_curve_df,
        )
        dossier["provenance"] = provenance_bundle.manifest.model_dump(mode="json")

    if write_ledger and not dry_run:
        raw_run_id = dossier["mlflow"].get("run_id")
        ledger_res = _append_trial_ledger(
            ledger_path,
            study_id=str(prereg["trial_accounting"]["ledger_study_id"]),
            hypothesis_id=str(prereg["hypothesis_id"]),
            prereg_path=prereg_path,
            prereg_sha256=prereg_sha,
            arms_evaluated=len(arms),
            prior_k=prior_k,
            selected_arm_id=str(best_arm["arm_id"]),
            verdict=verdict,
            mlflow_run_id=raw_run_id if isinstance(raw_run_id, str) else None,
        )
        trial_accounting["ledger_appended"] = bool(ledger_res["appended"])
        trial_accounting["ledger_path"] = str(ledger_path)

    prov.write_canonical_dossier(
        dossier,
        manifests_dir=output_path.parent,
        study_slug="h112",
        legacy_path=output_path,
    )
    _log_stage(
        f"COMPLETE in {dossier['elapsed_secs']}s -> {output_path} "
        f"(verdict={verdict['overall_verdict']})"
    )
    return dossier


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "H112 Pre-Wall (<= 2026-10-15) Full-Philosophy Dual-Leg + Auto-Reverse / 60s Re-Entry"
        )
    )
    p.add_argument("--prereg-path", type=Path, default=DEFAULT_PREREG_PATH)
    p.add_argument("--lake-root", type=Path, default=DEFAULT_LAKE_ROOT)
    p.add_argument("--bear-catalog-dir", type=Path, default=DEFAULT_BEAR_CATALOG_DIR)
    p.add_argument("--output-path", type=Path, default=DEFAULT_DOSSIER_PATH)
    p.add_argument("--h111-dossier-path", type=Path, default=DEFAULT_H111_DOSSIER_PATH)
    p.add_argument("--ledger-path", type=Path, default=DEFAULT_LEDGER_PATH)
    p.add_argument("--tearsheet-dir", type=Path, default=DEFAULT_TEARSHEET_DIR)
    p.add_argument("--max-events-per-leg", type=int, default=200)
    p.add_argument("--min-l1-slices-per-leg", type=int, default=36)
    p.add_argument("--mlflow", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--mlflow-uri", type=str, default=resolve_mlflow_tracking_uri())
    p.add_argument("--write-ledger", action="store_true", default=False)
    p.add_argument("--dry-run", action="store_true", default=False)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    dossier = run_h112_study(
        prereg_path=args.prereg_path,
        lake_root=args.lake_root,
        bear_catalog_dir=args.bear_catalog_dir,
        output_path=args.output_path,
        h111_dossier_path=args.h111_dossier_path,
        ledger_path=args.ledger_path,
        tearsheet_dir=args.tearsheet_dir,
        max_events_per_leg=args.max_events_per_leg,
        min_l1_slices_per_leg=args.min_l1_slices_per_leg,
        enable_mlflow=bool(args.mlflow),
        mlflow_uri=args.mlflow_uri,
        write_ledger=bool(args.write_ledger),
        dry_run=bool(args.dry_run),
    )
    print(
        json.dumps(
            {
                "output_path": str(args.output_path),
                "hypothesis_id": dossier["hypothesis_id"],
                "selected_arm_id": dossier["tuning"]["selected_arm_id"],
                "trial_accounting": dossier["trial_accounting"],
                "l1_long": dossier["l1_queue_markout"]["LONG"],
                "l1_short": dossier["l1_queue_markout"]["SHORT"],
                "full_philosophy_autoreverse": {
                    k: dossier["full_philosophy_autoreverse"].get(k)
                    for k in (
                        "round_trip_trades_count",
                        "win_rate_pct",
                        "payoff_ratio",
                        "profit_factor",
                        "sharpe_ratio_252",
                        "max_drawdown_pct",
                        "total_return_pct",
                        "pnl_total_usd",
                        "auto_reverses",
                        "auto_reentries",
                        "unprotected_shares_count",
                        "auto_reverse_delta",
                    )
                },
                "bear_2022_2023_stress_block": dossier["bear_2022_2023_stress_block"],
                "holdout_summary": {
                    leg: {
                        "n_trades": dossier["holdout_six_gate"][leg]["falsification_1x"][
                            "n_trades"
                        ],
                        "mean_1x_bps": dossier["holdout_six_gate"][leg]["falsification_1x"][
                            "mean_bps"
                        ],
                        "mean_tca_bps": dossier["holdout_six_gate"][leg][
                            "falsification_tca_liquid"
                        ]["mean_bps"],
                        "mean_2x_bps": dossier["holdout_six_gate"][leg]["falsification_2x"][
                            "mean_bps"
                        ],
                        "cpcv_paths": dossier["holdout_six_gate"][leg]["falsification_1x"][
                            "cpcv_oos_paths"
                        ],
                        "dsr": dossier["holdout_six_gate"][leg]["falsification_1x"]["dsr"],
                        "pbo": dossier["holdout_six_gate"][leg]["falsification_1x"]["pbo"],
                        "spa_p": dossier["holdout_six_gate"][leg]["falsification_1x"]["spa_p"],
                        "hac_t": dossier["holdout_six_gate"][leg]["falsification_1x"]["hac_t"],
                        "gates_passed": (
                            f"{dossier['holdout_six_gate'][leg]['gates_passed_count']}/6"
                        ),
                        "verdict": dossier["holdout_six_gate"][leg]["verdict"],
                    }
                    for leg in ("LONG", "SHORT", "COMBINED", "COMBINED_AUTOREVERSE")
                },
                "h111_vs_h112_comparison": dossier["h111_vs_h112_comparison"],
                "tearsheets": dossier["tearsheets"],
                "verdict": dossier["verdict"],
                "mlflow": dossier["mlflow"],
                "elapsed_secs": dossier["elapsed_secs"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
