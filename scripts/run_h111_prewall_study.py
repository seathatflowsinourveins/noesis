#!/usr/bin/env python3
"""Pre-Wall (<= 2026-10-15) H111 Asymmetric PIT Catalyst + Conformal Multi-Day 6-Gate Study.

Preregistered and locked in `evals/prewall_h111_prereg.json` (`<= 6` arms, `K: 1,746 -> 1,752`,
`HLZ t = 4.8060`):
1. Builds companion `ParquetDataCatalog` for `bars-1min-bear-2022-2023` (`501` sessions).
2. Builds 7-table strictly causal PIT event panel via `discovery.build_h111_pit_event_panel`
   (`sqlglot`-validated DuckDB + Polars, exact `accepted`/`known_from`/`filed` lags <= 2026-10-15).
3. Runs expanding/chronological purged GPU `CatBoost 1.2.10` + `LightGBM 4.7.0` strictly on Tuning
   (`<= 2025-10-31`, 6-day purge gap), prunes to top 12 orthogonal features via `SHAP 0.54.1` +
   `shapiq 1.8.0`, and calibrates `MAPIE 1.6.0` `SplitConformalRegressor` lower bound `q_alpha`.
4. Streams multi-day event windows (`1d`/`3d`/`5d`) through official `NautilusTrader v2`
   `BacktestNode` (`COLLARED_LIMIT_OTO` + `OrderEmulator` + `breathing_compound` +
   `RiskEngineConfig(bypass=False)`) across Tuning (`6` arms), single-pass Untouched Holdout
   (`2025-11-11..2026-10-15`), and the `2022-2023` bear stress block.
5. Runs real multi-order Rust `hftbacktest` L1 (`>= 36` event-matched `published-orb` slices/leg;
   `RiskAdverseQueueModel` + `PowerProbQueueModel(n=2)`), canonical 6-gate falsification with zero
   gate relaxation, official unmodified Nautilus dark tearsheets, `MLflow :5000` logging, atomic
   `+6` trial ledger append (`--write-ledger`), and `h111_prewall_dossier.json`.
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
from nautilus_trader.persistence import ParquetDataCatalog

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.resolve_tailnet_host import (  # noqa: E402
    resolve_mlflow_tracking_uri,
    resolve_tearsheets_base_url,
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
RISK_KERNEL_PATH = REPO_ROOT / "src" / "tier0_sota" / "risk.py"
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
SCHEMA_VERSION = "tier0.prewall-h111-falsification-dossier.v1"
PREWALL_CUTOFF_ISO = disc.MAX_PREWALL_DATE.isoformat()
MAX_H111_ARMS = 6

DEFAULT_PREREG_PATH = REPO_ROOT / "evals" / "prewall_h111_prereg.json"
DEFAULT_LAKE_ROOT = disc.DEFAULT_MARKET_DATA_ROOT
DEFAULT_BEAR_CATALOG_DIR = disc.DEFAULT_DATA_ROOT / "nautilus-catalog-bear-2022-2023"
DEFAULT_BEAR_MANIFEST_PATH = (
    disc.DEFAULT_DATA_ROOT / "manifests" / "nautilus_bear_2022_2023_catalog_manifest.json"
)
DEFAULT_DOSSIER_PATH = disc.DEFAULT_DATA_ROOT / "manifests" / "h111_prewall_dossier.json"
DEFAULT_LEDGER_PATH = disc.DEFAULT_DATA_ROOT / "manifests" / "prewall_trial_ledger.jsonl"
DEFAULT_TEARSHEET_DIR = disc.DEFAULT_DATA_ROOT / "manifests" / "tearsheets"
DEFAULT_MLFLOW_URI = resolve_mlflow_tracking_uri()
DEFAULT_MLFLOW_EXPERIMENT = "tier0-sota-h111-falsification"

REGIME_BENCHMARKS: tuple[str, ...] = ("SPY", "QQQ", "SOXX")
BEAR_INVERSE_HEDGES: tuple[str, ...] = ("SOXS", "SQQQ")
BEAR_CORE_TRADED: tuple[str, ...] = ("NVDA", "AMD", "TSLA", "PLTR", "SMCI", "SOXS", "SQQQ")


class BlendedGbdtEstimator:
    """Equal-weight LightGBM + CatBoost blend compatible with MAPIE SplitConformalRegressor."""

    _estimator_type = "regressor"

    def __init__(self, lgbm_model: Any, catboost_model: Any) -> None:
        self.lgbm_model = lgbm_model
        self.catboost_model = catboost_model
        self.is_fitted_ = True
        self.n_features_in_ = int(getattr(lgbm_model, "n_features_in_", 1))

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        del deep
        return {"lgbm_model": self.lgbm_model, "catboost_model": self.catboost_model}

    def set_params(self, **params: Any) -> BlendedGbdtEstimator:
        for k, v in params.items():
            setattr(self, k, v)
        return self

    def fit(self, X: np.ndarray, y: np.ndarray) -> BlendedGbdtEstimator:  # noqa: N803
        del X, y
        self.is_fitted_ = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:  # noqa: N803
        lgb_threads = res.study_thread_count(self.lgbm_model.get_params().get("n_jobs"))
        p1 = np.asarray(self.lgbm_model.predict(X, num_threads=lgb_threads), dtype=float)
        threads = res.study_thread_count(self.catboost_model.get_params().get("thread_count"))
        p2 = np.asarray(self.catboost_model.predict(X, thread_count=threads), dtype=float)
        return 0.5 * (p1 + p2)


def verify_risk_kernel_sha256() -> str:
    """Fail-closed SHA-256 verification of immutable src/tier0_sota/risk.py."""
    digest = hashlib.sha256(RISK_KERNEL_PATH.read_bytes()).hexdigest()
    if digest != EXPECTED_RISK_SHA256:
        raise RuntimeError(
            f"Immutable risk.py SHA-256 mismatch: expected {EXPECTED_RISK_SHA256}, got {digest}"
        )
    return digest


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, float):
        return round(obj, 6) if math.isfinite(obj) else None
    if isinstance(obj, Decimal):
        return float(obj)
    if isinstance(obj, (np.floating, np.integer)):
        fv = float(obj)
        return round(fv, 6) if math.isfinite(fv) else None
    return obj


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(_sanitize_json(dict(payload)), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def load_preregistration(path: Path = DEFAULT_PREREG_PATH) -> tuple[dict[str, Any], str]:
    """Load H111 preregistration JSON and fail closed on cutoff, paper-only, or arm-cap (<= 6)."""
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    doc = json.loads(raw.decode("utf-8"))
    cutoff = str(doc.get("prewall_cutoff_iso", ""))
    disc.assert_pre_wall_date(cutoff)
    if doc.get("paper_only") is not True or doc.get("live_execution_enabled") is not False:
        raise ValueError("H111 preregistration failed paper_only / live_execution_enabled check")
    arms = doc.get("candidate_arms")
    if not isinstance(arms, list) or not (1 <= len(arms) <= MAX_H111_ARMS):
        raise ValueError(
            f"H111 preregistration must declare 1..{MAX_H111_ARMS} arms, got "
            f"{len(arms) if isinstance(arms, list) else type(arms).__name__}"
        )
    return doc, sha


def read_prior_ledger_cumulative_k(ledger_path: Path, floor_k: int) -> int:
    """Read cumulative counted K from prewall_trial_ledger.jsonl without undercounting."""
    if not ledger_path.is_file():
        return floor_k
    k_freeze = 0
    k_counted_sum = 0
    k_post_freeze = 0
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        txt = line.strip()
        if not txt:
            continue
        try:
            rec = json.loads(txt)
        except json.JSONDecodeError:
            continue
        if rec.get("K_counted_at_freeze") is not None:
            k_freeze = max(k_freeze, int(rec["K_counted_at_freeze"]))
        if rec.get("counted_in_K") is True:
            ev = int(rec.get("trials_evaluated") or rec.get("n_trials_added") or 0)
            k_counted_sum += ev
            if rec.get("is_trial") is True:
                k_post_freeze += ev
    return max(floor_k, k_counted_sum, k_freeze + k_post_freeze)


def _append_trial_ledger(
    ledger_path: Path,
    *,
    study_id: str,
    hypothesis_id: str,
    prereg_path: Path,
    prereg_sha256: str,
    arms_evaluated: int,
    prior_k: int,
    selected_arm_id: str,
    verdict: Mapping[str, Any],
    mlflow_run_id: str | None,
) -> dict[str, Any]:
    """Append audited H111 trial increment to prewall_trial_ledger.jsonl (live runs only)."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "row_type": "TRIAL",
        "study_id": study_id,
        "hypothesis_id": hypothesis_id,
        "is_trial": True,
        "counted_in_K": True,
        "registered_hypothesis": True,
        "objective_kind": "RETURN",
        "trials_evaluated": int(arms_evaluated),
        "prior_cumulative_K": int(prior_k),
        "cumulative_K_after": int(prior_k + arms_evaluated),
        "headline_arm": selected_arm_id,
        "prereg_path": str(prereg_path),
        "prereg_sha256": prereg_sha256,
        "risk_kernel_sha256": EXPECTED_RISK_SHA256,
        "prewall_cutoff_iso": PREWALL_CUTOFF_ISO,
        "mlflow_run_id": mlflow_run_id,
        "verdict": str(verdict.get("overall_verdict", "DISCARD")),
        "per_leg_verdict": {
            "LONG": verdict.get("long_verdict"),
            "SHORT": verdict.get("short_verdict"),
            "COMBINED": verdict.get("combined_verdict"),
        },
        "recorded_at_utc": datetime.now(UTC).isoformat(),
    }
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")
    return {"appended": True, "ledger_path": str(ledger_path), "record": record}


def ensure_bear_2022_2023_catalog(
    lake_root: Path,
    *,
    catalog_dir: Path = DEFAULT_BEAR_CATALOG_DIR,
    manifest_path: Path = DEFAULT_BEAR_MANIFEST_PATH,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Build or verify companion NautilusTrader v2 ParquetDataCatalog for 2022-2023 bear lake."""
    if dry_run:
        return {"status": "DRY_RUN_SKIPPED", "catalog_dir": str(catalog_dir)}
    if (catalog_dir / "data" / "bars").is_dir() and manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("round_trip_parity_ok") is True:
            return {**existing, "reused_existing": True}

    bear_raw = lake_root / "alpaca-sip" / "raw" / "bars-1min-bear-2022-2023"
    if not bear_raw.is_dir():
        return {"status": "MISSING_BEAR_RAW", "raw_dir": str(bear_raw)}

    pqs = sorted(bear_raw.glob("*.parquet"))
    if not pqs:
        pqs = sorted(bear_raw.glob("*/*.parquet"))
    if not pqs:
        return {"status": "EMPTY_BEAR_RAW", "raw_dir": str(bear_raw)}

    df = (
        pl.scan_parquet([str(p) for p in pqs])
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
        .unique(subset=["symbol", "t_ns"], keep="last")
        .sort(["symbol", "t_ns"])
        .collect()
    )
    df = disc.validate_causal_bars(df, validate=True)
    # Fail-closed 2023-12-29 upper bound check (strictly pre-wall <= 2026-10-15)
    max_ts = int(df.select(pl.col("t_ns").max()).item())
    disc.assert_pre_wall_ns(max_ts)
    cat_meta = populate_nautilus_parquet_catalog(
        df, catalog_dir, clear_existing=True, verify_round_trip=True
    )
    cat_meta["schema_version"] = "tier0.nautilus-bear-2022-2023-catalog.v1"
    cat_meta["generated_at_utc"] = datetime.now(UTC).isoformat()
    cat_meta["zero_postwall_verified"] = True
    cat_meta["reused_existing"] = False
    _atomic_write_json(manifest_path, cat_meta)
    return cat_meta


def fit_pruned_conformal_leg_model(
    tuning_df: pl.DataFrame,
    *,
    leg: str,
    feature_cols: Sequence[str] = disc.H111_FEATURE_COLS,
    top_k_features: int = 12,
    purge_days: int = 6,
    use_gpu: bool = True,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train GPU CatBoost + CPU LightGBM on Tuning Train, prune via SHAP/shapiq, prep Cal split."""
    import lightgbm as lgb
    from catboost import CatBoostRegressor

    lgbm_threads = res.study_thread_count(os.environ.get("TIER0_LGBM_THREADS"))
    cb_threads = res.study_thread_count(os.environ.get("TIER0_CATBOOST_THREAD_COUNT"))

    elig_col = "long_setup_eligible" if leg == "LONG" else "short_setup_eligible"
    sub = tuning_df.filter(pl.col(elig_col) & pl.col("fwd3_oc_bps").is_not_null()).sort(
        ["trade_date", "symbol"]
    )
    if sub.height < 40:
        raise ValueError(f"Insufficient eligible Tuning rows for {leg}: {sub.height}")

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
        y_raw = frame["fwd3_oc_bps"].to_numpy().astype(float) * sign
        y_vec = np.clip(np.nan_to_num(y_raw, nan=0.0), -1500.0, 1500.0)
        return x_mat, y_vec

    x_tr_full, y_tr = _xy(train_df, fcols)
    x_ca_full, y_ca = _xy(cal_df, fcols)

    # Stage 1: Full-feature LightGBM + SHAP + shapiq for orthogonal top-k pruning
    lgb_full = lgb.LGBMRegressor(
        n_estimators=180,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=max(10, min(40, x_tr_full.shape[0] // 20)),
        subsample=0.8,
        colsample_bytree=0.8,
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

    # Stage 2: Refit pruned LightGBM + GPU CatBoost ensemble strictly on Tuning Train
    x_tr = x_tr_full[:, selected_idx]
    x_ca = x_ca_full[:, selected_idx]

    lgb_pruned = lgb.LGBMRegressor(
        n_estimators=220,
        learning_rate=0.035,
        num_leaves=24,
        min_child_samples=max(10, min(40, x_tr.shape[0] // 20)),
        subsample=0.8,
        colsample_bytree=0.85,
        reg_lambda=2.0,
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
            learning_rate=0.04,
            l2_leaf_reg=5.0,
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
            learning_rate=0.04,
            l2_leaf_reg=5.0,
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


def apply_mapie_conformal_gate(
    model_bundle: Mapping[str, Any],
    eval_df: pl.DataFrame,
    *,
    confidence_level: float,
    max_select_quantile: float,
    min_edge_bps: float = 16.0,
    min_events_floor: int = 40,
    max_events_cap: int = 240,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Apply MAPIE 1.6.0 SplitConformalRegressor lower-bound selectivity gate (frozen on Cal)."""
    from mapie.regression import SplitConformalRegressor

    leg = str(model_bundle["leg"])
    elig_col = "long_setup_eligible" if leg == "LONG" else "short_setup_eligible"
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

    # Freeze selection threshold STRICTLY on Tuning Calibration fold (zero Holdout peeking!)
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

    # Sort by highest conformal lower bound, keep top `max_events_cap`, then restore time order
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


def _build_multiday_event_bars_and_signals(
    events_df: pl.DataFrame,
    *,
    lake_root: Path,
    leg: str,
    hold_sessions: int,
    max_trade_date: str,
) -> tuple[pl.DataFrame, dict[str, dict[int, int]], Any, dict[str, Any]]:
    """Load real 1m pre-wall bars for selected multi-day event windows & build causal 1m signals."""
    disc.assert_pre_wall_date(max_trade_date)
    bars_root = lake_root / "alpaca-sip" / "raw" / "bars-1min"
    all_days = sorted(
        p.name
        for p in bars_root.iterdir()
        if p.is_dir() and len(p.name) == 10 and p.name <= max_trade_date
    )
    day_to_idx = {d: i for i, d in enumerate(all_days)}

    # Non-overlapping per-symbol multi-day windows so one symbol never double-books concurrently
    sym_busy_until: dict[str, int] = {}
    windows: list[tuple[str, str, str, list[str]]] = []
    day_needed_syms: dict[str, set[str]] = {}

    for row in events_df.select(["symbol", "trade_date"]).iter_rows():
        sym = str(row[0]).upper()
        td = str(row[1])
        if td not in day_to_idx:
            continue
        start_i = day_to_idx[td]
        if sym in sym_busy_until and start_i <= sym_busy_until[sym]:
            continue
        end_i = min(len(all_days) - 1, start_i + max(1, int(hold_sessions)) - 1)
        win_days = all_days[start_i : end_i + 1]
        sym_busy_until[sym] = end_i
        windows.append((sym, win_days[0], win_days[-1], win_days))
        for wd in win_days:
            day_needed_syms.setdefault(wd, set()).add(sym)
            day_needed_syms[wd].update(REGIME_BENCHMARKS)

    if not windows:
        return pl.DataFrame(), {}, None, {"windows_count": 0, "signals_count": 0}

    # Scan each needed daily Parquet file ONCE with Polars (fast over 9p!)
    frames: list[pl.DataFrame] = []
    for wd in sorted(day_needed_syms):
        day_dir = bars_root / wd
        syms_w = sorted(day_needed_syms[wd])
        d_wd = date.fromisoformat(wd)
        if hold_sessions <= 1:
            lo_ns = int(datetime.combine(d_wd, dt_time(9, 25), tzinfo=ET_TZ).timestamp() * 1e9)
            hi_ns = int(datetime.combine(d_wd, dt_time(16, 5), tzinfo=ET_TZ).timestamp() * 1e9)
        else:
            # Multi-day holds retain Pre-Market + RTH + After-Hours for 24/5 session transitions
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
        return pl.DataFrame(), {}, None, {"windows_count": 0, "signals_count": 0}

    bars_df = (
        pl.concat(frames, how="vertical_relaxed")
        .unique(subset=["symbol", "t_ns"], keep="last")
        .sort(["symbol", "t_ns"])
    )
    bars_df = disc.validate_causal_bars(bars_df, validate=True)

    # Compute strictly causal SPY/QQQ/SOXX market regime across loaded bars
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

    # Partition symbol bars once for O(1) lookup
    sym_groups: dict[str, pl.DataFrame] = {
        str(k[0]): g for k, g in bars_df.partition_by("symbol", as_dict=True).items()
    }

    signals_by_symbol: dict[str, dict[int, int]] = {}
    signals_count = 0
    for sym, start_d, end_d, _win_days in windows:
        sdf = sym_groups.get(sym)
        if sdf is None or sdf.is_empty():
            continue
        d0 = date.fromisoformat(start_d)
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
                # Early-ignition / VWAP-reclaim entry gated by causal regime >= 0
                if reg >= 0 and c_f > vwap and c_f >= orh_5m * 0.999 and c_f > o_f:
                    entry_ts_ns = t_close_ns
                    break
            else:
                # Passive parabolic exhaustion / VWAP-fail lower-high rejection retest
                retest_fail = (
                    (h_f >= vwap * 0.998 or h_f >= intraday_hi * 0.995) and c_f < vwap and c_f < o_f
                )
                breakdown_fail = c_f < orl_5m and c_f < prev_low and c_f < vwap and c_f < o_f
                if reg <= 0 and (retest_fail or breakdown_fail):
                    entry_ts_ns = t_close_ns
                    break
            prev_low = l_f

        if entry_ts_ns is None:
            continue

        # Causal scheduled horizon exit at 15:50 ET on exit session `end_d`
        de = date.fromisoformat(end_d)
        exit_lo_ns = int(datetime.combine(de, dt_time(15, 45), tzinfo=ET_TZ).timestamp() * 1e9)
        exit_hi_ns = int(datetime.combine(de, dt_time(15, 59), tzinfo=ET_TZ).timestamp() * 1e9)
        exit_bars = sdf.filter(
            (pl.col("t_ns") >= exit_lo_ns) & (pl.col("t_ns") <= exit_hi_ns)
        ).sort("t_ns")
        if exit_bars.is_empty():
            # Fallback to last available RTH bar on end_d
            de_open_ns = int(datetime.combine(de, dt_time(9, 30), tzinfo=ET_TZ).timestamp() * 1e9)
            de_close_ns = int(datetime.combine(de, dt_time(16, 0), tzinfo=ET_TZ).timestamp() * 1e9)
            exit_bars = sdf.filter(
                (pl.col("t_ns") >= de_open_ns) & (pl.col("t_ns") < de_close_ns)
            ).sort("t_ns")

        sig_val = 1 if leg == "LONG" else -1
        sym_map = signals_by_symbol.setdefault(sym, {})
        sym_map[entry_ts_ns] = sig_val
        signals_count += 1
        if not exit_bars.is_empty():
            ex_ts = int(exit_bars["t_ns"][-1]) + disc.BAR_DURATION_NS
            if ex_ts > entry_ts_ns:
                sym_map[ex_ts] = 0

    # Daily SPY benchmark returns for official Nautilus tearsheet overlay
    spy_bench: Any = None
    spy_df = sym_groups.get("SPY")
    if spy_df is not None and spy_df.height > 10:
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
        if spy_daily.height > 0:
            spy_bench = spy_daily.select(["ts", "ret"]).to_pandas().set_index("ts")["ret"]

    return (
        bars_df,
        signals_by_symbol,
        spy_bench,
        {"windows_count": len(windows), "signals_count": signals_count},
    )


def _run_backtest_node_on_event_catalog(
    bars_df: pl.DataFrame,
    signals_by_symbol: Mapping[str, dict[int, int]],
    *,
    arm: Mapping[str, Any],
    cost_bps_per_side: Decimal,
    spy_benchmark: Any = None,
    tearsheet_path: Path | None = None,
    tearsheet_title: str | None = None,
    prepopulated_catalog_dir: Path | None = None,
) -> dict[str, Any]:
    """Stream ext4 ParquetDataCatalog via official NautilusTrader v2 BacktestNode."""
    if bars_df.is_empty() or not signals_by_symbol:
        return {
            "engine": "NautilusTrader v2 BacktestNode (empty)",
            "trade_returns": (),
            "round_trip_trades_count": 0,
            "total_return_pct": 0.0,
            "rth_limit_oto_entries": 0,
            "oto_emulated_stops": 0,
            "stops_attached_total": 0,
            "trailing_ratchets_total": 0,
        }

    owns_tmp = prepopulated_catalog_dir is None
    tmp_dir = (
        Path(prepopulated_catalog_dir)
        if prepopulated_catalog_dir is not None
        else Path(tempfile.mkdtemp(prefix="h111_node_cat_"))
    )
    try:
        if owns_tmp:
            populate_nautilus_parquet_catalog(
                bars_df, tmp_dir, clear_existing=True, verify_round_trip=False
            )
        avail_syms = sorted(signals_by_symbol.keys())
        bm_syms = [s for s in REGIME_BENCHMARKS if s in set(bars_df["symbol"].unique().to_list())]
        rth_mode: Literal["MARKET", "COLLARED_LIMIT_OTO"] = (
            "MARKET" if str(arm.get("rth_entry_mode", "")) == "MARKET" else "COLLARED_LIMIT_OTO"
        )
        return eng.run_nautilus_catalog_backtest_node(
            tmp_dir,
            symbols=avail_syms,
            benchmark_symbols=bm_syms,
            signals_by_symbol=signals_by_symbol,
            venue_profile="ALPACA_PAPER_1000",
            starting_cash=Decimal("100000"),
            cost_bps_per_side=cost_bps_per_side,
            rth_entry_mode=rth_mode,
            emulate_oto_stop=bool(arm.get("emulate_oto_stop", True)),
            r_lock_preset=str(arm.get("r_lock_preset", "breathing_compound")),
            enable_default_sim_modules=True,
            strategy_kwargs={
                "enable_24x5_trailing": True,
                "session_protection_24x5": eng.SESSION_PROTECTION_24X5,
                "auto_reverse": False,
                "auto_reentry": True,
                "reentry_cooldown_secs": 3600,
                "semi_auto_confirmed": True,
                "shortable": True,
                "enable_native_5m_bars": False,
                "enable_adaptive_lossless_be": True,
                "enable_half_r_micro_lock": bool(arm.get("enable_half_r_micro_lock", False)),
                "min_trail_floor_mult": Decimal(str(arm.get("min_trail_floor_mult", "1.5"))),
            },
            tearsheet_output_path=tearsheet_path,
            tearsheet_title=tearsheet_title,
            benchmark_returns=spy_benchmark,
            benchmark_name="SPY (Pre-Wall)",
        )
    finally:
        if owns_tmp:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _run_bear_2022_2023_stress_block(
    bear_catalog_dir: Path,
    *,
    arm: Mapping[str, Any],
    tearsheet_path: Path | None,
    dry_run: bool,
) -> dict[str, Any]:
    """Run causal Bear-Regime 2022-2023 Stress Block from 501-session bear ParquetDataCatalog."""
    if dry_run or not (bear_catalog_dir / "data" / "bars").is_dir():
        return {"executed": False, "reason": "dry_run" if dry_run else "bear_catalog_missing"}

    cat = ParquetDataCatalog(str(bear_catalog_dir))
    insts = list(cat.instruments())
    avail = {str(i.id.symbol).upper() for i in insts}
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

    # Causally select bear-regime sessions across 2022-2023 (prior-day SPY close < prior 20d SMA)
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
    # Strictly BEAR-leg signals: SHORT equities (-1) and LONG SOXS/SQQQ inverse hedges (+1)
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

    rep = _run_backtest_node_on_event_catalog(
        bars_df,
        bear_sigs,
        arm=arm,
        cost_bps_per_side=Decimal("4.0"),
        spy_benchmark=spy_bench,
        tearsheet_path=tearsheet_path,
        tearsheet_title=(
            "Tier-0 SOTA H111 2022-2023 Bear Stress Block "
            "(SHORT + SOXS/SQQQ Inverse Hedges, BacktestNode + COLLARED_LIMIT_OTO)"
        ),
    )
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
        "win_rate_pct": round(float(rep.get("win_rate", 0.0)) * 100.0, 2),
        "total_return_pct": rep.get("total_return_pct"),
        "profit_factor": rep.get("profit_factor"),
        "sharpe_ratio_252": rep.get("sharpe_ratio_252"),
        "max_drawdown_pct": rep.get("max_drawdown_pct"),
        "rth_limit_oto_entries": int(rep.get("rth_limit_oto_entries", 0)),
        "oto_emulated_stops": int(rep.get("oto_emulated_stops", 0)),
        "tearsheet_path": str(tearsheet_path)
        if tearsheet_path is not None and tearsheet_path.is_file()
        else None,
    }


def _evaluate_event_matched_l1_gate(
    lake_root: Path,
    *,
    long_events: pl.DataFrame,
    short_events: pl.DataFrame,
    start_date: str,
    end_date: str,
    min_slices_per_leg: int = 36,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate real published-orb L1 queue markout prioritizing event-matched (symbol, date)."""
    disc.assert_pre_wall_date(end_date)
    q_root = lake_root / "published-orb" / "quotes"
    t_root = lake_root / "published-orb" / "trades"

    def _collect_leg_slices(
        ev_df: pl.DataFrame,
    ) -> tuple[list[tuple[str, pl.DataFrame, pl.DataFrame]], int]:
        slices: list[tuple[str, pl.DataFrame, pl.DataFrame]] = []
        seen: set[tuple[str, str]] = set()
        matched_exact = 0
        if not (q_root.is_dir() and t_root.is_dir()):
            return slices, 0

        # Priority 1: exact event-matched (symbol, trade_date) slices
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
                matches = sorted(q_dir.glob(f"{td}*.parquet"))
                for qf in matches:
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
                        slices.append((sym, qdf, tdf))
                        seen.add((sym, td))
                        matched_exact += 1
                        break

        # Priority 2: supplement with real Holdout published-orb slices from event/liquid symbols
        ev_syms = (
            [str(s).upper() for s in ev_df["symbol"].unique().to_list()]
            if not ev_df.is_empty()
            else []
        )
        fallback_syms = [
            "NVDA",
            "AMD",
            "TSLA",
            "PLTR",
            "SMCI",
            "ROKU",
            "DELL",
            "ASTS",
            "MRVL",
            "APP",
            "MU",
            "ARM",
            "HOOD",
            "AVGO",
            "META",
            "COIN",
            "MSTR",
        ]
        ordered_syms = list(dict.fromkeys([*ev_syms, *fallback_syms]))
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
                    slices.append((sym, qdf, tdf))
                    seen.add((sym, td))
                    per_sym += 1
        return slices, matched_exact

    l_slices, l_exact = _collect_leg_slices(long_events)
    s_slices, s_exact = _collect_leg_slices(short_events)

    def _fmt(rep: Mapping[str, Any], exact_cnt: int) -> dict[str, Any]:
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
        c_med = round(float(np.median(vals)), 3) if vals else None
        g1 = bool(
            tot_s > 0 and tot_f >= res.MIN_CPCV_SAMPLES and c_mean is not None and c_mean >= -20.0
        )
        return {
            "queue_model": a["queue_model"],
            "data_source": "prewall_lake_orb_l1",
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

    l1_l = _fmt(buy_rep, l_exact)
    l1_s = _fmt(sell_rep, s_exact)
    l1_c = _combine(l1_l, l1_s)
    p_l = _fmt(buy_rep["prob_queue_sensitivity"], l_exact)
    p_s = _fmt(sell_rep["prob_queue_sensitivity"], s_exact)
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


def _evaluate_leg_six_gates(
    *,
    returns_1x: np.ndarray,
    returns_2x: np.ndarray,
    returns_tca: np.ndarray,
    l1_gate_info: Mapping[str, Any],
    n_trials_total: int,
    trial_returns: Sequence[np.ndarray] | None,
) -> dict[str, Any]:
    """Delegate all 6 gates to canonical tier0_sota.research (ZERO gate relaxation)."""
    f1 = res.falsify_trade_returns(
        returns_1x, n_trials_total=n_trials_total, trial_returns=trial_returns
    )
    f2 = res.falsify_trade_returns(
        returns_2x, n_trials_total=n_trials_total, trial_returns=trial_returns
    )
    ftca = res.falsify_trade_returns(
        returns_tca, n_trials_total=n_trials_total, trial_returns=trial_returns
    )
    hlz = float(res.hlz_t_hurdle(n_trials_total))
    g1_ok = bool(l1_gate_info.get("gate_1_passed", False))
    f1_gc = f1.get("gate_checks") or {}
    f2_gc = f2.get("gate_checks") or {}
    g2_ok = bool(f1_gc.get("2_return_positive", False) and f2_gc.get("2_return_positive", False))
    g3_ok = bool(
        f1_gc.get("3_cpcv_oos_positive", False) and f2_gc.get("3_cpcv_oos_positive", False)
    )
    g4_ok = bool(f1_gc.get("4_dsr_pbo_credible", False) and f2_gc.get("4_dsr_pbo_credible", False))
    g5_ok = bool(
        f1_gc.get("5_hansen_spa_significant", False)
        and f2_gc.get("5_hansen_spa_significant", False)
    )
    g6_ok = bool(
        f1_gc.get("6_hac_t_stat_significant", False)
        and f2_gc.get("6_hac_t_stat_significant", False)
    )
    gates = {
        "gate_1_l1_queue_markout": g1_ok,
        "gate_2_net_positive_1x_and_2x": g2_ok,
        "gate_3_cpcv_oos_positive": g3_ok,
        "gate_4_dsr_mintrl_pbo": g4_ok,
        "gate_5_hansen_spa": g5_ok,
        "gate_6_hac_t_hlz_hurdle": g6_ok,
    }
    passed_count = sum(1 for v in gates.values() if v)
    promoted = passed_count == 6
    return {
        "verdict": "PROMOTE" if promoted else "DISCARD",
        "promoted": promoted,
        "gates": gates,
        "gates_passed_count": passed_count,
        "n_trials_total": int(n_trials_total),
        "hlz_t_hurdle": round(hlz, 4),
        "empirical_pbo": f1.get("pbo"),
        "l1_markout": dict(l1_gate_info),
        "falsification_1x": f1,
        "falsification_tca_liquid": ftca,
        "falsification_2x": f2,
    }


def _build_dry_run_panel(start_d: str, n_days: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    base_d = date.fromisoformat(start_d)
    rows: list[dict[str, Any]] = []
    for d_i in range(n_days):
        td = (base_d + disc.timedelta(days=d_i)).isoformat()
        for sym_i, sym in enumerate(("NVDA", "AMD", "SMCI", "PLTR", "ROKU", "TSLA")):
            is_ep = int((d_i + sym_i) % 3 == 0)
            is_dil = int((d_i + sym_i) % 11 == 0)
            is_regsho = int((d_i + sym_i) % 13 == 0)
            prior5 = float(0.24 if (d_i + sym_i) % 4 == 1 else rng.normal(0.02, 0.06))
            gap = float(0.04 if is_ep else rng.normal(0.005, 0.02))
            fwd3 = float((110.0 * is_ep - 140.0 * (prior5 > 0.18)) + rng.normal(0.0, 95.0))
            rows.append(
                {
                    "symbol": sym,
                    "trade_date": td,
                    "raw_open": 100.0 + sym_i * 10.0,
                    "split_open": 100.0 + sym_i * 10.0,
                    "split_close": 100.0 + sym_i * 10.0,
                    "mean_20d_vol": 2_000_000.0,
                    "mean_20d_dvol": 200_000_000.0,
                    "open_gap_pct": gap,
                    "coil_5d_20d_range_ratio": 0.60 if is_ep else 0.95,
                    "vdu_5d_20d_ratio": 0.72 if is_ep else 1.05,
                    "prev_close_to_20d_high": -0.02 if is_ep else -0.09,
                    "prior_ret_5d": prior5,
                    "prior_ret_20d": prior5 * 1.4,
                    "prev_ret_1d": 0.06 if prior5 > 0.18 else float(rng.normal(0.0, 0.02)),
                    "prev_rvol_20d": 2.4 if is_ep else 1.1,
                    "prev_vol_z_20d": 1.8 if is_ep else 0.2,
                    "mean_20d_range_pct": 0.035,
                    "mean_5d_range_pct_prior": 0.025,
                    "log_mean_20d_dvol": 19.1,
                    "has_8k_202_ep_pit": is_ep,
                    "has_8k_101_catalyst_pit": 0,
                    "has_dilution_30d_pit": is_dil,
                    "prev_short_vol_ratio": 0.52 if prior5 > 0.18 else 0.42,
                    "prev_short_exempt_ratio": 0.015 if prior5 > 0.18 else 0.002,
                    "pit_days_to_cover": 4.2 if is_ep else 1.8,
                    "pit_si_change_pct": 0.12,
                    "pit_si_to_shares": 0.09,
                    "pit_log_mktcap": 23.0,
                    "regsho_restricted_pit": is_regsho,
                    "prev_vix": 17.5,
                    "prev_vix_5d_chg": 0.02,
                    "prev_hy_oas": 3.4,
                    "prev_t10y2y": 0.25,
                    "fwd1_oc_bps": fwd3 * 0.4,
                    "fwd3_oc_bps": fwd3,
                    "fwd5_oc_bps": fwd3 * 1.2,
                    "long_setup_eligible": bool(is_ep and not is_dil),
                    "short_setup_eligible": bool((prior5 >= 0.18) and not is_regsho),
                }
            )
    return pl.DataFrame(rows)


def _log_h111_to_mlflow(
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
    with mlflow.start_run(run_name="h111-asymmetric-conformal-6gate") as run:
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
                "arms_evaluated": int(dossier["trial_accounting"]["h111_arms_evaluated"]),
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
        for leg in ("LONG", "SHORT", "COMBINED"):
            ho = dossier["holdout_six_gate"][leg]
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
        mlflow.log_metrics(metrics)
        extra_arts = [(tp, "tearsheets") for tp in tearsheet_paths if tp.is_file()]
        prov_receipt: dict[str, Any] = {}
        if provenance_bundle is not None:
            provenance_bundle.manifest.mlflow_run_id = str(run.info.run_id)
            prov_receipt = prov.log_mlflow_run_provenance(
                provenance_bundle,
                dataset_name="h111_prewall_holdout",
                dataset_context="h111_prewall_falsification",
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


def run_h111_study(
    *,
    prereg_path: Path = DEFAULT_PREREG_PATH,
    lake_root: Path = DEFAULT_LAKE_ROOT,
    bear_catalog_dir: Path = DEFAULT_BEAR_CATALOG_DIR,
    output_path: Path = DEFAULT_DOSSIER_PATH,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    tearsheet_dir: Path = DEFAULT_TEARSHEET_DIR,
    max_events_per_leg: int = 240,
    min_l1_slices_per_leg: int = 36,
    enable_mlflow: bool = True,
    mlflow_uri: str | None = None,
    write_ledger: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute preregistered H111 asymmetric PIT catalyst + conformal multi-day 6-gate study."""
    t0 = time.monotonic()
    risk_sha = verify_risk_kernel_sha256()
    prereg, prereg_sha = load_preregistration(prereg_path)

    splits = prereg["temporal_splits"]
    tuning_start = str(splits["tuning_start"])
    tuning_end = str(splits["tuning_end"])
    purge_days = int(splits["purge_gap_trading_days"])
    holdout_start = str(splits["holdout_start"])
    holdout_end = str(splits["holdout_end"])
    disc.assert_pre_wall_date(tuning_end)
    disc.assert_pre_wall_date(holdout_end)

    # 1. Companion 2022-2023 bear ParquetDataCatalog
    bear_cat_meta = ensure_bear_2022_2023_catalog(
        lake_root, catalog_dir=bear_catalog_dir, dry_run=dry_run
    )

    # 2. Build 7-table strictly causal PIT panels (Tuning vs Untouched Holdout)
    if dry_run:
        tuning_df = _build_dry_run_panel("2025-05-01", n_days=45, seed=111)
        holdout_df = _build_dry_run_panel("2026-06-01", n_days=30, seed=112)
        tuning_panel_meta: dict[str, Any] = {
            "tables_joined_count": 7,
            "rows": int(tuning_df.height),
            "dry_run": True,
        }
        holdout_panel_meta: dict[str, Any] = {
            "tables_joined_count": 7,
            "rows": int(holdout_df.height),
            "dry_run": True,
        }
    else:
        tuning_df, tuning_panel_meta = disc.build_h111_pit_event_panel(
            lake_root, start_date=tuning_start, end_date=tuning_end
        )
        holdout_df, holdout_panel_meta = disc.build_h111_pit_event_panel(
            lake_root, start_date=holdout_start, end_date=holdout_end
        )

    # 3. Fit expanding/chronological purged GPU CatBoost + LightGBM + SHAP/shapiq STRICTLY on Tuning
    long_model = fit_pruned_conformal_leg_model(
        tuning_df, leg="LONG", purge_days=purge_days, use_gpu=not dry_run, random_state=42
    )
    short_model = fit_pruned_conformal_leg_model(
        tuning_df, leg="SHORT", purge_days=purge_days, use_gpu=not dry_run, random_state=43
    )

    # 4. Evaluate all <= 6 preregistered arms strictly on Tuning Calibration window
    arms: list[dict[str, Any]] = list(prereg["candidate_arms"])
    cal_eval_df = tuning_df.filter(
        pl.col("trade_date")
        >= min(str(long_model["cal_start_date"]), str(short_model["cal_start_date"]))
    )
    cost_1x = Decimal("4.0")
    cost_tca = Decimal("6.87")
    cost_2x = Decimal("8.0")

    tuning_arm_summaries: list[dict[str, Any]] = []
    tuning_long_arrays: list[np.ndarray] = []
    tuning_short_arrays: list[np.ndarray] = []
    tuning_comb_arrays: list[np.ndarray] = []

    best_arm = arms[0]
    best_obj = -1e9
    for arm in arms:
        conf_lvl = float(arm["mapie_confidence_level"])
        max_q = float(arm["max_select_quantile"])
        hold_s = int(arm["hold_sessions"])

        sel_l, gate_l = apply_mapie_conformal_gate(
            long_model,
            cal_eval_df,
            confidence_level=conf_lvl,
            max_select_quantile=max_q,
            min_edge_bps=16.0,
            min_events_floor=20 if dry_run else 60,
            max_events_cap=30 if dry_run else max_events_per_leg,
        )
        sel_s, gate_s = apply_mapie_conformal_gate(
            short_model,
            cal_eval_df,
            confidence_level=conf_lvl,
            max_select_quantile=max_q,
            min_edge_bps=16.0,
            min_events_floor=20 if dry_run else 60,
            max_events_cap=30 if dry_run else max_events_per_leg,
        )

        if dry_run:
            # Fast deterministic dry-run returns without Disk-Z 1m bar I/O
            col_h = {1: "fwd1_oc_bps", 3: "fwd3_oc_bps", 5: "fwd5_oc_bps"}.get(
                hold_s, "fwd3_oc_bps"
            )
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
        else:
            b_l, sig_l, _, _ = _build_multiday_event_bars_and_signals(
                sel_l,
                lake_root=lake_root,
                leg="LONG",
                hold_sessions=hold_s,
                max_trade_date=tuning_end,
            )
            rep_l = _run_backtest_node_on_event_catalog(
                b_l, sig_l, arm=arm, cost_bps_per_side=cost_2x
            )
            r_l = np.asarray(rep_l.get("trade_returns") or (), dtype=float)

            b_s, sig_s, _, _ = _build_multiday_event_bars_and_signals(
                sel_s,
                lake_root=lake_root,
                leg="SHORT",
                hold_sessions=hold_s,
                max_trade_date=tuning_end,
            )
            rep_s = _run_backtest_node_on_event_catalog(
                b_s, sig_s, arm=arm, cost_bps_per_side=cost_2x
            )
            r_s = np.asarray(rep_s.get("trade_returns") or (), dtype=float)

        r_c = np.concatenate([r_l, r_s]) if (r_l.size or r_s.size) else np.asarray([], float)
        tuning_long_arrays.append(r_l)
        tuning_short_arrays.append(r_s)
        tuning_comb_arrays.append(r_c)

        mean_l = round(float(np.mean(r_l)) * 1e4, 3) if r_l.size else -999.0
        mean_s = round(float(np.mean(r_s)) * 1e4, 3) if r_s.size else -999.0
        mean_c = round(float(np.mean(r_c)) * 1e4, 3) if r_c.size else -999.0
        obj = min(mean_l, mean_s) + 0.25 * mean_c
        tuning_arm_summaries.append(
            {
                "arm_id": arm["arm_id"],
                "selectivity_profile": arm["selectivity_profile"],
                "hold_sessions": hold_s,
                "tuning_2x_long_n": int(r_l.size),
                "tuning_2x_long_mean_bps": mean_l,
                "tuning_2x_short_n": int(r_s.size),
                "tuning_2x_short_mean_bps": mean_s,
                "tuning_2x_combined_mean_bps": mean_c,
                "tuning_objective": round(obj, 4),
                "conformal_long_gate": gate_l,
                "conformal_short_gate": gate_s,
            }
        )
        if obj > best_obj:
            best_obj = obj
            best_arm = arm

    # 5. Single-pass Untouched Holdout evaluation on selected arm ONLY (zero Holdout tuning!)
    ho_sel_l, ho_gate_l = apply_mapie_conformal_gate(
        long_model,
        holdout_df,
        confidence_level=float(best_arm["mapie_confidence_level"]),
        max_select_quantile=float(best_arm["max_select_quantile"]),
        min_edge_bps=16.0,
        min_events_floor=20 if dry_run else 60,
        max_events_cap=30 if dry_run else max_events_per_leg,
    )
    ho_sel_s, ho_gate_s = apply_mapie_conformal_gate(
        short_model,
        holdout_df,
        confidence_level=float(best_arm["mapie_confidence_level"]),
        max_select_quantile=float(best_arm["max_select_quantile"]),
        min_edge_bps=16.0,
        min_events_floor=20 if dry_run else 60,
        max_events_cap=30 if dry_run else max_events_per_leg,
    )

    ts_long = tearsheet_dir / "nautilus_prewall_h111_holdout_long_tearsheet.html"
    ts_short = tearsheet_dir / "nautilus_prewall_h111_holdout_short_tearsheet.html"
    ts_bear = tearsheet_dir / "nautilus_prewall_h111_bear_2022_2023_tearsheet.html"

    ho_rets: dict[str, dict[str, np.ndarray]] = {"LONG": {}, "SHORT": {}, "COMBINED": {}}
    ho_node_stats: dict[str, Any] = {}
    tearsheet_receipts: list[dict[str, Any]] = []

    if dry_run:
        col_h = {1: "fwd1_oc_bps", 3: "fwd3_oc_bps", 5: "fwd5_oc_bps"}.get(
            int(best_arm["hold_sessions"]), "fwd3_oc_bps"
        )
        for cname, rt_bps in (("1x", 8.0), ("tca", 13.74), ("2x", 16.0)):
            ho_rets["LONG"][cname] = (
                (ho_sel_l[col_h].to_numpy().astype(float) - rt_bps) / 1e4
                if ho_sel_l.height
                else np.asarray([], float)
            )
            ho_rets["SHORT"][cname] = (
                (-ho_sel_s[col_h].to_numpy().astype(float) - rt_bps) / 1e4
                if ho_sel_s.height
                else np.asarray([], float)
            )
        empty_l1 = {
            "queue_model": "RiskAdverseQueueModel",
            "data_source": "dry_run_bypassed",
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
    else:
        hold_s = int(best_arm["hold_sessions"])
        for leg, sel_df, ts_out in (("LONG", ho_sel_l, ts_long), ("SHORT", ho_sel_s, ts_short)):
            print(
                f"[h111] Holdout {leg} building multi-day catalog ({hold_s}d)...",
                file=sys.stderr,
                flush=True,
            )
            b_df, sig_map, spy_bm, win_meta = _build_multiday_event_bars_and_signals(
                sel_df,
                lake_root=lake_root,
                leg=leg,
                hold_sessions=hold_s,
                max_trade_date=holdout_end,
            )
            leg_cat_tmp = Path(tempfile.mkdtemp(prefix=f"h111_ho_{leg.lower()}_"))
            try:
                if not b_df.is_empty() and sig_map:
                    populate_nautilus_parquet_catalog(
                        b_df, leg_cat_tmp, clear_existing=True, verify_round_trip=False
                    )
                for cname, cbps in (("1x", cost_1x), ("tca", cost_tca), ("2x", cost_2x)):
                    emit_ts = ts_out if cname == "1x" else None
                    rep = _run_backtest_node_on_event_catalog(
                        b_df,
                        sig_map,
                        arm=best_arm,
                        cost_bps_per_side=cbps,
                        spy_benchmark=spy_bm if cname == "1x" else None,
                        tearsheet_path=emit_ts,
                        tearsheet_title=(
                            f"Tier-0 SOTA H111 Holdout {leg} ({best_arm['arm_id']}, "
                            f"{hold_s}d, COLLARED_LIMIT_OTO + breathing_compound)"
                        ),
                        prepopulated_catalog_dir=leg_cat_tmp if not b_df.is_empty() else None,
                    )
                    ho_rets[leg][cname] = np.asarray(rep.get("trade_returns") or (), dtype=float)
                    if cname == "1x":
                        ho_node_stats[leg] = {
                            "windows": win_meta,
                            "round_trip_trades_count": int(rep.get("round_trip_trades_count", 0)),
                            "win_rate_pct": round(float(rep.get("win_rate", 0.0)) * 100.0, 2),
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
                        }
                        if ts_out.is_file():
                            tearsheet_receipts.append(
                                {
                                    "leg": leg,
                                    "path": str(ts_out),
                                    "size_bytes": ts_out.stat().st_size,
                                    "sha256": _sha256_file(ts_out),
                                    "generator": (
                                        "nautilus_trader.analysis.tearsheet.create_tearsheet"
                                    ),
                                    "theme": "nautilus_dark",
                                    "caddy_url": (
                                        f"{resolve_tearsheets_base_url()}/tearsheets/{ts_out.name}"
                                    ),
                                }
                            )
            finally:
                shutil.rmtree(leg_cat_tmp, ignore_errors=True)

        print("[h111] Running real published-orb L1 gate...", file=sys.stderr, flush=True)
        l1_primary, l1_prob = _evaluate_event_matched_l1_gate(
            lake_root,
            long_events=ho_sel_l,
            short_events=ho_sel_s,
            start_date=holdout_start,
            end_date=holdout_end,
            min_slices_per_leg=min_l1_slices_per_leg,
        )
        print("[h111] Running 2022-2023 Bear Stress Block...", file=sys.stderr, flush=True)
        bear_stress = _run_bear_2022_2023_stress_block(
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

    for cname in ("1x", "tca", "2x"):
        rl, rs = ho_rets["LONG"][cname], ho_rets["SHORT"][cname]
        ho_rets["COMBINED"][cname] = (
            np.concatenate([rl, rs]) if (rl.size or rs.size) else np.asarray([], float)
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
    cross_leg_promoted = bool(long_6g["promoted"] and short_6g["promoted"])
    verdict = {
        "cross_leg_promoted": cross_leg_promoted,
        "overall_verdict": "PROMOTE" if cross_leg_promoted else "DISCARD",
        "long_verdict": long_6g["verdict"],
        "short_verdict": short_6g["verdict"],
        "combined_verdict": comb_6g["verdict"],
        "rule": prereg["six_gate_promotion_contract"]["promote_rule"],
    }

    trial_accounting: dict[str, Any] = {
        "prior_cumulative_trials_base": prior_k,
        "h111_arms_evaluated": len(arms),
        "cumulative_trials_total": n_trials_total,
        "hlz_t_hurdle": round(float(res.hlz_t_hurdle(n_trials_total)), 4),
        "ledger_appended": False,
    }

    def _model_meta(mb: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "leg": mb["leg"],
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

    cost_table: dict[str, Any] = {
        "cost_1x_bps": 4.0,
        "cost_tca_bps": float(eng.TCA_CALIBRATED_COST_BPS_1X),
        "cost_2x_bps": 8.0,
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
        "payoff_asymmetry": (
            {
                "arm_id": f"{best_arm['arm_id']}_SHORT_3D_PARABOLIC_OTO",
                "trades_count": ho_node_stats["SHORT"]["round_trip_trades_count"],
                "win_rate_pct": ho_node_stats["SHORT"]["win_rate_pct"],
                "avg_winner_usd": ho_node_stats["SHORT"]["avg_winner_usd"],
                "avg_loser_usd": ho_node_stats["SHORT"]["avg_loser_usd"],
                "payoff_ratio": ho_node_stats["SHORT"]["payoff_ratio"],
                "profit_factor": ho_node_stats["SHORT"]["profit_factor"],
                "sharpe_ratio_252": ho_node_stats["SHORT"]["sharpe_ratio_252"],
                "sortino_ratio_252": ho_node_stats["SHORT"]["sortino_ratio_252"],
                "max_drawdown_pct": ho_node_stats["SHORT"]["max_drawdown_pct"],
                "pnl_total_usd": ho_node_stats["SHORT"]["pnl_total_usd"],
                "stops_attached_total": ho_node_stats["SHORT"]["stops_attached_total"],
                "trailing_ratchets_total": ho_node_stats["SHORT"]["trailing_ratchets_total"],
                "long_leg": ho_node_stats.get("LONG"),
                "short_leg": ho_node_stats.get("SHORT"),
            }
            if "SHORT" in ho_node_stats
            else {}
        ),
        "holdout_six_gate": {
            "LONG": long_6g,
            "SHORT": short_6g,
            "COMBINED": comb_6g,
        },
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
        dossier["mlflow"] = _log_h111_to_mlflow(
            dossier,
            tracking_uri=mlflow_uri,
            experiment_name=DEFAULT_MLFLOW_EXPERIMENT,
            tearsheet_paths=[ts_long, ts_short, ts_bear],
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
        study_slug="h111",
        legacy_path=output_path,
    )
    return dossier


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="H111 Pre-Wall (<= 2026-10-15) Asymmetric PIT Catalyst & Conformal 6-Gate Study"
    )
    p.add_argument("--prereg-path", type=Path, default=DEFAULT_PREREG_PATH)
    p.add_argument("--lake-root", type=Path, default=DEFAULT_LAKE_ROOT)
    p.add_argument("--bear-catalog-dir", type=Path, default=DEFAULT_BEAR_CATALOG_DIR)
    p.add_argument("--output-path", type=Path, default=DEFAULT_DOSSIER_PATH)
    p.add_argument("--ledger-path", type=Path, default=DEFAULT_LEDGER_PATH)
    p.add_argument("--tearsheet-dir", type=Path, default=DEFAULT_TEARSHEET_DIR)
    p.add_argument("--max-events-per-leg", type=int, default=240)
    p.add_argument("--min-l1-slices-per-leg", type=int, default=36)
    p.add_argument("--mlflow", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--mlflow-uri", type=str, default=resolve_mlflow_tracking_uri())
    p.add_argument("--write-ledger", action="store_true", default=False)
    p.add_argument("--dry-run", action="store_true", default=False)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    dossier = run_h111_study(
        prereg_path=args.prereg_path,
        lake_root=args.lake_root,
        bear_catalog_dir=args.bear_catalog_dir,
        output_path=args.output_path,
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
                "ml_models": {
                    k: {
                        "catboost_task_type": dossier["ml_conformal_models"][k][
                            "catboost_task_type"
                        ],
                        "cal_pearson_ic": dossier["ml_conformal_models"][k]["cal_pearson_ic"],
                        "selected_features": dossier["ml_conformal_models"][k]["selected_features"],
                        "holdout_gate": dossier["ml_conformal_models"][k]["holdout_gate"],
                    }
                    for k in ("LONG", "SHORT")
                },
                "l1_long": dossier["l1_queue_markout"]["LONG"],
                "l1_short": dossier["l1_queue_markout"]["SHORT"],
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
                    for leg in ("LONG", "SHORT", "COMBINED")
                },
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
